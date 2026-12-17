"""移镜：合成的常规机位画面序列（整体平移、缓慢平移、换到地图另一处、侧视机位、暂停、局部变化），按相机模型渲染的
地面；同样的画面经过扫描（pipeline.scan）的筛选以后找移镜；以及移镜前后的部署经过 DeployFinder 和草稿编译器的结果、
移镜时间窗里准入找到的可能剪辑。"""

import itertools
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest
from test_admission import B as BATTLE
from test_admission import S as SETTLEMENT
from test_admission import T as TRANSITION
from test_admission import frames as admission_frames
from test_admission import no_operators
from test_deploy_confirm import FLIP, PREPLACED, Timeline, drag
from test_deploy_direction import DRAG, FRAMES, LANDED, SIDE, TILE, Catalog, FakeReader, FakeVideo, deploy_frame
from test_draft_compiler import compile_, items_at, observe
from test_screen_reader import NO_ICONS, BattleOcr, size

from maavideo2copilot.analyze.admission import admit
from maavideo2copilot.analyze.camera import (
    Placement,
    ViewFrame,
    estimate_shift,
    find_moves,
    shift_hypotheses,
    thumbnail,
)
from maavideo2copilot.analyze.deploy import CameraSegment, DeployFinder, Sample, StageGeometry, tile_candidates
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.pipeline import camera_segments, cuts_outside_moves, scan
from maavideo2copilot.analyze.projection import ground_point, screen_point, tile_centers, tile_world
from maavideo2copilot.analyze.screen import PANEL_TABS_REGION, Screen, ScreenReader
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH, UnsupportedVideo
from maavideo2copilot.observation import Flag
from maavideo2copilot.resources import open_resources

VIEW = [[0.0, -7.1, -11.5], [1.2, -7.6, -12.3]]  # 和假上游的关卡地图相同
# 30 列 9 行、全是远程位的宽地图
TILES = [[{"heightType": 0, "buildableType": 2} for _ in range(30)] for _ in range(9)]
_PX = 40  # 地面纹理每格的像素


def _ground_texture(seed: int = 0) -> np.ndarray:
    """覆盖整张地图（四周各多出 10 格）的地面纹理：随机色块模糊后的灰度图，转成三通道。"""
    rng = np.random.default_rng(seed)
    rows, cols = len(TILES) + 20, len(TILES[0]) + 20
    noise = rng.integers(0, 256, (rows * _PX // 8, cols * _PX // 8), dtype=np.uint8)
    texture = cv2.resize(noise, (cols * _PX, rows * _PX), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(cv2.GaussianBlur(texture, (0, 0), 3), cv2.COLOR_GRAY2BGR)


TEXTURE = _ground_texture()
_rendered: dict[tuple[float, float], np.ndarray] = {}


def render(shift=(0.0, 0.0)) -> np.ndarray:
    """相机平移 shift 以后的常规机位画面：地面纹理按相机模型投影到画面上。"""
    key = (round(float(shift[0]), 4), round(float(shift[1]), 4))
    if key not in _rendered:
        rows, cols = len(TILES) + 20, len(TILES[0]) + 20

        def world(u, v):  # 纹理像素 -> 地面上的世界坐标
            return (u / _PX - cols / 2, rows / 2 - v / _PX, 0.0)

        corners = [(0, 0), (cols * _PX, 0), (cols * _PX, rows * _PX), (0, rows * _PX)]
        src = np.float32(corners)
        dst = np.float32([screen_point(VIEW, False, FRAME_WIDTH, FRAME_HEIGHT, world(*c), key) for c in corners])
        _rendered[key] = cv2.warpPerspective(
            TEXTURE, cv2.getPerspectiveTransform(src, dst), (FRAME_WIDTH, FRAME_HEIGHT)
        )
    return _rendered[key]


def frames(images, start=0.0, step=0.2):
    """扫描帧：5 帧/秒。"""
    return [ViewFrame(k, round(start + k * step, 3), thumbnail(img)) for k, img in enumerate(images)]


BASE = render()
# 对局开始以后 7 秒的开局视角：开场的镜头动画早已结束，之后的视角变化才可能是移镜
OPENING = [BASE] * 35


def with_blob(img: np.ndarray, x: int) -> np.ndarray:
    """局部变化：一个走过的敌人。"""
    img = img.copy()
    cv2.circle(img, (x, 330), 45, (255, 255, 255), -1)
    return img


def tilted(img: np.ndarray) -> np.ndarray:
    """机位切换途中的画面：转过一个角度、放大一些（被当成常规机位的过渡帧）。"""
    m = cv2.getRotationMatrix2D((640, 360), 10, 1.15)
    return cv2.warpAffine(img, m, (FRAME_WIDTH, FRAME_HEIGHT))


def test_whole_view_translation_is_a_move_and_its_shift_is_estimated():
    moved = render((1.5, 0.0))
    result = find_moves(frames(OPENING + [moved] * 12))
    (move,) = result.moves
    assert (move.before.time, move.after.time) == (6.8, 7.0)
    assert move.returns_to is None and result.unsettled is None
    assert estimate_shift(BASE, moved, VIEW) == pytest.approx((1.5, 0.0), abs=0.05)
    # 竖直方向的平移也能解出；移镜前已经平移过时，在那个位置上再平移
    assert estimate_shift(BASE, render((0.4, -0.7)), VIEW) == pytest.approx((0.4, -0.7), abs=0.05)
    assert estimate_shift(moved, render((0.5, 0.3)), VIEW, (1.5, 0.0)) == pytest.approx((0.5, 0.3), abs=0.05)


def test_move_to_another_part_of_the_map_has_no_overlap_and_moving_back_is_recognized():
    other = render((20.0, 0.0))
    result = find_moves(frames(OPENING + [np.zeros_like(BASE)] * 4 + [other] * 12 + [BASE] * 12))
    away, back = result.moves
    assert away.returns_to is None and (away.before.time, away.after.time) == (6.8, 7.8)  # 中间变黑的画面不比较
    assert estimate_shift(BASE, other, VIEW) is None  # 前后画面对不上，估不出来
    assert back.returns_to == 0


@pytest.mark.parametrize(
    "middle",
    [
        pytest.param([tilted(BASE)] * 2, id="拖卡或点选时机位切换的过渡帧"),
        pytest.param([(BASE * 0.55).astype(np.uint8)] * 15, id="暂停变暗"),
        pytest.param([with_blob(BASE, x) for x in range(300, 1000, 50)], id="局部变化"),
        pytest.param([np.zeros_like(BASE)] * 10, id="黑场"),
    ],
)
def test_side_view_pause_and_local_changes_are_not_moves(middle):
    # 侧视机位本身不是常规机位，不进序列；序列里只剩它前后的常规机位画面和可能混进来的过渡帧
    result = find_moves(frames(OPENING + middle + [BASE] * 6))
    assert result.moves == () and result.unsettled is None


def test_camera_animation_at_the_start_of_the_battle_is_not_a_move():
    result = find_moves(frames([render((1.5, 0.0))] * 3 + [render((0.7, 0.0))] * 3 + OPENING))
    assert result.moves == () and result.unsettled is None


# ---- 经过扫描的筛选：和 analyze 一样，只拿 pipeline.scan 留了缩略图的扫描帧找移镜 ----
# 假识别按裁图尺寸作答（test_screen_reader.BattleOcr）：每一帧都读得出费用和击杀数；有信息面板的帧把页签读成
# “特性 技能”，是侧视机位（拖卡、点开场上单位）。侧视机位的镜头转向、拉近，这里用一个平移过的视角代替：要是混进比较，
# 就是一次移镜。

PANEL_VIEW = render((3.0, 0.0))
PANEL_TABS = size(PANEL_TABS_REGION)


class PanelVideo:
    """5 帧/秒的扫描帧。script 依次是 (画面, 有没有信息面板)；交出画面以前先告诉假识别面板的页签读成什么。"""

    fps = 5.0

    def __init__(self, ocr, script):
        self.ocr, self.script = ocr, script
        self.frame_count = len(script)

    def time(self, index):
        return round(index / self.fps, 3)

    def scan(self, step):
        for i, (image, panel) in enumerate(self.script):
            self.ocr.answers[PANEL_TABS] = "特性 技能" if panel else ""
            yield i, image, 2.0


def scanned_moves(script):
    """扫描 script，再和 analyze 一样拿有缩略图（扫描认作常规机位战斗画面）的扫描帧找移镜。"""
    ocr = BattleOcr()
    samples = scan(PanelVideo(ocr, script), ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS))
    return find_moves([ViewFrame(s.index, s.time, s.thumb) for s in samples if s.thumb is not None])


def regular(images):
    """常规机位的画面：没有信息面板。"""
    return [(img, False) for img in images]


def test_scanned_view_translation_is_a_move():
    # 开局视角以后拖了一次卡，接着镜头整体平移：扫描留下的常规机位画面里找得到这次移镜
    script = regular(OPENING) + [(PANEL_VIEW, True)] * 5 + regular([render((1.5, 0.0))] * 12)
    result = scanned_moves(script)
    (move,) = result.moves
    assert (move.before.time, move.after.time) == (6.8, 8.0) and result.unsettled is None


def select_transition():
    """点开时镜头转过去、还没出现面板的过渡帧：扫描认作常规机位。"""
    return regular([tilted(BASE)] * 2)


@pytest.mark.parametrize(
    "middle",
    [
        pytest.param(lambda: [(PANEL_VIEW, True)] * 15, id="拖卡"),
        pytest.param(
            lambda: select_transition() + [(PANEL_VIEW, True)] * 15 + select_transition(), id="点选和它的过渡帧"
        ),
        pytest.param(lambda: regular([(BASE * 0.55).astype(np.uint8)] * 15), id="暂停变暗"),
        # 点开场上单位以后的子弹时间：侧视机位停 10 秒，画面里的单位慢慢挪动
        pytest.param(lambda: [(with_blob(PANEL_VIEW, x), True) for x in range(300, 350)], id="慢放"),
    ],
)
def test_scanned_drags_selects_pauses_and_slow_motion_are_not_moves(middle):
    middle = middle()
    script = regular(OPENING) + middle + regular([BASE] * 10)
    result = scanned_moves(script)
    assert result.moves == () and result.unsettled is None
    if any(panel for _, panel in middle):
        # 侧视机位的画面不经扫描筛掉、直接拿来比较，会被当成移镜：上面的结论靠的是扫描把它们挡在外面
        assert find_moves(frames([img for img, _ in script])).moves


def test_view_that_never_settles_is_reported_from_the_last_frame_of_the_old_view():
    noise = [render((x, 0.0)) for x in np.arange(5.0, 12.0, 1.3)]  # 一直在变，彼此也对不上
    result = find_moves(frames(OPENING + noise))
    assert result.moves == () and result.unsettled is not None and result.unsettled.time == 6.8


def side_center(tile, shift):
    return tile_centers(TILES, VIEW, True, FRAME_WIDTH, FRAME_HEIGHT, shift)[tile]


def test_shift_hypotheses_come_from_the_direction_ui_of_deploys_after_the_move():
    truth = (12.3, 0.0)
    everywhere = frozenset((c, r) for r in range(len(TILES)) for c in range(len(TILES[0])))
    one = [Placement(side_center((20, 4), truth), everywhere)]
    hypotheses = shift_hypotheses(TILES, VIEW, one)
    assert any(np.allclose(h, truth, atol=0.01) for h in hypotheses)
    # 第二次部署只能放在 (25, 2)：和它对不上的视角都排除
    two = [*one, Placement(side_center((25, 2), truth), frozenset({(25, 2)}))]
    (only,) = shift_hypotheses(TILES, VIEW, two)
    assert only == pytest.approx(truth, abs=0.01)
    assert shift_hypotheses(TILES, VIEW, []) == []


# ---- 移镜后的部署：给定各段视角 ----
# 合成视频见 test_deploy_direction：菱形中心在 SIDE[TILE]，冻河（远程位）。地图换成 30 列宽，相机平移 TRUTH 以后
# 格子 MOVED 的侧视机位格心正好落在菱形中心；按开局视角，菱形中心落在别的格子上。


def shift_onto(tile, center=SIDE[TILE], tiles=TILES, view=VIEW):
    """让侧视机位画面上的 center 正好落在 tile 格心上的相机平移。"""
    world = tile_world(tiles, *tile)
    g = ground_point(view, True, FRAME_WIDTH, FRAME_HEIGHT, center, world[2])
    return world[0] - g[0], world[1] - g[1]


def side_tile(shift):
    """相机平移 shift 时，侧视机位下菱形中心落在哪个格子上。"""
    centers = tile_centers(TILES, VIEW, True, FRAME_WIDTH, FRAME_HEIGHT, shift)
    return min(centers, key=lambda t: math.dist(SIDE[TILE], centers[t]))


MOVED = (22, 4)
TRUTH = shift_onto(MOVED)


def geometry(shift) -> StageGeometry:
    """开局视角的投影；帧 0 起是平移 shift 以后的视角（shift 为 None 时估不出来）。"""
    return StageGeometry(
        TILES,
        tile_centers(TILES, VIEW, False, FRAME_WIDTH, FRAME_HEIGHT),
        tile_centers(TILES, VIEW, True, FRAME_WIDTH, FRAME_HEIGHT),
        VIEW,
        (CameraSegment(0, 0.0, shift),),
    )


def find(out, geo, diamond=True):
    out.mkdir(exist_ok=True)
    finder = DeployFinder(FakeVideo(diamond), FakeReader(), lambda frame: [], geo, out, Identifier(Catalog()), ())
    samples = [
        Sample(i, i / 10, Screen.BATTLE_SIDE if 40 <= i < 67 else Screen.BATTLE, 20 if i < 67 else 5)
        for i in range(0, 120, 2)
    ]
    return finder.find(samples)


def location_outcome(event):
    """草稿里这次部署的格子：(写下的格子, 格子待确认项)。"""
    draft = compile_(observe([event]))
    action = next(a for a in draft["copilot"]["actions"] if a["type"] == "Deploy")
    items = items_at(draft, "/actions/0/location")
    return tuple(action["location"]), (items[0] if items else None)


def test_deploy_after_a_move_uses_the_moved_view(tmp_path):
    opening = geometry((0.0, 0.0))
    (event,) = find(tmp_path / "a", opening)
    assert event.location[0].value != MOVED  # 开局视角下是别的格子
    (event,) = find(tmp_path / "b", geometry(TRUTH))
    assert location_outcome(event) == (MOVED, None)


def test_deploy_after_an_unestimated_move_is_pending_with_the_right_tile_among_candidates(tmp_path):
    (event,) = find(tmp_path, geometry(None))
    _, item = location_outcome(event)
    assert item is not None and "镜头移动" in item["reason"]
    assert list(MOVED) in [c["value"] for c in item["candidates"]]


def test_unestimated_move_without_direction_ui_after_it_is_unsupported(tmp_path):
    with pytest.raises(UnsupportedVideo, match="镜头移动"):
        find(tmp_path, geometry(None), diamond=False)


# ---- 从常规机位画面到部署格子：和 analyze 一样串起来 ----
# 部署和上面的合成视频相同（10 帧/秒，侧视机位 DRAG–LANDED），整段向后挪 off 帧；常规机位的画面换成按相机模型渲染的
# 地面（ground(i) 给出帧 i 的相机平移，None 是黑场），左上角的 HUD 像素照搬原来的读数。

OPEN_TILE = side_tile((0.0, 0.0))  # 开局视角下菱形中心所在的格子
PANNED_TILE = (16, 4)
PANNED = shift_onto(PANNED_TILE)  # 约 2.3 格


class GroundVideo:
    fps = 10.0

    def __init__(self, ground, off: int = 0):
        self.ground, self.off = ground, off
        self.frame_count = FRAMES + off

    def time(self, index):
        return round(index / self.fps, 3)

    def is_side(self, i):
        return DRAG <= i - self.off < LANDED

    def frame(self, i):
        base = deploy_frame(max(0, i - self.off))
        if self.is_side(i):
            return base
        shift = self.ground(i)
        img = np.zeros_like(base) if shift is None else render(shift).copy()
        img[0, :3] = base[0, :3]
        return img

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, self.frame(i)


def analyze_deploys(video: GroundVideo, out):
    """和 analyze 的顺序相同：常规机位扫描帧上找移镜、估移动后的视角，按各段视角找部署，最后核对一直没有稳定下来的
    视角。返回 (部署, 移镜)。"""
    samples = [
        Sample(
            i,
            video.time(i),
            Screen.BATTLE_SIDE if video.is_side(i) else Screen.BATTLE,
            20 if i - video.off < LANDED else 5,
        )
        for i in range(0, video.frame_count, 2)
    ]
    moves = find_moves(
        [ViewFrame(s.index, s.time, thumbnail(video.frame(s.index))) for s in samples if s.screen == Screen.BATTLE]
    )
    geo = replace_segments(camera_segments(video, moves.moves, VIEW))
    out.mkdir(parents=True, exist_ok=True)
    events = DeployFinder(video, FakeReader(), lambda frame: [], geo, out, Identifier(Catalog()), ()).find(samples)
    if moves.unsettled is not None and any(e.video_time > moves.unsettled.time for e in events):
        raise UnsupportedVideo("视角一直没有稳定下来")
    return events, moves


def replace_segments(segments) -> StageGeometry:
    return StageGeometry(
        TILES,
        tile_centers(TILES, VIEW, False, FRAME_WIDTH, FRAME_HEIGHT),
        tile_centers(TILES, VIEW, True, FRAME_WIDTH, FRAME_HEIGHT),
        VIEW,
        tuple(segments),
    )


def test_slow_pan_below_the_per_scan_threshold_is_still_a_move(tmp_path):
    # 前 14 秒从开局视角匀速平移到 PANNED（每次扫描都只挪不到 1 个缩略图像素），之后停稳，再部署
    off, steps = 140, 70

    def ground(i):
        f = min(1.0, (i // 2) / steps)
        return (PANNED[0] * f, PANNED[1] * f)

    video = GroundVideo(ground, off)
    thumbs = [thumbnail(video.frame(i)).astype(np.float32) for i in range(0, off + 2, 2)]
    steps_px = [math.hypot(*cv2.phaseCorrelate(a, b)[0]) for a, b in itertools.pairwise(thumbs)]
    assert max(steps_px) < 1.0 and OPEN_TILE != PANNED_TILE
    (event,), _ = analyze_deploys(video, tmp_path)
    assert location_outcome(event) == (PANNED_TILE, None)


def test_drop_in_the_old_view_just_before_the_move_is_not_written_in_the_new_view(tmp_path):
    # 部署挪到 6 秒以后。最后一张旧视角的常规机位画面在拖卡之前；落地以后黑场，然后是估得出来的新视角
    off = 60

    def ground(i):
        if i < off + LANDED:
            return (0.0, 0.0)
        return None if i < off + LANDED + 9 else PANNED

    (event,), moves = analyze_deploys(GroundVideo(ground, off), tmp_path)
    assert len(moves.moves) == 1
    _, item = location_outcome(event)
    # 说不准落地时是哪个视角：格子列为待确认项，两个视角下的格子都在候选里
    assert item is not None and "镜头移动" in item["reason"]
    assert {OPEN_TILE, PANNED_TILE} <= {tuple(c["value"]) for c in item["candidates"]}


def test_view_far_from_the_direction_ui_gives_no_candidates():
    # 移镜途中的部署要在移镜前后的各种视角下各找一次格子；某种视角下朝向选择界面离所有格子都很远（几百像素）时，
    # 这种视角给不出候选，不能因为权重全部下溢而出错
    side = {(0, 0): (100.0, 100.0), (1, 0): (140.0, 100.0)}
    assert tile_candidates((900.0, 100.0), side, set(side)) == []
    assert [c.value for c in tile_candidates((105.0, 100.0), side, set(side))][:1] == [(0, 0)]


def test_deploy_right_after_a_move_whose_new_view_never_settles_is_unsupported(tmp_path):
    # 拖卡前变黑、拖卡时已经是新视角；落地以后的常规机位一直在变，没有稳定下来
    off = 60

    def ground(i):
        if i < off + DRAG - 4:
            return (0.0, 0.0)
        if i < off + DRAG:
            return None
        return (PANNED[0] + 0.9 * ((i - off - LANDED) // 2 % 4), PANNED[1])

    with pytest.raises(UnsupportedVideo):
        analyze_deploys(GroundVideo(ground, off), tmp_path)


# ---- 移镜时间窗里准入找到的可能剪辑 ----
# 准入观测序列 0.2 秒一帧（test_admission.frames）；常规机位缩略图按同样的帧号和时间渲染。


def admission_and_views(changes, kills):
    """changes：{观测序列下标: (相机平移, 准入字段)}，其余战斗帧沿用前一帧的平移；kills：{下标: 从这一帧起的击杀数}。"""
    seq = admission_frames((TRANSITION, 10), (BATTLE, 110), (SETTLEMENT, 5))
    shift, count = (0.0, 0.0), 0
    views = []
    for k, f in enumerate(seq):
        if k in changes:
            shift, fields = changes[k]
            f = seq[k] = replace(f, **fields)
        count = kills.get(k, count)
        if f.screen == BATTLE:
            seq[k] = replace(f, kills=count)
            views.append(ViewFrame(f.index, f.time, thumbnail(render(shift))))
    return seq, views


def cuts_kept(seq, views):
    battle = admit(seq, no_operators)
    return battle.cuts, cuts_outside_moves(battle.cuts, seq, find_moves(views).moves)


def test_real_cut_while_the_camera_pans_is_still_listed():
    # 10 秒（下标 50）起镜头用 3 秒慢慢平移，13.2 秒停稳；平移途中 11.4→11.6 秒是一处与移镜无关的剪辑：画面突变、
    # 击杀数 6 → 9，费用接得上
    changes = {k: ((PANNED[0] * (k - 50) / 16, PANNED[1] * (k - 50) / 16), {"change": 3.0}) for k in range(51, 66)}
    changes[58] = (changes[58][0], {"change": 40.0})
    changes[66] = (PANNED, {})
    found, kept = cuts_kept(*admission_and_views(changes, {40: 5, 51: 6, 58: 9}))
    assert [(c.before, c.after) for c in found] == [(57, 58)]
    assert kept == list(found)


def test_the_moment_of_a_move_is_not_listed_as_a_cut():
    # 10.0→10.2 秒镜头一下子移到 PANNED，那一刻击杀数一次涨 2（5 → 7）
    found, kept = cuts_kept(*admission_and_views({51: (PANNED, {"change": 40.0})}, {40: 5, 51: 7}))
    assert found and kept == []


# ---- 估不出视角时，推测视角的先后不影响结论 ----
# test_deploy_confirm 的预置装置夹具：翻板（既是 tokenCards 又是 tokenInsts）预置在 (2, 1)。拖“翻板”，费用
# 20 → 17，没有卡片变化，也没有剩余可放置角色的读数；整段都在估不出视角的移镜之后。


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


def find_flip(res, out, shifts):
    stage_map = res.stage_map(res.find_stages("act56side_ex04#f#")[0])
    tl = Timeline(drag("翻板", (20, 17), diamond=(1, 1)), 10.0)
    geo = StageGeometry(
        stage_map.tiles,
        tile_centers(stage_map.tiles, stage_map.view, False, FRAME_WIDTH, FRAME_HEIGHT),
        tile_centers(stage_map.tiles, stage_map.view, True, FRAME_WIDTH, FRAME_HEIGHT),
        stage_map.view,
        (CameraSegment(0, 0.0, None, tuple(shifts)),),
    )
    out.mkdir(parents=True, exist_ok=True)
    finder = DeployFinder(tl, tl, tl.detector, geo, out, Identifier(res), (), [FLIP], lambda name: (), PREPLACED)
    samples = [Sample(i, i / 10.0, f.screen, f.cost, f.remaining, None) for i, f in enumerate(tl.frames_) if i % 2 == 0]
    return finder.find(samples)


def test_guessed_views_disagreeing_about_a_preplaced_device_keep_the_deploy(res, tmp_path):
    stage_map = res.stage_map(res.find_stages("act56side_ex04#f#")[0])
    # Timeline 把菱形画在 SIDE[(5, 4)]：一种视角下它正落在翻板 (2, 1) 上，另一种落在空格 (1, 0) 上
    on_flip, on_free = (shift_onto(t, SIDE[(5, 4)], stage_map.tiles, stage_map.view) for t in [(2, 1), (1, 0)])

    def summary(events):
        return [(e.name[0].value, sorted((c.value, c.confidence) for c in e.location), e.flags) for e in events]

    flip_first = summary(find_flip(res, tmp_path / "a", [on_flip, on_free]))
    free_first = summary(find_flip(res, tmp_path / "b", [on_free, on_flip]))
    assert flip_first == free_first
    ((name, location, flags),) = flip_first
    assert name == "翻板" and Flag.UNCONFIRMED in flags  # 保留部署，列删除候选
    assert {t for t, _ in location} == {(2, 1), (1, 0)}
