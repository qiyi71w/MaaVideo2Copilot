"""移镜：合成的常规机位画面序列（整体平移、换到地图另一处、侧视机位、暂停、局部变化），按相机模型渲染的地面，
以及移镜后的部署经过 DeployFinder 和草稿编译器的结果。"""

import cv2
import numpy as np
import pytest
from test_deploy_direction import SIDE, TILE, Catalog, FakeReader, FakeVideo
from test_draft_compiler import compile_, observe

from maavideo2copilot.analyze.admission import SuspectedCut
from maavideo2copilot.analyze.camera import (
    Placement,
    ViewFrame,
    estimate_shift,
    find_moves,
    shift_hypotheses,
    thumbnail,
)
from maavideo2copilot.analyze.deploy import CameraSegment, DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.pipeline import cuts_outside_moves
from maavideo2copilot.analyze.projection import ground_point, screen_point, tile_centers, tile_world
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH, UnsupportedVideo
from maavideo2copilot.draft.compiler import VIEW_UNKNOWN_REASON
from maavideo2copilot.observation import Flag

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


def render(shift=(0.0, 0.0)) -> np.ndarray:
    """相机平移 shift 以后的常规机位画面：地面纹理按相机模型投影到画面上。"""
    rows, cols = len(TILES) + 20, len(TILES[0]) + 20

    def world(u, v):  # 纹理像素 -> 地面上的世界坐标
        return (u / _PX - cols / 2, rows / 2 - v / _PX, 0.0)

    corners = [(0, 0), (cols * _PX, 0), (cols * _PX, rows * _PX), (0, rows * _PX)]
    src = np.float32(corners)
    dst = np.float32([screen_point(VIEW, False, FRAME_WIDTH, FRAME_HEIGHT, world(*c), shift) for c in corners])
    return cv2.warpPerspective(TEXTURE, cv2.getPerspectiveTransform(src, dst), (FRAME_WIDTH, FRAME_HEIGHT))


def frames(images, start=0.0, step=0.2):
    """扫描帧：5 帧/秒。"""
    return [ViewFrame(k, round(start + k * step, 3), thumbnail(img)) for k, img in enumerate(images)]


BASE = render()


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
    result = find_moves(frames([BASE] * 6 + [moved] * 12))
    (move,) = result.moves
    assert (move.before.time, move.after.time) == (1.0, 1.2)
    assert move.returns_to is None and result.unsettled is None
    assert estimate_shift(BASE, moved, VIEW) == pytest.approx((1.5, 0.0), abs=0.05)
    # 竖直方向的平移也能解出；移镜前已经平移过时，在那个位置上再平移
    assert estimate_shift(BASE, render((0.4, -0.7)), VIEW) == pytest.approx((0.4, -0.7), abs=0.05)
    assert estimate_shift(moved, render((0.5, 0.3)), VIEW, (1.5, 0.0)) == pytest.approx((0.5, 0.3), abs=0.05)


def test_move_to_another_part_of_the_map_has_no_overlap_and_moving_back_is_recognized():
    other = render((20.0, 0.0))
    result = find_moves(frames([BASE] * 6 + [np.zeros_like(BASE)] * 4 + [other] * 12 + [BASE] * 12))
    away, back = result.moves
    assert away.returns_to is None and (away.before.time, away.after.time) == (1.0, 2.0)  # 中间变黑的画面不比较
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
    result = find_moves(frames([BASE] * 6 + middle + [BASE] * 6))
    assert result.moves == () and result.unsettled is None


def test_view_that_never_settles_is_reported():
    noise = [render((x, 0.0)) for x in np.arange(5.0, 12.0, 1.3)]  # 一直在变，彼此也对不上
    result = find_moves(frames([BASE] * 6 + noise))
    assert result.moves == () and result.unsettled is not None and result.unsettled.time == 1.2


def test_possible_cut_during_a_move_is_not_kept_as_a_cut():
    """准入只看读数：移镜时画面整体变了、击杀数又涨了，会找到一个可能剪辑。那是移镜，不在草稿里列核对型待确认项。"""
    sequence = frames([BASE] * 6 + [render((1.5, 0.0))] * 12 + [with_blob(render((1.5, 0.0)), 500)] * 12)
    (move,) = find_moves(sequence).moves
    during, later = SuspectedCut(5, 6, "移镜那一刻"), SuspectedCut(19, 20, "移镜以后")
    assert cuts_outside_moves([during, later], sequence, [move]) == [later]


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


# ---- 移镜后的部署 ----
# 合成视频见 test_deploy_direction：菱形中心在 SIDE[TILE]，冻河（远程位）。地图换成 30 列宽，相机平移 TRUTH 以后
# 格子 MOVED 的侧视机位格心正好落在菱形中心；按开局视角，菱形中心落在别的格子上。

MOVED = (22, 4)
_GROUND = ground_point(VIEW, True, FRAME_WIDTH, FRAME_HEIGHT, SIDE[TILE], tile_world(TILES, *MOVED)[2])
TRUTH = (tile_world(TILES, *MOVED)[0] - _GROUND[0], tile_world(TILES, *MOVED)[1] - _GROUND[1])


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


def test_deploy_after_a_move_uses_the_moved_view(tmp_path):
    opening = geometry((0.0, 0.0))
    (event,) = find(tmp_path / "a", opening)
    assert event.location[0].value != MOVED  # 开局视角下是别的格子
    (event,) = find(tmp_path / "b", geometry(TRUTH))
    assert event.location[0].value == MOVED and Flag.VIEW_UNKNOWN not in event.flags


def test_deploy_after_an_unestimated_move_is_pending_with_the_right_tile_among_candidates(tmp_path):
    (event,) = find(tmp_path, geometry(None))
    assert Flag.VIEW_UNKNOWN in event.flags
    assert MOVED in [c.value for c in event.location]
    (item,) = [p for p in compile_(observe([event]))["pending"] if p["pointer"] == "/actions/0/location"]
    assert VIEW_UNKNOWN_REASON in item["reason"]
    assert list(MOVED) in [c["value"] for c in item["candidates"]]


def test_unestimated_move_without_direction_ui_after_it_is_unsupported(tmp_path):
    with pytest.raises(UnsupportedVideo, match="镜头移动"):
        find(tmp_path, geometry(None), diamond=False)
