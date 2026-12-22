"""朝向：合成的朝向选择 UI 画面（菱形、箭头、攻击范围高亮），以及经过草稿编译器的结果。"""

import cv2
import numpy as np
import pytest

from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.direction import arrow_scores, judge_direction, range_scores, rotate
from maavideo2copilot.analyze.direction_ui import find_direction_ui
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText, Screen
from maavideo2copilot.draft import compile_draft
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    DeploymentObservation,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Direction,
    Estimate,
    Evidence,
    Flag,
    Source,
    SpeedState,
    TimeSpan,
)
from maavideo2copilot.resources import Operator, Skill

UP, RIGHT, DOWN, LEFT = Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT

# 合成的侧视机位格心：11 列 9 行，干员在 (5, 4)。
SIDE = {(c, r): (200.0 + 90 * c, 100.0 + 70 * r) for c in range(11) for r in range(9)}
TILE = (5, 4)
CENTER = SIDE[TILE]
# 攻击范围（按朝右给出）：前方三格宽、两格深，前后不对称，旋转后四个方向各不相同。
WIDE = ((0, 0), (1, -1), (1, 0), (1, 1), (2, -1), (2, 0), (2, 1))
AHEAD = ((0, 0), (1, 0))  # 只有正前方一格
UNIT = {RIGHT: (1, 0), UP: (0, -1), LEFT: (-1, 0), DOWN: (0, 1)}  # 画面坐标，y 向下
WHITE, ORANGE = (255, 255, 255), (0, 120, 255)


def canvas() -> np.ndarray:
    return np.full((720, 1280, 3), 40, np.uint8)


def with_diamond(img: np.ndarray, tile=TILE) -> np.ndarray:
    """朝向选择 UI 的白色菱形，画在攻击范围高亮的上面。"""
    img = img.copy()
    cx, cy = SIDE[tile]
    diamond = np.array([(cx + 170, cy), (cx, cy - 140), (cx - 170, cy), (cx, cy + 140)], np.int32)
    cv2.polylines(img, [diamond], True, WHITE, 2)
    return img


def reference(tile=TILE) -> np.ndarray:
    """菱形刚出现、还没选方向的画面：只有白色菱形的四条边。"""
    return with_diamond(canvas(), tile)


def with_arrow(img: np.ndarray, direction: Direction, scale: float = 1.0, tile=TILE) -> np.ndarray:
    """在菱形 direction 那个角上画发亮的箭头；scale 缩小箭头（例如被鼠标指针盖住一部分）。"""
    img = img.copy()
    ux, uy = UNIT[direction]
    cx, cy = SIDE[tile]
    tip = (cx + ux * 190, cy + uy * 190)
    arm = 45 * scale
    pts = [
        (tip[0] - ux * arm - uy * arm, tip[1] - uy * arm - ux * arm),
        tip,
        (tip[0] - ux * arm + uy * arm, tip[1] - uy * arm + ux * arm),
    ]
    cv2.polylines(img, [np.array(pts, np.int32)], False, WHITE, 10)
    return img


def with_tiles(img: np.ndarray, tiles) -> np.ndarray:
    """在这些格子上画橙色的攻击范围高亮。"""
    img = img.copy()
    for tile in tiles:
        x, y = SIDE[tile]
        cv2.rectangle(img, (round(x) - 14, round(y) - 14), (round(x) + 14, round(y) + 14), ORANGE, -1)
    return img


def with_range(img: np.ndarray, offsets, direction: Direction, tile=TILE) -> np.ndarray:
    """在攻击范围朝 direction 时覆盖的格子上画橙色高亮（不含干员自己的格子）。"""
    covered = [(tile[0] + dx, tile[1] + dy) for dx, dy in (rotate(o, direction) for o in offsets if tuple(o) != (0, 0))]
    return with_tiles(img, covered)


def chosen_frame(arrow: Direction, highlight: Direction | None = None, offsets=WIDE) -> np.ndarray:
    img = canvas() if highlight is None else with_range(canvas(), offsets, highlight)
    return with_arrow(with_diamond(img), arrow)


def judge(frames, ranges=(WIDE,), tile=TILE):
    return judge_direction(reference(tile), frames, SIDE[tile], tile, SIDE, ranges)


def values(candidates):
    return [c.value for c in candidates]


def compile_direction(direction):
    """一次部署的朝向候选经过草稿编译器，返回 (作业里的朝向, 朝向的待确认项或 None)。"""
    evidence = (Evidence("deploy-01-direction.jpg", "朝向选择 UI", 18.0),)
    event = DeployEvent(
        video_time=18.0,
        name=(Candidate("冻河", 0.99),),
        skill=(Candidate(2, 0.99),),
        elite=(Candidate(2, 0.97),),
        location=(Candidate(TILE, 0.99),),
        direction=direction,
        evidence=evidence,
    )
    return compile_event(event)


def compile_event(event):
    """一次部署经过草稿编译器，返回 (作业里的朝向, 朝向的待确认项或 None)。"""
    observation = DeploymentObservation(
        source=Source("sample.mp4"),
        battle=TimeSpan(12.0, 104.0),
        stage=Estimate((Candidate("act56side_ex04", 1.0),), event.evidence),
        difficulty=DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON),
        roster=(),
        initial_speed=SpeedState(1, event.evidence),
        speed_toggles=(),
        deployments=(event,),
        battle_end=Evidence("battle-end.jpg", "结算", 104.0),
    )
    draft = compile_draft(observation, {"maa": "a" * 40, "gamedata": "b" * 40}, "v6.7.0")
    pending = [p for p in draft["pending"] if p["pointer"] == "/actions/0/direction"]
    return draft["copilot"]["actions"][0]["direction"], (pending[0] if pending else None)


@pytest.mark.parametrize("direction", [UP, RIGHT, DOWN, LEFT])
def test_arrow_sector_gives_each_direction(direction):
    scores = arrow_scores(with_arrow(reference(), direction), reference(), CENTER)
    assert max(scores, key=scores.get) == direction
    result = judge([with_arrow(reference(), direction)] * 4, ranges=())
    assert result.candidates == (Candidate(direction, 1.0),)
    assert compile_direction(result.candidates) == (direction.value, None)


@pytest.mark.parametrize("direction", [UP, RIGHT, DOWN, LEFT])
def test_attack_range_rotation_matches_each_direction(direction):
    # 预期覆盖的格子直接写出来，不经过被测的 rotate()
    expected = {
        RIGHT: [(6, 3), (6, 4), (6, 5), (7, 3), (7, 4), (7, 5)],
        UP: [(4, 3), (5, 3), (6, 3), (4, 2), (5, 2), (6, 2)],
        LEFT: [(4, 3), (4, 4), (4, 5), (3, 3), (3, 4), (3, 5)],
        DOWN: [(4, 5), (5, 5), (6, 5), (4, 6), (5, 6), (6, 6)],
    }
    scores = range_scores(with_tiles(reference(), expected[direction]), reference(), TILE, SIDE, [WIDE])
    assert max(scores, key=scores.get) == direction
    assert scores[direction] > 0.9
    assert all(s < 0.5 for d, s in scores.items() if d != direction)
    # 箭头和范围高亮一致：只给这一个方向，不列为待确认项
    result = judge([chosen_frame(direction, direction)] * 4)
    assert result.range_direction == direction
    assert compile_direction(result.candidates) == (direction.value, None)


def test_rotation_keeps_forward_and_side_offsets_consistent():
    assert [rotate((1, 0), d) for d in (RIGHT, UP, LEFT, DOWN)] == [(1, 0), (0, -1), (-1, 0), (0, 1)]
    assert [rotate((0, 1), d) for d in (RIGHT, UP, LEFT, DOWN)] == [(0, 1), (1, 0), (0, -1), (-1, 0)]


def test_arrow_and_range_disagree_becomes_pending_with_both_directions():
    result = judge([chosen_frame(UP, RIGHT)] * 4)
    assert result.range_direction == RIGHT
    direction, pending = compile_direction(result.candidates)
    assert pending is not None
    assert {UP.value, RIGHT.value} <= {c["value"] for c in pending["candidates"]}
    assert pending["candidates"][0]["value"] == UP.value  # 箭头为主
    assert direction == UP.value


def test_arrow_without_enough_margin_becomes_pending_with_both_sectors():
    # 两个扇区都新增了亮白像素（例如鼠标指针停在另一个角上），分不开
    frame = with_arrow(with_arrow(reference(), LEFT), UP, scale=0.8)
    result = judge([frame] * 4, ranges=())
    _, pending = compile_direction(result.candidates)
    assert pending is not None
    assert {UP.value, LEFT.value} <= {c["value"] for c in pending["candidates"]}


def test_arrow_never_chosen_becomes_pending_without_candidates():
    result = judge([reference()] * 6)
    assert result.candidates == () and result.chosen == ()
    direction, pending = compile_direction(result.candidates)
    assert direction is None
    assert pending is not None and pending["candidates"] == []


def with_floor(img: np.ndarray) -> np.ndarray:
    """菱形左半边铺上中等亮度的地面（取消提示的黑底要压在比它亮的画面上才看得出是新出现的）。"""
    img = img.copy()
    cx, cy = CENTER
    img[round(cy) - 150 : round(cy) + 60, round(cx) - 230 : round(cx) - 40] = 120
    return img


def with_prompt(img: np.ndarray, box, glow: bool = False) -> np.ndarray:
    """“拖回中心区域取消”提示：近黑底，上面是白色文字（这里画成横线）；glow 时提示外面还有一圈没排除掉的亮边。"""
    img = img.copy()
    x0, y0, x1, y1 = box
    if glow:
        cv2.rectangle(img, (x0 - 12, y0 - 12), (x1 + 12, y1 + 12), WHITE, 3)
    img[y0:y1, x0:x1] = 0
    for y in range(y0 + 3, y1 - 2, 5):
        cv2.line(img, (x0 + 4, y), (x1 - 4, y), WHITE, 2)
    return img


# 菱形左角左上方、落在 Left 扇区里的取消提示；位置按 99560 蓝毒那次部署（提示外接框相对格心约 x -230…-77、y -152…-5）
LEFT_CORNER_PROMPT = (round(CENTER[0]) - 220, round(CENTER[1]) - 90, round(CENTER[0]) - 80, round(CENTER[1]) + 10)
# 菱形左上方的取消提示（112109 维什戴尔那次部署：选的是 Left，提示在左角上方）
UPPER_LEFT_PROMPT = (round(CENTER[0]) - 200, round(CENTER[1]) - 115, round(CENTER[0]) - 70, round(CENTER[1]) - 85)


def test_cancel_prompt_next_to_the_left_corner_is_not_read_as_left():
    # 选的是 Up，箭头只有一部分落在扇区里；方向选定后左角旁边出现取消提示，提示里的白字比 Up 箭头多得多。
    # 不排除提示时会读成把握很高的 Left（99560 蓝毒那次部署的 Left 520、Up 134）
    ref = with_floor(reference())
    frame = with_prompt(with_arrow(ref, UP, scale=0.4), LEFT_CORNER_PROMPT)
    result = judge_direction(ref, [frame] * 4, CENTER, TILE, SIDE, ())
    assert result.candidates[0] == Candidate(UP, 1.0)
    assert compile_direction(result.candidates) == (UP.value, None)


def test_left_arrow_is_still_read_with_the_cancel_prompt_above_it():
    ref = with_floor(reference())
    frame = with_prompt(with_arrow(ref, LEFT), UPPER_LEFT_PROMPT)
    result = judge_direction(ref, [frame] * 4, CENTER, TILE, SIDE, ())
    assert result.candidates == (Candidate(LEFT, 1.0),)
    assert compile_direction(result.candidates) == (LEFT.value, None)


def test_left_evidence_hugging_the_cancel_prompt_is_capped_and_pending():
    # 提示外面一圈亮边没被排除，Left 扇区的新增像素几乎都贴着提示；真正的 Up 箭头被盖住了一大半
    ref = with_floor(reference())
    frame = with_prompt(with_arrow(ref, UP, scale=0.4), LEFT_CORNER_PROMPT, glow=True)
    result = judge_direction(ref, [frame] * 4, CENTER, TILE, SIDE, ())
    assert result.candidates[0].value == LEFT
    assert result.candidates[0].confidence <= 0.5
    _, pending = compile_direction(result.candidates)
    assert pending is not None and UP.value in {c["value"] for c in pending["candidates"]}


def test_frames_before_the_cancel_prompt_appears_are_not_votes():
    # 选定方向之前，鼠标指针停在菱形下方，新增的亮白像素也够得上“已选定”；选定 Left 时左上方出现取消提示。
    # 不管提示出现以前的帧，否则 8 帧对 1 帧会读成把握很高的 Down（111215 第 2 次部署就是这样）
    ref = with_floor(reference())
    cursor = with_arrow(ref, DOWN, scale=0.6)
    chosen = with_prompt(with_arrow(ref, LEFT), UPPER_LEFT_PROMPT)
    result = judge_direction(ref, [cursor] * 8 + [chosen], CENTER, TILE, SIDE, ())
    assert result.candidates == (Candidate(LEFT, 1.0),)
    assert result.chosen == (8,)
    # 一直没检出提示（例如提示在画面外）：照常用全部帧
    unprompted = judge_direction(ref, [with_arrow(ref, LEFT)] * 3, CENTER, TILE, SIDE, ())
    assert unprompted.candidates == (Candidate(LEFT, 1.0),)


def test_darkening_away_from_the_left_corner_or_only_for_a_moment_does_not_start_the_vote():
    # 选定之前，画面右上角一块变暗（远离菱形）一直都在，第 3 帧菱形左上方还闪过一下像提示的暗块；都不算选定了方向，
    # 只有持续到最后的提示才算。否则会从第 0 帧起投票，读成把握很高的 Down（07 评审 S-07-I2）
    ref = with_floor(reference())
    ref[40:80, 1050:1090] = 120
    cursor = with_arrow(ref, DOWN, scale=0.6)
    cursor[40:80, 1050:1090] = 0
    flash = with_prompt(cursor, UPPER_LEFT_PROMPT)
    chosen = with_prompt(with_arrow(ref, LEFT), UPPER_LEFT_PROMPT)
    frames = [cursor] * 2 + [flash] + [cursor] * 5 + [chosen] * 2
    result = judge_direction(ref, frames, CENTER, TILE, SIDE, ())
    assert result.chosen == (8, 9)
    assert compile_direction(result.candidates) == (LEFT.value, None)


@pytest.mark.parametrize(
    ("size", "found"),
    [
        ((340, 280), True),  # 原型视频上的常见尺寸
        ((434, 432), True),  # 离镜头近的格子、选定方向以后（99560 蓝毒放在 [7,7]）
        ((500, 460), True),  # 离镜头更近的格子：高过 440、宽过 480，形状仍是菱形
        ((560, 480), True),
        ((290, 438), False),  # 一样高但窄得多：竖直线条拟合出来的，不是菱形
        ((434, 470), False),  # 高过 _TALL、比真菱形窄
        ((560, 380), False),  # 宽过 _WIDE、扁得多：横向的特效和格子边线
        ((690, 600), False),  # 形状像菱形，但超出上限
    ],
)
def test_direction_ui_size_limits(size, found):
    w, h = size
    cx, cy = 640, 360
    img = canvas()
    diamond = np.array([(cx + w // 2, cy), (cx, cy - h // 2), (cx - w // 2, cy), (cx, cy + h // 2)], np.int32)
    cv2.polylines(img, [diamond], True, WHITE, 2)
    ui = find_direction_ui(img)
    assert (ui is not None) == found
    if found:
        assert abs(ui.center[0] - cx) < 3 and abs(ui.center[1] - cy) < 3


@pytest.mark.parametrize(("shear", "found"), [(0.0, True), (0.4, False)])
def test_large_diamond_must_be_symmetric(shear, found):
    # 离镜头近的大菱形左右对称。格子边线拼出的四边形宽高比可能也对，但上下两个顶点错开得多（这里横向错开宽度的 0.35）
    w, h = 520, 450
    cx, cy = 640, 360
    img = canvas()
    corners = [(w / 2, 0), (0, -h / 2), (-w / 2, 0), (0, h / 2)]
    quad = np.array([(cx + x + shear * y, cy + y) for x, y in corners], np.int32)
    cv2.polylines(img, [quad], True, WHITE, 2)
    assert (find_direction_ui(img) is not None) == found


def test_default_range_preview_while_dragging_is_not_a_chosen_frame():
    # 菱形出现后、选定方向前，画面上还留着默认朝向（这里是 Right）的范围预览，但没有箭头
    preview = with_range(reference(), WIDE, RIGHT)
    assert judge([preview] * 5).candidates == ()
    frames = [preview] * 5 + [chosen_frame(UP, UP)] * 3
    result = judge(frames)
    assert result.chosen == (5, 6, 7)
    assert result.range_direction == UP
    assert compile_direction(result.candidates) == (UP.value, None)


# 冻河的合成数据：精英 0、1、2 的攻击范围各不相同。
RANGES = {"r0": AHEAD, "r1": WIDE, "r2": ((0, 0), (2, 0), (3, 0))}  # 精英 2 只打前方第二、三格


class Catalog:
    def operator_names(self):
        return ["冻河"]

    def operators(self, name):
        return [Operator("char_a", "冻河", "RANGED", "", ("r0", "r1", "r2"))] if name == "冻河" else []

    def skills(self, char_id):
        return [Skill("s1", "冰河之息"), Skill("s2", "寒潮")]

    def max_levels(self, char_id):
        return (50, 80, 90)

    def attack_range(self, range_id):
        return RANGES[range_id]


def test_unknown_elite_tries_every_phase_range():
    identifier = Identifier(Catalog())
    unknown = identifier.identify([PanelText(Text("冻河", 0.99), Text("寒潮", 0.99), None, ())] * 3)
    assert unknown.elite == ()
    assert identifier.attack_ranges(unknown, ()) == (AHEAD, WIDE, RANGES["r2"])
    # 画面上是精英 2 的范围朝 Up，只有它能解释这片高亮；箭头朝 Right，两路不一致要列为待确认项
    frames = [with_arrow(with_diamond(with_range(canvas(), RANGES["r2"], UP)), RIGHT)] * 3
    result = judge(frames, ranges=identifier.attack_ranges(unknown, ()))
    assert result.range_direction == UP
    _, pending = compile_direction(result.candidates)
    assert pending is not None and {UP.value, RIGHT.value} <= {c["value"] for c in pending["candidates"]}
    # 精英化读得出时只用那个阶段的范围
    known = identifier.identify([PanelText(Text("冻河", 0.99), Text("寒潮", 0.99), 85, ())] * 3)
    assert values(known.elite) == [2]
    assert identifier.attack_ranges(known, ()) == (RANGES["r2"],)


def test_uncertain_operator_skips_range_cross_check():
    identifier = Identifier(Catalog())
    unsure = identifier.identify([PanelText(Text("冻", 0.6), Text("寒潮", 0.99), None, ())] * 3)
    assert identifier.attack_ranges(unsure, ()) == ()


def test_range_cut_by_map_edge_still_tells_directions_apart():
    # 干员在左边第二列，范围是周围八格加正前方第二格。朝 Left 时第二格出了地图，剩下的格子是朝 Right 时的子集；
    # 画面上范围朝 Right，多出来的那一格要让范围高亮判成 Right。
    tile = (1, 4)
    shape = (*((f, s) for f in (-1, 0, 1) for s in (-1, 0, 1)), (2, 0))
    highlight = with_diamond(with_range(canvas(), shape, RIGHT, tile), tile)
    scores = range_scores(highlight, reference(tile), tile, SIDE, [shape])
    assert max(scores, key=scores.get) == RIGHT
    # 箭头误判成 Left 时两路不一致，朝向列为待确认项，候选里有 Right
    result = judge([with_arrow(highlight, LEFT, tile=tile)] * 3, ranges=(shape,), tile=tile)
    assert result.range_direction == RIGHT
    _, pending = compile_direction(result.candidates)
    assert pending is not None
    assert {LEFT.value, RIGHT.value} <= {c["value"] for c in pending["candidates"]}


@pytest.mark.parametrize("odd_first", [True, False])
def test_arrow_follows_the_majority_of_chosen_frames(odd_first):
    # 两帧 Up 略胜（另一个角上也有亮白干扰），一帧只有 Right：逐帧投票 Up 二比一
    mixed = with_arrow(with_arrow(reference(), UP), RIGHT, scale=0.9)
    scores = arrow_scores(mixed, reference(), CENTER)
    assert scores[UP] > scores[RIGHT] > 0.8 * scores[UP]
    odd = with_arrow(reference(), RIGHT)
    frames = [odd, mixed, mixed] if odd_first else [mixed, mixed, odd]
    direction, pending = compile_direction(judge(frames, ranges=()).candidates)
    assert direction == UP.value
    assert pending is not None and RIGHT.value in {c["value"] for c in pending["candidates"]}


# 部署识别的合成视频：10 帧/秒。帧 0–39 常规机位，40–59 拖卡（侧视机位，默认朝 Right 的范围预览，还没有菱形），
# 60–61 菱形刚出现，62–66 方向选定（箭头和范围高亮都朝 Up），67 起干员落地、费用从 20 降到 5。
# 画面左上角的像素记录 HUD 读数：(0,0) 费用，(0,1) 侧视机位的信息面板，(0,2) 常规机位上干员在 TILE。
FPS = 10.0
DRAG, DIAMOND, CHOSEN, LANDED, FRAMES = 40, 60, 62, 67, 120


def deploy_frame(i: int, diamond: bool = True) -> np.ndarray:
    side = DRAG <= i < LANDED
    if not side:
        img = canvas()
    elif i >= CHOSEN and diamond:
        img = with_arrow(with_diamond(with_range(canvas(), RANGES["r2"], UP)), UP)
    else:
        img = with_range(canvas(), WIDE, RIGHT)
        if i >= DIAMOND and diamond:
            img = with_diamond(img)
    img[0, 0] = (20 if i < LANDED else 5, 0, 0)
    img[0, 1] = (200 if side else 0, 0, 0)
    img[0, 2] = (1 if i >= LANDED else 0, 0, 0)
    return img


class FakeVideo:
    fps = FPS
    frame_count = FRAMES

    def __init__(self, diamond: bool):
        self.diamond = diamond

    def time(self, index):
        return round(index / FPS, 3)

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, FRAMES)):
            yield i, deploy_frame(i, self.diamond)

    def frame(self, index):
        return deploy_frame(index, self.diamond)


class FakeReader:
    def cost(self, frame):
        return int(frame[0, 0, 0])

    def side_panel(self, frame):
        return frame[0, 1, 0] == 200

    def summon_panel(self, frame):
        return False  # 冻河的面板上是职业图标

    def panel(self, frame):
        return PanelText(Text("冻河", 0.99), Text("寒潮", 0.99), 85, ())

    def skill_stop(self, frame, center):
        return False  # 技能按钮从不显示 STOP：这里只测点选高亮的投票

    def skill_ready(self, frame, center):
        return False  # 技能按钮从不显示 READY：这里只测点选高亮的投票


def detector(frame):
    if frame[0, 2, 0] != 1:
        return []
    x, y = SIDE[TILE]
    return [Box(round(x) - 30, round(y) + 20, 60, 60, 0.9)]


def find_deployment(tmp_path, diamond: bool = True, reader=None, catalog=None) -> DeployEvent:
    geometry = StageGeometry([[{"buildableType": 2}] * 11 for _ in range(9)], SIDE, SIDE)
    identifier = Identifier(catalog or Catalog())
    finder = DeployFinder(FakeVideo(diamond), reader or FakeReader(), detector, geometry, tmp_path, identifier, ())
    samples = [
        Sample(i, i / FPS, Screen.BATTLE_SIDE if DRAG <= i < LANDED else Screen.BATTLE, 20 if i < LANDED else 5)
        for i in range(0, FRAMES, 2)
    ]
    (event,) = finder.find(samples)
    return event


def test_deploy_window_locates_reference_and_ignores_drag_preview(tmp_path):
    event = find_deployment(tmp_path)
    assert event.location[0].value == TILE
    assert event.direction == (Candidate(UP, 1.0),)
    shot = next(e for e in event.evidence if e.image == "deploy-01-direction.jpg")
    assert (tmp_path / shot.image).is_file()
    assert CHOSEN / FPS <= shot.video_time < LANDED / FPS


def test_deploy_without_direction_ui_still_has_a_side_view_screenshot(tmp_path):
    event = find_deployment(tmp_path, diamond=False)
    assert event.location[0].value == TILE
    assert event.direction == ()
    shot = next((e for e in event.evidence if e.image == "deploy-01-direction.jpg"), None)
    assert shot is not None and (tmp_path / shot.image).is_file()
    assert "没找到朝向选择 UI" in shot.note
    assert DRAG / FPS <= shot.video_time < LANDED / FPS


class TwoDeploysVideo(FakeVideo):
    """同一名干员部署、离场后在同一格再部署一次：合成视频重复两遍。"""

    frame_count = 2 * FRAMES

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, deploy_frame(i % FRAMES, self.diamond)

    def frame(self, index):
        return deploy_frame(index % FRAMES, self.diamond)


def test_second_deployment_of_the_same_operator_is_flagged_as_redeploy(tmp_path):
    geometry = StageGeometry([[{"buildableType": 2}] * 11 for _ in range(9)], SIDE, SIDE)
    video = TwoDeploysVideo(True)
    finder = DeployFinder(video, FakeReader(), detector, geometry, tmp_path, Identifier(Catalog()), ())
    samples = [
        Sample(
            i,
            i / FPS,
            Screen.BATTLE_SIDE if DRAG <= i % FRAMES < LANDED else Screen.BATTLE,
            20 if i % FRAMES < LANDED else 5,
        )
        for i in range(0, video.frame_count, 2)
    ]
    first, second = finder.find(samples)
    assert first.name[0].value == second.name[0].value == "冻河"
    assert Flag.REDEPLOY not in first.flags
    assert Flag.REDEPLOY in second.flags


# 攻击范围旋转对称的干员（例如重装的 0-1、术师的 x-1）：合成数据里各精英阶段都是自己和上下左右四格。
CROSS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


class SymmetricCatalog(Catalog):
    """塞雷娅：各精英阶段的攻击范围旋转对称；facing 表示技能或天赋和朝向有关（改用的范围不对称、说明里有方向）。"""

    def __init__(self, facing=False):
        self.facing = facing

    def operator_names(self):
        return ["塞雷娅"]

    def operators(self, name):
        return [Operator("char_s", "塞雷娅", "RANGED", "TANK", ("cross",) * 3)] if name == "塞雷娅" else []

    def attack_range(self, range_id):
        return {"cross": CROSS, **RANGES}[range_id]

    def skills_use_facing(self, char_id):
        return self.facing


def symmetric_panels(name="塞雷娅", score=0.99):
    return [PanelText(Text(name, score), Text("寒潮", 0.99), 85, ())] * 3


class SymmetricReader(FakeReader):
    def panel(self, frame):
        return symmetric_panels()[0]


def test_rotation_symmetric_operator_is_not_asked_for_a_direction(tmp_path):
    # 没找到朝向选择 UI，朝向没有候选：干员的攻击范围旋转对称，朝向不影响执行，写 Right，不列待确认项
    event = find_deployment(tmp_path, diamond=False, reader=SymmetricReader(), catalog=SymmetricCatalog())
    assert event.direction == () and event.direction_free
    shot = next(e for e in event.evidence if e.image == "deploy-01-direction.jpg")
    assert "旋转下完全相同" in shot.note
    assert compile_event(event) == (RIGHT.value, None)
    # 找到了朝向选择 UI：写箭头指的方向
    (tmp_path / "ui").mkdir()
    event = find_deployment(tmp_path / "ui", reader=SymmetricReader(), catalog=SymmetricCatalog())
    assert event.direction_free and compile_event(event) == (UP.value, None)


def test_a_skill_or_talent_that_uses_facing_makes_the_direction_matter(tmp_path):
    identifier = Identifier(SymmetricCatalog(facing=True))
    assert not identifier.direction_free(identifier.identify(symmetric_panels()), ())
    # 读不出朝向时照常列为待确认项，证据说明里不说“朝向不影响执行”
    event = find_deployment(tmp_path, diamond=False, reader=SymmetricReader(), catalog=SymmetricCatalog(facing=True))
    assert not event.direction_free
    shot = next(e for e in event.evidence if e.image == "deploy-01-direction.jpg")
    assert "朝向不影响执行" not in shot.note
    assert compile_event(event)[1] is not None


def test_an_operator_that_is_not_settled_is_never_direction_free():
    identifier = Identifier(SymmetricCatalog())
    assert not identifier.direction_free(identifier.identify(symmetric_panels("塞雷", 0.6)), ())
    # 拍到了编队界面、干员不在编队名单里：名字不算定下来，朝向仍要问
    assert not identifier.direction_free(identifier.identify(symmetric_panels()), ("冻河",))
    # 冻河的攻击范围不对称
    assert not Identifier(Catalog()).direction_free(Identifier(Catalog()).identify(symmetric_panels("冻河")), ())


class SelectVideo:
    """点开冻河的侧视画面（帧 100–139，10 帧/秒）：100–123 有朝向选择菱形和朝右的攻击范围高亮，124–139 只有菱形
    （高亮淡掉或被挡住）。画面左上角 (0,1) 记录侧视机位的信息面板。"""

    fps, frame_count = FPS, 200

    def time(self, index):
        return round(index / FPS, 3)

    def frame(self, index):
        img = with_range(canvas(), RANGES["r2"], RIGHT) if 100 <= index < 124 else canvas()
        img = with_diamond(img)
        img[0, 1] = (200, 0, 0)
        return img

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, self.frame(i)

    def pick(self, indices):
        for i in sorted(set(indices)):
            yield i, self.frame(i)


def test_select_highlight_votes_over_every_sampled_frame_not_just_the_last_ones(tmp_path):
    # 20 张采样帧都找得到朝向选择界面：前 12 张高亮朝右，后 8 张看不清。全部投票是朝右（只看最后几帧会给不出方向）
    geometry = StageGeometry([[{"buildableType": 2}] * 11 for _ in range(9)], SIDE, SIDE)
    finder = DeployFinder(SelectVideo(), FakeReader(), detector, geometry, tmp_path, Identifier(Catalog()), ())
    event = DeployEvent(
        video_time=5.0,
        name=(Candidate("冻河", 0.99),),
        skill=(),
        elite=(),
        location=(Candidate(TILE, 0.99),),
        direction=(Candidate(RIGHT, 0.6), Candidate(UP, 0.45)),
        evidence=(Evidence("deploy-01-panel.jpg", "部署", 5.0),),
    )
    read = finder._read_select(list(range(100, 140)), [event], 1)
    assert read is not None and read.select.deploy == 0 and read.select.direction == RIGHT
