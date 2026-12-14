"""朝向：合成的朝向选择 UI 画面（菱形、箭头、攻击范围高亮），以及经过草稿编译器的结果。"""

import cv2
import numpy as np
import pytest

from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.direction import arrow_scores, judge_direction, range_scores, rotate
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
    observation = DeploymentObservation(
        source=Source("sample.mp4"),
        battle=TimeSpan(12.0, 104.0),
        stage=Estimate((Candidate("act56side_ex04", 1.0),), evidence),
        difficulty=DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON),
        roster=(),
        initial_speed=SpeedState(1, evidence),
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


def detector(frame):
    if frame[0, 2, 0] != 1:
        return []
    x, y = SIDE[TILE]
    return [Box(round(x) - 30, round(y) + 20, 60, 60, 0.9)]


def find_deployment(tmp_path, diamond: bool = True) -> DeployEvent:
    geometry = StageGeometry([[{"buildableType": 2}] * 11 for _ in range(9)], SIDE, SIDE)
    finder = DeployFinder(FakeVideo(diamond), FakeReader(), detector, geometry, tmp_path, Identifier(Catalog()), ())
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
