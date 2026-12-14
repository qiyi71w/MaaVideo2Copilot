"""部署确认与格子：合成的读数序列（扫描帧上的费用、剩余可放置角色、待部署区卡片）和合成画面经过 DeployFinder，
再编译成草稿、定稿。资源来自本地假上游（tests/fake_upstream.py）：凯尔希带召唤物 Mon3tr，另有同名干员 Mon3tr；
本关 tokenCards 有障碍物；突袭地图 3 列 2 行，(0, 0) 不可部署。"""

from dataclasses import dataclass

import pytest
from test_deploy_direction import SIDE, canvas
from test_summon_flow import choose, deploy_event, draft_of, finalize, rejected

from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry, card_change
from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.pipeline import stage_devices, summons_of
from maavideo2copilot.analyze.screen import DRONE, Card, PanelText, Screen
from maavideo2copilot.draft.compiler import UNCONFIRMED_REASON, UNIT_DIRECTION_REASON
from maavideo2copilot.draft.format import ACTION, FIELD
from maavideo2copilot.observation import Flag, Unit, UnitKind
from maavideo2copilot.resources import open_resources


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


# ---- 待部署区卡片的变化 ----


def crate(count, cooldown=False):
    return Card(DRONE, 5, count, cooldown)


KALTSIT_CARD = Card("medic", 16, None, False)


@pytest.mark.parametrize(
    ("before", "after", "amount", "note"),
    [
        ((KALTSIT_CARD, crate(10)), (KALTSIT_CARD, crate(9, True)), 5, "数量 ×10 → ×9"),
        ((crate(10),), (crate(10, True),), 4, "进入冷却"),  # 骤降前后回了 1 点费；角标没读出变化
        ((Card(DRONE, 10, 1, False), crate(3)), (crate(3),), 10, "卡片消失"),  # ×1 的 Mon3tr
        (
            (KALTSIT_CARD, crate(3)),
            (Card(DRONE, 10, 1, False), crate(3)),
            16,
            "卡片消失",
        ),  # 干员的卡，召唤物的卡随后出现
        ((Card(DRONE, 0, 3, False), crate(3)), (Card(DRONE, 0, 2, True), crate(3)), 0, "数量 ×3 → ×2"),
    ],
)
def test_the_dragged_card_changes(before, after, amount, note):
    assert card_change(before, after, amount).note == note


@pytest.mark.parametrize(
    ("before", "after", "amount"),
    [
        ((crate(10),), (crate(10),), 5),  # 没有变化
        ((KALTSIT_CARD, crate(10)), (KALTSIT_CARD, crate(9, True)), 16),  # 变的是别的卡（费用和降幅对不上）
        ((crate(10),), (crate(10), Card(DRONE, 10, 1, False)), 5),  # 只是多了一张卡
        ((crate(3),), (crate(2, True),), 0),  # 0 费部署只看 0 费的卡
        (None, (crate(9),), 5),  # 没读到卡片
    ],
)
def test_other_card_changes_do_not_count(before, after, amount):
    assert card_change(before, after, amount) is None


# ---- 合成的读数序列 ----
#
# 每一步 12 秒，10 帧/秒：帧 40–66 拖卡（侧视机位，dragged 为 False 时没有），67 起单位落地、费用降下来。
# 画面左上角的像素记录读数：(0,0) 费用，(0,1) 侧视机位，(0,2) 已落地，(0,3) 第几步。
# 落地以后常规机位画面上 changed 里的格子变成白色（放下那一刻的格子证据）；detected 时检测器在 tile 上看到单位。
# 剩余可放置角色和待部署区卡片直接写在扫描帧上（卡片只在常规机位读）。

FPS, FRAMES = 10.0, 120
DRAG, LANDED = 40, 67
SCREEN = {(c, r): SIDE[(c + 4, r + 3)] for c in range(3) for r in range(2)}


@dataclass(frozen=True)
class Step:
    name: str
    cost: tuple[int, int]  # 落地前、后的费用
    tile: tuple[int, int]
    changed: tuple[tuple[int, int], ...] = ()
    detected: bool = False
    remaining: tuple[int, int] | None = None
    cards: tuple[tuple[Card, ...], tuple[Card, ...]] | None = None
    icon: bool | None = None  # 信息面板上是不是召唤物图标
    dragged: bool = True


def frame(steps, i):
    n, j = divmod(i, FRAMES)
    step = steps[n]
    side = step.dragged and DRAG <= j < LANDED
    img = canvas()
    if not side and j >= LANDED:
        for tile in step.changed:
            x, y = (round(v) for v in SCREEN[tile])
            img[y - 40 : y + 10, x - 20 : x + 20] = 255
    img[0, 0] = (step.cost[1] if j >= LANDED else step.cost[0], 0, 0)
    img[0, 1] = (200 if side else 0, 0, 0)
    img[0, 2] = (1 if j >= LANDED else 0, 0, 0)
    img[0, 3] = (n, 0, 0)
    return img


class Video:
    fps = FPS

    def __init__(self, steps):
        self.steps = steps
        self.frame_count = FRAMES * len(steps)

    def time(self, index):
        return round(index / FPS, 3)

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, frame(self.steps, i)

    def frame(self, index):
        return frame(self.steps, index)


class Reader:
    def __init__(self, steps):
        self.steps = steps

    def cost(self, img):
        return int(img[0, 0, 0])

    def side_panel(self, img):
        return img[0, 1, 0] == 200

    def summon_panel(self, img):
        return self.steps[int(img[0, 3, 0])].icon

    def panel(self, img):
        return PanelText(Text(self.steps[int(img[0, 3, 0])].name, 0.99), None, 60, ())


def find(res, steps, tmp_path, devices=None, roster=()):
    def detector(img):
        step = steps[int(img[0, 3, 0])]
        if img[0, 2, 0] != 1 or not step.detected:
            return []
        x, y = SCREEN[step.tile]
        return [Box(round(x) - 30, round(y) + 20, 60, 60, 0.9)]

    tmp_path.mkdir(exist_ok=True)
    stage_map = res.stage_map(res.find_stages("act56side_ex04#f#")[0])
    finder = DeployFinder(
        Video(steps),
        Reader(steps),
        detector,
        StageGeometry(stage_map.tiles, SCREEN, SCREEN),
        tmp_path,
        Identifier(res),
        tuple(roster),
        stage_devices(res, stage_map.info) if devices is None else devices,
        summons_of(res),
    )
    samples = []
    for i in range(0, FRAMES * len(steps), 2):
        step, j = steps[i // FRAMES], i % FRAMES
        landed = j >= LANDED
        screen = Screen.BATTLE_SIDE if step.dragged and DRAG <= j < LANDED else Screen.BATTLE
        cards = step.cards[landed] if step.cards and screen == Screen.BATTLE else None
        remaining = step.remaining[landed] if step.remaining else None
        samples.append(Sample(i, i / FPS, screen, step.cost[landed], remaining, cards))
    return finder.find(samples)


def crate_step(tile, **kw):
    """拖一个障碍物（5 费）放到 tile；没有朝向选择界面，检测器框不出。"""
    return Step("障碍物", (20, 15), tile, **kw)


COUNT_DOWN = ((crate(10),), (crate(9, True),))


def test_card_count_down_confirms_a_deploy_the_detector_missed(res, tmp_path):
    (event,) = find(res, [crate_step((1, 1), changed=((1, 1),), cards=COUNT_DOWN)], tmp_path)
    assert event.name[0].value == "障碍物" and [c.value for c in event.kind] == [UnitKind.DEVICE]
    assert Flag.UNCONFIRMED not in event.flags
    cards = next(e for e in event.evidence if e.image == "deploy-01-cards.jpg")
    assert "×10 → ×9" in cards.note and (tmp_path / cards.image).is_file()


def test_remaining_count_down_confirms_a_deploy(res, tmp_path):
    (event,) = find(res, [Step("冻河", (20, 4), (2, 1), changed=((2, 1),), remaining=(8, 7))], tmp_path)
    assert event.name[0].value == "冻河"
    assert event.signals.remaining_change == -1 and Flag.UNCONFIRMED not in event.flags


def test_zero_cost_device_is_deployed_when_its_card_changes(res, tmp_path):
    barricade = Unit("路障", UnitKind.DEVICE, (0,))
    cards = ((Card(DRONE, 0, 3, False),), (Card(DRONE, 0, 2, True),))
    step = Step("路障", (12, 12), (1, 1), changed=((1, 1),), cards=cards)
    (event,) = find(res, [step], tmp_path, devices=[barricade])
    assert event.name[0].value == "路障" and event.signals.cost_drop == 0
    assert Flag.UNCONFIRMED not in event.flags
    # 卡片没有变化的拖卡（例如点开场上单位又关掉）不是部署
    unchanged = Step("路障", (12, 12), (1, 1), cards=(cards[0], cards[0]))
    assert find(res, [unchanged], tmp_path / "b", devices=[barricade]) == []


def test_tile_comes_from_the_drop_moment_without_direction_ui_or_detector(res, tmp_path):
    (event,) = find(res, [crate_step((1, 0), changed=((1, 0),), cards=COUNT_DOWN)], tmp_path)
    assert event.location[0].value == (1, 0) and event.location[0].confidence >= 0.9
    drop = next(e for e in event.evidence if e.image == "deploy-01-drop.jpg")
    assert "[1, 0]" in drop.note and (tmp_path / drop.image).is_file()


def test_detector_box_on_an_unchanged_tile_loses_to_the_drop_moment_for_devices(res, tmp_path):
    # 检测器误框在 (2, 1)（例如鼠标指针附近），放下前后变了的是 (1, 0)：关卡装置的格子取 (1, 0)
    step = crate_step((2, 1), changed=((1, 0),), detected=True, cards=COUNT_DOWN)
    (event,) = find(res, [step], tmp_path)
    assert event.location[0].value == (1, 0)
    assert (2, 1) not in [c.value for c in event.location]


def test_unit_on_undeployable_ground_keeps_its_tile(res, tmp_path):
    # 突袭地图的 (0, 0) 不可部署：召唤物和关卡装置的格子只要求在地图内（望的三技能会把棋子放到这种地面上）
    events = find(res, [crate_step((0, 0), changed=((0, 0),), cards=COUNT_DOWN)], tmp_path)
    assert events[0].location[0].value == (0, 0)
    copilot = finalize(choose(draft_of(res, events)))
    assert copilot["actions"][0]["location"] == [0, 0]


def test_undecided_tile_becomes_a_pending_item_that_blocks_finalize(res, tmp_path):
    events = find(res, [crate_step((1, 0), changed=((1, 0), (2, 0)), cards=COUNT_DOWN)], tmp_path)
    assert {c.value for c in events[0].location} == {(1, 0), (2, 0)}
    draft = draft_of(res, events)
    (item,) = [p for p in draft["pending"] if p["pointer"].endswith("/location")]
    assert item["kind"] == FIELD and {tuple(c["value"]) for c in item["candidates"]} == {(1, 0), (2, 0)}
    assert any("chosen 为 null" in issue for issue in rejected(draft))
    assert finalize(choose(draft))["actions"][0]["location"] in ([1, 0], [2, 0])


def test_drag_and_drop_without_any_confirmation_is_kept_as_an_operation_item(res, tmp_path):
    (event,) = find(res, [crate_step((1, 1), changed=((1, 1),))], tmp_path)
    assert Flag.UNCONFIRMED in event.flags
    draft = draft_of(res, [event])
    (item,) = [p for p in draft["pending"] if p["kind"] == ACTION]
    assert item["reason"] == UNCONFIRMED_REASON
    assert [c["value"] for c in item["candidates"]] == ["keep", "delete"]
    assert any("chosen 为 null" in issue for issue in rejected(draft))
    deleted = choose(draft)
    next(p for p in deleted["pending"] if p["kind"] == ACTION)["chosen"] = "delete"
    assert [a["type"] for a in finalize(deleted)["actions"]] == ["SkillDaemon"]


def test_units_appearing_without_a_drag_are_not_deployments(res, tmp_path):
    # 望的跟子、维什戴尔自动召唤的魂灵之影：画面上多了单位，但没有拖卡界面、不扣费，剩余可放置角色也不变
    follower = Step("棋子", (12, 12), (1, 1), changed=((1, 1),), detected=True, remaining=(7, 7), dragged=False)
    assert find(res, [follower], tmp_path) == []


def test_summon_icon_and_card_strip_feed_the_identity_signals(res, tmp_path):
    kaltsit = Step("凯尔希", (20, 4), (2, 0), changed=((2, 0),), detected=True)
    # 降 12：召唤物 Mon3tr 和干员 Mon3tr 的费用都对不上；面板上是召唤物图标，干员 Mon3tr 的卡还在待部署区
    strip = (Card("medic", 18, None, False), Card(DRONE, 10, 1, False))
    mon3tr = Step("Mon3tr", (20, 8), (1, 1), changed=((1, 1),), icon=True, cards=(strip, strip[:1]))
    _, event = find(res, [kaltsit, mon3tr], tmp_path)
    assert [c.value for c in event.kind] == [UnitKind.SUMMON]
    assert event.signals.summon_panel is True and event.signals.operator_card_waiting is True
    hints = draft_of(res, [event])["hints"]
    assert len(hints) == 1 and "画面上同名干员 Mon3tr 的卡这时还在待部署区" in hints[0]["message"]


def test_directional_summon_without_a_found_direction_ui_lists_the_four_directions(res):
    # Mon3tr 的攻击范围随朝向变化，部署时一定有朝向选择界面：没找到时朝向列为待确认项，不写“无”
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("Mon3tr", (1, 1), UnitKind.SUMMON, direction=None, t=30.0),
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, direction=None, t=40.0),
    ]
    draft = draft_of(res, events)
    (item,) = [p for p in draft["pending"] if p["pointer"] == "/actions/1/direction"]
    assert UNIT_DIRECTION_REASON in item["reason"]
    assert [c["value"] for c in item["candidates"]] == ["Up", "Right", "Down", "Left"]
    assert draft["copilot"]["actions"][2]["direction"] == "None"
