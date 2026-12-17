"""部署确认与格子：合成的读数序列（扫描帧上的费用、剩余可放置角色、待部署区卡片）和合成画面经过 DeployFinder，
再编译成草稿、定稿。资源来自本地假上游（tests/fake_upstream.py）：凯尔希带召唤物 Mon3tr，另有同名干员 Mon3tr；
本关 tokenCards 有障碍物；突袭地图 3 列 2 行，(0, 0) 不可部署。"""

from dataclasses import dataclass, replace

import pytest
from test_deploy_direction import SIDE, canvas, with_diamond
from test_summon_flow import choose, deploy_event, draft_of, finalize, rejected

from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry, card_change
from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.pipeline import stage_devices, summons_of
from maavideo2copilot.analyze.screen import DRONE, Card, PanelText, Screen
from maavideo2copilot.draft.format import ACTION, FIELD
from maavideo2copilot.observation import Candidate, DeploySignals, Doubt, Flag, Unit, UnitKind
from maavideo2copilot.resources import open_resources


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


# ---- 待部署区卡片的变化 ----


def crate(count, cooldown=False):
    return Card(DRONE, 5, count, cooldown)


KALTSIT_CARD = Card("medic", 16, None, False)
BOX = (1150, 590, 1250, 710)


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
        # 同一张卡只是费用读不出或者费用被机制改变：不是卡片消失
        ((Card(DRONE, 0, 3, False, BOX),), (Card(DRONE, None, 3, False, BOX),), 0),
        ((Card(DRONE, 0, 3, False, BOX),), (Card(DRONE, 2, 3, False, BOX),), 0),
        ((Card(DRONE, 5, 3, False, BOX),), (Card(DRONE, None, 3, False, BOX),), 5),
        ((crate(5),), (crate(3),), 5),  # 数量只认减 1：×5 → ×3 是读错了
        # 冷却读不出（卡片主体大半在画面外）：读不出变成冷却、未冷却变成读不出，都不是进入冷却
        ((Card(DRONE, 5, 3, None),), (Card(DRONE, 5, 3, True),), 5),
        ((Card(DRONE, 5, 3, False),), (Card(DRONE, 5, 3, None),), 5),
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
        stage_devices(res.stage_level(stage_map.info)) if devices is None else devices,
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
    # 拖下去的那张卡记在部署事件上：拖卡前卡上的费用，证据是同一张前后对比图（没拍到开战前画面时比较难度用）
    assert event.card is not None and event.card.cost == 5 and event.card.evidence == cards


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
    assert event.location[0].value == (1, 0)
    drop = next(e for e in event.evidence if e.image == "deploy-01-drop.jpg")
    assert "[1, 0]" in drop.note and (tmp_path / drop.image).is_file()
    # 画面变化也可能是特效：只有这项证据时格子列为待确认项，候选排第一的是变了的格子
    (item,) = [p for p in draft_of(res, [event])["pending"] if p["pointer"] == "/actions/0/location"]
    assert item["candidates"][0]["value"] == [1, 0]


def test_tiles_from_the_drop_moment_or_the_detector_alone_stay_pending(res, tmp_path):
    """不变量：没有朝向选择界面时，只有放下时刻的画面变化、或者只靠检测器的格子，把握最多 0.85，低于草稿的格子阈值，
    按校准后的默认阈值仍然列为待确认项。"""
    detector_only = find(res, [Step("冻河", (20, 4), (2, 1), detected=True)], tmp_path / "a")
    drop_only = find(res, [crate_step((1, 0), changed=((1, 0),), cards=COUNT_DOWN)], tmp_path / "b")
    for events in (detector_only, drop_only):
        assert events[0].location[0].confidence == 0.85
        assert [p for p in draft_of(res, events)["pending"] if p["pointer"] == "/actions/0/location"]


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
    clue, tail = item["reason"].split("；", 1)
    # 三样确认线索都没有：格子上没检测到单位，卡片和“剩余可放置角色”也没变；后面说部署没有确认、要决定保留还是删除
    assert "检测器没有在格子上看到单位" in clue and "“剩余可放置角色”也没有看出变化" in clue
    assert "不能确定这次真的部署了" in tail and "保留还是删除" in tail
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
    # 说的是这个单位本身的攻击范围随朝向变化、要按视频填朝向，不给“无”这个选项
    assert "这个单位的攻击范围随朝向变化" in item["reason"] and "按视频填朝向" in item["reason"]
    assert '"None"' not in item["reason"]
    assert [c["value"] for c in item["candidates"]] == ["Up", "Right", "Down", "Left"]
    assert draft["copilot"]["actions"][2]["direction"] == "None"


# ---- 逐帧时间线：拖卡、放下的时机不按固定的步长，扫描帧按 scan 抽取 ----


@dataclass(frozen=True)
class F:
    """一帧的画面：机位、读数、面板，常规机位上变白的格子（white）和检测器框出的格子（boxes）。"""

    screen: Screen = Screen.BATTLE
    cost: int = 20
    remaining: int | None = None
    cards: tuple | None = None
    name: str | None = None
    icon: bool | None = None
    white: tuple = ()
    boxes: tuple = ()
    diamond: tuple[int, int] | None = None  # 侧视机位上朝向选择 UI 的菱形中心所在的格子
    green: bool = False  # 侧视机位上拿卡时可部署格的绿色高亮


def side(cost, name, icon=True, **kw):
    return F(Screen.BATTLE_SIDE, cost, name=name, icon=icon, **kw)


def timeline(*parts):
    """(帧数, F) 依次拼成时间线。"""
    return [f for n, f in parts for _ in range(n)]


class Timeline:
    """时间线同时当视频、画面读数和检测器用：帧号写在画面左上角的像素里。"""

    def __init__(self, frames, fps):
        self.frames_, self.fps, self.frame_count = frames, fps, len(frames)

    def time(self, index):
        return round(index / self.fps, 3)

    def frame(self, i):
        f, img = self.frames_[i], canvas()
        if f.screen == Screen.BATTLE:
            for tile in f.white:
                x, y = (round(v) for v in SCREEN[tile])
                img[y - 40 : y + 10, x - 20 : x + 20] = 255
        else:
            if f.green:
                img[200:500, 500:900] = (0, 200, 0)
            if f.diamond is not None:
                img = with_diamond(img, (f.diamond[0] + 4, f.diamond[1] + 3))
        img[0, 0] = (i % 256, i // 256, 7)
        return img

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, self.frame(i)

    def pick(self, indices):
        for i in sorted(set(indices)):
            yield i, self.frame(i)

    def at(self, img):
        return self.frames_[int(img[0, 0, 0]) + 256 * int(img[0, 0, 1])]

    def cost(self, img):
        return self.at(img).cost

    def side_panel(self, img):
        return self.at(img).screen == Screen.BATTLE_SIDE

    def summon_panel(self, img):
        return self.at(img).icon

    def panel(self, img):
        name = self.at(img).name
        return PanelText(Text(name, 0.99) if name else None, None, 60, ())

    def skill_stop(self, img, center):
        return getattr(self.at(img), "stop", False)  # 技能按钮显示 STOP：画面描述里带 stop 的才有

    def skill_ready(self, img, center):
        return getattr(self.at(img), "ready", False)  # 技能按钮显示 READY：画面描述里带 ready 的才有

    def detector(self, img):
        f = self.at(img)
        if f.screen != Screen.BATTLE:
            return []
        return [Box(round(SCREEN[t][0]) - 30, round(SCREEN[t][1]) + 20, 60, 60, 0.9) for t in f.boxes]


BARRICADE = Unit("路障", UnitKind.DEVICE, (0,))  # 0 费关卡装置


def finder_of(res, frames, tmp_path, fps=10.0, scan=2, roster=(), devices=(), preplaced=None):
    """(DeployFinder, 扫描帧)：时间线同时当视频、读数和检测器。"""
    tl = Timeline(frames, fps)
    tmp_path.mkdir(parents=True, exist_ok=True)
    stage_map = res.stage_map(res.find_stages("act56side_ex04#f#")[0])
    finder = DeployFinder(
        tl,
        tl,
        tl.detector,
        StageGeometry(stage_map.tiles, SCREEN, SCREEN),
        tmp_path,
        Identifier(res),
        tuple(roster),
        [*stage_devices(res.stage_level(stage_map.info)), BARRICADE, *devices],
        summons_of(res),
        preplaced or {},
    )
    samples = [
        Sample(i, i / fps, f.screen, f.cost, f.remaining, f.cards if f.screen == Screen.BATTLE else None)
        for i, f in enumerate(frames)
        if i % scan == 0
    ]
    return finder, samples


def run(res, frames, tmp_path, **kw):
    finder, samples = finder_of(res, frames, tmp_path, **kw)
    return finder.find(samples)


def names(events):
    return [e.name[0].value for e in events]


Z3, Z2 = (Card(DRONE, 0, 3, False),), (Card(DRONE, 0, 2, True),)


def test_a_card_change_confirms_only_the_drag_it_follows(res, tmp_path):
    # 先点看障碍物又取消（1.0–2.0 s），回到常规机位，再真拖路障（2.4–3.2 s）：之后 0 费卡的变化只属于第二段
    frames = timeline(
        (10, F(cost=12, cards=Z3)),
        (11, side(12, "障碍物")),
        (3, F(cost=12, cards=Z3)),
        (9, side(12, "路障")),
        (67, F(cost=12, cards=Z2)),
    )
    (event,) = run(res, frames, tmp_path)
    assert names([event]) == ["路障"] and event.video_time >= 2.4


def test_zero_cost_drop_just_before_the_battle_ends_is_confirmed_by_its_card(res, tmp_path):
    # 放下以后只剩两张常规机位画面就结算：发现和确认用同一份卡片读数
    frames = timeline(
        (24, F(cost=12, cards=Z3, remaining=7)),
        (15, side(12, "路障", remaining=7)),
        (5, F(cost=12, cards=Z2, remaining=7)),
    )
    (event,) = run(res, frames, tmp_path)
    assert Flag.UNCONFIRMED not in event.flags
    assert not [p for p in draft_of(res, [event], units=(BARRICADE,))["pending"] if p["kind"] == ACTION]


def test_card_whose_cost_was_not_read_does_not_confirm_a_deploy(res, tmp_path):
    cards = ((Card(DRONE, 5, 3, False, BOX),), (Card(DRONE, None, 3, False, BOX),))
    (event,) = find(res, [crate_step((1, 1), changed=((1, 1),), remaining=(8, 8), cards=cards)], tmp_path)
    assert Flag.UNCONFIRMED in event.flags
    zero = ((Card(DRONE, 0, 3, False, BOX),), (Card(DRONE, None, 3, False, BOX),))
    assert find(res, [Step("路障", (12, 12), (1, 1), cards=zero)], tmp_path / "b", devices=[BARRICADE]) == []


def test_unread_cost_of_the_same_named_operator_card_keeps_the_hint(res, tmp_path):
    kaltsit = Step("凯尔希", (20, 4), (2, 0), changed=((2, 0),), detected=True)
    strip = (Card("medic", None, None, False), Card(DRONE, 10, 1, False))
    mon3tr = Step("Mon3tr", (20, 10), (1, 1), changed=((1, 1),), icon=True, cards=(strip, strip[:1]))
    roster = ("凯尔希", "Mon3tr")
    events = find(res, [kaltsit, mon3tr], tmp_path, roster=roster)
    assert events[1].signals.operator_card_waiting is None
    assert any("Mon3tr" in h["message"] for h in draft_of(res, events, roster=roster)["hints"])


def test_drop_evidence_works_when_the_operator_has_few_free_tiles(res, tmp_path):
    # 冻河只能放两个远程位；凯尔希占了其中一个以后只剩 (2, 1)
    tocka = Step("冻河", (20, 4), (2, 1), changed=((2, 1),), remaining=(8, 7))
    (event,) = find(res, [tocka], tmp_path)
    assert event.location[0].value == (2, 1)
    kaltsit = Step("凯尔希", (20, 4), (2, 0), changed=((2, 0),), detected=True)
    assert find(res, [kaltsit, tocka], tmp_path / "b")[1].location[0].value == (2, 1)


def test_short_drag_between_two_scan_frames_is_still_found(res, tmp_path):
    # 30 fps、每 6 帧扫描一次：拖卡界面只在帧 37–40，两边的扫描帧（36、42）都是常规机位
    frames = timeline(
        (37, F(cost=20, cards=(crate(3),), remaining=8)),
        (4, side(20, "障碍物", remaining=8)),
        (200, F(cost=15, cards=(crate(2, True),), remaining=8, white=((1, 1),))),
    )
    (event,) = run(res, frames, tmp_path, fps=30.0, scan=6)
    assert names([event]) == ["障碍物"] and Flag.UNCONFIRMED not in event.flags


def test_effect_that_started_during_the_drag_is_not_written_as_the_tile(res, tmp_path):
    # 落点 a 上的棋子刚放下就消耗掉；b 的特效拖卡时就开始，一直留在比较的画面里
    a, b = (1, 1), (2, 0)
    frames = timeline(
        (40, F(cost=20, cards=(crate(3),))),
        (27, side(20, "障碍物")),
        (2, F(cost=18, cards=(crate(2, True),), white=(a, b))),
        (60, F(cost=18, cards=(crate(2, True),), white=(b,))),
    )
    (event,) = run(res, frames, tmp_path)
    assert a in [c.value for c in event.location]
    assert [p for p in draft_of(res, [event])["pending"] if p["pointer"] == "/actions/0/location"]


def test_a_device_can_be_placed_again_on_the_tile_of_an_earlier_one(res, tmp_path):
    # 第一枚放在不可部署的 (0, 0)，第二次拖卡前 1 秒还框得到它；第二枚只在 (0, 0) 有落地变化
    tile = (0, 0)
    frames = timeline(
        (20, F(cost=20, cards=(crate(10),))),
        (7, side(20, "障碍物")),
        (34, F(cost=15, cards=(crate(9),), white=(tile,), boxes=(tile,))),
        (9, F(cost=25, cards=(crate(9),))),
        (7, side(25, "障碍物")),
        (60, F(cost=20, cards=(crate(8),), white=(tile,))),
    )
    events = run(res, frames, tmp_path)
    assert [e.location[0].value for e in events] == [tile, tile]


def test_earlier_summon_panel_of_the_same_name_does_not_decide_the_operator(res, tmp_path):
    # 先看了召唤物 Mon3tr 的面板（8 张扫描帧），再拖干员 Mon3tr（3 张）；没找到朝向选择 UI，降 18、剩余减 1
    roster = ("凯尔希", "Mon3tr")
    frames = timeline(
        (40, F(cost=30, remaining=9)),
        (27, side(30, "凯尔希", icon=False, remaining=9)),
        (30, F(cost=14, remaining=8, white=((2, 0),), boxes=((2, 0),))),
        (30, F(cost=30, remaining=8, white=((2, 0),), boxes=((2, 0),))),
        (16, side(30, "Mon3tr", remaining=8)),
        (6, side(30, "Mon3tr", icon=False, remaining=8)),
        (60, F(cost=12, remaining=7, white=((2, 0), (2, 1)), boxes=((2, 0), (2, 1)))),
    )
    events = run(res, frames, tmp_path, roster=roster)
    assert names(events) == ["凯尔希", "Mon3tr"]
    assert [c.value for c in events[1].kind] == [UnitKind.OPERATOR]


def test_screen_readings_that_contradict_each_other_leave_the_category_to_the_user(res):
    # 面板图标说召唤物，费用降幅（18，干员 Mon3tr 的费用）和剩余可放置角色减 1 说干员：类别列为待确认项
    signals = DeploySignals(summon_panel=True, cost_drop=18, remaining_change=-1)
    panel = PanelText(Text("Mon3tr", 0.99), None, 60, ())
    identity = Identifier(res).identify([panel], False, summons_of(res)("凯尔希"), signals)
    assert {c.value for c in identity.kind} == {UnitKind.OPERATOR, UnitKind.SUMMON}


@pytest.mark.parametrize(
    ("kinds", "extra"),
    [
        ((UnitKind.OPERATOR, UnitKind.SUMMON), ()),
        ((UnitKind.SUMMON, UnitKind.DEVICE), (Unit("Mon3tr", UnitKind.DEVICE, (10,)),)),  # 同名、没有朝向的装置
    ],
)
def test_unsure_category_with_a_directional_summon_needs_a_real_direction(res, kinds, extra):
    mon3tr = replace(
        deploy_event("Mon3tr", (1, 1), direction=None, t=30.0, role=(Candidate("medic", 1.0),)),
        kind=tuple(Candidate(k, 0.5) for k in kinds),
    )
    events = [deploy_event("凯尔希", (2, 0)), mon3tr, deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=40.0)]
    units = (
        *summons_of(res)("凯尔希"),
        *stage_devices(res.stage_level(res.find_stages("act56side_ex04#f#")[0])),
        *extra,
    )
    draft = draft_of(res, events, units=units)
    (item,) = [p for p in draft["pending"] if p["pointer"] == "/actions/1/direction"]
    values = [c["value"] for c in item["candidates"]]
    assert values[:4] == ["Up", "Right", "Down", "Left"] and ("None" in values) == bool(extra)
    assert draft["copilot"]["actions"][2]["direction"] == "None"
    chosen = choose(draft, "summon")
    direction = next(p for p in chosen["pending"] if p["pointer"] == "/actions/1/direction")
    direction["chosen"] = "None"
    assert any("朝向不能写 None" in issue for issue in rejected(chosen))
    direction["chosen"] = "Left"
    assert finalize(chosen)["actions"][1]["direction"] == "Left"


def test_deleted_unconfirmed_deploy_does_not_decide_the_skill(res):
    first = replace(
        deploy_event("凯尔希", (2, 0), t=20.0), skill=(Candidate(1, 0.99),), flags=frozenset({Flag.UNCONFIRMED})
    )
    second = replace(deploy_event("凯尔希", (2, 1), t=40.0), skill=(Candidate(3, 0.99),))
    chosen = choose(draft_of(res, [first, second]))
    next(p for p in chosen["pending"] if p["pointer"] == "/actions/0")["chosen"] = "delete"
    copilot = finalize(chosen)
    assert copilot["opers"][0]["skill"] == 3 and len(copilot["actions"]) == 2


# ---- 预置装置和没有骤降的部署 ----
#
# 预置装置（tokenInsts）：指挥终端在 (1, 1)，翻板在 (2, 1)；翻板同时也是待部署区里的卡（tokenCards）。

TERMINAL = Unit("指挥终端", UnitKind.DEVICE, (5,))
FLIP = Unit("翻板", UnitKind.DEVICE, (3,))
PREPLACED = {(1, 1): TERMINAL, (2, 1): FLIP}
FLIP_CARDS = ((Card(DRONE, 3, 4, False),), (Card(DRONE, 3, 3, True),))
CRATE_CARDS = ((crate(10),), (crate(9, True),))


def drag(name, cost, diamond=None, remaining=(None, None), cards=(None, None), boxes=(), icon=True):
    """拖卡（或点开地图上的单位）：常规机位 2 秒，侧视机位 1.5 秒，放下后常规机位 4 秒。cost 是（前, 后）。"""
    return timeline(
        (20, F(cost=cost[0], remaining=remaining[0], cards=cards[0])),
        (15, side(cost[0], name, icon=icon, diamond=diamond, remaining=remaining[0])),
        (40, F(cost=cost[1], remaining=remaining[1], cards=cards[1], boxes=boxes)),
    )


def preplaced_run(res, frames, tmp_path):
    return run(res, frames, tmp_path, devices=[FLIP], preplaced=PREPLACED)


def test_opening_a_preplaced_device_is_not_a_deploy(res, tmp_path):
    # 点开指挥终端放技能：费用降 20，终端启动后检测器框出血条；面板名字是预置装置，又不是可部署单位
    frames = drag("指挥终端", (40, 20), diamond=(1, 1), boxes=((1, 1),))
    assert preplaced_run(res, frames, tmp_path) == []


def test_unread_name_on_a_preplaced_tile_with_remaining_up_is_not_a_deploy(res, tmp_path):
    frames = drag(None, (40, 20), diamond=(1, 1), remaining=(2, 3), boxes=((1, 1),))
    assert preplaced_run(res, frames, tmp_path) == []


def test_unread_name_on_a_preplaced_tile_without_signals_is_kept_for_deletion(res, tmp_path):
    (event,) = preplaced_run(res, drag(None, (40, 20), diamond=(1, 1), boxes=((1, 1),)), tmp_path)
    assert Flag.UNCONFIRMED in event.flags


@pytest.mark.parametrize("name", ["冻河", None])
def test_real_deploy_onto_a_flip_board_tile_is_kept(res, tmp_path, name):
    # 翻板上可以站干员：菱形中心落在翻板的格子上，剩余可放置角色减 1
    frames = drag(name, (20, 4), diamond=(2, 1), remaining=(8, 7), boxes=((2, 1),), icon=False)
    (event,) = preplaced_run(res, frames, tmp_path)
    assert Flag.UNCONFIRMED not in event.flags and event.location[0].value == (2, 1)


def test_name_of_both_a_card_and_a_preplaced_device_is_told_apart_by_tile_and_signals(res, tmp_path):
    # 只有点开的线索：菱形中心在同名预置装置（翻板）的格子上
    assert preplaced_run(res, drag("翻板", (20, 17), diamond=(2, 1)), tmp_path / "a") == []
    # 只有部署的线索：菱形中心在别的格子上，翻板的卡数量减 1
    (event,) = preplaced_run(res, drag("翻板", (20, 17), diamond=(1, 0), cards=FLIP_CARDS), tmp_path / "b")
    assert Flag.UNCONFIRMED not in event.flags
    # 两边的线索都有：保留部署，列删除候选
    (event,) = preplaced_run(res, drag("翻板", (20, 17), diamond=(2, 1), cards=FLIP_CARDS), tmp_path / "c")
    assert Flag.UNCONFIRMED in event.flags and event.doubts == {Doubt.PREPLACED_NAME}


def test_remaining_count_up_takes_away_the_detector_confirmation(res, tmp_path):
    (event,) = run(res, drag("冻河", (20, 4), diamond=(2, 1), remaining=(8, 9), boxes=((2, 1),), icon=False), tmp_path)
    assert event.signals.remaining_change == 1 and Flag.UNCONFIRMED in event.flags
    assert event.doubts == {Doubt.REMAINING_UP}


@pytest.mark.parametrize("on_last_side_frame", [False, True], ids=["after-the-drag", "on-the-last-side-frame"])
def test_a_cost_drop_soon_after_a_deploy_does_not_reuse_its_drag(res, tmp_path, on_last_side_frame):
    # 拖冻河放下（费用 20 → 4），0.6 秒后关卡又扣了 3 点费用：后一次骤降离拖卡界面不到 _DRAG_GAP，但那段拖卡已经
    # 在前一次骤降放下了，后一次骤降没有拖卡，不是部署。前一次骤降的读数可能正好读在拖卡界面的最后一帧上（放下的
    # 那一刻画面还是侧视机位），也算放下了
    held = 14 if on_last_side_frame else 15
    frames = timeline(
        (20, F(cost=20, remaining=8)),
        (held, side(20, "冻河", icon=False, diamond=(2, 1), remaining=8)),
        (15 - held, side(4, "冻河", icon=False, diamond=(2, 1), remaining=8)),
        (6, F(cost=4, remaining=7, boxes=((2, 1),))),
        (40, F(cost=1, remaining=7, boxes=((2, 1),))),
    )
    assert names(run(res, frames, tmp_path)) == ["冻河"]


@pytest.mark.parametrize(
    "cards",
    [CRATE_CARDS, ((crate(10),), (crate(10, True),))],
    ids=["count-down-and-cooldown", "cooldown-only"],
)
def test_deploy_at_the_cost_cap_is_found_by_its_card(res, tmp_path, cards):
    # 费用封顶在 99（或者部署时返还费用）：没有骤降，拖障碍物之后那张 5 费的卡数量减 1，或者只是进入冷却
    (event,) = run(res, drag("障碍物", (99, 99), cards=cards), tmp_path)
    assert event.name[0].value == "障碍物" and event.signals.cost_drop == 0
    assert Flag.UNCONFIRMED not in event.flags


def test_drag_split_by_an_unreadable_frame_is_one_deploy_with_the_cost_drop(res, tmp_path):
    # 拖卡中间夹着一帧读不出的画面：前半段侧视机位不属于骤降，卡片的变化仍是骤降那次部署的，不另算没有骤降的部署
    frames = timeline(
        (20, F(cost=20, cards=CRATE_CARDS[0])),
        (6, side(20, "障碍物")),
        (2, F(Screen.OTHER, cost=None)),
        (6, side(20, "障碍物")),
        (40, F(cost=15, cards=CRATE_CARDS[1])),
    )
    (event,) = run(res, frames, tmp_path)
    assert event.signals.cost_drop == 5


@pytest.mark.parametrize(
    ("name", "cards", "remaining"),
    [
        ("冻河", (CRATE_CARDS[0],) * 2, (None, None)),  # 点开场上的干员，卡片没有变化
        ("障碍物", (CRATE_CARDS[0],) * 2, (None, None)),  # 拖卡之后卡片没有变化
        ("凯尔希", CRATE_CARDS, (None, None)),  # 变的卡和面板上的单位费用对不上
        ("障碍物", CRATE_CARDS, (5, 6)),  # 剩余可放置角色加 1
        # 费用对得上、职业对不上：另一个职业的 5 费卡消失或者进入冷却
        ("障碍物", ((crate(10), Card("medic", 5, None, False)), (crate(10),)), (None, None)),
        (
            "障碍物",
            ((crate(10), Card("medic", 5, None, False)), (crate(10), Card("medic", 5, None, True))),
            (None, None),
        ),
    ],
)
def test_no_drop_without_a_matching_card_change_is_not_a_deploy(res, tmp_path, name, cards, remaining):
    assert run(res, drag(name, (99, 99), cards=cards, remaining=remaining, icon=False), tmp_path) == []


MEDIC16 = Card("medic", 16, None, False)


def card_note(event):
    return next(e.note for e in event.evidence if e.image.endswith("-cards.jpg"))


def test_no_drop_deploy_split_by_an_unreadable_frame_is_one_deploy(res, tmp_path):
    frames = timeline(
        (20, F(cost=99, cards=CRATE_CARDS[0])),
        (6, side(99, "障碍物")),
        (2, F(Screen.OTHER, cost=None)),
        (6, side(99, "障碍物")),
        (40, F(cost=99, cards=CRATE_CARDS[1])),
    )
    (event,) = run(res, frames, tmp_path)
    assert event.signals.cost_drop == 0 and Flag.UNCONFIRMED not in event.flags


STRIP = (crate(10), MEDIC16)


@pytest.mark.parametrize(
    "middle",
    [
        # 两段侧视机位之间只有读不出的画面
        ((6, side(99, "障碍物")), (2, F(Screen.OTHER, cost=None)), (6, side(99, "冻河", icon=False))),
        # 隔了 0.7 秒常规机位；第二次拖卡很快，只落在两张扫描帧之间（帧 35）
        ((8, side(99, "障碍物")), (7, F(cost=99, cards=(crate(9, True), MEDIC16))), (1, side(99, "冻河", icon=False))),
    ],
)
def test_no_drop_deploy_right_before_a_drop_deploy_stays_separate(res, tmp_path, middle):
    # 先在 99 费时放障碍物（没有骤降），紧接着拖冻河（费用降 16）：两次部署各有各的面板名字和卡片变化
    frames = timeline((20, F(cost=99, cards=STRIP)), *middle, (40, F(cost=83, cards=(crate(9, True),))))
    events = run(res, frames, tmp_path)
    assert [e.name[0].value for e in events] == ["障碍物", "冻河"]
    assert [e.signals.cost_drop for e in events] == [0, 16]
    assert card_note(events[0]) != card_note(events[1])


def test_unsure_preplaced_name_does_not_drop_a_real_deploy(res, tmp_path):
    # 拖卡前点过指挥终端：面板多数帧读作“指挥终端”，最后几帧才是障碍物；费用降 5，障碍物的卡数量减 1
    frames = timeline(
        (20, F(cost=20, cards=(crate(10),))),
        (10, side(20, "指挥终端")),
        (5, side(20, "障碍物")),
        (40, F(cost=15, cards=(crate(9, True),))),
    )
    (event,) = preplaced_run(res, frames, tmp_path)
    assert "障碍物" in [c.value for c in event.name]


# ---- 最终评审修复轮 ----


def test_unsure_preplaced_name_does_not_drop_a_real_deploy_at_the_cost_cap(res, tmp_path):
    # FR-1：和上一条一样先点过指挥终端，但费用一直是 99（没有骤降），只有 5 费障碍物的卡数量减 1
    frames = timeline(
        (20, F(cost=99, cards=(crate(10),))),
        (10, side(99, "指挥终端")),
        (5, side(99, "障碍物")),
        (40, F(cost=99, cards=(crate(9, True),))),
    )
    (event,) = preplaced_run(res, frames, tmp_path)
    assert "障碍物" in [c.value for c in event.name]
    # 只点开指挥终端、卡片没有对得上的变化：不生成部署
    clicked = timeline(
        (20, F(cost=99, cards=(crate(10),))),
        (15, side(99, "指挥终端")),
        (40, F(cost=99, cards=(crate(10),))),
    )
    assert preplaced_run(res, clicked, tmp_path / "b") == []


def test_dismissed_preplaced_device_does_not_take_the_card_change(res, tmp_path):
    # FR-2：先点开指挥终端，中间一张读不出的画面，再拖路障；费用一直是 99，0 费路障的卡 ×3 → ×2
    frames = timeline(
        (20, F(cost=99, cards=Z3)),
        (10, side(99, "指挥终端")),
        (2, F(Screen.OTHER, cost=None)),
        (10, side(99, "路障")),
        (40, F(cost=99, cards=Z2)),
    )
    assert names(preplaced_run(res, frames, tmp_path)) == ["路障"]


def test_rejected_select_does_not_cut_the_previous_deploy_short(res, tmp_path):
    # 费用降 5 放下障碍物，0.6 秒后点开场上的冻河（没有骤降、卡片和面板对不上，否决）；障碍物的卡数量减 1 这时才读到
    frames = timeline(
        (20, F(cost=20, cards=CRATE_CARDS[0])),
        (15, side(20, "障碍物")),
        (6, F(cost=15, cards=CRATE_CARDS[0])),
        (15, side(15, "冻河", icon=False)),
        (40, F(cost=15, cards=CRATE_CARDS[1])),
    )
    (event,) = run(res, frames, tmp_path)
    assert event.name[0].value == "障碍物"
    assert Flag.UNCONFIRMED not in event.flags and "×10 → ×9" in card_note(event)


def test_unconfirmed_candidate_of_a_deployed_operator_is_not_a_redeploy(res, tmp_path):
    first = drag("冻河", (20, 4), diamond=(2, 1), remaining=(8, 7), boxes=((2, 1),), icon=False)
    again = drag("冻河", (24, 8), diamond=(3, 1), remaining=(7, 7), icon=False)
    events = run(res, first + again, tmp_path)
    assert names(events) == ["冻河", "冻河"]
    assert Flag.UNCONFIRMED in events[1].flags and Flag.REDEPLOY not in events[1].flags
    assert events[1].doubts == {Doubt.NO_SIGNAL}
