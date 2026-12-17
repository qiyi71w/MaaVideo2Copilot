"""点选场上单位、技能就绪和释放、后续证据：合成的读数序列经过 DeployFinder 和 analyze.skills。
资源来自本地假上游（tests/fake_upstream.py）。"""

import json
import weakref
from dataclasses import dataclass, replace

import cv2
import pytest
from fake_upstream import _phases, gamedata_files, maa_files
from test_deploy_confirm import BARRICADE, PREPLACED, SCREEN, TERMINAL, F, Timeline, drag, finder_of, side, timeline
from test_draft_compiler import cands, compile_, deploy, evidence, observe

from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry, available_since
from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.identity import Identifier, Identity
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.pipeline import follow_up, stage_devices, summons_of
from maavideo2copilot.analyze.screen import DRONE, Card, PanelText, Screen
from maavideo2copilot.analyze.skills import (
    ACTIVE,
    IDLE,
    READY,
    Mechanics,
    SelectRead,
    Span,
    active_onsets,
    associate,
    lookback_windows,
    merge_marker_reads,
    ready_spans,
    revise,
    skill_events,
    skill_stops,
)
from maavideo2copilot.observation import (
    Candidate,
    Direction,
    Evidence,
    ReleaseBasis,
    SkillInfo,
    SkillTrigger,
    UnitKind,
    UnitSelect,
)
from maavideo2copilot.resources import GAMEDATA, MAA, open_resources
from maavideo2copilot.resources import upstream as up


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


# ---- 点选场上单位 ----


def test_side_panel_of_a_unit_on_the_field_is_a_select_not_a_deploy(res, tmp_path):
    # 部署冻河（费用降 16，剩余可放置角色减 1）；之后点开场上的冻河（没有骤降，卡片和剩余可放置角色都不变），
    # 再拖了凯尔希的卡又放回去（凯尔希不在场上）
    frames = drag("冻河", (20, 4), diamond=(2, 1), remaining=(8, 7), boxes=((2, 1),), icon=False) + timeline(
        (15, side(4, "冻河", icon=False, remaining=7)),
        (30, F(cost=4, remaining=7, boxes=((2, 1),))),
        (15, side(4, "凯尔希", icon=False, remaining=7)),
        (30, F(cost=4, remaining=7, boxes=((2, 1),))),
    )
    finder, samples = finder_of(res, frames, tmp_path)
    events = finder.find(samples)
    assert [e.name[0].value for e in events] == ["冻河"]
    (read,) = finder.selects(samples, events)
    select = read.select
    assert select.deploy == 0 and select.name[0].value == "冻河"
    assert (select.start, select.end) == (7.6, 8.8)  # 第一张和最后一张扫描到的侧视机位画面
    assert select.evidence and "冻河" in select.evidence[0].note


def test_two_units_opened_back_to_back_are_two_selects(res, tmp_path):
    # 点开冻河放技能，一帧常规机位后又点开凯尔希：扫描帧（每 2 帧一张）全落在侧视机位上，逐帧分成两次点选
    frames = timeline(
        (10, F(cost=4)),
        (3, side(4, "冻河", icon=False)),
        (1, F(cost=4)),
        (3, side(4, "凯尔希", icon=False)),
        (10, F(cost=4)),
    )
    finder, samples = finder_of(res, frames, tmp_path)
    events = [deploy(0.1, "冻河"), deploy(0.2, "凯尔希", location=(2, 1))]
    reads = finder.selects(samples, events)
    assert [(r.select.deploy, r.select.start, r.select.end) for r in reads] == [(0, 1.0, 1.2), (1, 1.4, 1.6)]


@pytest.mark.parametrize(
    ("green", "diamond", "selected"),
    [(True, None, False), (False, None, True), (True, (0, 0), True)],
    ids=["picked-card", "field-unit", "field-unit-on-green-map"],
)
def test_side_panel_with_the_deploy_highlight_is_a_picked_card_not_a_select(res, tmp_path, green, diamond, selected):
    # 场上有两个路障（分不清点的是哪一个也算点选）。30 秒拿起路障的卡又放回去：侧视机位和面板都和点开场上的路障
    # 一样，但地图上是拿卡时可部署格的绿色高亮，也没有点选的菱形，不算点开场上单位。地图本身有大片绿色、但找到了
    # 点选菱形的，仍是点开场上单位
    frames = g_frames((300, normal()), (7, g_side(10, "路障", green=green, diamond=diamond)), (100, normal()))
    finder, samples, _ = skill_finder(res, frames, tmp_path)
    finder.units = list(finder.devices)
    device = cands((UnitKind.DEVICE, 1.0))
    events = [replace(deploy(t, "路障", location=tile), kind=device) for t, tile in ((10.0, (0, 0)), (20.0, (1, 0)))]
    reads = finder.selects(samples, events)
    assert [(r.select.deploy, r.select.start) for r in reads] == ([(None, 30.0)] if selected else [])


def test_select_goes_to_the_unit_of_that_name_still_on_the_field():
    events = [deploy(10.0, "冻河", location=(0, 0)), deploy(20.0, "凯尔希", location=(1, 0))]
    assert associate(events, 25.0, "冻河") == [0]
    assert associate(events, 15.0, "凯尔希") == []  # 还没部署
    # 同一名干员又部署了一次（之前的撤退没认出来）：干员同时只在场一个，取后一次
    again = [*events, deploy(30.0, "冻河", location=(2, 1))]
    assert associate(again, 35.0, "冻河") == [2]
    # 冻河那一格后来部署了凯尔希：冻河已经离场，面板上的冻河（例如拖出卡又放回）不是场上的它
    replaced = [deploy(10.0, "冻河", location=(0, 0)), deploy(20.0, "凯尔希", location=(0, 0))]
    assert associate(replaced, 25.0, "冻河") == []


def test_select_goes_to_a_unit_whose_unsure_name_had_the_panel_name_as_a_candidate():
    unsure = deploy(10.0, "塔露拉", operator=cands(("塔露拉", 0.5), ("冻河", 0.4)), location=(0, 0))
    assert associate([unsure], 25.0, "冻河") == [0]
    # 读得准的名字不会因为候选里有它就对上
    sure = deploy(10.0, "塔露拉", operator=cands(("塔露拉", 0.95), ("冻河", 0.01)), location=(0, 0))
    assert associate([sure], 25.0, "冻河") == []
    # 两个都可能：都返回，调用方不猜
    other = deploy(12.0, "凯尔希", operator=cands(("凯尔希", 0.5), ("冻河", 0.4)), location=(1, 0))
    assert associate([unsure, other], 25.0, "冻河") == [0, 1]


# ---- 技能就绪标记和释放 ----


def blinking(start, stop, step=0.4):
    """start 到 stop 之间闪烁的就绪标记：就绪和没有标记交替。"""
    n = round((stop - start) / step)
    return [(round(start + k * step, 3), READY if k % 2 == 0 else IDLE) for k in range(n)]


def readings(*parts):
    return [r for part in parts for r in part]


def idle(start, stop, step=0.4, cls=IDLE):
    return [(round(start + k * step, 3), cls) for k in range(round((stop - start) / step))]


def select_at(start, end, d=0):
    return UnitSelect(start, end, d, cands(("塔露拉", 0.99)), cands((2, 0.99)), None, evidence(start, "点选"))


MANUAL = (SkillInfo(1, SkillTrigger.MANUAL), SkillInfo(2, SkillTrigger.MANUAL))
CHARGED = (SkillInfo(1, SkillTrigger.MANUAL), SkillInfo(2, SkillTrigger.MANUAL, charges=3))


def operator(skills=MANUAL):
    return replace(deploy(18.0, "塔露拉"), skills=skills)


def test_blinking_marker_is_one_ready_span_and_a_single_read_is_noise():
    rs = readings(idle(20.0, 24.0), blinking(24.0, 28.0), idle(28.0, 30.0), [(30.0, READY)], idle(30.4, 34.0))
    # 最后一次读到就绪是 27.2 秒，之后第一张别的读数（27.6 秒）算标记消失
    assert ready_spans(rs) == [Span(24.0, 27.2, 27.6, 5)]
    # 到观察结束一直在：没有消失时刻
    assert ready_spans(readings(idle(20.0, 22.0), blinking(22.0, 26.0))) == [Span(22.0, 25.2, None, 5)]


def test_marker_read_once_counts_only_when_the_unit_was_opened_right_then():
    # 作者一看到标记就点开放了技能：标记只在一张扫描帧上读到
    rs = readings(idle(20.0, 24.0), [(24.0, READY)], idle(24.4, 30.0))
    (event,) = skill_events([operator()], [select_at(24.2, 24.4)], {0: rs})
    assert (event.ready_start, event.released) == (24.0, 24.4)
    # 没有点开：只读到一次的就绪是误读
    assert skill_events([operator()], [], {0: rs}) == []


def test_select_inside_a_ready_span_followed_by_the_marker_vanishing_is_a_release():
    rs = readings(idle(20.0, 24.0), blinking(24.0, 28.0), idle(28.0, 34.0, cls=ACTIVE))
    (event,) = skill_events([operator()], [select_at(27.0, 27.5)], {0: rs})
    assert (event.trigger, event.ready_start, event.ready_end, event.released) == (
        SkillTrigger.MANUAL,
        24.0,
        27.6,
        27.5,
    )
    assert event.select == 0 and not event.unsure and event.gives_cost is False


def test_ready_marker_without_a_select_is_not_a_release():
    rs = readings(idle(20.0, 24.0), blinking(24.0, 32.0))
    (event,) = skill_events([operator()], [], {0: rs})
    assert (event.ready_start, event.ready_end, event.released, event.select) == (24.0, None, None, None)


def test_select_that_took_the_unit_away_is_a_retreat_not_a_release():
    rs = readings(idle(20.0, 24.0), blinking(24.0, 28.0), idle(28.0, 34.0))
    (event,) = skill_events([operator()], [select_at(27.0, 27.5)], {0: rs}, left=lambda k: True)
    assert event.released is None


def test_marker_staying_after_a_select_is_unsure_only_when_the_skill_can_hold_more_charges():
    rs = readings(idle(20.0, 24.0), blinking(24.0, 34.0))
    (event,) = skill_events([operator(CHARGED)], [select_at(27.0, 27.5)], {0: rs})
    assert event.unsure and event.released is None and event.select == 0
    # 只能充能一次：标记还在就是没放
    (event,) = skill_events([operator()], [select_at(27.0, 27.5)], {0: rs})
    assert not event.unsure and event.released is None and event.select is None


def test_auto_skill_gets_one_event_at_the_deploy_with_its_cost_gain():
    auto = operator((SkillInfo(2, SkillTrigger.AUTO, gives_cost=True),))
    (event,) = skill_events([auto], [], {})
    assert (event.trigger, event.ready_start, event.ready_end, event.released, event.gives_cost) == (
        SkillTrigger.AUTO,
        18.0,
        None,
        None,
        True,
    )


# ---- 后续证据 ----


def read_of(name=None, skill=None, direction=None, t=40.0):
    """之后点开这名单位时读到的内容。"""
    identity = Identity(name or (), skill or (), (), (), None)
    select = UnitSelect(t, t + 1.0, 0, name or (), skill or (), direction, (Evidence("select-01.jpg", "点选", t),))
    return SelectRead(select, identity)


def infos(identity):
    return MANUAL


def test_unsure_name_is_replaced_by_a_later_panel_read_with_its_evidence():
    event = deploy(18.0, "塔露拉", operator=cands(("塔露拉", 0.5), ("冻河", 0.4)))
    revised = revise(event, [read_of(name=cands(("冻河", 0.99)), skill=cands((1, 0.99)))], {}, infos, ())
    assert revised.name == cands(("冻河", 0.99)) and revised.skill == cands((1, 0.99)) and revised.skills == MANUAL
    assert revised.evidence[-1].image == "select-01.jpg"
    # 读得准的名字不改
    sure = deploy(18.0, "塔露拉")
    assert revise(sure, [read_of(name=cands(("冻河", 0.99)))], {}, infos, ()).name == sure.name


def test_unsure_skill_is_replaced_by_the_skill_read_on_a_later_panel():
    event = replace(deploy(18.0, "塔露拉"), skill=cands((2, 0.5), (1, 0.45)))
    assert revise(event, [read_of(skill=cands((1, 0.99)))], {}, infos, ()).skill == cands((1, 0.99))


def test_ready_marker_rules_out_auto_and_passive_skill_candidates():
    skills = (SkillInfo(1, SkillTrigger.AUTO), SkillInfo(2, SkillTrigger.MANUAL), SkillInfo(3, SkillTrigger.PASSIVE))
    event = replace(deploy(18.0, "塔露拉"), skill=cands((1, 0.5), (2, 0.3), (3, 0.2)), skills=skills)
    assert revise(event, (), {}, infos, (), manual_seen=True).skill == (Candidate(2, 1.0),)


def test_unsure_tile_is_settled_by_detector_boxes_after_the_deploy():
    event = deploy(18.0, "塔露拉", location=(1, 1))
    event = replace(event, location=cands(((1, 1), 0.5), ((2, 1), 0.45)))
    assert revise(event, (), {(1, 1): 0.0, (2, 1): 0.8}, infos, ()).location == (Candidate((2, 1), 0.95),)
    # 两个候选格都常被框到：不改
    assert revise(event, (), {(1, 1): 0.5, (2, 1): 0.8}, infos, ()).location == event.location


def test_unsure_direction_is_settled_by_the_range_highlight_of_a_later_select():
    # 箭头拿不准（两个方向差得不多），之后点开时攻击范围高亮也指向最可能的方向：定下来
    event = deploy(18.0, "塔露拉", direction=cands((Direction.UP, 0.6), (Direction.RIGHT, 0.45)))
    revised = revise(event, [read_of(direction=Direction.UP)], {}, infos, ())
    assert revised.direction == (Candidate(Direction.UP, 0.95),)
    assert revised.evidence[-1].image == "select-01.jpg"
    # 高亮指向别的方向：分不出谁对，不改
    for other in (Direction.RIGHT, Direction.DOWN):
        assert revise(event, [read_of(direction=other)], {}, infos, ()).direction == event.direction


def test_select_after_which_the_marker_stayed_is_not_a_release_even_if_a_later_select_was_a_retreat():
    # 就绪期间先点开看了一眼（标记还在），快到 34 秒时点开撤退（标记随单位消失）：没有释放
    rs = readings(blinking(24.0, 34.0), idle(34.0, 40.0))
    selects = [select_at(25.0, 25.4), select_at(33.5, 33.9)]
    events = skill_events([operator()], selects, {0: rs}, left=lambda k: k == 1)
    assert [e.released for e in events] == [None]
    oper = compiled([operator()], selects, events)["copilot"]["opers"][0]
    assert oper["skill_usage"] == 0 and not items_at(compiled([operator()], selects, events), "/opers/0/skill_usage")
    # 同样的点选，单位还在、标记随即消失：那次是释放
    (event,) = skill_events([operator()], selects[1:], {0: rs})
    assert event.released == 33.9


def test_highlight_fills_an_empty_direction_as_a_guess_that_is_still_asked():
    event = deploy(18.0, "塔露拉", direction=())
    revised = revise(event, [read_of(direction=Direction.UP)], {}, infos, ())
    assert [c.value for c in revised.direction] == [Direction.UP]
    assert items_at(compiled([revised], [], []), "/actions/0/direction")
    # 已有可靠的箭头读数、和高亮冲突：不改，仍然提问
    arrow = deploy(18.0, "塔露拉", direction=cands((Direction.RIGHT, 0.6), (Direction.UP, 0.4)))
    assert revise(arrow, [read_of(direction=Direction.UP)], {}, infos, ()).direction == arrow.direction


@pytest.mark.parametrize("trigger", [SkillTrigger.AUTO, SkillTrigger.PASSIVE])
def test_settled_auto_or_passive_skill_is_not_asked_even_when_the_marker_is_unreadable(trigger):
    event = replace(deploy(18.0, "塔露拉"), skill=cands((1, 0.99)), skills=(SkillInfo(1, trigger), MANUAL[1]))
    draft = compiled([event], [], [], unread=(0,))
    assert draft["copilot"]["opers"][0]["skill_usage"] == 0 and not items_at(draft, "/opers/0/skill_usage")
    # 手动技能、或者几技能还没定（可能是手动的）时，看不出放没放仍然要问
    manual = replace(event, skill=cands((2, 0.99)))
    assert items_at(compiled([manual], [], [], unread=(0,)), "/opers/0/skill_usage")
    mixed = replace(event, skill=cands((1, 0.5), (2, 0.4)))
    assert items_at(compiled([mixed], [], [], unread=(0,)), "/opers/0/skill_usage")


def compiled(events, selects, skill_events_, unread=()):
    obs = replace(
        observe(events), selects=tuple(selects), skill_events=tuple(skill_events_), skill_unread=tuple(unread)
    )
    return compile_(obs)


def items_at(draft, pointer):
    return [p for p in draft["pending"] if p["pointer"] == pointer]


# ---- 合成时间线走 follow_up：头顶就绪标记和面板技能名 ----

FPS = 10.0
TEXAS = (SkillInfo(1, SkillTrigger.AUTO, gives_cost=True), SkillInfo(2, SkillTrigger.MANUAL, gives_cost=True))


@dataclass(frozen=True)
class G(F):
    marker: str = IDLE  # 常规机位上在场单位头顶的就绪标记
    skill: str | None = None  # 侧视机位面板上的技能名
    stop: bool = False  # 侧视机位面板上的技能按钮显示 STOP（技能正在持续）
    ready: bool = False  # 侧视机位面板上的技能按钮显示 READY（技力满了）


def normal(**kw):
    return G(cost=10, **kw)


def g_side(cost, name, skill=None, **kw):
    return G(Screen.BATTLE_SIDE, cost, name=name, icon=False, skill=skill, **kw)


def g_frames(*parts):
    return [f for n, f in parts for _ in range(n)]


class SkillTimeline(Timeline):
    def panel(self, img):
        f = self.at(img)
        return PanelText(Text(f.name, 0.99) if f.name else None, Text(f.skill, 0.99) if f.skill else None, 60, ())

    def classify(self, img, boxes):
        f = self.at(img)
        return [f.marker if f.screen == Screen.BATTLE else None] * len(boxes)


def skill_finder(res, frames, tmp_path, devices=(), preplaced=None):
    tl = SkillTimeline(frames, FPS)
    tmp_path.mkdir(parents=True, exist_ok=True)
    stage_map = res.stage_map(res.find_stages("act56side_ex04#f#")[0])
    finder = DeployFinder(
        tl,
        tl,
        tl.detector,
        StageGeometry(stage_map.tiles, SCREEN, SCREEN),
        tmp_path,
        Identifier(res),
        (),
        [*stage_devices(res.stage_level(stage_map.info)), BARRICADE, *devices],
        summons_of(res),
        preplaced or {},
    )
    samples = [
        Sample(i, i / FPS, f.screen, f.cost, f.remaining, f.cards if f.screen == Screen.BATTLE else None)
        for i, f in enumerate(frames)
        if i % 2 == 0
    ]
    return finder, samples, tl


def follow(res, frames, tmp_path, events):
    finder, samples, tl = skill_finder(res, frames, tmp_path)
    finder.units = list(finder.devices)  # 没跑 find：面板也要认得出本关的关卡装置
    f = follow_up(finder, samples, events, tl.classify)
    return f.deployments, f.selects, f.skill_events, f.unread


def test_later_clear_panel_fixes_a_wrong_top_name(res, tmp_path):
    frames = g_frames((300, normal(boxes=((0, 0),))), (7, g_side(10, "冻河")), (100, normal(boxes=((0, 0),))))
    wrong = deploy(10.0, "塔露拉", operator=cands(("塔露拉", 0.5), ("冻河", 0.4)), location=(0, 0))
    events, selects, skills, unread = follow(res, frames, tmp_path, [wrong])
    assert [s.deploy for s in selects] == [0]
    assert events[0].name[0].value == "冻河" and events[0].evidence[-1] == selects[0].evidence[0]
    assert not items_at(compiled(events, selects, skills, unread), "/actions/0/name")
    # 两个单位都可能是面板上的这一个：谁都不改
    other = deploy(20.0, "凯尔希", operator=cands(("凯尔希", 0.5), ("冻河", 0.4)), location=(1, 0))
    events, selects, *_ = follow(res, frames, tmp_path / "b", [wrong, other])
    assert [e.name[0].value for e in events] == ["塔露拉", "凯尔希"] and [s.deploy for s in selects] == [None]


def test_panel_of_a_unit_that_already_left_does_not_touch_it(res, tmp_path):
    # 冻河那一格后来部署了凯尔希；30 秒面板上又是冻河（拖出卡又放回）
    frames = g_frames((300, normal()), (7, g_side(10, "冻河", "sk_char_9102_tocka_1")), (100, normal()))
    tocka = replace(deploy(10.0, "冻河", location=(0, 0)), skill=cands((2, 0.5), (1, 0.4)))
    events, selects, *_ = follow(res, frames, tmp_path, [tocka, deploy(20.0, "凯尔希", location=(0, 0))])
    assert selects == [] and events[0].skill == tocka.skill


def test_hidden_select_settles_the_skill_and_rules_out_the_auto_candidate(res, tmp_path):
    # 德克萨斯：一技能自动、二技能手动。20.0 秒只扫到一次就绪；20.1 秒（没扫描）点开，面板上是二技能
    frames = g_frames(
        (200, normal(boxes=((0, 0),))),
        (1, normal(boxes=((0, 0),), marker=READY)),
        (1, g_side(10, "德克萨斯", "剑雨 v1")),
        (100, normal(boxes=((0, 0),))),
    )
    texas = replace(deploy(10.0, "德克萨斯", location=(0, 0)), skill=cands((1, 0.5), (2, 0.4)), skills=TEXAS)
    events, selects, skills, unread = follow(res, frames, tmp_path, [texas])
    assert [(e.trigger, e.released) for e in skills] == [(SkillTrigger.MANUAL, 20.1)]
    assert events[0].skill[0].value == 2
    draft = compiled(events, selects, skills, unread)
    assert not items_at(draft, "/opers/0/skill")
    assert draft["copilot"]["opers"][0]["skill"] == 2


class CountingTimeline(SkillTimeline):
    """记下同时还活着的画面最多有几张：读一帧时数一数之前给出的画面还有几张没被释放。"""

    def __init__(self, frames, fps):
        super().__init__(frames, fps)
        self.alive: list[weakref.ref] = []
        self.peak = 0

    def frame(self, i):
        img = super().frame(i)
        self.alive = [r for r in self.alive if r() is not None]
        self.alive.append(weakref.ref(img))
        self.peak = max(self.peak, len(self.alive))
        return img


def test_memory_of_reading_a_select_does_not_grow_with_how_long_the_panel_stays_open(res, tmp_path):
    # 20.0 秒点开冻河，面板开着两分钟（1200 帧）。逐帧找点选只记帧号，要看的画面按帧号重新读、读几帧有上限
    frames = g_frames(
        (200, normal(boxes=((0, 0),))),
        (1200, g_side(10, "冻河")),
        (100, normal(boxes=((0, 0),))),
    )
    tl = CountingTimeline(frames, FPS)
    finder, samples, _ = skill_finder(res, frames, tmp_path)
    finder.video = finder.reader = tl
    finder.units = list(finder.devices)
    selects = follow_up(finder, samples, [deploy(10.0, "冻河", location=(0, 0))], tl.classify).selects
    assert [(s.deploy, s.start) for s in selects] == [(0, 20.0)]
    assert tl.peak <= 30, tl.peak


def test_skill_ready_on_deploy_and_released_right_away_is_counted(res, tmp_path):
    # 10.0 秒放下时技能已经好了，10.4–10.6 秒点开放掉
    frames = g_frames(
        (100, normal()),
        (4, normal(boxes=((0, 0),), marker=READY)),
        (3, g_side(10, "冻河")),
        (200, normal(boxes=((0, 0),))),
    )
    event = replace(deploy(10.0, "冻河", location=(0, 0)), skills=MANUAL)
    events, selects, skills, unread = follow(res, frames, tmp_path, [event])
    assert [e.released for e in skills] == [10.6]
    oper = compiled(events, selects, skills, unread)["copilot"]["opers"][0]
    assert (oper["skill_usage"], oper.get("skill_times")) == (2, 1)


@pytest.mark.parametrize("location", [(), cands(((1, 0), 0.85))], ids=["no-candidate", "single-candidate"])
def test_detector_boxes_after_the_deploy_settle_a_tile_with_fewer_than_two_candidates(res, tmp_path, location):
    frames = g_frames((100, normal()), (200, normal(boxes=((1, 0),))))
    events, *_ = follow(res, frames, tmp_path, [replace(deploy(10.0, "冻河"), location=location)])
    assert events[0].location == (Candidate((1, 0), 0.95),)


def test_opening_a_preplaced_terminal_is_a_select_without_a_deploy(res, tmp_path):
    frames = g_frames(
        (20, G(cost=40)),
        (15, G(Screen.BATTLE_SIDE, 40, name="指挥终端", icon=True, diamond=(1, 1))),
        (40, G(cost=20, boxes=((1, 1),))),
    )
    finder, samples, _ = skill_finder(res, frames, tmp_path, devices=[TERMINAL], preplaced=PREPLACED)
    assert finder.find(samples) == []
    (read,) = finder.selects(samples, [])
    assert (read.select.deploy, read.select.name[0].value) == (None, "指挥终端")
    assert read.select.evidence


# ---- 手动技能带不开也生效的效果（如令） ----

LING = "char_9900_lingx"
LING_SKILLS = {
    "sk_lingx_1": ("重进酒", "被动：召唤物可部署在近战位\\n开启：攻击力提升", "token_lingx_1"),
    "sk_lingx_2": ("笑鸣瑟", "被动：召唤物可部署在远程位\\n开启：束缚敌人", "token_lingx_2"),
    "sk_lingx_3": ("宁作吾", "被动：召唤物合并为高级形态\\n开启：攻击力提升", "token_lingx_3"),
}


@pytest.fixture
def ling_res(fake):
    """令那样的干员：三个技能都是手动，说明以“被动：”开头，带不同技能时召唤物不同（overrideTokenKey）。"""
    maa, gamedata = maa_files("v1"), gamedata_files("v1")
    battle = json.loads(maa[up.BATTLE_DATA])
    chars, skills = json.loads(gamedata[up.CHARACTER_TABLE]), json.loads(gamedata[up.SKILL_TABLE])
    battle["chars"][LING] = {"name": "令", "position": "RANGED", "profession": "SUPPORT", "rangeId": ["x"]}
    chars[LING] = {
        "name": "令",
        "skills": [{"skillId": k, "overrideTokenKey": token} for k, (_, _, token) in LING_SKILLS.items()],
        "phases": _phases(),
    }
    for k, (name, description, _) in LING_SKILLS.items():
        skills[k] = {"levels": [{"name": name, "skillType": "MANUAL", "description": description}]}
    maa[up.BATTLE_DATA] = json.dumps(battle).encode()
    gamedata[up.CHARACTER_TABLE] = json.dumps(chars).encode()
    gamedata[up.SKILL_TABLE] = json.dumps(skills).encode()
    return open_resources(fake.publish(MAA, maa), fake.publish(GAMEDATA, gamedata))


def test_manual_skills_with_passive_effects_still_ask_the_skill_number(ling_res):
    identifier = Identifier(ling_res)
    identity = identifier.identify([PanelText(Text("令", 0.99), None, 90, ())] * 3)
    event = replace(deploy(18.0, "令"), skill=cands((1, 0.5), (3, 0.4)), skills=identifier.skill_infos(identity))
    assert items_at(compiled([event], [], []), "/opers/0/skill")


# ---- 没有扫描到点选时按画面依据判断释放 ----

COSTLY = (SkillInfo(1, SkillTrigger.MANUAL, gives_cost=True),)


def steady(start, stop, cls=READY, step=0.2):
    return idle(start, stop, step, cls)


def test_marker_turning_active_after_it_vanishes_is_a_release_without_a_select():
    # 塔露拉那样：就绪标记换成技能生效的深色标记，没有扫描到点开
    rs = readings(idle(20.0, 24.0), steady(24.0, 28.0), steady(28.0, 34.0, ACTIVE))
    (event,) = skill_events([operator()], [], {0: rs})
    # 逐帧补看也没找到点开：按放了一次算，同时要核对（也可能是技能自己生效）
    assert (event.ready_start, event.released, event.unsure, event.select) == (24.0, 28.0, True, None)
    draft = compiled([operator()], [], [event])
    oper = draft["copilot"]["opers"][0]
    assert (oper["skill_usage"], oper["skill_times"]) == (2, 1)
    (item,) = items_at(draft, "/opers/0/skill_usage")
    assert [c["value"] for c in item["candidates"]] == [2, 0]
    # 单独一次深色读数是误读，不算生效的画面
    rs = readings(idle(20.0, 24.0), steady(24.0, 28.0), [(28.0, IDLE), (28.2, ACTIVE)], idle(28.4, 34.0))
    (event,) = skill_events([operator()], [], {0: rs})
    assert event.unsure


def test_select_with_the_marker_staying_on_is_not_confirmed_by_a_later_active_marker():
    # 20.0–20.4 点开看了一眼，就绪标记又留到 21.8，22.2 起换成深色：深色不能把那次点开确认成释放
    rs = readings(steady(19.0, 22.0), steady(22.2, 26.0, ACTIVE))
    events = skill_events([operator()], [select_at(20.0, 20.4)], {0: rs})
    assert [(e.released, e.basis, e.unsure, e.select) for e in events] == [(22.2, ReleaseBasis.ACTIVE, True, None)]
    # 点开以后就绪标记随即消失、接着换成深色的，仍按那次点开确认
    rs = readings(steady(19.0, 20.4), steady(20.6, 26.0, ACTIVE))
    events = skill_events([operator()], [select_at(20.0, 20.4)], {0: rs})
    assert [(e.released, e.basis, e.unsure, e.select) for e in events] == [(20.4, ReleaseBasis.SELECT, False, 0)]


def test_marker_vanishing_with_no_evidence_is_asked_with_the_right_value_among_the_choices():
    rs = readings(idle(20.0, 24.0), steady(24.0, 28.0), idle(28.0, 34.0))
    # 单位还在场上：按放了一次算，同时要核对
    (event,) = skill_events([operator()], [], {0: rs}, present=lambda d, t: True)
    assert (event.released, event.unsure) == (28.0, True)
    draft = compiled([operator()], [], [event])
    assert draft["copilot"]["opers"][0]["skill_usage"] == 2
    (item,) = items_at(draft, "/opers/0/skill_usage")
    assert [c["value"] for c in item["candidates"]] == [2, 0]  # 候选只列可能的次数：放了一次或没放
    # 看不出单位还在不在：不算释放，同样要核对，不写成确定的 0
    (event,) = skill_events([operator()], [], {0: rs})
    assert (event.released, event.unsure) == (None, True)
    draft = compiled([operator()], [], [event])
    assert draft["copilot"]["opers"][0]["skill_usage"] == 0 and items_at(draft, "/opers/0/skill_usage")


def test_marker_vanishing_because_the_unit_left_is_not_a_release():
    rs = readings(idle(20.0, 24.0), steady(24.0, 28.0), idle(28.0, 34.0))
    # 单位不在了（撤退的点选没扫到，或者被打倒）
    (event,) = skill_events([operator()], [], {0: rs}, present=lambda d, t: False)
    assert (event.released, event.unsure) == (None, False)
    assert not items_at(compiled([operator()], [], [event]), "/opers/0/skill_usage")
    # 扫到了撤退的点选：即使检测框还框到（例如马上又放了别的单位），也不算
    (event,) = skill_events([operator()], [select_at(27.6, 28.0)], {0: rs}, left=lambda k: True)
    assert (event.released, event.unsure) == (None, False)


def test_each_vanish_counts_so_several_releases_are_every_time():
    # 娜仁图亚那样：第一次点开放，之后三次标记消失都没扫到点开；中间读不到的一段不把一次就绪拆成两次
    rs = readings(
        idle(20.0, 28.8),
        steady(28.8, 30.2),
        idle(30.4, 32.4),
        steady(32.4, 36.0),
        [(t, None) for t in (36.0, 38.0, 40.0, 42.0)],
        steady(44.0, 49.2),
        idle(49.2, 71.4),
        steady(71.4, 75.4),
        idle(75.4, 81.8),
        steady(81.8, 87.4),
        idle(87.4, 90.0),
    )
    events = skill_events([operator()], [select_at(29.8, 30.2)], {0: rs}, present=lambda d, t: True)
    assert [e.released for e in events] == [30.2, 49.2, 75.4, 87.4]
    draft = compiled([operator()], [select_at(29.8, 30.2)], events)
    assert draft["copilot"]["opers"][0]["skill_usage"] == 1  # 放过两次以上：好了就用
    assert items_at(draft, "/opers/0/skill_usage")


COSTS = [(21.6, 8), (21.8, 9), (22.0, 9), (22.2, 9), (22.4, 18), (22.6, 18), (22.8, 19)]


def costly(skills=COSTLY):
    return replace(operator(skills), skill=cands((1, 0.99)))


def test_cost_skill_followed_by_a_cost_jump_is_a_release_even_without_a_marker():
    costly_ = costly()
    rs = idle(20.0, 26.0)
    (event,) = skill_events([costly_], [select_at(22.1, 22.3)], {0: rs}, costs=COSTS)
    assert (event.ready_start, event.released, event.select, event.unsure) == (None, 22.3, 0, False)
    oper = compiled([costly_], [select_at(22.1, 22.3)], [event])["copilot"]["opers"][0]
    assert (oper["skill_usage"], oper["skill_times"]) == (2, 1)
    # 接连点开两次、一次跳升：只算一次
    twice = [select_at(21.9, 22.0), select_at(22.1, 22.3)]
    assert [e.released for e in skill_events([costly_], twice, {0: rs}, costs=COSTS)] == [22.3]


def test_one_cost_jump_after_opening_two_cost_skill_units_is_only_the_later_ones_release():
    # 先点开塔露拉、再点开冻河，之后只有一次跳升：只算冻河的释放，塔露拉不能只凭这次跳升算放了
    units = [costly(), replace(costly(), name=cands(("冻河", 0.99)), location=cands(((1, 1), 0.99)))]
    selects = [select_at(21.9, 22.0, d=0), select_at(22.1, 22.3, d=1)]
    rs = idle(20.0, 26.0)
    events = skill_events(units, selects, {0: rs, 1: rs}, costs=COSTS)
    assert [(e.deploy, e.released, e.basis) for e in events] == [(1, 22.3, ReleaseBasis.COST)]
    # 塔露拉点开以后就绪标记消失：按这个直接证据照旧算她的释放
    ready = idle(19.0, 21.9, cls=READY) + idle(22.2, 26.0)
    events = skill_events(units, selects, {0: ready, 1: rs}, costs=COSTS)
    assert [(e.deploy, e.released, e.basis) for e in events] == [
        (0, 22.0, ReleaseBasis.SELECT),
        (1, 22.3, ReleaseBasis.COST),
    ]


@pytest.mark.parametrize(
    ("skills", "costs", "select"),
    [
        (MANUAL, COSTS, select_at(22.1, 22.3)),
        (COSTLY, [(21.8, 9), (22.0, 9), (22.2, 9), (22.4, 18), (22.6, 9), (22.8, 10)], select_at(22.1, 22.3)),
        (COSTLY, COSTS, select_at(19.0, 19.2)),  # 点开 3 秒多以后才跳升
    ],
    ids=["not-a-cost-skill", "misread", "jump-long-after"],
)
def test_cost_jump_that_is_not_this_skill_is_not_a_release(skills, costs, select):
    events = skill_events([costly(skills)], [select], {0: idle(18.0, 26.0)}, costs=costs)
    assert [e.released for e in events] == []


@pytest.mark.parametrize("retreat", [False, True], ids=["stayed", "retreat-refund"])
def test_cost_jump_right_after_opening_a_unit_that_then_retreated_is_the_refund(retreat):
    # 点开和费用跳升都和给费技能释放的正例相同，只差这次点开以后单位撤下了：跳升是撤退返还的费用，不算释放
    rs = idle(20.0, 26.0)
    events = skill_events([costly()], [select_at(22.1, 22.3)], {0: rs}, left=lambda k: retreat, costs=COSTS)
    assert [e.released for e in events] == ([] if retreat else [22.3])


def test_vanish_follow_up_uses_detector_boxes_to_tell_the_unit_stayed(res, tmp_path):
    # 合成时间线：20–24 秒头顶就绪，之后标记消失、单位一直被框到，没有点开
    on = {"boxes": ((0, 0),)}
    frames = g_frames((200, normal(**on)), (40, normal(marker=READY, **on)), (100, normal(**on)))
    event = replace(deploy(10.0, "冻河", location=(0, 0)), skills=MANUAL)
    events, selects, skills, unread = follow(res, frames, tmp_path, [event])
    assert [(e.released, e.unsure) for e in skills] == [(24.0, True)]
    assert items_at(compiled(events, selects, skills, unread), "/opers/0/skill_usage")
    # 标记消失时单位也不在了：不算释放
    gone = g_frames((200, normal(**on)), (40, normal(marker=READY, **on)), (100, normal()))
    _, _, skills, _ = follow(res, gone, tmp_path / "gone", [event])
    assert [(e.released, e.unsure) for e in skills] == [(None, False)]


def test_cost_jump_follow_up_after_opening_the_unit(res, tmp_path):
    on = {"boxes": ((0, 0),)}
    frames = g_frames(
        (220, G(cost=9, **on)),
        (3, g_side(9, "冻河")),
        (100, G(cost=18, **on)),
    )
    event = replace(deploy(10.0, "冻河", location=(0, 0)), skills=COSTLY, skill=cands((1, 0.99)))
    _, _, skills, _ = follow(res, frames, tmp_path, [event])
    assert [(e.released, e.select) for e in skills] == [(22.2, 0)]


# ---- 面板只开了一会儿就放的技能：待部署区随即多出召唤物卡 ----

WANG, STONE = "char_9300_wang", "token_9301_wang_stone"
PIECES = (Card(DRONE, 2, 8, False),)  # 技能放出来以后待部署区出现棋子卡 ×8


@pytest.fixture
def wang_res(fake):
    """望那样的干员：召唤物是棋子，三技能（手动）放出来立即获得棋子，一、二技能不会。"""
    maa, gamedata = maa_files("v1"), gamedata_files("v1")
    battle = json.loads(maa[up.BATTLE_DATA])
    chars, skills = json.loads(gamedata[up.CHARACTER_TABLE]), json.loads(gamedata[up.SKILL_TABLE])
    battle["chars"][WANG] = {"name": "望", "position": "RANGED", "profession": "SUPPORT", "rangeId": ["x"]}
    battle["chars"][STONE] = {"name": "棋子", "position": "MELEE", "profession": "TOKEN", "rangeId": ["x"]}
    texts = {
        "sk_wang_1": ("落子", "攻击力+30%"),
        "sk_wang_2": ("连星", "攻击速度+20，技能结束后获得一枚棋子"),
        "sk_wang_3": ("天下劫", "停止攻击但攻击范围扩大；立即获得{cnt}枚棋子\\n装有{trigger_time}发弹药"),
    }
    chars[WANG] = {
        "name": "望",
        "skills": [{"skillId": k} for k in texts],
        "phases": _phases(),
        "displayTokenDict": {STONE: True},
    }
    chars[STONE] = {"name": "棋子", "skills": [], "phases": _phases([2, 2, 2])}
    for k, (name, description) in texts.items():
        skills[k] = {"levels": [{"name": name, "skillType": "MANUAL", "description": description}]}
    maa[up.BATTLE_DATA] = json.dumps(battle).encode()
    gamedata[up.CHARACTER_TABLE] = json.dumps(chars).encode()
    gamedata[up.SKILL_TABLE] = json.dumps(skills).encode()
    return open_resources(fake.publish(MAA, maa), fake.publish(GAMEDATA, gamedata))


def wang(res, skill=3):
    identifier = Identifier(res)
    identity = identifier.identify([PanelText(Text("望", 0.99), None, 90, ())] * 3)
    event = deploy(10.0, "望", location=(0, 0))
    return replace(event, skills=identifier.skill_infos(identity), skill=cands((skill, 0.99)))


def brief_panel(panel=3, after=PIECES, before=(), ready=True):
    """22.0 秒点开望，开了 panel 帧（每帧 0.1 秒），面板上技能按钮显示 READY（ready 为真时）；头顶一直没读到就绪标记；
    待部署区点开以前是 before，面板关上以后是 after。"""
    on = {"boxes": ((0, 0),)}
    return g_frames(
        (220, normal(cards=before, **on)), (panel, g_side(10, "望", ready=ready)), (100, normal(cards=after, **on))
    )


def test_brief_panel_followed_by_new_summon_cards_is_a_release(wang_res, tmp_path):
    # 面板只开了 0.2 秒（不到 READY_LOOK，没去读 READY），一关上待部署区就出现了棋子卡 ×8：按释放算
    events, selects, skills, unread = follow(wang_res, brief_panel(), tmp_path, [wang(wang_res)])
    assert [(s.start, s.ready) for s in selects] == [(22.0, None)]
    assert [(e.ready_start, e.released, e.select, e.unsure) for e in skills] == [(None, selects[0].end, 0, False)]
    assert skills[0].basis == ReleaseBasis.TOKEN
    draft = compiled(events, selects, skills, unread)
    oper = draft["copilot"]["opers"][0]
    assert (oper["skill_usage"], oper["skill_times"]) == (2, 1)
    assert "待部署区随即多出召唤物卡" in json.dumps(draft, ensure_ascii=False)


@pytest.mark.parametrize("case", ["no-summon-cards", "skill-without-summons"])
def test_brief_panel_with_ready_but_no_consequence_is_not_a_release(wang_res, tmp_path, case):
    # 面板上同样显示 READY、只开了 0.2 秒，但看不到这次释放的直接后果：和以前一样不算释放
    frames = brief_panel(after=()) if case == "no-summon-cards" else brief_panel()
    event = wang(wang_res, 3 if case == "no-summon-cards" else 1)  # 一技能放出来不会多出棋子卡
    _, selects, skills, _ = follow(wang_res, frames, tmp_path, [event])
    assert [s.start for s in selects] == [22.0]
    assert [e.released for e in skills] == []


WAITING = (Card(DRONE, 2, 6, False),)  # 待部署区本来就有棋子卡 ×6
MORE = (Card(DRONE, 2, 6, False), Card(DRONE, 2, 8, False))  # 技能放出来以后多出一张 ×8：两张合计 14 枚


def test_long_panel_with_ready_followed_by_more_summon_cards_is_a_release(wang_res, tmp_path):
    # 99873 那样：面板开了 0.8 秒（超过 READY_LOOK），读到 READY；面板关上以后召唤物卡从 ×6 变成 ×6 和 ×8 两张
    frames = brief_panel(panel=9, before=WAITING, after=MORE)
    _, selects, skills, _ = follow(wang_res, frames, tmp_path, [wang(wang_res)])
    assert [(s.start, s.ready) for s in selects] == [(22.0, 22.0)]
    assert [(e.released, e.select, e.unsure) for e in skills] == [(selects[0].end, 0, False)]
    assert skills[0].basis == ReleaseBasis.TOKEN


@pytest.mark.parametrize("case", ["ready-no-new-cards", "no-ready"])
def test_long_panel_without_ready_or_new_cards_is_judged_as_before(wang_res, tmp_path, case):
    # 长面板读到 READY、召唤物卡没变：不算释放；长面板没读到 READY（技能没就绪，放不了）：多出召唤物卡也不算
    ready = case == "ready-no-new-cards"
    after = WAITING if ready else MORE
    frames = brief_panel(panel=9, before=WAITING, after=after, ready=ready)
    _, selects, skills, _ = follow(wang_res, frames, tmp_path, [wang(wang_res)])
    assert [(s.start, s.ready) for s in selects] == [(22.0, 22.0 if ready else None)]
    assert [e.released for e in skills] == []


@pytest.mark.parametrize(
    ("panel", "before", "after", "cards", "reading"),
    [
        (3, (), PIECES, "召唤物卡 0 张、合计 ×0", "召唤物卡 ×0 → ×8（0 张 → 1 张）"),
        (9, WAITING, MORE, "召唤物卡 1 张、合计 ×6", "召唤物卡 ×6 → ×14（1 张 → 2 张）"),
    ],
    ids=["cards-appear", "cards-jump"],
)
def test_summon_card_release_shows_the_cards_before_and_after(wang_res, tmp_path, panel, before, after, cards, reading):
    # 依据召唤物卡认出的释放：证据除了点开的面板，还有待部署区点开以前和面板关闭以后的卡片，说明文字写出读数
    frames = brief_panel(panel=panel, before=before, after=after)
    _, selects, skills, _ = follow(wang_res, frames, tmp_path, [wang(wang_res)])
    (event,), panel_items = skills, selects[0].evidence
    assert event.basis == ReleaseBasis.TOKEN
    assert event.evidence[: len(panel_items)] == panel_items
    shown_before, shown_after = event.evidence[len(panel_items) :]
    assert shown_before.video_time < selects[0].start and shown_after.video_time > selects[0].end
    assert shown_before.note.startswith("待部署区卡片") and cards in shown_before.note
    assert shown_after.note.startswith("待部署区卡片") and reading in shown_after.note
    for item in (shown_before, shown_after):
        image = cv2.imread(str(tmp_path / item.image))
        assert image is not None and image.size > 0


@pytest.mark.parametrize("case", ["ready-marker-vanished", "cost-jump"])
def test_releases_on_other_grounds_keep_their_evidence(wang_res, tmp_path, case):
    # 召唤物卡同样随即多出，但释放的依据是头顶就绪标记随点开消失、或者点开后费用跳升：证据和以前一样，不加卡片对比
    on = {"boxes": ((0, 0),)}
    event = wang(wang_res)
    if case == "ready-marker-vanished":
        frames = g_frames(
            (200, normal(**on)),
            (20, normal(marker=READY, **on)),
            (3, g_side(10, "望", ready=True)),
            (100, normal(cards=PIECES, **on)),
        )
    else:
        frames = g_frames((220, G(cost=9, **on)), (3, g_side(9, "望")), (100, G(cost=18, cards=PIECES, **on)))
        event = replace(event, skills=(SkillInfo(3, SkillTrigger.MANUAL, gives_cost=True, gives_token=True),))
    _, selects, skills, _ = follow(wang_res, frames, tmp_path, [event])
    (release,) = [e for e in skills if e.released is not None]
    if case == "ready-marker-vanished":
        assert release.basis == ReleaseBasis.SELECT
        assert [e.image for e in release.evidence] == ["skill-01-ready.jpg", *(e.image for e in selects[0].evidence)]
    else:
        assert release.basis == ReleaseBasis.COST
        assert release.evidence == selects[0].evidence


def summoner(skill=3):
    skills = (SkillInfo(1, SkillTrigger.MANUAL), SkillInfo(3, SkillTrigger.MANUAL, gives_token=True))
    return replace(deploy(10.0, "冻河", location=(0, 0)), skills=skills, skill=cands((skill, 0.99)))


def test_summon_count_jump_on_a_card_already_waiting_is_also_a_release():
    # 待部署区本来就有 3 枚，面板关上以后变成 8 枚；之后马上拖下一枚也不影响
    tokens = [(21.6, 1, 3), (21.8, 1, 3), (22.4, 1, 8), (22.6, 1, 7), (22.8, 1, 7)]
    (event,) = skill_events([summoner()], [select_at(22.0, 22.3)], {0: idle(18.0, 26.0)}, tokens=tokens)
    assert (event.released, event.basis, event.select, event.unsure) == (22.3, ReleaseBasis.TOKEN, 0, False)


NO_CARD = [(21.6, 0, 0), (21.8, 0, 0)]
CARDS_AFTER = [(22.4, 1, 8), (22.6, 1, 8), (22.8, 1, 8)]


@pytest.mark.parametrize(
    "case",
    [
        "no-consequence",
        "one-returned-summon",
        "one-frame-misread",
        "card-row-unread-right-before",
        "cards-long-after",
        "no-reading-before",
        "not-a-summoning-skill",
        "unsure-skill-number",
        "long-panel",
        "stop",
        "retreat",
    ],
)
def test_brief_panel_without_its_own_summon_cards_is_not_a_release(case):
    # 和以前一样：面板只开了一会儿、头顶没读到就绪标记，又看不到这次释放的直接后果，不算释放
    event, select, tokens, retreat = summoner(), select_at(22.0, 22.3), NO_CARD + CARDS_AFTER, False
    if case == "no-consequence":
        tokens = NO_CARD + [(22.4, 0, 0), (22.6, 0, 0)]
    elif case == "one-returned-summon":
        tokens = [(21.8, 1, 3), (22.4, 1, 4), (22.6, 1, 4)]  # 场上一枚召唤物离场，卡退回来一枚
    elif case == "one-frame-misread":
        tokens = NO_CARD + [(22.4, 1, 8), (22.6, 0, 0), (22.8, 0, 0)]
    elif case == "card-row-unread-right-before":
        # 棋子卡 ×8 一直在，点开前一帧整排没读出来：和点开前 1 秒内最多的读数比，没有多出
        tokens = [(21.4, 1, 8), (21.6, 1, 8), (21.8, 0, 0), *CARDS_AFTER]
    elif case == "cards-long-after":
        tokens = NO_CARD + [(22.4, 0, 0), (23.0, 0, 0), (23.4, 1, 8), (23.6, 1, 8)]
    elif case == "no-reading-before":
        tokens = [(20.0, 0, 0), *CARDS_AFTER]  # 点开以前 2 秒没读到待部署区，比不出多没多
    elif case == "not-a-summoning-skill":
        event = summoner(1)
    elif case == "unsure-skill-number":
        event = replace(summoner(), skill=cands((1, 0.5), (3, 0.4)))  # 也可能带着不放召唤物的一技能
    elif case == "long-panel":
        # 面板开够 READY_LOOK 却没读到 READY（技能没就绪，放不了）：不看这项依据
        select, tokens = select_at(21.4, 22.3), [(21.2, 0, 0), *CARDS_AFTER]
    elif case == "stop":
        select = replace(select, stop=True)
    else:
        retreat = True
    events = skill_events([event], [select], {0: idle(18.0, 26.0)}, left=lambda k: retreat, tokens=tokens)
    assert [e.released for e in events] == []


def test_one_summon_jump_after_two_brief_selects_is_only_the_later_ones_release():
    # 先后两次点开、只多出一次召唤物卡：只算离多出更近的后一次
    selects = [select_at(21.5, 21.7), select_at(22.0, 22.3)]
    tokens = [(21.3, 0, 0), (21.9, 0, 0), *CARDS_AFTER]
    events = skill_events([summoner()], selects, {0: idle(18.0, 26.0)}, tokens=tokens)
    assert [(e.released, e.select) for e in events] == [(22.3, 1)]


def recharging(duration):
    """三技能放出来立即获得召唤物，技力至少 30 游戏秒回满；duration 为 None 时持续时间说不准（按弹药）。"""
    skills = (
        SkillInfo(1, SkillTrigger.MANUAL),
        SkillInfo(3, SkillTrigger.MANUAL, gives_token=True, duration=duration, recharge=(30.0, 40.0)),
    )
    return replace(deploy(10.0, "冻河", location=(0, 0)), skills=skills, skill=cands((3, 0.99)))


def second_token_release(gap):
    """22.0–22.3 点开放技能、棋子卡 ×8 出现；gap 秒后再点开 0.3 秒，召唤物卡多出一张。"""
    t = 22.0 + gap
    tokens = [(21.6, 0, 0), (21.8, 0, 0), (22.4, 1, 8), (22.6, 1, 8), (t - 0.4, 1, 8), (t - 0.2, 1, 8)]
    tokens += [(t + 0.4, 2, 12), (t + 0.6, 2, 12), (t + 0.8, 2, 12)]
    return [select_at(22.0, 22.3), select_at(t, t + 0.3)], tokens


@pytest.mark.parametrize("duration", [(20.0, 20.0), None], ids=["timed-skill", "ammo-skill"])
def test_summon_cards_too_soon_after_a_release_are_not_a_second_release(duration):
    # 8 秒后再点开，其实是按了 STOP、STOP 没读出来，剩余弹药返还，召唤物卡多出一张。技力至少 30 秒才回满，不可能又
    # 放了一次：只算第一次
    selects, tokens = second_token_release(8.0)
    events = skill_events([recharging(duration)], selects, {0: idle(18.0, 34.0)}, tokens=tokens)
    certain = [(e.released, e.basis) for e in events if e.released is not None and not e.unsure]
    assert certain == [(22.3, ReleaseBasis.TOKEN)]


@pytest.mark.parametrize("duration", [(20.0, 20.0), None], ids=["timed-skill", "ammo-skill"])
def test_summon_cards_after_the_skill_could_recharge_are_a_second_release(duration):
    # 间隔超过最短持续时间加最短回满时间：第二次仍是确定的释放
    selects, tokens = second_token_release(55.0)
    events = skill_events([recharging(duration)], selects, {0: idle(18.0, 80.0)}, tokens=tokens)
    assert [(e.released, e.basis, e.unsure) for e in events] == [
        (22.3, ReleaseBasis.TOKEN, False),
        (77.3, ReleaseBasis.TOKEN, False),
    ]


def test_select_without_a_ready_marker_followed_by_the_skill_effect_is_a_release():
    # 塔露拉那样：没读到就绪标记，点开以后头顶接连是技能生效的深色标记。点开以前没读到就绪，没看到按技能的直接后果
    # （标记消失、费用跳升）：按放了算，要核对
    rs = readings(idle(18.0, 22.4), steady(22.4, 26.0, ACTIVE))
    (event,) = skill_events([operator()], [select_at(20.6, 22.2)], {0: rs})
    assert (event.ready_start, event.released, event.select, event.unsure) == (None, 22.2, 0, True)
    assert event.basis == ReleaseBasis.ACTIVE
    # 技能正在生效时点开看看：点开以前就是深色标记，那次点开不算，释放是深色标记开始的时候
    rs = readings(idle(18.0, 19.0), steady(19.0, 26.0, ACTIVE))
    assert [(e.released, e.select) for e in skill_events([operator()], [select_at(20.6, 22.2)], {0: rs})] == [
        (19.0, None)
    ]


def test_unit_hidden_by_its_skill_effect_is_not_taken_for_a_retreat(res, tmp_path):
    # 予愿安洁莉娜那样：点开放技能以后检测框一时框不到她，但剩余可放置角色没变，不是撤退
    on = {"boxes": ((0, 0),), "remaining": 5}
    frames = g_frames(
        (200, normal(**on)),
        (6, normal(marker=READY, **on)),
        (3, g_side(10, "冻河", remaining=5)),
        (100, normal(remaining=5)),
    )
    event = replace(deploy(10.0, "冻河", location=(0, 0)), skills=MANUAL)
    _, selects, skills, _ = follow(res, frames, tmp_path, [event])
    assert [(e.released, e.select) for e in skills] == [(selects[0].end, 0)]
    # 剩余可放置角色加 1、单位不在了：撤退，不算释放
    back = g_frames(
        (200, normal(**on)),
        (6, normal(marker=READY, **on)),
        (3, g_side(10, "冻河", remaining=5)),
        (100, normal(remaining=6)),
    )
    _, _, skills, _ = follow(res, back, tmp_path / "retreat", [event])
    assert [(e.released, e.unsure) for e in skills] == [(None, False)]


def test_each_run_of_the_skill_effect_is_one_release_even_with_no_marker_or_select_seen():
    # 塔露拉那样：就绪标记只读到一次就换成一长串深色标记；撤下再放以后没读到就绪就又是一串深色标记
    first = readings(idle(38.4, 41.8), [(41.8, READY)], steady(42.2, 60.2, ACTIVE), [(60.4, IDLE), (61.0, ACTIVE)])
    events = skill_events([operator()], [select_at(60.4, 60.6), select_at(61.4, 61.6)], {0: first})
    # 技能生效期间点开看看不是又放了一次
    assert [(e.released, e.basis) for e in events] == [(42.2, ReleaseBasis.ACTIVE)]
    again = readings(idle(100.2, 103.8), steady(104.0, 117.0, ACTIVE))
    events = skill_events([operator(), operator()], [], {0: first, 1: again})
    draft = compiled([operator(), operator()], [], events)
    assert draft["copilot"]["opers"][0]["skill_usage"] == 1  # 按两次生效各放了一次填：好了就用
    # 两次都没看到点开，也可能是技能自己生效：要核对，候选是放了 0、1、2 次分别写出的用法
    (item,) = items_at(draft, "/opers/0/skill_usage")
    assert [c["value"] for c in item["candidates"]] == [1, 0, 2]


def test_one_release_is_not_counted_for_two_ready_spans():
    # 歌蕾蒂娅那样：中间是点开的侧视机位（读不到），两段就绪之间没读到标记不在：同一段，点选只算一次
    rs = readings(idle(50.0, 53.0), steady(53.0, 112.8), [(t, None) for t in (113.0, 113.4, 113.8)])
    rs += readings(steady(114.4, 114.8), idle(114.8, 120.0))
    events = skill_events([operator()], [select_at(113.0, 114.2)], {0: rs})
    assert [(e.ready_start, e.released) for e in events] == [(53.0, 114.2)]


def test_a_marker_sitting_lower_than_maa_crops_still_counts_as_ready():
    # 稀音那样：MAA 的位置只裁到标记上沿（读成没有），往下一点的裁图读到就绪
    assert merge_marker_reads(IDLE, READY) == READY
    # 深色标记按 MAA 的位置；MAA 的位置读不到（娜仁图亚那样上沿压着顶部一栏）时取往下一处
    assert merge_marker_reads(ACTIVE, IDLE) == ACTIVE and merge_marker_reads(IDLE, None) == IDLE
    assert merge_marker_reads(None, IDLE) == IDLE and merge_marker_reads(None, None) is None


def test_later_runs_of_the_effect_without_a_ready_marker_are_not_new_releases():
    # 结城理那样：放过一次以后每隔十几秒又出现一段深色标记，前面没有就绪标记
    rs = readings(idle(40.0, 48.2), steady(48.2, 49.2), steady(49.2, 51.0, ACTIVE))
    for start in (62.6, 85.0, 102.0):
        rs += readings(idle(rs[-1][0] + 0.2, start), steady(start, start + 1.0, ACTIVE))
    events = skill_events([operator()], [], {0: rs}, present=lambda d, t: True)
    assert [e.released for e in events] == [49.2]
    # 塔露拉那样：之后的每一段前面只闪一次就绪，也不是又放了一次（第一段前面闪一次是放了，见上面的测试）
    rs = readings(idle(30.0, 36.8), steady(36.8, 38.4), steady(38.4, 52.0, ACTIVE), idle(52.2, 65.4))
    rs += readings([(65.4, READY)], steady(65.6, 70.0, ACTIVE))
    events = skill_events([operator()], [], {0: rs}, present=lambda d, t: True)
    assert [e.released for e in events] == [38.4]
    # 放下时落地动画误读的一两次深色标记不算
    rs = readings(
        [(18.2, ACTIVE), (18.4, IDLE), (18.6, ACTIVE)], idle(18.8, 20.0), steady(20.0, 20.6), idle(20.8, 24.0)
    )
    events = skill_events([operator()], [select_at(20.4, 20.8)], {0: rs})
    assert [e.released for e in events] == [20.8]


def test_one_panel_read_as_two_selects_is_one_release():
    # 维什戴尔那样：同一次点开被读成 37.6–37.8 和 37.9–38.0 两次点选，后一次落在就绪段里
    rs = readings(idle(30.0, 38.2), steady(38.2, 38.6), steady(38.6, 44.0, ACTIVE))
    events = skill_events([operator()], [select_at(37.6, 37.8), select_at(37.9, 38.0)], {0: rs})
    assert [(e.released, e.select) for e in events] == [(38.0, 1)]


def test_effect_coming_back_without_a_select_after_a_release_is_asked():
    # 维什戴尔那样：点开放过一次以后，标记亮了半秒就换成深色，没有点开：可能又放了，也可能是技能自己又生效了
    rs = readings(idle(40.0, 50.0), steady(50.0, 50.6), steady(50.6, 60.0, ACTIVE), idle(60.0, 88.0))
    rs += readings(steady(88.0, 88.4), steady(88.4, 100.0, ACTIVE))
    events = skill_events([operator()], [select_at(50.4, 50.6)], {0: rs}, present=lambda d, t: True)
    assert [(e.released, e.unsure) for e in events] == [(50.6, False), (88.4, True)]
    draft = compiled([operator()], [select_at(50.4, 50.6)], events)
    (item,) = items_at(draft, "/opers/0/skill_usage")
    assert [c["value"] for c in item["candidates"]] == [1, 2]  # 放了两次或一次


def test_quick_recharge_after_a_select_is_a_new_ready_span_not_the_same_one():
    # 娜仁图亚那样：就绪 24.8–25.4，25.6–25.8 点开放掉，26.0 标记不在，26.8 又就绪；前后只隔 1.4 秒也不连成一段
    rs = readings(idle(20.0, 24.8), steady(24.8, 25.6), [(25.6, None), (25.8, None)], steady(26.0, 26.8, IDLE))
    rs += readings(steady(26.8, 30.0), idle(30.0, 34.0))
    events = skill_events([operator()], [select_at(25.6, 25.8)], {0: rs}, present=lambda d, t: True)
    first, again = events
    assert (first.ready_start, first.released, first.basis) == (24.8, 25.8, ReleaseBasis.SELECT)
    assert again.ready_start == 26.8
    # 点开以前标记就已经不在（闪了一下），点开看了一眼、之后又就绪：不切段，也不是释放
    rs = [(20.0, READY), (20.2, READY), (20.4, IDLE), (20.8, IDLE), *steady(21.0, 30.0)]
    events = skill_events([operator()], [select_at(20.5, 20.6)], {0: rs}, present=lambda d, t: True)
    assert [(e.ready_start, e.released) for e in events] == [(20.0, None)]
    # 标记本来就在闪的，点开以后读到一会儿不在说明不了放过技能：照常连成一段
    rs = readings(idle(20.0, 24.0), [(24.0, READY), (24.2, IDLE), (24.4, READY)], steady(24.6, 25.6))
    rs += readings([(25.6, None), (25.8, None)], steady(26.0, 26.8, IDLE), steady(26.8, 30.0), idle(30.0, 34.0))
    events = skill_events([operator()], [select_at(25.6, 25.8)], {0: rs}, present=lambda d, t: True)
    assert (events[0].ready_start, events[0].ready_end) == (24.0, 30.0)


def test_lookback_windows_are_where_the_marker_changes_and_no_select_was_found():
    rs = readings(idle(20.0, 24.0), steady(24.0, 25.0), idle(25.0, 30.0), steady(30.0, 32.0, ACTIVE))
    # 就绪 24.8 → 不在 25.0；不在 29.4 → 深色 30.0：各往前看 0.8 秒、往后看 0.4 秒
    assert lookback_windows(rs, []) == [(24.0, 25.4), (28.6, 30.4)]
    # 第一处附近已经找到点选：只补看第二处
    assert lookback_windows(rs, [select_at(24.2, 24.4)]) == [(28.6, 30.4)]


def test_select_between_scan_frames_before_the_effect_starts_is_found_frame_by_frame(res, tmp_path):
    # 21.1 秒点开（一帧，没扫描到），之后头顶换成深色：逐帧补看找到点选，按看到的点选算释放
    frames = g_frames(
        (200, normal(boxes=((0, 0),))),
        (11, normal(boxes=((0, 0),), marker=READY)),
        (1, g_side(10, "冻河")),
        (100, normal(boxes=((0, 0),), marker=ACTIVE)),
    )
    event = replace(deploy(10.0, "冻河", location=(0, 0)), skills=MANUAL)
    events, selects, skills, unread = follow(res, frames, tmp_path, [event])
    assert [s.start for s in selects] == [21.1]
    assert [(e.released, e.basis, e.unsure) for e in skills] == [(21.1, ReleaseBasis.SELECT, False)]
    assert not items_at(compiled(events, selects, skills, unread), "/opers/0/skill_usage")


def test_unsure_release_is_not_asked_when_every_possible_count_writes_the_same_usage():
    # 点开放过两次，第三次生效没看到点开：放了两次或三次都写好了就用，不问
    rs = readings(idle(40.0, 50.0), steady(50.0, 50.6), steady(50.6, 60.0, ACTIVE), idle(60.0, 70.0))
    rs += readings(steady(70.0, 70.6), steady(70.6, 80.0, ACTIVE), idle(80.0, 88.0))
    rs += readings(steady(88.0, 88.4), steady(88.4, 100.0, ACTIVE))
    selects = [select_at(50.4, 50.6), select_at(70.4, 70.6)]
    events = skill_events([operator()], selects, {0: rs}, present=lambda d, t: True)
    assert [(e.released, e.unsure) for e in events] == [(50.6, False), (70.6, False), (88.4, True)]
    draft = compiled([operator()], selects, events)
    assert draft["copilot"]["opers"][0]["skill_usage"] == 1
    assert not items_at(draft, "/opers/0/skill_usage")


def test_select_then_effect_after_a_sure_release_is_asked_with_once_and_every_time():
    # 点开放过一次（就绪 0.8 秒后点开，即时；标记随即消失）；之后点开一次，头顶开始一段深色标记，但之前没读到就绪：
    # 第二次要核对
    rs = readings(idle(18.0, 20.4), steady(20.4, 21.2), [(21.2, None), (21.4, None)], idle(21.6, 40.0))
    rs += readings([(40.0, None), (40.2, None)], steady(40.4, 45.0, ACTIVE), idle(45.0, 50.0))
    selects = [select_at(21.2, 21.4), select_at(40.0, 40.2)]
    events = skill_events([operator()], selects, {0: rs}, present=lambda d, t: True)
    assert [(e.released, e.unsure, e.basis) for e in events] == [
        (21.4, False, ReleaseBasis.SELECT),
        (40.2, True, ReleaseBasis.ACTIVE),
    ]
    draft = compiled([operator()], selects, events)
    (item,) = items_at(draft, "/opers/0/skill_usage")
    assert [c["value"] for c in item["candidates"]] == [1, 2]  # 好了就用（放了两次）或 1 次
    second = next(e for e in draft["unit_events"] if e["kind"] == "skill" and e.get("released") == 40.2)
    assert second["message"].startswith("可能放了技能：点开这名单位以后")


def test_marker_gone_well_before_the_select_is_not_released_by_it_but_a_tap_just_before_is():
    rs = readings(idle(18.0, 19.0), steady(19.0, 20.2), idle(20.2, 30.0))
    # 标记 20.2 秒就不在了，20.7 秒才点开：那次点开不是释放（标记消失没有别的依据，按标记消失核对）
    events = skill_events([operator()], [select_at(20.7, 20.8)], {0: rs}, present=lambda d, t: True)
    assert [(e.released, e.basis, e.unsure) for e in events] == [(20.2, ReleaseBasis.VANISHED, True)]
    # 点中单位的那一下标记先读不到，面板 0.2 秒后才出现：照样是点开放了技能
    events = skill_events([operator()], [select_at(20.4, 20.6)], {0: rs}, present=lambda d, t: True)
    assert [(e.released, e.basis, e.unsure) for e in events] == [(20.6, ReleaseBasis.SELECT, False)]


# ---- 技能机制（游戏数据）、提前结束技能、自己移动的单位、卡片可部署的时刻 ----

FIRST = readings(idle(20.0, 24.0), steady(24.0, 28.0), steady(28.0, 38.0, ACTIVE), idle(38.0, 43.0))


def test_active_span_as_long_as_the_skill_lasts_is_a_release():
    # 第二段深色标记前没读到就绪（标记被挡住）：只看画面不算；段长 10 秒和技能持续时间对得上，算一次释放
    rs = readings(FIRST, idle(43.0, 80.0), steady(80.0, 90.0, ACTIVE), idle(90.0, 95.0))
    assert active_onsets(rs) == [28.0]
    lasting = Mechanics(duration=(10.0, 10.0), recharge=(30.0, 40.0), reactivates=False)
    assert active_onsets(rs, lasting) == [28.0, 80.0]
    # 机制说不准（游戏数据里没有持续时间）时按画面
    assert active_onsets(rs, Mechanics(None, None, False)) == [28.0]
    # 算上的释放落在扫描帧之间、没看到点开，留给待确认项
    timed = operator((SkillInfo(1, SkillTrigger.MANUAL), SkillInfo(2, SkillTrigger.MANUAL, duration=(10, 10))))
    events = skill_events([timed], [], {0: rs})
    assert [(e.released, e.unsure) for e in events] == [(28.0, True), (80.0, True)]
    assert items_at(compiled([timed], [], events), "/opers/0/skill_usage")


def test_skill_that_cannot_have_recharged_is_not_released_again():
    rs = readings(FIRST, steady(43.0, 45.0), steady(45.0, 55.0, ACTIVE), idle(55.0, 60.0))
    assert active_onsets(rs) == [28.0, 45.0]
    slow = Mechanics(duration=(10.0, 10.0), recharge=(30.0, 40.0), reactivates=False)
    # 上一次 28 秒放的，持续 10 秒、技力 30 秒才回满：45 秒不可能又放了一次
    assert active_onsets(rs, slow) == [28.0]


def test_skill_that_reactivates_by_itself_is_not_another_release():
    rs = readings(FIRST, steady(43.0, 45.0), steady(45.0, 50.0, ACTIVE), idle(50.0, 60.0))
    plain = Mechanics(duration=(20.0, 20.0), recharge=None, reactivates=False)
    again = Mechanics(duration=(20.0, 20.0), recharge=None, reactivates=True)
    assert active_onsets(rs, plain) == [28.0, 45.0]
    assert active_onsets(rs, again) == [28.0]  # 还在上一次的持续时间里：过载、替身那样自己又生效
    later = readings(FIRST, idle(43.0, 70.0), steady(70.0, 72.0), steady(72.0, 80.0, ACTIVE), idle(80.0, 85.0))
    assert active_onsets(later, again) == [28.0, 72.0]  # 过了持续时间，又是作者放的


def test_select_long_after_the_skill_must_have_recharged_without_a_marker_is_asked():
    # 电弧那样：28 秒点开放了技能，之后头顶一直没读到就绪标记（画面上没有标记），但持续 25 秒、技力最慢 40 秒，
    # 最迟 65 游戏秒以后技能一定又好了。之后很久才点开她、点开后也看不到直接后果：看不出放没放，按放了算、要核对
    lasting = (SkillInfo(2, SkillTrigger.MANUAL, duration=(25.0, 25.0), recharge=(12.5, 40.0)),)
    rs = readings(idle(20.0, 24.0), steady(24.0, 28.0), idle(28.4, 150.0))
    selects = [select_at(27.5, 28.0), select_at(60.0, 60.4), select_at(120.0, 120.4)]
    events = skill_events([operator(lasting)], selects, {0: rs})
    # 60 秒那次离上一次释放 32 游戏秒，技能还可能没好，没有标记不说明什么：只是点开看了看
    assert [(e.released, e.select, e.unsure, e.basis) for e in events] == [
        (28.0, 0, False, ReleaseBasis.SELECT),
        (120.4, 2, True, ReleaseBasis.UNSEEN),
    ]
    draft = compiled([operator(lasting)], selects, events)
    (item,) = items_at(draft, "/opers/0/skill_usage")
    assert "很久没读到" in item["reason"]
    # 按游戏秒量：同样的视频时间、2 倍速时只过了一半，还不够久
    halved = skill_events([operator(lasting)], selects, {0: rs}, game=lambda t: t / 2)
    assert [e.released for e in halved] == [28.0]
    # 技能机制说不准（持续时间不定、例如弹药技能）时不推断
    ammo = (SkillInfo(2, SkillTrigger.MANUAL, recharge=(12.5, 40.0)),)
    assert [e.released for e in skill_events([operator(ammo)], selects, {0: rs})] == [28.0]


def test_skill_seen_running_without_a_marker_restarts_the_wait_for_the_next_ready():
    # 标记一直没画出来的干员：30–55 秒头顶是深色标记（放过一次，拿不准），62 秒点开看了看。离那次释放 32 游戏秒，
    # 按机制最快要 25+12.5 秒才能又好：不算“早该又好了”，起点不退回 18 秒的部署
    lasting = (SkillInfo(2, SkillTrigger.MANUAL, duration=(25.0, 25.0), recharge=(12.5, 40.0)),)
    rs = readings(idle(20.0, 30.0), steady(30.0, 55.0, ACTIVE), idle(55.2, 80.0))
    events = skill_events([operator(lasting)], [select_at(62.0, 62.4)], {0: rs})
    assert [(e.released, e.basis) for e in events] == [(30.0, ReleaseBasis.ACTIVE)]
    # 电弧那样：20–22 秒读到过就绪，之后标记没画出来，50 秒只误读了两下深色标记（算成一次拿不准的释放），100 秒点开。
    # 只闪两下看不出技能真的生效过，不拿来当起点：从 22 秒的就绪算已经超过 25+40+2，看不出放没放
    flash = readings(idle(18.0, 20.0), steady(20.0, 22.0), idle(22.2, 50.0), [(50.0, ACTIVE), (51.0, ACTIVE)])
    flash += idle(51.2, 120.0)
    later = skill_events([operator(lasting)], [select_at(100.0, 100.4)], {0: flash})
    assert [(e.released, e.basis) for e in later if e.released is not None] == [
        (50.0, ReleaseBasis.ACTIVE),
        (100.4, ReleaseBasis.UNSEEN),
    ]


def test_pressing_stop_while_the_skill_lasts_is_an_early_stop_not_a_release():
    # 28 秒放的技能，36 秒点开按 STOP，面板消失以后技能就结束了
    rs = readings(idle(20.0, 24.0), steady(24.0, 28.0), steady(28.0, 36.0, ACTIVE), idle(36.4, 50.0))
    stop = replace(select_at(36.0, 36.4), stop=True)
    (found,) = skill_stops([operator()], [stop], {0: rs})
    assert (found.deploy, found.select) == (0, 0)
    # 点开看了看、没按：之后头顶还是生效的标记
    still = readings(idle(20.0, 24.0), steady(24.0, 28.0), steady(28.0, 42.0, ACTIVE), idle(42.0, 50.0))
    assert skill_stops([operator()], [stop], {0: still}) == []
    # 技能按钮没显示 STOP：不是提前结束，也不算一次释放
    assert skill_stops([operator()], [select_at(36.0, 36.4)], {0: rs}) == []
    assert [e.released for e in skill_events([operator()], [stop], {0: rs})] == [28.0]


def test_stop_shown_on_the_panel_is_read_into_the_select(res, tmp_path):
    frames = g_frames(
        (300, normal(boxes=((0, 0),))), (7, g_side(10, "冻河", stop=True)), (100, normal(boxes=((0, 0),)))
    )
    _, selects, *_ = follow(res, frames, tmp_path, [deploy(10.0, "冻河", location=(0, 0))])
    assert [s.stop for s in selects] == [True]


def test_when_the_panel_starts_showing_ready_is_read_into_the_select(res, tmp_path):
    """面板开了 4 秒，后 1.2 秒技能按钮显示 READY：记下开始显示的时刻；点开时就显示的记点开时刻；没显示过的为 None。"""
    charge = g_side(10, "冻河")
    shown = replace(charge, ready=True)
    cases = [((28, charge), (12, shown)), ((40, shown),), ((40, charge),)]
    got = []
    for k, panel in enumerate(cases):
        frames = g_frames((300, normal(boxes=((0, 0),))), *panel, (100, normal(boxes=((0, 0),))))
        _, selects, *_ = follow(res, frames, tmp_path / str(k), [deploy(10.0, "冻河", location=(0, 0))])
        got.append((selects[0].start, selects[0].ready))
    (start, ready), (start_shown, ready_shown), (_, never) = got
    assert start == 30.0 and 32.7 <= ready <= 32.9
    assert ready_shown == start_shown
    assert never is None


def test_unit_that_flew_to_another_tile_is_found_by_the_detector(res, tmp_path):
    # 予愿安洁莉娜部署在 (2, 1)，放技能后飞到 (0, 0)；19 秒点开她之前，检测框框到的是 (0, 0)
    frames = g_frames((150, normal(boxes=((2, 1),))), (50, normal(boxes=((0, 0),))))
    finder, samples, _ = skill_finder(res, frames, tmp_path)
    events = [deploy(5.0, "予愿安洁莉娜", location=(2, 1))]
    location, proof = finder.position(samples, events, 0, 19.0, "position-01.jpg")
    assert location == (Candidate((0, 0), 0.95),) and proof
    # 还在部署格：照实给出部署格，草稿不写设置单位坐标
    location, _ = finder.position(samples, events, 0, 12.0, "position-02.jpg")
    assert location == (Candidate((2, 1), 1.0),)


def test_flying_unit_box_off_the_tile_center_is_a_pending_guess(res, tmp_path):
    # 飞在空中的单位画得偏：框的格心区域对不上任何格子，按框的中心对到最近的格子，和部署格一起列为候选（待确认）
    frames = g_frames((150, normal(boxes=((2, 1),))), (50, normal(boxes=((0, 0),))))
    finder, samples, tl = skill_finder(res, frames, tmp_path)
    x, y = SCREEN[(0, 0)]
    flying = [Box(round(x) - 40, round(y) - 15, 80, 30, 0.8)]
    finder.detector = lambda img: flying if tl.at(img).boxes == ((0, 0),) else tl.detector(img)
    events = [deploy(5.0, "予愿安洁莉娜", location=(2, 1))]
    location, proof = finder.position(samples, events, 0, 19.0, "position-01.jpg")
    assert location == (Candidate((0, 0), 0.5), Candidate((2, 1), 0.5)) and proof


def test_card_is_available_by_the_cost_on_the_card_not_the_data_cost():
    # 凛御银灰那样改了待部署区费用：卡上写 6 费，这次部署的费用降幅（数据费用）是 12；费用每 0.5 秒回 1
    card = Card("sniper", 6, None, False, (100, 600, 160, 700))
    samples = [Sample(i, i * 0.5, Screen.BATTLE, i, None, (card,)) for i in range(16)]
    assert available_since(samples, 15, card, 12, redeploy=False).time == 3.0
    # 卡片读不出时退回到费用降幅
    blind = [replace(s, cards=None) for s in samples]
    assert available_since(blind, 15, None, 12, redeploy=False).time == 6.0
    # 卡片在冷却：从冷却结束算起
    cooling = [replace(s, cards=(replace(card, cooldown=s.index < 10),)) for s in samples]
    assert available_since(cooling, 15, card, 12, redeploy=True).time == 5.0
