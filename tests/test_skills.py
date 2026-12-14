"""点选场上单位、技能就绪和释放、后续证据：合成的读数序列经过 DeployFinder 和 analyze.skills。
资源来自本地假上游（tests/fake_upstream.py）。"""

from dataclasses import replace

import pytest
from test_deploy_confirm import F, drag, finder_of, side, timeline
from test_draft_compiler import cands, deploy, evidence

from maavideo2copilot.analyze.identity import Identity
from maavideo2copilot.analyze.skills import (
    ACTIVE,
    IDLE,
    READY,
    SelectRead,
    Span,
    associate,
    ready_spans,
    revise,
    skill_events,
)
from maavideo2copilot.observation import (
    Candidate,
    Direction,
    Evidence,
    SkillInfo,
    SkillTrigger,
    UnitSelect,
)
from maavideo2copilot.resources import open_resources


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


def test_select_goes_to_the_latest_deploy_of_that_name_before_it():
    events = [deploy(10.0, "冻河"), deploy(20.0, "凯尔希"), deploy(30.0, "冻河")]
    assert associate(events, 25.0, "冻河") == 0
    assert associate(events, 35.0, "冻河") == 2
    assert associate(events, 15.0, "凯尔希") is None  # 还没部署
    assert associate(events, 35.0, None) is None  # 名字读不准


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
