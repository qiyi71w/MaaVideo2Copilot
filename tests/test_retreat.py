"""撤退与离场：合成的扫描读数和合成画面（常规机位上格子变白表示有单位）经过 follow_up 得到撤退和离场列表，再编译成
草稿、定稿。资源来自本地假上游（tests/fake_upstream.py）：突袭地图 3 列 2 行，凯尔希带召唤物 Mon3tr，另有同名干员
Mon3tr；本关有 0 费装置路障，地图上预先摆着指挥终端和翻板。"""

import copy
from dataclasses import replace

import pytest
from test_deploy_confirm import PREPLACED, F, finder_of, side, timeline
from test_draft_compiler import compile_, deploy, items_at, observe
from test_skills import READY, G, g_frames, g_side, normal, skill_finder
from test_summon_flow import choose, deploy_event, draft_of, finalize, rejected

from maavideo2copilot.analyze.pipeline import follow_up
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.draft.compiler import (
    OCCUPIED_REASON,
    REDEPLOY_REASON,
    RETREAT_PREPLACED_REASON,
    SAME_UNIT_REASON,
)
from maavideo2copilot.draft.format import ACTION, CATEGORY, DELETE, FIELD
from maavideo2copilot.observation import (
    Candidate,
    Departure,
    DeploySignals,
    Evidence,
    Flag,
    LeaveReason,
    Retreat,
    Unit,
    UnitKind,
)
from maavideo2copilot.resources import open_resources

TILE = (2, 1)
GONE = (Evidence("leave-01-after.jpg", "离场后", 0.0),)


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


def followed(res, frames, tmp_path, events, preplaced=None, kills=(), geo=None):
    """follow_up 的结果：(部署, 点选, 技能事件, 读不到标记的部署, 撤退, 离场列表)。kills 是击杀数读数，geo 包装
    部署识别用的格子换算（例如模拟镜头移动）。"""
    finder, samples, tl = skill_finder(res, frames, tmp_path, preplaced=preplaced)
    finder.units = list(finder.devices)  # 没跑 find：面板也要认得出本关的关卡装置
    if geo is not None:
        finder.geo = geo(finder.geo)
    f = follow_up(finder, samples, events, tl.classify, kills=kills)
    return f.deployments, f.selects, f.skill_events, f.unread, f.retreats, f.departures


def tocka(t=10.0, paid=18):
    """冻河部署在 TILE，部署时费用降了 paid。"""
    return replace(deploy(t, "冻河", location=TILE), signals=DeploySignals(cost_drop=paid))


def withdrawn(after_cost):
    """冻河 10 秒放下（格子变白，剩余可放置角色 7 → 6），20 秒点开撤下：费用 10 → after_cost，剩余可放置角色回到 7。"""
    on = {"white": (TILE,), "boxes": (TILE,), "remaining": 6}
    return g_frames(
        (100, normal(remaining=7)),
        (100, normal(**on)),
        (6, g_side(10, "冻河", remaining=6)),
        (100, G(cost=after_cost, remaining=7)),
    )


def test_unit_gone_after_being_opened_is_a_retreat_written_by_name(res, tmp_path):
    events, selects, skills, _, retreats, departures = followed(res, withdrawn(19), tmp_path, [tocka()])
    assert [(r.deploy, r.select, r.refund, r.expected) for r in retreats] == [(0, 0, 9, 9)]
    assert departures == [] and not [e for e in skills if e.released is not None]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    # 撤退的条件是上一个动作结束：点开前等了 8 秒，择时，没有锚点，全部用前置延时
    assert draft["copilot"]["actions"][:2] == [
        {"type": "Deploy", "name": "冻河", "location": [2, 1], "direction": "Right"},
        {"type": "Retreat", "name": "冻河", "pre_delay": 8000},
    ]
    assert not items_at(draft, "/actions/1")  # 返还 9 = 付出 18 的一半
    # 撤退的证据：点选面板，以及撤退前后的画面
    assert [e["image"] for e in draft["evidence"][1]] == [
        selects[0].evidence[0].image,
        "retreat-01-before.jpg",
        "retreat-01-after.jpg",
    ]
    assert not [e for e in draft["unit_events"] if e["kind"] == "select"]  # 撤退的点选不再单列


def test_operator_refund_that_does_not_match_half_the_paid_cost_is_asked(res, tmp_path):
    events, selects, _, _, retreats, _ = followed(res, withdrawn(15), tmp_path, [tocka()])
    assert [(r.refund, r.expected) for r in retreats] == [(5, 9)]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    [item] = items_at(draft, "/actions/1")
    assert item["kind"] == ACTION and "跳升了 5" in item["reason"] and "应返还一半（向下取整）即 9" in item["reason"]


def test_opened_but_still_there_is_not_a_retreat(res, tmp_path):
    on = {"white": (TILE,), "boxes": (TILE,), "remaining": 6}
    frames = g_frames(
        (100, normal(remaining=7)), (100, normal(**on)), (6, g_side(10, "冻河", remaining=6)), (100, normal(**on))
    )
    *_, retreats, departures = followed(res, frames, tmp_path, [tocka()])
    assert retreats == [] and departures == []


def test_two_operators_retreated_back_to_back_are_both_retreats(res, tmp_path):
    # 20 秒点开冻河撤下（剩余可放置角色 5 → 6），0.4 秒后又点开塔露拉撤下（6 → 7）；检测器一直没框到两人，格子的
    # 画面也看不出变化。第一次撤退只看第二次点开以前的读数，不然看到的是一下子加了 2
    events = [tocka(), deploy(10.5, "塔露拉", location=(1, 0))]
    both = (TILE, (1, 0))
    frames = g_frames(
        (100, normal(remaining=7)),
        (100, normal(white=both, remaining=5)),
        (2, g_side(10, "冻河", remaining=5)),
        (4, normal(white=both, remaining=6)),
        (4, g_side(10, "塔露拉", remaining=6)),
        (100, normal(white=both, remaining=7)),
    )
    *_, retreats, departures = followed(res, frames, tmp_path, events)
    assert [r.deploy for r in retreats] == [0, 1] and departures == []


def barricades(*, after):
    """两个路障（不占部署位）在 (1, 0) 和 (2, 1)，20 秒点开路障，之后还白着的格子是 after。"""
    return g_frames(
        (100, normal()),
        (100, normal(white=((1, 0), TILE))),
        (6, g_side(10, "路障")),
        (100, normal(white=after)),
    )


def test_summon_or_device_retreat_is_written_by_the_tile_that_emptied(res, tmp_path):
    events = [
        deploy_event("路障", (1, 0), UnitKind.DEVICE, None, t=5.0),
        deploy_event("路障", TILE, UnitKind.DEVICE, None, t=8.0),
    ]
    events, selects, _, _, retreats, _ = followed(res, barricades(after=((1, 0),)), tmp_path, events)
    assert selects[0].deploy is None  # 两个同名的同时在场，点选本身对不上是哪一个
    assert [(r.deploy, r.location, r.refund, r.expected) for r in retreats] == [
        (1, (Candidate(TILE, 1.0),), None, None)
    ]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    assert draft["copilot"]["actions"][2] == {"type": "Retreat", "location": [2, 1], "pre_delay": 8000}


def test_retreat_among_same_name_units_that_cannot_be_told_apart_asks_the_tile(res, tmp_path):
    events = [
        deploy_event("路障", (1, 0), UnitKind.DEVICE, None, t=5.0),
        deploy_event("路障", TILE, UnitKind.DEVICE, None, t=8.0),
    ]
    events, selects, _, _, retreats, _ = followed(res, barricades(after=()), tmp_path, events)
    [retreat] = retreats
    assert retreat.deploy is None and {c.value for c in retreat.location} == {(1, 0), TILE}
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    [item] = items_at(draft, "/actions/2/location")
    assert item["kind"] == FIELD and {tuple(c["value"]) for c in item["candidates"]} == {(1, 0), TILE}


def same_name_on_field(*, after, remaining):
    """凯尔希在 (2, 0)、召唤物 Mon3tr 在 (1, 0)、干员 Mon3tr 在 TILE，20 秒点开 Mon3tr，之后还白着的格子是 after、
    剩余可放置角色是 remaining（点开前 5）。"""
    events = [
        deploy_event("凯尔希", (2, 0), t=5.0),
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=8.0),
        deploy_event("Mon3tr", TILE, t=9.0, role=(Candidate("medic", 1.0),)),
    ]
    frames = g_frames(
        (100, normal(remaining=7)),
        (100, normal(white=((2, 0), (1, 0), TILE), remaining=5)),
        (6, g_side(10, "Mon3tr", remaining=5)),
        (100, normal(white=after, remaining=remaining)),
    )
    return frames, events


@pytest.mark.parametrize(
    ("after", "remaining", "retreated"),
    [(((2, 0), TILE), 5, 1), (((2, 0), (1, 0)), 6, 2)],
    ids=["summon-removed", "operator-removed"],
)
def test_retreat_with_a_same_name_operator_and_summon_on_the_field_goes_by_the_emptied_tile(
    res, tmp_path, after, remaining, retreated
):
    # 召唤物不占部署位，撤下它时剩余可放置角色不变，只有它那一格空了：仍是召唤物的撤退；撤下干员时剩余数加 1
    frames, events = same_name_on_field(after=after, remaining=remaining)
    *_, retreats, departures = followed(res, frames, tmp_path, events)
    assert [r.deploy for r in retreats] == [retreated] and departures == []


def misread_barricades(*extra):
    """两个路障：(1, 0) 的格子认得准；另一个其实放在 (0, 1)，部署时记成拿不准的 (2, 1)。extra 是另外的部署。"""
    unsure = (Candidate(TILE, 0.5), Candidate((1, 1), 0.3))
    return [
        deploy_event("路障", (1, 0), UnitKind.DEVICE, None, t=5.0),
        replace(deploy_event("路障", TILE, UnitKind.DEVICE, None, t=8.0), location=unsure),
        *extra,
    ]


def opened_twice(also=()):
    """20 秒点开路障撤下 (1, 0)，25.6 秒又点开路障撤下 (0, 1)；also 里的格子在第一次点开前白着、第二次点开后空了。"""
    return g_frames(
        (100, normal()),
        (100, normal(white=((1, 0), (0, 1), *also))),
        (6, g_side(10, "路障")),
        (50, normal(white=((0, 1), *also))),
        (6, g_side(10, "路障")),
        (100, normal()),
    )


def test_second_open_of_a_same_name_device_whose_tile_was_misread_is_a_retreat(res, tmp_path):
    # 第二次点开时场上只剩一个路障，记下的格子没变，全图只有 (0, 1) 回到了部署以前的样子
    *_, retreats, _ = followed(res, opened_twice(), tmp_path, misread_barricades())
    assert [(r.select, r.deploy) for r in retreats] == [(0, 0), (1, 1)]


def test_tile_recorded_by_an_earlier_deploy_does_not_count_as_another_change(res, tmp_path):
    # 冻河记在 (1, 1)，第二次点开路障的同时它也离场了：那一格的变化归冻河，全图仍只有 (0, 1) 一格
    events = misread_barricades(deploy_event("冻河", (1, 1), UnitKind.OPERATOR, t=9.0))
    *_, retreats, _ = followed(res, opened_twice(also=((1, 1),)), tmp_path, events)
    assert [(r.select, r.deploy) for r in retreats] == [(0, 0), (1, 1)]


def test_two_unrecorded_tiles_changed_is_not_taken_as_the_retreat(res, tmp_path):
    # (0, 1) 和没有记下部署的 (1, 1) 都回到了部署以前的样子：不止一格，认不出撤下的是哪一格
    *_, retreats, _ = followed(res, opened_twice(also=((1, 1),)), tmp_path, misread_barricades())
    assert [(r.select, r.deploy) for r in retreats] == [(0, 0)]


def test_opened_same_name_unit_that_left_later_is_one_retreat_not_departures(res, tmp_path):
    # 两个占用部署位的路障，30 秒点开其中一个，紧接着切到别的画面；回来时两格都看着空了，“剩余可放置角色”只加了 1
    events = [
        replace(deploy_event("路障", spot, UnitKind.DEVICE, None, t=t), signals=DeploySignals(remaining_change=-1))
        for spot, t in (((1, 0), 9.0), (TILE, 9.2))
    ]
    frames = g_frames(
        (95, normal(remaining=7)),
        (205, normal(white=((1, 0), TILE), remaining=5)),
        (6, g_side(10, "路障", remaining=5)),
        (30, G(Screen.OTHER, 10)),
        (100, normal(remaining=6)),
    )
    *_, retreats, departures = followed(res, frames, tmp_path, events)
    assert departures == []
    [retreat] = retreats
    assert retreat.select == 0 and retreat.deploy is None
    assert {c.value for c in retreat.location} == {(1, 0), TILE}


def test_retreat_of_a_unit_placed_by_the_stage_is_asked(res, tmp_path):
    # 指挥终端预先摆在 (1, 1)：20 秒点开它，之后格子空了
    frames = g_frames((200, normal(white=((1, 1),))), (6, g_side(10, "指挥终端")), (100, normal()))
    events = [deploy(5.0, "冻河", location=TILE)]
    events, selects, _, _, retreats, _ = followed(res, frames, tmp_path, events, preplaced=PREPLACED)
    assert [(r.deploy, r.preplaced, r.location) for r in retreats] == [(None, "指挥终端", (Candidate((1, 1), 1.0),))]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    assert draft["copilot"]["actions"][1] == {"type": "Retreat", "location": [1, 1], "pre_delay": 8000}
    [item] = items_at(draft, "/actions/1")
    assert item["kind"] == ACTION and item["reason"] == RETREAT_PREPLACED_REASON.format("指挥终端")


def terminal_opened(after):
    """指挥终端预先摆在 (1, 1)，头顶有就绪标记；20 秒点开它按了“启动！”，之后的常规机位画面是 after。"""
    ready = normal(white=((1, 1),), boxes=((1, 1),), marker=READY)
    return g_frames((200, ready), (6, g_side(10, "指挥终端")), (100, after))


def device_follow(res, tmp_path, frames):
    finder, samples, tl = skill_finder(res, frames, tmp_path, preplaced=PREPLACED)
    finder.units = list(finder.devices)
    return follow_up(finder, samples, [deploy(5.0, "冻河", location=TILE)], tl.classify)


def test_pressing_the_skill_of_a_preplaced_device_is_not_a_retreat(res, tmp_path):
    # 按了技能以后终端外观变了（格子不再是原来的样子），检测框还框得到它，头顶的就绪标记没了
    found = device_follow(res, tmp_path, terminal_opened(normal(boxes=((1, 1),))))
    assert found.retreats == []
    assert [(s.select, s.name, s.location) for s in found.device_skills] == [(0, "指挥终端", (1, 1))]
    obs = replace(observe(found.deployments), selects=tuple(found.selects), device_skills=tuple(found.device_skills))
    draft = compile_(obs)
    assert draft["copilot"]["actions"][1] == {"type": "Skill", "location": [1, 1]}  # 按格子写，不列撤下的待确认项
    assert not items_at(draft, "/actions/1")


def test_preplaced_device_that_really_vanished_is_still_a_retreat_to_check(res, tmp_path):
    found = device_follow(res, tmp_path, terminal_opened(normal()))
    assert found.device_skills == []
    assert [(r.preplaced, r.location) for r in found.retreats] == [("指挥终端", (Candidate((1, 1), 1.0),))]


def terminal_unread(after_cost):
    """指挥终端预先摆在 (1, 1)，头顶的标记读不出（例如被顶栏挡住）；20 秒点开它，费用 30 → after_cost，之后格子上
    的样子变了（终端亮起来，不再是原来的样子）。"""
    before = G(cost=30, white=((1, 1),), marker=None)
    return g_frames((200, before), (6, g_side(30, "指挥终端", marker=None)), (100, G(cost=after_cost, marker=None)))


def costly_follow(res, tmp_path, frames):
    """本关的指挥终端技能消耗费用（cost_devices）。"""
    finder, samples, tl = skill_finder(res, frames, tmp_path, preplaced=PREPLACED)
    finder.units = list(finder.devices)
    events = [deploy(5.0, "冻河", location=TILE)]
    return follow_up(finder, samples, events, tl.classify, cost_devices=frozenset({"指挥终端"}))


def test_cost_spent_on_a_preplaced_device_with_an_unread_marker_is_its_skill(res, tmp_path):
    found = costly_follow(res, tmp_path, terminal_unread(10))
    assert found.retreats == []
    assert [(s.select, s.name, s.location) for s in found.device_skills] == [(0, "指挥终端", (1, 1))]
    draft = compile_(
        replace(observe(found.deployments), selects=tuple(found.selects), device_skills=tuple(found.device_skills))
    )
    assert draft["copilot"]["actions"][1] == {"type": "Skill", "location": [1, 1]}


def test_preplaced_device_changed_without_evidence_of_its_skill_is_asked_as_a_possible_skill(res, tmp_path):
    # 费用没降、标记读不出：看不出按没按技能，按撤下列待确认项，原因里提示也可能是按了技能，候选里有删除
    found = costly_follow(res, tmp_path, terminal_unread(30))
    assert found.device_skills == []
    assert [(r.preplaced, r.location) for r in found.retreats] == [("指挥终端", (Candidate((1, 1), 1.0),))]
    draft = compile_(replace(observe(found.deployments), selects=tuple(found.selects), retreats=tuple(found.retreats)))
    [item] = items_at(draft, "/actions/1")
    assert item["kind"] == ACTION and "也可能是按了这个装置的技能" in item["reason"]
    assert DELETE in [c["value"] for c in item["candidates"]]


def test_cost_dropped_by_a_deploy_just_before_opening_is_not_the_device_skill(res, tmp_path):
    # 19 秒拖卡部署，放下后费用 30 → 10，只读到一次就点开了终端；终端没按技能，之后它的格子空了。费用降是那次部署
    # 扣的，不算按了技能：仍按撤下预置单位列待确认项
    frames = g_frames(
        (190, G(cost=30, white=((1, 1),), marker=None)),
        (8, G(Screen.BATTLE_SIDE, 30, name="冻河", icon=True, marker=None)),
        (2, G(cost=10, white=((1, 1),), marker=None)),
        (6, g_side(10, "指挥终端", marker=None)),
        (100, G(cost=10, marker=None)),
    )
    found = costly_follow(res, tmp_path, frames)
    assert found.device_skills == []
    assert [(r.preplaced, r.location) for r in found.retreats] == [("指挥终端", (Candidate((1, 1), 1.0),))]


def test_operator_gone_without_being_opened_is_a_departure(res, tmp_path):
    on = {"white": (TILE,), "boxes": (TILE,), "remaining": 6}
    frames = g_frames((100, normal(remaining=7)), (200, normal(**on)), (200, normal(remaining=7)))
    *_, retreats, departures = followed(res, frames, tmp_path, [tocka()])
    assert retreats == []
    assert [(x.deploy, x.reason) for x in departures] == [(0, LeaveReason.DEFEATED)]
    assert 30.0 <= departures[0].video_time <= 31.0


def test_departure_is_listed_and_not_written_as_an_action():
    gone = Departure(0, 30.0, LeaveReason.CONSUMED, GONE)
    draft = compile_(
        replace(observe([deploy(10.0, "冻河"), deploy(40.0, "塔露拉", location=(2, 1))]), departures=(gone,))
    )
    assert [a["type"] for a in draft["copilot"]["actions"]] == ["Deploy", "Deploy", "SkillDaemon"]
    assert draft["departures"] == [
        {
            "id": "l1",
            "unit": "/actions/0",
            "pointer": "/actions/1",
            "video_time": 30.0,
            "game_time": None,
            "game_time_error": None,
            "reason": "consumed",
            "message": "离场（被触发后消耗）：单位消失的同时击杀数增加",
            "evidence": [{"image": "leave-01-after.jpg", "note": "离场后", "video_time": 0.0}],
        }
    ]


def test_redeploy_explained_by_a_retreat_or_departure_is_not_asked():
    first, again = deploy(10.0, "德克萨斯"), deploy(40.0, "德克萨斯", flags=[Flag.REDEPLOY])
    retreat = Retreat(20.0, None, 0, (Candidate((1, 1), 1.0),), None, None, GONE)
    for obs in (
        replace(observe([first, again]), retreats=(retreat,)),
        replace(observe([first, again]), departures=(Departure(0, 30.0, LeaveReason.DEFEATED, GONE),)),
    ):
        draft = compile_(obs)
        assert not [p for p in draft["pending"] if p["reason"] == REDEPLOY_REASON]
        assert not items_at(draft, f"/actions/{len(draft['copilot']['actions']) - 2}/location")


def test_retreat_follows_the_deploy_name_and_role_of_a_same_name_operator(res):
    events = [deploy_event("凯尔希", (2, 0)), deploy_event("Mon3tr", TILE, t=30.0, role=(Candidate("medic", 1.0),))]
    retreat = Retreat(40.0, None, 1, (Candidate(TILE, 1.0),), None, None, GONE)
    draft = draft_of(res, events, retreats=[retreat])
    # 撤退在上一个动作结束 10 秒后：择时动作，没有锚点，全部用前置延时
    assert draft["copilot"]["actions"][2] == {"type": "Retreat", "name": "Mon3tr", "role": "medic", "pre_delay": 10000}
    # 召唤物 Mon3tr 按格子撤退，不写 role
    summon = [deploy_event("凯尔希", (2, 0)), deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=30.0)]
    draft = draft_of(res, summon, retreats=[replace(retreat, location=(Candidate((1, 0), 1.0),))])
    assert draft["copilot"]["actions"][2] == {"type": "Retreat", "location": [1, 0], "pre_delay": 10000}


def test_retreat_of_a_deploy_with_an_unsure_name_asks_the_same_name():
    unsure = deploy(10.0, "冻河", operator=(Candidate("冻河", 0.6), Candidate("塔露拉", 0.3)))
    retreat = Retreat(20.0, None, 0, (Candidate((1, 1), 1.0),), None, None, GONE)
    draft = compile_(replace(observe([unsure]), retreats=(retreat,)))
    [item] = items_at(draft, "/actions/1/name")
    assert SAME_UNIT_REASON.format("/actions/0") in item["reason"]


def operators_on(res, retreats=(), departures=()):
    """凯尔希放在 (2, 0)，能天使先后放在 TILE 两次（第二次带再部署标记）。"""
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("能天使", TILE, t=30.0),
        replace(deploy_event("能天使", TILE, t=50.0), flags=frozenset({Flag.REDEPLOY})),
    ]
    return draft_of(res, events, retreats=retreats, departures=departures)


def test_redeploy_on_the_same_tile_after_a_retreat_or_departure_finalizes(res):
    retreat = Retreat(40.0, None, 1, (Candidate(TILE, 1.0),), None, None, GONE)
    after_retreat = operators_on(res, retreats=[retreat])
    assert [a["type"] for a in after_retreat["copilot"]["actions"]] == [
        "Deploy",
        "Deploy",
        "Retreat",
        "Deploy",
        "SkillDaemon",
    ]
    copilot = finalize(choose(after_retreat))
    assert copilot["actions"][3] == {"type": "Deploy", "name": "能天使", "location": [2, 1], "direction": "Up"}
    after_departure = operators_on(res, departures=[Departure(1, 40.0, LeaveReason.DEFEATED, GONE)])
    assert after_departure["departures"][0]["pointer"] == "/actions/2"
    finalize(choose(after_departure))


def test_overlapping_an_operator_without_retreat_or_departure_is_still_rejected(res):
    draft = operators_on(res)
    [item] = items_at(draft, "/actions/2/location")
    assert OCCUPIED_REASON.format("/actions/1") in item["reason"]
    issues = rejected(choose(draft))
    assert any("/actions/2：格子 [2, 1] 已经被 /actions/1 部署的 能天使 占用" in m for m in issues), issues
    # 写了 role 的部署按干员检查：干员 Mon3tr 占着的格子上再放障碍物，照旧报错
    events = [
        deploy_event("凯尔希", (2, 0), t=10.0),
        deploy_event("Mon3tr", TILE, t=20.0, role=(Candidate("medic", 1.0),)),
        deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=30.0),
    ]
    issues = rejected(choose(draft_of(res, events)))
    assert any("/actions/2：格子 [2, 1] 已经被 /actions/1 部署的 Mon3tr 占用" in m for m in issues), issues


def crate_then(res, *later, departures=()):
    """障碍物 20 秒放在 TILE，之后 later 依次部署；中间没有撤退。"""
    return draft_of(res, [deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=20.0), *later], departures=departures)


def test_deploy_onto_a_device_without_retreat_or_departure_presumes_it_left(res):
    # 障碍物没有记到离场，之后再放障碍物、或者放能天使到同一格：草稿照旧把格子列为待确认项，确认以后定稿通过
    for later in (deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=30.0), deploy_event("能天使", TILE, t=30.0)):
        draft = crate_then(res, later)
        [item] = items_at(draft, "/actions/1/location")
        assert OCCUPIED_REASON.format("/actions/0") in item["reason"]
        actions = finalize(choose(draft))["actions"]
        assert [(a["name"], a["location"]) for a in actions[:2]] == [("障碍物", [2, 1]), (later.name[0].value, [2, 1])]


def test_deploy_onto_a_summon_without_retreat_or_departure_presumes_it_left(res):
    kaltsit = deploy_event("凯尔希", (2, 0), t=10.0)
    for later in (
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=30.0),
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=30.0),
    ):
        draft = draft_of(res, [kaltsit, deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=20.0), later])
        actions = finalize(choose(draft))["actions"]
        assert [a["location"] for a in actions[1:3]] == [[1, 0], [1, 0]]


def test_presumed_departure_hands_the_tile_to_the_newcomer(res):
    # 障碍物推定离场以后，这一格由能天使占着：之后再放障碍物报能天使占用；按格子撤退撤下的是能天使
    base = crate_then(res, deploy_event("能天使", TILE, t=30.0))
    late = choose(base)
    late["pending"].append(review("/actions/2", [crate(TILE)]))
    issues = rejected(late)
    assert any("格子 [2, 1] 已经被 /actions/1 部署的 能天使 占用" in m for m in issues), issues
    retreated = choose(base)
    retreated["pending"].append(review("/actions/2", [{"type": "Retreat", "location": list(TILE)}, crate(TILE)]))
    finalize(retreated)


def test_departure_still_follows_its_own_deploy_after_a_presumed_departure(res):
    # 障碍物推定离场以后又记到它离场：这条离场不释放能天使；能天使自己的离场照常释放
    newcomer, last = deploy_event("能天使", TILE, t=30.0), deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=50.0)
    crate_gone = Departure(0, 40.0, LeaveReason.CONSUMED, GONE)
    issues = rejected(choose(crate_then(res, newcomer, last, departures=[crate_gone])))
    assert any("/actions/2：格子 [2, 1] 已经被 /actions/1 部署的 能天使 占用" in m for m in issues), issues
    operator_gone = Departure(1, 40.0, LeaveReason.DEFEATED, GONE)
    finalize(choose(crate_then(res, newcomer, last, departures=[operator_gone])))


def test_deleting_the_earlier_device_deploy_leaves_the_result_unchanged(res):
    unconfirmed = replace(
        deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=20.0), flags=frozenset({Flag.UNCONFIRMED})
    )

    def without_first(*later):
        draft = choose(draft_of(res, [unconfirmed, *later]))
        [first] = [p for p in draft["pending"] if p["pointer"] == "/actions/0" and p["kind"] == ACTION]
        first["chosen"] = "delete"
        return draft

    # 删掉前一个障碍物：后一个障碍物照常通过
    actions = finalize(without_first(deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=30.0)))["actions"]
    assert [a.get("name") for a in actions] == ["障碍物", None]
    # 删掉以后占着格子的是能天使：再放障碍物照旧报能天使占用
    issues = rejected(
        without_first(deploy_event("能天使", TILE, t=30.0), deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=40.0))
    )
    assert any("/actions/2：格子 [2, 1] 已经被 /actions/1 部署的 能天使 占用" in m for m in issues), issues


def unconfirmed_first(res, departures):
    """先是一次没有确认的能天使部署（列删除候选）在 (2, 0)，再是凯尔希在 TILE，之后障碍物放在 TILE。"""
    events = [
        replace(deploy_event("能天使", (2, 0), t=20.0), flags=frozenset({Flag.UNCONFIRMED})),
        deploy_event("凯尔希", TILE, t=30.0),
        deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=50.0),
    ]
    draft = choose(draft_of(res, events, departures=departures))
    [first] = [p for p in draft["pending"] if p["pointer"] == "/actions/0" and p["kind"] == ACTION]
    first["chosen"] = "delete"
    return draft


def test_departure_still_frees_its_own_tile_after_an_earlier_deploy_is_deleted(res):
    # 凯尔希 40 秒离场：删掉前面的能天使以后，离场记录仍然释放凯尔希的格子，不是换成别的动作
    copilot = finalize(unconfirmed_first(res, [Departure(1, 40.0, LeaveReason.DEFEATED, GONE)]))
    assert [a.get("name") for a in copilot["actions"]] == ["凯尔希", "障碍物", None]


def test_departure_of_a_deleted_deploy_frees_nothing(res):
    # 离场的是后来被删掉的那次部署：它不释放凯尔希的格子，障碍物仍然和凯尔希重叠
    issues = rejected(unconfirmed_first(res, [Departure(0, 40.0, LeaveReason.DEFEATED, GONE)]))
    assert any("格子 [2, 1] 已经被 /actions/1 部署的 凯尔希 占用" in m for m in issues), issues


def review(pointer, actions):
    """手工补上动作的核对型待确认项。"""
    return {
        "id": "px",
        "pointer": pointer,
        "kind": "review",
        "reason": "补上动作",
        "candidates": [{"value": "none_missing", "confidence": None}, {"value": "inserted", "confidence": None}],
        "evidence": [],
        "chosen": "inserted",
        "actions": actions,
    }


def crate(tile):
    return {"type": "Deploy", "name": "障碍物", "location": list(tile), "direction": "None"}


def test_departure_after_a_deleted_action_still_comes_after_actions_inserted_before_it(res):
    # 能天使 40 秒离场（第 3 个动作之前），第 2 个动作删掉：补在第 2 个动作之前的部署时能天使还在，补在离场位置的在它之后
    events = [
        deploy_event("能天使", TILE, t=20.0),
        replace(deploy_event("凯尔希", (2, 0), t=30.0), flags=frozenset({Flag.UNCONFIRMED})),
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=50.0),
    ]
    base = choose(draft_of(res, events, departures=[Departure(0, 40.0, LeaveReason.DEFEATED, GONE)]))
    for p in base["pending"]:
        if p["pointer"] == "/actions/1" and p["kind"] == ACTION:
            p["chosen"] = "delete"
    early, late = copy.deepcopy(base), copy.deepcopy(base)
    early["pending"].append(review("/actions/1", [crate(TILE)]))
    issues = rejected(early)
    assert any("格子 [2, 1] 已经被 /actions/0" in m for m in issues), issues
    late["pending"].append(review("/actions/2", [crate(TILE)]))
    finalize(late)


def mon3tr_pair(res, then):
    """召唤物 Mon3tr 在 (1, 0)，干员 Mon3tr 在 TILE；按名字带 role 撤下干员以后，在 then 放障碍物。"""
    events = [
        deploy_event("凯尔希", (2, 0), t=10.0),
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=20.0),
        deploy_event("Mon3tr", TILE, t=30.0, role=(Candidate("medic", 1.0),)),
        deploy_event("障碍物", then, UnitKind.DEVICE, None, t=60.0),
    ]
    retreat = Retreat(40.0, None, 2, (Candidate(TILE, 1.0),), None, None, GONE)
    return choose(draft_of(res, events, retreats=[retreat]))


def test_retreat_by_name_with_role_frees_the_operator_and_not_the_same_name_summon(res):
    finalize(mon3tr_pair(res, TILE))
    # 召唤物 Mon3tr 还在 (1, 0)：按名字把它挪到凯尔希的格子上，报凯尔希占用
    draft = mon3tr_pair(res, TILE)
    moved = {"type": "SetUnitLocation", "name": "Mon3tr", "location": [2, 0]}
    draft["pending"].append(review(f"/actions/{len(draft['copilot']['actions'])}", [moved]))
    issues = rejected(draft)
    assert any("格子 [2, 0] 已经被 /actions/0 部署的 凯尔希 占用" in m for m in issues), issues


def test_set_unit_location_moves_the_occupied_tile(res):
    def with_tail(tail):
        draft = choose(draft_of(res, [deploy_event("凯尔希", (2, 0), t=20.0)]))
        moved = {"type": "SetUnitLocation", "name": "凯尔希", "location": [1, 1]}
        draft["pending"].append(review("/actions/1", [moved, *tail]))
        return draft

    finalize(with_tail([crate((2, 0))]))
    issues = rejected(with_tail([crate((1, 1))]))
    assert any("格子 [1, 1] 已经被 /actions/0 部署的 凯尔希 占用" in m for m in issues), issues
    finalize(with_tail([{"type": "Retreat", "location": [1, 1]}, crate((1, 1))]))


def test_set_unit_location_onto_a_device_presumes_it_left_but_not_onto_an_operator(res):
    events = [
        deploy_event("凯尔希", (2, 0), t=10.0),
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=20.0),
        deploy_event("能天使", TILE, t=30.0),
    ]

    def moved_to(cell):
        draft = choose(draft_of(res, events))
        draft["pending"].append(review("/actions/3", [{"type": "SetUnitLocation", "name": "凯尔希", "location": cell}]))
        return draft

    finalize(moved_to([1, 0]))
    issues = rejected(moved_to(list(TILE)))
    assert any("格子 [2, 1] 已经被 /actions/2 部署的 能天使 占用" in m for m in issues), issues


def test_retreat_role_must_be_a_role_of_that_operator(res):
    medic = (Candidate("medic", 1.0),)
    events = [deploy_event("凯尔希", (2, 0), t=10.0), deploy_event("Mon3tr", TILE, t=30.0, role=medic)]

    def with_retreat(role):
        draft = choose(draft_of(res, events))
        draft["pending"].append(review("/actions/2", [{"type": "Retreat", "name": "Mon3tr", "role": role}]))
        return draft

    issues = rejected(with_retreat("sniper"))
    assert any("撤退写了职业 role sniper，但干员 Mon3tr 没有这个职业的形态" in m for m in issues), issues
    finalize(with_retreat("medic"))


def test_refund_after_the_next_operation_belongs_to_that_operation(res, tmp_path):
    # 撤下冻河返还 5（10 → 15），紧接着点开塔露拉，之后费用跳到 24：那 9 点不算冻河的返还
    on = {"white": (TILE,), "boxes": (TILE,), "remaining": 6}
    frames = g_frames(
        (100, normal(remaining=7)),
        (100, normal(**on)),
        (6, g_side(10, "冻河", remaining=6)),
        (6, G(cost=15, remaining=7)),
        (2, g_side(15, "塔露拉", remaining=7)),
        (100, G(cost=24, remaining=7)),
    )
    *_, retreats, _ = followed(res, frames, tmp_path, [tocka()])
    assert [(r.deploy, r.refund, r.expected) for r in retreats] == [(0, 5, 9)]


def test_refund_allowance_comes_from_the_regeneration_before_the_select(res, tmp_path):
    # 点开前费用一直不涨：返还 10、应返还 9 对不上；点开前每 0.2 秒回 1 费时，返还前后两次读数之间可能多出 1 费
    on = {"white": (TILE,), "boxes": (TILE,), "remaining": 6}
    side_ = g_side(10, "冻河", remaining=6)
    flat = g_frames((100, normal(remaining=7)), (100, normal(**on)), (6, side_), (100, G(cost=20, remaining=7)))
    events, selects, _, _, retreats, _ = followed(res, flat, tmp_path / "flat", [tocka()])
    assert [(r.refund, r.expected, r.regen) for r in retreats] == [(10, 9, 0)]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    assert [p["kind"] for p in items_at(draft, "/actions/1")] == [ACTION]
    rising = g_frames(
        (100, normal(remaining=7)),
        (50, normal(**on)),
        *((2, G(cost=10 + k, **on)) for k in range(25)),
        (6, g_side(35, "冻河", remaining=6)),
        (100, G(cost=45, remaining=7)),
    )
    events, selects, _, _, retreats, _ = followed(res, rising, tmp_path / "rising", [tocka()])
    assert [(r.refund, r.expected, r.regen) for r in retreats] == [(10, 9, 1)]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    assert not items_at(draft, "/actions/1")


def test_select_after_which_the_unit_stayed_is_not_turned_into_a_retreat_later(res, tmp_path):
    # 点开冻河放技能，面板关掉以后剩余可放置角色没变、检测框还框着她；一秒多以后她被击倒：是离场，不是撤退
    on = {"white": (TILE,), "boxes": (TILE,), "remaining": 6}
    frames = g_frames(
        (100, normal(remaining=7)),
        (100, normal(**on)),
        (6, g_side(10, "冻河", remaining=6)),
        (8, normal(**on)),
        (200, normal(remaining=7)),
    )
    *_, retreats, departures = followed(res, frames, tmp_path, [tocka()])
    assert retreats == [] and [x.deploy for x in departures] == [0]


class Moved:
    """frame 帧起镜头移动了一点：之前和之后的视角不同。"""

    def __init__(self, geo, frame=100):
        self._geo, self._frame = geo, frame
        self._after = replace(geo, normal={t: (x + 1, y) for t, (x, y) in geo.normal.items()})

    def at(self, index):
        return (self._geo,) if index < self._frame else (self._after,)

    def __getattr__(self, key):
        return getattr(self._geo, key)


def test_device_retreat_needs_a_comparable_view_of_the_tile_before_the_deploy(res, tmp_path):
    # 路障在移镜前放下，移镜后点开、格子变了：部署前的画面视角不同，比不出是不是空了，不算撤退
    frames = g_frames((50, normal()), (150, normal(white=(TILE,))), (6, g_side(10, "路障")), (100, normal()))
    events = [deploy_event("路障", TILE, UnitKind.DEVICE, None, t=5.0)]
    *_, retreats, _ = followed(res, frames, tmp_path, events, geo=Moved)
    assert retreats == []


def test_a_later_guess_on_the_same_tile_is_not_a_departure(res, tmp_path):
    # 障碍物一直在 TILE；后来一次部署的格子只是猜 TILE（把握不够），或者那次部署没有确认：都不说明前一个离场了
    frames = g_frames((50, normal()), (150, normal(white=(TILE,))), (150, normal(white=(TILE, (1, 0)))))
    a = deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=5.0)
    later = deploy_event("障碍物", TILE, UnitKind.DEVICE, None, t=20.0)
    guessed = replace(later, location=(Candidate(TILE, 0.5), Candidate((1, 0), 0.4)))
    unconfirmed = replace(later, flags=frozenset({Flag.UNCONFIRMED}))
    for n, b in enumerate((guessed, unconfirmed)):
        events, _, _, _, retreats, departures = followed(res, frames, tmp_path / str(n), [a, b])
        assert departures == [], n
        # 草稿照旧把后一次部署的格子列为待确认项，由你对照视频确认
        draft = draft_of(res, events, retreats=retreats, departures=departures)
        [item] = items_at(draft, "/actions/1/location")
        assert OCCUPIED_REASON.format("/actions/0") in item["reason"], (n, item)


def test_remaining_rise_of_a_retreat_is_not_another_units_departure(res, tmp_path):
    # 撤下冻河（剩余可放置角色只加 1），同时能天使的格子画面变了两秒多、检测框还框着她：能天使没有离场
    both = (TILE, (2, 0))
    frames = g_frames(
        (100, normal(remaining=7)),
        (10, normal(white=(TILE,), boxes=(TILE,), remaining=6)),
        (90, normal(white=both, boxes=both, remaining=5)),
        (6, g_side(10, "冻河", remaining=5)),
        (22, normal(boxes=((2, 0),), remaining=6)),
        (200, normal(white=((2, 0),), boxes=((2, 0),), remaining=6)),
    )
    events = [tocka(), deploy(11.0, "能天使", location=(2, 0))]
    *_, retreats, departures = followed(res, frames, tmp_path, events)
    assert [r.deploy for r in retreats] == [0] and departures == []


def test_trap_consumed_while_the_author_opened_it_is_a_departure(res, tmp_path):
    # 点开路障的同时敌人触发了它（击杀数加 1）：是被触发后消耗，不是撤退
    frames = g_frames((50, normal()), (150, normal(white=(TILE,))), (6, g_side(10, "路障")), (200, normal()))
    kills = [(i / 10, 3 if i < 203 else 4) for i in range(0, len(frames), 2)]
    events = [deploy_event("路障", TILE, UnitKind.DEVICE, None, t=5.0)]
    *_, retreats, departures = followed(res, frames, tmp_path, events, kills=kills)
    assert retreats == [] and [(x.deploy, x.reason) for x in departures] == [(0, LeaveReason.CONSUMED)]


def test_retreat_follows_a_deploy_location_asked_for_any_reason(res):
    # 部署在镜头移动以后、视角估不出来：格子把握是 1.0 也要确认，撤退的格子跟着确认
    crate_event = deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=20.0)
    events = [replace(crate_event, flags=frozenset({Flag.VIEW_UNKNOWN}))]
    retreat = Retreat(30.0, None, 0, (Candidate((1, 0), 1.0),), None, None, GONE)
    draft = draft_of(res, events, retreats=[retreat])
    [item] = items_at(draft, "/actions/1/location")
    assert SAME_UNIT_REASON.format("/actions/0") in item["reason"] and items_at(draft, "/actions/0/location")
    draft = choose(draft)
    for p in draft["pending"]:
        if p["pointer"].endswith("/location"):
            p["chosen"] = [1, 1]
    assert finalize(draft)["actions"][1] == {"type": "Retreat", "location": [1, 1], "pre_delay": 10000}


def test_retreat_of_an_unsure_category_is_rewritten_by_the_chosen_category(res):
    unsure = replace(
        deploy_event("Mon3tr", TILE, t=30.0, role=(Candidate("medic", 1.0),)),
        kind=(Candidate(UnitKind.OPERATOR, 0.5), Candidate(UnitKind.SUMMON, 0.5)),
    )
    events = [deploy_event("凯尔希", (2, 0), t=10.0), unsure]
    retreat = Retreat(40.0, None, 1, (Candidate(TILE, 1.0),), None, None, GONE)
    draft = draft_of(res, events, retreats=[retreat])
    assert [p for p in draft["pending"] if p["kind"] == CATEGORY]
    assert draft["retreat_units"] == [{"retreat": "/actions/2", "unit": "/actions/1"}]
    operator = finalize(choose(draft, category="operator"))["actions"][2]
    assert operator == {"type": "Retreat", "name": "Mon3tr", "role": "medic", "pre_delay": 10000}
    summon = finalize(choose(draft, category="summon"))["actions"][2]
    assert summon == {"type": "Retreat", "location": [2, 1], "pre_delay": 10000}


def test_retreat_of_a_preplaced_unit_sharing_a_deployed_units_name_is_asked(res, tmp_path):
    # 地图上预先摆着障碍物（TILE），另一格又放了一个；点开以后只有预置的那个不见了
    preplaced = {TILE: Unit("障碍物", UnitKind.DEVICE, (5,))}
    frames = g_frames(
        (50, normal(white=(TILE,))),
        (150, normal(white=(TILE, (1, 0)))),
        (6, g_side(10, "障碍物")),
        (100, normal(white=((1, 0),))),
    )
    events = [deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=5.0)]
    events, selects, _, _, retreats, _ = followed(res, frames, tmp_path, events, preplaced=preplaced)
    assert [(r.deploy, r.preplaced, [c.value for c in r.location]) for r in retreats] == [(None, "障碍物", [TILE])]
    draft = compile_(replace(observe(events), selects=tuple(selects), retreats=tuple(retreats)))
    [item] = items_at(draft, "/actions/1")
    assert item["kind"] == ACTION and item["reason"] == RETREAT_PREPLACED_REASON.format("障碍物")


def test_redeploy_soon_after_a_defeat_on_the_same_tile_uses_that_tile(res, tmp_path):
    # 冻河被击倒（检测框没了，剩余可放置角色 7 → 8），一秒后把能天使拖到同一格：拖卡前 3 秒里的旧检测框不排除这一格
    frames = timeline(
        (20, F(cost=20, remaining=8)),
        (15, side(20, "冻河", icon=False, diamond=TILE, remaining=8)),
        (40, F(cost=4, remaining=7, boxes=(TILE,))),
        (10, F(cost=30, remaining=8)),
        (15, side(30, "能天使", icon=False, diamond=TILE, remaining=8)),
        (40, F(cost=10, remaining=7, boxes=(TILE,))),
    )
    finder, samples = finder_of(res, frames, tmp_path)
    events = finder.find(samples)
    assert [(e.name[0].value, e.location[0].value) for e in events] == [("冻河", TILE), ("能天使", TILE)]
    found = follow_up(finder, samples, events, lambda img, boxes: [None] * len(boxes))
    events, retreats, departures = found.deployments, found.retreats, found.departures
    assert [x.deploy for x in departures] == [0]
    assert not items_at(draft_of(res, events, retreats=retreats, departures=departures), "/actions/1/location")


def test_consumed_units_with_similar_lifetimes_stay_consumed(res, tmp_path):
    # 两个路障都放了 10.8 秒左右后被敌人触发（每次击杀数加 1）：寿命相近，但原因是被触发后消耗，不是到时消失
    frames = g_frames(
        (50, normal()),
        (10, normal(white=(TILE,))),
        (90, normal(white=(TILE, (1, 0)))),
        (10, normal(white=((1, 0),))),
        (100, normal()),
    )
    kills = [(i / 10, 0 if i < 150 else 1 if i < 160 else 2) for i in range(0, len(frames), 2)]
    events = [
        deploy_event("路障", TILE, UnitKind.DEVICE, None, t=5.0),
        deploy_event("路障", (1, 0), UnitKind.DEVICE, None, t=6.0),
    ]
    *_, departures = followed(res, frames, tmp_path, events, kills=kills)
    assert [(x.deploy, x.reason) for x in departures] == [(0, LeaveReason.CONSUMED), (1, LeaveReason.CONSUMED)]


def test_redeploy_is_explained_only_by_the_same_operator_leaving(res):
    role = (Candidate("medic", 1.0),)
    events = [
        deploy_event("凯尔希", (2, 0), t=10.0),
        deploy_event("Mon3tr", TILE, t=20.0, role=role),
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=30.0),
        replace(deploy_event("Mon3tr", (1, 1), t=50.0, role=role), flags=frozenset({Flag.REDEPLOY})),
    ]

    def asked(d):
        retreat = Retreat(40.0, None, d, (Candidate(events[d].location[0].value, 1.0),), None, None, GONE)
        draft = draft_of(res, events, retreats=[retreat])
        return any(REDEPLOY_REASON in p["reason"] for p in draft["pending"])

    assert asked(2)  # 只撤了召唤物 Mon3tr：干员 Mon3tr 还在，再部署要问
    assert not asked(1)  # 撤了干员：再部署有解释


def test_a_retreat_claims_only_one_remaining_rise(res, tmp_path):
    # 撤下冻河的同时能天使被击倒：剩余可放置角色先后加了两次 1，撤退只认领离它最近的一次，另一次仍是能天使离场的依据
    both = (TILE, (2, 0))
    frames = g_frames(
        (100, normal(remaining=7)),
        (10, normal(white=(TILE,), boxes=(TILE,), remaining=6)),
        (90, normal(white=both, boxes=both, remaining=5)),
        (6, g_side(10, "冻河", remaining=5)),
        (5, normal(white=((2, 0),), boxes=((2, 0),), remaining=6)),
        (200, normal(remaining=7)),
    )
    events = [tocka(), deploy(11.0, "能天使", location=(2, 0))]
    *_, retreats, departures = followed(res, frames, tmp_path, events)
    assert [r.deploy for r in retreats] == [0] and [x.deploy for x in departures] == [1]
