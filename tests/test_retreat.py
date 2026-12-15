"""撤退与离场：合成的扫描读数和合成画面（常规机位上格子变白表示有单位）经过 follow_up 得到撤退和离场列表，再编译成
草稿、定稿。资源来自本地假上游（tests/fake_upstream.py）：突袭地图 3 列 2 行，凯尔希带召唤物 Mon3tr，另有同名干员
Mon3tr；本关有 0 费装置路障，地图上预先摆着指挥终端和翻板。"""

from dataclasses import replace

import pytest
from test_deploy_confirm import PREPLACED
from test_draft_compiler import compile_, deploy, items_at, observe
from test_skills import G, g_frames, g_side, normal, skill_finder
from test_summon_flow import choose, deploy_event, draft_of, finalize, rejected

from maavideo2copilot.analyze.pipeline import follow_up
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.draft.compiler import (
    OCCUPIED_REASON,
    REDEPLOY_REASON,
    RETREAT_PREPLACED_REASON,
    SAME_UNIT_REASON,
)
from maavideo2copilot.draft.format import ACTION, FIELD
from maavideo2copilot.observation import (
    Candidate,
    Departure,
    DeploySignals,
    Evidence,
    Flag,
    LeaveReason,
    Retreat,
    UnitKind,
)
from maavideo2copilot.resources import open_resources

TILE = (2, 1)
GONE = (Evidence("leave-01-after.jpg", "离场后", 0.0),)


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


def followed(res, frames, tmp_path, events, preplaced=None):
    """follow_up 的结果：(部署, 点选, 技能事件, 读不到标记的部署, 撤退, 离场列表)。"""
    finder, samples, tl = skill_finder(res, frames, tmp_path, preplaced=preplaced)
    finder.units = list(finder.devices)  # 没跑 find：面板也要认得出本关的关卡装置
    return follow_up(finder, samples, events, tl.classify)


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
    assert draft["copilot"]["actions"][:2] == [
        {"type": "Deploy", "name": "冻河", "location": [2, 1], "direction": "Right"},
        {"type": "Retreat", "name": "冻河"},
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
    assert draft["copilot"]["actions"][2] == {"type": "Retreat", "location": [2, 1]}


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
    assert draft["copilot"]["actions"][1] == {"type": "Retreat", "location": [1, 1]}
    [item] = items_at(draft, "/actions/1")
    assert item["kind"] == ACTION and item["reason"] == RETREAT_PREPLACED_REASON.format("指挥终端")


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
    assert draft["copilot"]["actions"][2] == {"type": "Retreat", "name": "Mon3tr", "role": "medic"}
    # 召唤物 Mon3tr 按格子撤退，不写 role
    summon = [deploy_event("凯尔希", (2, 0)), deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=30.0)]
    draft = draft_of(res, summon, retreats=[replace(retreat, location=(Candidate((1, 0), 1.0),))])
    assert draft["copilot"]["actions"][2] == {"type": "Retreat", "location": [1, 0]}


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


def test_overlapping_deploy_without_retreat_or_departure_is_still_rejected(res):
    draft = operators_on(res)
    [item] = items_at(draft, "/actions/2/location")
    assert OCCUPIED_REASON.format("/actions/1") in item["reason"]
    issues = rejected(choose(draft))
    assert any("/actions/2：格子 [2, 1] 已经被 /actions/1 部署的 能天使 占用" in m for m in issues), issues
    # 召唤物和关卡装置也一样
    devices = [
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=30.0),
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=40.0),
    ]
    issues = rejected(choose(draft_of(res, devices)))
    assert any("/actions/1：格子 [1, 0] 已经被 /actions/0 部署的 障碍物 占用" in m for m in issues), issues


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
