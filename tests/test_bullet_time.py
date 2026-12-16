"""子弹时间：合成的部署观测编译成草稿，再经定稿。点开场上干员以后在慢放（或暂停）里做的下一个动作前写子弹时间。"""

import copy
from dataclasses import replace

import pytest
from test_draft_compiler import cands, compile_, deploy, evidence, items_at, observe
from test_summon_flow import choose, deploy_event, draft_of, finalize, rejected

from maavideo2copilot.analyze.pipeline import pause_holds
from maavideo2copilot.analyze.report import render_report
from maavideo2copilot.draft.format import ACTION
from maavideo2copilot.observation import (
    GameClock,
    ReleaseBasis,
    Retreat,
    SkillEvent,
    SkillStop,
    SkillTrigger,
    Unit,
    UnitKind,
    UnitSelect,
)
from maavideo2copilot.resources import open_resources

SLOW, PAUSE = 0.2, 0.0


def clock(*spans) -> GameClock:
    """12–104 秒每 0.1 秒一帧的游戏时钟：spans 是 (开始, 结束, 比例)，其余 1 倍速。"""
    times = tuple(round(12.0 + 0.1 * i, 1) for i in range(921))
    rates = tuple(next((r for a, b, r in spans if a <= t <= b), 1.0) for t in times)
    return GameClock(times, rates)


def tallulah(*, ready=20.0, kind=UnitKind.OPERATOR):
    """塔露拉 14 秒部署（13.5 秒拿起卡），ready 秒头顶出现就绪标记。"""
    first = replace(deploy(14.0, "塔露拉"), drag_start=13.5, kind=cands((kind, 1.0)))
    return observe([first]), ready


def opened(start, end, *, d=0, name="塔露拉", hold=None) -> UnitSelect:
    return UnitSelect(start, end, d, cands((name, 0.99)), cands((2, 0.99)), None, evidence(start, "点选"), hold=hold)


def released(obs, ready, start, end, **kwargs):
    """start 秒点开塔露拉，end 秒按技能（面板消失）。"""
    event = SkillEvent(0, SkillTrigger.MANUAL, ready, end, end, False, select=0, evidence=evidence(ready, "就绪"))
    return replace(obs, selects=(opened(start, end),), skill_events=(replace(event, **kwargs),))


def actions(draft):
    return draft["copilot"]["actions"]


def kinds(draft):
    return [(a["type"], a.get("name")) for a in actions(draft)]


def test_waiting_in_slow_motion_before_her_own_skill_puts_the_wait_on_the_bullet_time():
    obs, ready = tallulah()
    obs = released(obs, ready, 30.0, 33.0)
    # 拿起卡以前费用 5，25 秒涨到 10：时机条件写在子弹时间上，基准是作者开始等待前那个动作（部署）结束时的费用
    obs = replace(obs, game_clock=clock((30.0, 33.0, SLOW)), costs=((14.0, 5), (25.0, 10), (26.0, 10)))
    draft = compile_(obs)
    assert kinds(draft) == [("Deploy", "塔露拉"), ("BulletTime", "塔露拉"), ("Skill", "塔露拉"), ("SkillDaemon", None)]
    # 25 秒涨到 10 以后约 5 游戏秒才点开（时钟在 30 秒那一帧已是慢放，两帧之间以中点为界，差 0.04 秒）；技能只带慢放中
    # 的 pre_delay：3 秒慢放是 0.6 游戏秒，按 1/5 速是 3000 毫秒
    bullet = actions(draft)[1]
    assert (bullet["type"], bullet["name"], bullet["cost_changes"], bullet["pre_delay"]) == (
        "BulletTime",
        "塔露拉",
        5,
        4960,
    )
    assert draft["action_timing"][1]["condition"] == "ready" and draft["action_timing"][1]["timed"]
    assert draft["action_timing"][2]["condition"] == "bullet"
    assert draft["bullet_times"][0]["pointer"] == "/actions/1" and draft["bullet_times"][0]["next"] == "/actions/2"
    # 点选的面板是子弹时间的证据，不再单列成点选事件
    assert draft["evidence"][1][0]["note"] == "点选"
    assert all(e["kind"] != "select" for e in draft["unit_events"])
    assert draft["copilot"]["opers"][0]["skill_usage"] == 0


def test_pressing_her_own_skill_right_after_opening_is_no_bullet_time():
    obs, ready = tallulah()
    draft = compile_(replace(released(obs, ready, 30.0, 30.6), game_clock=clock((30.0, 30.6, SLOW))))
    assert "BulletTime" not in [a["type"] for a in actions(draft)]
    assert not draft["bullet_times"]


def with_panel_ready(obs, ready):
    return replace(obs, selects=tuple(replace(s, ready=ready) for s in obs.selects))


def test_waiting_for_her_skill_to_charge_and_pressing_once_ready_is_no_bullet_time():
    """点开时技能还没好（头顶没读到就绪标记），面板开着 2.8 秒后显示 READY，0.2 秒后按下：等技力不算等时机，MAA 的
    技能动作自己会点开干员等到就绪，不写子弹时间，这次释放照技能的规则写。"""
    obs, _ = tallulah()
    obs = with_panel_ready(released(obs, 30.0, 30.0, 33.0, ready_start=None), 32.8)
    draft = compile_(replace(obs, game_clock=clock((30.0, 33.0, SLOW))))
    assert "BulletTime" not in [a["type"] for a in actions(draft)]
    assert not draft["bullet_times"]
    assert ("Skill", "塔露拉") in kinds(draft) or draft["copilot"]["opers"][0]["skill_usage"]


@pytest.mark.parametrize("panel", [30.0, None], ids=["ready-on-the-panel", "ready-unread"])
def test_waiting_after_opening_with_her_skill_ready_or_unread_is_bullet_time(panel):
    """点开时面板已经显示 READY、3 秒后才按，是在慢放里等时机；读不到就绪时刻的照旧从点开量起。"""
    obs, _ = tallulah()
    obs = with_panel_ready(released(obs, 30.0, 30.0, 33.0, ready_start=None), panel)
    draft = compile_(replace(obs, game_clock=clock((30.0, 33.0, SLOW))))
    assert kinds(draft)[:3] == [("Deploy", "塔露拉"), ("BulletTime", "塔露拉"), ("Skill", "塔露拉")]


@pytest.mark.parametrize("kind", ["retreat", "stop"])
def test_waiting_before_retreating_or_stopping_her_skill_is_bullet_time_on_the_same_operator(kind):
    obs, _ = tallulah()
    # 面板上的 READY 只影响按技能：撤退和 STOP 照旧从点开量起
    obs = replace(obs, selects=(replace(opened(40.0, 42.5), ready=42.4),), game_clock=clock((40.0, 42.5, SLOW)))
    if kind == "retreat":
        obs = replace(obs, retreats=(Retreat(42.5, 0, 0, cands(((1, 1), 0.99)), None, None, evidence(42.5, "撤退")),))
    else:
        obs = replace(obs, skill_stops=(SkillStop(0, 0, evidence(40.0, "STOP")),))
    draft = compile_(obs)
    expected = "Retreat" if kind == "retreat" else "Skill"
    assert kinds(draft)[1:3] == [("BulletTime", "塔露拉"), (expected, "塔露拉")]
    assert actions(draft)[2]["pre_delay"] == 2500  # 2.5 秒慢放是 0.5 游戏秒


def two_deploys(select, drag, *, kind=UnitKind.OPERATOR, extra=()):
    """塔露拉 14 秒部署，德克萨斯 drag 秒拿起卡、drag + 1 秒放下。"""
    obs, _ = tallulah(kind=kind)
    texas = replace(deploy(drag + 1.0, "德克萨斯", location=(2, 2)), drag_start=drag)
    return replace(obs, deployments=(*obs.deployments, texas), selects=(select, *extra))


def test_deploying_right_after_opening_an_operator_is_bullet_time_before_the_deploy():
    draft = compile_(two_deploys(opened(30.0, 31.0), 31.1))
    assert kinds(draft)[1:3] == [("BulletTime", "塔露拉"), ("Deploy", "德克萨斯")]
    assert "在慢放中接着部署" in draft["bullet_times"][0]["message"]


def test_deploying_during_a_pause_entered_from_the_opened_operator_is_bullet_time():
    obs = two_deploys(opened(30.0, 30.6, hold=33.0), 31.5)
    draft = compile_(replace(obs, game_clock=clock((30.0, 30.6, SLOW), (30.6, 33.0, PAUSE))))
    assert kinds(draft)[1:3] == [("BulletTime", "塔露拉"), ("Deploy", "德克萨斯")]
    assert "暂停" in draft["bullet_times"][0]["message"]


def test_skill_pressed_at_once_then_a_deploy_in_the_same_pause_gets_the_bullet_time():
    # 106045 那一处：点开电弧、暂停，马上按了技能（她自己的操作），游戏还在暂停，又在暂停中部署召唤物
    obs = two_deploys(opened(30.0, 31.0, hold=33.0), 31.5)
    event = SkillEvent(0, SkillTrigger.MANUAL, 20.0, 31.0, 31.0, False, select=0, evidence=evidence(20.0, "就绪"))
    obs = replace(obs, skill_events=(event,), game_clock=clock((30.0, 30.6, SLOW), (30.6, 33.0, PAUSE)))
    draft = compile_(obs)
    assert kinds(draft)[1:4] == [("Skill", "塔露拉"), ("BulletTime", "塔露拉"), ("Deploy", "德克萨斯")]


def test_opened_without_a_following_action_is_no_bullet_time():
    draft = compile_(two_deploys(opened(30.0, 31.0), 40.0))
    assert "BulletTime" not in [a["type"] for a in actions(draft)]
    assert [e["kind"] for e in draft["unit_events"]] == ["select"]


def test_opening_a_summon_or_device_is_no_bullet_time():
    draft = compile_(two_deploys(opened(30.0, 31.0), 31.1, kind=UnitKind.SUMMON))
    assert "BulletTime" not in [a["type"] for a in actions(draft)]


def test_slow_motion_of_dragging_a_card_alone_is_no_bullet_time():
    obs, _ = tallulah()
    texas = replace(deploy(40.0, "德克萨斯", location=(2, 2)), drag_start=36.0)
    draft = compile_(replace(obs, deployments=(*obs.deployments, texas), game_clock=clock((36.0, 40.0, SLOW))))
    assert "BulletTime" not in [a["type"] for a in actions(draft)]


def test_opening_someone_else_before_the_deploy_leaves_the_bullet_time_to_that_select():
    # 点开塔露拉、暂停、又点开德克萨斯（没按按钮），然后部署：子弹时间写德克萨斯（最后点开的干员）
    texas_first = replace(deploy(20.0, "德克萨斯", location=(2, 2)), drag_start=19.5)
    obs, _ = tallulah()
    later = replace(deploy(33.0, "冻河", location=(3, 1)), drag_start=32.0)
    obs = replace(
        obs,
        deployments=(*obs.deployments, texas_first, later),
        selects=(opened(30.0, 30.5, hold=34.0), opened(31.0, 31.5, d=1, name="德克萨斯", hold=34.0)),
    )
    draft = compile_(obs)
    assert kinds(draft)[2:4] == [("BulletTime", "德克萨斯"), ("Deploy", "冻河")]


def test_same_name_operator_bullet_time_carries_the_role():
    obs = two_deploys(opened(30.0, 31.0), 31.1)
    first = replace(obs.deployments[0], role=cands(("caster", 0.99)))
    obs = replace(obs, deployments=(first, obs.deployments[1]), units=(Unit("塔露拉", UnitKind.SUMMON),))
    assert actions(compile_(obs))[1] == {"type": "BulletTime", "name": "塔露拉", "role": "caster"}


def test_report_shows_why_and_where_the_bullet_time_is_written():
    obs, ready = tallulah()
    draft = compile_(replace(released(obs, ready, 30.0, 33.0), game_clock=clock((30.0, 33.0, SLOW))))
    page = render_report(draft)
    assert "子弹时间 塔露拉" in page and "超过 1.5 秒的界线" in page
    assert 'href="#a3"' in page and "子弹时间里" in page


def test_pause_hold_runs_until_the_pause_text_is_gone():
    # 帧号 0–9 对应 30.0–31.8 秒；1–4 帧有“暂停中”字样（4 帧是暂停中的拖卡），5 帧起恢复运行
    frames = [(k, round(30.0 + 0.2 * k, 1)) for k in range(10)]
    shown = {1, 2, 3, 4, 8}
    selects = [opened(30.0, 30.2), opened(31.0, 31.2), opened(31.4, 31.4)]
    held, running, later = pause_holds(selects, frames, lambda i: i in shown)
    assert held.hold == 31.0
    # 面板关上以后、下一次暂停以前恢复运行过的点选，不算还在暂停；后来又暂停的那一次另算
    assert running.hold is None
    assert later.hold == 31.8


# ---- 定稿 ----


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


def kaltsit_draft(res, unsure=False):
    """凯尔希 20 秒部署，30 秒点开、等到 33 秒才放技能；能天使在 40 秒点开凯尔希后的暂停里部署。"""
    events = [deploy_event("凯尔希", (2, 0)), replace(deploy_event("能天使", (2, 1), t=42.0), drag_start=41.0)]
    skill = SkillEvent(0, SkillTrigger.MANUAL, 25.0, 33.0, 33.0, False, select=0, evidence=evidence(25.0, "就绪"))
    if unsure:
        skill = replace(skill, unsure=True, basis=ReleaseBasis.ACTIVE)
    selects = (opened(30.0, 33.0, name="凯尔希"), opened(40.0, 40.4, name="凯尔希", hold=43.0))
    return draft_of(res, events, selects=selects, skill_events=(skill,))


def test_bullet_times_pass_the_real_finalize(res):
    draft = kaltsit_draft(res)
    assert kinds(draft)[:5] == [
        ("Deploy", "凯尔希"),
        ("BulletTime", "凯尔希"),
        ("Skill", "凯尔希"),
        ("BulletTime", "凯尔希"),
        ("Deploy", "能天使"),
    ]
    copilot = finalize(choose(draft))
    assert [a["type"] for a in copilot["actions"]][:5] == ["Deploy", "BulletTime", "Skill", "BulletTime", "Deploy"]


def test_deleting_the_action_after_a_bullet_time_deletes_the_bullet_time(res):
    draft = choose(kaltsit_draft(res, unsure=True))
    (item,) = [p for p in draft["pending"] if p["kind"] == ACTION]
    assert item["pointer"] == "/actions/2"
    item["chosen"] = "delete"
    assert [a["type"] for a in finalize(draft)["actions"]][:3] == ["Deploy", "BulletTime", "Deploy"]


def test_bullet_time_before_a_skill_of_someone_else_is_rejected(res):
    draft = copy.deepcopy(choose(kaltsit_draft(res)))
    draft["copilot"]["actions"][1]["name"] = "能天使"
    assert any("子弹时间后面紧接着技能" in issue for issue in rejected(draft))


def test_unsure_release_after_a_bullet_time_is_still_asked(res):
    assert items_at(kaltsit_draft(res, unsure=True), "/actions/2")
