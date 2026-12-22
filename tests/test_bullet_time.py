"""子弹时间：合成的部署观测编译成草稿，再经定稿。点开场上干员以后在慢放（或暂停）里做的下一个动作前写子弹时间。"""

import copy
from dataclasses import replace

import pytest
from test_draft_compiler import cands, compile_, deploy, evidence, items_at, missed_deploy, observe, possible_cut
from test_summon_flow import choose, deploy_event, draft_of, finalize, rejected

from maavideo2copilot.analyze.pipeline import FollowUp, pause_holds, unit_positions
from maavideo2copilot.analyze.report import render_report
from maavideo2copilot.draft.format import ACTION
from maavideo2copilot.observation import (
    Candidate,
    GameClock,
    ReleaseBasis,
    Retreat,
    SkillEvent,
    SkillStop,
    SkillTrigger,
    SpeedToggle,
    Unit,
    UnitKind,
    UnitMove,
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
    # 部署以后费用 25 秒涨到 10，击杀数没涨过：子弹时间上不写费用条件，从作者开始等待前那个动作（部署）结束（14 秒）
    # 起全部用 pre_delay
    obs = replace(obs, game_clock=clock((30.0, 33.0, SLOW)), costs=((14.0, 5), (25.0, 10), (26.0, 10)))
    draft = compile_(obs)
    assert kinds(draft) == [("Deploy", "塔露拉"), ("BulletTime", "塔露拉"), ("Skill", "塔露拉"), ("SkillDaemon", None)]
    # 14 秒以后约 16 游戏秒才点开（时钟在 30 秒那一帧已是慢放，两帧之间以中点为界，差 0.04 秒）；技能只带慢放中的
    # pre_delay：3 秒慢放是 0.6 游戏秒，按 1/5 速是 3000 毫秒
    assert actions(draft)[1] == {"type": "BulletTime", "name": "塔露拉", "pre_delay": 15960}
    assert set(actions(draft)[2]) == {"type", "name", "pre_delay"} and actions(draft)[2]["pre_delay"] == 3000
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


def test_bullet_time_before_a_stop_moves_in_front_of_the_retreat_that_follows():
    # 慢放里等了 2.5 秒才按 STOP，紧接着又点开她撤退：只写撤退，子弹时间照写、写在撤退前面，撤退带慢放中的 pre_delay
    obs, _ = tallulah()
    retreat = Retreat(43.4, 1, 0, cands(((1, 1), 0.99)), None, None, evidence(43.4, "撤退"))
    obs = replace(
        obs,
        selects=(opened(40.0, 42.5), opened(43.0, 43.4)),
        skill_stops=(SkillStop(0, 0, evidence(40.0, "STOP")),),
        retreats=(retreat,),
        game_clock=clock((40.0, 42.5, SLOW)),
    )
    draft = compile_(obs)
    assert kinds(draft) == [
        ("Deploy", "塔露拉"),
        ("BulletTime", "塔露拉"),
        ("Retreat", "塔露拉"),
        ("SkillDaemon", None),
    ]
    assert actions(draft)[2]["pre_delay"] == 2500
    assert draft["skill_stops"] == []
    (bullet,) = draft["bullet_times"]
    assert (bullet["pointer"], bullet["next"]) == ("/actions/1", "/actions/2") and "只写撤退" in bullet["message"]
    assert draft["retreat_units"] == [{"retreat": "/actions/2", "unit": "/actions/0"}]
    assert all(e["kind"] != "select" for e in draft["unit_events"])


@pytest.mark.parametrize(
    ("available", "reached", "pre_delay"),
    [
        # 击杀数 25 秒到 6，作者 30 秒点开：MAA 打开子弹时间只等击杀数、不等德克萨斯的卡（30.5 秒），所以 pre_delay
        # 从击杀数达到补到点开，5 游戏秒（1 倍速）
        (30.5, 25.0, 5000),
        # 卡片 29 秒就好了，同样从击杀数算起，不从卡片算起
        (29.0, 25.0, 5000),
        # 击杀数 13 秒就到了，早于上一个动作（部署塔露拉）14 秒结束：从 14 秒算起
        (30.5, 13.0, 16000),
        # 看不出卡片什么时候可部署：只写下限
        (None, 25.0, None),
    ],
    ids=["card-after-opening", "card-before-opening", "kills-before-previous", "card-time-unknown"],
)
def test_instant_deploy_after_bullet_time_puts_the_kills_floor_on_the_bullet_time(available, reached, pre_delay):
    # 等待写在子弹时间上：击杀数下限也写在子弹时间上，否则 MAA 会在慢放里干等击杀数
    obs = two_deploys(opened(30.0, 31.0), 31.1)
    texas = replace(obs.deployments[1], available=available)
    kills = ((12.0, 0), (reached, 6), (reached + 1.0, 6))
    draft = compile_(replace(obs, deployments=(obs.deployments[0], texas), kills=kills))
    assert kinds(draft)[1:3] == [("BulletTime", "塔露拉"), ("Deploy", "德克萨斯")]
    bullet, follower = actions(draft)[1:3]
    assert bullet == {"type": "BulletTime", "name": "塔露拉", "kills": 6} | (
        {"pre_delay": pre_delay} if pre_delay else {}
    )
    assert "kills" not in follower
    timing = draft["action_timing"][1]
    assert (timing["timed"], timing["pre_delay"]) == (False, pre_delay)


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


@pytest.mark.parametrize("kind", ["summon", "device", "uncertain"])
def test_opening_a_summon_device_or_unit_of_uncertain_kind_is_no_bullet_time(kind):
    if kind == "uncertain":
        obs = two_deploys(opened(30.0, 31.0), 31.1)
        unsure = replace(obs.deployments[0], kind=cands((UnitKind.OPERATOR, 0.55), (UnitKind.SUMMON, 0.45)))
        obs = replace(obs, deployments=(unsure, *obs.deployments[1:]))
    else:
        obs = two_deploys(opened(30.0, 31.0), 31.1, kind=UnitKind.SUMMON if kind == "summon" else UnitKind.DEVICE)
    draft = compile_(obs)
    assert "BulletTime" not in [a["type"] for a in actions(draft)]


@pytest.mark.parametrize(
    ("kills", "condition"),
    [
        # 塔露拉部署结束（14 秒）时已经 2 杀、之后一直 2 杀：没涨过，从 14 秒起全部用 pre_delay（到 30 秒点开，差 0.04 秒）
        (((12.0, 0), (13.0, 2), (13.5, 2), (30.0, 2)), {"pre_delay": 15960}),
        # 14 秒以后、卡片 20 秒可部署以前涨到 3：写 3，pre_delay 从 17 秒补到点开
        (((12.0, 0), (13.0, 2), (13.5, 2), (17.0, 3), (18.0, 3)), {"kills": 3, "pre_delay": 12960}),
        # 卡片可部署以后 22 秒涨到 3：写 3，pre_delay 从 22 秒补到点开
        (((12.0, 0), (13.0, 2), (13.5, 2), (22.0, 3), (23.0, 3)), {"kills": 3, "pre_delay": 7960}),
    ],
    ids=["kills-held-since-previous", "kills-rose-before-card-ready", "kills-rose-after-card-ready"],
)
def test_timed_deploy_after_bullet_time_puts_the_condition_on_the_bullet_time(kills, condition):
    """德克萨斯的卡 20 秒可部署，30 秒点开塔露拉、慢放 2 秒后拿起卡：等待（择时）写在子弹时间上。击杀数是否涨过以
    部署塔露拉结束（14 秒）时的击杀数为基准，不以对局开始时的 0 为基准；费用涨过也不写。部署只带慢放中的 pre_delay
    （2 秒慢放 0.4 游戏秒，按 1/5 速 2000 毫秒）。"""
    obs, _ = tallulah()
    texas = replace(deploy(33.0, "德克萨斯", location=(2, 2)), drag_start=32.0, available=20.0)
    obs = replace(
        obs,
        deployments=(*obs.deployments, texas),
        selects=(opened(30.0, 32.0),),
        game_clock=clock((30.0, 32.0, SLOW)),
        kills=kills,
        costs=((14.0, 5), (25.0, 10), (26.0, 10)),
    )
    draft = compile_(obs)
    assert kinds(draft)[1:3] == [("BulletTime", "塔露拉"), ("Deploy", "德克萨斯")]
    bullet, follower = actions(draft)[1:3]
    assert bullet == {"type": "BulletTime", "name": "塔露拉"} | condition
    assert draft["action_timing"][1]["timed"] and draft["action_timing"][1]["condition"] == "available"
    assert set(follower) == {"type", "name", "location", "direction", "pre_delay"}
    assert follower["pre_delay"] == 2000
    assert draft["action_timing"][2]["condition"] == "bullet"


def test_retreating_her_at_once_then_deploying_in_the_same_pause_is_no_bullet_time():
    """暂停里点开塔露拉、0.5 秒后撤退（撤退本身的操作），还在暂停，又部署德克萨斯：子弹时间的目标已经撤下，不写。"""
    obs = two_deploys(opened(30.0, 30.5, hold=33.0), 31.5)
    retreat = Retreat(30.5, 0, 0, cands(((1, 1), 0.99)), None, None, evidence(30.5, "撤退"))
    obs = replace(obs, retreats=(retreat,), game_clock=clock((30.0, 30.2, SLOW), (30.2, 33.0, PAUSE)))
    draft = compile_(obs)
    assert kinds(draft)[1:3] == [("Retreat", "塔露拉"), ("Deploy", "德克萨斯")]
    assert not draft["bullet_times"]


class PositionFinder:
    """只记下 unit_positions 问了哪名单位、哪个时刻的格子。"""

    def __init__(self):
        self.asked = []

    def position(self, samples, events, d, when, name):
        self.asked.append((d, when))


@pytest.mark.parametrize("hold", [33.0, None], ids=["paused-then-deploy", "slow-motion-then-deploy"])
def test_moving_operator_opened_before_a_deploy_gets_her_position_looked_up(hold):
    """会自己移动的予愿安洁莉娜 30 秒点开、31.1 秒接着拿起德克萨斯的卡：子弹时间按名字写在这次部署前面，要先知道她
    这时在哪一格（不在登记的格子上时写设置单位坐标）。暂停里部署和慢放里紧接着部署都要查；点开后没接部署的不查。"""
    angel = deploy(14.0, "予愿安洁莉娜")
    texas = replace(deploy(32.1, "德克萨斯", location=(2, 2)), drag_start=31.1)
    selects = [replace(opened(30.0, 31.0, name="予愿安洁莉娜"), hold=hold), opened(50.0, 51.0, name="予愿安洁莉娜")]
    found = FollowUp([angel, texas], selects, [], [], [], [], [], [])
    finder = PositionFinder()
    unit_positions(finder, [], found, {0})
    assert finder.asked == [(0, 30.0)]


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


def asked_name_draft(res, follower):
    """凯尔希的部署名拿不准（能天使也像）。follower 为 retreat：30 秒点开她、33 秒才撤退；为 deploy：40 秒点开她、
    暂停里接着放下障碍物。"""
    unsure = replace(deploy_event("凯尔希", (2, 0)), name=(Candidate("凯尔希", 0.55), Candidate("能天使", 0.45)))
    if follower == "retreat":
        retreat = Retreat(33.0, 0, 0, cands(((2, 0), 0.99)), None, None, evidence(33.0, "撤退"))
        return draft_of(res, [unsure], selects=(opened(30.0, 33.0, name="凯尔希"),), retreats=(retreat,))
    block = replace(deploy_event("障碍物", (1, 1), UnitKind.DEVICE, direction=None, t=42.0), drag_start=41.0)
    return draft_of(res, [unsure, block], selects=(opened(40.0, 40.4, name="凯尔希", hold=43.0),))


@pytest.mark.parametrize("follower", ["retreat", "deploy"])
def test_bullet_time_name_follows_the_name_chosen_for_the_deploy(res, follower):
    """部署的名字待确认时，子弹时间的名字也列为待确认项，和那次部署填同一个值：用户给部署选了另一个名字，定稿后的
    子弹时间（以及后面的撤退）点的是她。"""
    draft = asked_name_draft(res, follower)
    assert kinds(draft)[:3] == [
        ("Deploy", "凯尔希"),
        ("BulletTime", "凯尔希"),
        ("Retreat", "凯尔希") if follower == "retreat" else ("Deploy", "障碍物"),
    ]
    asked = {p["pointer"] for p in draft["pending"]}
    assert {"/actions/0/name", "/actions/1/name"} <= asked
    draft = choose(draft)
    for item in draft["pending"]:
        if item["pointer"] in ("/actions/0/name", "/actions/1/name", "/actions/2/name"):
            item["chosen"] = "能天使"
    draft["copilot"]["opers"].append({"name": "能天使", "skill": 1, "skill_usage": 0})
    copilot = finalize(draft)
    names = [a.get("name") for a in copilot["actions"][:3]]
    assert names == ["能天使", "能天使", "能天使" if follower == "retreat" else "障碍物"]


@pytest.mark.parametrize("gap", [possible_cut, missed_deploy])
@pytest.mark.parametrize("moved", [False, True], ids=["bullet", "set-location-then-bullet"])
def test_review_for_missing_actions_never_splits_the_bullet_time_from_its_action(moved, gap):
    """画面突变和漏认部署的核对型待确认项（问这里有没有少了动作）不落在子弹时间这一块中间：补上的动作不能把子弹时间和
    它后面的动作、或者它前面的设置单位坐标分开。"""
    obs = two_deploys(opened(30.0, 31.0), 31.1)
    if moved:
        obs = replace(obs, unit_moves=(UnitMove(0, 30.0, cands(((4, 4), 0.99)), evidence(30.0, "位置")),))
    size = 3 if moved else 2  # 这一块从动作 1 开始
    for start in (29.9, 30.0, 30.5, 31.0, 31.05, 31.5, 32.1):
        field = "possible_cuts" if gap is possible_cut else "missed_deploys"
        draft = compile_(replace(obs, **{field: (gap(start),)}))
        assert kinds(draft)[size - 1 : size + 1] == [("BulletTime", "塔露拉"), ("Deploy", "德克萨斯")]
        (review,) = [p for p in draft["pending"] if p["kind"] == "review"]
        for where in review.get("positions", [review["pointer"]]):
            assert int(where.rsplit("/", 1)[1]) not in range(2, size + 1), start
    # 两次读数之间盖住了整块：在这一块前面还是后面说不准，两个位置都列，中间的不列
    wide = replace(missed_deploy(29.0), end=33.0)
    (review,) = [p for p in compile_(replace(obs, missed_deploys=(wide,)))["pending"] if p["kind"] == "review"]
    assert review["positions"] == ["/actions/1", f"/actions/{size + 1}"]


@pytest.mark.parametrize("gap", [possible_cut, missed_deploy])
def test_review_for_missing_actions_does_not_pass_an_action_that_comes_later(gap):
    """子弹时间 30.0 开始，写在 31 秒以后的部署前面，倍速切换（31.1）又排在它前面：30.0–30.4 发生的事在倍速切换之前。"""
    obs = replace(two_deploys(opened(30.0, 31.0), 31.2), speed_toggles=(SpeedToggle(31.1, evidence(31.1, "倍速切换")),))
    field = "possible_cuts" if gap is possible_cut else "missed_deploys"
    draft = compile_(replace(obs, **{field: (gap(30.0),)}))
    assert [kind for kind, _ in kinds(draft)[:4]] == ["Deploy", "SpeedUp", "BulletTime", "Deploy"]
    (review,) = [p for p in draft["pending"] if p["kind"] == "review"]
    assert review["pointer"] == "/actions/1" and "positions" not in review


def released_at(ready, start, end, k):
    return SkillEvent(0, SkillTrigger.MANUAL, ready, end, end, False, select=k, evidence=evidence(ready, "就绪"))


@pytest.mark.parametrize("case", ["skill", "bullet-skill", "set-location", "skill-usage"])
def test_named_actions_follow_the_name_chosen_for_the_deploy(res, case):
    """凯尔希的部署名拿不准（能天使也像）。之后按名字指向她的动作（技能、子弹时间、设置单位坐标、技能用法）的名字都列为
    待确认项、和那次部署填同一个值：用户给部署选了能天使，定稿通过，这些动作都跟着变。"""
    unsure = replace(deploy_event("凯尔希", (2, 0)), name=(Candidate("凯尔希", 0.55), Candidate("能天使", 0.45)))
    extra = {}
    if case == "bullet-skill":  # 25 秒就绪，30 秒点开、等到 33 秒才放
        selects, events = (opened(30.0, 33.0, name="凯尔希"),), (released_at(25.0, 30.0, 33.0, 0),)
    elif case == "skill-usage":  # 30.4 秒的择时释放之后还有两次即时释放：技能动作后面改回好了就用
        spans = ((25.0, 30.0), (50.0, 50.2), (70.0, 70.2))
        selects = tuple(opened(s, s + 0.4, name="凯尔希") for _, s in spans)
        events = tuple(released_at(r, s, s + 0.4, k) for k, (r, s) in enumerate(spans))
    else:  # 25 秒就绪、30 秒点开马上放：等了 5 秒，择时，写技能动作
        selects, events = (opened(30.0, 30.4, name="凯尔希"),), (released_at(25.0, 30.0, 30.4, 0),)
        if case == "set-location":
            extra["unit_moves"] = (UnitMove(0, 30.0, cands(((2, 1), 0.99)), evidence(30.0, "位置")),)
    draft = draft_of(res, [unsure], selects=selects, skill_events=events, **extra)
    expected = {
        "skill": ["Deploy", "Skill"],
        "bullet-skill": ["Deploy", "BulletTime", "Skill"],
        "set-location": ["Deploy", "SetUnitLocation", "Skill"],
        "skill-usage": ["Deploy", "Skill", "SkillUsage"],
    }[case]
    named = [k for k, (kind, _) in enumerate(kinds(draft)) if kind in expected]
    assert [kinds(draft)[k][0] for k in named] == expected
    asked = {p["pointer"] for p in draft["pending"]}
    assert {f"/actions/{k}/name" for k in named} <= asked
    draft = choose(draft)
    for item in draft["pending"]:
        if item["pointer"] in {f"/actions/{k}/name" for k in named}:
            item["chosen"] = "能天使"
    draft["copilot"]["opers"].append({"name": "能天使", "skill": 1, "skill_usage": 0})
    copilot = finalize(draft)
    assert [a.get("name") for a in copilot["actions"] if a["type"] in expected] == ["能天使"] * len(expected)


def test_role_of_named_actions_follows_the_role_asked_for_the_deploy(res):
    """同名的干员和召唤物（Mon3tr）部署时带职业 role；role 拿不准、列了待确认项时，按名字的技能动作的 role 也列为
    待确认项，和那次部署填同一个值。"""
    kaltsit = deploy_event("凯尔希", (2, 0))
    mon3tr = deploy_event("Mon3tr", (2, 1), t=30.0, role=(Candidate("medic", 0.55), Candidate("caster", 0.45)))
    draft = draft_of(
        res,
        [kaltsit, mon3tr],
        selects=(opened(40.0, 40.4, d=1, name="Mon3tr"),),
        skill_events=(replace(released_at(35.0, 40.0, 40.4, 0), deploy=1),),
    )
    skill = next(k for k, (kind, _) in enumerate(kinds(draft)) if kind == "Skill")
    (item,) = items_at(draft, f"/actions/{skill}/role")
    assert "/actions/1/role" in {p["pointer"] for p in draft["pending"]}
    assert "和那次部署填同一个值" in item["reason"]
