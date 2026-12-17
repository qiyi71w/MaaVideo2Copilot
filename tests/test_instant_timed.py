"""即时与择时、技能动作和技能用法动作、提前结束技能、设置单位坐标、预置装置的技能：合成的部署观测编译成草稿。"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_draft_compiler import cands, compile_, deploy, evidence, items_at, observe

from maavideo2copilot.analyze.pipeline import FollowUp, unit_positions
from maavideo2copilot.draft.timing import PREVIOUS, Step, plan, step_rates
from maavideo2copilot.observation import (
    DeviceSkill,
    GameClock,
    ReleaseBasis,
    Retreat,
    SkillEvent,
    SkillStop,
    SkillTrigger,
    UnitMove,
    UnitSelect,
    UnsureSpan,
)


def timed_deploy(t: float, name: str, *, drag: float, available: float | None, location=(1, 1)):
    return replace(deploy(t, name, location=location), drag_start=drag, available=available)


def near_boundary_deploy(kills):
    """塔露拉的卡 25.3 秒可部署、29.5 秒拿起（延迟 4.2 游戏秒），这段时间游戏时钟可能差 ±0.5 秒；费用 22 秒涨了 7。"""
    clock = GameClock((12.0, 104.0), (1.0, 1.0), unsure=(UnsureSpan(20.0, 32.0, 0.5),))
    obs = observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=25.3)])
    return replace(obs, game_clock=clock, kills=kills, costs=((12.0, 5), (22.0, 12), (23.0, 12)))


def test_delay_within_the_clock_error_of_the_boundary_is_instant_when_kills_did_not_rise():
    # 延迟离界线不超过时钟误差：不看延迟。击杀数开局就是 3、一直没涨，费用涨了也不算，按即时部署写击杀数下限，
    # pre_delay 从卡片可部署（25.3 秒，晚于击杀数达到）补到拿起卡（29.5 秒）
    draft = compile_(near_boundary_deploy(((12.0, 3), (20.0, 3), (29.0, 3))))
    assert actions(draft)[0] == {
        "type": "Deploy",
        "name": "塔露拉",
        "location": [1, 1],
        "direction": "Right",
        "kills": 3,
        "pre_delay": 4200,
    }
    timing = draft["action_timing"][0]
    assert (timing["timed"], timing["delay"], timing["clock_error"]) == (False, 4.2, 0.5)


def test_delay_within_the_clock_error_of_the_boundary_is_timed_when_kills_rose():
    # 对照：击杀数 22 秒涨到 4，按画面上的击杀数写成择时，pre_delay 从 22 秒补到拿起卡
    draft = compile_(near_boundary_deploy(((12.0, 3), (22.0, 4), (23.0, 4))))
    assert actions(draft)[0] == {"type": "Deploy", "name": "塔露拉", "location": [1, 1], "direction": "Right"} | {
        "kills": 4,
        "pre_delay": 7500,
    }
    assert draft["action_timing"][0]["timed"] is True


def select(start: float, end: float, d: int = 0, name: str = "塔露拉") -> UnitSelect:
    return UnitSelect(start, end, d, cands((name, 0.99)), cands((2, 0.99)), None, evidence(start, "点选"))


def release(d: int, ready: float, k: int, end: float) -> SkillEvent:
    """第 d 次部署的单位 ready 秒出现就绪标记，第 k 次点选（end 秒面板消失）放了技能。"""
    return SkillEvent(d, SkillTrigger.MANUAL, ready, end, end, False, select=k, evidence=evidence(ready, "技能就绪"))


def actions(draft):
    return draft["copilot"]["actions"]


def without_generated(oper):
    return {k: v for k, v in oper.items() if k != "generated"}


def test_deploy_waiting_long_after_the_card_is_ready_is_timed_on_the_last_kill():
    obs = replace(
        observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=20.0)]),
        kills=((12.0, 0), (25.0, 3), (28.8, 4)),
    )
    draft = compile_(obs)
    assert actions(draft)[0] == {"type": "Deploy", "name": "塔露拉", "location": [1, 1], "direction": "Right"} | {
        "kills": 4,
        "pre_delay": 700,
    }
    timing = draft["action_timing"][0]
    assert (timing["condition"], timing["delay"], timing["timed"], timing["pre_delay"]) == ("available", 9.5, True, 700)
    (anchor,) = timing["anchors"]
    assert anchor["field"] == "kills" and anchor["time"]["video_time"] == 28.8
    assert timing["evidence"]


def test_deploy_right_after_the_card_is_ready_is_instant():
    draft = compile_(observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=29.0)]))
    assert set(actions(draft)[0]) == {"type", "name", "location", "direction"}
    assert draft["action_timing"][0]["timed"] is False


def test_timed_deploy_without_new_kills_is_all_pre_delay_from_the_previous_action_even_when_cost_rose():
    deploys = [
        timed_deploy(18.0, "塔露拉", drag=17.8, available=None),
        timed_deploy(40.0, "冻河", drag=39.0, available=30.0, location=(2, 2)),
    ]
    # 塔露拉部署（18 秒）以后费用涨过，击杀数没涨过：不写费用条件，从上一个动作结束（18 秒）到拿起卡（39 秒）全部用
    # pre_delay；2 倍速下 21 游戏秒是 10.5 现实秒
    costs = ((15.0, 30), (18.0, 2), (25.0, 9), (35.0, 15))
    draft = compile_(replace(observe(deploys, initial=2), costs=costs))
    assert actions(draft)[0]["type"] == "SpeedUp"
    assert actions(draft)[2] == {"type": "Deploy", "name": "冻河", "location": [2, 2], "direction": "Right"} | {
        "pre_delay": 10500
    }
    assert draft["action_timing"][2]["timed"] and draft["action_timing"][2]["anchors"] == []


def test_without_any_anchor_the_wait_is_all_pre_delay_from_the_previous_action():
    draft = compile_(observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=20.0)]))
    assert actions(draft)[0]["pre_delay"] == 17500  # 对局开始 12 秒到拖卡 29.5 秒
    assert "kills" not in actions(draft)[0]


def test_slow_motion_after_a_bullet_time_stretches_pre_delay():
    assert step_rates(["SpeedUp", "BulletTime", "Skill", "Deploy"]) == [1.0, 2.0, 0.2, 2.0]
    steps = [Step(10.0, 10.5, None), Step(15.5, 16.0, PREVIOUS)]
    (_, timing) = plan(steps, 0.0, None, (), [2.0, 0.2])
    # 条件是上一个动作结束（10.5 秒），5 游戏秒在约 1/5 速的慢放里是 25 现实秒
    assert (timing.timed, timing.delay, timing.pre_delay) == (True, 5.0, 25000)


def test_kills_reached_before_the_previous_action_ended_is_not_used():
    steps = [Step(10.0, 10.5, None), Step(20.0, 20.5, 12.0)]
    (_, timing) = plan(steps, 0.0, None, ((9.0, 5), (10.2, 6)), [1.0, 1.0])
    # 击杀数在 10.5 秒以前就到了 6
    assert timing.kills is None and timing.pre_delay == 9500


def test_timed_deploy_waits_on_kills_then_pre_delay_from_the_kills_even_when_cost_rose_later():
    # 击杀数 22 秒涨到 5，费用 26 秒才又涨了 20：只写击杀数，pre_delay 从击杀数达到（22 秒）补到拿起卡（29.5 秒）
    obs = replace(
        observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=20.0)]),
        kills=((12.0, 0), (22.0, 5), (24.0, 5)),
        costs=((12.0, 10), (26.0, 30), (27.0, 30)),
    )
    draft = compile_(obs)
    assert actions(draft)[0] == {"type": "Deploy", "name": "塔露拉", "location": [1, 1], "direction": "Right"} | {
        "kills": 5,
        "pre_delay": 7500,
    }
    assert [(a["field"], a["value"]) for a in draft["action_timing"][0]["anchors"]] == [("kills", 5)]


def tallulah_releases(*readies_and_selects):
    """塔露拉 14 秒部署，各次释放：(就绪时刻, 点开时刻)。点开 0.5 秒后放了技能，面板消失。"""
    selects = tuple(select(s, s + 0.5) for _, s in readies_and_selects)
    events = tuple(release(0, ready, k, s + 0.5) for k, (ready, s) in enumerate(readies_and_selects))
    obs = observe([timed_deploy(14.0, "塔露拉", drag=13.5, available=None)])
    return replace(obs, selects=selects, skill_events=events)


def test_timed_release_turns_auto_off_and_switches_back_after_it():
    draft = compile_(tallulah_releases((20.0, 20.3), (30.0, 35.0), (50.0, 50.2), (70.0, 70.2)))
    assert without_generated(draft["copilot"]["opers"][0]) == {"name": "塔露拉", "skill": 2, "skill_usage": 0}
    assert actions(draft)[1:] == [
        {"type": "Skill", "name": "塔露拉"},  # 第一次择时释放之前的即时释放：不带条件的技能动作
        {"type": "Skill", "name": "塔露拉", "pre_delay": 14200},  # 从上一个技能动作结束（20.8 秒）等到 35 秒
        # 之后还有两次：改成好了就用。后面没有别的动作，离技能动作补足 1500 ms
        {"type": "SkillUsage", "name": "塔露拉", "skill_usage": 1, "pre_delay": 1500},
        {"type": "SkillDaemon"},
    ]
    assert not items_at(draft, "/opers/0/skill_usage")


def test_one_instant_release_left_after_the_timed_one_is_used_once():
    draft = compile_(tallulah_releases((30.0, 35.0), (50.0, 50.2)))
    assert actions(draft)[2] == {"type": "SkillUsage", "name": "塔露拉", "skill_usage": 2, "skill_times": 1} | {
        "pre_delay": 1500
    }


def with_frost(obs, *, placed: float, drag: float, available: float):
    return replace(
        obs,
        deployments=(*obs.deployments, timed_deploy(placed, "冻河", drag=drag, available=available, location=(2, 2))),
    )


FROST = {"type": "Deploy", "name": "冻河", "location": [2, 2], "direction": "Right"}
ONCE = {"type": "SkillUsage", "name": "塔露拉", "skill_usage": 2, "skill_times": 1}


def test_skill_usage_waits_the_auto_release_gap_after_the_skill_action():
    # 35.5 秒择时放了技能，50 秒那次即时释放交给技能用法。MAA 同一名干员两次自动释放之间至少隔 1500 ms，但不算显式
    # 技能动作的点击；技能真正开始以前头顶的就绪标记还在，紧接着改技能用法，MAA 会马上再点一次（用掉次数，或者点到
    # STOP 把技能关掉）。冻河 44 秒卡片可部署、44.5 秒拿起，在 1500 ms 以后：技能用法补 1500 ms 的 pre_delay，冻河的
    # 条件和先后不变
    draft = compile_(with_frost(tallulah_releases((30.0, 35.0), (50.0, 50.2)), placed=45.0, drag=44.5, available=44.0))
    assert actions(draft)[1:] == [
        {"type": "Skill", "name": "塔露拉", "pre_delay": 21000},
        ONCE | {"pre_delay": 1500},
        FROST,
        {"type": "SkillDaemon"},
    ]
    assert draft["action_timing"][3]["timed"] is False and draft["action_timing"][2] is None


@pytest.mark.parametrize(("initial", "rest"), [(1, 500), (2, 1000)])
def test_skill_usage_goes_after_actions_due_within_the_gap(initial, rest):
    # 冻河的卡 35.8 秒可部署、36 秒拿起、36.5 秒放下（即时），离技能动作（35.5 秒）只有 1 游戏秒：技能用法排在冻河
    # 后面，pre_delay 只补剩下的时间（2 倍速下 1 游戏秒是 0.5 现实秒）
    obs = with_frost(tallulah_releases((30.0, 35.0), (50.0, 50.2)), placed=36.5, drag=36.0, available=35.8)
    draft = compile_(replace(obs, initial_speed=replace(obs.initial_speed, speed=initial)))
    assert [a["type"] for a in actions(draft)][-4:] == ["Skill", "Deploy", "SkillUsage", "SkillDaemon"]
    assert actions(draft)[-3:-1] == [FROST, ONCE | {"pre_delay": rest}]


def test_skill_usage_never_delays_an_action_timed_from_the_previous_one():
    # 冻河的卡 37 秒就好了，作者 45 秒才拿起：择时，击杀数没涨过，pre_delay 从上一个动作（技能，35.5 秒）结束算起。
    # 技能用法写在它前面会把它推迟，所以排在它后面；这时离技能动作已经过了 1500 ms，不再补
    draft = compile_(with_frost(tallulah_releases((30.0, 35.0), (50.0, 50.2)), placed=45.5, drag=45.0, available=37.0))
    assert actions(draft)[2:] == [FROST | {"pre_delay": 9500}, ONCE, {"type": "SkillDaemon"}]


def test_skill_usage_does_not_split_a_bullet_time_from_its_action():
    # 37.2 秒点开德克萨斯，慢放中 37.25 秒拿起冻河的卡、37.3 秒放下。子弹时间离技能动作（35.5 秒）已经过了 1500 ms，
    # 但它和后面的部署不能拆开：技能用法排在这次部署后面
    obs = tallulah_releases((30.0, 35.0), (50.0, 50.2))
    obs = replace(
        with_frost(obs, placed=37.3, drag=37.25, available=30.0),
        selects=(*obs.selects, select(37.2, 37.3, d=1, name="德克萨斯")),
    )
    obs = replace(obs, deployments=(obs.deployments[0], deploy(20.0, "德克萨斯", location=(3, 3)), obs.deployments[1]))
    draft = compile_(obs)
    assert [a["type"] for a in actions(draft)][2:] == ["Skill", "BulletTime", "Deploy", "SkillUsage", "SkillDaemon"]
    assert actions(draft)[5] == ONCE
    assert draft["bullet_times"][0]["next"] == "/actions/4"


def test_unsure_release_of_an_operator_with_timed_releases_is_a_pending_skill_action():
    # 有择时释放的干员干员表写不自动：拿不准放没放的那次不能悄悄丢掉，写成技能动作并列为操作型待确认项
    obs = tallulah_releases((30.0, 35.0), (50.0, 50.2))
    unsure = replace(obs.skill_events[1], unsure=True)
    draft = compile_(replace(obs, skill_events=(obs.skill_events[0], unsure)))
    assert [a["type"] for a in actions(draft)] == ["Deploy", "Skill", "Skill", "SkillDaemon"]
    (item,) = items_at(draft, "/actions/2")
    assert "删除就是没放" in item["reason"]
    assert draft["copilot"]["opers"][0]["skill_usage"] == 0


def test_instant_releases_only_keep_the_usage_and_write_no_skill_actions():
    draft = compile_(tallulah_releases((20.0, 20.3), (50.0, 50.2)))
    assert draft["copilot"]["opers"][0]["skill_usage"] == 1
    assert [a["type"] for a in actions(draft)] == ["Deploy", "SkillDaemon"]


def held_after_another_deploy(ready: float):
    """塔露拉 14 秒部署，ready 秒技能就绪；德克萨斯 34.5 秒拿起卡、35 秒放下（卡片一好就放，即时）；36 秒点开塔露拉、
    0.5 秒后放了技能。离德克萨斯部署结束只有 1 游戏秒。"""
    obs = tallulah_releases((ready, 36.0))
    texas = timed_deploy(35.0, "德克萨斯", drag=34.5, available=34.0, location=(2, 2))
    return replace(obs, deployments=(*obs.deployments, texas))


def test_release_held_past_the_boundary_since_ready_is_a_skill_action_even_right_after_another_action():
    # 20 秒就绪、36 秒才放：从就绪量起 16 游戏秒，超过界线。MAA 按技能用法会一就绪就放，所以不能交给技能用法；技能
    # 动作本身排在德克萨斯之后，按上一个动作结束计时，不带条件
    draft = compile_(held_after_another_deploy(20.0))
    assert without_generated(draft["copilot"]["opers"][0]) == {"name": "塔露拉", "skill": 2, "skill_usage": 0}
    assert [(a["type"], a.get("name")) for a in actions(draft)] == [
        ("Deploy", "塔露拉"),
        ("Deploy", "德克萨斯"),
        ("Skill", "塔露拉"),
        ("SkillDaemon", None),
    ]


def test_release_pressed_within_the_boundary_since_ready_stays_with_the_skill_usage():
    # 33 秒就绪、36 秒放：从就绪量起 3 游戏秒，即时，照旧交给技能用法（只放一次：好了就用仅一次）
    draft = compile_(held_after_another_deploy(33.0))
    oper = without_generated(draft["copilot"]["opers"][0])
    assert oper == {"name": "塔露拉", "skill": 2, "skill_usage": 2, "skill_times": 1}
    assert [a["type"] for a in actions(draft)] == ["Deploy", "Deploy", "SkillDaemon"]


def unready_release(select_at: float):
    """塔露拉 14 秒部署，select_at 秒点开、0.5 秒后面板消失；读不到就绪时刻（标记没画出来），这次是拿不准的释放。"""
    obs = tallulah_releases((select_at, select_at))
    event = replace(obs.skill_events[0], ready_start=None, ready_end=None, unsure=True, basis=ReleaseBasis.UNSEEN)
    kills = ((20.0, 3), (35.0, 6), (36.0, 6))
    costs = ((14.5, 5), (38.0, 20), (39.0, 20))
    return replace(obs, skill_events=(event,), kills=kills, costs=costs)


def test_release_without_a_ready_time_stays_instant_even_long_after_the_previous_action():
    # 读不到就绪时刻多半是作者一好就按、标记还没来得及读到：离 14 秒的部署 26 游戏秒才点开，也按即时写，
    # 不按上一个动作结束量成择时（那样会把作者一好就放的技能系统性地写成等时机）
    draft = compile_(unready_release(40.0))
    assert [a["type"] for a in actions(draft)] == ["Deploy", "SkillDaemon"]
    assert draft["copilot"]["opers"][0]["skill_usage"] != 0


def test_stopping_a_skill_early_is_a_skill_action_that_is_not_a_release():
    obs = tallulah_releases((20.0, 20.3))
    obs = replace(
        obs,
        selects=(*obs.selects, select(40.0, 40.4)),
        skill_stops=(SkillStop(0, 1, evidence(40.0, "技能按钮显示 STOP")),),
    )
    draft = compile_(obs)
    # 条件是上一个动作（14 秒的部署）结束：等了 26 秒，择时
    assert actions(draft)[1] == {"type": "Skill", "name": "塔露拉", "pre_delay": 26000}
    assert draft["skill_stops"] == ["/actions/1"]
    # 只算那一次即时释放
    oper = draft["copilot"]["opers"][0]
    assert (oper["skill_usage"], oper["skill_times"]) == (2, 1)
    # 提前结束的那次点选并进技能动作，不单列成点选事件
    assert all(e["kind"] == "skill" for e in draft["unit_events"])


def test_skill_of_a_preplaced_device_is_written_by_tile():
    obs = observe([deploy(18.0, "塔露拉")])
    obs = replace(
        obs,
        selects=(select(40.0, 40.4, d=None, name="指挥终端"),),
        device_skills=(DeviceSkill(0, "指挥终端", (3, 4), evidence(40.0, "装置技能")),),
    )
    draft = compile_(obs)
    assert actions(draft)[1] == {"type": "Skill", "location": [3, 4]}
    assert not draft["retreat_units"]


def kaltsit_retreat(*, seen):
    """凯尔希·思衡托 14 秒部署在 (1, 1)，60 秒点开撤下；点开时看到它在 seen 的格子上。"""
    name = "凯尔希·思衡托"
    obs = observe([timed_deploy(14.0, name, drag=13.5, available=None)])
    retreat = Retreat(60.4, 0, 0, cands(((1, 1), 0.99)), None, None, evidence(60.4, "撤退"))
    return replace(
        obs,
        selects=(select(60.0, 60.4, name=name),),
        retreats=(retreat,),
        unit_moves=(UnitMove(0, 60.0, seen, evidence(60.0, "当前格子")),),
    )


def test_unit_that_moved_away_gets_its_tile_set_before_a_named_action():
    draft = compile_(kaltsit_retreat(seen=cands(((4, 2), 0.99))))
    assert actions(draft)[1:3] == [
        {"type": "SetUnitLocation", "name": "凯尔希·思衡托", "location": [4, 2]},
        {"type": "Retreat", "name": "凯尔希·思衡托", "pre_delay": 46000},  # 时机条件写在撤退上
    ]
    assert not draft["pending"]


def test_unit_still_on_its_registered_tile_needs_no_set_location():
    draft = compile_(kaltsit_retreat(seen=cands(((1, 1), 0.99))))
    assert [a["type"] for a in actions(draft)] == ["Deploy", "Retreat", "SkillDaemon"]


def test_unit_back_on_its_tile_is_registered_again_before_an_auto_release():
    # 予愿安洁莉娜飞到 (4, 2) 时按 STOP（先登记到 (4, 2)），之后回到部署格 (1, 1)，60 秒靠技能用法自动放技能：
    # MAA 自动释放也按登记的格子看就绪标记，所以那次释放之前要把登记改回 (1, 1)
    name = "予愿安洁莉娜"
    obs = observe([timed_deploy(14.0, name, drag=13.5, available=None)])
    obs = replace(
        obs,
        selects=(select(40.0, 40.4, name=name), select(60.0, 60.5, name=name)),
        skill_stops=(SkillStop(0, 0, evidence(40.0, "技能按钮显示 STOP")),),
        skill_events=(release(0, 60.0, 1, 60.5),),
        unit_moves=(
            UnitMove(0, 40.0, cands(((4, 2), 0.99)), evidence(40.0, "飞到的格子")),
            UnitMove(0, 60.0, cands(((1, 1), 0.99)), evidence(60.0, "回到部署格")),
        ),
    )
    draft = compile_(obs)
    assert [(a["type"], a.get("location")) for a in actions(draft)] == [
        ("Deploy", [1, 1]),
        ("SetUnitLocation", [4, 2]),
        ("Skill", None),
        ("SetUnitLocation", [1, 1]),
        ("SkillDaemon", None),
    ]
    assert draft["copilot"]["opers"][0]["skill_usage"] != 0


def test_sure_reading_equal_to_an_unsure_moved_tile_still_sets_the_location():
    # 40 秒飞到的格子拿不准（首选 (4, 2)，也可能是 (1, 4)），列为待确认；60 秒拿得准地看到她在 (4, 2)。使用者在待确认项
    # 里改选 (1, 4) 时 MAA 登记的就是 (1, 4)，所以 60 秒的技能用法自动释放之前仍要写一条改到 (4, 2) 的设置单位坐标
    name = "予愿安洁莉娜"
    obs = observe([timed_deploy(14.0, name, drag=13.5, available=None)])
    obs = replace(
        obs,
        selects=(select(40.0, 40.4, name=name), select(60.0, 60.5, name=name)),
        skill_stops=(SkillStop(0, 0, evidence(40.0, "技能按钮显示 STOP")),),
        skill_events=(release(0, 60.0, 1, 60.5),),
        unit_moves=(
            UnitMove(0, 40.0, cands(((4, 2), 0.55), ((1, 4), 0.45)), evidence(40.0, "飞到的格子，拿不准")),
            UnitMove(0, 60.0, cands(((4, 2), 0.99)), evidence(60.0, "仍在 (4, 2)")),
        ),
    )
    draft = compile_(obs)
    assert [(a["type"], a.get("location")) for a in actions(draft)] == [
        ("Deploy", [1, 1]),
        ("SetUnitLocation", [4, 2]),
        ("Skill", None),
        ("SetUnitLocation", [4, 2]),
        ("SkillDaemon", None),
    ]
    # 拿得准的那条不列待确认项
    assert [p["pointer"] for p in draft["pending"]] == ["/actions/1/location"]


def test_sure_reading_equal_to_an_unsure_deploy_tile_still_sets_the_location():
    # 部署格拿不准（首选 (1, 1)，也可能是 (2, 1)），列为待确认；撤退前拿得准地看到它在 (1, 1)。使用者改选 (2, 1) 时
    # MAA 登记的是 (2, 1)，按名字撤退会去错的格子找，所以撤退前要写设置单位坐标
    obs = kaltsit_retreat(seen=cands(((1, 1), 0.99)))
    unsure = replace(obs.deployments[0], location=cands(((1, 1), 0.55), ((2, 1), 0.45)))
    draft = compile_(replace(obs, deployments=(unsure,)))
    assert [(a["type"], a.get("location")) for a in actions(draft)] == [
        ("Deploy", [1, 1]),
        ("SetUnitLocation", [1, 1]),
        ("Retreat", None),
        ("SkillDaemon", None),
    ]
    assert [p["pointer"] for p in draft["pending"]] == ["/actions/0/location"]


class _Flying:
    """假的 DeployFinder.position：予愿安洁莉娜 back 秒以前飞在 (4, 2)，之后部署格 (1, 1) 上框到单位。记下每次问的
    时刻和证据图名（None 是不存图）。"""

    def __init__(self, back: float):
        self.back = back
        self.asked: list[tuple[float, str | None]] = []

    def position(self, samples, events, d, when, name):
        self.asked.append((when, name))
        tile = (4, 2) if when <= self.back else (1, 1)
        return cands((tile, 0.99)), evidence(when, "检测框")


def test_unit_back_on_its_tile_after_a_stop_is_registered_again_at_the_earliest_action():
    # 予愿安洁莉娜 40 秒飞起时按 STOP（先登记到 (4, 2)），41 秒回到部署格；50 秒部署别的单位，很久以后 90 秒才靠技能
    # 用法自动放技能。改回 (1, 1) 要写在能确定她回去的最早位置（50 秒的部署之前），不能拖到 90 秒那次释放之前：
    # 中间 MAA 按登记的 (4, 2) 去看就绪标记，她好了也不会自动放
    name = "予愿安洁莉娜"
    deploys = [
        timed_deploy(14.0, name, drag=13.5, available=None),
        timed_deploy(50.0, "冻河", drag=49.5, available=None, location=(3, 3)),
    ]
    selects = (select(40.0, 40.4, name=name), select(90.0, 90.5, name=name))
    stops = (SkillStop(0, 0, evidence(40.0, "技能按钮显示 STOP")),)
    found = FollowUp(deploys, list(selects), [release(0, 89.0, 1, 90.5)], [], [], [], list(stops), [])
    samples = [SimpleNamespace(time=t) for t in range(10, 120)]
    finder = _Flying(back=41.0)
    moves = unit_positions(finder, samples, found, {0})
    assert [(m.before, m.location[0].value) for m in moves] == [(40.0, (4, 2)), (44.0, (1, 1)), (90.0, (1, 1))]
    # 每 4 秒看一次（和往前看的 4 秒不重叠），只给确定回去的那一次存证据图
    assert [n for _, n in finder.asked if n and "back" in n] == ["position-01-back.jpg"]
    obs = replace(
        observe(deploys),
        selects=selects,
        skill_stops=stops,
        skill_events=tuple(found.skill_events),
        unit_moves=tuple(moves),
    )
    assert [(a["type"], a.get("name"), a.get("location")) for a in actions(compile_(obs))] == [
        ("Deploy", name, [1, 1]),
        ("SetUnitLocation", name, [4, 2]),
        ("Skill", name, None),
        ("SetUnitLocation", name, [1, 1]),
        ("Deploy", "冻河", [3, 3]),
        ("SkillDaemon", None, None),
    ]
    # 一直没回去：不记改回的那条，也不存图；下一个按名字的动作之前照常看
    finder = _Flying(back=200.0)
    moves = unit_positions(finder, samples, found, {0})
    assert [(m.before, m.location[0].value) for m in moves] == [(40.0, (4, 2)), (90.0, (4, 2))]
    assert not [n for _, n in finder.asked if n and "back" in n]
    assert [t for t, _ in finder.asked if 40.0 < t < 90.0] == [
        44.0,
        48.0,
        52.0,
        56.0,
        60.0,
        64.0,
        68.0,
        72.0,
        76.0,
        80.0,
        84.0,
        88.0,
    ]


def test_unit_retreated_away_from_its_tile_is_not_registered_back_after_the_retreat():
    # 凯尔希·思衡托 14 秒部署在 (1, 1)，移动到 (4, 2)；60 秒点开撤下。80 秒冻河部署在空出来的 (1, 1)，之后 (1, 1)
    # 上框到的是冻河。撤退以后不再看她回没回去：设置单位坐标会把冻河的登记挤掉，之后按名字找冻河就找不到
    name = "凯尔希·思衡托"
    deploys = [
        timed_deploy(14.0, name, drag=13.5, available=None),
        timed_deploy(80.0, "冻河", drag=79.5, available=None, location=(1, 1)),
    ]
    selects = [select(60.0, 60.4, name=name)]
    retreat = Retreat(60.4, 0, 0, cands(((4, 2), 0.99)), None, None, evidence(60.4, "撤退"))
    found = FollowUp(deploys, selects, [], [], [retreat], [], [], [])
    samples = [SimpleNamespace(time=float(t)) for t in range(10, 120)]
    moves = unit_positions(_Flying(back=81.0), samples, found, {0})
    assert [(m.before, m.location[0].value) for m in moves] == [(60.0, (4, 2))]
    obs = replace(observe(deploys), selects=tuple(selects), retreats=(retreat,), unit_moves=tuple(moves))
    kinds = [(a["type"], a.get("name")) for a in actions(compile_(obs))]
    assert ("SetUnitLocation", name) not in kinds[kinds.index(("Retreat", name)) + 1 :]


def test_another_unit_put_on_the_vacated_tile_is_not_taken_for_the_return():
    # 予愿安洁莉娜 40 秒飞起时按 STOP 后一直没回到部署格 (1, 1)；60 秒冻河部署到 (1, 1)，之后那一格上框到的是冻河。
    # 部署格上的下一次部署以后不再看：框到的可能是别的单位
    name = "予愿安洁莉娜"
    deploys = [
        timed_deploy(14.0, name, drag=13.5, available=None),
        timed_deploy(60.0, "冻河", drag=59.5, available=None),
    ]
    selects = [select(40.0, 40.4, name=name), select(90.0, 90.5, name=name)]
    stops = [SkillStop(0, 0, evidence(40.0, "技能按钮显示 STOP"))]
    found = FollowUp(deploys, selects, [release(0, 89.0, 1, 90.5)], [], [], [], stops, [])
    samples = [SimpleNamespace(time=float(t)) for t in range(10, 120)]
    finder = _Flying(back=61.0)
    moves = unit_positions(finder, samples, found, {0})
    assert [m.before for m in moves] == [40.0, 90.0]
    assert max(t for t, n in finder.asked if n is None) <= 59.5


@pytest.mark.parametrize("seen", [cands(((4, 2), 0.6), ((4, 3), 0.3)), cands(((1, 1), 0.6), ((4, 2), 0.35))])
def test_unsure_current_tile_is_pending_with_the_registered_tile_among_candidates(seen):
    draft = compile_(kaltsit_retreat(seen=seen))
    assert actions(draft)[1]["type"] == "SetUnitLocation"
    (item,) = items_at(draft, "/actions/1/location")
    assert [1, 1] in [c["value"] for c in item["candidates"]]


def test_instant_deploy_carries_the_kills_at_its_execution_and_timed_deploy_without_new_kills_is_pre_delay_only():
    # 塔露拉开局即时部署时击杀数是 0：不写；冻河的卡 29 秒可部署、29.5 秒拿起：即时，写那一刻的击杀数 5（28.6 秒的 9 是
    # 一次误读，之后回落），塔露拉之后费用涨过也不带费用条件；德克萨斯的卡 40 秒可部署、50 秒才拿起：择时，击杀数在冻河
    # 之后没涨过，费用涨过也不写，从冻河部署结束（30 秒）起全部用 pre_delay
    deploys = [
        timed_deploy(14.0, "塔露拉", drag=13.5, available=13.0),
        timed_deploy(30.0, "冻河", drag=29.5, available=29.0, location=(2, 2)),
        timed_deploy(51.0, "德克萨斯", drag=50.0, available=40.0, location=(3, 3)),
    ]
    kills = ((12.0, 0), (20.0, 3), (28.6, 9), (28.8, 5), (29.2, 5), (35.0, 5))
    costs = ((14.0, 4), (20.0, 10), (21.0, 10), (30.0, 10), (45.0, 18), (46.0, 18))
    draft = compile_(replace(observe(deploys), kills=kills, costs=costs))
    assert "kills" not in actions(draft)[0]
    # 冻河：击杀数 28.8 秒到 5，卡片 29 秒可部署，pre_delay 从较晚的 29 秒补到拿起卡（29.5 秒）
    assert actions(draft)[1] == {"type": "Deploy", "name": "冻河", "location": [2, 2], "direction": "Right"} | {
        "kills": 5,
        "pre_delay": 500,
    }
    timing = draft["action_timing"][1]
    assert timing["timed"] is False and [(a["field"], a["value"]) for a in timing["anchors"]] == [("kills", 5)]
    assert actions(draft)[2] == {"type": "Deploy", "name": "德克萨斯", "location": [3, 3], "direction": "Right"} | {
        "pre_delay": 20000
    }


def test_deploy_without_a_known_available_time_is_instant_with_the_kills_floor():
    # 认不出是哪张卡的再部署这类：看不出卡片什么时候可部署，按即时处理，同样写执行那一刻的击杀数
    deploys = [timed_deploy(30.0, "自爆榴弹", drag=29.5, available=None)]
    draft = compile_(replace(observe(deploys), kills=((12.0, 0), (25.0, 7), (26.0, 7))))
    assert actions(draft)[0]["kills"] == 7 and "pre_delay" not in actions(draft)[0]
    timing = draft["action_timing"][0]
    assert (timing["condition"], timing["timed"], timing["delay"], timing["condition_time"]) == (
        "unknown",
        False,
        None,
        None,
    )


def test_instant_deploy_waits_after_the_kills_floor_as_long_as_the_author_did():
    # 2 倍速，卡片 24 秒可部署，击杀数 24.8 秒才到 5，作者 26.3 秒拿起卡。MAA 先等击杀数和卡片，
    # 再等 pre_delay，所以从击杀数达到补 1.5 游戏秒，2 倍速下是 750 ms；不写的话 MAA 一到 5 就部署，早了 1.5 游戏秒
    deploys = [timed_deploy(27.0, "塔露拉", drag=26.3, available=24.0)]
    draft = compile_(replace(observe(deploys, initial=2), kills=((12.0, 0), (20.0, 3), (24.8, 5), (25.5, 5))))
    assert actions(draft)[1] == {"type": "Deploy", "name": "塔露拉", "location": [1, 1], "direction": "Right"} | {
        "kills": 5,
        "pre_delay": 750,
    }
    timing = draft["action_timing"][1]
    assert (timing["timed"], timing["delay"], timing["pre_delay"]) == (False, 2.3, 750)


def test_instant_deploy_pre_delay_counts_from_the_card_when_the_kills_came_first():
    # 击杀数 22 秒到 5，卡片 25 秒才可部署，26 秒拿起：pre_delay 从卡片可部署算起
    (timing,) = plan([Step(26.0, 26.5, 25.0, floor=True)], 12.0, None, ((12.0, 0), (22.0, 5), (23.0, 5)), [1.0])
    assert (timing.timed, timing.kills.value, timing.kills.time, timing.pre_delay) == (False, 5, 22.0, 1000)


def test_instant_deploy_pre_delay_counts_from_the_previous_action_when_both_were_met_before_it_ended():
    # 卡片 18 秒可部署、击杀数 15 秒到 4，都早于上一个动作结束（21 秒）：从 21 秒补到 22 秒，2 倍速下 500 ms
    steps = [Step(20.0, 21.0, None), Step(22.0, 22.5, 18.0, floor=True)]
    (_, timing) = plan(steps, 12.0, None, ((12.0, 0), (15.0, 4), (16.0, 4)), [2.0, 2.0])
    assert (timing.timed, timing.condition, timing.kills.value, timing.pre_delay) == (False, 21.0, 4, 500)


@pytest.mark.parametrize(
    ("available", "kills_at", "drag", "wait", "usage_first"),
    [
        # 卡片 44 秒可部署，离技能动作（35.5 秒）超过 1500 ms：技能用法排在冻河前面，在 MAA 等冻河的条件之前结束
        (44.0, 42.0, 46.0, 2000, True),
        # 卡片 36 秒可部署，离技能动作不到 1500 ms：技能用法排在冻河后面，这时已经过了 1500 ms，不再补
        (36.0, 35.8, 37.5, 1500, False),
    ],
    ids=["usage-before-deploy", "usage-after-deploy"],
)
def test_skill_usage_never_delays_an_instant_deploy_with_a_kills_floor(available, kills_at, drag, wait, usage_first):
    # 冻河即时部署，带击杀数下限 6 和从卡片可部署算起的 pre_delay。对照没有技能用法动作（塔露拉只放一次）的同一个对局：
    # 冻河的条件、pre_delay 和执行时刻都不变
    def frost_draft(*releases):
        obs = with_frost(tallulah_releases(*releases), placed=drag + 0.5, drag=drag, available=available)
        return compile_(replace(obs, kills=((12.0, 0), (kills_at, 6), (kills_at + 0.7, 6))))

    draft = frost_draft((30.0, 35.0), (50.0, 50.2))
    alone = frost_draft((30.0, 35.0))
    frost = FROST | {"kills": 6, "pre_delay": wait}
    then = [ONCE | {"pre_delay": 1500}, frost] if usage_first else [frost, ONCE]
    assert actions(draft)[1:] == [
        {"type": "Skill", "name": "塔露拉", "pre_delay": 21000},
        *then,
        {"type": "SkillDaemon"},
    ]
    assert actions(alone)[2] == frost
    k = actions(draft).index(frost)
    assert {**draft["action_timing"][k], "evidence": None} == {**alone["action_timing"][2], "evidence": None}


def test_skill_usage_never_delays_a_bullet_time_with_a_kills_floor():
    # 35.5 秒择时放了技能；击杀数 35.6 秒到 6，36 秒点开德克萨斯，慢放里等冻河的卡（37.2 秒可部署），37.5 秒拿起。
    # MAA 打开子弹时间只等击杀数：pre_delay 从 35.6 秒算起，400 ms。卡片 1500 ms 以后才可部署，但子弹时间等的不是它，
    # 技能用法动作写在子弹时间前面会把它推迟，所以排在这次部署后面
    def bullet_draft(*releases):
        obs = tallulah_releases(*releases)
        obs = replace(
            with_frost(obs, placed=37.6, drag=37.5, available=37.2),
            selects=(*obs.selects, select(36.0, 37.6, d=1, name="德克萨斯")),
            kills=((12.0, 0), (35.6, 6), (36.3, 6)),
        )
        deploys = (obs.deployments[0], deploy(20.0, "德克萨斯", location=(3, 3)), obs.deployments[1])
        return compile_(replace(obs, deployments=deploys))

    draft = bullet_draft((30.0, 35.0), (50.0, 50.2))
    alone = bullet_draft((30.0, 35.0))
    bullet = {"type": "BulletTime", "name": "德克萨斯", "kills": 6, "pre_delay": 400}
    assert [a["type"] for a in actions(draft)][2:] == ["Skill", "BulletTime", "Deploy", "SkillUsage", "SkillDaemon"]
    assert actions(draft)[3] == actions(alone)[3] == bullet
    assert {**draft["action_timing"][3], "evidence": None} == {**alone["action_timing"][3], "evidence": None}


def pointers(draft) -> list[str]:
    """草稿里所有指向动作的指针。"""
    found = [p["pointer"] for p in draft["pending"]]
    found += draft["skill_stops"]
    found += [p for b in draft["bullet_times"] for p in (b["pointer"], b["next"])]
    found += [p for r in draft["retreat_units"] for p in (r["retreat"], r["unit"])]
    found += [p for e in draft["unit_events"] for p in (e["pointer"], e["unit"]) if p is not None]
    found += [h["pointer"] for h in draft["hints"]]
    return found


def assert_no_dangling(draft):
    n = len(actions(draft))
    assert len(draft["action_timing"]) == len(draft["evidence"]) == len(draft["action_times"]) == n
    for p in pointers(draft):
        if p.startswith("/actions/"):
            assert int(p.split("/")[2]) <= n, p
    for p in draft["skill_stops"]:
        assert actions(draft)[int(p.rsplit("/", 1)[1])]["type"] == "Skill"
    for b in draft["bullet_times"]:
        assert actions(draft)[int(b["pointer"].rsplit("/", 1)[1])]["type"] == "BulletTime"
        assert int(b["next"].rsplit("/", 1)[1]) == int(b["pointer"].rsplit("/", 1)[1]) + 1
    for r in draft["retreat_units"]:
        assert actions(draft)[int(r["retreat"].rsplit("/", 1)[1])]["type"] == "Retreat"


def stop_then_retreat(between=None, retreated=0):
    """塔露拉 14 秒部署，60.2 秒点开按 STOP，61.2 秒点开撤下第 retreated 次部署的单位，80 秒再部署塔露拉；
    between 是 STOP 和撤退之间的部署。击杀数 58 秒涨到 20，费用 50 秒比部署后涨了 25（不写费用条件）。"""
    deploys = [timed_deploy(14.0, "塔露拉", drag=13.5, available=13.0)]
    deploys.append(timed_deploy(20.0, "德克萨斯", drag=19.5, available=19.0, location=(2, 2)))
    if between is not None:
        deploys.append(timed_deploy(between, "冻河", drag=between - 0.1, available=between - 0.5, location=(3, 3)))
    deploys.append(timed_deploy(80.0, "塔露拉", drag=79.5, available=79.0))
    obs = observe(deploys)
    retreat = Retreat(61.6, 1, retreated, cands(((1, 1), 0.99)), None, None, evidence(61.6, "撤退"))
    return replace(
        obs,
        selects=(select(60.2, 60.8), select(61.2, 61.6, d=retreated)),
        skill_stops=(SkillStop(0, 0, evidence(60.2, "技能按钮显示 STOP")),),
        retreats=(retreat,),
        kills=((12.0, 0), (40.0, 13), (41.0, 13), (58.0, 20), (59.0, 20), (79.0, 25), (80.0, 25)),
        costs=((20.0, 5), (50.0, 30), (51.0, 30)),
    )


def test_stop_right_before_retreating_the_same_unit_is_written_as_the_retreat_only():
    # 撤退本身就会结束技能：不写 STOP 的技能动作，STOP 的时机条件挪到撤退上，只有击杀数 20 和 pre_delay（从 58 秒到
    # 点开按 STOP 的 60.2 秒），费用涨过也不写；再部署的塔露拉带部署那一刻的击杀数
    draft = compile_(stop_then_retreat())
    assert [a["type"] for a in actions(draft)] == ["Deploy", "Deploy", "Retreat", "Deploy", "SkillDaemon"]
    assert actions(draft)[2] == {"type": "Retreat", "name": "塔露拉", "kills": 20, "pre_delay": 2200}
    assert actions(draft)[3]["kills"] == 25
    assert draft["skill_stops"] == []
    assert draft["retreat_units"] == [{"retreat": "/actions/2", "unit": "/actions/0"}]
    assert draft["action_timing"][2]["execute"]["video_time"] == 60.2
    # 按 STOP 的那次点选单列在撤退前面，说明为什么没写技能动作
    (event,) = [e for e in draft["unit_events"] if e["kind"] == "select"]
    assert (event["pointer"], event["video_time"]) == ("/actions/2", 60.2) and "STOP" in event["message"]
    assert_no_dangling(draft)


@pytest.mark.parametrize(("between", "retreated"), [(61.0, 0), (None, 1)], ids=["deploy-in-between", "other-unit"])
def test_stop_followed_by_another_action_or_another_units_retreat_stays_a_skill_action(between, retreated):
    draft = compile_(stop_then_retreat(between, retreated))
    (stop,) = draft["skill_stops"]
    at = int(stop.rsplit("/", 1)[1])
    assert actions(draft)[at]["type"] == "Skill" and actions(draft)[at]["kills"] == 20
    assert actions(draft)[at + 1]["type"] != "Retreat" or actions(draft)[at + 1]["name"] != "塔露拉"
    assert all(e["kind"] != "select" for e in draft["unit_events"])
    assert_no_dangling(draft)


def test_retreat_standing_in_for_the_stop_shows_the_stop_frame_as_its_execution():
    draft = compile_(stop_then_retreat())
    notes = [e["note"] for e in draft["action_timing"][2]["evidence"]]
    assert "技能按钮显示 STOP" in notes


def test_kills_misread_for_a_frame_or_two_is_not_taken_for_the_floor():
    # 110131 那样：5 被连着两帧误读成 155、165，又读回 5；执行那一刻的击杀数是 6
    kills = ((12.0, 0), (20.0, 5), (20.2, 155), (20.4, 165), (20.6, 5), (29.0, 6))
    deploys = [timed_deploy(30.0, "凯尔希·思衡托", drag=29.5, available=29.0)]
    draft = compile_(replace(observe(deploys), kills=kills))
    assert actions(draft)[0]["kills"] == 6


@pytest.mark.parametrize(
    "kills",
    [
        ((9.0, 5), (20.0, 5), (20.2, 500), (20.4, 507), (20.6, 6), (25.0, 6)),
        # 误读落在上一个动作结束（10.5 秒）前：比较“涨没涨过”的基准也不取误读的 500
        ((9.0, 5), (10.4, 500), (10.6, 5), (20.6, 6), (25.0, 6)),
    ],
    ids=["misread-before-execution", "misread-before-previous-ended"],
)
def test_kills_misread_for_a_frame_or_two_is_not_taken_for_a_timed_anchor(kills):
    # 110131 遥那样：择时动作的击杀数锚点也不取误读的 500、507
    steps = [Step(10.0, 10.5, None), Step(30.0, 30.5, 12.0)]
    (_, timing) = plan(steps, 0.0, None, kills, [1.0, 1.0])
    assert timing.timed and (timing.kills.value, timing.kills.time) == (6, 20.6)


def test_instant_retreat_carries_no_kills_floor():
    # 击杀数下限只给即时部署：即时撤退照旧不带条件
    obs = observe([timed_deploy(14.0, "塔露拉", drag=13.5, available=13.0)])
    retreat = Retreat(16.4, 0, 0, cands(((1, 1), 0.99)), None, None, evidence(16.4, "撤退"))
    obs = replace(obs, selects=(select(16.0, 16.4),), retreats=(retreat,), kills=((12.0, 0), (15.0, 3), (16.0, 3)))
    draft = compile_(obs)
    assert actions(draft)[1] == {"type": "Retreat", "name": "塔露拉"}
    assert draft["action_timing"][1]["timed"] is False and draft["action_timing"][1]["anchors"] == []


def angelina_stop_then_retreat(*, back_seen_before_retreat: bool, retreat_open: float = 0.4):
    """予愿安洁莉娜 14 秒部署在 (1, 1)，40 秒飞在 (4, 2) 时按 STOP，之后落回部署格，45 秒点开撤退（面板开
    retreat_open 秒）。back_seen_before_retreat：44 秒就确定她回去了（单独补一条设置单位坐标）；否则撤退前才看到她在
    部署格（设置单位坐标挂在撤退前面）。"""
    name = "予愿安洁莉娜"
    obs = observe([timed_deploy(14.0, name, drag=13.5, available=13.0)])
    retreat = Retreat(45.0 + retreat_open, 1, 0, cands(((1, 1), 0.99)), None, None, evidence(45.4, "撤退"))
    back = 44.0 if back_seen_before_retreat else 45.0
    return replace(
        obs,
        selects=(select(40.0, 40.4, name=name), select(45.0, 45.0 + retreat_open, name=name)),
        skill_stops=(SkillStop(0, 0, evidence(40.0, "技能按钮显示 STOP")),),
        retreats=(retreat,),
        unit_moves=(
            UnitMove(0, 40.0, cands(((4, 2), 0.99)), evidence(40.0, "当前格子")),
            UnitMove(0, back, cands(((1, 1), 0.99)), evidence(back, "回到部署格")),
        ),
        kills=((12.0, 0), (30.0, 9), (31.0, 9)),
    )


@pytest.mark.parametrize("back_seen_before_retreat", [True, False], ids=["set-back-alone", "set-back-before-retreat"])
def test_set_unit_location_added_by_the_tool_between_stop_and_retreat_still_merges(back_seen_before_retreat):
    # 工具补的设置单位坐标不是作者的操作：STOP 和撤退仍然合并；登记先改到 (4, 2) 再改回 (1, 1)，撤退按最后的登记找她
    name = "予愿安洁莉娜"
    draft = compile_(angelina_stop_then_retreat(back_seen_before_retreat=back_seen_before_retreat))
    assert [(a["type"], a.get("location")) for a in actions(draft)] == [
        ("Deploy", [1, 1]),
        ("SetUnitLocation", [4, 2]),
        ("SetUnitLocation", [1, 1]),
        ("Retreat", None),
        ("SkillDaemon", None),
    ]
    assert actions(draft)[3] == {"type": "Retreat", "name": name, "kills": 9, "pre_delay": 10000}
    assert draft["skill_stops"] == []
    assert_no_dangling(draft)


def test_bullet_time_between_stop_and_retreat_keeps_the_stop():
    # 作者点开她以后在慢放里等了 2.5 秒才撤退：中间是子弹时间（作者的操作），STOP 照写技能动作
    draft = compile_(angelina_stop_then_retreat(back_seen_before_retreat=True, retreat_open=2.5))
    types = [a["type"] for a in actions(draft)]
    assert types[types.index("Skill") :] == ["Skill", "SetUnitLocation", "BulletTime", "Retreat", "SkillDaemon"]
    assert len(draft["skill_stops"]) == 1
    assert_no_dangling(draft)
