"""即时与择时、技能动作和技能用法动作、提前结束技能、设置单位坐标、预置装置的技能：合成的部署观测编译成草稿。"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_draft_compiler import cands, compile_, deploy, evidence, items_at, observe

from maavideo2copilot.analyze.pipeline import FollowUp, unit_positions
from maavideo2copilot.draft.timing import PREVIOUS, Step, cost_anchor, plan, step_rates
from maavideo2copilot.observation import (
    DeviceSkill,
    ReleaseBasis,
    Retreat,
    SkillEvent,
    SkillStop,
    SkillTrigger,
    UnitMove,
    UnitSelect,
)


def timed_deploy(t: float, name: str, *, drag: float, available: float | None, location=(1, 1)):
    return replace(deploy(t, name, location=location), drag_start=drag, available=available)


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
    (anchor,) = timing["anchors"]  # 只有击杀数：费用没有读数
    assert anchor["field"] == "kills" and anchor["time"]["video_time"] == 28.8
    assert timing["evidence"]


def test_deploy_right_after_the_card_is_ready_is_instant():
    draft = compile_(observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=29.0)]))
    assert set(actions(draft)[0]) == {"type", "name", "location", "direction"}
    assert draft["action_timing"][0]["timed"] is False


def test_cost_changes_count_from_the_previous_action_and_pre_delay_follows_the_speed():
    deploys = [
        timed_deploy(18.0, "塔露拉", drag=17.8, available=None),
        timed_deploy(40.0, "冻河", drag=39.0, available=30.0, location=(2, 2)),
    ]
    # 15 秒的读数在上一个动作结束（18 秒）以前，不算基准；基准是 18 秒的 2
    costs = ((15.0, 30), (18.0, 2), (25.0, 9), (35.0, 15))
    draft = compile_(replace(observe(deploys, initial=2), costs=costs))
    assert actions(draft)[0]["type"] == "SpeedUp"
    deploy_two = actions(draft)[2]
    # 2 倍速下剩下的 4 游戏秒是 2 现实秒
    assert (deploy_two["cost_changes"], deploy_two["pre_delay"]) == (13, 2000)
    assert "kills" not in deploy_two


def test_without_any_anchor_the_wait_is_all_pre_delay_from_the_previous_action():
    draft = compile_(observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=20.0)]))
    assert actions(draft)[0]["pre_delay"] == 17500  # 对局开始 12 秒到拖卡 29.5 秒
    assert "kills" not in actions(draft)[0] and "cost_changes" not in actions(draft)[0]


def test_slow_motion_after_a_bullet_time_stretches_pre_delay():
    assert step_rates(["SpeedUp", "BulletTime", "Skill", "Deploy"]) == [1.0, 2.0, 0.2, 2.0]
    steps = [Step(10.0, 10.5, None), Step(15.5, 16.0, PREVIOUS)]
    (_, timing) = plan(steps, 0.0, None, (), (), [2.0, 0.2])
    # 条件是上一个动作结束（10.5 秒），5 游戏秒在约 1/5 速的慢放里是 25 现实秒
    assert (timing.timed, timing.delay, timing.pre_delay) == (True, 5.0, 25000)


@pytest.mark.parametrize(
    "costs",
    [
        [(0.0, 25), (1.0, 20), (2.0, 12), (3.0, 6), (3.5, 6), (4.0, 6)],
        [(0.0, -10), (1.0, -8), (2.0, -5), (2.5, -5), (3.0, -5)],
        [(0.0, -1), (1.0, 0), (1.5, 0), (2.0, 0)],
    ],
    ids=["跌到目标值不小于0", "负费用里涨", "目标值贴着0"],
)
def test_cost_anchor_that_maa_would_meet_at_once_is_not_written(costs):
    # MAA 按目标值（基准 + cost_changes）的正负定方向：方向对不上的锚点一看就满足，不能写
    assert cost_anchor(costs, 0.0, 5.0) is None


def test_cost_anchor_in_the_direction_maa_waits_for_is_kept():
    assert cost_anchor([(0.0, 5), (1.0, 8), (1.5, 8), (2.0, 8)], 0.0, 5.0).value == 3
    assert cost_anchor([(0.0, 2), (1.0, -3), (1.5, -3), (2.0, -3)], 0.0, 5.0).value == -5


def test_anchor_reached_before_the_previous_action_ended_is_not_used():
    steps = [Step(10.0, 10.5, None), Step(20.0, 20.5, 12.0)]
    (_, timing) = plan(steps, 0.0, None, ((9.0, 5), (10.2, 6)), ((10.0, 120), (10.6, 130)), [1.0, 1.0])
    # 击杀数在 10.5 秒以前就到了 6；费用读数是三位数，不拿来当锚点
    assert timing.anchors == () and timing.pre_delay == 9500


@pytest.mark.parametrize(
    ("kills", "costs", "fields"),
    [
        # 予愿安洁莉娜那样：击杀数 20 秒涨到 13 在前，费用 26 秒才涨到 +12：两个都写，pre_delay 从费用锚点算起
        (((9.0, 10), (20.0, 13), (24.0, 13)), ((10.6, 5), (15.0, 8), (26.0, 17), (27.0, 17)), (13, 12)),
        # 反过来：费用 18 秒先到 +5，击杀数 26 秒才涨到 13：pre_delay 从击杀数锚点算起
        (((9.0, 10), (26.0, 13), (27.0, 13)), ((10.6, 5), (18.0, 10), (19.0, 10)), (13, 5)),
    ],
    ids=["击杀数在前", "费用在前"],
)
def test_timed_action_waits_on_both_kills_and_cost_then_pre_delay_from_the_later(kills, costs, fields):
    # MAA 先等费用变化、再等击杀数，两个都满足才往下走：只写费用时，使用者清怪比作者慢会在击杀数不够时提前动手
    steps = [Step(10.0, 10.5, None), Step(30.0, 30.5, 12.0)]
    (_, timing) = plan(steps, 0.0, None, kills, costs, [1.0, 1.0])
    assert timing.fields() == {"kills": fields[0], "cost_changes": fields[1], "pre_delay": 4000}
    assert [a.time for a in timing.anchors] == sorted(a.time for a in timing.anchors)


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
        {"type": "SkillUsage", "name": "塔露拉", "skill_usage": 1},  # 之后还有两次：改成好了就用
        {"type": "SkillDaemon"},
    ]
    assert not items_at(draft, "/opers/0/skill_usage")


def test_one_instant_release_left_after_the_timed_one_is_used_once():
    draft = compile_(tallulah_releases((30.0, 35.0), (50.0, 50.2)))
    assert actions(draft)[2] == {"type": "SkillUsage", "name": "塔露拉", "skill_usage": 2, "skill_times": 1}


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


def unready_release(select_at: float):
    """塔露拉 14 秒部署，select_at 秒点开、0.5 秒后面板消失；读不到就绪时刻（标记没画出来），这次是拿不准的释放。"""
    obs = tallulah_releases((select_at, select_at))
    event = replace(obs.skill_events[0], ready_start=None, ready_end=None, unsure=True, basis=ReleaseBasis.UNSEEN)
    kills = ((20.0, 3), (35.0, 6), (36.0, 6))
    costs = ((14.5, 5), (38.0, 20), (39.0, 20))
    return replace(obs, skill_events=(event,), kills=kills, costs=costs)


def test_release_without_a_ready_time_is_timed_from_the_previous_action():
    # 读不到就绪时刻：条件按撤退的口径取上一个动作结束（14 秒的部署）。26 游戏秒后才点开，超过界线，写成择时：
    # 击杀数和费用变化都写，pre_delay 从较晚的费用锚点（38 秒）补到 40 秒，宁可多等也不提前放
    draft = compile_(unready_release(40.0))
    assert actions(draft)[1:] == [
        {"type": "Skill", "name": "塔露拉", "kills": 6, "cost_changes": 15, "pre_delay": 2000},
        {"type": "SkillDaemon"},
    ]
    assert draft["action_timing"][1]["condition"] == "previous"
    assert draft["copilot"]["opers"][0]["skill_usage"] == 0
    assert items_at(draft, "/actions/1")  # 拿不准放没放，仍列为待确认


def test_release_without_a_ready_time_soon_after_the_previous_action_stays_instant():
    draft = compile_(unready_release(16.0))  # 离部署 2 游戏秒，不超过界线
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
