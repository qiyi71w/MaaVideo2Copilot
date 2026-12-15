"""游戏时钟、费用来源和后期变速：用合成的状态序列和费用读数，只看 gameclock 公开函数的返回值。"""

import math

import pytest

from maavideo2copilot.analyze import gameclock as gc
from maavideo2copilot.analyze.gameclock import ClockFrame, CostSource, Pace
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.observation import (
    Candidate,
    Departure,
    DeployEvent,
    Direction,
    Evidence,
    LeaveReason,
    Retreat,
    SkillEvent,
    SkillInfo,
    SkillTrigger,
    UnitKind,
    UnitSelect,
)
from maavideo2copilot.resources import CostOptions
from maavideo2copilot.resources.data import cost_options

STEP = 0.2  # 扫描帧的间隔（5 fps）
OPTIONS = CostOptions(initial=10, max=99, interval=1.0)
NO_SPANS: list[gc.SourceSpan] = []


def seen(t: float) -> tuple[Evidence, ...]:
    return (Evidence(f"{t}.jpg", "画面", t),)


def frames(*segments: tuple[float, Pace, int], start: float = 10.0) -> list[ClockFrame]:
    """按 (视频秒数, 推进方式, 倍速) 一段段排出的扫描帧，每 STEP 秒一帧。"""
    result, t = [], start
    for seconds, pace, speed in segments:
        for _ in range(round(seconds / STEP)):
            result.append(ClockFrame(round(t, 3), pace, speed))
            t += STEP
    return result


def readings(clock_frames, factor=lambda t: 1.0, extra=lambda t: 0, options=OPTIONS) -> list[tuple[float, int]]:
    """每一帧读到的费用：真实的游戏时间按回费速度回费。factor(t) 是视频在 t 附近被后期变速的倍数（真实游戏时间比按
    画面重建的多出的倍数），extra(t) 是到 t 为止别的来源给的费用。"""
    game = gc.game_clock(clock_frames)
    costs, true, previous = [], 0.0, None
    for f in clock_frames:
        now = game.at(f.time)
        if previous is not None:
            true += (now - previous) * factor(f.time)
        previous = now
        costs.append((f.time, min(options.max, options.initial + math.floor(true / options.interval) + extra(f.time))))
    return costs


def check(clock_frames, costs, spans=NO_SPANS, options=OPTIONS) -> gc.ClockCheck:
    game = gc.game_clock(clock_frames)
    return gc.check_clock(gc.cost_steps(costs, game, options, spans), game, options)


# ---- 游戏时钟 ----


def test_clock_follows_speed_pause_and_slow_motion():
    states = [
        *[(10.0 + k * STEP, Screen.BATTLE, False) for k in range(5)],  # 开局倍速按钮还暗着：对局没开始走
        *[(11.0 + k * STEP, Screen.BATTLE, True) for k in range(20)],  # 1 倍速 4 秒
        *[(15.0 + k * STEP, Screen.BATTLE, True) for k in range(20)],  # 15 秒切到 2 倍速，4 秒
        *[(19.0 + k * STEP, Screen.PAUSE, True) for k in range(10)],  # 暂停 2 秒
        *[(21.0 + k * STEP, Screen.BATTLE_SIDE, None) for k in range(10)],  # 点开干员慢放 2 秒
        *[(23.0 + k * STEP, Screen.OTHER, None) for k in range(2)],  # 读不出画面状态：沿用慢放
        *[(23.4 + k * STEP, Screen.BATTLE, True) for k in range(5)],
    ]
    game = gc.game_clock(gc.clock_frames(states, 1, [15.0]))
    # 状态在相邻两帧的中点切换
    assert game.at(10.8) == 0.0
    assert game.at(14.9) == pytest.approx(4.0)  # 10.9–14.9 秒 1 倍速
    assert game.at(18.9) == pytest.approx(12.0)  # 再 4 秒 2 倍速
    assert game.at(20.9) == pytest.approx(12.0)  # 暂停不走
    slow = gc.SLOW_RATES[2]
    assert game.at(23.3) == pytest.approx(12.0 + 2.4 * slow)  # 慢放 2 秒，加上读不出的两帧
    assert game.at(24.0) == pytest.approx(12.0 + 2.4 * slow + 0.7 * 2)


def test_without_any_readable_speed_button_the_clock_runs_from_the_first_frame():
    states = [(10.0 + k * STEP, Screen.BATTLE, None) for k in range(11)]
    game = gc.game_clock(gc.clock_frames(states, 1, []))
    assert game.at(12.0) == pytest.approx(2.0)


def test_post_edit_scale_multiplies_the_clock():
    run = frames((10.0, Pace.RUN, 1))
    assert gc.game_clock(run, 1.5).at(run[-1].time) == pytest.approx(1.5 * gc.game_clock(run).at(run[-1].time))


# ---- 核对与后期变速 ----


def test_regular_speed_toggles_are_not_a_post_edit_speed_change():
    run = frames((40.0, Pace.RUN, 1), (30.0, Pace.RUN, 2), (20.0, Pace.RUN, 1), (30.0, Pace.RUN, 2))
    result = check(run, readings(run))
    assert result.ratio == pytest.approx(1.0, abs=0.03)
    assert result.changed is None
    assert gc.scale_for(result) == 1.0


def test_slow_motion_and_pause_count_at_their_own_rates():
    run = frames(
        (20.0, Pace.RUN, 2),
        (3.0, Pace.SLOW, 2),
        (10.0, Pace.RUN, 2),
        (4.0, Pace.STOP, 2),
        (20.0, Pace.RUN, 2),
        (5.0, Pace.SLOW, 1),
        (30.0, Pace.RUN, 1),
    )
    result = check(run, readings(run))
    assert result.ratio == pytest.approx(1.0, abs=0.03)
    assert result.changed is None


def test_whole_battle_sped_up_in_editing_is_scaled_by_the_measured_ratio():
    run = frames((40.0, Pace.RUN, 1), (60.0, Pace.RUN, 2))
    result = check(run, readings(run, factor=lambda t: 1.5))
    assert result.ratio == pytest.approx(1.5, abs=0.05)
    assert result.changed is None
    scale = gc.scale_for(result)
    assert scale == pytest.approx(1.5, abs=0.05)
    end = run[-1].time
    assert gc.game_clock(run, scale).at(end) == pytest.approx(1.5 * gc.game_clock(run).at(end), rel=0.05)


def test_ratio_changing_mid_battle_is_unsupported_with_a_reason():
    run = frames((50.0, Pace.RUN, 1), (60.0, Pace.RUN, 1))
    result = check(run, readings(run, factor=lambda t: 1.0 if t < 60.0 else 1.6))
    assert result.changed is not None
    assert "中途变了" in result.changed
    at, before, after = result.split
    assert at == pytest.approx(60.0, abs=1.0)
    assert (before, after) == (pytest.approx(1.0, abs=0.05), pytest.approx(1.6, abs=0.08))


def test_too_few_natural_regen_intervals_are_not_checked():
    run = frames((8.0, Pace.RUN, 1))
    result = check(run, readings(run, factor=lambda t: 2.0))
    assert result.ratio is None and result.changed is None
    assert gc.scale_for(result) == 1.0


# ---- 费用来源 ----


def deploy(t: float, name: str = "桃金娘", skills=(), kind=UnitKind.OPERATOR) -> DeployEvent:
    return DeployEvent(
        video_time=t,
        name=(Candidate(name, 0.99),),
        skill=(Candidate(1, 0.99),),
        elite=(),
        location=(Candidate((3, 3), 0.99),),
        direction=(Candidate(Direction.RIGHT, 0.99),),
        evidence=seen(t),
        kind=(Candidate(kind, 1.0),),
        skills=tuple(skills),
    )


def select(start: float, end: float, d: int | None, name: str = "桃金娘") -> UnitSelect:
    return UnitSelect(start, end, d, (Candidate(name, 0.99),), (), None, seen(start))


def spans(deploys=(), selects=(), skills=(), retreats=(), departures=(), unread=(), devices=frozenset(), end=200.0):
    return gc.source_spans(deploys, selects, skills, retreats, departures, unread, devices, end)


def sources_at(steps: list[gc.CostStep], t: float) -> frozenset[CostSource]:
    return next(s.sources for s in steps if s.start <= t < s.end)


def test_skill_giving_cost_over_time_is_left_out_of_the_check():
    """极境这类技能在持续时间里逐渐给费：那一段费用涨得快，不拿来核对，不会被当成比例中途变了。"""
    roomy = CostOptions(initial=10, max=999, interval=1.0)
    run = frames((110.0, Pace.RUN, 1))
    released = 50.0
    # 放技能以后 45 秒里每 2 秒多给 1 点，和自然回费错开半秒（同一张扫描帧里涨 2 点的一步本来就不算自然回费）
    costs = readings(run, extra=lambda t: min(22, max(0, math.floor((t - released - 0.5) * 0.5))), options=roomy)
    game = gc.game_clock(run)
    assert check(run, costs, options=roomy).changed is not None  # 不排除就会误判
    elysium = deploy(15.0, "极境", [SkillInfo(1, SkillTrigger.MANUAL, gives_cost=True)])
    skill = SkillEvent(0, SkillTrigger.MANUAL, 40.0, 48.0, released, True, 0)
    # 技能放完，就绪标记再出现以前都算技能给费
    again = SkillEvent(0, SkillTrigger.MANUAL, 100.0, None, None, True)
    found = spans([elysium], [select(48.0, released, 0, "极境")], [skill, again])
    steps = gc.cost_steps(costs, game, roomy, found)
    assert CostSource.SKILL in sources_at(steps, 90.0) and sources_at(steps, 105.0) == {CostSource.REGEN}
    result = gc.check_clock(steps, game, roomy)
    assert result.changed is None and result.ratio == pytest.approx(1.0, abs=0.03)


def test_auto_skill_giving_cost_counts_for_the_whole_time_on_the_field():
    texas = deploy(20.0, "德克萨斯", [SkillInfo(1, SkillTrigger.AUTO, gives_cost=True)])
    gone = Departure(0, 70.0, LeaveReason.DEFEATED, seen(70.0))
    found = spans([texas], skills=[SkillEvent(0, SkillTrigger.AUTO, 20.0, None, None, True)], departures=[gone])
    run = frames((100.0, Pace.RUN, 1))
    steps = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, found)
    assert CostSource.SKILL in sources_at(steps, 50.0)
    assert sources_at(steps, 80.0) == {CostSource.REGEN}
    # 不给费的自动技能不算
    quiet = spans([texas], skills=[SkillEvent(0, SkillTrigger.AUTO, 20.0, None, None, False)])
    assert CostSource.SKILL not in sources_at(gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, quiet), 50.0)


def test_unread_ready_marker_of_a_manual_cost_skill_counts_for_the_whole_time_on_the_field():
    myrtle = deploy(20.0, skills=[SkillInfo(1, SkillTrigger.MANUAL, gives_cost=True)])
    run = frames((60.0, Pace.RUN, 1))
    steps = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, spans([myrtle], unread=[0]))
    assert CostSource.SKILL in sources_at(steps, 50.0)


def test_operator_retreat_refund_and_deploy_are_sources_but_summon_retreat_is_not():
    operator, summon = deploy(20.0), deploy(25.0, "棋子", kind=UnitKind.SUMMON)
    retreats = [
        Retreat(40.0, 0, 0, (Candidate((3, 3), 0.99),), 6, 6, seen(40.0)),
        Retreat(60.0, 1, 1, (Candidate((3, 3), 0.99),), None, None, seen(60.0)),
    ]
    found = spans([operator, summon], [select(39.0, 40.0, 0), select(59.0, 60.0, 1, "棋子")], retreats=retreats)
    run = frames((60.0, Pace.RUN, 1))
    steps = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, found)
    assert CostSource.REFUND in sources_at(steps, 40.5)
    assert CostSource.REFUND not in sources_at(steps, 60.5)
    assert CostSource.DEPLOY in sources_at(steps, 20.2) and CostSource.DEPLOY in sources_at(steps, 25.2)
    assert not steps[next(k for k, s in enumerate(steps) if s.start <= 40.5 < s.end)].natural


def test_cost_at_the_cap_is_not_natural_regen():
    run = frames((120.0, Pace.RUN, 1))
    steps = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, NO_SPANS)
    assert sources_at(steps, 30.0) == {CostSource.REGEN}
    assert sources_at(steps, 110.0) == {CostSource.CAP}
    assert all(s.regen == 0 for s in steps if s.start > 110.0)


def test_opening_a_stage_device_whose_skill_spends_cost_is_a_stage_source():
    """预置的指挥终端放技能消耗费用：点开它（对不到部署）的那一段算关卡机制；本关没有这样的装置时不算。"""
    run = frames((60.0, Pace.RUN, 1))
    terminal = [select(30.0, 31.0, None, "指挥终端")]
    steps = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, spans(selects=terminal, devices={"指挥终端"}))
    assert CostSource.STAGE in sources_at(steps, 31.5)
    plain = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, spans(selects=terminal))
    assert sources_at(plain, 31.5) == {CostSource.REGEN}


def test_paused_steps_have_no_regen():
    run = frames((10.0, Pace.RUN, 1), (5.0, Pace.STOP, 1), (10.0, Pace.RUN, 1))
    steps = gc.cost_steps(readings(run), gc.game_clock(run), OPTIONS, NO_SPANS)
    paused = sources_at(steps, 22.0)
    assert CostSource.REGEN not in paused and not steps[60].natural


# ---- 关卡的部署费用参数 ----


def test_cost_options_come_from_the_level_options():
    level = {"options": {"initialCost": 12, "maxCost": 99, "costIncreaseTime": 1.0}}
    assert cost_options(level, "act56side_ex04") == CostOptions(12, 99, 1.0)


def test_cost_runes_apply_by_difficulty_mask():
    level = {
        "options": {"initialCost": 10, "maxCost": 99, "costIncreaseTime": 1.0},
        "runes": [
            {
                "key": "global_cost_recovery_mul",
                "difficultyMask": "FOUR_STAR",
                "blackboard": [{"key": "scale", "value": 2.0}],
            },
            {"key": "cbuff_max_cost", "difficultyMask": "ALL", "blackboard": [{"key": "max_cost", "value": 20.0}]},
            {"key": "global_initial_cost_add", "difficultyMask": "EASY", "blackboard": [{"key": "value", "value": 20}]},
            {"key": "char_cost_mul", "difficultyMask": "ALL", "blackboard": [{"key": "scale", "value": 3.0}]},
        ],
    }
    assert cost_options(level, "main_15-10") == CostOptions(10, 20, 1.0)
    assert cost_options(level, "main_15-10#f#") == CostOptions(10, 20, 0.5)
    assert cost_options(level, "easy_15-10") == CostOptions(30, 20, 1.0)


def test_cost_rune_with_an_unknown_mask_makes_that_parameter_unknown():
    level = {
        "options": {"initialCost": 10, "maxCost": 99, "costIncreaseTime": 1.0},
        "runes": [
            {
                "key": "global_cost_recovery_mul",
                "difficultyMask": "SIX_STAR",
                "blackboard": [{"key": "scale", "value": 1.5}],
            }
        ],
    }
    assert cost_options(level, "main_15-10") == CostOptions(10, 99, None)
    run = frames((60.0, Pace.RUN, 1))
    unknown = CostOptions(10, 99, None)
    game = gc.game_clock(run)
    assert gc.check_clock(gc.cost_steps(readings(run), game, unknown, NO_SPANS), game, unknown).ratio is None
