"""游戏时钟、费用来源和后期变速：用合成的状态序列和费用读数，只看 gameclock 公开函数的返回值。"""

import itertools
import json
import math
from dataclasses import replace

import pytest
from fake_upstream import LEVEL_FILE, gamedata_files, level_file

from maavideo2copilot.analyze import gameclock as gc
from maavideo2copilot.analyze.admission import AdmissionFrame, Battle, clock, mark_pauses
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
from maavideo2copilot.resources import GAMEDATA, CostOptions, open_resources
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
    return gc.check_clock(
        gc.cost_steps(costs, game, options, spans), game, options, clock_frames[0].time, clock_frames[-1].time
    )


def single(result: gc.ClockCheck) -> bool:
    """只有一个比例：没有分段，也没有测不出的段。"""
    return not result.segments and not result.windows and result.problem is None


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


def marked_clock(rows) -> tuple[list[AdmissionFrame], gc.GameClock]:
    """按 (画面状态, 亮度, 侧视机位读到暂停字样) 排出准入帧，标出暂停以后重建游戏时钟。"""
    seq = [
        AdmissionFrame(k, round(10.0 + k * STEP, 3), screen, kills=1, level=level, paused=paused)
        for k, (screen, level, paused) in enumerate(rows)
    ]
    marked = mark_pauses(seq, Battle(0, len(seq) - 1))
    states = [(f.time, f.screen, True if f.screen == Screen.BATTLE else None) for f in marked]
    return seq, gc.game_clock(gc.clock_frames(states, 1, []))


def test_pause_while_a_panel_is_open_stops_the_clock():
    """点开单位慢放，面板还开着又暂停了（画面中央“暂停中”）：暂停的这段不走，暂停前后照常慢放。"""
    seq, game = marked_clock(
        [(Screen.BATTLE, 100.0, None)] * 20
        + [(Screen.BATTLE_SIDE, None, False)] * 10
        + [(Screen.BATTLE_SIDE, None, True)] * 10
        + [(Screen.BATTLE_SIDE, None, False)] * 5
        + [(Screen.BATTLE, 100.0, None)] * 20
    )
    assert game.at(seq[39].time) == game.at(seq[30].time)
    assert game.at(seq[29].time) - game.at(seq[20].time) == pytest.approx(9 * STEP * gc.SLOW_RATES[1])


def test_unreadable_frames_after_a_pause_carry_the_pause():
    """常规机位暂停变暗以后有 1 秒读不出画面状态、接着仍是暂停：读不出的几帧也不走，到恢复的战斗画面才走。"""
    seq, game = marked_clock(
        [(Screen.BATTLE, 100.0, None)] * 20
        + [(Screen.BATTLE, 50.0, None)] * 5
        + [(Screen.OTHER, None, None)] * 5
        + [(Screen.BATTLE, 50.0, None)] * 5
        + [(Screen.BATTLE, 100.0, None)] * 20
    )
    assert game.at(seq[34].time) == game.at(seq[20].time)
    assert game.at(seq[45].time) - game.at(seq[35].time) == pytest.approx(10 * STEP)


def test_dark_scene_without_the_pause_text_keeps_the_clock_running():
    """暗色地图上一段正常运行的常规机位画面比中位数暗得多，补读过画面中央、没有暂停字样：照常走，不算暂停；
    读到字样的那段才停。"""
    seq, game = marked_clock(
        [(Screen.BATTLE, 100.0, None)] * 20
        + [(Screen.BATTLE, 50.0, False)] * 10
        + [(Screen.BATTLE, 50.0, True)] * 10
        + [(Screen.BATTLE, 100.0, None)] * 10
    )
    assert game.at(seq[29].time) - game.at(seq[20].time) == pytest.approx(9 * STEP)
    assert game.at(seq[39].time) == game.at(seq[31].time)


def test_post_edit_scale_multiplies_the_clock():
    run = frames((10.0, Pace.RUN, 1))
    sped = gc.game_clock(run, gc.ClockCheck(1.5, 100, 100.0))
    assert sped.at(run[-1].time) == pytest.approx(1.5 * gc.game_clock(run).at(run[-1].time))
    assert sped.error(run[-1].time) is None


# ---- 核对与后期变速 ----


def test_regular_speed_toggles_are_not_a_post_edit_speed_change():
    run = frames(
        (40.0, Pace.RUN, 1), (30.0, Pace.RUN, 2), (20.0, Pace.RUN, 1), (30.0, Pace.RUN, 2), (15.0, Pace.RUN, 1)
    )
    result = check(run, readings(run))
    assert result.ratio == pytest.approx(1.0, abs=0.03)
    assert single(result)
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
    assert single(result)


def test_whole_battle_sped_up_in_editing_is_scaled_by_the_measured_ratio():
    run = frames((40.0, Pace.RUN, 1), (60.0, Pace.RUN, 2))
    result = check(run, readings(run, factor=lambda t: 1.5))
    assert result.ratio == pytest.approx(1.5, abs=0.05)
    assert single(result)
    scale = gc.scale_for(result)
    assert scale == pytest.approx(1.5, abs=0.05)
    end = run[-1].time
    assert gc.game_clock(run, result).at(end) == pytest.approx(1.5 * gc.game_clock(run).at(end), rel=0.05)


def test_whole_video_sped_up_beyond_the_reading_slack_is_measured_in_full():
    """游戏内 2 倍速、视频整体 3 倍速：每张扫描帧之间回 1.2 点，按没换算的时钟只该回 0.4 点。回费步不能因此被当成跳涨
    筛掉，比例要量满 3 倍。"""
    run = frames((120.0, Pace.RUN, 2))
    roomy = CostOptions(initial=10, max=9999, interval=1.0)
    costs = [(f.time, 10 + math.floor(6 * k / 5)) for k, f in enumerate(run)]
    result = check(run, costs, options=roomy)
    assert result.ratio == pytest.approx(3.0, abs=0.05)


def test_unexplained_jump_is_kept_as_a_step_but_not_used_for_the_check():
    """没有后期变速时，2 倍速下 0.4 秒的读数间隙里费用多涨了 1 点（10→12 这样）：这一步留在 cost_steps 里，但不拿来
    核对（断开前后的回费区间）。"""
    run = frames((60.0, Pace.RUN, 2))
    costs = readings(run)
    k = next(i for i, (t, _) in enumerate(costs) if t >= 40.0)
    base = costs[k - 1][1]
    gap = [*costs[:k], *((t, c + 1) for t, c in costs[k + 1 :])]
    gap[k] = (gap[k][0], base + 2)
    game = gc.game_clock(run)
    steps = gc.cost_steps(gap, game, OPTIONS, NO_SPANS)
    jump = next(s for s in steps if s.before == base and s.after == base + 2)
    assert jump.natural and not jump.regen_only()
    middle = (jump.start + jump.end) / 2
    assert all(i.time != middle and i.start != middle for i in gc.intervals(steps, game))
    assert check(run, gap).ratio == pytest.approx(1.0, abs=0.02)


def true_time(run, factor) -> float:
    """真实的游戏时间：按画面重建的游戏时钟每一小段乘上那里的后期变速倍数。"""
    game, total = gc.game_clock(run), 0.0
    for a, b in itertools.pairwise(run):
        total += (game.at(b.time) - game.at(a.time)) * factor(b.time)
    return total


def test_ratio_changing_mid_battle_is_scaled_segment_by_segment():
    run = frames((50.0, Pace.RUN, 1), (30.0, Pace.RUN, 2), (40.0, Pace.RUN, 2))

    def factor(t):
        return 1.0 if t < 60.0 else 1.6

    result = check(run, readings(run, factor=factor))
    assert result.problem is None
    first, second = result.segments
    assert first.start == run[0].time and second.end == run[-1].time
    assert first.end == second.start == pytest.approx(60.0, abs=1.0)
    assert (first.ratio, second.ratio) == (pytest.approx(1.0, abs=0.03), pytest.approx(1.6, abs=0.05))
    game = gc.game_clock(run, result)
    assert game.scale is None and [s.scale for s in game.segments] == [1.0, second.ratio]
    for t in (40.0, 100.0, run[-1].time):  # 误差来自本段比例的实测误差，随游戏时间累积
        assert game.at(t) == pytest.approx(true_time([f for f in run if f.time <= t], factor), rel=0.01, abs=0.5)


def test_clock_near_the_switch_is_marked_unsure():
    run = frames((50.0, Pace.RUN, 1), (60.0, Pace.RUN, 2))
    result = check(run, readings(run, factor=lambda t: 1.0 if t < 60.0 else 1.6))
    game = gc.game_clock(run, result)
    (window,) = game.unsure
    assert window.start < 60.0 < window.end and window.end - window.start < 6.0
    assert game.error(60.0) == window.error > 0
    assert game.error(40.0) is None and game.error(100.0) is None


def test_segment_without_enough_natural_regen_is_unsupported_with_a_reason():
    """变速以后费用很快封顶：后一段的比例测不出，要说明是哪一段、为什么。"""
    run = frames((50.0, Pace.RUN, 1), (40.0, Pace.RUN, 1))
    capped = CostOptions(initial=10, max=76, interval=1.0)
    result = check(run, readings(run, factor=lambda t: 1.0 if t < 60.0 else 1.6, options=capped), options=capped)
    assert len(result.segments) == 2
    assert result.problem is not None
    assert "中途变了" in result.problem and "费用封顶" in result.problem
    assert f"{clock(result.segments[1].start)}–{clock(run[-1].time)} 这一段" in result.problem


def test_too_few_natural_regen_intervals_are_not_checked():
    run = frames((8.0, Pace.RUN, 1))
    result = check(run, readings(run, factor=lambda t: 2.0))
    assert result.ratio is None and single(result)
    assert gc.scale_for(result) == 1.0


def test_speed_change_in_the_middle_only_gives_three_segments():
    """只有中间一段变过速（1.0 → 1.2 → 1.0）：一刀切下去两边都混着两种比例，要找出中间那一段，分成三段、两个不确定窗；
    窗的两端都算窗内，紧挨在窗外的扫描帧不算。"""
    run = frames((300.0, Pace.RUN, 1))
    roomy = CostOptions(initial=10, max=9999, interval=1.0)

    def factor(t):
        return 1.2 if 110.0 <= t < 210.0 else 1.0

    result = check(run, readings(run, factor=factor, options=roomy), options=roomy)
    assert result.problem is None
    assert [s.ratio for s in result.segments] == [
        pytest.approx(1.0, abs=0.03),
        pytest.approx(1.2, abs=0.04),
        pytest.approx(1.0, abs=0.03),
    ]
    game = gc.game_clock(run, result)
    # 变速点只能定到一两个回费间隔以内，真正的变速时刻要落在不确定窗里
    assert [w.start < switch < w.end for w, switch in zip(game.unsure, (110.0, 210.0), strict=True)] == [True, True]
    assert game.at(run[-1].time) == pytest.approx(true_time(run, factor), rel=0.01)
    for window in game.unsure:
        assert game.error(window.start) == game.error(window.end) == window.error
        assert game.error(max(f.time for f in run if f.time < window.start)) is None
        assert game.error(min(f.time for f in run if f.time > window.end)) is None


def test_segment_left_with_too_few_intervals_beside_a_middle_change_is_unsupported():
    """切出中间那段以后，相邻某段只剩一两次回费间隔：定不出不确定窗，这一段按测不出比例处理，整局不受支持，不能出错。
    2 倍速，开局 6 秒后有一段 4 秒的快回费，技能给费的时段比它早结束 0.3 秒；之后费用很快封顶，最后一段只剩 1 个间隔。"""
    run = frames((60.0, Pace.RUN, 2))
    game = gc.game_clock(run)
    fast = run[0].time + 6.3
    costs = readings(run, extra=lambda t: min(14, max(0, math.floor((t - fast) * 14 / 4))))
    found = [gc.SourceSpan(10.5, 12.0, CostSource.DEPLOY), gc.SourceSpan(15.6, 20.0, CostSource.SKILL)]
    result = gc.check_clock(gc.cost_steps(costs, game, OPTIONS, found), game, OPTIONS, run[0].time, run[-1].time)
    assert len(result.segments) >= 2 and result.windows == ()
    assert result.problem is not None and "测不出这一段的比例" in result.problem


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


def spans(
    deploys=(), selects=(), skills=(), retreats=(), departures=(), unread=(), devices=frozenset(), end=200.0, game=None
):
    game = game or gc.game_clock(frames((end, Pace.RUN, 1), start=0.0))
    return gc.source_spans(deploys, selects, skills, retreats, departures, unread, devices, end, game)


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
    assert check(run, costs, options=roomy).segments  # 不排除就会误判
    elysium = deploy(15.0, "极境", [SkillInfo(1, SkillTrigger.MANUAL, gives_cost=True)])
    skill = SkillEvent(0, SkillTrigger.MANUAL, 40.0, 48.0, released, True, 0)
    # 技能放完，就绪标记再出现以前都算技能给费
    again = SkillEvent(0, SkillTrigger.MANUAL, 100.0, None, None, True)
    found = spans([elysium], [select(48.0, released, 0, "极境")], [skill, again])
    steps = gc.cost_steps(costs, game, roomy, found)
    assert CostSource.SKILL in sources_at(steps, 90.0) and sources_at(steps, 105.0) == {CostSource.REGEN}
    result = gc.check_clock(steps, game, roomy, run[0].time, run[-1].time)
    assert single(result) and result.ratio == pytest.approx(1.0, abs=0.03)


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


# 桃金娘一技能：8 秒里逐渐回复 14 点费用
SUPPORT = SkillInfo(1, SkillTrigger.MANUAL, gives_cost=True, duration=(8.0, 8.0))


def support_costs(run, released: float) -> list[tuple[float, int]]:
    """released 起放了桃金娘一技能时每一帧读到的费用（1 倍速）。"""
    return readings(run, extra=lambda t: min(14, max(0, math.floor((t - released) * 14 / 8))))


def test_select_that_may_have_released_a_cost_skill_unrecognized_is_left_out_of_the_check():
    """点开桃金娘放了一技能，技能识别没把这次点选认成释放，也没有没放的直接证据：从点开到技能最长的持续时间结束算
    给费技能状态不明。不排除的话，回费变快的那一段会被当成中途变速，而且测不出比例，整局不受支持。"""
    run = frames((80.0, Pace.RUN, 1))
    game = gc.game_clock(run)
    released = 30.0
    costs = support_costs(run, released)
    assert check(run, costs).problem is not None  # 不排除就会误判
    found = spans([deploy(11.0, skills=[SUPPORT])], [select(released - 0.4, released, 0)], game=game)
    steps = gc.cost_steps(costs, game, OPTIONS, found)
    assert CostSource.UNSURE_SKILL in sources_at(steps, 37.0)
    assert sources_at(steps, 39.0) == {CostSource.REGEN}
    result = gc.check_clock(steps, game, OPTIONS, run[0].time, run[-1].time)
    assert single(result) and result.ratio == pytest.approx(1.0, abs=0.03)


def test_select_with_direct_evidence_of_no_release_is_not_an_unsure_cost_skill():
    """点开带给费技能的单位，有没放的直接证据时不算给费技能状态不明：技能按钮显示 STOP（技能正在持续）、面板开得够久
    却没读到 READY（没就绪）、就绪标记从点开以前一直亮到面板关上以后；撤退的点选、已经认成释放的点选也不算。不给费的
    技能不算。"""
    myrtle = deploy(11.0, skills=[SUPPORT])
    short = select(29.6, 30.0, 0)
    assert any(s.source == CostSource.UNSURE_SKILL for s in spans([myrtle], [short]))
    stopped = UnitSelect(29.6, 30.0, 0, short.name, (), None, short.evidence, stop=True)
    looked = select(29.0, 30.0, 0)
    lit = SkillEvent(0, SkillTrigger.MANUAL, 25.0, 40.0, None, True)
    retreat = Retreat(30.0, 0, 0, (Candidate((3, 3), 0.99),), 6, 6, seen(30.0))
    released = SkillEvent(0, SkillTrigger.MANUAL, 25.0, 30.2, 30.0, True, 0)
    quiet = deploy(11.0, skills=[SkillInfo(1, SkillTrigger.MANUAL, duration=(8.0, 8.0))])
    cases = [
        spans([myrtle], [stopped]),
        spans([myrtle], [looked]),
        spans([myrtle], [short], [lit]),
        spans([myrtle], [short], retreats=[retreat]),
        spans([myrtle], [short], [released]),
        spans([quiet], [short]),
    ]
    for found in cases:
        assert all(s.source != CostSource.UNSURE_SKILL for s in found)
    # 面板开得够久、读到了 READY：就绪了，可能放了
    ready = UnitSelect(29.0, 30.0, 0, short.name, (), None, short.evidence, ready=29.0)
    assert any(s.source == CostSource.UNSURE_SKILL for s in spans([myrtle], [ready]))


def unsure_spans(found: list[gc.SourceSpan]) -> list[tuple[float, float]]:
    return [(s.start, s.end) for s in found if s.source == CostSource.UNSURE_SKILL]


def test_unsure_cost_skill_lasts_its_duration_on_the_game_clock():
    """给费技能状态不明的时段按游戏时钟走满技能的持续时间：点开后的慢放、暂停不算，2 倍速下视频时间减半。"""
    run = frames((20.0, Pace.RUN, 2), (2.0, Pace.SLOW, 2), (1.0, Pace.STOP, 2), (20.0, Pace.RUN, 2))
    found = spans([deploy(11.0, skills=[SUPPORT])], [select(29.6, 30.0, 0)], game=gc.game_clock(run))
    # 30–32 慢放走 0.4 游戏秒，32–33 暂停，余下 7.6 游戏秒在 2 倍速下是 3.8 秒视频
    ((start, end),) = unsure_spans(found)
    assert start == 29.6 and end == pytest.approx(36.8, abs=0.21)


def test_unsure_cost_skill_without_a_known_duration_lasts_until_the_next_ready():
    """技能的持续时间说不准（按弹药、可随时关闭）：排到这名单位下一次就绪。"""
    vague = deploy(11.0, skills=[SkillInfo(1, SkillTrigger.MANUAL, gives_cost=True)])
    again = SkillEvent(0, SkillTrigger.MANUAL, 50.0, None, None, True)
    assert unsure_spans(spans([vague], [select(29.6, 30.0, 0)], [again])) == [(29.6, 50.0)]


def test_unsure_cost_skill_ends_when_the_unit_leaves():
    gone = Departure(0, 33.0, LeaveReason.DEFEATED, seen(33.0))
    found = spans([deploy(11.0, skills=[SUPPORT])], [select(29.6, 30.0, 0)], departures=[gone])
    assert unsure_spans(found) == [(29.6, 33.0)]


def test_ready_marker_counts_as_no_release_only_if_lit_across_the_whole_select():
    """就绪标记只有从点开以前一直亮到面板关上以后，才算没放的直接证据：点开以后才亮起、或者面板关上以前就灭了的都不算。"""
    myrtle, short = deploy(11.0, skills=[SUPPORT]), select(29.6, 30.0, 0)
    late = SkillEvent(0, SkillTrigger.MANUAL, 29.8, 40.0, None, True)
    gone = SkillEvent(0, SkillTrigger.MANUAL, 25.0, 29.9, None, True)
    lit = SkillEvent(0, SkillTrigger.MANUAL, 25.0, None, None, True)
    assert unsure_spans(spans([myrtle], [short], [late]))
    assert unsure_spans(spans([myrtle], [short], [gone]))
    assert not unsure_spans(spans([myrtle], [short], [lit]))


def test_only_cost_skills_among_the_skill_candidates_count():
    """几技能的候选里只有不给费的技能（带的是二技能，给费的是一技能）：不算给费技能状态不明。"""
    second = SkillInfo(2, SkillTrigger.MANUAL, duration=(10.0, 10.0))
    carried = replace(deploy(11.0, skills=[SUPPORT, second]), skill=(Candidate(2, 0.99),))
    assert not unsure_spans(spans([carried], [select(29.6, 30.0, 0)]))


def test_real_speed_change_without_a_cost_skill_on_the_field_is_still_split():
    """真的中途变速，场上点开的单位不带给费技能：照常分段，分界和各段比例都和不看点选时一样。"""
    run = frames((50.0, Pace.RUN, 1), (30.0, Pace.RUN, 2), (40.0, Pace.RUN, 2))
    game = gc.game_clock(run)
    costs = readings(run, factor=lambda t: 1.0 if t < 60.0 else 1.6)
    quiet = deploy(15.0, "能天使", [SkillInfo(2, SkillTrigger.MANUAL, duration=(15.0, 15.0))])
    found = spans([quiet], [select(59.6, 60.0, 0, "能天使")], game=game, end=run[-1].time)
    result = gc.check_clock(gc.cost_steps(costs, game, OPTIONS, found), game, OPTIONS, run[0].time, run[-1].time)
    plain = gc.check_clock(
        gc.cost_steps(costs, game, OPTIONS, spans([quiet], game=game, end=run[-1].time)),
        game,
        OPTIONS,
        run[0].time,
        run[-1].time,
    )
    assert result.problem is None and len(result.segments) == 2
    assert result.segments == plain.segments and result.windows == plain.windows


def test_cost_skill_release_with_direct_evidence_keeps_the_skill_source():
    """给费技能有直接证据放了（点开以后就绪标记消失）：照旧从释放前 1 秒算技能给费，到这名单位下一次就绪；不另算给费
    技能状态不明，核对的结果不变。"""
    run = frames((80.0, Pace.RUN, 1))
    game = gc.game_clock(run)
    released = 30.0
    myrtle = deploy(11.0, skills=[SUPPORT])
    events = [
        SkillEvent(0, SkillTrigger.MANUAL, 25.0, 30.2, released, True, 0),
        SkillEvent(0, SkillTrigger.MANUAL, 60.0, None, None, True),
    ]
    found = spans([myrtle], [select(released - 0.4, released, 0)], events, game=game, end=run[-1].time)
    assert [s for s in found if s.source != CostSource.DEPLOY] == [
        gc.SourceSpan(released - 1.0, 60.0, CostSource.SKILL)
    ]
    steps = gc.cost_steps(support_costs(run, released), game, OPTIONS, found)
    result = gc.check_clock(steps, game, OPTIONS, run[0].time, run[-1].time)
    assert single(result) and result.ratio == pytest.approx(1.0, abs=0.03)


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


def test_unmatched_select_of_an_unrelated_operator_is_not_a_stage_source():
    """本关有提到费用的装置（指挥终端）：对不到部署的点选，面板读出的是别的干员，不算关卡机制；读出的是这个装置、或者
    什么名字都没读出时算。"""
    devices = frozenset({"指挥终端"})
    unrelated = UnitSelect(30.0, 31.0, None, (Candidate("桃金娘", 0.99),), (), None, seen(30.0))
    assert all(s.source != CostSource.STAGE for s in spans(selects=[unrelated], devices=devices))
    for name in ((Candidate("指挥终端", 0.99),), ()):
        device = UnitSelect(30.0, 31.0, None, name, (), None, seen(30.0))
        assert any(s.source == CostSource.STAGE for s in spans(selects=[device], devices=devices))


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
    steps = gc.cost_steps(readings(run), game, unknown, NO_SPANS)
    assert gc.check_clock(steps, game, unknown, run[0].time, run[-1].time).ratio is None


def test_cost_options_follow_the_difficulty_played(fake):
    """普通和突袭共用一个单关文件，FOUR_STAR 的 rune 把回费速度乘 2：哪条关卡记录在前都一样，突袭取 0.5 秒回 1 点、
    普通取 1 秒；说不准打的是哪种（兼容）时回费速度说不准。"""
    files = gamedata_files("v1")
    level = level_file()
    level["runes"] = [
        {"key": "global_cost_recovery_mul", "difficultyMask": "FOUR_STAR", "blackboard": [{"key": "scale", "value": 2}]}
    ]
    files[LEVEL_FILE] = json.dumps(level).encode()
    res = open_resources(fake.publish_both("v1")[0], fake.publish(GAMEDATA, files))
    for stage_id in ("act56side_ex04", "act56side_ex04#f#"):
        stage = res.stage_level(res.find_stages(stage_id)[0])
        assert (stage.cost(True).interval, stage.cost(False).interval, stage.cost(None).interval) == (0.5, 1.0, None)
    raid = res.stage_level(res.find_stages("act56side_ex04")[0]).cost(True)
    run = frames((60.0, Pace.RUN, 1))
    assert check(run, readings(run, options=raid), options=raid).ratio == pytest.approx(1.0, abs=0.03)
