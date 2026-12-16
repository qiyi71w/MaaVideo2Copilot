"""跳剪的弱依据：用合成的事件、费用读数和图像测试连杀的解释和费用跳涨（analyze/jumpcut.py）。"""

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from maavideo2copilot.analyze import gameclock as gc
from maavideo2copilot.analyze.admission import AdmissionFrame, admit
from maavideo2copilot.analyze.gameclock import ClockFrame, Pace
from maavideo2copilot.analyze.jumpcut import at_change, cost_jumps, explain_kill_jump, tile_changes
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.analyze.video import UnsupportedVideo
from maavideo2copilot.observation import (
    Candidate,
    Departure,
    DeployEvent,
    Direction,
    Evidence,
    LeaveReason,
    Retreat,
    SkillEvent,
    SkillTrigger,
    UnitKind,
    UnitSelect,
    UnsureSpan,
)
from maavideo2copilot.resources import CostOptions

STEP = 0.2  # 扫描帧的间隔（5 fps）
OPTIONS = CostOptions(initial=10, max=99, interval=1.0)


def seen(t: float) -> tuple[Evidence, ...]:
    return (Evidence(f"{t}.jpg", "画面", t),)


def run(seconds: float, speed: int = 1, start: float = 10.0) -> list[ClockFrame]:
    return [ClockFrame(round(start + k * STEP, 3), Pace.RUN, speed) for k in range(round(seconds / STEP))]


# ---- 连杀的解释 ----

# 2 倍速的对局，38.8–39.0 秒之间画面突变、击杀数一下子多了好几个
GAME = gc.game_clock(run(60.0, speed=2))
JUMP = (38.8, 39.0)


def release(t: float | None, trigger=SkillTrigger.MANUAL) -> SkillEvent:
    return SkillEvent(0, trigger, None if t is None else t - 2.0, None, t, False)


def left(t: float, d: int = 1) -> Departure:
    return Departure(d, t, LeaveReason.CONSUMED, seen(t))


def explain(skills=(), departures=(), damaging=(1,), at=(1,)) -> str | None:
    return explain_kill_jump(*JUMP, GAME, skills, departures, lambda d: d in damaging, lambda d: d in at)


def test_kill_jump_right_after_a_skill_release_is_explained():
    # 大范围技能：37.8 秒放的技能，一个游戏秒以后一下子打倒好几个敌人（110582 的维什戴尔）
    assert "37.8" in explain([release(37.8)])
    # 释放时刻取面板消失，可能比伤害打出来略晚
    assert explain([release(39.4)]) is not None


@pytest.mark.parametrize(
    "skill",
    [release(36.2), release(39.6), release(None, SkillTrigger.AUTO), release(None)],
    ids=["released-over-5-game-seconds-before", "released-well-after", "auto-trigger", "ready-but-not-released"],
)
def test_kill_jump_without_a_skill_release_close_before_it_is_not_explained(skill):
    assert explain([skill]) is None


def test_kill_jump_where_a_unit_that_damages_on_leaving_left_is_explained():
    # 棋子被敌人踩到后爆炸：它在画面变化最大的地方，突变以后下一次看格子时已经不在
    assert explain(departures=[left(40.0)]) is not None


@pytest.mark.parametrize(
    "departures, damaging, at",
    [
        ([left(40.0)], (), (1,)),  # 离场的单位离场时不会造成伤害（例如被击倒的干员）
        ([left(40.0)], (1,), ()),  # 离场的单位不在画面变化最大的地方：附近一次不相干的离场
        ([left(41.0)], (1,), (1,)),  # 离场得太晚
        ([left(38.0)], (1,), (1,)),  # 突变以前就不在了
    ],
    ids=["no-damage-on-leaving", "elsewhere", "too-late", "before-the-jump"],
)
def test_kill_jump_with_only_an_unrelated_departure_nearby_is_not_explained(departures, damaging, at):
    assert explain(departures=departures, damaging=damaging, at=at) is None


# 6 列 4 行的格子，格心相隔 100 像素
NORMAL = {(c, r): (240.0 + 100 * c, 200.0 + 100 * r) for c in range(6) for r in range(4)}


def flash(tile: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """突变前后的画面：before 是暗的战场，after 在 tile 上方炸开一团白光，别处有些零星的变化。"""
    rng = np.random.default_rng(7)
    before = rng.integers(40, 60, (720, 1280, 3), dtype=np.uint8)
    after = before.copy()
    x, y = NORMAL[tile]
    cv2.circle(after, (round(x), round(y) - 40), 70, (255, 255, 255), -1)
    after[600:640, 100:300] = 90
    return before, after


def test_unit_at_the_flash_or_next_to_it_is_at_the_change():
    changes = tile_changes(*flash((3, 2)), NORMAL)
    assert at_change(changes, (3, 2)) and at_change(changes, (4, 1))
    assert not at_change(changes, (0, 0)) and not at_change(changes, (5, 2))
    assert not at_change({}, (3, 2))


# ---- 费用跳涨 ----


def readings(frames, extra=lambda t: 0, options=OPTIONS) -> list[tuple[float, int]]:
    """每一帧读到的费用：按回费速度回费，extra(t) 是到 t 为止多出来的费用。"""
    game = gc.game_clock(frames)
    return [
        (f.time, min(options.max, options.initial + math.floor(game.at(f.time) / options.interval) + extra(f.time)))
        for f in frames
    ]


def deploy(t: float, name: str, kind=UnitKind.OPERATOR) -> DeployEvent:
    return DeployEvent(
        video_time=t,
        name=(Candidate(name, 0.99),),
        skill=(Candidate(1, 0.99),),
        elite=(),
        location=(Candidate((3, 3), 0.99),),
        direction=(Candidate(Direction.RIGHT, 0.99),),
        evidence=seen(t),
        kind=(Candidate(kind, 1.0),),
    )


def select(start: float, end: float, d: int | None, name: str) -> UnitSelect:
    return UnitSelect(start, end, d, (Candidate(name, 0.99),), (), None, seen(start))


FRAMES = run(40.0)
JUMPED = readings(FRAMES, extra=lambda t: 5 if t >= 30.5 else 0)  # 30.6 秒那一帧费用一下子多了 5 点


def jumps(
    costs=JUMPED, deploys=(), selects=(), skills=(), retreats=(), devices=frozenset(), options=OPTIONS, game=None
):
    game = game or gc.game_clock(FRAMES)
    spans = gc.source_spans(deploys, selects, skills, retreats, (), (), devices, 50.0, game)
    return cost_jumps(gc.cost_steps(costs, game, options, spans), game)


def test_cost_jump_nothing_explains_is_a_possible_cut():
    (step,) = jumps()
    assert (step.start, step.end, step.after - step.before) == (30.4, 30.6, 5)
    # 只有自然回费时没有跳涨
    assert jumps(readings(FRAMES)) == []


def test_cost_jump_from_a_skill_that_gives_cost_is_explained():
    # 先锋放回费技能：点开、点技能按钮以后费用随即跳升
    vanguard = deploy(15.0, "桃金娘")
    skill = SkillEvent(0, SkillTrigger.MANUAL, 25.0, 29.9, 29.9, True, 0)
    assert jumps(deploys=[vanguard], selects=[select(29.0, 29.9, 0, "桃金娘")], skills=[skill]) == []
    # 同一个技能不给费用时解释不了
    quiet = SkillEvent(0, SkillTrigger.MANUAL, 25.0, 29.9, 29.9, False, 0)
    assert len(jumps(deploys=[vanguard], selects=[select(29.0, 29.9, 0, "桃金娘")], skills=[quiet])) == 1


def test_cost_jump_from_a_retreat_refund_is_explained():
    operator = deploy(15.0, "桃金娘")
    retreat = Retreat(29.9, 0, 0, (Candidate((3, 3), 0.99),), 5, 5, seen(29.9))
    assert jumps(deploys=[operator], selects=[select(29.0, 29.9, 0, "桃金娘")], retreats=[retreat]) == []


def test_cost_jump_from_a_stage_mechanism_is_explained():
    # 点开技能会改变费用的关卡装置（预先摆在地图上，对不到部署）
    terminal = select(29.0, 29.6, None, "指挥终端")
    assert jumps(selects=[terminal], devices=frozenset({"指挥终端"})) == []


def test_cost_rise_that_regen_explains_over_unreadable_frames_is_not_a_jump():
    # 3 秒读不出费用（技能特效挡住），这期间回了 3 点
    gap = [(t, c) for t, c in readings(FRAMES) if not 27.0 < t < 30.0]
    assert jumps(gap) == []


def test_cost_jump_into_the_cap_is_not_judged():
    capped = CostOptions(initial=10, max=34, interval=1.0)
    costs = readings(FRAMES, extra=lambda t: 5 if t >= 30.5 else 0, options=capped)
    assert costs[-1][1] == 34
    assert jumps(costs, options=capped) == []


def test_cost_misread_in_the_opening_fade_in_is_not_a_jump():
    # 第一个战斗帧还在淡入，费用 10 读成了 1
    costs = readings(FRAMES)
    misread = [(costs[0][0], 1), *costs[1:]]
    assert jumps(misread) == []
    # 对局开始半秒以后的同样跳涨照常算
    later = [(t, 1 if k == 5 else c) for k, (t, c) in enumerate(costs)]
    assert [(s.start, s.before, s.after) for s in jumps(later)] == [(11.0, 1, 11)]


def test_cost_jump_where_the_clock_is_unsure_is_not_judged():
    # 后期变速分界附近说不准变速的确切时刻：那一段的游戏时钟不可靠，应有的回费也算不准
    plain = gc.game_clock(FRAMES)
    unsure = replace(plain, unsure=(UnsureSpan(28.0, 32.0, 2.0),))
    assert jumps(game=unsure) == []
    assert len(jumps(game=replace(plain, unsure=(UnsureSpan(32.0, 36.0, 2.0),)))) == 1


def battle_frames(change_at_jump: float) -> list[AdmissionFrame]:
    """开场转场 10 帧、战斗 60 帧、结算 5 帧，每 0.2 秒一帧；战斗画面第 40 帧（8.0 秒）起费用从 10 变成 15，这一帧的
    整体差异分数是 change_at_jump，其余是正常战斗画面的水平。"""
    seq = []
    for k in range(75):
        t = round(k * 0.2, 3)
        if k < 10:
            seq.append(AdmissionFrame(k * 6, t, Screen.TRANSITION, title="DS-EX-4"))
        elif k < 70:
            change = change_at_jump if k == 40 else (1.5, 2.5, 3.0, 2.0, 1.0)[k % 5]
            cost = 15 if k >= 40 else 10
            seq.append(AdmissionFrame(k * 6, t, Screen.BATTLE, kills=0, cost=cost, change=change, level=100.0))
        else:
            seq.append(AdmissionFrame(k * 6, t, Screen.SETTLEMENT))
    return seq


def test_cost_jump_with_a_sudden_change_is_still_rejected():
    """强依据不变：画面整体突变时费用一下子多了 2 点以上，准入拒收；没有整体突变的同样跳涨不拒收，由费用的弱依据标出。"""
    with pytest.raises(UnsupportedVideo, match="费用从 10 变成 15"):
        admit(battle_frames(12.0), lambda k: 0)
    seq = battle_frames(2.0)
    battle = admit(seq, lambda k: 0)
    assert battle.cuts == ()
    inside = seq[battle.first : battle.end]
    costs = [(f.time, f.cost) for f in inside]
    clock = gc.game_clock([ClockFrame(f.time, Pace.RUN, 1) for f in inside])
    (step,) = cost_jumps(gc.cost_steps(costs, clock, OPTIONS, []), clock)
    assert (step.start, step.before, step.after) == (7.8, 10, 15)
