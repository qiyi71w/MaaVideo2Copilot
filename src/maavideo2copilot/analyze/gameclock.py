"""游戏时钟、费用来源和后期变速。判定只看逐帧的状态序列、费用读数和已经识别出的事件，不碰视频，可以用合成序列测试。

- 游戏时钟（见 game_clock）：对局开始（第一个战斗帧）以来经过的游戏秒数，按扫描帧的状态和视频时间重建。每一帧的状态
  （ClockFrame）是推进方式和倍速：常规机位按倍速推进；侧视机位（拖卡、点开场上单位，包括子弹时间）是慢放；暂停的画面
  （常规机位变暗、侧视机位读到“暂停中”字样，见 admission.mark_pauses），以及开局倍速按钮可点以前（开场标题还在、对局
  还没开始走）不走。读不出画面状态的帧（读数失败、技能特效挡住 HUD）沿用前一帧的推进方式，暂停以后读不出的也不走。
  各状态下游戏时钟相对视频时间的比例（RUN_RATES、SLOW_RATES）在样本上用自然回费实测。
- 费用来源（见 CostSource、source_spans、cost_steps）：相邻两次费用读数之间，哪些来源可能改变了费用。自然回费按关卡的
  回费速度（单关文件 options 的 costIncreaseTime，见 resources.CostOptions）和游戏时钟算；其余来源按已经识别出的事件
  划出时间段：部署、会直接给费用的技能（自动触发的整段在场时间都算）、点开过带给费技能的单位却认不出放没放（给费技能
  状态不明）、干员撤退的返还、点开技能或天赋提到费用的关卡装置（关卡机制）。费用到了上限时自然回费停住。只有自然回费
  的一步（CostStep.natural）才拿来核对游戏时钟；查不到来源的费用变化（例如读到费用跳涨、却没有任何来源）不参加核对，
  交给跳剪的弱依据判断。
- 核对与后期变速（见 check_clock）：在只有自然回费、读数也接得上的一段段区间里，找出每次回费（费用加 1）的时刻，量
  相邻两次回费之间按画面状态重建的游戏秒数。回费推出的游戏秒数和重建的游戏秒数之比（ratio）离 1 足够远时，认为视频
  剪辑时变过速，游戏时钟按这个比例换算。比例在对局中途变了（某一时刻前后两段各自的比例相差超过 _CHANGE）时分段：
  每段用本段的自然回费实测自己的比例、按它换算；分界附近说不准变速的确切时刻，那一段的游戏时钟标为不确定
  （GameClock.unsure）。某一段的回费区间不够、测不出比例时，按不受支持的视频处理。游戏内正常的 1 倍速、2 倍速切换已经
  按画面状态算进游戏时钟，不算后期变速。
"""

import bisect
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from maavideo2copilot.analyze.admission import clock
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.analyze.skills import READY_LOOK
from maavideo2copilot.observation import (
    ClockSegment,
    Departure,
    DeployEvent,
    GameClock,
    Retreat,
    SkillEvent,
    SkillInfo,
    SkillTrigger,
    UnitKind,
    UnitSelect,
    UnsureSpan,
)
from maavideo2copilot.resources import CostOptions


class Pace(StrEnum):
    """游戏时钟的推进方式。"""

    RUN = "run"  # 常规机位：按倍速推进
    SLOW = "slow"  # 慢放：拖卡、点开场上单位（侧视机位）
    STOP = "stop"  # 不走：暂停，或者开局倍速按钮可点以前


@dataclass(frozen=True)
class ClockFrame:
    """游戏时钟的输入：一张扫描帧的视频时间、推进方式和当时的倍速（1 或 2）。"""

    time: float
    pace: Pace
    speed: int


# 各状态下游戏时钟相对视频时间的比例，在样本上按自然回费实测（工单记录）：常规机位 1 倍速、2 倍速分别是 1、2（整局
# 量出的比例在 0.98–1.02 之间）。慢放（拖卡、点开场上单位）只在 2 倍速下量到，0.1–0.2 一样吻合，取 MAA 写的子弹时间
# 约 1/5 速；1 倍速下的慢放没有可量的区间，沿用同一个值。
RUN_RATES = {1: 1.0, 2: 2.0}
SLOW_RATES = {1: 0.2, 2: 0.2}

_STEP_GAP = 1.0  # 相邻两次费用读数相隔超过它（秒）就不算接得上，不拿来核对
_DEPLOY_BEFORE, _DEPLOY_AFTER = 0.5, 1.0  # 部署时刻（费用骤降的那一帧）前后这么久算部署花费（费用递减动画、读数滞后）
_REFUND_AFTER = 1.0  # 撤退（点选面板最后出现）以后这么久算返还，同 leave._REFUND_WITHIN
_SKILL_BEFORE = 1.0  # 给费技能释放以前这么久就算（释放时刻取面板消失，费用可能在面板消失前就跳升）
_STAGE_AFTER = 1.0  # 点开技能或天赋提到费用的关卡装置，面板消失以后这么久算关卡机制
_MIN_INCREMENTS = 20  # 测一段的比例至少要这么多次相邻回费的间隔，不够就测不出
# 比例中途变了：某一时刻前后两段各有至少 _DETECT_INCREMENTS 次相邻回费的间隔、_DETECT_SECONDS 游戏秒，比例之比偏离 1
# 超过 _CHANGE。校准集上（两边各至少 10 个间隔、8 秒）前后两段的比例之比最多偏离 1 约 7.4%，取约两倍的余量。
_DETECT_INCREMENTS = 10
_DETECT_SECONDS = 8.0
_CHANGE = 0.15
# 分界附近说不准变速的确切时刻：变速发生在分界两边紧挨着的回费间隔里（分界只能落在回费之间），按比例找分界还可能
# 偏一两个间隔。分界前后各 _EDGE + 1 个回费间隔覆盖的视频时间里，游戏时钟标为不确定。按间隔数而不是秒数算，
# 回费速度和倍速不同时也一样
_EDGE = 2
# 一段的比例偏离 1 不超过它时，看作这一段没有后期变速：校准集上整局的比例最多偏离 1 约 2%
_SCALE_TOLERANCE = 0.05


def rate(frame: ClockFrame) -> float:
    """这一帧的状态下游戏时钟相对视频时间的比例。"""
    if frame.pace == Pace.STOP:
        return 0.0
    return (RUN_RATES if frame.pace == Pace.RUN else SLOW_RATES)[frame.speed]


def clock_frames(
    states: Sequence[tuple[float, Screen, bool | None]], initial_speed: int, toggles: Sequence[float]
) -> list[ClockFrame]:
    """对局里各扫描帧的游戏时钟状态。states 是 (视频时间, 画面状态, 倍速按钮可点) 序列，画面状态里的暂停（常规机位和
    侧视机位的都算）应已标出（admission.mark_pauses），倍速按钮读不出时为 None；initial_speed 是开局倍速，toggles 是
    各次倍速切换的视频时间。第一次读到倍速按钮可点以前算开局、不走；一直没读到按钮可点时不这样算。读不出画面状态的帧
    沿用前一帧的推进方式，暂停以后读不出的也算不走，直到读到下一个战斗画面。"""
    started = not any(active for _, _, active in states)
    pace, frames = Pace.RUN, []
    for time, screen, active in states:
        started = started or bool(active)
        if not started or screen == Screen.PAUSE:
            pace = Pace.STOP
        elif screen == Screen.BATTLE:
            pace = Pace.RUN
        elif screen == Screen.BATTLE_SIDE:
            pace = Pace.SLOW
        flips = sum(1 for t in toggles if t <= time)
        frames.append(ClockFrame(time, pace, initial_speed if flips % 2 == 0 else 3 - initial_speed))
    return frames


def game_clock(frames: Sequence[ClockFrame], check: "ClockCheck | None" = None) -> GameClock:
    """按状态序列重建的游戏时钟；给了核对结果 check（见 check_clock）时按后期变速换算：只有一个比例时整局按 scale_for，
    分段时每段按自己的比例（偏离 1 不超过 _SCALE_TOLERANCE 的按 1），各分界附近标为不确定，并给出那里游戏时钟可能差的
    秒数：变速时刻在不确定的一段里任何地方，换算出的游戏时钟最多差这么多。"""
    times = tuple(f.time for f in frames)
    base = tuple(rate(f) for f in frames)
    if check is None:
        return GameClock(times, base)
    if not check.segments:
        scale = scale_for(check)
        return GameClock(times, tuple(r * scale for r in base), scale, check.ratio, check.increments, check.seconds)
    scales = [_snapped(s.ratio) for s in check.segments]
    rates = tuple(r * scales[_segment_of(check.segments, t)] for t, r in zip(times, base, strict=True))
    raw = GameClock(times, base)
    unsure = []
    for k, (start, end) in enumerate(check.windows):
        switch = check.segments[k + 1].start
        spread = max(raw.at(switch) - raw.at(start), raw.at(end) - raw.at(switch))
        unsure.append(UnsureSpan(start, end, round(abs(scales[k + 1] - scales[k]) * spread, 1)))
    segments = tuple(
        ClockSegment(s.start, s.end, scale, s.ratio, s.increments, s.seconds)
        for s, scale in zip(check.segments, scales, strict=True)
    )
    return GameClock(times, rates, None, check.ratio, check.increments, check.seconds, segments, tuple(unsure))


def _snapped(ratio: float) -> float:
    return 1.0 if abs(ratio - 1) <= _SCALE_TOLERANCE else ratio


def _segment_of(segments: Sequence["RatioSegment"], t: float) -> int:
    return max(0, sum(1 for s in segments[1:] if s.start <= t))


class CostSource(StrEnum):
    """改变部署费用的来源。"""

    REGEN = "regen"  # 自然回费
    CAP = "cap"  # 费用封顶：到了上限，自然回费停住
    DEPLOY = "deploy"  # 部署花费（也包括部署时返还费用的单位）
    SKILL = "skill"  # 技能直接给的费用，包括自动触发的技能
    REFUND = "refund"  # 干员撤退返还
    STAGE = "stage"  # 关卡机制：点开技能或天赋提到费用的关卡装置
    # 给费技能状态不明：点开过带着手动给费技能的单位，认不出这次放没放技能，也没有没放的直接证据
    UNSURE_SKILL = "unsure_skill"


@dataclass(frozen=True)
class SourceSpan:
    """来源 source 可能改变费用的一段视频时间。"""

    start: float
    end: float
    source: CostSource


@dataclass(frozen=True)
class CostStep:
    """相邻两次费用读数之间的一步：视频时间 start、end，读数 before、after（带符号）。

    regen 是按游戏时钟和关卡回费速度这一步应有的自然回费（点，可以是小数）；关卡的回费速度说不准、或者到了上限时为 0。
    sources 是这一步里可能改变费用的来源：时钟在走、没到上限时有 REGEN；到了上限（读数之一不低于上限）时有 CAP；其余
    按 source_spans 划出的时间段和这一步有重叠时加上。"""

    start: float
    end: float
    before: int
    after: int
    regen: float
    sources: frozenset[CostSource]

    @property
    def natural(self) -> bool:
        """费用只可能来自自然回费：可以拿来核对游戏时钟。"""
        return self.sources == {CostSource.REGEN}

    def regen_only(self, ratio: float | None = 1.0) -> bool:
        """只有自然回费、读数也接得上：两次读数相隔不久，费用没有变少，也没有多出自然回费解释不了的量。ratio 是回费
        推出的游戏时间和重建的游戏时间之比（见 check_clock），这一步按它换算后应有 regen * ratio 点回费，最多多涨 1 点
        （回费的时刻落在两次读数之间）；为 None 时还不知道比例，只要费用没变少。"""
        rise = self.after - self.before
        if not self.natural or self.end - self.start > _STEP_GAP or rise < 0:
            return False
        return ratio is None or rise <= self.regen * ratio + 1


def source_spans(
    deployments: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    skill_events: Sequence[SkillEvent],
    retreats: Sequence[Retreat],
    departures: Sequence[Departure],
    skill_unread: Sequence[int],
    cost_devices: frozenset[str],
    end: float,
    game: GameClock,
) -> list[SourceSpan]:
    """自然回费以外的费用来源各自可能起作用的时间段（视频时间），end 是对局结束的视频时间，game 是按画面状态重建的
    游戏时钟（技能持续的游戏秒数按它换成视频时间）：

    - 部署：部署时刻前 _DEPLOY_BEFORE 秒到后 _DEPLOY_AFTER 秒。
    - 技能（只看会直接给费用、或者给不给说不准的技能）：自动触发的读不出释放时刻，从部署到这名单位撤退、离场或对局
      结束都算；手动技能从释放前 _SKILL_BEFORE 秒到这名单位下一次就绪（持续给费的技能放完才会再就绪）、离场或对局结束；
      就绪标记消失、没看到释放的（看不出放没放）从标记消失算起；就绪标记大半时间读不到的部署，带着手动给费技能时整段
      在场时间都算。
    - 给费技能状态不明（见 _unsure_cost_skill）：点开过带着手动给费技能的单位，技能识别没把这次点选认成释放、也没认成
      拿不准的释放，又没有没放的直接证据，就可能放了而没认出来。从点开到技能可能的最长持续时间（游戏数据）结束；持续
      时间说不准时到这名单位下一次就绪；都不晚于这名单位离场或对局结束。
    - 撤退返还：撤下的可能是干员的撤退，从点开到面板消失以后 _REFUND_AFTER 秒。召唤物和关卡装置撤退不返还。
    - 关卡机制：点开技能或天赋提到费用的关卡装置（cost_devices，例如指挥终端的技能消耗费用），从点开到面板消失以后
      _STAGE_AFTER 秒。点开的是不是这样的装置，看对应部署的名字和面板上读到的名字；对不到部署、面板上又没读出名字的
      （可能是预先摆在地图上的装置）也算。"""
    spans = [
        SourceSpan(e.video_time - _DEPLOY_BEFORE, e.video_time + _DEPLOY_AFTER, CostSource.DEPLOY) for e in deployments
    ]
    left = {r.deploy: r.video_time for r in retreats if r.deploy is not None}
    for x in departures:
        left[x.deploy] = min(left.get(x.deploy, math.inf), x.video_time)

    def leaves(d: int) -> float:
        return min(left.get(d, end), end)

    def ready_again(d: int, start: float) -> list[float]:
        return [
            x.ready_start for x in skill_events if x.deploy == d and x.ready_start is not None and x.ready_start > start
        ]

    for e in skill_events:
        if e.gives_cost is False:
            continue
        if e.trigger == SkillTrigger.AUTO:
            spans.append(SourceSpan(deployments[e.deploy].video_time, leaves(e.deploy), CostSource.SKILL))
            continue
        start = e.released if e.released is not None else e.ready_end if e.unsure else None
        if start is None:
            continue
        until = min([*ready_again(e.deploy, start), leaves(e.deploy)])
        spans.append(SourceSpan(start - _SKILL_BEFORE, until, CostSource.SKILL))
    for d in skill_unread:
        if any(s.trigger == SkillTrigger.MANUAL and s.gives_cost for s in deployments[d].skills):
            spans.append(SourceSpan(deployments[d].video_time, leaves(d), CostSource.SKILL))
    judged = {e.select for e in skill_events} | {r.select for r in retreats}
    for k, s in enumerate(selects):
        if s.deploy is None or k in judged:
            continue
        skills = _unsure_cost_skill(deployments[s.deploy], s, skill_events)
        if not skills:
            continue
        until = min([*ready_again(s.deploy, s.end), leaves(s.deploy)])
        if all(x.duration is not None for x in skills):
            longest = max(x.duration[1] for x in skills if x.duration is not None)
            until = min(until, _video_after(game, s.end, longest))
        spans.append(SourceSpan(s.start, until, CostSource.UNSURE_SKILL))
    for r in retreats:
        operator = r.deploy is not None and any(c.value == UnitKind.OPERATOR for c in deployments[r.deploy].kind)
        if operator:
            start = selects[r.select].start if r.select is not None else r.video_time - _REFUND_AFTER
            spans.append(SourceSpan(start, r.video_time + _REFUND_AFTER, CostSource.REFUND))
    if cost_devices:
        for s in selects:
            names = [c.value for c in s.name]
            if s.deploy is not None:
                names += [c.value for c in deployments[s.deploy].name]
            if any(n in cost_devices for n in names) or not names:
                spans.append(SourceSpan(s.start, s.end + _STAGE_AFTER, CostSource.STAGE))
    return sorted(spans, key=lambda s: (s.start, s.end))


def _unsure_cost_skill(event: DeployEvent, select: UnitSelect, skill_events: Sequence[SkillEvent]) -> list[SkillInfo]:
    """点开这次部署的单位（select，技能识别没把它认成释放或拿不准的释放、也不是撤退）时，可能放了又没认出来的手动
    给费技能：几技能的候选里（没有候选时是全部技能）会直接给费用的手动技能。有没放的直接证据时为空：

    - 技能按钮显示 STOP：技能正在持续，这次点开不是释放；
    - 面板开着超过 skills.READY_LOOK 秒（技能识别找过 READY）却没读到 READY：技能没就绪，放不了；
    - 这名单位的一段就绪标记从点开以前一直亮到面板关上以后：点开以后没按技能。"""
    numbers = {c.value for c in event.skill} or {s.number for s in event.skills}
    skills = [s for s in event.skills if s.number in numbers and s.trigger == SkillTrigger.MANUAL and s.gives_cost]
    if not skills or select.stop or (select.ready is None and select.end - select.start > READY_LOOK):
        return []
    lit = any(
        e.deploy == select.deploy
        and e.trigger == SkillTrigger.MANUAL
        and e.ready_start is not None
        and e.ready_start <= select.start
        and (e.ready_end is None or e.ready_end > select.end)
        for e in skill_events
    )
    return [] if lit else skills


def _video_after(game: GameClock, start: float, seconds: float) -> float:
    """视频时间 start 以后，游戏时钟 game 走过 seconds 游戏秒的那一张扫描帧的视频时间；对局里走不到时是最后一张。"""
    target = game.at(start) + seconds
    k = bisect.bisect_left(game.times, target, key=game.at)
    return game.times[min(k, len(game.times) - 1)]


def cost_steps(
    costs: Sequence[tuple[float, int]], game: GameClock, options: CostOptions, spans: Sequence[SourceSpan]
) -> list[CostStep]:
    """相邻两次费用读数之间的每一步和它可能的来源（见 CostStep）。costs 是按时间排列的 (视频时间, 费用) 读数，game 是
    游戏时钟（自然回费按它算），options 是关卡的部署费用参数，spans 见 source_spans。"""
    steps = []
    for (t0, c0), (t1, c1) in itertools.pairwise(costs):
        elapsed = game.at(t1) - game.at(t0)
        capped = options.max is not None and max(c0, c1) >= options.max
        sources = {s.source for s in spans if s.start < t1 and s.end > t0}
        regen = 0.0
        if capped:
            sources.add(CostSource.CAP)
        elif elapsed > 0:
            sources.add(CostSource.REGEN)
            regen = elapsed / options.interval if options.interval else 0.0
        steps.append(CostStep(t0, t1, c0, c1, regen, frozenset(sources)))
    return steps


@dataclass(frozen=True)
class Interval:
    """相邻两次自然回费之间：前后两次回费的视频时间 start、time，两次之间回了几点 count，按画面状态重建的游戏秒数
    seconds。"""

    start: float
    time: float
    count: int
    seconds: float


@dataclass(frozen=True)
class RatioSegment:
    """比例中途变了时的一段：视频时间 start–end（第一段从对局开始，最后一段到对局结束），本段实测的比例 ratio，用到的
    回费次数 increments 和重建的游戏秒数 seconds。"""

    start: float
    end: float
    ratio: float
    increments: int
    seconds: float


@dataclass(frozen=True)
class ClockCheck:
    """用自然回费核对游戏时钟的结果。ratio 是整局回费推出的游戏秒数和重建的游戏秒数之比（区间不够时为 None）；
    increments、seconds 是用到的回费次数和重建的游戏秒数。

    比例中途变了时 segments 是按变速点分出的各段（只有一个比例时为空），windows 是各个分界附近说不准变速时刻的视频
    时间段，第 k 个是第 k 段和第 k+1 段之间的；有一段的回费间隔少到定不出不确定窗时为空。problem 是某一段测不出比例时
    给用户看的原因（这时对局不受支持）。"""

    ratio: float | None
    increments: int
    seconds: float
    segments: tuple[RatioSegment, ...] = ()
    windows: tuple[tuple[float, float], ...] = ()
    problem: str | None = None


def intervals(steps: Sequence[CostStep], game: GameClock, ratio: float | None = 1.0) -> list[Interval]:
    """只有自然回费、读数也接得上（CostStep.regen_only，按比例 ratio）的一段段连续区间里，相邻两次回费之间的间隔。
    一次回费的时刻取费用变多的那一步的中点；同一步里多了几点时都算在中点。区间断开的地方不跨过去连。"""
    result: list[Interval] = []
    previous: tuple[float, float] | None = None  # 区间里上一次回费的 (视频时间, 游戏秒)
    for step in steps:
        if not step.regen_only(ratio):
            previous = None
            continue
        if step.after == step.before:
            continue
        when = (step.start + step.end) / 2
        middle = game.at(when)
        if previous is not None and middle > previous[1]:
            result.append(Interval(previous[0], when, step.after - step.before, middle - previous[1]))
        previous = (when, middle)
    return result


def _ratio(items: Sequence[Interval], interval: float) -> float:
    return interval * sum(i.count for i in items) / sum(i.seconds for i in items)


def _cuts(items: Sequence[Interval], interval: float) -> tuple[int, ...]:
    """比例相差最大、又超过 _CHANGE 的分界。先找一刀：前一段 items[:k] 和后一段 items[k:]；找不到时再找中间的一段
    items[i:j] 和它前后合起来的部分相比（中间一段变过速、前后没变，一刀切下去两边都混着两种比例，找不出来）。比较的
    两边都要够长（见 _DETECT_*）。没有分界时为空。"""
    counts = list(itertools.accumulate((i.count for i in items), initial=0))
    times = list(itertools.accumulate((i.seconds for i in items), initial=0.0))
    n = len(items)

    def long_enough(intervals: int, seconds: float) -> bool:
        return intervals >= _DETECT_INCREMENTS and seconds >= _DETECT_SECONDS

    def change(inside: tuple[int, float], outside: tuple[int, float]) -> float:
        return abs(math.log((inside[0] / inside[1]) / (outside[0] / outside[1])))

    best: tuple[int, ...] = ()
    strongest = 0.0
    for k in range(1, n):
        if long_enough(k, times[k]) and long_enough(n - k, times[n] - times[k]):
            value = change((counts[k], times[k]), (counts[n] - counts[k], times[n] - times[k]))
            if value > strongest:
                best, strongest = (k,), value
    if math.exp(strongest) - 1 > _CHANGE:
        return best
    for i in range(1, n):
        for j in range(i + _DETECT_INCREMENTS, n):
            inside = (counts[j] - counts[i], times[j] - times[i])
            outside = (counts[n] - inside[0], times[n] - inside[1])
            if long_enough(j - i, inside[1]) and long_enough(n - (j - i), outside[1]):
                value = change(inside, outside)
                if value > strongest:
                    best, strongest = (i, j), value
    return best if len(best) == 2 and math.exp(strongest) - 1 > _CHANGE else ()


def _pieces(items: list[Interval], interval: float) -> list[list[Interval]]:
    """按变速点把回费间隔分成几段：找到分界（见 _cuts）就把分出的各段各自再分，直到每段里都找不到分界。"""
    cuts = _cuts(items, interval)
    if not cuts:
        return [items]
    bounds = [0, *cuts, len(items)]
    return [p for a, b in itertools.pairwise(bounds) for p in _pieces(items[a:b], interval)]


def check_clock(
    steps: Sequence[CostStep], game: GameClock, options: CostOptions, start: float, end: float
) -> ClockCheck:
    """在只有自然回费的区间里核对游戏时钟（game 不带后期变速），见模块说明。start、end 是对局的视频时间段。关卡的回费
    速度说不准、或者相邻回费的间隔不到 _MIN_INCREMENTS 个时不核对。

    一步里费用多涨了多少才算自然回费解释不了，要按比例算（视频整体加速过时，每一步的回费本来就比重建的多）：先不设
    上限量一次整局的比例，再按它筛掉解释不了的跳涨重新量。比例中途变了时分段（见 _pieces），每段再按本段的比例重新
    筛、重新量。分界取前一段最后一次回费和后一段第一个间隔开始之间的中点，各段至少要 _MIN_INCREMENTS 个间隔才测得出
    比例。"""
    if options.interval is None:
        return ClockCheck(None, 0, 0.0)
    loose = intervals(steps, game, None)
    items = intervals(steps, game, _ratio(loose, options.interval)) if loose else []
    count, seconds = sum(i.count for i in items), sum(i.seconds for i in items)
    if len(items) < _MIN_INCREMENTS or seconds <= 0:
        return ClockCheck(None, count, round(seconds, 1))
    ratio = round(_ratio(items, options.interval), 3)
    pieces = _pieces(items, options.interval)
    if len(pieces) == 1:
        return ClockCheck(ratio, count, round(seconds, 1))
    bounds = [start, *((a[-1].time + b[0].start) / 2 for a, b in itertools.pairwise(pieces)), end]
    measured = []
    for k, piece in enumerate(pieces):
        inside = [s for s in steps if bounds[k] <= s.start and s.end <= bounds[k + 1]]
        again = intervals(inside, game, _ratio(piece, options.interval))
        measured.append(again if again else piece)
    segments = tuple(
        RatioSegment(
            bounds[k],
            bounds[k + 1],
            round(_ratio(piece, options.interval), 3),
            sum(i.count for i in piece),
            round(sum(i.seconds for i in piece), 1),
        )
        for k, piece in enumerate(measured)
    )
    # 切出中间变过速的一段以后，前后某段可能只剩不到 _EDGE + 1 个回费间隔：定不出分界附近的不确定窗，也测不出比例
    found = [len(p) if len(p) <= _EDGE else len(m) for p, m in zip(pieces, measured, strict=True)]
    windows = ()
    if all(len(p) > _EDGE for p in pieces):
        windows = tuple((a[-1 - _EDGE].start, b[_EDGE].time) for a, b in itertools.pairwise(pieces))
    problem = None
    short = [(s, n) for s, n in zip(segments, found, strict=True) if n < _MIN_INCREMENTS]
    if short:
        s, n = short[0]
        shown = "、".join(f"{clock(x.start)} 起约 {x.ratio:.2f} 倍" for x in segments)
        problem = (
            f"游戏时钟和费用回复的比例在对局中途变了（{shown}），视频可能在剪辑时对其中一段加速或减速过；"
            f"{clock(s.start)}–{clock(s.end)} 这一段{_why(steps, s.start, s.end, s.ratio)}，只有 {n} 次只有"
            f"自然回费的回费间隔（至少要 {_MIN_INCREMENTS} 次），测不出这一段的比例，换算不出游戏时间"
        )
    return ClockCheck(ratio, count, round(seconds, 1), segments, windows, problem)


_HINDRANCES = {
    CostSource.CAP: "费用封顶",
    CostSource.DEPLOY: "部署花费",
    CostSource.SKILL: "技能给费",
    CostSource.UNSURE_SKILL: "给费技能状态不明",
    CostSource.REFUND: "撤退返还",
    CostSource.STAGE: "关卡机制",
}


def _why(steps: Sequence[CostStep], start: float, end: float, ratio: float) -> str:
    """视频时间 start–end 里不能拿来核对的时间都花在哪儿了：各种来源（一步有几种来源时各算一遍）、暂停或开局不走、
    读数接不上，按秒数从多到少列出。ratio 是这一段的比例。"""
    seconds: dict[str, float] = {}
    for step in steps:
        overlap = min(step.end, end) - max(step.start, start)
        if overlap <= 0 or step.regen_only(ratio):
            continue
        others = [_HINDRANCES[s] for s in sorted(step.sources) if s in _HINDRANCES]
        if not others:
            others = ["读数接不上或费用变化找不到来源" if CostSource.REGEN in step.sources else "暂停或开局不走"]
        for name in others:
            seconds[name] = seconds.get(name, 0.0) + overlap
    if not seconds:
        return "回费太少"
    parts = sorted(seconds.items(), key=lambda item: -item[1])
    return "里" + "、".join(f"{name}约 {value:.0f} 秒" for name, value in parts)


def scale_for(check: ClockCheck) -> float:
    """后期变速的换算比例：核对出的比例偏离 1 超过 _SCALE_TOLERANCE 时就是它，否则（包括没有核对）是 1。"""
    if check.ratio is None or abs(check.ratio - 1) <= _SCALE_TOLERANCE:
        return 1.0
    return check.ratio
