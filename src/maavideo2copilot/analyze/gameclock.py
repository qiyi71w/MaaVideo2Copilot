"""游戏时钟、费用来源和后期变速。判定只看逐帧的状态序列、费用读数和已经识别出的事件，不碰视频，可以用合成序列测试。

- 游戏时钟（见 game_clock）：对局开始（第一个战斗帧）以来经过的游戏秒数，按扫描帧的状态和视频时间重建。每一帧的状态
  （ClockFrame）是推进方式和倍速：常规机位按倍速推进；侧视机位（拖卡、点开场上单位，包括子弹时间）是慢放；暂停变暗的
  画面，以及开局倍速按钮可点以前（开场标题还在、对局还没开始走）不走。读不出画面状态的帧（读数失败、技能特效挡住 HUD）
  沿用前一帧的推进方式。各状态下游戏时钟相对视频时间的比例（RUN_RATES、SLOW_RATES）在样本上用自然回费实测。
- 费用来源（见 CostSource、source_spans、cost_steps）：相邻两次费用读数之间，哪些来源可能改变了费用。自然回费按关卡的
  回费速度（单关文件 options 的 costIncreaseTime，见 resources.CostOptions）和游戏时钟算；其余来源按已经识别出的事件
  划出时间段：部署、会直接给费用的技能（自动触发的整段在场时间都算）、干员撤退的返还、点开技能或天赋提到费用的关卡
  装置（关卡机制）。费用到了上限时自然回费停住。只有自然回费的一步（CostStep.natural）才拿来核对游戏时钟；查不到来源的
  费用变化（例如读到费用跳涨、却没有任何来源）不参加核对，交给跳剪的弱依据判断。
- 核对与后期变速（见 check_clock）：在只有自然回费、读数也接得上的一段段区间里，找出每次回费（费用加 1）的时刻，量
  相邻两次回费之间按画面状态重建的游戏秒数。整个对局回费推出的游戏秒数和重建的游戏秒数之比（ratio）离 1 足够远时，
  认为视频剪辑时整体变速了，游戏时钟按这个比例换算（scale_for）；比例在对局中途变了（某一时刻前后两段各自的比例相差
  超过 _CHANGE），按不受支持的视频处理。游戏内正常的 1 倍速、2 倍速切换已经按画面状态算进游戏时钟，不算后期变速。
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from maavideo2copilot.analyze.admission import clock
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.observation import (
    Departure,
    DeployEvent,
    GameClock,
    Retreat,
    SkillEvent,
    SkillTrigger,
    UnitKind,
    UnitSelect,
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
_REGEN_SLACK = 2.0  # 只有自然回费的一步，费用最多多涨这么多倍的应有回费再加 1 点，超过的是读错或查不到的来源
_DEPLOY_BEFORE, _DEPLOY_AFTER = 0.5, 1.0  # 部署时刻（费用骤降的那一帧）前后这么久算部署花费（费用递减动画、读数滞后）
_REFUND_AFTER = 1.0  # 撤退（点选面板最后出现）以后这么久算返还，同 leave._REFUND_WITHIN
_SKILL_BEFORE = 1.0  # 给费技能释放以前这么久就算（释放时刻取面板消失，费用可能在面板消失前就跳升）
_STAGE_AFTER = 1.0  # 点开技能或天赋提到费用的关卡装置，面板消失以后这么久算关卡机制
_MIN_INCREMENTS = 20  # 核对至少要这么多次相邻回费的间隔
# 比例中途变了：某一时刻前后两段各有至少 _SIDE_SECONDS 游戏秒、_MIN_INCREMENTS 次回费，比例之比偏离 1 超过 _CHANGE。
# 校准集上前后两段的比例之比最多偏离 1 约 4%，取约四倍的余量。
_SIDE_SECONDS = 20.0
_CHANGE = 0.15
# 整个对局的比例偏离 1 不超过它时，看作没有后期变速：校准集上整局的比例最多偏离 1 约 2%
_SCALE_TOLERANCE = 0.05


def rate(frame: ClockFrame) -> float:
    """这一帧的状态下游戏时钟相对视频时间的比例。"""
    if frame.pace == Pace.STOP:
        return 0.0
    return (RUN_RATES if frame.pace == Pace.RUN else SLOW_RATES)[frame.speed]


def clock_frames(
    states: Sequence[tuple[float, Screen, bool | None]], initial_speed: int, toggles: Sequence[float]
) -> list[ClockFrame]:
    """对局里各扫描帧的游戏时钟状态。states 是 (视频时间, 画面状态, 倍速按钮可点) 序列，画面状态里的暂停应已标出
    （admission.mark_pauses），倍速按钮读不出时为 None；initial_speed 是开局倍速，toggles 是各次倍速切换的视频时间。
    第一次读到倍速按钮可点以前算开局、不走；一直没读到按钮可点时不这样算。"""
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
        elif pace == Pace.STOP:
            pace = Pace.RUN  # 读不出画面状态的帧沿用前一帧，但开局和暂停以后读不出的不能一直算不走
        flips = sum(1 for t in toggles if t <= time)
        frames.append(ClockFrame(time, pace, initial_speed if flips % 2 == 0 else 3 - initial_speed))
    return frames


def game_clock(frames: Sequence[ClockFrame], scale: float = 1.0, check: "ClockCheck | None" = None) -> GameClock:
    """按状态序列重建的游戏时钟，比例乘上后期变速的 scale；check 是核对结果（见 check_clock）。"""
    return GameClock(
        tuple(f.time for f in frames),
        tuple(rate(f) * scale for f in frames),
        scale,
        check.ratio if check else None,
        check.increments if check else 0,
        check.seconds if check else 0.0,
    )


class CostSource(StrEnum):
    """改变部署费用的来源。"""

    REGEN = "regen"  # 自然回费
    CAP = "cap"  # 费用封顶：到了上限，自然回费停住
    DEPLOY = "deploy"  # 部署花费（也包括部署时返还费用的单位）
    SKILL = "skill"  # 技能直接给的费用，包括自动触发的技能
    REFUND = "refund"  # 干员撤退返还
    STAGE = "stage"  # 关卡机制：点开技能或天赋提到费用的关卡装置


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

    @property
    def regen_only(self) -> bool:
        """只有自然回费、读数也接得上：两次读数相隔不久，费用没有变少，也没有多出自然回费解释不了的量。"""
        rise = self.after - self.before
        return self.natural and self.end - self.start <= _STEP_GAP and 0 <= rise <= self.regen * _REGEN_SLACK + 1


def source_spans(
    deployments: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    skill_events: Sequence[SkillEvent],
    retreats: Sequence[Retreat],
    departures: Sequence[Departure],
    skill_unread: Sequence[int],
    cost_devices: frozenset[str],
    end: float,
) -> list[SourceSpan]:
    """自然回费以外的费用来源各自可能起作用的时间段（视频时间），end 是对局结束的视频时间：

    - 部署：部署时刻前 _DEPLOY_BEFORE 秒到后 _DEPLOY_AFTER 秒。
    - 技能（只看会直接给费用、或者给不给说不准的技能）：自动触发的读不出释放时刻，从部署到这名单位撤退、离场或对局
      结束都算；手动技能从释放前 _SKILL_BEFORE 秒到这名单位下一次就绪（持续给费的技能放完才会再就绪）、离场或对局结束；
      就绪标记消失、没看到释放的（看不出放没放）从标记消失算起；就绪标记大半时间读不到的部署，带着手动给费技能时整段
      在场时间都算。
    - 撤退返还：撤下的可能是干员的撤退，从点开到面板消失以后 _REFUND_AFTER 秒。召唤物和关卡装置撤退不返还。
    - 关卡机制：点开技能或天赋提到费用的关卡装置（cost_devices，例如指挥终端的技能消耗费用），以及有这样的装置时点开
      对不到部署的单位（预先摆在地图上的装置），从点开到面板消失以后 _STAGE_AFTER 秒。"""
    spans = [
        SourceSpan(e.video_time - _DEPLOY_BEFORE, e.video_time + _DEPLOY_AFTER, CostSource.DEPLOY) for e in deployments
    ]
    left = {r.deploy: r.video_time for r in retreats if r.deploy is not None}
    for x in departures:
        left[x.deploy] = min(left.get(x.deploy, math.inf), x.video_time)

    def leaves(d: int) -> float:
        return min(left.get(d, end), end)

    for e in skill_events:
        if e.gives_cost is False:
            continue
        if e.trigger == SkillTrigger.AUTO:
            spans.append(SourceSpan(deployments[e.deploy].video_time, leaves(e.deploy), CostSource.SKILL))
            continue
        start = e.released if e.released is not None else e.ready_end if e.unsure else None
        if start is None:
            continue
        again = [
            x.ready_start
            for x in skill_events
            if x.deploy == e.deploy and x.ready_start is not None and x.ready_start > start
        ]
        spans.append(SourceSpan(start - _SKILL_BEFORE, min([*again, leaves(e.deploy)]), CostSource.SKILL))
    for d in skill_unread:
        if any(s.trigger == SkillTrigger.MANUAL and s.gives_cost for s in deployments[d].skills):
            spans.append(SourceSpan(deployments[d].video_time, leaves(d), CostSource.SKILL))
    for r in retreats:
        operator = r.deploy is not None and any(c.value == UnitKind.OPERATOR for c in deployments[r.deploy].kind)
        if operator:
            start = selects[r.select].start if r.select is not None else r.video_time - _REFUND_AFTER
            spans.append(SourceSpan(start, r.video_time + _REFUND_AFTER, CostSource.REFUND))
    if cost_devices:
        for s in selects:
            named = s.deploy is None or any(c.value in cost_devices for c in deployments[s.deploy].name)
            if named or any(c.value in cost_devices for c in s.name):
                spans.append(SourceSpan(s.start, s.end + _STAGE_AFTER, CostSource.STAGE))
    return sorted(spans, key=lambda s: (s.start, s.end))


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
    """相邻两次自然回费之间：后一次回费的视频时间 time、两次之间回了几点 count、按画面状态重建的游戏秒数 seconds。"""

    time: float
    count: int
    seconds: float


@dataclass(frozen=True)
class ClockCheck:
    """用自然回费核对游戏时钟的结果。ratio 是回费推出的游戏秒数和重建的游戏秒数之比（区间不够时为 None）；increments、
    seconds 是用到的回费次数和重建的游戏秒数。split 是前后比例相差最大的分界：(视频时间, 以前的比例, 以后的比例)，
    两边的区间都够长时才有；changed 是比例中途变了时给用户看的原因，没变时为 None。"""

    ratio: float | None
    increments: int
    seconds: float
    split: tuple[float, float, float] | None = None
    changed: str | None = None


def intervals(steps: Sequence[CostStep], game: GameClock) -> list[Interval]:
    """只有自然回费、读数也接得上（CostStep.regen_only）的一段段连续区间里，相邻两次回费之间的间隔。一次回费的时刻
    取费用变多的那一步的中点；同一步里多了几点时都算在中点。区间断开的地方不跨过去连。"""
    result: list[Interval] = []
    previous: float | None = None  # 区间里上一次回费的时刻（游戏秒）
    for step in steps:
        if not step.regen_only:
            previous = None
            continue
        if step.after == step.before:
            continue
        middle = game.at((step.start + step.end) / 2)
        if previous is not None and middle > previous:
            result.append(Interval((step.start + step.end) / 2, step.after - step.before, middle - previous))
        previous = middle
    return result


def check_clock(steps: Sequence[CostStep], game: GameClock, options: CostOptions) -> ClockCheck:
    """在只有自然回费的区间里核对游戏时钟（game 不带后期变速），见模块说明。关卡的回费速度说不准、或者相邻回费的间隔
    不到 _MIN_INCREMENTS 个时不核对。比例中途变了：按时间先后找一个分界，前后两段各有至少 _MIN_INCREMENTS 个间隔、
    _SIDE_SECONDS 游戏秒，各自的比例之比偏离 1 超过 _CHANGE。"""
    items = intervals(steps, game) if options.interval is not None else []
    count, seconds = sum(i.count for i in items), sum(i.seconds for i in items)
    if options.interval is None or len(items) < _MIN_INCREMENTS or seconds <= 0:
        return ClockCheck(None, count, round(seconds, 1))
    counts = list(itertools.accumulate((i.count for i in items), initial=0))
    times = list(itertools.accumulate((i.seconds for i in items), initial=0.0))
    split = None
    for k in range(_MIN_INCREMENTS, len(items) - _MIN_INCREMENTS + 1):
        if times[k] < _SIDE_SECONDS or times[-1] - times[k] < _SIDE_SECONDS:
            continue
        a = options.interval * counts[k] / times[k]
        b = options.interval * (counts[-1] - counts[k]) / (times[-1] - times[k])
        if split is None or abs(math.log(b / a)) > abs(math.log(split[2] / split[1])):
            split = (items[k - 1].time, round(a, 3), round(b, 3))
    changed = None
    if split is not None and abs(split[2] / split[1] - 1) > _CHANGE:
        at, a, b = split
        changed = (
            f"游戏时钟和费用回复的比例在对局中途变了：{clock(at)} 以前按回费推出的游戏时间是按画面重建的 {a:.2f} 倍，"
            f"以后是 {b:.2f} 倍，视频可能在剪辑时对其中一段加速或减速过，换算不出游戏时间"
        )
    return ClockCheck(round(options.interval * count / seconds, 3), count, round(seconds, 1), split, changed)


def scale_for(check: ClockCheck) -> float:
    """后期变速的换算比例：核对出的比例偏离 1 超过 _SCALE_TOLERANCE 时就是它，否则（包括没有核对）是 1。"""
    if check.ratio is None or abs(check.ratio - 1) <= _SCALE_TOLERANCE:
        return 1.0
    return check.ratio
