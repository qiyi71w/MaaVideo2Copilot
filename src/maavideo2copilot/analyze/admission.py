"""视频准入：把通关视频切分成候选对局，检查每个对局是否拍到了开局、有没有跳剪，再确定要处理哪一个对局。

判定只看逐帧的准入观测序列（见 AdmissionFrame），不碰视频，可以用合成的序列测试。

- 对局切分：候选对局从转场后（或视频开头、结算之后）的第一个战斗帧开始，到结算为止；没有结算画面时到最后一个
  战斗帧。战斗画面之间隔着转场、而且中断超过 _BREAK 秒，才算另一个对局，读数偶尔失败的一两帧不会把对局切开。
- 开局检查：候选对局的第一个战斗帧上击杀数必须是 0、场上必须没有干员，开场标题里要读到关卡代号。
- 跳剪：常规机位下，一帧的整体差异分数远高于前后正常画面的水平，同时 HUD 读数断开（见 _hud_break），而且不能用
  画面状态变化解释：前后 _MARGIN 秒内没有侧视机位（机位切换、拖卡界面）或暂停，不在对局开头的淡入里，也不在对局
  结束以后（倍速按钮变暗，“任务完成”横幅滑入，转入结算）；或者击杀数回退。只有画面突变、HUD 读数连续的，是技能
  特效、弹窗一类，不算跳剪。费用跳涨不单独算依据，技能也会立即回费。击杀数先去掉误读（见 _without_kills_misreads）。
"""

import itertools
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, TypeVar

from maavideo2copilot.analyze.screen import BATTLE_SCREENS, Screen
from maavideo2copilot.analyze.video import UnsupportedVideo

_BREAK = 1.0  # 两个对局之间的中断（含转场）要超过这么长（秒）
_MARGIN = 0.5  # 画面状态变化前后这么多秒内的突变，算状态变化造成的
_LOCAL = 10  # 估计正常画面的差异水平时，前后各取多少个扫描帧
_FLOOR = 1.0  # 正常画面差异水平的下限，免得近乎静止的画面把小变化放大成突变
_JUMP_RATIO = 4.0  # 整体差异分数至少是正常水平的这么多倍，才算突变
_JUMP_MIN = 5.0  # 整体差异分数至少这么大（逐像素灰度差的平均值），才算突变
_HUD_JUMP = 2  # 突变前后费用或击杀数一次至少涨这么多，才算 HUD 读数断开
_MISREAD = 1.0  # 击杀数读数变大以后这么多秒内，又连续两次读到同一个更小的值，变大的这段读数算误读（秒）
_PAUSE_LEVEL = 0.75  # 常规机位画面的亮度低于本对局中位数的这个比例，算暂停变暗
_EXPLAINING = (Screen.BATTLE_SIDE, Screen.PAUSE)  # 能解释画面突变的画面状态：机位切换、拖卡界面、暂停
TITLE_AFTER_START = 3.0  # 对局开始后还在读关卡标题的时长（秒），标题会叠在战斗画面上淡出
# 同一段开场标题相邻两次读数之间最长的空档（秒）。开场标题每个扫描帧都能读出（误读也算读数），
# 选关画面和开场之间隔着编队界面和黑场，空档远大于这个值。
_TITLE_GAP = 1.0

NO_BATTLE = "视频里没有识别到对局：没有找到带费用和击杀数的战斗画面"
NO_TITLE = "没有在开场转场画面里读到关卡代号，无法确定关卡"


def seconds(span: float) -> float:
    """两个视频时间之差。视频时间取到毫秒（Video.time），差值也取到毫秒，免得浮点误差越过阈值。"""
    return round(span, 3)


class Titled(Protocol):
    @property
    def time(self) -> float: ...

    @property
    def title(self) -> str | None: ...


T = TypeVar("T", bound=Titled)


def opening_titles(samples: Sequence[T], start: Titled) -> list[T]:
    """开场标题的读数。到战斗开始后 TITLE_AFTER_START 秒为止（标题会叠在战斗画面上淡出），读到标题的帧
    按时间分段，相邻两次读数相隔超过 _TITLE_GAP 秒就断开；只取离第一个战斗帧最近、且相距不超过
    _TITLE_GAP 秒的那一段，同样近时取靠后的一段。选关画面上读到的代号和开场之间隔着编队界面和黑场，
    连不进这一段。"""
    segments: list[list[T]] = []
    for s in samples:
        if s.title is None or s.time - start.time > TITLE_AFTER_START:
            continue
        if segments and seconds(s.time - segments[-1][-1].time) <= _TITLE_GAP:
            segments[-1].append(s)
        else:
            segments.append([s])

    def distance(segment: list[T]) -> float:
        return seconds(max(segment[0].time - start.time, start.time - segment[-1].time, 0.0))

    nearest = min(reversed(segments), key=distance, default=None)
    if nearest is None or distance(nearest) > _TITLE_GAP:
        return []
    return nearest


@dataclass(frozen=True)
class AdmissionFrame:
    """准入观测：低帧率扫描中的一帧。"""

    index: int  # 帧号
    time: float  # 视频时间（秒）
    screen: Screen
    kills: int | None = None
    cost: int | None = None
    change: float = 0.0  # 整体差异分数：与上一个扫描帧之间，相邻两帧逐像素灰度差平均值的最大值
    operators: int | None = None  # 场上检测到的干员数量；只在候选对局的第一个战斗帧上检测
    level: float | None = None  # 常规机位画面战场中央的平均灰度，用来标出暂停
    title: str | None = None  # 读到的关卡代号，只在开场前后读
    speed_active: bool | None = None  # 常规机位上倍速按钮可点；对局结束后按钮变暗，读不出按钮时为 None


@dataclass(frozen=True)
class Battle:
    """候选对局：first 是第一个战斗帧、end 是结算画面（没有时为最后一个战斗帧）在观测序列里的位置。"""

    first: int
    end: int


@dataclass(frozen=True)
class BattleSummary:
    number: int  # 从 1 开始的对局编号
    start: float
    end: float
    problem: str | None  # 不受支持的原因；受支持时为 None


class BattleChoiceNeeded(Exception):
    """文件里有多个对局，需要用 --battle 指定一个；或者指定的编号不存在。"""

    def __init__(self, battles: list[BattleSummary], requested: int | None):
        super().__init__(f"需要指定对局（共 {len(battles)} 个）")
        self.battles = battles
        self.requested = requested


def clock(seconds: float) -> str:
    """视频时间写成“分:秒.十分之一秒”，方便在播放器里定位。"""
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"


def split_battles(frames: Sequence[AdmissionFrame]) -> list[Battle]:
    """把观测序列切分成候选对局。"""
    battles: list[Battle] = []
    first = last = None  # 当前对局的第一个、最后一个战斗帧
    transition = False  # 当前对局最后一个战斗帧之后出现过转场
    for k, f in enumerate(frames):
        if f.screen in BATTLE_SCREENS:
            if first is not None and transition and seconds(f.time - frames[last].time) > _BREAK:
                battles.append(Battle(first, last))
                first = None
            if first is None:
                first = k
            last, transition = k, False
        elif first is not None:
            if f.screen == Screen.SETTLEMENT:
                battles.append(Battle(first, k))
                first = None
            elif f.screen == Screen.TRANSITION:
                transition = True
    if first is not None:
        battles.append(Battle(first, last))
    return battles


def mark_pauses(frames: Sequence[AdmissionFrame], battle: Battle) -> list[AdmissionFrame]:
    """把对局里明显比本对局常规机位画面暗的常规机位帧标为暂停。"""
    inside = range(battle.first, battle.end + 1)
    levels = [frames[k].level for k in inside if frames[k].screen == Screen.BATTLE and frames[k].level is not None]
    if not levels:
        return list(frames)
    dim = statistics.median(levels) * _PAUSE_LEVEL
    return [
        replace(f, screen=Screen.PAUSE)
        if k in inside and f.screen == Screen.BATTLE and f.level is not None and f.level < dim
        else f
        for k, f in enumerate(frames)
    ]


def opening_problem(frames: Sequence[AdmissionFrame], battle: Battle) -> str | None:
    """没拍到开局时返回原因：第一个战斗帧上击杀数不是 0、或场上有干员，或者开场标题里没读到关卡代号。"""
    f = frames[battle.first]
    if f.operators is None:
        raise ValueError(f"{f.time} 秒的第一个战斗帧没有检测场上的干员")
    if f.kills != 0 or f.operators != 0:
        return (
            f"没拍到对局开局：对局的第一个战斗帧（{clock(f.time)}）上击杀数是 {f.kills}，"
            f"场上检测到 {f.operators} 名干员；开局时两者都应该是 0"
        )
    if not opening_titles(frames, f):
        return NO_TITLE
    return None


def _ended(frames: Sequence[AdmissionFrame], battle: Battle) -> int | None:
    """对局结束后的第一帧：对局末尾倍速按钮一直是暗的那一段的开头。对局结束时倍速按钮变暗，“任务完成”横幅同时滑入，
    之后转入结算。读不出按钮的帧不打断这一段。这一段之前要读到过按钮可点或侧视机位（拖卡），说明对局在进行，
    否则暗着的可能只是开局时的按钮；没有这样的一段时返回 None。

    击杀数达到敌人总数不能代替这个信号：有的关卡击杀数满了以后对局还要持续十几秒甚至更久。"""
    ended = None
    for k in range(battle.end, battle.first, -1):
        f = frames[k]
        if f.screen == Screen.BATTLE_SIDE or f.speed_active:
            return ended
        if f.speed_active is False:
            ended = k
    return None


def _explained(frames: Sequence[AdmissionFrame], battle: Battle, k: int, ended: int | None) -> bool:
    """第 k-1、k 帧之间的突变能用画面状态变化解释：落在对局开头的淡入里，或者前后 _MARGIN 秒内有侧视机位
    （机位切换、拖卡界面）或暂停，或者在对局结束（ended，见 _ended）前 _MARGIN 秒以后。读不出 HUD 的帧不算解释。"""
    before, after = frames[k - 1].time, frames[k].time
    if seconds(before - frames[battle.first].time) <= _MARGIN:
        return True
    if ended is not None and seconds(frames[ended].time - after) <= _MARGIN:
        return True
    j = k - 1
    while j >= battle.first and seconds(before - frames[j].time) <= _MARGIN:
        if frames[j].screen in _EXPLAINING:
            return True
        j -= 1
    j = k
    while j <= battle.end and seconds(frames[j].time - after) <= _MARGIN:
        if frames[j].screen in _EXPLAINING:
            return True
        j += 1
    return False


def _normal_change(frames: Sequence[AdmissionFrame], battle: Battle, k: int) -> float:
    """第 k 帧前后正常画面（常规机位）的整体差异水平。"""
    nearby = [
        frames[j].change
        for j in range(max(battle.first + 1, k - _LOCAL), min(battle.end, k + _LOCAL) + 1)
        if j != k and frames[j].screen == Screen.BATTLE
    ]
    return max(statistics.median(nearby), _FLOOR) if nearby else _FLOOR


def _hud_break(before: AdmissionFrame, after: AdmissionFrame) -> str | None:
    """两个相邻扫描帧之间 HUD 读数断开时，返回给用户看的说明：费用下降或一次涨至少 _HUD_JUMP（自然回费在相邻
    扫描帧之间通常不超过 1 点），或者击杀数一次涨至少 _HUD_JUMP。读不出的读数不算断开。"""
    gained = None if before.cost is None or after.cost is None else after.cost - before.cost
    if gained is not None and (gained < 0 or gained >= _HUD_JUMP):
        return f"费用从 {before.cost} 变成 {after.cost}"
    if before.kills is not None and after.kills is not None and after.kills - before.kills >= _HUD_JUMP:
        return f"击杀数从 {before.kills} 变成 {after.kills}"
    return None


def _without_kills_misreads(frames: Sequence[AdmissionFrame], battle: Battle) -> list[AdmissionFrame]:
    """去掉对局里的击杀数误读。连续读到同一个值的一段读数，从这段第一次读到起 _MISREAD 秒内，击杀数又连续两次读到
    同一个更小的值，这一段整段不采信。

    击杀数在对局里只增不减。顶部击杀数的裁图左边带着一小块战场，伤害数字飘到击杀数左边时会多读出几位（“6/83”读成
    “56/83”“686/83”），随后又读回原值。误读回落得快：评估视频里，误读出现后最晚 1 秒就连续两次读回原值。一次涨几十、
    之后停在高位的读数（大范围技能同时消灭很多敌人）照常采信。高位保持超过 _MISREAD 秒以后的回退，高位整段保留，
    回退照样能查出来。"""
    inside = [k for k in range(battle.first, battle.end + 1) if frames[k].kills is not None]
    runs = [list(run) for _, run in itertools.groupby(inside, key=lambda k: frames[k].kills)]
    settled = [(frames[run[0]].time, frames[run[0]].kills) for run in runs if len(run) > 1]
    misread = set()
    start = 0  # settled 里第一个晚于当前这段开头的位置
    for run in runs:
        first = frames[run[0]]
        while start < len(settled) and settled[start][0] <= first.time:
            start += 1
        j = start
        while j < len(settled) and seconds(settled[j][0] - first.time) <= _MISREAD:
            if settled[j][1] < first.kills:
                misread.update(run)
                break
            j += 1
    return [replace(f, kills=None) if k in misread else f for k, f in enumerate(frames)]


def jump_cut_problem(frames: Sequence[AdmissionFrame], battle: Battle) -> str | None:
    """对局里有跳剪时返回原因：先看画面突变，再看击杀数回退。frames 里的暂停应已标出（mark_pauses）。"""
    frames = _without_kills_misreads(frames, battle)
    ended = _ended(frames, battle)
    for k in range(battle.first + 1, battle.end + 1):
        f = frames[k]
        if f.screen != Screen.BATTLE or frames[k - 1].screen != Screen.BATTLE or f.change < _JUMP_MIN:
            continue
        ratio = f.change / _normal_change(frames, battle, k)
        if ratio < _JUMP_RATIO or _explained(frames, battle, k, ended):
            continue
        hud = _hud_break(frames[k - 1], f)
        if hud is not None:
            return (
                f"有跳剪：{clock(frames[k - 1].time)}–{clock(f.time)} 之间画面突变，"
                f"变化是前后正常画面的 {ratio:.1f} 倍，{hud}，不是机位切换、暂停或拖卡造成的"
            )
    return _kills_regression(frames, battle)


def _kills_regression(frames: Sequence[AdmissionFrame], battle: Battle) -> str | None:
    """击杀数回退。连续两次读到同一个值才算数，单独一次的误读不算；回落得快的误读应已去掉（_without_kills_misreads）。"""
    readings = [f for f in frames[battle.first : battle.end + 1] if f.kills is not None]
    highest = None  # 到目前为止读准的最高击杀数，以及最后一次读到它的那一帧
    for k in range(1, len(readings)):
        cur = readings[k]
        if readings[k - 1].kills != cur.kills:
            continue
        if highest is not None and cur.kills < highest[0]:
            return (
                f"有跳剪：{clock(highest[1].time)}–{clock(readings[k - 1].time)} 之间"
                f"击杀数从 {highest[0]} 回退到 {cur.kills}"
            )
        if highest is None or cur.kills >= highest[0]:
            highest = (cur.kills, cur)
    return None


def battle_problem(frames: Sequence[AdmissionFrame], battle: Battle) -> str | None:
    """候选对局不受支持的原因；受支持时返回 None。第一个战斗帧上应已检测干员数量。"""
    return opening_problem(frames, battle) or jump_cut_problem(mark_pauses(frames, battle), battle)


def admit(frames: Sequence[AdmissionFrame], count_operators: Callable[[int], int], choice: int | None = None) -> Battle:
    """确定要处理的对局。

    count_operators(k) 检测观测序列第 k 帧场上的干员数量，只对需要判定的对局调用。choice 是 --battle 给的编号
    （从 1 开始）。指定了对局时只判定这一个；没有指定时，只有一个对局就判定它，有多个对局就列出每个对局。
    不受支持时抛出 UnsupportedVideo，需要指定对局或编号不存在时抛出 BattleChoiceNeeded。
    """
    battles = split_battles(frames)
    if not battles:
        raise UnsupportedVideo(NO_BATTLE)

    def problem(battle: Battle) -> str | None:
        measured = list(frames)
        measured[battle.first] = replace(frames[battle.first], operators=count_operators(battle.first))
        return battle_problem(measured, battle)

    if (choice is None and len(battles) == 1) or (choice is not None and 1 <= choice <= len(battles)):
        battle = battles[(choice or 1) - 1]
        reason = problem(battle)
        if reason is not None:
            raise UnsupportedVideo(reason)
        return battle
    raise BattleChoiceNeeded(
        [BattleSummary(n, frames[b.first].time, frames[b.end].time, problem(b)) for n, b in enumerate(battles, 1)],
        choice,
    )


def battle_list(error: BattleChoiceNeeded) -> list[str]:
    """给用户看的对局列表：开头一句说明要做什么，之后每个对局一行。"""
    count = len(error.battles)
    if error.requested is None:
        head = f"文件里有 {count} 个对局，用 --battle 编号 指定要处理哪一个："
    else:
        head = f"文件里只有 {count} 个对局，没有第 {error.requested} 个。用 --battle 编号 指定要处理哪一个："
    lines = [head]
    for b in error.battles:
        state = "受支持" if b.problem is None else f"不受支持，{b.problem}"
        lines.append(f"  {b.number}. {clock(b.start)}–{clock(b.end)}  {state}")
    return lines
