"""视频准入：把通关视频切分成候选对局，检查每个对局是否拍到了开局、有没有跳剪，再确定要处理哪一个对局。

判定只看逐帧的准入观测序列（见 AdmissionFrame），不碰视频，可以用合成的序列测试。

- 对局切分：候选对局从转场后（或视频开头、结算之后）的第一个战斗帧开始，到结算为止；没有结算画面时到最后一个
  战斗帧。战斗画面之间隔着转场、而且中断超过 _BREAK 秒，才算另一个对局，读数偶尔失败的一两帧不会把对局切开。
  连续几关剪在一起时，战斗画面上出现下一关的开场标题、击杀数归零的地方也切开（见 _next_stage）。
- 开局检查：候选对局的第一个战斗帧上击杀数必须是 0。这一帧附近读到了开场关卡标题时，标题本身就证明拍到了开局，
  不再看检测框；没读到标题时，还要求场上没有干员（见 opening_problem）。
- 跳剪：常规机位下，一帧的整体差异分数远高于前后正常画面的水平，或者画面变黑又恢复（见 _previous），即画面整体
  突变，而且不能用画面状态变化解释：
  前后 _MARGIN 秒内没有侧视机位（机位切换、拖卡界面、点开场上单位）或暂停，不在对局开头的淡入里，也不在对局结束
  以后（倍速按钮变暗，“任务完成”横幅滑入，转入结算）。扫描帧之间没扫描的帧也算：点开场上单位放技能、很快的拖卡
  可能整段落在两张扫描帧之间，扫描只拍到面板淡出的残影。所以扫描帧解释不了、又有依据的突变，再逐帧看一遍突变
  之前 _MARGIN 秒到突变后下一张扫描帧之间没扫描的帧里有没有侧视机位（见 _window）。这样的突变按 HUD 读数分两种：
  - 强依据，拒收：费用对不上，即一次涨至少 _HUD_JUMP 点（自然回费在相邻扫描帧之间通常不超过 1 点），或者变少了、
    读数里却没有部署的迹象（见 _deployed）；另外，击杀数回退也是强依据。
  - 弱依据，不拒收：费用接得上，击杀数一次涨至少 _HUD_JUMP 个。技能、召唤物爆炸也会这样，准入时还认不出来，先记下
    这个位置（见 SuspectedCut）；技能和离场识别出来以后，解释不了的在那个位置列一个核对型待确认项（见 jumpcut.py）。
  只有画面突变、HUD 读数连续的，是技能特效、弹窗一类，不算跳剪。没有画面整体突变的费用跳涨准入时不看（技能也会立即
  回费），技能、撤退返还和关卡机制都解释不了的同样列为核对型待确认项（见 jumpcut.py）。
  击杀数先去掉误读（见 _without_kills_misreads）。
"""

import itertools
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, TypeVar

from maavideo2copilot.analyze.deploy import Sample, card_change, remaining_change
from maavideo2copilot.analyze.screen import BATTLE_SCREENS, Card, Screen
from maavideo2copilot.analyze.video import UnsupportedVideo

_BREAK = 1.0  # 两个对局之间的中断（含转场）要超过这么长（秒）
_MARGIN = 0.5  # 画面状态变化前后这么多秒内的突变，算状态变化造成的
_LOCAL = 10  # 估计正常画面的差异水平时，前后各取多少个扫描帧
_FLOOR = 1.0  # 正常画面差异水平的下限，免得近乎静止的画面把小变化放大成突变
_JUMP_RATIO = 4.0  # 整体差异分数至少是正常水平的这么多倍，才算突变
_JUMP_MIN = 5.0  # 整体差异分数至少这么大（逐像素灰度差的平均值），才算突变
_HUD_JUMP = 2  # 突变前后费用或击杀数一次至少涨这么多，才算 HUD 读数断开
# 部署的迹象（见 _deployed）：拖卡界面最晚在费用变少前多久结束；变少前、后各取多长时间的待部署区卡片和
# “剩余可放置角色”读数。与 deploy.py 找拖卡界面、确认部署时用的时长相同。
_DRAG_GAP = 1.0
_CARDS_BEFORE = 3.0
_CARDS_AFTER = 4.0
_COUNTDOWN_GAP = 0.5  # 费用递减动画中相邻两次读数最长的间隔（秒），降幅按动画走完以后的读数算
_MISREAD = 1.0  # 击杀数读数变大以后这么多秒内，又连续两次读到同一个更小的值，变大的这段读数算误读（秒）
_PAUSE_LEVEL = 0.75  # 常规机位画面的亮度低于本对局中位数的这个比例，算暂停变暗
_EXPLAINING = (Screen.BATTLE_SIDE, Screen.PAUSE)  # 能解释画面突变的画面状态：机位切换、拖卡界面、暂停
TITLE_AFTER_START = 3.0  # 对局开始后开场标题还叠在战斗画面上的时长（秒），标题会在战斗画面上淡出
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
    # 画面中央有“暂停中”字样（见 screen.Reading.paused）：侧视机位扫描时就读；常规机位只在画面变暗的帧上补读
    # （dim_frames），没读的为 None
    paused: bool | None = None
    title: str | None = None  # 读到的关卡代号
    speed_active: bool | None = None  # 常规机位上倍速按钮可点；对局结束后按钮变暗，读不出按钮时为 None
    remaining: int | None = None  # “剩余可放置角色”
    cards: tuple[Card, ...] | None = None  # 待部署区的卡片，只在常规机位读


@dataclass(frozen=True)
class SuspectedCut:
    """可能剪掉了一段的位置，草稿里列为核对型待确认项：观测序列第 before、after 帧之间。准入找的是连杀：画面整体突变、
    击杀数一下子多了 _HUD_JUMP 个以上，费用接得上，又没有画面状态变化可以解释；技能释放、召唤物爆炸也会这样，部署、
    技能和离场识别出来以后再去掉能解释的。cost 为真的是之后找到的解释不了的费用跳涨（都见 jumpcut.py）。"""

    before: int
    after: int
    note: str  # 给用户看的说明
    cost: bool = False


@dataclass(frozen=True)
class Battle:
    """候选对局：first 是第一个战斗帧、end 是结算画面（没有时为最后一个战斗帧）在观测序列里的位置。
    cuts 是准入时在这个对局里找到的可能剪掉了一段的位置（admit 填写）。"""

    first: int
    end: int
    cuts: tuple[SuspectedCut, ...] = ()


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
    """把观测序列切分成候选对局：在转场（中断超过 _BREAK 秒）和结算处切开，战斗画面上出现下一关的开场标题时
    也切开（见 _next_stage）。"""
    battles: list[Battle] = []
    first = last = None  # 当前对局的第一个、最后一个战斗帧
    transition = False  # 当前对局最后一个战斗帧之后出现过转场
    for k, f in enumerate(frames):
        if f.screen in BATTLE_SCREENS:
            if first is not None and transition and seconds(f.time - frames[last].time) > _BREAK:
                battles.append(Battle(first, last))
                first = None
            elif first is not None and (start := _next_stage(frames, first, k)) is not None:
                battles.append(Battle(first, max(j for j in range(first, start) if frames[j].screen in BATTLE_SCREENS)))
                first = start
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


def _next_stage(frames: Sequence[AdmissionFrame], first: int, k: int) -> int | None:
    """连续几关剪在一起、下一关的开场标题直接叠在战斗画面上（或者只隔着一小段黑场）时，下一关第一个战斗帧的位置；
    不是时返回 None。

    第 k 帧是战斗画面、击杀数是 0，离当前对局开始已经超过 TITLE_AFTER_START 秒（不是当前对局自己的开场标题）；
    这一帧、或者紧挨在它前面的转场画面上 _TITLE_GAP 秒内读到了关卡代号；而且击杀数归零了：往前连着的击杀数为 0 的
    战斗帧（不超过 _TITLE_GAP 秒，下一关的画面可能比标题早出现一两帧）之前，当前对局最后一次读到的击杀数大于 0。
    要求击杀数归零，免得战斗中偶尔把画面上的字读成关卡代号就切开。"""
    f = frames[k]
    if f.kills != 0 or seconds(f.time - frames[first].time) <= TITLE_AFTER_START:
        return None
    gap = itertools.takewhile(lambda j: frames[j].screen not in BATTLE_SCREENS, range(k - 1, first, -1))
    if not any(frames[j].title is not None and seconds(f.time - frames[j].time) <= _TITLE_GAP for j in (k, *gap)):
        return None
    start = k
    while (
        start - 1 > first
        and frames[start - 1].screen in BATTLE_SCREENS
        and frames[start - 1].kills == 0
        and seconds(f.time - frames[start - 1].time) <= _TITLE_GAP
    ):
        start -= 1
    before = next(
        (frames[j].kills for j in range(start - 1, first - 1, -1) if frames[j].kills is not None),
        None,
    )
    return start if before is not None and before > 0 else None


def _dim(frames: Sequence[AdmissionFrame], battle: Battle) -> float | None:
    inside = range(battle.first, battle.end + 1)
    levels = [frames[k].level for k in inside if frames[k].screen == Screen.BATTLE and frames[k].level is not None]
    return statistics.median(levels) * _PAUSE_LEVEL if levels else None


def dim_frames(frames: Sequence[AdmissionFrame], battle: Battle) -> list[int]:
    """对局里明显比本对局常规机位画面暗的常规机位帧（观测序列里的位置）：可能是暂停，要再看画面中央有没有暂停字样。"""
    dim = _dim(frames, battle)
    return [
        k
        for k in range(battle.first, battle.end + 1)
        if dim is not None
        and frames[k].screen == Screen.BATTLE
        and frames[k].level is not None
        and frames[k].level < dim
    ]


def mark_pauses(frames: Sequence[AdmissionFrame], battle: Battle, side: bool = True) -> list[AdmissionFrame]:
    """把对局里的暂停帧标为暂停：常规机位明显比本对局常规机位画面暗的算，补读过暂停字样的（paused 不为 None）还要
    读到字样才算（暗色地图上画面暗不一定是暂停）；side 为真时侧视机位（点开单位或拖卡以后又暂停，面板还开着）画面
    中央读到“暂停中”字样的也算。"""
    inside = range(battle.first, battle.end + 1)
    dim = _dim(frames, battle)

    def paused(f: AdmissionFrame) -> bool:
        if f.screen == Screen.BATTLE:
            return dim is not None and f.level is not None and f.level < dim and f.paused is not False
        return side and f.screen == Screen.BATTLE_SIDE and bool(f.paused)

    return [replace(f, screen=Screen.PAUSE) if k in inside and paused(f) else f for k, f in enumerate(frames)]


def opening_problem(frames: Sequence[AdmissionFrame], battle: Battle) -> str | None:
    """没拍到开局时返回原因：第一个战斗帧上击杀数不是 0，或者开场标题里没读到关卡代号。没读到开场标题时，
    第一个战斗帧上场上有干员也算没拍到开局；读到了开场标题，开局就已经拍到了，检测框不再单独作为理由
    （检测器偶尔会把开场淡入的暗帧、像血条的场景误认成干员）。"""
    f = frames[battle.first]
    if f.operators is None:
        raise ValueError(f"{f.time} 秒的第一个战斗帧没有检测场上的干员")
    titled = bool(opening_titles(frames, f))
    if titled and f.kills != 0:
        return f"没拍到对局开局：对局的第一个战斗帧（{clock(f.time)}）上击杀数是 {f.kills}；开局时应该是 0"
    if not titled and (f.kills != 0 or f.operators != 0):
        return (
            f"没拍到对局开局：对局的第一个战斗帧（{clock(f.time)}）上击杀数是 {f.kills}，"
            f"场上检测到 {f.operators} 名干员；开局时两者都应该是 0"
        )
    if not titled:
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


def _explained(frames: Sequence[AdmissionFrame], battle: Battle, p: int, k: int, ended: int | None) -> bool:
    """第 p、k 帧之间的突变能用画面状态变化解释：落在对局开头的淡入里，或者前后 _MARGIN 秒内有侧视机位
    （机位切换、拖卡界面）或暂停，或者在对局结束（ended，见 _ended）前 _MARGIN 秒以后。读不出 HUD 的帧不算解释。"""
    before, after = frames[p].time, frames[k].time
    if seconds(before - frames[battle.first].time) <= _MARGIN:
        return True
    if ended is not None and seconds(frames[ended].time - after) <= _MARGIN:
        return True
    j = p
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


def _cost_break(frames: Sequence[AdmissionFrame], battle: Battle, p: int, k: int) -> str | None:
    """第 p、k 帧之间费用对不上时，返回给用户看的说明：一次涨至少 _HUD_JUMP 点（自然回费在相邻扫描帧之间通常不超过
    1 点），或者变少了、读数里却没有部署的迹象（见 _deployed）。读不出的读数不算对不上。"""
    before, after = frames[p], frames[k]
    if before.cost is None or after.cost is None:
        return None
    if after.cost - before.cost >= _HUD_JUMP:
        return f"费用从 {before.cost} 变成 {after.cost}"
    if after.cost < before.cost and not _deployed(frames, battle, p, k):
        return f"费用从 {before.cost} 变成 {after.cost}，读数里却没有拖卡界面、待部署区卡片变化这类部署的迹象"
    return None


def _deployed(frames: Sequence[AdmissionFrame], battle: Battle, p: int, k: int) -> bool:
    """第 p、k 帧之间费用变少能用部署解释：变少前 _DRAG_GAP 秒内有侧视机位画面（拖卡界面），或者待部署区里费用和
    降幅对得上的那张卡发生了变化（见 deploy.card_change），或者“剩余可放置角色”减 1。

    这里只有扫描读数：很快的拖卡可能落在两张扫描帧之间，所以卡片变化和剩余可放置角色单独出现也算。部署识别之后还要
    逐帧找拖卡界面、再确认，准入不等它的结果。"""
    drop = frames[p]
    before = [f for f in frames[battle.first : p + 1] if seconds(drop.time - f.time) <= _CARDS_BEFORE]
    if any(f.screen == Screen.BATTLE_SIDE and seconds(drop.time - f.time) <= _DRAG_GAP for f in before):
        return True
    after = [f for f in frames[k : battle.end + 1] if seconds(f.time - frames[k].time) <= _CARDS_AFTER]
    low, last = frames[k].cost, frames[k]  # 费用递减动画走完以后的读数
    for f in after[1:]:
        if f.cost is None:
            continue
        if f.cost >= low or seconds(f.time - last.time) > _COUNTDOWN_GAP:
            break
        low, last = f.cost, f
    cards = next((f.cards for f in reversed(before) if f.cards is not None), None)
    if any(card_change(cards, f.cards, drop.cost - low) is not None for f in after):
        return True

    def sample(f: AdmissionFrame) -> Sample:
        return Sample(f.index, f.time, f.screen, f.cost, f.remaining, f.cards)

    return remaining_change([sample(f) for f in before], [sample(f) for f in after]) == -1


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


def _previous(frames: Sequence[AdmissionFrame], battle: Battle, k: int) -> tuple[int, str] | None:
    """和第 k 帧（常规机位）比较的前一帧，以及两帧之间的画面怎样整体突变；没有整体突变时返回 None。

    前一帧也是常规机位时，看整体差异分数是不是远高于前后正常画面的水平。两帧之间隔着读不出 HUD 的帧、其中有转场
    （黑场）时，画面变黑又恢复，本身就是整体突变：比较这段空档前最后一个常规机位帧。只隔着读不出 HUD 的帧、没有
    黑场的（技能特效挡住了 HUD），不比较。"""
    f = frames[k]
    if frames[k - 1].screen == Screen.BATTLE:
        if f.change < _JUMP_MIN:
            return None
        ratio = f.change / _normal_change(frames, battle, k)
        return (k - 1, f"画面突变，变化是前后正常画面的 {ratio:.1f} 倍") if ratio >= _JUMP_RATIO else None
    p = k - 1  # 空档里可能有淡入淡出时变暗、被标成暂停的帧
    while p > battle.first and frames[p].screen in (Screen.OTHER, Screen.TRANSITION, Screen.PAUSE):
        p -= 1
    gap = range(p + 1, k)
    if frames[p].screen != Screen.BATTLE or not any(frames[j].screen == Screen.TRANSITION for j in gap):
        return None
    return p, f"画面变黑又恢复（中间 {seconds(f.time - frames[p].time):g} 秒）"


HiddenSide = Callable[[int, int], bool]  # hidden_side(a, b)：视频第 a 到第 b 帧（含两端）里有没有侧视机位的画面


def _window(frames: Sequence[AdmissionFrame], battle: Battle, p: int, k: int) -> tuple[int, int]:
    """第 p、k 帧之间的突变要逐帧补看的范围（视频帧号，含两端）：从 p 之前 _MARGIN 秒以内最远的扫描帧，到 k 之后的
    下一张扫描帧。补看找的是能解释这次突变的面板：面板在突变之前或之间（110121 的点选面板在 p 之前、淡出造成突变），
    或者紧接着 k 出现（k 是镜头移向单位、面板还没出来的过渡帧）。更晚的面板和这次突变无关，不算。
    已扫描到的侧视机位仍按 _explained 的前后各 _MARGIN 秒（里程碑 1 的口径，在评估视频上校准过）。"""
    lo = p
    while lo > battle.first and seconds(frames[p].time - frames[lo - 1].time) <= _MARGIN:
        lo -= 1
    return frames[lo].index, frames[min(k + 1, battle.end)].index


def _sudden_changes(
    frames: Sequence[AdmissionFrame], battle: Battle, hidden_side: HiddenSide | None = None
) -> tuple[str | None, tuple[SuspectedCut, ...]]:
    """对局里画面整体突变、又不能用画面状态解释的地方：有强依据时返回拒收的原因，否则返回可能剪掉了一段的位置。
    击杀数回退也是强依据。frames 里的暂停应已标出（mark_pauses）。
    扫描帧解释不了、又有依据（强或弱）的突变，用 hidden_side 逐帧补看突变前后没扫描的帧（范围见 _window）：其中有
    侧视机位（点开场上单位、很快的拖卡）时，突变由画面状态变化解释，不算依据。部署识别之后照样逐帧找拖卡界面，补看
    只决定准入，不决定部署。没有给 hidden_side 时只看扫描帧。"""
    frames = _without_kills_misreads(frames, battle)
    ended = _ended(frames, battle)
    cuts = []
    for k in range(battle.first + 1, battle.end + 1):
        f = frames[k]
        if f.screen != Screen.BATTLE or (sudden := _previous(frames, battle, k)) is None:
            continue
        p, how = sudden
        if _explained(frames, battle, p, k, ended):
            continue
        span = f"{clock(frames[p].time)}–{clock(f.time)} 之间{how}"
        cost = _cost_break(frames, battle, p, k)
        before = frames[p].kills
        kills = before is not None and f.kills is not None and f.kills - before >= _HUD_JUMP
        if (cost is None and not kills) or (hidden_side is not None and hidden_side(*_window(frames, battle, p, k))):
            continue
        if cost is not None:
            return f"有跳剪：{span}，{cost}，不是机位切换、暂停或拖卡造成的", ()
        cuts.append(SuspectedCut(p, k, f"{span}，击杀数从 {before} 变成 {f.kills}，前后没有机位切换、暂停或拖卡"))
    regression = _kills_regression(frames, battle)
    return (regression, ()) if regression is not None else (None, tuple(cuts))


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


def assess(
    frames: Sequence[AdmissionFrame], battle: Battle, hidden_side: HiddenSide | None = None
) -> tuple[str | None, tuple[SuspectedCut, ...]]:
    """候选对局不受支持的原因（受支持时为 None），以及对局里可能剪掉了一段的位置。第一个战斗帧上应已检测干员数量。
    hidden_side 见 _sudden_changes。"""
    problem = opening_problem(frames, battle)
    # 突变判断只把常规机位的暂停标出来：侧视机位本身就能解释突变，标成暂停反而会让 _previous 越过它往前找
    return (
        (problem, ())
        if problem is not None
        else _sudden_changes(mark_pauses(frames, battle, side=False), battle, hidden_side)
    )


def admit(
    frames: Sequence[AdmissionFrame],
    count_operators: Callable[[int], int],
    choice: int | None = None,
    hidden_side: HiddenSide | None = None,
) -> Battle:
    """确定要处理的对局，返回时带上对局里可能剪掉了一段的位置（Battle.cuts）。

    count_operators(k) 检测观测序列第 k 帧场上的干员数量，只对需要判定的对局调用。choice 是 --battle 给的编号
    （从 1 开始）。指定了对局时只判定这一个；没有指定时，只有一个对局就判定它，有多个对局就列出每个对局。
    hidden_side 逐帧补看扫描帧之间的画面（见 _sudden_changes）。
    不受支持时抛出 UnsupportedVideo，需要指定对局或编号不存在时抛出 BattleChoiceNeeded。
    """
    battles = split_battles(frames)
    if not battles:
        raise UnsupportedVideo(NO_BATTLE)

    def judged(battle: Battle) -> tuple[str | None, tuple[SuspectedCut, ...]]:
        measured = list(frames)
        measured[battle.first] = replace(frames[battle.first], operators=count_operators(battle.first))
        return assess(measured, battle, hidden_side)

    if (choice is None and len(battles) == 1) or (choice is not None and 1 <= choice <= len(battles)):
        battle = battles[(choice or 1) - 1]
        reason, cuts = judged(battle)
        if reason is not None:
            raise UnsupportedVideo(reason)
        return replace(battle, cuts=cuts)
    raise BattleChoiceNeeded(
        [BattleSummary(n, frames[b.first].time, frames[b.end].time, judged(b)[0]) for n, b in enumerate(battles, 1)],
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
