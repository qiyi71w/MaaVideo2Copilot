"""技能就绪、释放与后续证据：部署识别之后，看点选场上单位和场上单位头顶的技能就绪标记。

- 点选场上单位（DeployFinder.selects 读画面）：作者点开场上的单位时，画面切到侧视机位，左侧出现这名单位的信息面板，
  单位周围出现菱形和技能、撤退按钮。它和拖卡部署的区别是没有费用骤降、面板来自场上的单位：不属于任何一次部署的
  那段侧视机位画面，面板上的名字对得上这时还在场上的部署（见 associate），才算点选了这名单位。点选时镜头会移到
  被点开的单位上（评估视频上不同格子的单位，菱形都在画面同一处），菱形的位置因此定不了格子。
- 技能就绪标记：手动触发的技能点满以后，场上单位头顶出现黄色菱形的就绪标记。用 MAA 判断技能好了没有的同一个模型
  （skill_ready_cls.onnx）在常规机位的扫描帧上逐个单位判断，裁图的位置也和 MAA 相同：格心向左 28、向上 140 像素起
  64×64 的方块（见 marker_box）；有的单位标记偏低，再往下裁一处（见 marker_boxes）。模型分三类：就绪（READY）、没有标记（IDLE）、标记换成深色（ACTIVE，评估视频上
  手动释放以后技能生效期间是这样）。就绪标记会闪，一两秒里有一秒左右读成没有，相隔不超过 _READY_GAP 秒的就绪
  读数连成一段（见 ready_spans）。自动触发的技能没有就绪标记。
- 释放（见 skill_events）：手动技能要点开单位、点技能按钮才放，释放以后就绪标记消失。按画面上的依据判断：
  - 就绪的一段里有这名单位的点选，点选以后标记消失（或者换成深色），这次点选就是释放，释放时刻取面板消失的时刻。
    点开以后标记还在（最后一次就绪读数比面板消失晚 _RELEASE_LAG 秒以上）的点选没有放技能，可能还有充能时除外：
    那时看不出点没点技能，记为拿不准的点选。
  - 会直接给费用的技能，点开以后费用随即跳升（见 cost_jumped），算一次释放，读没读到就绪标记都一样。同一次跳升
    只算给它之前最后一次点开的给费技能单位，接连点开了两名时前一名不算（见 _cost_releases）。
  - 放出来以后会立即多出召唤物卡的技能（例如望的三技能），又没读到就绪标记的点选，面板消失以后待部署区随即多出
    召唤物卡（见 token_jumped），算一次释放：面板只开了一会儿（不到 READY_LOOK，没去读 READY）的，或者面板上读到过
    READY 的。面板开够 READY_LOOK 却没读到 READY 的不算（技能没就绪，放不了）。依据同给费技能，也只算给多出之前
    最后一次点开的这类单位（见 _token_releases）。
  - 没读到就绪标记（被挡住、或者标记整段落在扫描帧之间）的点选，点开以后接连读到深色标记、点开以前没有的，
    也算一次释放：不是技能正在生效时点开看看。
  - 点开的面板常常整段落在两张扫描帧之间、逐帧也没找到。没有释放的点选时，标记消失以后单位还在场上：接着读到
    深色标记（技能生效）的算释放；只是消失、没有别的依据的，按可能放了算、要核对（ReleaseBasis.VANISHED）。
  - 接连读到深色标记（见 active_onsets）、前后又没有已经算上的释放：就绪标记和点开都落在扫描帧之间，也算一次释放。
    哪些深色标记段算释放先看游戏数据的技能机制（见 mechanics）：技力回不满时不可能又放了一次，会自己再次生效的技能
    （过载、替身干员）在上一次的持续时间里再出现的不算，段长和持续时间对得上的算；说不准时按画面上的就绪读数。
  - 没读到就绪标记、点开后也看不到直接后果的点选，按技能机制技能早该又好了（离上一次读到就绪、确定的释放、深色标记
    持续得够长的拿不准的释放或部署，超过最长持续时间加最慢回满）的，就绪标记没读到不说明技能没好（标记没画出来、
    或者读不出）：看不出放没放，按放了算、要核对（ReleaseBasis.UNSEEN，见 overdue）。
  - 撤退的点选、单位离场时标记消失都不算释放。撤退和被打倒时“剩余可放置角色”加 1，读得出时按它判断单位还在
    不在（技能特效可能让检测框一时框不到单位），读不出时看检测框（见 DeployFinder.left_after、stays）。
  - 中间只有读不到的帧、没读到标记不在的两段就绪是同一段：标记没有被看到消失过。
  - 面板上技能按钮显示 STOP 的点选：技能正在持续，不是释放。之后技能结束（见 skill_stops）的是提前结束技能。
- 后续证据（见 revise）：之后点开同一名单位时面板上再读到的名字和几技能、攻击范围高亮给出的朝向，
  部署后常规机位检测框持续框到的格子，以及就绪标记（手动技能才有）都用来修正部署时拿不准的读数，修正以后草稿再
  按阈值决定要不要列待确认项。
格子都按部署识别用的同一份 StageGeometry 换算（见 deploy.py）。
"""

import functools
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
import onnxruntime as ort

from maavideo2copilot.analyze.identity import Identity
from maavideo2copilot.analyze.ocr import session_options
from maavideo2copilot.analyze.screen import DRONE, Card
from maavideo2copilot.draft import DEFAULT_THRESHOLDS
from maavideo2copilot.draft.compiler import Thresholds, uncertainty
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    Evidence,
    Flag,
    ReleaseBasis,
    SkillEvent,
    SkillInfo,
    SkillStop,
    SkillTrigger,
    UnitKind,
    UnitSelect,
)

Tile = tuple[int, int]
Region = tuple[int, int, int, int]  # (x0, y0, x1, y1)

READY, IDLE, ACTIVE = "ready", "idle", "active"
_CLASSES = (ACTIVE, IDLE, READY)  # 模型输出的顺序（MAA 的 c、n、y）
_MARKER_MOVE = (-28, -140, 64, 64)  # 就绪标记的裁图相对格心的位置和大小（MAA 的 BattleSkillReady.rectMove）
# 有的单位头顶的标记比 MAA 的裁图位置低：评估视频上稀音的标记低 12–30 像素，MAA 的裁图只框到标记上沿和上面关卡格子的
# 红框，读成没有标记。再往下这么多像素裁一次，两处有一处读到就绪就算就绪（见 merge_marker_reads）
_MARKER_LOW = 12
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_MIN_PROB = 0.6  # 最可能的一类至少有这么大的概率，才算读出了；否则这一帧按读不到处理

_READY_GAP = 1.6  # 两次就绪读数相隔不超过它（秒），算同一段就绪：标记闪烁时最长约 1.2 秒读成没有
_READY_MIN = 2  # 一段就绪至少要有这么多次就绪读数，只读到一次的是误读
_SELECT_LEAD = 0.3  # 点选最早可以比第一次就绪读数早这么久（秒）：标记出现在两张扫描帧之间
_RELEASE_LAG = 0.6  # 释放以后标记还会留一会儿（评估视频上约 0.3 秒）：点选开始不晚于最后一次就绪读数加这么久
# 点中单位的那一下标记就可能先读不到，面板随后才出现（评估视频上早 0.2 秒，例如 110131 遥、109558 凛御银灰）：
# 标记消失最早可以比点选开始早这么久，仍算点开以后消失
_TAP_LEAD = 0.4
_ACTIVE_WITHIN = 3.0  # 点选结束或标记消失以后这么多秒内读到深色标记，算技能生效
# 没有点选、只凭深色标记判断释放时，至少要读到这么多次（评估视频上技能生效期间是一连串深色读数，单独一次是误读）
_ACTIVE_MIN = 2
_COST_JUMP = 3  # 相邻两次费用读数一下子多了这么多点，算给费技能放出来了（自然回费在相邻扫描帧之间不超过 1 点）
_COST_GAP = 1.0  # 这两次费用读数最多相隔多久（秒）
_COST_WITHIN = 1.0  # 点选面板消失以后这么多秒内的跳升才算这次点选放的（评估视频上 0.2 秒左右）
_READABLE = 0.5  # 这名单位在场的常规机位扫描帧里，至少有这么多比例读得到标记位置，才算看得出放没放过技能
# 点选面板开着超过这么久（视频秒）才找技能按钮什么时候显示 READY（见 analyze.deploy 的 _read_select）：更短的点选
# 不会在慢放里等过子弹时间的界线（后期加速到 3 倍以内的视频也一样）
READY_LOOK = 0.5
# 待部署区的召唤物卡（职业图标是召唤物图标）一下子多出一张，或者数量合计多了这么多，算技能放出了召唤物：召唤物离场
# 退回待部署区的卡一次只多 1 个
_TOKEN_JUMP = 2
# 点开以前这么久（秒）以内的待部署区读数都拿来比，取其中最多的：待部署区整排一帧没读出（0 张）又读出来不算多出（校准
# 集上这样的“多出”约占一半）。面板消失以后的两次读数也最多相隔这么久
_TOKEN_GAP = 1.0
_TOKEN_WITHIN = 1.0  # 面板消失以后这么多秒内多出的召唤物卡才算这次点选放的（评估视频上 0.2 秒左右）


def marker_box(center: tuple[float, float]) -> Region:
    """格心在 center 的场上单位，头顶就绪标记的裁图区域。"""
    dx, dy, w, h = _MARKER_MOVE
    x, y = round(center[0]) + dx, round(center[1]) + dy
    return x, y, x + w, y + h


def marker_boxes(center: tuple[float, float]) -> tuple[Region, Region]:
    """头顶就绪标记的两处裁图区域：MAA 的位置（marker_box）和往下 _MARKER_LOW 像素。"""
    x0, y0, x1, y1 = marker_box(center)
    return (x0, y0, x1, y1), (x0, y0 + _MARKER_LOW, x1, y1 + _MARKER_LOW)


def merge_marker_reads(main: str | None, low: str | None) -> str | None:
    """两处裁图的读数合成一次读数：有一处读到就绪就是就绪，否则取 MAA 位置的读数（深色标记按 MAA 的位置读得准）；
    MAA 的位置读不到（例如上沿压着顶部击杀数一栏）时取往下一处的读数，不然放过技能以后标记不在也读不出来。"""
    return READY if READY in (main, low) else main if main is not None else low


def overlaps(a: Region, b: Region) -> bool:
    """两个区域 (x0, y0, x1, y1) 有重叠。"""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class SkillReadyClassifier:
    """MAA 的技能就绪分类器（skill_ready_cls.onnx）。预处理和 MAA 一样：裁图放大到 72×72，取中间 64×64，
    按 ImageNet 的均值和方差归一化。"""

    def __init__(self, model):
        self._session = ort.InferenceSession(str(model), session_options(), providers=["CPUExecutionProvider"])

    def __call__(self, frame: np.ndarray, boxes: Sequence[Region]) -> list[str | None]:
        """frame 是 1280×720 的 BGR 画面，boxes 是各单位的标记裁图区域；超出画面的区域、读不准的给 None。"""
        height, width = frame.shape[:2]
        inputs, keep = [], []
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
                continue
            image = cv2.resize(frame[y0:y1, x0:x1], (72, 72), interpolation=cv2.INTER_CUBIC)[4:68, 4:68]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            inputs.append(((rgb - _MEAN) / _STD).transpose(2, 0, 1))
            keep.append(k)
        result: list[str | None] = [None] * len(boxes)
        if not inputs:
            return result
        logits = self._session.run(["output"], {"input": np.stack(inputs).astype(np.float32)})[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        for k, p in zip(keep, probs, strict=True):
            best = int(p.argmax())
            result[k] = _CLASSES[best] if p[best] >= _MIN_PROB else None
        return result


Reading = tuple[float, str | None]  # (视频时间, READY / IDLE / ACTIVE；读不到为 None)


@dataclass(frozen=True)
class Span:
    """一段技能就绪：第一次、最后一次读到就绪标记的时刻，标记消失以后第一次读到别的读数的时刻（到观察结束都没有
    消失时为 None），以及这段里读到就绪的次数。"""

    start: float
    last: float
    end: float | None
    reads: int

    @property
    def certain(self) -> bool:
        """读到就绪的次数够多，不是误读。只读到一次的，要有这名单位的点选佐证（作者一看到标记就点开放了技能）。"""
        return self.reads >= _READY_MIN


def ready_groups(readings: Sequence[Reading], cuts: Sequence[float] = ()) -> list[Span]:
    """就绪读数连成的各段，按时间排列，含只读到一次的段。相隔不超过 _READY_GAP 秒的就绪读数算同一段（标记会闪）；
    隔得再久，中间只有读不到的帧（没有读到标记不在）时也算同一段。cuts 是这名单位各次点选面板消失的时刻：标记一直
    亮着（这一段里还没闪过）、点开以后才读到标记不在的，是放了技能以后重新就绪，不连成一段（娜仁图亚那样技力很快
    回满的技能，前后两段可能只隔一秒）；标记本来就在闪的，点开以后不见一会儿说明不了什么，照常连。"""
    groups: list[list[float]] = []
    absent: list[float] = []  # 上一次就绪读数以后读到标记不在的时刻
    blinked = False  # 这一段里闪过（两次就绪读数之间读到过标记不在）
    for t, c in readings:
        if c is None:
            continue
        if c != READY:
            absent.append(t)
            continue
        if groups:
            last = groups[-1][-1]
            # 空档里第一次读到标记不在要在点选之后：点选以前标记就已经不在的，点开说明不了什么
            cut = not blinked and bool(absent) and any(last - _RELEASE_LAG <= x < t and absent[0] > x for x in cuts)
            if not cut and (t - last <= _READY_GAP or not absent):
                groups[-1].append(t)
                blinked = blinked or bool(absent)
                absent = []
                continue
        groups.append([t])
        absent = []
        blinked = False
    spans = []
    for times in groups:
        later = [t for t, c in readings if t > times[-1] and c is not None]
        ready_again = any(t > times[-1] and c == READY for t, c in readings)
        gone = ready_again or (later and later[-1] - times[-1] > _READY_GAP)
        end = next((t for t, c in readings if t > times[-1] and c not in (None, READY)), None)
        spans.append(Span(times[0], times[-1], end if gone else None, len(times)))
    return spans


def ready_spans(readings: Sequence[Reading]) -> list[Span]:
    """确实出现过的就绪段：至少读到 _READY_MIN 次就绪（只读到一次的段可能是误读，见 Span.certain）。"""
    return [s for s in ready_groups(readings) if s.certain]


# 标记状态变化处逐帧补看没扫描到的点选（见 lookback_windows）：从变化前一次读数以前 _LOOK_BACK 秒（释放以后标记还会留
# 一会儿）到变化后一次读数以后 _LOOK_AFTER 秒（标记可能在点开之前就读不到了，面板可能只出现一两帧）；两次读数隔得
# 再久（中间读不到），也只往回看到变化后一次读数以前 _LOOK_MAX 秒，解码只放在变化附近
_LOOK_BACK = 0.8
_LOOK_AFTER = 0.4
_LOOK_MAX = 2.0


def lookback_windows(readings: Sequence[Reading], selects: Sequence[UnitSelect]) -> list[tuple[float, float]]:
    """这名单位头顶标记状态变化处要逐帧补看的时间段（视频秒，按时间排列）。状态变化是相邻两次读得出的读数之间
    就绪变成别的（标记消失或换成深色），或者别的变成深色（技能生效开始）。selects 是已经找到的这名单位的点选：
    补看段里已经有点选的不再看。相互重叠的补看段合并成一段。"""
    seen = [(t, c) for t, c in readings if c is not None]
    windows: list[tuple[float, float]] = []
    for (t0, c0), (t1, c1) in itertools.pairwise(seen):
        if not (c0 == READY and c1 != READY or c1 == ACTIVE and c0 != ACTIVE):
            continue
        a, b = round(max(t0 - _LOOK_BACK, t1 - _LOOK_MAX), 3), round(t1 + _LOOK_AFTER, 3)
        if any(s.end >= a and s.start <= b for s in selects):
            continue
        if windows and a <= windows[-1][1]:
            windows[-1] = (windows[-1][0], b)
        else:
            windows.append((a, b))
    return windows


def readable(readings: Sequence[Reading]) -> bool:
    """这名单位在场时，读得到标记位置的扫描帧够多，看得出放没放过技能。"""
    return bool(readings) and sum(c is not None for _, c in readings) >= _READABLE * len(readings)


def _skill_numbers(event: DeployEvent) -> set[int]:
    """几技能的候选；没有候选时是这名干员的全部技能。"""
    return {c.value for c in event.skill} or {s.number for s in event.skills}


def _possible(event: DeployEvent, trigger: SkillTrigger) -> list[SkillInfo]:
    numbers = _skill_numbers(event)
    return [s for s in event.skills if s.number in numbers and s.trigger == trigger]


def _agreed(values: Iterable[bool]) -> bool | None:
    values = set(values)
    return values.pop() if len(values) == 1 else None


def multi_charge(event: DeployEvent) -> bool:
    """这次部署可能带着能充能不止一次的手动技能：放一次以后就绪标记可能还在。"""
    return any(s.charges > 1 for s in _possible(event, SkillTrigger.MANUAL)) or not event.skills


def cost_jumped(costs: Sequence[tuple[float, int]], select: UnitSelect) -> float | None:
    """点开以后费用随即跳升的时刻：面板出现以后、消失以后 _COST_WITHIN 秒以内，相邻两次费用读数（相隔不超过
    _COST_GAP 秒）一下子多了至少 _COST_JUMP 点，之后两次读数也没有回落（不是误读）。没有时为 None。
    costs 是按时间排列的 (视频时间, 费用) 读数。"""
    for k in range(1, len(costs)):
        (t0, c0), (t1, c1) = costs[k - 1], costs[k]
        if not select.start <= t1 <= select.end + _COST_WITHIN or t1 - t0 > _COST_GAP or c1 - c0 < _COST_JUMP:
            continue
        if all(c >= c1 - 1 for _, c in costs[k + 1 : k + 3]):
            return t1
    return None


TokenRead = tuple[float, int, int]  # (视频时间, 待部署区召唤物卡的张数, 这些卡的数量合计)


def token_read(time: float, cards: Sequence[Card]) -> TokenRead:
    """一张常规机位扫描帧上待部署区的召唤物卡（召唤物和关卡装置都是召唤物图标）：张数和数量合计（没有数量角标、
    或角标读不出的卡算 1 个）。"""
    drones = [c for c in cards if c.role == DRONE]
    return time, len(drones), sum(c.count if c.count is not None else 1 for c in drones)


def token_jumped(tokens: Sequence[TokenRead], select: UnitSelect) -> tuple[TokenRead, TokenRead] | None:
    """点开以后待部署区随即多出召唤物卡：和点开以前 _TOKEN_GAP 秒以内的读数（取卡的张数、数量合计最多的）比，
    面板消失以后 _TOKEN_WITHIN 秒以内的一次读数和紧接着的下一次读数（相隔不超过 _TOKEN_GAP 秒，不是一帧误读）都多出了
    召唤物卡：卡多了一张，或者数量合计多了 _TOKEN_JUMP 个以上。返回 (点开以前的读数, 多出召唤物卡的那次读数)，点开以前
    的一次取张数、数量合计最多的（一样多时取最晚的），证据图用；点开以前这段时间没有读数、或者没有多出时为 None。
    tokens 是按时间排列的 token_read 读数。"""
    before = [r for r in tokens if select.start - _TOKEN_GAP <= r[0] < select.start]
    if not before:
        return None
    cards, total = max(r[1] for r in before), max(r[2] for r in before)

    def more(r: TokenRead) -> bool:
        return r[1] > cards or r[2] >= total + _TOKEN_JUMP

    after = [r for r in tokens if r[0] > select.end]
    for a, b in itertools.pairwise(after):
        if a[0] > select.end + _TOKEN_WITHIN:
            break
        if b[0] - a[0] <= _TOKEN_GAP and more(a) and more(b):
            return max(before, key=lambda r: (r[1], r[2], r[0])), a
    return None


def _active(readings: Sequence[Reading], start: float, end: float, least: int = 1) -> bool:
    """start 以后、end 以前（含）至少读到 least 次深色标记（技能生效）。"""
    return sum(c == ACTIVE and start < t <= end for t, c in readings) >= least


_ACTIVE_GAP = 3.0  # 两次深色读数相隔不超过它（秒）、中间又没有就绪读数，算同一次技能生效（中间可能被界面或机位挡住）
# 之前没读到就绪标记的深色读数段，至少要有这么多次（约 2 秒）才算放了技能（放下时落地动画会误读一两次）
_ACTIVE_LONG = 10
# 拿技能机制（持续时间、技力回满时间）比较生效段时的余量（游戏秒）：扫描帧的间隔、标记被挡住的头尾、游戏时钟的误差
_MECHANICS_SLACK = 2.0


@dataclass(frozen=True)
class Mechanics:
    """一次部署可能带的手动技能的机制（几技能没定时合并各候选，见 mechanics）：持续的游戏秒数、技力回满要的游戏秒数
    （都是区间，有一个候选说不准就是 None），以及放过以后会不会自己再次生效（有一个候选会就算）。"""

    duration: tuple[float, float] | None
    recharge: tuple[float, float] | None
    reactivates: bool


def _span(values: Sequence[tuple[float, float] | None]) -> tuple[float, float] | None:
    if not values or any(v is None for v in values):
        return None
    return min(v[0] for v in values if v), max(v[1] for v in values if v)


def mechanics(event: DeployEvent) -> Mechanics | None:
    """这次部署可能带的手动技能的机制（游戏数据技能表，见 resources.Skill）；没有手动技能的候选时为 None。"""
    manual = _possible(event, SkillTrigger.MANUAL)
    if not manual:
        return None
    return Mechanics(
        _span([s.duration for s in manual]), _span([s.recharge for s in manual]), any(s.reactivates for s in manual)
    )


def active_onsets(
    readings: Sequence[Reading], mech: Mechanics | None = None, game: Callable[[float], float] = lambda t: t
) -> list[float]:
    """看得出是放了技能的技能生效段的开始时刻。深色读数连成段（相隔不超过 _ACTIVE_GAP 秒、中间没有就绪读数），
    至少读到 _ACTIVE_MIN 次（单独一次是误读）。先按技能机制（mech，游戏数据；game 把视频时间换成游戏时钟）判断：
    - 离上一次算上的释放太近、技力不可能回满（短于最短的持续时间加最短的回满时间）的段，不是又放了一次；
    - 会自己再次生效的技能（过载、替身干员），落在上一次释放可能的持续时间里的段，是技能自己再次生效；
    - 段的长短和技能的持续时间对得上，算一次释放（会自己再次生效的技能除外：分不出是不是自己生效）。
    机制说不准的情况按画面：这名单位的第一段，前面读到过就绪标记、或者够长（_ACTIVE_LONG，放下就好了、马上放掉）
    就算；之后的段，上一段以后要至少读到 _READY_MIN 次就绪才算。"""
    runs: list[tuple[int, list[float]]] = []  # (这段之前、上一段以后读到就绪的次数, 各次深色读数的时刻)
    ready = 0  # 上一次深色读数以后读到就绪的次数
    for t, c in readings:
        if c == READY:
            ready += 1
        elif c == ACTIVE:
            if runs and not ready and t - runs[-1][1][-1] <= _ACTIVE_GAP:
                runs[-1][1].append(t)
            else:
                runs.append((ready, [t]))
            ready = 0
    onsets: list[float] = []
    seen = False
    for before, times in runs:
        if len(times) < _ACTIVE_MIN:
            continue
        start = times[0]
        if onsets and mech is not None and _too_soon(game(start) - game(onsets[-1]), mech):
            seen = True
            continue
        length = game(times[-1]) - game(start)
        fits = (
            mech is not None
            and not mech.reactivates
            and mech.duration is not None
            and mech.duration[0] - _MECHANICS_SLACK <= length <= mech.duration[1] + _MECHANICS_SLACK
        )
        first = not seen and (before or len(times) >= _ACTIVE_LONG)
        if first or fits or before >= _READY_MIN:
            onsets.append(start)
        seen = True
    return onsets


def _too_soon(gap: float, mech: Mechanics) -> bool:
    """上一次释放以后 gap 游戏秒开始的生效段不可能是又放了一次：会自己再次生效的技能还在上一次可能的持续时间里，
    或者技力回不满（短于最短的持续时间加最短的回满时间）。"""
    if mech.duration is None:
        return False
    if mech.reactivates and gap <= mech.duration[1] + _MECHANICS_SLACK:
        return True
    return mech.recharge is not None and gap < mech.duration[0] + mech.recharge[0] - _MECHANICS_SLACK


def _recharged(gap: float, mech: Mechanics) -> bool:
    """上一次释放以后 gap 游戏秒技力可能已经回满、能再放一次：不短于最短的持续时间（说不准时按 0，例如按弹药的技能）
    加最短的回满时间，减 _MECHANICS_SLACK。回满时间说不准时为真。"""
    if mech.recharge is None:
        return True
    least = mech.duration[0] if mech.duration is not None else 0.0
    return gap >= least + mech.recharge[0] - _MECHANICS_SLACK


def overdue(
    readings: Sequence[Reading],
    select: UnitSelect,
    deployed: float,
    released: Sequence[float],
    mech: Mechanics | None,
    game: Callable[[float], float] = lambda t: t,
    effects: Sequence[float] = (),
) -> bool:
    """点开这名单位时，按技能机制技能早该又好了，就绪标记却很久没读到：从上一次读到就绪、上一次确定的释放（released）、
    上一次看得出技能真的生效过的拿不准的释放（effects 是拿不准的释放和深色标记段的开始时刻，从那里起的深色标记要
    持续到最短持续时间减 _MECHANICS_SLACK；只闪一两次的不算，那可能根本没放）或者部署（deployed）起，到点开已经超过
    技能最迟回满的游戏秒数（放过以后按最长持续时间加最慢回满，部署以后只算最慢回满）再加 _MECHANICS_SLACK。这时没读到
    就绪标记不能说明技能没好（标记没画出来、或者读不出），点开后看不到直接后果也就看不出放没放。机制说不准（技力不随
    时间回复、持续时间不定）时为 False。"""
    if mech is None or mech.recharge is None:
        return False
    lasted = [
        t
        for t in effects
        if t < select.start
        and (mech.duration is None or _lasted(readings, t, mech.duration[0] - _MECHANICS_SLACK, game))
    ]
    seen = [t for t, c in readings if c == READY and t < select.start] + [t for t in released if t < select.start]
    seen += lasted
    if seen and max(seen) >= deployed:
        if mech.duration is None:
            return False
        since, longest = max(seen), mech.duration[1] + mech.recharge[1]
    else:
        since, longest = deployed, mech.recharge[1]
    return game(select.start) - game(since) > longest + _MECHANICS_SLACK


def _lasted(readings: Sequence[Reading], start: float, least: float, game: Callable[[float], float]) -> bool:
    """start 起 _ACTIVE_WITHIN 秒内开始的一段深色标记（相隔不超过 _ACTIVE_GAP 秒、中间没有就绪）持续到 least 游戏秒
    以上：技能真的生效过。"""
    first = last = None
    for t, c in readings:
        if t < start or (first is None and t > start + _ACTIVE_WITHIN):
            continue
        if c == READY and first is not None:
            break
        if c == ACTIVE:
            if last is not None and t - last > _ACTIVE_GAP:
                break
            first = t if first is None else first
            last = t
    return first is not None and game(last) - game(first) >= least


def _manual(
    events: list[SkillEvent],
    d: int,
    gives: bool | None,
    span: Span | None,
    released: float | None,
    basis: ReleaseBasis | None,
    select: int | None = None,
    unsure: bool = False,
    items: tuple[Evidence, ...] = (),
) -> None:
    """记下一条手动技能的事件；span 为 None 时没读到就绪标记。"""
    start, end = (span.start, span.end) if span is not None else (None, None)
    events.append(SkillEvent(d, SkillTrigger.MANUAL, start, end, released, gives, select, unsure, items, basis))


def _cost_releases(
    deploys: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    left: Callable[[int], bool],
    present: Callable[[int, float], bool | None],
    costs: Sequence[tuple[float, int]],
) -> set[int]:
    """点开以后费用随即跳升、按给费释放算的点选（selects 的下标）。费用读数是全场共用的，同一次跳升只算给它之前
    最后一次点开的给费技能单位：接连点开同一名单位两次、或者接连点开两名给费技能单位，都只算一次。"""
    jumps: dict[float, int] = {}
    for k, s in enumerate(selects):
        if s.deploy is None or s.stop or left(k):
            continue
        manual = _possible(deploys[s.deploy], SkillTrigger.MANUAL)
        if not manual or not _agreed(m.gives_cost for m in manual):
            continue
        t = cost_jumped(costs, s)
        if t is not None and present(s.deploy, s.end) is not False:
            jumps[t] = k
    return set(jumps.values())


def _token_releases(
    deploys: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    left: Callable[[int], bool],
    present: Callable[[int, float], bool | None],
    tokens: Sequence[TokenRead],
) -> dict[int, tuple[TokenRead, TokenRead]]:
    """点开以后待部署区随即多出召唤物卡、按释放算的点选（selects 的下标）和前后的读数（见 token_jumped）：几技能的
    候选都是放出来会立即多出召唤物卡的手动技能，面板只开了一会儿（不到 READY_LOOK，没去读 READY）或者面板上读到过
    READY。面板开够 READY_LOOK 却没读到 READY 的点选技能没就绪，不看这项依据。待部署区是全场共用的，同一次多出只算给
    它之前最后一次点开的这类单位（同 _cost_releases）。"""
    jumps: dict[float, tuple[int, tuple[TokenRead, TokenRead]]] = {}
    for k, s in enumerate(selects):
        if s.deploy is None or s.stop or left(k) or (s.ready is None and s.end - s.start > READY_LOOK):
            continue
        manual = _possible(deploys[s.deploy], SkillTrigger.MANUAL)
        if not manual or not _agreed(m.gives_token for m in manual):
            continue
        jump = token_jumped(tokens, s)
        if jump is not None and present(s.deploy, s.end) is not False:
            jumps[jump[1][0]] = k, jump
    return dict(jumps.values())


def skill_events(
    deploys: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    readings: Mapping[int, Sequence[Reading]],
    left: Callable[[int], bool] = lambda k: False,
    ready_evidence: Callable[[int, Span], tuple[Evidence, ...]] = lambda d, span: (),
    present: Callable[[int, float], bool | None] = lambda d, t: None,
    costs: Sequence[tuple[float, int]] = (),
    game: Callable[[float], float] = lambda t: t,
    tokens: Sequence[TokenRead] = (),
    token_evidence: Callable[[TokenRead, TokenRead], tuple[Evidence, ...]] = lambda before, after: (),
) -> list[SkillEvent]:
    """技能就绪和释放的事件，按时间排列。readings 是各部署（deployments 的下标）在场时常规机位扫描帧上的标记读数；
    left(k) 说第 k 次点选以后这名单位不在原来的格子上了（撤退）；ready_evidence 给出一段就绪的证据图；present(d, t)
    说 t 以后第 d 次部署的单位还在不在原来的格子上（看不出为 None）；costs 是 (视频时间, 费用) 读数；game 把视频时间
    换成游戏时钟（技能机制按游戏秒比较）；tokens 是常规机位扫描帧上待部署区召唤物卡的读数（见 token_read），
    token_evidence(before, after) 给出按召唤物卡认出的释放前后两次读数的待部署区证据图，接在点选的证据后面。面板上
    技能按钮显示 STOP 的点选（技能正在持续）不是释放，提前结束技能另见 skill_stops。规则见模块说明。"""
    events: list[SkillEvent] = []
    by_cost = _cost_releases(deploys, selects, left, present, costs)
    by_token = _token_releases(deploys, selects, left, present, tokens)
    for d, event in enumerate(deploys):
        auto = _possible(event, SkillTrigger.AUTO)
        if auto:
            events.append(
                SkillEvent(d, SkillTrigger.AUTO, event.video_time, None, None, _agreed(s.gives_cost for s in auto))
            )
        manual = _possible(event, SkillTrigger.MANUAL)
        gives = _agreed(s.gives_cost for s in manual)
        rs = readings.get(d, ())
        ours = [(k, s) for k, s in enumerate(selects) if s.deploy == d]
        mine = [(k, s) for k, s in ours if not left(k) and not s.stop]
        retreats = [s for k, s in ours if left(k)]
        spans = ready_groups(rs, [s.end for _, s in mine])
        add = functools.partial(_manual, events, d, gives)
        used: set[int] = set()  # 已经归给一段就绪的点选：一次点选只算一次释放

        for span in spans:
            near = [(k, s) for k, s in mine if corroborates(s, span) and k not in used]
            # 标记在点开以后才消失的点选才可能是释放；点开时看了一眼、标记还在的不是（撤退的那次点选已经剔除）
            gone = [(k, s) for k, s in near if span.last <= s.end + _RELEASE_LAG]
            # 标记消失的时刻（span.end）也要在点开以后（容许点中那一下早 _TAP_LEAD 秒），点开以前就不见了的不算
            vanished = [(k, s) for k, s in gone if span.end is not None and span.end > s.start - _TAP_LEAD]
            released, basis = None, None
            if span.end is not None and vanished:
                released, basis = vanished[-1], ReleaseBasis.SELECT
            elif active := [(k, s) for k, s in gone if _active(rs, s.end, s.end + _ACTIVE_WITHIN)]:
                # 点开以前读到就绪、点开以后标记换成深色：就绪标记随点开消失，看到了按技能的直接后果。点开以后标记
                # 还留了 _RELEASE_LAG 秒以上的点选不算，之后的深色只能按下面推断的释放记
                released, basis = active[0], ReleaseBasis.SELECT
            elif cost := [(k, s) for k, s in near if k in by_cost]:
                released, basis = cost[-1], ReleaseBasis.COST
            if not span.certain and released is None:
                continue  # 只读到一次就绪、又没有点开放技能佐证的，按误读处理
            items = ready_evidence(d, span)
            if released is not None:
                k, s = released
                used.add(k)
                add(span, s.end, basis, k, items=items + s.evidence)
            unsure = [(k, s) for k, s in near if (k, s) != released] if multi_charge(event) else []
            for k, s in unsure:
                used.add(k)
                add(span, None, ReleaseBasis.SELECT, k, True, items + s.evidence)
            if released is not None or unsure:
                continue
            if span.end is None or any(corroborates(s, span) for s in retreats):
                add(span, None, None, items=items)  # 标记一直在，或者是撤退时随单位消失：没有释放
                continue
            stays = present(d, span.end)
            if stays is False:
                add(span, None, None, items=items)  # 单位离场了（撤退的点选没扫到、或者被打倒）
            elif _active(rs, span.last, span.last + _ACTIVE_WITHIN, _ACTIVE_MIN):
                # 换成深色但逐帧补看也没找到点开：按放了算，要核对（技能也可能自己又生效了）
                add(span, span.end, ReleaseBasis.ACTIVE, unsure=True, items=items)
            else:
                # 标记消失、没看到点开或生效的画面：单位还在场上时按放了算，看不出在不在时不算；都要核对
                add(span, span.end if stays else None, ReleaseBasis.VANISHED, unsure=True, items=items)
        # 不在任何一段就绪里的点选（没读到就绪标记，例如标记被挡住、或者整段落在扫描帧之间）：给费技能点开后费用
        # 跳升，面板只开了一会儿的点选点开后多出召唤物卡，或者点开以后开始一段看得出是放了技能的深色标记（见
        # active_onsets），算一次释放。离已经算上的释放不到 _ACTIVE_WITHIN 秒的是同一次（同一次点开被读成前后两次
        # 点选）。都没有、但技能早该又好了却很久没读到就绪标记的（见 overdue），看不出放没放
        mech = mechanics(event)
        onsets = active_onsets(rs, mech, game) if manual else []
        done = [e.released for e in events if e.deploy == d and e.released is not None]
        for k, s in mine:
            if any(corroborates(s, span) for span in spans) or any(abs(s.end - t) <= _ACTIVE_WITHIN for t in done):
                continue
            if k in by_cost:
                add(None, s.end, ReleaseBasis.COST, k, items=s.evidence)
            elif k in by_token:
                # 技力不可能回满时多出的召唤物卡是按了 STOP（剩余弹药返还成召唤物）、STOP 又没读出来：不算释放
                earlier = [t for t in done if t < s.end]
                if mech is not None and earlier and not _recharged(game(s.end) - game(max(earlier)), mech):
                    continue
                add(None, s.end, ReleaseBasis.TOKEN, k, items=s.evidence + token_evidence(*by_token[k]))
            elif any(s.start < o <= s.end + _ACTIVE_WITHIN for o in onsets):
                # 点开以后开始一段深色标记，但点开以前没读到就绪：没看到按技能的直接后果（标记消失、费用跳升），
                # 也可能只是点开看了看、技能自己生效。按放了算，要核对
                add(None, s.end, ReleaseBasis.ACTIVE, k, True, s.evidence)
            elif overdue(
                rs,
                s,
                event.video_time,
                [e.released for e in events if e.deploy == d and e.released is not None and not e.unsure],
                mech,
                game,
                [*onsets, *(e.released for e in events if e.deploy == d and e.unsure and e.released is not None)],
            ):
                add(None, s.end, ReleaseBasis.UNSEEN, k, True, s.evidence)
            else:
                continue
            done.append(s.end)
        # 其余看得出是放了技能的深色标记段、前后又没有已经算上的释放：逐帧补看也没找到点开（例如刚放下技能就好了、
        # 马上放掉）。按放了算，释放时刻取第一次读到深色标记；要核对：技能机制说不准的时候，技能自己再次生效和作者
        # 又放了一次分不出来
        for onset in onsets:
            near = any(t - _RELEASE_LAG <= onset <= t + _ACTIVE_WITHIN for t in done)
            # 技能机制说这时不可能又放了一次（技力回不满、或者是技能自己再次生效）的不算
            earlier = [t for t in done if t < onset]
            if not near and not (mech is not None and earlier and _too_soon(game(onset) - game(max(earlier)), mech)):
                add(None, onset, ReleaseBasis.ACTIVE, unsure=True)
                done.append(onset)
    return sorted(events, key=lambda e: (e.released or e.ready_start or 0.0, e.deploy))


def skill_stops(
    deploys: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    readings: Mapping[int, Sequence[Reading]],
    left: Callable[[int], bool] = lambda k: False,
) -> list[SkillStop]:
    """提前结束技能：点开场上干员时面板上技能按钮显示 STOP（技能正在持续），这次点选不是撤退，面板消失以后
    （标记还会留 _RELEASE_LAG 秒）_ACTIVE_WITHIN 秒内、下一次点开以前，这名干员头顶也没有接着读到技能生效的深色标记
    （_ACTIVE_MIN 次以上）。还接着读到的是点开看了看、没有按。按时间排列。"""
    stops = []
    for k, s in enumerate(selects):
        if not s.stop or s.deploy is None or left(k) or not operator_deploy(deploys[s.deploy]):
            continue
        until = min([s.end + _ACTIVE_WITHIN, *(n.start for n in selects[k + 1 :] if n.start > s.end)])
        if _active(readings.get(s.deploy, ()), s.end + _RELEASE_LAG, until, _ACTIVE_MIN):
            continue
        stops.append(SkillStop(s.deploy, k, s.evidence))
    return stops


def corroborates(select: UnitSelect, span: Span) -> bool:
    """点选落在一段就绪的时间里：最早比第一次就绪读数早 _SELECT_LEAD 秒，最晚比最后一次就绪读数晚 _RELEASE_LAG 秒。"""
    return select.end >= span.start - _SELECT_LEAD and select.start <= span.last + _RELEASE_LAG


def _left_before(deploys: Sequence[DeployEvent], d: int, when: float) -> bool:
    """第 d 次部署的单位在 when 以前已经离场：同一格在它之后、when 以前又部署了别的单位（同 ready_readings 的口径）。"""
    tile = deploys[d].location[0].value if deploys[d].location else None
    return tile is not None and any(
        e.video_time < when and e.location and e.location[0].value == tile for e in deploys[d + 1 :]
    )


def associate(
    deploys: Sequence[DeployEvent], when: float, name: str, thresholds: Thresholds = DEFAULT_THRESHOLDS
) -> list[int]:
    """点选（when 时刻，面板上最可能的名字 name）可能对应的部署：when 以前部署、这时还在场上（见 _left_before）的单位里，
    最可能的名字就是 name 的；没有时，名字拿不准、候选里有 name 的。干员同一时刻在场上只有一个，名字对得上的几次
    部署里取最后一次（之前的撤退没认出来）；召唤物和关卡装置可以有几个同名的同时在场，几个都对得上时全部返回，
    调用方不猜是哪一个。"""
    on = [d for d, e in enumerate(deploys) if e.video_time < when and not _left_before(deploys, d, when)]
    top = [d for d in on if deploys[d].name and deploys[d].name[0].value == name]
    if top:
        return top[-1:] if all(operator_deploy(deploys[d]) for d in top) else top
    return [
        d for d in on if uncertainty(deploys[d].name, thresholds.name) and any(c.value == name for c in deploys[d].name)
    ]


@dataclass(frozen=True)
class SelectRead:
    """一次点选读到的内容：面板上的身份（见 Identifier.identify）和对外的点选事件。"""

    select: UnitSelect
    identity: Identity


_SEEN_SHARE = 0.6  # 部署后检测框框到某个候选格的常规机位画面至少占这么多
_SEEN_OTHER = 0.1  # 其他候选格最多被框到这么多
FOLLOW_UP = 0.95  # 后续证据定下来的取值的把握
# 只有攻击范围高亮、没有朝向箭头时预填的朝向把握：低于朝向的待确认阈值，仍然提问（评估视频上高亮单独错过一次）
_HIGHLIGHT_ONLY = 0.6


def _certain(candidates: tuple[Candidate, ...], threshold) -> bool:
    return bool(candidates) and not uncertainty(candidates, threshold)


def revise(
    event: DeployEvent,
    reads: Sequence[SelectRead],
    seen: Mapping[Tile, float],
    skill_infos: Callable[[Identity], tuple[SkillInfo, ...]],
    roster: Sequence[str],
    manual_seen: bool = False,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> DeployEvent:
    """用这个对局的后续证据修正一次部署里拿不准的字段（判定顺序的第 1 步，见 ADR-0003）：
    - 名字：之后点开这名单位时面板上的名字读得准，换成它（连同类别、职业、几技能和技能）；
    - 几技能：点选面板上的技能名读得准，换成它；就绪标记出现过（manual_seen，只有手动技能有）时，去掉自动触发
      和被动的候选；
    - 格子：部署后常规机位的检测框持续框到一个候选格（seen：各候选格被框到的画面比例）、别的候选格几乎没有；
    - 朝向：点选时攻击范围高亮给出的朝向和部署时最可能的朝向一致，就定下这个朝向。不一致时不改：评估视频上高亮
      偶尔会和箭头给出不同的方向，两边各错过一次，分不出谁对，仍由用户确认。部署时一个朝向候选都没有时，高亮给出的
      朝向作为预填候选（把握 _HIGHLIGHT_ONLY，仍然提问）。
    读得准的字段不改。用到的点选面板写进证据。"""
    notes: list[Evidence] = []
    if uncertainty(event.name, thresholds.name) or Flag.NOT_IN_ROSTER in event.flags:
        named = next((r for r in reads if _certain(r.identity.name, thresholds.name)), None)
        if named is not None:
            i = named.identity
            flags = (event.flags - {Flag.NOT_IN_ROSTER}) | i.flags(roster)
            event = replace(
                event,
                name=i.name,
                kind=i.kind,
                role=i.role,
                skill=i.skill,
                skills=skill_infos(i),
                flags=flags,
            )
            notes += named.select.evidence
    if uncertainty(event.skill, thresholds.skill):
        skilled = next((r for r in reads if _certain(r.select.skill, thresholds.skill)), None)
        if skilled is not None:
            event = replace(event, skill=skilled.select.skill)
            notes += skilled.select.evidence
        elif manual_seen and event.skills:
            manual = {s.number for s in event.skills if s.trigger == SkillTrigger.MANUAL}
            kept = [c for c in event.skill if c.value in manual] or [Candidate(n, 1.0) for n in sorted(manual)]
            total = sum(c.confidence for c in kept)
            if kept and len(kept) < len(event.skill or event.skills):
                event = replace(event, skill=tuple(Candidate(c.value, round(c.confidence / total, 3)) for c in kept))
    if uncertainty(event.location, thresholds.location) and seen:
        best = max(seen, key=seen.__getitem__)
        others = [v for t, v in seen.items() if t != best]
        if seen[best] >= _SEEN_SHARE and all(v <= _SEEN_OTHER for v in others):
            event = replace(event, location=(Candidate(best, FOLLOW_UP),))
    if not event.direction_free and not event.direction and operator_deploy(event):
        faced = next((r for r in reads if r.select.direction is not None), None)
        if faced is not None:
            event = replace(event, direction=(Candidate(faced.select.direction, _HIGHLIGHT_ONLY),))
            notes += faced.select.evidence
    elif not event.direction_free and event.direction and uncertainty(event.direction, thresholds.direction):
        top = max(event.direction, key=lambda c: c.confidence).value
        faced = next((r for r in reads if r.select.direction == top), None)
        if faced is not None:
            event = replace(event, direction=(Candidate(top, FOLLOW_UP),))
            notes += faced.select.evidence
    extra = tuple(dict.fromkeys(e for e in notes if e not in event.evidence))
    return replace(event, evidence=event.evidence + extra) if extra else event


def operator_deploy(event: DeployEvent) -> bool:
    """确定是干员的部署：只有这样的部署才有技能用法。"""
    return bool(event.name) and [c.value for c in event.kind] == [UnitKind.OPERATOR]
