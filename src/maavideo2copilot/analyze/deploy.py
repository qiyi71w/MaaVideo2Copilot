"""部署识别：费用骤降、拖卡界面和三种确认信号互相印证，并给出部署格子的候选。

- 费用骤降：低帧率扫描里费用变少，而且下一次读数仍然低于骤降前；逐帧读取找到骤降的那一帧，作为部署时刻。费用数字
  减少时有一小段递减动画，扫描可能读到中间值，紧接着一路变小的几次读数算同一次骤降。
- 拖卡界面：骤降之前出现过侧视机位（左侧有信息面板，页签只有「特性」的也算），或者找到了朝向选择 UI。
- 确认信号，任一成立即可，干员、召唤物和关卡装置都一样：
  - 检测器：骤降之后的常规机位画面里，候选格上检测到了单位；
  - 待部署区卡片：费用和降幅对得上的那张卡，拖卡前后数量角标减少、进入冷却或者卡片消失（见 card_change）；
  - 剩余可放置角色：拖卡前后减 1。
  有拖卡界面和骤降、却没有任何确认时，仍然算部署，加上“未确认”标记，草稿里列为操作型待确认项。
  剩余可放置角色加 1 是否定信号：部署不会让它增加。这时检测器看到的单位不算确认。
- 没有费用骤降的部署（0 费单位；费用封顶在 99、或者部署时返还费用的单位）：一段拖卡界面之后，待部署区里 0 费的卡，
  或者费用和面板名字对得上的卡发生变化，就算一次部署，降幅按 0 处理；剩余可放置角色加 1 时不算。
- 点开预置在地图上的关卡装置（tokenInsts，例如指挥终端）放技能，也有侧视机位和费用骤降，但不是部署：
  面板名字是预置装置、又不是任何可部署单位的名字时不算部署；其他情况见 DeployFinder._preplaced_verdict。
自动出现的单位（望的跟子、维什戴尔的魂灵之影）没有拖卡界面，也不扣费，不会形成部署。

名字、类别和几技能读拖卡时左侧的信息面板（见 identity.py）。
格子的证据，按优先次序：朝向选择 UI 的中心在侧视机位下离哪个投影格心最近；部署后常规机位的检测框；放下那一刻
常规机位画面上哪个格子变了（拖卡前和放下后的画面逐格比较，见 _drop_tiles）。检测框确认了某个格子时，其他格子的
把握降低；召唤物和关卡装置的检测框落在放下前后没有变化的格子上、别的格子却变了时，不用这个检测框。
候选只取当时没有被占用的格子；干员认得准时还要求格子类型和干员能放置的位置对得上（见
Operator.tile_positions），召唤物和关卡装置只要求在地图内（望的三技能能把棋子放到不可部署的地面上）。
朝向看朝向选择 UI 最后一段出现的各帧（见 direction.py）。
格子按部署时的视角换算（见 StageGeometry.at）：移镜以后用移动后的视角；移动后的视角估不出来时，按这段里各次部署的
朝向选择 UI 推测几种可能的视角（见 camera.shift_hypotheses），各视角下的候选按可能性合并，格子一律列为待确认项。
"""

import itertools
import math
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np

from maavideo2copilot.analyze import evidence
from maavideo2copilot.analyze.camera import Placement, Shift, shift_hypotheses
from maavideo2copilot.analyze.detector import Box, OperatorDetector, nearest_tile, occupied_tiles
from maavideo2copilot.analyze.direction import (
    DEFAULT_DIRECTION_THRESHOLDS,
    DirectionJudgement,
    highlight_direction,
    highlight_scores,
    judge_direction,
)
from maavideo2copilot.analyze.direction_ui import DirectionUi, find_direction_ui
from maavideo2copilot.analyze.identity import COST_ABOVE, COST_BELOW, Identifier, Identity
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.projection import tile_centers
from maavideo2copilot.analyze.screen import (
    COST_REGION,
    DEPLOY_HIGHLIGHT,
    DRONE,
    PANEL_LEVEL_REGION,
    REMAINING_REGION,
    Card,
    PanelText,
    Screen,
    ScreenReader,
    deploy_highlight,
)
from maavideo2copilot.analyze.skills import (
    FOLLOW_UP,
    READY_LOOK,
    SelectRead,
    associate,
    marker_box,
    marker_boxes,
    merge_marker_reads,
    operator_deploy,
    overlaps,
    token_read,
)
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH, UnsupportedVideo, Video
from maavideo2copilot.draft import DEFAULT_THRESHOLDS
from maavideo2copilot.draft.compiler import uncertainty
from maavideo2copilot.observation import (
    Candidate,
    CardRead,
    DeployEvent,
    DeploySignals,
    Direction,
    Doubt,
    Evidence,
    Flag,
    Unit,
    UnitKind,
    UnitSelect,
)
from maavideo2copilot.resources import BUILDABLE_POSITIONS

Tile = tuple[int, int]

_NOT_DEPLOY = "not-deploy"  # _preplaced_verdict：点开的是预置装置，不算部署
_UNSURE = "unsure"  # _preplaced_verdict：分不清是部署还是点开预置装置，保留部署并列删除候选
_POSITION_LOOK = 4.0  # 按名字的动作开始以前最多往前看这么久的常规机位画面，判断自己移动的单位在哪一格（秒）
_POSITION_FRAMES = 4  # 最多看几张

_DRAG_LOOKBACK = 20.0  # 往前找拖卡界面的最长时间（秒）
_DRAG_GAP = 1.0  # 拖卡界面最晚在骤降前多久结束（秒）
_BEFORE = 3.0  # 拖卡之前取多长时间的常规机位画面判断格子占用（秒）
_VACATED_FRAMES = 3  # 拖卡前最后这么多张常规机位画面上都没框到、又看到剩余可放置角色加 1，算格子已经空了
_AFTER = 4.0  # 骤降之后取多长时间的常规机位画面确认干员出现（秒）
_UI_MARGIN = 0.5  # 从拖卡开始前多久起找朝向选择 UI（秒）
_UI_RUN_GAP = 5  # 朝向选择 UI 连续出现时允许缺的帧数
_SIGMA = 15.0  # 朝向选择 UI 中心与投影格心距离的容差（像素）
_FREE_DISTANCE = 25.0  # 距离在这以内不降低把握
_UNCONFIRMED = 0.2  # 检测器没有确认的格子，把握乘以这个系数
_DETECTOR_ONLY = 0.85  # 没找到朝向选择 UI、只靠检测器时的最高把握
_MIN_CONFIDENCE = 0.01
_COUNTDOWN_GAP = 0.5  # 费用递减动画中相邻两次读数最长的间隔（秒）；扫描每 0.2 秒一帧，中间读不出一帧也连得上
_SETTLE = 0.4  # 放下以后过这么久，画面回到常规机位、单位落地，再拿来和拖卡前比较（秒）
_BASE_LEAD = 0.3  # 和放下后比较的那张常规机位画面至少比拖卡界面早这么久，避开机位切换（秒）
_LANDED_FRAMES = 3  # 放下以后取几张常规机位画面比较格子上的变化；变化要在每一张上都在，走过的敌人不算
_DROP_MIN = 12.0  # 格子上的平均灰度变化至少这么大，才算放下单位的证据
_DROP_NOISE = 8.0  # 全部格子变化的中位数超过它时，前后两张画面整体变了（机位、特效），不用这项证据
_DROP_SPREAD = 10.0  # 两个格子的变化相差这么多，把握相差 e 倍
_DROP_CANDIDATES = 5
_DROP_ONLY = 0.85  # 只有放下时刻的画面变化时，格子候选的把握合计；低于草稿的待确认阈值，格子列为待确认项
_PATCH = 0.3  # 比较格子变化的范围：格心左右各取相邻格心间距的这么多倍，向上取两倍（单位立在格子上方）
# 一次点选最多读几帧信息面板（大约，按均匀间隔取）。逐帧找点选时只记帧号，要用的画面按帧号重新读，内存不随面板开着的
# 时长增长（面板可能开着几分钟）
_SELECT_PANELS = 6
# 看攻击范围高亮时最多在几帧里找朝向选择界面（均匀间隔取）；找到界面的各帧都投票，每帧当场算出分数，不留画面
_HIGHLIGHT_SCAN = 40
_SELECT_NAME = 0.5  # 点选面板上最可能的名字至少有这么大的把握，才拿它对场上的部署
_SELECT_SPLIT = 0.1  # 两张侧视机位画面之间隔着至少这么久的常规机位画面，算两次点选（秒）
# 最可能的名字把握不够时，把握不低于它这么多倍的名字都算“差不多像”，其中只有一个在场上时对到这个单位
_SELECT_CLOSE = 0.8
_STOP_FRAMES = 3  # 一次点选最多在几帧面板上找技能按钮的 STOP
_SEEN_SPAN = 20.0  # 部署的格子拿不准时，往后最多看多长时间的检测框（秒）
_SEEN_FRAMES = 8  # 往后看的检测框最多取几张画面
# 放下以后过这么久开始看头顶的就绪标记（秒），跳过费用骤降那一帧：放下时就已就绪的技能（初始技力不低于技力消耗）
# 可能随即放掉，标记只在放下后的一两张扫描帧上。落地动画里的误读只读到一次时要有点选佐证，不会单独算一段就绪
_READY_SETTLE = 0.1
_LEAVE_AFTER = 2.0  # 点选以后这么多秒内看单位还在不在（秒）
# 常规机位上挡住就绪标记的界面：顶部击杀数一栏、右上角的倍速和暂停按钮、右下角的费用和剩余可放置角色
_HUD = ((440, 0, 840, 75), (1040, 0, 1280, 100), (1150, 480, 1280, 600))
NO_DIRECTION_UI_NOTE = "没找到朝向选择 UI：这是部署前最后一张侧视机位画面，朝向需要对照视频确认"
NO_DIRECTION_UI_FREE_NOTE = "没找到朝向选择 UI：这是部署前最后一张侧视机位画面"
NO_DIRECTION_UI_UNIT_NOTE = (
    "部署前没有朝向选择界面：这是部署前最后一张侧视机位画面；召唤物和关卡装置没有朝向选择时朝向写“无”"
)
FREE_DIRECTION_NOTE = "这名干员的攻击范围在四个方向旋转下完全相同，技能和天赋也和朝向无关，朝向不影响执行，不用确认"
_KIND_NAMES = {UnitKind.OPERATOR: "干员", UnitKind.SUMMON: "召唤物", UnitKind.DEVICE: "关卡装置"}


@dataclass(frozen=True)
class Sample:
    """低帧率扫描中的一帧。"""

    index: int
    time: float
    screen: Screen
    cost: int | None
    remaining: int | None = None  # “剩余可放置角色”
    cards: tuple[Card, ...] | None = None  # 待部署区的卡片，只在常规机位读


@dataclass(frozen=True)
class CameraSegment:
    """移镜以后的一段视角：从帧 start 起，相机在地图平面上平移了 shift（见 camera.Shift）。移动后的视角估不出来时
    shift 为 None，hypotheses 是推测的几种平移，由 DeployFinder 在识别这一段的部署之前补上（见 camera.shift_hypotheses）。
    从 start 到 settled 之前（不含）是移镜的过程：最后一张移镜前的画面之后、新视角稳定下来之前，这时的视角说不准。"""

    start: int
    time: float  # 移镜前最后一张常规机位画面的视频时间
    shift: Shift | None
    hypotheses: tuple[Shift, ...] = ()
    settled: int | None = None  # 新视角稳定下来的第一帧；None 表示和 start 相同


@dataclass(frozen=True)
class StageGeometry:
    """屏幕坐标和格子之间的换算。normal、side 是开局视角下的投影格心；移镜以后的视角由 segments 描述，
    按时间取当时的换算用 at。"""

    tiles: list[list[dict]]
    normal: dict[Tile, tuple[float, float]]  # 常规机位的投影格心
    side: dict[Tile, tuple[float, float]]  # 侧视机位的投影格心
    view: Sequence[Sequence[float]] = ()  # 关卡地图的相机位置（StageMap.view），移镜以后重新投影时用
    segments: tuple[CameraSegment, ...] = ()  # 移镜以后的各段视角，按 start 排列
    weight: float = 1.0  # at 给出几种可能的视角时，这一种的可能性
    known: bool = True  # False：移动后的视角估不出来或者正在移镜，这是可能的视角之一，格子要列为待确认项
    moving: bool = False  # True：正在移镜，这是移镜前或移镜后的视角之一
    _cache: dict[Shift, tuple[dict, dict]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def segment(self, index: int) -> CameraSegment | None:
        """帧 index 所在的那段移镜以后的视角；还没有移镜时为 None。"""
        return next((s for s in reversed(self.segments) if s.start <= index), None)

    def at(self, index: int) -> tuple["StageGeometry", ...]:
        """帧 index 时的换算。还没有移镜、或者移动后的视角估出来了时只有一个；移动后的视角估不出来时是推测的几种
        视角（known 为 False，weight 是各自的可能性），调用方按 weight 合并各视角下的结论；还没有推测时为空。
        正在移镜时（见 CameraSegment.settled）是移镜前和移镜后的各种视角，各占一半可能性，known 都为 False、moving
        为 True。"""
        seg = self.segment(index)
        if seg is None:
            return (self,)
        if seg.shift is not None:
            after = (self._shifted(seg.shift, 1.0, True),)
        else:
            after = tuple(self._shifted(s, 1 / len(seg.hypotheses), False) for s in seg.hypotheses)
        if seg.settled is None or index >= seg.settled:
            return after
        before = self.at(seg.start - 1)
        share = 0.5 if before and after else 1.0
        return tuple(self._variant(g, g.weight * share, False, True) for g in (*before, *after))

    def with_hypotheses(self, segment: CameraSegment, hypotheses: Sequence[Shift]) -> "StageGeometry":
        """给估不出视角的那一段补上推测的平移。"""
        changed = replace(segment, hypotheses=tuple(hypotheses))
        return replace(self, segments=tuple(changed if s == segment else s for s in self.segments))

    def _shifted(self, shift: Shift, weight: float, known: bool) -> "StageGeometry":
        if shift not in self._cache:
            self._cache[shift] = tuple(
                tile_centers(self.tiles, self.view, side, FRAME_WIDTH, FRAME_HEIGHT, shift) for side in (False, True)
            )
        normal, side = self._cache[shift]
        return StageGeometry(self.tiles, normal, side, self.view, (), weight, known)

    def _variant(self, geo: "StageGeometry", weight: float, known: bool, moving: bool) -> "StageGeometry":
        return StageGeometry(self.tiles, geo.normal, geo.side, self.view, (), weight, known, moving)

    def deployable(self, positions: frozenset[str] = frozenset()) -> set[Tile]:
        """可部署的格子；给了 position 时，只取格子类型和其中某个 position 对得上的格子。"""
        return {
            (c, r)
            for r, row in enumerate(self.tiles)
            for c, t in enumerate(row)
            if (kinds := BUILDABLE_POSITIONS.get(t.get("buildableType"))) and (not positions or kinds & positions)
        }

    def in_map(self) -> set[Tile]:
        """地图上的全部格子：召唤物和关卡装置的格子只要求在地图内。"""
        return {(c, r) for r, row in enumerate(self.tiles) for c in range(len(row))}


@dataclass(frozen=True)
class CostDrop:
    before: Sample  # 骤降前最后一次读数
    after: Sample  # 骤降后第一次读数
    no_drop: bool = False  # 没有骤降的部署：before 是拖卡界面的最后一帧，降幅按 0 处理

    @property
    def amount(self) -> int:
        """费用降幅。"""
        return 0 if self.no_drop else self.before.cost - self.after.cost


@dataclass(frozen=True)
class CardChange:
    """待部署区里那张卡在部署前后的变化。"""

    note: str  # 给用户看的说明，例如“数量 ×10 → ×9”
    before: Card
    after: Card | None  # 卡片消失时为 None


def _fits(card: Card, amount: int) -> bool:
    """卡片上的费用和这次部署的费用降幅对得上；0 费部署只对 0 费的卡。"""
    if card.cost is None:
        return False
    return card.cost == 0 if amount == 0 else card.cost - COST_BELOW <= amount <= card.cost + COST_ABOVE


def _same_card(before: Card, after: Card) -> bool:
    """部署前后可能是同一张卡：费用都读出来时相同，位置都知道时横向相差不到半张卡。
    费用读不出（None）时只看位置；费用变了（例如被机制改变）时不算同一张卡。"""
    if before.cost is not None and after.cost is not None and before.cost != after.cost:
        return False
    if not any(before.box) or not any(after.box):
        return True
    width = before.box[2] - before.box[0]
    return abs((before.box[0] + before.box[2]) - (after.box[0] + after.box[2])) / 2 <= width / 2


def _pair(was: Sequence[Card], now: Sequence[Card]) -> list[Card | None]:
    """把部署前同一职业图标的卡（从右往左）对应到部署后的卡：卡片右对齐排列，按顺序找下一张可能是同一张的卡，
    中间跳过的是新出现的卡。对应不上的为 None。"""
    result: list[Card | None] = []
    j = 0
    for b in was:
        k = next((k for k in range(j, len(now)) if _same_card(b, now[k])), None)
        result.append(None if k is None else now[k])
        if k is not None:
            j = k + 1
    return result


def card_change(before: Sequence[Card] | None, after: Sequence[Card] | None, amount: int) -> CardChange | None:
    """拖下去的那张卡在部署前后的变化：数量角标减 1、进入冷却或者卡片消失；没读到卡片或看不出变化时返回 None。
    那张卡是部署前费用和降幅对得上的卡（0 费部署时是 0 费的卡），见 changed_card。"""
    return changed_card(before, after, lambda card: _fits(card, amount))


def changed_card(
    before: Sequence[Card] | None, after: Sequence[Card] | None, fits: Callable[[Card], bool]
) -> CardChange | None:
    """部署前 fits 的卡里发生了变化的那张：数量角标减 1、进入冷却或者卡片消失；没读到卡片或看不出变化时返回 None。

    部署前后的卡按职业图标分组、从右往左对应同一张卡（见 _pair）。卡片消失要求这一组的卡在部署后确实变少了、
    而那张卡对应不上：费用读不出或者费用变了的卡还在原处，不算消失。数量只认减 1，一下少了好几张是读错了。
    别的卡的变化（主人部署以后新出现的召唤物卡、费用够了亮起来的卡）不算。"""
    if before is None or after is None:
        return None
    for role in dict.fromkeys(c.role for c in before if fits(c)):
        was = [c for c in before if c.role == role][::-1]
        now = [c for c in after if c.role == role][::-1]
        for b, a in zip(was, _pair(was, now), strict=True):
            if not fits(b):
                continue
            if a is None:
                if len(now) < len(was):
                    return CardChange("卡片消失", b, None)
            elif b.count is not None and a.count is not None and a.count == b.count - 1:
                return CardChange(f"数量 ×{b.count} → ×{a.count}", b, a)
            elif a.cooldown is True and b.cooldown is False:
                return CardChange("进入冷却", b, a)
    return None


def _settled(samples: Sequence[Sample], read: Callable[[Sample], object]) -> Sample | None:
    """放下以后读数稳定下来的那一帧：第一个和下一次读数相同的读数；都不相同时取第一个读到的。"""
    readings = [s for s in samples if read(s) is not None]
    for a, b in itertools.pairwise(readings):
        if read(a) == read(b):
            return a
    return readings[0] if readings else None


def remaining_change(before: Sequence[Sample], after: Sequence[Sample]) -> int | None:
    """拖卡前最后一次和放下后稳定下来的“剩余可放置角色”之差：-1、0 或 +1；差得更多时（读错）当作没读到。
    部署只会让它减 1 或不变，+1 说明这次操作不是部署（例如点开预置装置放技能），是否定信号。"""
    last = next((s.remaining for s in reversed(before) if s.remaining is not None), None)
    settled = _settled(after, lambda s: s.remaining)
    if last is None or settled is None:
        return None
    change = settled.remaining - last
    return change if change in (-1, 0, 1) else None


def side_runs(samples: Sequence[Sample]) -> list[list[Sample]]:
    """连续的侧视机位扫描帧（拖卡界面或点开了场上单位），按时间排列。"""
    runs: list[list[Sample]] = []
    previous = None
    for s in samples:
        if s.screen == Screen.BATTLE_SIDE:
            if previous is not None and previous.screen == Screen.BATTLE_SIDE:
                runs[-1].append(s)
            else:
                runs.append([s])
        previous = s
    return runs


def next_drag(samples: Sequence[Sample], index: int) -> int | None:
    """index 之后下一段侧视机位（中间隔着常规机位画面）的第一帧帧号；没有时为 None。
    0 费部署没有骤降标出放下的时刻：一段侧视机位之后的卡片变化只看到这里为止，之后的变化属于下一段。"""
    battle = False
    for s in samples:
        if s.index <= index:
            continue
        if s.screen == Screen.BATTLE_SIDE and battle:
            return s.index
        battle = battle or s.screen == Screen.BATTLE
    return None


@dataclass(frozen=True)
class _Around:
    """一次拖卡前后的扫描读数。"""

    before: list[Sample]  # 拖卡开始前 _BEFORE 秒内
    settled: list[Sample]  # 放下 _SETTLE 秒以后、_AFTER 秒以内，到 cut 为止

    @property
    def cards_before(self) -> Sample | None:
        return next((s for s in reversed(self.before) if s.cards is not None), None)

    @property
    def cards_after(self) -> Sample | None:
        return _settled(self.settled, lambda s: s.cards)

    def card_change(self, amount: int) -> CardChange | None:
        return self.changed_card(lambda card: _fits(card, amount))

    def changed_card(self, fits: Callable[[Card], bool]) -> CardChange | None:
        before, after = self.cards_before, self.cards_after
        return changed_card(before.cards if before else None, after.cards if after else None, fits)


def around(samples: Sequence[Sample], first: Sample, end: tuple[int, float], cut: int | None) -> _Around:
    """first 是拖卡开始的扫描帧，end 是放下的时刻（帧号, 秒），放下以后的读数用到帧 cut 之前为止。
    0 费部署的发现和确认都用它，时间基准和 cut 都相同。"""
    return _Around(
        [s for s in samples if s.index < first.index and first.time - s.time <= _BEFORE],
        [
            s
            for s in samples
            if s.index > end[0] and _SETTLE <= s.time - end[1] <= _AFTER and (cut is None or s.index < cut)
        ],
    )


def _majority(values: Iterable[bool | None]) -> bool | None:
    """读到的 True 和 False 里多的一方；一样多或都没读到时为 None。"""
    votes = Counter(v for v in values if v is not None)
    return None if votes[True] == votes[False] else votes[True] > votes[False]


def _last_card_icon(icons: Sequence[bool | None]) -> bool | None:
    """没找到朝向选择 UI 时，拖下去的那张卡的面板图标：最后一段连续相同的读数（至少两帧）。
    拖卡前点过同名的另一张卡（例如召唤物 Mon3tr 和干员 Mon3tr）时，前一张卡的图标不算；最后只读到一帧时按多数。"""
    values = [v for v in icons if v is not None]
    if not values:
        return None
    tail = next((k for k in range(len(values) - 1, -1, -1) if values[k] != values[-1]), -1)
    return values[-1] if len(values) - 1 - tail >= 2 else _majority(values)


def blurred(frame: np.ndarray) -> np.ndarray:
    """逐格比较画面变化用的灰度模糊图。"""
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)


def _patch(normal: Mapping[Tile, tuple[float, float]]) -> int:
    """比较格子变化的半宽（像素）：相邻格心（常规机位的投影格心 normal）间距的 _PATCH 倍。"""
    centers = np.array(list(normal.values()))
    if len(centers) < 2:
        return 10
    gaps = np.sqrt(((centers[:, None] - centers[None]) ** 2).sum(-1))
    np.fill_diagonal(gaps, np.inf)
    return max(6, round(float(np.median(gaps.min(axis=1))) * _PATCH))


def tile_boxes(
    normal: Mapping[Tile, tuple[float, float]], shape: tuple[int, ...], hud: Sequence[tuple[int, int, int, int]] = ()
) -> dict[Tile, tuple[slice, slice]]:
    """常规机位上逐格比较画面变化的区域（normal 是这一视角下的投影格心）：格心左右各取 _patch 像素，向上取两倍
    （单位立在格子上方）。被 hud 里的区域（界面）挡住的格子不比较。"""
    height, width = shape[:2]
    r = _patch(normal)
    boxes = {}
    for t, (cx, cy) in normal.items():
        x, y = round(cx), round(cy)
        x0, y0, x1, y1 = max(0, x - r), max(0, y - 2 * r), min(width, x + r), min(height, y + r // 2)
        if (
            x0 < x1
            and y0 < y1
            and not any(x0 < hx1 and hx0 < x1 and y0 < hy1 and hy0 < y1 for hx0, hy0, hx1, hy1 in hud)
        ):
            boxes[t] = (slice(y0, y1), slice(x0, x1))
    return boxes


def _vacated(before: Sequence[set[Tile]], remaining: Sequence[int | None]) -> set[Tile]:
    """拖卡前已经空了的格子：上面的单位被击倒或撤下了。before 是拖卡前各张常规机位画面上框到单位的格子，remaining
    是同一批画面上的“剩余可放置角色”。一个格子最后一次框到以后，又有至少 _VACATED_FRAMES 张画面都没框到，而且
    这之后“剩余可放置角色”的稳定读数加了 1，才算空了：检测框一时框不到单位很常见，只看检测框会把占着的格子放出来。"""
    reads = [(k, r) for k, r in enumerate(remaining) if r is not None]
    stable = [(k, r) for (k, r), (_, r2) in itertools.pairwise(reads) if r == r2]
    rises = [k2 for (_, r1), (k2, r2) in itertools.pairwise(stable) if r2 - r1 == 1]
    vacated = set()
    for t in set().union(*before):
        last = max(k for k, tiles in enumerate(before) if t in tiles)
        if len(before) - 1 - last >= _VACATED_FRAMES and any(k > last for k in rises):
            vacated.add(t)
    return vacated


def _card_name(card: Card) -> str:
    return f"{card.cost} 费" + (f"，×{card.count}" if card.count is not None else "")


def find_cost_drops(samples: Sequence[Sample]) -> list[CostDrop]:
    """在战斗画面的费用读数里找骤降。只出现一次的低读数，以及只出现一次的高读数（误读）都不算。
    费用数字减少时有一小段递减动画（例如 20 → 11 → 2）：相邻读数间隔不超过 _COUNTDOWN_GAP 秒、一路变小的几次读数
    算同一次骤降，否则一次部署会被当成两次。两次真正的部署之间要重新拖卡，费用会停在一个值上，连不成一路变小。"""
    readings = [s for s in samples if s.cost is not None]
    drops = []
    k = 1
    while k < len(readings):
        prev = readings[k - 1]
        if readings[k].cost >= prev.cost:
            k += 1
            continue
        if k >= 2 and readings[k - 2].cost <= readings[k].cost and readings[k - 2].cost < prev.cost:
            k += 1
            continue  # 骤降前那次读数偏高，是误读；先排除它，免得和紧接着的真骤降连成一次
        while (
            k + 1 < len(readings)
            and readings[k + 1].cost < readings[k].cost
            and readings[k + 1].time - readings[k].time <= _COUNTDOWN_GAP
        ):
            k += 1
        cur = readings[k]
        k += 1
        if k < len(readings) and readings[k].cost >= prev.cost:
            continue  # 骤降没有持续，是误读
        drops.append(CostDrop(prev, cur))
    return drops


def _track_card(cards: Sequence[Card], role: str, center: float | None) -> Card | None:
    """一帧里和要找的卡同一职业图标、横向位置最近（相差不到半张卡）的卡；不知道位置时只认这一职业唯一的一张。"""
    same = [c for c in cards if c.role == role]
    if center is None or not any(c.box for c in same):
        return same[0] if len(same) == 1 else None
    near = [(abs((c.box[0] + c.box[2]) / 2 - center), c) for c in same if any(c.box)]
    if not near:
        return None
    distance, card = min(near, key=lambda item: item[0])
    return card if distance <= (card.box[2] - card.box[0]) / 2 else None


def available_since(
    samples: Sequence[Sample], drag_index: int, card: Card | None, paid: int | None, redeploy: bool
) -> Sample | None:
    """拖卡（帧 drag_index 开始）以前，待部署区里这张卡在画面上从什么时候起一直可部署：从拖卡往前逐帧看，费用读数
    不低于卡片上的费用、卡片不在冷却。卡片按职业图标和横向位置往前跟踪（_track_card），费用取那一帧卡片上读到的
    （凛御银灰这样会改待部署区费用的技能以画面为准），读不出时沿用后一帧的、再不行用这次部署的费用降幅 paid。
    返回最后一次不可部署之后的第一帧；一直可部署时是对局第一帧。拖卡前一帧就不可部署（读数矛盾）时为 None。认不出
    是哪张卡时只看费用；这时再部署（redeploy，同名的单位之前部署过，卡片可能在冷却）看不出来，为 None。"""
    if card is None and redeploy:
        return None
    center = (card.box[0] + card.box[2]) / 2 if card is not None and any(card.box) else None
    need = card.cost if card is not None and card.cost is not None else paid
    ok_since: Sample | None = None
    for s in reversed([s for s in samples if s.index < drag_index]):
        state: bool | None = None
        if card is not None and s.cards is not None:
            seen = _track_card(s.cards, card.role, center)
            if seen is not None:
                if any(seen.box):
                    center = (seen.box[0] + seen.box[2]) / 2
                need = seen.cost if seen.cost is not None else need
                state = False if seen.cooldown is True else None
        if state is None and s.cost is not None:
            state = need is None or s.cost >= need
        if state is False:
            return ok_since
        if state:
            ok_since = s
    return ok_since


def tile_candidates(
    center: tuple[float, float], side: dict[Tile, tuple[float, float]], allowed: set[Tile]
) -> list[Candidate[Tile]]:
    """朝向选择 UI 中心附近的格子，按距离给出把握程度。离所有格子都很远时（例如移镜时某种视角下 UI 落在格子外）
    没有候选。"""
    dist = sorted((math.dist(center, side[t]), t) for t in allowed if t in side)
    if not dist:
        return []
    nearest = dist[0][0]
    # 相对最近的格子算权重（归一化后和直接算相同），离得很远时也不会全部下溢成 0
    weights = [(math.exp(-(d**2 - nearest**2) / (2 * _SIGMA**2)), t) for d, t in dist]
    total = sum(w for w, _ in weights)
    factor = 1.0 if nearest <= _FREE_DISTANCE else math.exp(-(((nearest - _FREE_DISTANCE) / _SIGMA) ** 2))
    result = [Candidate(t, round(w / total * factor, 3)) for w, t in weights]
    return [c for c in result if c.confidence >= _MIN_CONFIDENCE]


def last_ui_run(ui: Sequence[tuple[int, DirectionUi]]) -> list[tuple[int, DirectionUi]]:
    """骤降前最后一段连续出现的朝向选择 UI（帧号, UI）；更早的可能是取消掉的另一次拖卡。"""
    run = list(ui[-1:])
    for item in reversed(ui[:-1]):
        if run[0][0] - item[0] > _UI_RUN_GAP:
            break
        run.insert(0, item)
    return run


def final_card(panels: Sequence[tuple[int, PanelText]], run_start: int | None) -> list[tuple[int, PanelText]]:
    """真正拖下去的那张卡的信息面板读数（帧号, 读数）：朝向选择 UI 最后一段出现以后读到的，加上紧挨在这之前、
    名字读得和它们一样的读数（拖动时技能名一栏会换成“拖回中心区域取消”，技能名要从拖动前读）。更早的读数可能是
    点过的别的卡，面板上换过干员。没找到朝向选择 UI 时（run_start 为 None）用全部读数，混了两张卡的干员名会因为
    把握不足列为待确认项。"""
    if run_start is None:
        return list(panels)
    final = [p for p in panels if p[0] >= run_start]
    names = {p[1].name.text for p in final if p[1].name is not None}
    earlier = list(
        itertools.takewhile(
            lambda p: p[1].name is not None and p[1].name.text in names,
            reversed([p for p in panels if p[0] < run_start]),
        )
    )
    return [*reversed(earlier), *final]


@dataclass
class _Window:
    """处理一次费用骤降时逐帧读到的内容。"""

    drop_index: int | None = None
    ui: list[tuple[int, DirectionUi]] = field(default_factory=list)
    ui_frames: dict[int, np.ndarray] = field(default_factory=dict)  # 找到朝向选择 UI 的各帧
    # 检测框按画面记下，换算成格子要看部署时的视角（见 StageGeometry.at）
    before: list[list[Box]] = field(default_factory=list)  # 拖卡前的常规机位画面上的检测框
    before_remaining: list[int | None] = field(default_factory=list)  # 同一批画面上的“剩余可放置角色”
    after: list[tuple[int, list[Box], np.ndarray]] = field(default_factory=list)  # 骤降后：(帧号, 检测框, 画面)
    panels: list[tuple[int, PanelText]] = field(default_factory=list)  # (帧号, 信息面板读数)
    side_frame: tuple[int, np.ndarray] | None = None  # 骤降前最后一张侧视机位画面
    icons: list[tuple[int, bool | None]] = field(default_factory=list)  # (帧号, 信息面板上是不是召唤物图标)
    base: tuple[int, np.ndarray] | None = None  # 拖卡前的常规机位画面，和放下后的画面比较格子上的变化


@dataclass(frozen=True)
class _Seen:
    """DeployFinder._observe 认定的一次部署：画面读数和身份，格子还没有换算。"""

    drop_index: int  # 部署时刻的帧号
    when: float  # 部署时刻的视频时间
    w: _Window
    run: list[tuple[int, DirectionUi]]  # 朝向选择 UI 最后一段出现的各帧
    panels: list[tuple[int, PanelText]]  # 真正拖下去的那张卡的信息面板读数
    readings: _Around
    signals: DeploySignals
    identity: Identity
    change: CardChange | None
    ui_center: tuple[float, float] | None  # 朝向选择 UI 的中心（侧视机位画面上的像素）
    verdict: str | None  # _preplaced_verdict 的结果
    early: list[tuple[int, list[Box], np.ndarray]]  # 刚放下、还不到 _SETTLE 秒的常规机位画面
    landed: list[tuple[int, list[Box], np.ndarray]]  # 放下 _SETTLE 秒以后的几张常规机位画面
    hud: list[tuple[int, int, int, int]]  # 比较格子变化时要避开的 HUD 区域
    drag_from: int  # 拖卡开始的帧号（找不到拖卡开头时是骤降前一帧），见 Deployment.drag


@dataclass(frozen=True)
class Deployment:
    event: DeployEvent
    tile: Tile | None  # 把握最高的格子
    drag: tuple[int, int]  # 这次拖卡从侧视机位出现到放下的帧号（含两端），点选不从这段里找
    card: Card | None = None  # 拖下去的那张卡（部署前的样子）；认不出是哪张卡时为 None


class DeployFinder:
    def __init__(
        self,
        video: Video,
        reader: ScreenReader,
        detector: OperatorDetector,
        geometry: StageGeometry,
        out_dir: Path,
        identifier: Identifier,
        roster: tuple[str, ...],
        devices: Sequence[Unit] = (),
        summons: Callable[[str], Sequence[Unit]] = lambda name: (),
        preplaced: Mapping[Tile, Unit] = MappingProxyType({}),
    ):
        """roster 是编队名单，没拍到编队界面时为空。devices 是本关的关卡装置（tokenCards），summons 按干员名给出
        这名干员的召唤物，preplaced 是预先摆在地图上的关卡装置（tokenInsts，格子 -> 装置）。"""
        self.video = video
        self.reader = reader
        self.detector = detector
        self.geo = geometry
        self.out_dir = out_dir
        self.identifier = identifier
        self.roster = roster
        self.devices = tuple(devices)
        self.summons = summons
        self.preplaced = dict(preplaced)
        self.units: list[Unit] = []  # find 用到的全部召唤物和关卡装置候选
        self.drags: list[tuple[int, int]] = []  # find 找到的各次部署的拖卡帧号范围（见 Deployment.drag）
        self._starts: dict[tuple[int, int], Sample | None] = {}  # _drag_start 的结果，按 (骤降前, 骤降后) 的帧号
        self._drops: list[CostDrop] = []  # find 找到的费用骤降（不含没有骤降的部署候选），见 _drag_start
        # 已经算给某次部署的卡片变化：(拖卡前读卡片的帧号, 变化前的那张卡)。没有骤降的部署不再用它们
        self._claimed: set[tuple[int, Card]] = set()

    def _units(self, owners: Sequence[str]) -> list[Unit]:
        """一次部署可能的召唤物和关卡装置：owners 各自的召唤物，加上本关的关卡装置。"""
        units = list(dict.fromkeys([u for name in owners for u in self.summons(name)] + list(self.devices)))
        self.units = list(dict.fromkeys([*self.units, *units]))
        return units

    def find(self, samples: Sequence[Sample]) -> list[DeployEvent]:
        """samples 是对局内的扫描结果，按时间排列。

        召唤物的候选取编队名单里各干员的召唤物；没拍到编队界面时，识别每次部署时取这个对局在这次部署之前识别出的
        干员的召唤物（召唤物的卡在主人部署以后才出现在待部署区），全部部署识别完以后 units 再补上这个对局识别出的
        全部干员的召唤物，草稿按这个完整的集合判断同名冲突。识别出的干员含没有确认信号的部署：用户可能保留它，
        这时它的召唤物仍然要参与同名判断。
        预填的干员名和这个对局里更早确认部署过的干员相同、这次也有确认信号时，干员离场后又部署了一次：这次部署加上
        “再部署”标记。没有确认信号的同名候选不加，草稿按它没有确认的原因问保留还是删除。召唤物和关卡装置可以反复部署，
        不加这个标记；类别还没定下来的部署、没有确认信号的部署也不算已部署的干员。
        移镜后视角估不出来的一段，在识别它的第一次部署之前先推测视角（见 _guess_views）。

        放下以后的读数用到下一个成立的部署为止：一次卡片变化、剩余可放置角色的变化只确认一次部署。下一个候选是没有
        骤降的拖卡、后来又被否决（例如其实是点开了场上单位）时，它不截断前一次部署：前一次部署没有确认信号的，
        退回提交前的状态，读数放宽到再下一个候选，重新确认一次。
        """
        by_index = {s.index: s for s in samples}
        deployed: list[Tile] = []
        names: dict[str, None] = {}  # 这个对局已部署、确定是干员的名字，按部署顺序
        owners: dict[str, None] = {}  # 这个对局识别出的干员（含没有确认信号的部署），取召唤物用
        events: list[DeployEvent] = []
        self.drags = []
        self._starts = {}
        drops = find_cost_drops([s for s in samples if s.screen in (Screen.BATTLE, Screen.BATTLE_SIDE)])
        self._drops = drops
        dragged = {start.index for d in drops if (start := self._drag_start(d, samples)) is not None}
        self._claimed = self._drop_claims(drops, samples)
        drops = sorted([*drops, *self._no_drop_deploys(samples, dragged)], key=lambda d: d.after.index)

        def cut(k: int) -> int | None:
            return drops[k].after.index if k < len(drops) else None

        def commit(result: Deployment) -> None:
            event = result.event
            name = event.name[0].value if event.name else None
            redeploy = name is None or any(e.name and e.name[0].value == name for e in events)
            since = available_since(samples, result.drag[0], result.card, event.signals.cost_drop, redeploy)
            number = len(events) + 1
            timing = [self._frame_evidence(result.drag[0], f"deploy-{number:02d}-drag.jpg", "开始拖卡（执行）的画面")]
            if since is not None:
                note = "待部署区这张卡变为可部署（不在冷却、费用够）的画面"
                timing.insert(0, self._frame_evidence(since.index, f"deploy-{number:02d}-available.jpg", note))
            event = replace(
                event,
                evidence=(*event.evidence, *timing),
                drag_start=self.video.time(result.drag[0]),
                available=since.time if since is not None else None,
            )
            if name is not None and [c.value for c in event.kind] == [UnitKind.OPERATOR]:
                if Flag.UNCONFIRMED not in event.flags:
                    if name in names:
                        event = replace(event, flags=event.flags | {Flag.REDEPLOY})
                    names[name] = None
                owners[name] = None
            events.append(event)
            self.drags.append(result.drag)
            if result.tile is not None:
                deployed.append(result.tile)

        def snapshot() -> tuple[list, dict, dict, list, list]:
            return list(deployed), dict(names), dict(owners), list(events), list(self.drags)

        def restore(state: tuple[list, dict, dict, list, list]) -> None:
            deployed[:], events[:], self.drags[:] = state[0], state[3], state[4]
            names.clear()
            names.update(state[1])
            owners.clear()
            owners.update(state[2])

        last = None  # 上一个成立的有骤降部署：(drops 下标, 截止它读数的候选下标, 提交前的状态)
        for n, drop in enumerate(drops):
            what = "没有费用骤降的拖卡" if drop.no_drop else "费用骤降"
            print(f"分析{what} {n + 1}/{len(drops)}（{drop.after.time:.1f} 秒）", file=sys.stderr, flush=True)
            state = snapshot()
            units = self._units(self.roster or list(owners))
            self._guess_views(drops, n, samples, by_index, units)
            # 放下后马上点开别的卡或场上单位（又切到侧视机位）不改变待部署区，不截断。
            result = self._examine(drop, samples, by_index, deployed, len(events) + 1, units, cut(n + 1))
            if result is not None:
                commit(result)
                last = None if drop.no_drop else (n, n + 1, state)
                continue
            if last is None or last[1] != n or Flag.UNCONFIRMED not in events[-1].flags:
                continue
            # 被否决的候选不截断前一次部署：读数放宽到下一个候选，重新确认一次
            k, _, before = last
            kept = snapshot()
            restore(before)
            print(f"  被否决的候选不截断前一次部署的读数，重新确认 {drops[k].after.time:.1f} 秒的部署", file=sys.stderr)
            units = self._units(self.roster or list(owners))
            redone = self._examine(drops[k], samples, by_index, deployed, len(events) + 1, units, cut(n + 1))
            if redone is None:
                restore(kept)
                continue
            commit(redone)
            last = (k, n + 1, before)
        self._units(self.roster or list(owners))
        return events

    def _guess_views(
        self,
        drops: Sequence[CostDrop],
        k: int,
        samples: Sequence[Sample],
        by_index: dict[int, Sample],
        units: Sequence[Unit],
    ) -> None:
        """第 k 次骤降落在移动后视角估不出来、还没推测过视角的一段里时，先读一遍这段里的各次部署，按朝向选择 UI 的
        位置推测几种可能的视角（camera.shift_hypotheses），补进 self.geo。移镜过程中的部署（见 CameraSegment.settled）
        可能还是移镜前的视角，不拿来推测。这段里有部署、却推不出任何视角时（例如部署都没有朝向选择界面），格子无从
        换算，这个对局不受支持。"""
        segment = self.geo.segment(drops[k].after.index)
        if segment is None or segment.shift is not None or segment.hypotheses:
            return
        print(f"{segment.time:.1f} 秒移镜后的视角估不出来：先按这以后各次部署的朝向选择界面推测视角", file=sys.stderr)
        claimed = set(self._claimed)
        placements, deploys = [], 0
        for j in range(k, len(drops)):
            if self.geo.segment(drops[j].after.index) != segment:
                break
            cut = drops[j + 1].after.index if j + 1 < len(drops) else None
            seen = self._observe(drops[j], samples, by_index, units, cut)
            if seen is None:
                continue
            deploys += 1
            settled = segment.settled if segment.settled is not None else segment.start
            if seen.ui_center is not None and seen.drop_index >= settled:
                placements.append(Placement(seen.ui_center, frozenset(self._allowed(seen.identity, set()))))
        self._claimed = claimed  # 正式识别时还要用这些卡片变化
        hypotheses = shift_hypotheses(self.geo.tiles, self.geo.view, placements)
        if deploys and not hypotheses:
            raise UnsupportedVideo(
                f"{segment.time:.1f} 秒前后镜头移动了，移动后的视角从画面上估不出来，移动后的部署又推不出视角"
                "（没有朝向选择界面，或者几次部署对不上同一个视角），格子无从换算"
            )
        self.geo = self.geo.with_hypotheses(segment, hypotheses)

    def _allowed(self, identity: Identity, occupied: set[Tile]) -> set[Tile]:
        """这次部署能放的格子：干员要求格子类型对得上，召唤物和关卡装置只要求在地图内；去掉 occupied。"""
        if all(c.value == UnitKind.OPERATOR for c in identity.kind):
            return self.geo.deployable(identity.tile_positions(self.roster)) - occupied
        return self.geo.in_map() - occupied

    def _drop_claims(self, drops: Sequence[CostDrop], samples: Sequence[Sample]) -> set[tuple[int, Card]]:
        """各次费用骤降各自的卡片变化（费用和降幅对得上的那张卡）。一次拖卡中间夹着读不出的画面时，前半段侧视机位
        不属于骤降，它后面看到的卡片变化其实是骤降那次部署的：骤降优先，没有骤降的部署不用这些变化。"""
        claimed = set()
        for k, d in enumerate(drops):
            cut = drops[k + 1].after.index if k + 1 < len(drops) else None
            readings = around(samples, self._drag_start(d, samples) or d.before, (d.after.index, d.after.time), cut)
            if (change := readings.card_change(d.amount)) is not None:
                claimed.add((readings.cards_before.index, change.before))
        return claimed

    def _no_drop_deploys(self, samples: Sequence[Sample], dragged: set[int]) -> list[CostDrop]:
        """没有费用骤降的部署（0 费单位，费用封顶在 99 或部署时返还费用的单位）的候选：不属于任何费用骤降的一段
        侧视机位画面之后，待部署区里 0 费的卡，或者一张读出了费用的卡发生了变化。点开场上单位也会切到侧视机位，
        这样的候选由 _examine 用面板名字、卡片的职业和费用筛掉，已经算给别的部署的卡片变化也不再用。
        卡片变化只看到下一段侧视机位为止（见 around），_examine 确认时用同一份读数。"""
        result = []
        for run in side_runs(samples):
            if run[0].index in dragged:
                continue
            end = run[-1]
            after = next((s for s in samples if s.index > end.index), None)
            cut = next_drag(samples, end.index)
            readings = around(samples, run[0], (end.index, end.time), cut)
            if after is not None and readings.changed_card(lambda card: card.cost is not None) is not None:
                result.append(CostDrop(end, after, no_drop=True))
        return result

    def _drag_start(self, drop: CostDrop, samples: Sequence[Sample]) -> Sample | None:
        """骤降前最后一段连续侧视机位画面的第一帧；这段画面要在骤降前 _DRAG_GAP 秒内结束。
        这段画面和骤降之间隔着常规机位的扫描帧、而骤降前后没扫描的帧里又有侧视机位时，真正的拖卡是那几帧（拖得快，
        落在两张扫描帧之间），前面那段是上一次操作：返回 None。
        一次拖卡只放下一次：这段画面的最后一帧以后（含最后一帧）、这次骤降以前已经有过一次骤降（find 找到的
        _drops，按骤降后的第一次读数算）时，这段拖卡是那次骤降的，这次骤降没有拖卡，也返回 None。放下那一刻画面可能
        还是侧视机位，所以读在最后一帧上的骤降也算；只有骤降后的第一次读数早于最后一帧的（拖卡中途）不算。"""
        key = (drop.before.index, drop.after.index)
        if key not in self._starts:
            start, end, gap = None, None, False
            for s in reversed([s for s in samples if s.index <= drop.before.index]):
                if drop.before.time - s.time > _DRAG_LOOKBACK:
                    break
                if s.screen == Screen.BATTLE_SIDE:
                    start, end = s, end or s
                elif start is not None or drop.before.time - s.time > _DRAG_GAP:
                    break
                else:
                    gap = True
            if start is not None and gap and self._hidden_drag(drop):
                start = None
            if end is not None and any(
                d is not drop and end.index <= d.after.index <= drop.before.index for d in self._drops
            ):
                start = None
            self._starts[key] = start
        return self._starts[key]

    def _hidden_drag(self, drop: CostDrop) -> bool:
        """骤降前后两次读数之间没扫描的帧里有没有侧视机位（左侧有信息面板）。"""
        return any(
            self.reader.side_panel(frame) for _, frame in self.video.frames(drop.before.index + 1, drop.after.index)
        )

    def _read_window(self, drop: CostDrop, drag_start: Sample | None, by_index: dict[int, Sample]) -> _Window:
        """逐帧读一次部署前后的画面。
        扫描帧里没有拖卡界面时（拖卡很快，落在两张扫描帧之间），骤降前一张扫描帧和骤降之间没抽到的帧也看一下
        是不是侧视机位的拖卡界面：每次这样的骤降只多读几帧。
        拖卡前点开过场上单位（侧视机位）、之后又有常规机位画面时，判断格子占用只用之后的画面：作者可能刚把单位撤下。"""
        fps = self.video.fps
        first = (drag_start or drop.before).index
        start = first - round(_BEFORE * fps)
        ui_start = first - round(_UI_MARGIN * fps)
        stop = drop.after.index + round(_AFTER * fps) + 1
        w = _Window()
        stale = 0  # 拖卡前最后一次侧视机位之前的常规机位画面数
        for i, frame in self.video.frames(start, stop):
            sample = by_index.get(i)
            if w.drop_index is None:
                if drop.before.index < i <= drop.after.index:
                    cost = None if drop.no_drop else self.reader.cost(frame)
                    if (cost is not None and cost < drop.before.cost) or i == drop.after.index:
                        w.drop_index = i
                        continue
                if sample is not None:
                    panel = i >= first and sample.screen == Screen.BATTLE_SIDE
                else:
                    panel = drag_start is None and i > drop.before.index and self.reader.side_panel(frame)
                if i >= ui_start:
                    ui = find_direction_ui(frame)
                    if ui is not None and self.reader.side_panel(frame):  # 朝向选择 UI 只出现在侧视机位
                        w.ui.append((i, ui))
                        w.ui_frames[i] = frame
                        panel = True
                if panel:
                    w.panels.append((i, self.reader.panel(frame)))
                    w.icons.append((i, self.reader.summon_panel(frame)))
                    w.side_frame = (i, frame)
            if sample is not None and i < first and sample.screen == Screen.BATTLE_SIDE:
                stale = len(w.before)
            if sample is None or sample.screen != Screen.BATTLE:
                continue
            if i < first:
                w.before.append(self.detector(frame))
                w.before_remaining.append(sample.remaining)
                if self.video.time(first) - self.video.time(i) >= _BASE_LEAD:
                    w.base = (i, frame)
            elif w.drop_index is not None and i > w.drop_index:
                w.after.append((i, self.detector(frame), frame))
        if stale < len(w.before):
            w.before = w.before[stale:]
            w.before_remaining = w.before_remaining[stale:]
        return w

    def _frame_evidence(self, index: int, name: str, note: str) -> Evidence:
        """一帧原样存成证据图：即时与择时的条件满足和执行时刻。"""
        path = evidence.save(self.out_dir, name, self.video.frame(index))
        return Evidence(path, note, self.video.time(index))

    def _panel_evidence(self, panels: list[tuple[int, PanelText]], identity: Identity, number: int) -> Evidence | None:
        """信息面板的证据图。精英化只给朝向判断用，不写进证据说明（证据说明会进草稿）。"""
        if identity.shown is None:
            return None
        index, text = panels[identity.shown]
        img = self.video.frame(index)
        for region in (text.name_region, PANEL_LEVEL_REGION, text.skill_region):
            img = evidence.mark_region(img, region)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-panel.jpg", img)

        def shown(t: Text | None) -> str:
            return f"「{t.text}」" if t else "没读出"

        level = text.level if text.level is not None else "没读出"
        note = f"拖卡时的信息面板：名字{shown(text.name)}，技能名{shown(text.skill)}，等级 {level}"
        return Evidence(path, note, self.video.time(index))

    def _examine(
        self,
        drop: CostDrop,
        samples: Sequence[Sample],
        by_index: dict[int, Sample],
        deployed: list[Tile],
        number: int,
        units: Sequence[Unit],
        cut: int | None,
    ) -> Deployment | None:
        """cut 是下一次骤降的帧号：放下以后的读数用到它之前。没有骤降的部署和发现它时一样截到下一段侧视机位。"""
        seen = self._observe(drop, samples, by_index, units, cut)
        return None if seen is None else self._place(seen, deployed, number, units)

    def _observe(
        self,
        drop: CostDrop,
        samples: Sequence[Sample],
        by_index: dict[int, Sample],
        units: Sequence[Unit],
        cut: int | None,
    ) -> "_Seen | None":
        """读一次骤降前后的画面，判断是不是部署、部署的是什么；不是部署时返回 None。格子在 _place 里换算。"""
        if drop.no_drop:
            cut = next_drag(samples, drop.before.index)
        drag_start = self._drag_start(drop, samples)
        w = self._read_window(drop, drag_start, by_index)
        drop_index = w.drop_index if w.drop_index is not None else drop.after.index
        when = self.video.time(drop_index)
        if drag_start is None and not w.ui and not w.panels:
            print(f"  {when:.1f} 秒：骤降前没有拖卡界面，不算部署", file=sys.stderr)
            return None

        run = last_ui_run(w.ui)
        start = run[0][0] if run else None
        panels = final_card(w.panels, start)
        # 没有骤降的部署从拖卡界面最后一帧算起，和发现它时（_no_drop_deploys）用同一份读数
        end = (drop.before.index, drop.before.time) if drop.no_drop else (drop_index, when)
        readings = around(samples, drag_start or drop.before, end, cut)
        icons = [v for i, v in w.icons if start is None or i >= start]
        signals = DeploySignals(
            summon_panel=_majority(icons) if run else _last_card_icon(icons),
            cost_drop=drop.amount,
            remaining_change=remaining_change(readings.before, readings.settled),
        )
        preplaced = [u for u in dict.fromkeys(self.preplaced.values()) if u not in units]
        texts = [text for _, text in panels]
        identity = self.identifier.identify(texts, bool(run), [*units, *preplaced], signals, self.roster)
        cards_before = readings.cards_before
        signals = replace(
            signals,
            operator_card_waiting=self._operator_card_waiting(identity, cards_before.cards if cards_before else None),
        )
        change = readings.card_change(drop.amount)
        if drop.no_drop:
            # 面板上先后读到几个名字（例如拖卡前点过预置装置）时，哪个名字的卡变了都算；是不是点开了预置装置由
            # _preplaced_verdict 判断
            if change is None and identity.name:
                change = readings.changed_card(self._card_fits([c.value for c in identity.name], units))
            claim = (cards_before.index, change.before) if change else None
            if change is None or claim in self._claimed or signals.remaining_change == 1:
                why = (
                    "职业、费用和面板名字对得上的卡没有变化"
                    if change is None
                    else "卡片变化已经算给了别的部署"
                    if claim in self._claimed
                    else "剩余可放置角色加 1"
                )
                print(f"  {when:.1f} 秒：没有费用骤降，{why}，不算部署", file=sys.stderr)
                return None

        ui_center = None
        if run:
            xs, ys = zip(*(ui.center for _, ui in run), strict=True)
            ui_center = (float(np.median(xs)), float(np.median(ys)))
        views = self.geo.at(drop_index)
        verdict = self._preplaced_verdict(identity, units, ui_center, [g.side for g in views], signals, change)
        if verdict == _NOT_DEPLOY:
            return None
        if drop.no_drop:
            self._claimed.add(claim)  # 算作部署以后才占用这次卡片变化：被否决的预置装置不占用
        early = [a for a in w.after if self.video.time(a[0]) - when < _SETTLE]
        landed = [a for a in w.after if self.video.time(a[0]) - when >= _SETTLE][:_LANDED_FRAMES]
        cards_after = readings.cards_after
        hud = [COST_REGION, REMAINING_REGION, *(c.box for s in (cards_before, cards_after) if s for c in s.cards)]
        return _Seen(
            drop_index,
            when,
            w,
            run,
            panels,
            readings,
            signals,
            identity,
            change,
            ui_center,
            verdict,
            early,
            landed,
            hud,
            (drag_start or drop.before).index,
        )

    def _locate(
        self, geo: "StageGeometry", seen: "_Seen", deployed: list[Tile]
    ) -> tuple[dict[Tile, float], dict[Tile, float], bool]:
        """一种视角下的格子：（各格的把握，放下那一刻变了的格子 -> 把握，检测器是否确认了候选格）。"""
        w, identity = seen.w, seen.identity
        before = [occupied_tiles(boxes, geo.normal) for boxes in w.before]
        # 当时被占用的格子：之前部署过、拖卡前仍检测得到的格子（没有可用画面时按仍被占用处理）。干员按拖卡前
        # _BEFORE 秒内的检测框，不放在任何占着的格子上（检测框会一时框不到单位），但拖卡前单位被击倒或撤下、格子已经
        # 空了的不算（见 _vacated）；召唤物和关卡装置（例如落地即爆、常在同一格连续部署的棋子）只看拖卡前最后一张常规
        # 机位画面：那时格子上还有单位才算占着。移动后的视角估不出来时，之前部署的格子也定不下来，不按占用排除。
        operator = all(c.value == UnitKind.OPERATOR for c in identity.kind)
        seen_before = set().union(*before) - _vacated(before, w.before_remaining) if before else None
        still = (before[-1] if before else None) if not operator else seen_before
        occupied = {t for t in deployed if still is None or t in still} if geo.known else set()
        allowed = self._allowed(identity, occupied)

        primary = tile_candidates(seen.ui_center, geo.side, allowed) if seen.ui_center else []

        after_sets = [occupied_tiles(boxes, geo.normal) for _, boxes, _ in w.after]
        need = 1 if len(after_sets) <= 2 else 2
        confirmed = {t for t in allowed if sum(t in occ for occ in after_sets) >= need}
        new_tiles = confirmed - (seen_before or set())

        early, landed = seen.early, seen.landed
        changes, dropped = (
            ({}, {})
            if primary
            else self._drop_tiles(geo, w.base, [a[2] for a in early], [a[2] for a in landed], allowed, seen.hud)
        )
        if (
            dropped
            and all(c.value != UnitKind.OPERATOR for c in identity.kind)
            and all(changes.get(t, _DROP_MIN) < _DROP_MIN for t in new_tiles)
        ):
            # 检测器常常框不出召唤物和关卡装置，又会误框在鼠标指针附近：放下那一刻别的格子变了、框出的格子没变时，不用它
            new_tiles = set()
        scores: dict[Tile, float] = {c.value: c.confidence for c in primary}
        if not primary:
            for t in new_tiles:
                scores[t] = _DETECTOR_ONLY / len(new_tiles)
        else:
            for t in new_tiles - scores.keys():
                scores[t] = 0.1
        detected = any(t in confirmed for t in scores)
        for t, c in dropped.items():
            scores[t] = scores.get(t, 0.0) + c
        if detected:
            for t in scores:
                if t not in confirmed:
                    scores[t] *= _UNCONFIRMED
        total = max(1.0, sum(scores.values()))
        return {t: s / total for t, s in scores.items()}, dropped, detected

    def _place(self, seen: "_Seen", deployed: list[Tile], number: int, units: Sequence[Unit]) -> Deployment:
        """换算一次部署的格子（见 _locate；有几种可能的视角时按可能性合并），判断朝向，写出证据和部署事件。"""
        w, identity, signals, change, run = seen.w, seen.identity, seen.signals, seen.change, seen.run
        views = self.geo.at(seen.drop_index)
        located = [(geo, *self._locate(geo, seen, deployed)) for geo in views]
        merged: dict[Tile, float] = {}
        for geo, scores, *_ in located:
            for t, s in scores.items():
                if s >= _MIN_CONFIDENCE:
                    merged[t] = merged.get(t, 0.0) + geo.weight * s
        location = tuple(
            sorted(
                (Candidate(t, round(s, 3)) for t, s in merged.items() if round(s, 3) > 0),
                key=lambda c: -c.confidence,
            )
        )
        top = location[0].value if location else None
        others = [c.value for c in location[1:]]
        # 证据图按最看好所选格子的那种视角画
        geo, _, dropped, _ = max(located, key=lambda item: item[1].get(top, 0.0) * item[0].weight)
        detected = any(item[3] for item in located)
        known = all(item[0].known for item in located)
        moving = any(item[0].moving for item in located)
        if moving:
            grid_note = "；部署时镜头正在移动，网格是移动前后可能的视角之一"
        else:
            grid_note = "" if known else "；移动镜头以后的视角估不出来，网格是推测的视角之一"

        kinds = {c.value for c in identity.kind}
        directional = bool(identity.name) and any(
            u.directional and u.name == identity.name[0].value and u.kind in kinds for u in units
        )
        free = self.identifier.direction_free(identity, self.roster)
        direction, direction_evidence = self._direction(
            w, run, seen.ui_center, top, geo.side, identity, directional, free, number
        )

        # 剩余可放置角色 +1 是否定信号：检测器看到的单位（例如启动后出现血条的预置装置）不再算确认
        confirmations = [
            *(["检测器在格子上看到了单位"] if detected and signals.remaining_change != 1 else []),
            *([f"待部署区那张卡{change.note}"] if change else []),
            *(["剩余可放置角色减 1"] if signals.remaining_change == -1 else []),
        ]
        doubts = set()
        if seen.verdict == _UNSURE:
            doubts.add(Doubt.PREPLACED_NAME if identity.name else Doubt.PREPLACED_TILE)
        if not confirmations:
            doubts.add(Doubt.REMAINING_UP if signals.remaining_change == 1 else Doubt.NO_SIGNAL)
        flags = (
            identity.flags(self.roster)
            | ({Flag.UNCONFIRMED} if doubts else set())
            | ({Flag.VIEW_MOVING} if moving else set() if known else {Flag.VIEW_UNKNOWN})
        )

        panel = self._panel_evidence(seen.panels, identity, number)
        items = [panel] if panel else []
        if w.ui:
            last = w.ui[-1]
            img = evidence.draw_grid(w.ui_frames[last[0]], geo.side, geo.tiles, top, others, ui=last[1])
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-side.jpg", img)
            note = f"部署前：朝向选择 UI 与侧视机位的格子网格，突出所选格子{grid_note}"
            items.append(Evidence(path, note, self.video.time(last[0])))
        if direction_evidence is not None:
            items.append(direction_evidence)
        cards_before, cards_after = seen.readings.cards_before, seen.readings.cards_after
        card_read = None
        if cards_before is not None and cards_after is not None:
            card_evidence = self._card_evidence(cards_before, cards_after, change, number)
            items.append(card_evidence)
            if change is not None and change.before.cost is not None:
                card_read = CardRead(change.before.cost, card_evidence)
        if dropped:
            landed = (seen.landed or seen.early)[0]
            items.append(self._drop_evidence(geo, w.base, landed, dropped, top, number, grid_note))
        if w.after:
            index, boxes, frame = next((a for a in w.after if top in occupied_tiles(a[1], geo.normal)), w.after[0])
            img = evidence.draw_grid(frame, geo.normal, geo.tiles, top, others, boxes=boxes)
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-grid.jpg", img)
            note = f"部署后：常规机位的格子网格与检测框，突出所选格子{grid_note}"
            items.append(Evidence(path, note, self.video.time(index)))
        if not items:  # 没有信息面板、侧视机位和部署后的常规机位画面：至少留下部署那一帧
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-grid.jpg", self.video.frame(seen.drop_index))
            items.append(Evidence(path, "部署时刻的画面", seen.when))

        event = DeployEvent(
            video_time=round(seen.when, 3),
            name=identity.name,
            skill=identity.skill,
            elite=identity.elite,
            location=location,
            direction=direction,
            evidence=tuple(items),
            flags=frozenset(flags),
            kind=identity.kind,
            role=identity.role,
            direction_ui=bool(run),
            signals=signals,
            direction_free=free,
            skills=self.identifier.skill_infos(identity),
            doubts=frozenset(doubts),
            card=card_read,
        )
        name = identity.name[0].value if identity.name else "未定"
        what = "/".join(_KIND_NAMES[c.value] for c in identity.kind)
        facing = direction[0].value if direction else "未定"
        confirmed_by = "、".join(confirmations) or "没有确认信号，列为待确认"
        print(
            f"  {seen.when:.2f} 秒：部署，{what} {name}，格子 {list(top) if top else '未定'}，朝向 {facing}"
            f"（{confirmed_by}）",
            file=sys.stderr,
        )
        first = min([seen.drag_from, *(i for i, _ in w.panels)])
        card = change.before if change else None
        return Deployment(event, top, (first, seen.drop_index), card)

    def selects(self, samples: Sequence[Sample], events: Sequence[DeployEvent]) -> list[SelectRead]:
        """扫描帧里的点选场上单位：不属于任何一次部署拖卡（find 记下的 drags）的连续侧视机位扫描帧，面板名字对得上
        这时场上的一次部署（见 skills.associate）。对不上的（例如拖了卡又放回去）不算。一段扫描帧里接连点开了几名
        单位时（中间的常规机位画面没扫描到），按逐帧的侧视机位分开（见 _panel_segments）。"""
        reads: list[SelectRead] = []
        for run in side_runs(samples):
            if any(a <= s.index <= b for a, b in self.drags for s in run):
                continue
            for indices in self._panel_segments(run[0].index, run[-1].index):
                read = self._read_select(indices, events, len(reads) + 1)
                if read is not None:
                    reads.append(read)
        return reads

    def hidden_select(
        self, start: int, stop: int, events: Sequence[DeployEvent], number: int, want: int
    ) -> SelectRead | None:
        """视频第 start 到 stop 帧（含两端）之间、没扫描到的第 want 次部署的点选：逐帧找侧视机位的信息面板。很快的
        点选（点开就放技能）常常整段落在两张扫描帧之间。属于部署拖卡的帧不算。"""
        for indices in self._panel_segments(start, stop):
            read = self._read_select(indices, events, number, want)
            if read is not None:
                return read
        return None

    def _panel_segments(self, start: int, stop: int) -> list[list[int]]:
        """视频第 start 到 stop 帧（含两端）里不属于部署拖卡的侧视机位画面的帧号，按时间连成段：中间隔着至少
        _SELECT_SPLIT 秒常规机位画面的分成两段（接连点开两名单位）。逐帧只看是不是侧视面板，画面不留。"""
        segments: list[list[int]] = []
        for i, f in self.video.frames(start, stop + 1):
            if any(a <= i <= b for a, b in self.drags) or not self.reader.side_panel(f):
                continue
            if segments and (i - segments[-1][-1] - 1) / self.video.fps < _SELECT_SPLIT:
                segments[-1].append(i)
            else:
                segments.append([i])
        return segments

    def _read_select(
        self,
        indices: Sequence[int],
        events: Sequence[DeployEvent],
        number: int,
        want: int | None = None,
    ) -> SelectRead | None:
        """一段点选画面（帧号，见 _panel_segments）：读面板上的名字和技能名，对到场上的部署，看攻击范围高亮定朝向。
        给了 want 时只要对到第 want 次部署的点选，别的不算、也不记。要看的画面按帧号重新读，读几帧有上限
        （_SELECT_PANELS、_HIGHLIGHT_SCAN），和面板开着多久无关。
        拿起待部署区的卡（拿起又放回，或者拖卡开头没算进部署拖卡的一段）也是侧视机位和同样的面板：看过的帧里一帧
        点选的菱形都没找到、地图上又有拿卡时的可部署格高亮（见 deploy_highlight）时，不算点选。菱形在浅色地图上
        常常找不到，所以只没找到菱形还不够。
        点选时镜头移到被点开的单位上，侧视机位的格心整体平移：按这次部署的格子，把点选时的格子换算
        （StageGeometry.at）里的侧视格心平移到菱形中心上再看高亮，不另建投影。点选时有几种可能的视角（移镜过程中、
        或者移动后的视角估不出来）时，各视角看出的朝向一致才算。"""
        if not indices:
            return None
        step = max(1, len(indices) // _SELECT_PANELS)
        picked = dict(self.video.pick(indices[::step]))
        panels = [(i, self.reader.panel(f)) for i, f in picked.items()]
        preplaced = [u for u in dict.fromkeys(self.preplaced.values()) if u not in self.units]
        identity = self.identifier.identify([p for _, p in panels], True, [*self.units, *preplaced], roster=self.roster)
        when = self.video.time(indices[0])
        # 对场上的部署只看最可能的名字：点开时面板淡入淡出，几帧读不全会拉低把握，名字又只在这时场上的部署里找，
        # 不会对到不在场上的单位。修正部署的名字时（skills.revise）才要求读得准。最可能的名字把握不够时（例如
        # “予愿安洁莉娜”读成“子原安法莉娜”，和“安洁莉娜”一样像），看和它差不多像的几个名字里是不是只有一个在场上。
        named = identity.name[0].value if identity.name and identity.name[0].confidence >= _SELECT_NAME else None
        matches = associate(events, when, named) if named is not None else []
        if named is None and identity.name:
            close = [c.value for c in identity.name if c.confidence >= identity.name[0].confidence * _SELECT_CLOSE]
            found = {name: m for name in close if (m := associate(events, when, name))}
            if len(found) == 1:
                named, matches = next(iter(found.items()))
        deploy = matches[0] if len(matches) == 1 else None
        if want is not None and deploy != want:
            return None
        # 对不上一次部署也算点选的：几个同名的单位同时在场（分不清点的是哪一个，不猜），或者点开的是本关预置的装置
        if deploy is None and len(matches) < 2 and named not in {u.name for u in self.preplaced.values()}:
            print(f"  {when:.1f} 秒：侧视机位的面板对不上场上的单位，不算点选", file=sys.stderr)
            return None
        # 先找出有菱形的帧（只记帧号）；看高亮时格心按最后一帧菱形的中心平移，再按帧号重读这些帧，每帧当场算出各视角
        # 下的高亮打分，全部参与投票
        looked = indices[::2]
        looked = looked[:: max(1, -(-len(looked) // _HIGHLIGHT_SCAN))]
        found, shares = [], []
        for i, f in self.video.pick(looked):
            if (u := find_direction_ui(f)) is not None:
                found.append((i, u))
            shares.append(deploy_highlight(f))
        if not found and float(np.median(shares)) >= DEPLOY_HIGHLIGHT:
            print(f"  {when:.1f} 秒：侧视机位上是拿卡时的可部署格高亮、没有点选的菱形，不算点选", file=sys.stderr)
            return None
        where = events[deploy].location[0].value if deploy is not None and events[deploy].location else None
        facing, moved, ui = None, None, None
        views = self.geo.at(indices[0])
        if found and where is not None and any(where in geo.side for geo in views):
            ui = found[-1][1]
            cx, cy = ui.center
            ranges = self.identifier.attack_ranges(identity, self.roster)
            grids = [
                {t: (x + cx - geo.side[where][0], y + cy - geo.side[where][1]) for t, (x, y) in geo.side.items()}
                if where in geo.side
                else None
                for geo in views
            ]
            scores: list[list[dict[Direction, float]]] = [[] for _ in grids]
            if ranges:
                for _, f in self.video.pick(i for i, _ in found):
                    for k, grid in enumerate(grids):
                        if grid is not None:
                            scores[k].append(highlight_scores(f, where, grid, ranges))
            facings = {highlight_direction(s) if g is not None else None for g, s in zip(grids, scores, strict=True)}
            facing = facings.pop() if len(facings) == 1 else None
            moved = next(g for g in grids if g is not None)

        shown_at = identity.shown if identity.shown is not None else 0
        index, text = panels[shown_at]
        img = self.video.frame(index)
        for region in (text.name_region, text.skill_region):
            img = evidence.mark_region(img, region)
        if moved is not None:
            img = evidence.draw_grid(img, moved, self.geo.tiles, where, (), ui=ui)
        path = evidence.save(self.out_dir, f"select-{number:02d}.jpg", img)

        def shown(t: Text | None) -> str:
            return f"「{t.text}」" if t else "没读出"

        # 技能按钮显示 STOP：面板开着的中间几帧（淡入淡出的头尾两帧字不清楚）有一帧读成 STOP 就算
        middle = list(picked.items())[1:-1] or list(picked.items())
        stop = any(
            self.reader.skill_stop(f, u.center if (u := find_direction_ui(f)) is not None else None)
            for _, f in middle[:_STOP_FRAMES]
        )
        ready = self._panel_ready(indices) if self.video.time(indices[-1]) - when > READY_LOOK else None
        note = f"点开场上单位：信息面板上的名字{shown(text.name)}，技能名{shown(text.skill)}"
        if where is not None:
            note += f"，这名单位部署在格子 [{where[0]}, {where[1]}]"
        if facing is not None:
            note += f"，攻击范围高亮朝 {facing.value}"
        if stop:
            note += "，技能按钮显示 STOP（技能正在持续）"
        select = UnitSelect(
            start=round(when, 3),
            end=round(self.video.time(indices[-1]), 3),
            deploy=deploy,
            name=identity.name,
            skill=identity.skill,
            direction=facing,
            evidence=(Evidence(path, note, self.video.time(index)),),
            stop=stop,
            ready=ready,
        )
        where_note = f"第 {deploy + 1} 次部署" if deploy is not None else "场上没有对得上的唯一一次部署"
        print(f"  {when:.1f} 秒：点开场上单位，对应{where_note}（{note}）", file=sys.stderr)
        return SelectRead(select, identity)

    def _panel_ready(self, indices: Sequence[int]) -> float | None:
        """点选面板上技能按钮最早显示 READY 的视频时间：点开时已经显示的取点开时刻；面板关上前也没显示（没就绪、
        技能正在持续或读不出）为 None。技力满了以后 READY 一直显示到按下，所以在面板的中间几帧（头尾淡入淡出）里二分。"""
        middle = indices[1:-1] or indices

        def shown(k: int) -> bool:
            f = self.video.frame(middle[k])
            return self.reader.skill_ready(f, u.center if (u := find_direction_ui(f)) is not None else None)

        if not shown(len(middle) - 1):
            return None
        lo, hi = 0, len(middle) - 1  # hi 显示 READY
        if shown(lo):
            return self.video.time(indices[0])
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if shown(mid) else (mid, hi)
        return self.video.time(middle[hi])

    def seen_tiles(self, samples: Sequence[Sample], events: Sequence[DeployEvent], d: int) -> dict[Tile, float]:
        """第 d 次部署的格子拿不准时，部署后常规机位的检测框框到各格的画面比例：从放下 _AFTER 秒以后（部署识别
        已经看过这之前的画面）到下一次部署之前、最多 _SEEN_SPAN 秒，均匀取至少 3 张、最多 _SEEN_FRAMES 张。换算格子
        用和部署识别同一份 StageGeometry，按每张画面当时的视角（StageGeometry.at）；有几种可能的视角时按各自的可能性
        合并。只看干员：检测器常常框不出召唤物和关卡装置。
        看哪些格：有两个以上候选时只看候选；候选不到两个时，还看地图内拖卡前没有单位的格子（部署时的读数可能都没
        框到这名干员，之后新框出单位的格子就是它的；有几种可能的视角时，在每种视角下都有单位的格子才不看）。"""
        event = events[d]
        if [c.value for c in event.kind] != [UnitKind.OPERATOR]:
            return {}
        until = min([e.video_time for e in events[d + 1 :]] + [event.video_time + _SEEN_SPAN])
        picks = [s for s in samples if s.screen == Screen.BATTLE and event.video_time + _AFTER <= s.time < until]
        picks = picks[:: max(1, -(-len(picks) // _SEEN_FRAMES))]
        if len(picks) < 3:
            return {}
        options = {c.value for c in event.location}
        if len(options) < 2:
            start = self.drags[d][0] if d < len(self.drags) else round(event.video_time * self.video.fps)
            before = [s for s in samples if s.screen == Screen.BATTLE and s.index < start][-1:]
            views = self.geo.at(before[0].index if before else start)
            boxes = self.detector(self.video.frame(before[0].index)) if before else []
            taken = set.intersection(*(occupied_tiles(boxes, geo.normal) for geo in views)) if views else set()
            options |= {t for t in self.geo.in_map() if any(t in geo.normal for geo in views)} - taken
        seen: Counter = Counter()
        for i, frame in self.video.pick(s.index for s in picks):
            boxes = self.detector(frame)
            for geo in self.geo.at(i):
                for t in occupied_tiles(boxes, geo.normal) & options:
                    seen[t] += geo.weight
        return {t: seen[t] / len(picks) for t in options}

    def ready_readings(
        self,
        samples: Sequence[Sample],
        events: Sequence[DeployEvent],
        classify: Callable[[np.ndarray, Sequence[tuple[int, int, int, int]]], list[str | None]],
    ) -> dict[int, list[tuple[float, str | None]]]:
        """确定是干员的各次部署在场时，常规机位扫描帧上头顶的技能就绪标记读数（视频时间, 分类），见 skills 模块说明。
        在场：放下 _READY_SETTLE 秒以后，到同一格的下一次部署为止（同一格又部署了，前一个已经离场）或对局结束。
        标记的裁图位置按部署识别用的同一份 StageGeometry 在这一帧的格心换算（StageGeometry.at）；有几种可能的视角时
        各视角读出的分类一致才算，不一致时这一帧读不到（None）。碰到费用、剩余可放置角色、击杀数、右上角按钮和
        待部署区卡片的这一帧读不到（None）。"""
        tiles = {d: e.location[0].value for d, e in enumerate(events) if operator_deploy(e) and e.location}
        windows = {
            d: (
                events[d].video_time + _READY_SETTLE,
                next((e.video_time for e in events[d + 1 :] if e.location and e.location[0].value == t), math.inf),
            )
            for d, t in tiles.items()
        }
        wanted = {
            s.index: s
            for s in samples
            if s.screen == Screen.BATTLE and any(a <= s.time < b for a, b in windows.values())
        }
        readings: dict[int, list[tuple[float, str | None]]] = {d: [] for d in tiles}
        for i, frame in self.video.pick(wanted):
            s = wanted[i]
            hud = [*_HUD, *(c.box for c in s.cards or ())]
            views = self.geo.at(i)
            live = [d for d, (a, b) in windows.items() if a <= s.time < b and any(tiles[d] in g.normal for g in views)]
            # 每个单位、每种视角两处裁图（见 skills.marker_boxes），依次排在一起
            slots = [(d, g) for d in live for g in views if tiles[d] in g.normal]
            boxes = [box for d, g in slots for box in marker_boxes(g.normal[tiles[d]])]
            clear = [k for k, box in enumerate(boxes) if not any(overlaps(box, h) for h in hud)]
            classes = classify(frame, [boxes[k] for k in clear])
            seen = dict(zip(clear, classes, strict=True))
            reads: dict[int, set[str | None]] = {d: set() for d in live}
            for k, (d, _) in enumerate(slots):
                reads[d].add(merge_marker_reads(seen.get(2 * k), seen.get(2 * k + 1)))
            for d in live:
                if any(tiles[d] not in g.normal for g in views):
                    reads[d].add(None)
                readings[d].append((s.time, reads[d].pop() if len(reads[d]) == 1 else None))
        return readings

    def marker_reads(
        self,
        samples: Sequence[Sample],
        tile: Tile,
        start: float,
        end: float,
        classify: Callable[[np.ndarray, Sequence[tuple[int, int, int, int]]], list[str | None]],
    ) -> list[tuple[float, str | None]]:
        """start 到 end 之间常规机位扫描帧上 tile 这一格头顶的技能就绪标记读数（视频时间, 分类），裁图和读法同
        ready_readings；用于预先摆在地图上的装置。视角拿不准、标记被界面挡住的帧读不到（None）。"""
        wanted = {s.index: s for s in samples if s.screen == Screen.BATTLE and start <= s.time <= end}
        result = []
        for i, frame in self.video.pick(wanted):
            views = self.geo.at(i)
            reads: set[str | None] = set()
            hud = [*_HUD, *(c.box for c in wanted[i].cards or ())]
            for g in views:
                if tile not in g.normal:
                    reads.add(None)
                    continue
                boxes = [b for b in marker_boxes(g.normal[tile]) if not any(overlaps(b, h) for h in hud)]
                if len(boxes) < 2:
                    reads.add(None)
                    continue
                main, low = classify(frame, boxes)
                reads.add(merge_marker_reads(main, low))
            result.append((wanted[i].time, reads.pop() if len(reads) == 1 else None))
        return result

    def position(
        self, samples: Sequence[Sample], events: Sequence[DeployEvent], d: int, when: float, name: str | None
    ) -> tuple[tuple[Candidate[Tile], ...], tuple[Evidence, ...]] | None:
        """第 d 次部署的单位在 when（按名字的技能、撤退动作开始）以前所在的格子：看 when 以前 _POSITION_LOOK 秒内最后
        几张（_POSITION_FRAMES）常规机位画面上的检测框。部署格在一半以上的画面上框到单位：还在部署格。否则看别的格子：
        至少两张画面框到、又不是这时场上别的单位的部署格，只有一个这样的格子时就是它；不止一个时给出这几个和部署格作为
        候选，由草稿列为待确认项。按格心区域哪里都没框到时，再看对不上任何格子的框（飞在空中的单位画得偏）按框的中心
        最近的格子，给出这些格子和部署格作为候选（待确认）。画面不够（不到两张、视角拿不准）或者哪里都没框到（检测框
        常常框不到起飞的单位）时看不出，为 None。name 是证据图的文件名；为 None 时不存图，证据为空。"""
        event = events[d]
        if not event.location:
            return None
        home = event.location[0].value
        frames = [
            s
            for s in samples
            if s.screen == Screen.BATTLE
            and event.video_time + _AFTER <= s.time < when
            and when - s.time <= _POSITION_LOOK
        ][-_POSITION_FRAMES:]
        seen: Counter = Counter()
        # 按格心区域对不上任何格子的检测框，按框的中心找最近的格子
        loose: Counter = Counter()
        looked = 0
        last: tuple[int, np.ndarray, list[Box], StageGeometry] | None = None
        for i, frame in self.video.pick(s.index for s in frames):
            views = self.geo.at(i)
            if len(views) != 1 or not views[0].known:
                continue
            boxes = self.detector(frame)
            centers = views[0].normal
            seen.update(occupied_tiles(boxes, centers))
            loose.update({t for b in boxes if not occupied_tiles([b], centers) and (t := nearest_tile(b, centers))})
            looked += 1
            last = (i, frame, boxes, views[0])
        if looked < 2 or last is None:
            return None
        others = {e.location[0].value for k, e in enumerate(events) if k != d and e.location and e.video_time < when}
        moved = sorted(t for t, n in seen.items() if n >= 2 and t != home and t not in others)
        near = sorted(t for t, n in loose.items() if n >= 2 and t != home and t not in others and t not in seen)
        away = f"按名字的动作之前：常规机位的检测框，单位已经不在部署的格子 [{home[0]}, {home[1]}] 上"
        if seen[home] * 2 > looked:
            location: tuple[Candidate[Tile], ...] = (Candidate(home, 1.0),)
            note = f"按名字的动作之前：常规机位的检测框，单位在部署的格子 [{home[0]}, {home[1]}] 上"
        elif moved:
            share = round(1 / (len(moved) + 1), 3)
            location = (
                (Candidate(moved[0], FOLLOW_UP),)
                if len(moved) == 1
                else tuple(Candidate(t, share) for t in [*moved, home])
            )
            note = f"{away}，突出它现在的格子"
        elif near:
            share = round(1 / (len(near) + 1), 3)
            location = tuple(Candidate(t, share) for t in [*near, home])
            note = f"{away}，框偏离格心区域（可能飞在空中），按框的中心对到最近的格子，突出这一格"
        else:
            return None
        if name is None:
            return location, ()
        i, frame, boxes, geo = last
        top = location[0].value
        img = evidence.draw_grid(frame, geo.normal, geo.tiles, top, [c.value for c in location[1:]], boxes=boxes)
        return location, (Evidence(evidence.save(self.out_dir, name, img), note, self.video.time(i)),)

    @staticmethod
    def _settled_after(samples: Sequence[Sample], when: float, until: float | None) -> list[Sample]:
        """when 以后 _SETTLE 到 _LEAVE_AFTER 秒内的常规机位扫描帧；给了 until 时只到 until 以前（下一次操作开始以前）。"""
        stop = when + _LEAVE_AFTER
        return [
            s
            for s in samples
            if s.screen == Screen.BATTLE and when + _SETTLE <= s.time <= stop and (until is None or s.time < until)
        ]

    def remaining_across(
        self, samples: Sequence[Sample], start: float, end: float, until: float | None = None
    ) -> int | None:
        """start 以前和 end 以后（_SETTLE 到 _LEAVE_AFTER 秒，给了 until 时到 until 以前）的常规机位画面上
        “剩余可放置角色”之差，见 remaining_change。"""
        before = [s for s in samples if s.screen == Screen.BATTLE and start - _AFTER <= s.time < start]
        return remaining_change(before, self._settled_after(samples, end, until))

    def left_after(self, samples: Sequence[Sample], select: UnitSelect, tile: Tile, until: float | None = None) -> bool:
        """这次点选把单位撤下了（撤退），不是放技能。撤退时“剩余可放置角色”加 1：读得出时按它判断（不变就不是撤退，
        技能特效可能让检测框一时框不到单位）；加 1 时还要单位之后不是确定还在（见 present_after）。读不出时看检测框：
        点选以前框到了 tile 上的单位，点选以后不在了。看不出来时为 False。until 是紧接着的下一次操作（点选、拖卡）
        开始的时刻：之后的读数算那一次的，不拿来判断这一次。"""
        change = self.remaining_across(samples, select.start, select.end, until)
        if change is not None:
            return change == 1 and self.present_after(samples, tile, select.end, until) is not True
        return self.boxes_vanished(samples, select, tile, until)

    def boxes_vanished(
        self, samples: Sequence[Sample], select: UnitSelect, tile: Tile, until: float | None = None
    ) -> bool:
        """检测框看得出 tile 上的单位随这次点选不见了：点选以前最后一张常规机位画面框到了，点选以后都没框到（见
        present_after）。看不出来时为 False。"""
        before = [s for s in samples if s.screen == Screen.BATTLE and select.start - _AFTER <= s.time < select.start]
        if not before:
            return False
        ((i, frame),) = self.video.pick([before[-1].index])
        return self._boxed(i, frame, tile) is True and self.present_after(samples, tile, select.end, until) is False

    def stays(self, samples: Sequence[Sample], tile: Tile, when: float) -> bool | None:
        """tile 上的单位在 when 前后还在场上：“剩余可放置角色”读得出时，不变为在、加 1 为不在（撤退和被打倒都会加 1；
        技能特效可能让检测框一时框不到单位）；读不出时看检测框（见 present_after）。看不出来时为 None。"""
        change = self.remaining_across(samples, when, when)
        if change is not None:
            return {0: True, 1: False}.get(change)
        return self.present_after(samples, tile, when)

    def present_after(
        self, samples: Sequence[Sample], tile: Tile, when: float, until: float | None = None
    ) -> bool | None:
        """when 以后 _SETTLE 到 _LEAVE_AFTER 秒内（给了 until 时到 until 以前）最早和最晚的两张常规机位画面上，检测框
        都框到了 tile 上的单位（True）、都没有框到（False）。两张不一致或者画面不够、看不出来时为 None。"""
        after = self._settled_after(samples, when, until)
        if len(after) < 2:
            return None
        seen = {self._boxed(i, f, tile) for i, f in self.video.pick([after[0].index, after[-1].index])}
        return seen.pop() if len(seen) == 1 else None

    def _boxed(self, index: int, frame: np.ndarray, tile: Tile) -> bool | None:
        """第 index 帧的常规机位画面 frame 上，检测框框到了 tile 上的单位。格子按这一帧的视角换算
        （StageGeometry.at）；有几种可能的视角、各视角的结论不一致时看不出来，为 None。"""
        views = self.geo.at(index)
        if not views:
            return None
        boxes = self.detector(frame)
        seen = {tile in occupied_tiles(boxes, geo.normal) for geo in views}
        return seen.pop() if len(seen) == 1 else None

    def ready_evidence(self, tile: Tile, when: float, name: str) -> tuple[Evidence, ...]:
        """单位头顶出现技能就绪标记的画面（when 时刻），框出标记的位置（按这一帧的视角换算格子，有几种可能的视角时
        取可能性最大的一种）。"""
        index = round(when * self.video.fps)
        views = [geo for geo in self.geo.at(index) if tile in geo.normal]
        if not views:
            return ()
        geo = max(views, key=lambda g: g.weight)
        img = evidence.mark_region(self.video.frame(index), marker_box(geo.normal[tile]))
        path = evidence.save(self.out_dir, name, img)
        return (Evidence(path, "技能就绪：单位头顶出现就绪标记（框出的位置）", self.video.time(index)),)

    def _card_fits(self, names: Sequence[str], units: Sequence[Unit]) -> Callable[[Card], bool]:
        """待部署区里可能是这些名字之一的单位的卡：职业图标对得上（干员按职业，召唤物和关卡装置是 DRONE），费用和
        数据费用之一对得上（容差和费用降幅一样）。"""
        options = [
            *(
                (form.profession.lower(), c)
                for name in names
                for form, costs in self.identifier.same_name_operators(name)
                for c in costs
            ),
            *((DRONE, c) for u in units if u.name in names for c in u.costs),
        ]
        return lambda card: (
            card.cost is not None
            and any(card.role == role and c - COST_BELOW <= card.cost <= c + COST_ABOVE for role, c in options)
        )

    def _preplaced_at(
        self, center: tuple[float, float] | None, side: Mapping[Tile, tuple[float, float]]
    ) -> Unit | None:
        """朝向选择 UI 的中心落在哪个预置装置的格子上：侧视机位下（side 是投影格心）离中心最近、距离在 _FREE_DISTANCE
        以内的格子。"""
        if center is None or not self.preplaced:
            return None
        near = min(((math.dist(center, side[t]), t) for t in self.geo.in_map() if t in side), default=None)
        return self.preplaced.get(near[1]) if near and near[0] <= _FREE_DISTANCE else None

    def _preplaced_verdict(
        self,
        identity: Identity,
        units: Sequence[Unit],
        ui_center: tuple[float, float] | None,
        sides: Sequence[Mapping[Tile, tuple[float, float]]],
        signals: DeploySignals,
        change: CardChange | None,
    ) -> str | None:
        """这次拖卡是不是点开了预置装置：_NOT_DEPLOY 不算部署，_UNSURE 保留部署、列删除候选，None 照常判定。
        名字是主判据。预置装置的格子上也可以部署（翻板、高台上站着干员），所以菱形中心落在预置装置的格子上只是一条
        否定线索，不单独丢掉部署。
        - 名字是预置装置、又不是任何可部署单位（干员、召唤物、tokenCards），而且读得有把握、候选里没有可部署单位：
          不算部署；
        - 名字同时是可部署单位和预置装置（例如既是 tokenCards 又是 tokenInsts 的翻板），或者读到的预置装置名字拿不准
          （把握不够，或者候选里还有可部署单位，例如拖卡前点过预置装置）：菱形中心落在这个预置装置的格子上、剩余可放置
          角色加 1 说明是点开；菱形中心在别的格子上、剩余可放置角色减 1、卡片变化说明是部署。只有一边的线索时按它
          判定，两边都有或都没有时分不清；
        - 名字读不出、菱形中心落在预置装置的格子上：有卡片变化或剩余可放置角色减 1 时照常算部署；只有剩余可放置
          角色加 1 时不算部署；都没有时分不清。
        sides 是部署时可能的各种视角下侧视机位的投影格心（见 StageGeometry.at）。菱形中心落不落在预置装置的格子上，
        要各种视角的结论一致才算一条线索；结论不一致时这条线索不算数，结果和视角的先后无关。"""
        ons = [self._preplaced_at(ui_center, side) for side in sides] or [None]
        deploying = change is not None or signals.remaining_change == -1
        if not identity.name:
            if all(on is None for on in ons) or deploying:
                return None
            if signals.remaining_change == 1 and all(on is not None for on in ons):
                print("  名字没读出，菱形中心在预置装置上，剩余可放置角色加 1：不算部署", file=sys.stderr)
                return _NOT_DEPLOY
            return _UNSURE
        name = identity.name[0].value
        if name not in {u.name for u in self.preplaced.values()}:
            return None

        def deployable(n: str) -> bool:
            return bool(self.identifier.same_name_operators(n)) or any(u.name == n for u in units)

        sure = not uncertainty(identity.name, DEFAULT_THRESHOLDS.name)
        if sure and not any(deployable(c.value) for c in identity.name):
            print(f"  面板名字「{name}」是本关的预置装置：点开装置不算部署", file=sys.stderr)
            return _NOT_DEPLOY
        on_same = [on is not None and on.name == name for on in ons]
        clicked = all(on_same) or signals.remaining_change == 1
        deploying = deploying or (ui_center is not None and not any(on_same))
        if clicked and not deploying:
            print(f"  「{name}」既是可部署单位又是预置装置，这次是点开预置装置：不算部署", file=sys.stderr)
            return _NOT_DEPLOY
        return None if deploying and not clicked else _UNSURE

    def _operator_card_waiting(self, identity: Identity, cards: Sequence[Card] | None) -> bool | None:
        """部署的可能是召唤物或关卡装置、又有同名干员时，同名干员的卡这时还在不在待部署区：找职业图标和干员的职业
        相同、费用和干员的部署费用对得上的卡。没读到卡片、或者部署的确定是干员时为 None；职业对得上的卡费用没读出来，
        又没有别的卡对得上时也是 None（不知道），只有确定没有时才是 False。"""
        if cards is None or not identity.name or all(c.value == UnitKind.OPERATOR for c in identity.kind):
            return None
        forms = self.identifier.same_name_operators(identity.name[0].value)
        if not forms:
            return None
        unknown = False
        for card in cards:
            for form, costs in forms:
                if card.role != form.profession.lower():
                    continue
                if (
                    not costs
                    or card.cost is not None
                    and any(c - COST_BELOW <= card.cost <= c + COST_ABOVE for c in costs)
                ):
                    return True
                unknown = unknown or card.cost is None
        return None if unknown else False

    def _drop_tiles(
        self,
        geo: StageGeometry,
        base: tuple[int, np.ndarray] | None,
        early: list[np.ndarray],
        landed: list[np.ndarray],
        allowed: set[Tile],
        hud: Sequence[tuple[int, int, int, int]],
    ) -> tuple[dict[Tile, float], dict[Tile, float]]:
        """放下那一刻的格子证据：拖卡前的常规机位画面和放下后的画面逐格比较。
        - landed 是放下 _SETTLE 秒以后的几张画面，取每一张上都在变的格子（走过的敌人不算）；
        - early 是刚放下、还不到 _SETTLE 秒的画面，取任何一张上变了的格子：落地即消耗的单位（例如棋子）只在这里看得到；
          这期间走过的敌人也会留下变化，所以只在 early 里变了的格子把握低一档（变化量减 _DROP_SPREAD）。
        变化量取两者中大的。整幅画面变没变（机位、特效）看地图上全部格子变化的中位数，不只看能放的格子；整体变了的
        画面不用。被 HUD（hud 里的区域：费用、剩余可放置角色、待部署区的卡片）挡住的格子不比较，卡片冷却的倒计时也在变。
        画面变化只能说明格子上多了东西，也可能是拖卡时开始的特效：候选的把握合计为 _DROP_ONLY，只靠这项证据时格子
        一定列为待确认项。
        返回（各格的变化量，候选格子 -> 把握）：候选只取 allowed 里的格子，最多 _DROP_CANDIDATES 个；没有可比的画面时
        两项都为空，没有哪个格子变化够大时候选为空。"""
        if base is None or not (early or landed):
            return {}, {}
        reference = blurred(base[1])
        boxes = tile_boxes(geo.normal, reference.shape, hud)
        if not boxes:
            return {}, {}

        def change(frame: np.ndarray) -> dict[Tile, float] | None:
            """一张画面上各格的变化量；整幅画面都变了时为 None。"""
            diff = np.abs(blurred(frame) - reference)
            result = {t: float(diff[box].mean()) for t, box in boxes.items()}
            return None if float(np.median(list(result.values()))) > _DROP_NOISE else result

        late = [c for frame in landed if (c := change(frame)) is not None]
        soon = [c for frame in early if (c := change(frame)) is not None]
        if landed and len(late) < len(landed):
            late = []  # 放下以后画面整体变过，持续变化的格子不可信
        if not late and not soon:
            return {}, {}
        # 一直在变的格子按放下以后的变化量；只在刚放下时变了的格子按那时的变化量，低一档
        persistent = {t: min((c[t] for c in late), default=0.0) for t in boxes}
        values = {
            t: v if v >= _DROP_MIN else max((c[t] for c in soon), default=0.0) - _DROP_SPREAD
            for t, v in persistent.items()
        }
        candidates = {t: v for t, v in values.items() if t in allowed and v >= _DROP_MIN}
        if not candidates:
            return values, {}
        top = max(candidates.values())
        weights = {t: math.exp((v - top) / _DROP_SPREAD) for t, v in candidates.items()}
        best = sorted(weights.items(), key=lambda item: -item[1])[:_DROP_CANDIDATES]
        total = sum(w for _, w in best)
        return values, {t: w / total * _DROP_ONLY for t, w in best}

    def _card_strips(self, shots: Sequence[tuple[Sample, Sequence[Card], str]]) -> list[np.ndarray]:
        """待部署区卡片那一排的画面：shots 里每项是 (扫描帧, 要框出的卡, 图上的英文标签)，各张的裁剪范围相同。"""
        boxes = [c.box for sample, _, _ in shots for c in sample.cards]
        x0 = min((b[0] for b in boxes), default=self.video.frame(shots[0][0].index).shape[1] // 2)
        y0 = min((b[1] for b in boxes), default=0)
        strips = []
        for sample, marked, label in shots:
            img = self.video.frame(sample.index)
            for card in marked:
                img = evidence.mark_region(img, card.box)
            strip = img[max(0, y0 - 28) :, max(0, x0 - 4) :].copy()
            # OpenCV 的字体没有汉字，图上只写英文和时间，说明写在证据的文字里
            text = f"{label} {self.video.time(sample.index):.1f}s"
            for color, thick in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                cv2.putText(strip, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
            strips.append(strip)
        return strips

    def _card_evidence(self, before: Sample, after: Sample, change: CardChange | None, number: int) -> Evidence:
        """待部署区卡片的前后对比：上面是拖卡前，下面是放下后，黄框标出那张卡。"""
        strips = self._card_strips(
            [
                (before, [change.before] if change and change.before else [], "before"),
                (after, [change.after] if change and change.after else [], "after"),
            ]
        )
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-cards.jpg", np.vstack(strips))
        if change is None:
            note = "待部署区卡片：上面是拖卡前，下面是放下后；没有看出费用和降幅对得上的卡有变化"
        elif change.after is None:
            note = f"待部署区卡片：上面是拖卡前，下面是放下后；黄框是拖下去的那张卡（{_card_name(change.before)}），放下后卡片消失"
        else:
            note = f"待部署区卡片：上面是拖卡前，下面是放下后；黄框是拖下去的那张卡（{_card_name(change.before)}），{change.note}"
        return Evidence(path, note, self.video.time(after.index))

    def token_evidence(self, before: Sample, after: Sample, number: int) -> tuple[Evidence, ...]:
        """按召唤物卡认出的技能释放：待部署区卡片在点开面板以前（before）和面板关闭以后（after）各一张，黄框标出召唤物卡
        （职业图标是召唤物图标的卡），说明写出两次的张数和数量合计。"""
        drones = [[c for c in s.cards if c.role == DRONE] for s in (before, after)]
        first, second = self._card_strips([(before, drones[0], "before"), (after, drones[1], "after")])
        (_, cards, total), (_, more, now) = token_read(before.time, before.cards), token_read(after.time, after.cards)
        boxed = "；黄框是召唤物卡" if cards else ""
        return (
            Evidence(
                evidence.save(self.out_dir, f"token-{number:02d}-before.jpg", first),
                f"待部署区卡片：点开面板以前，召唤物卡 {cards} 张、合计 ×{total}{boxed}",
                self.video.time(before.index),
            ),
            Evidence(
                evidence.save(self.out_dir, f"token-{number:02d}-after.jpg", second),
                f"待部署区卡片：面板关闭以后，召唤物卡 ×{total} → ×{now}（{cards} 张 → {more} 张），随即多出召唤物卡，"
                "按放了技能算；黄框是召唤物卡",
                self.video.time(after.index),
            ),
        )

    def _drop_evidence(
        self,
        geo: StageGeometry,
        base: tuple[int, np.ndarray],
        landed: tuple,
        dropped: dict[Tile, float],
        top: Tile | None,
        number: int,
        grid_note: str,
    ) -> Evidence:
        """放下那一刻的格子证据：放下后的常规机位画面，叠加格子网格（geo 的视角），突出变化最大的格子。"""
        index, _, frame = landed
        ranked = sorted(dropped, key=lambda t: -dropped[t])
        img = evidence.draw_grid(frame, geo.normal, geo.tiles, top, ranked)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-drop.jpg", img)
        tiles = "、".join(f"[{t[0]}, {t[1]}]" for t in ranked)
        note = (
            f"放下那一刻的格子证据：和 {self.video.time(base[0]):.1f} 秒拖卡前的常规机位画面相比，"
            f"放下后变了的格子依次是 {tiles}；画面变化也可能是特效，格子需要对照视频确认{grid_note}"
        )
        return Evidence(path, note, self.video.time(index))

    def _direction(
        self,
        w: _Window,
        run: list[tuple[int, DirectionUi]],
        ui_center: tuple[float, float] | None,
        tile: Tile | None,
        side: Mapping[Tile, tuple[float, float]],
        identity: Identity,
        directional: bool,
        free: bool,
        number: int,
    ) -> tuple[tuple[Candidate[Direction], ...], Evidence | None]:
        """朝向的候选和证据图。side 是部署时侧视机位的投影格心。参考帧是朝向选择 UI 最后一段出现的第一帧，之后这一段里的
        各帧用来找选定的方向。
        箭头围绕格心统计；还没有格子时围绕菱形中心。没找到朝向选择 UI 时没有候选，证据图是骤降前最后一张侧视机位画面：
        确定是攻击范围不随朝向变化的召唤物或关卡装置时说明“没有朝向选择界面”，朝向不影响执行的干员（free）说明朝向
        不影响执行，其余（干员、类别未定、directional 即攻击范围随朝向变化的单位）说明“没找到”，朝向要对照视频确认。"""
        if not run:
            if w.side_frame is None:
                return (), None
            index, frame = w.side_frame
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-direction.jpg", frame)
            certain_unit = not identity.operator and len(identity.kind) == 1 and not directional
            if certain_unit:
                note = NO_DIRECTION_UI_UNIT_NOTE
            elif free:
                note = f"{NO_DIRECTION_UI_FREE_NOTE}；{FREE_DIRECTION_NOTE}"
            else:
                note = NO_DIRECTION_UI_NOTE
            return (), Evidence(path, note, self.video.time(index))
        indices = [i for i, _ in run[1:]]
        center = side.get(tile, ui_center)
        ranges = self.identifier.attack_ranges(identity, self.roster) if tile is not None else ()
        result = judge_direction(w.ui_frames[run[0][0]], [w.ui_frames[i] for i in indices], center, tile, side, ranges)
        shown = indices[result.chosen[-1]] if result.chosen else run[-1][0]
        top = result.candidates[0].value if result.candidates else None
        img = evidence.draw_direction(w.ui_frames[shown], center, DEFAULT_DIRECTION_THRESHOLDS.ring, result, top)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-direction.jpg", img)
        note = _direction_note(result, bool(ranges)) + (f"；{FREE_DIRECTION_NOTE}" if free else "")
        return result.candidates, Evidence(path, note, self.video.time(shown))


def _direction_note(result: DirectionJudgement, ranges: bool) -> str:
    if not result.chosen:
        return "朝向选择 UI：没有检出选定方向后菱形角上的箭头"
    pixels = "、".join(f"{d.value} {result.arrow_pixels[d]:.0f}" for d in Direction)
    if not ranges:
        cross = "干员拿不准或查不到攻击范围，没有用攻击范围高亮核对"
    elif result.range_direction is None:
        cross = "攻击范围高亮分不出方向"
    else:
        cross = f"攻击范围高亮指向 {result.range_direction.value}"
    return f"朝向选择 UI：菱形角上的箭头，各方向新增亮白像素（{len(result.chosen)} 个选定帧平均）{pixels}；{cross}"
