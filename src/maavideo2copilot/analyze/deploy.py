"""部署识别：费用骤降、拖卡界面和三种确认信号互相印证，并给出部署格子的候选。

- 费用骤降：低帧率扫描里费用变少，而且下一次读数仍然低于骤降前；逐帧读取找到骤降的那一帧，作为部署时刻。费用数字
  减少时有一小段递减动画，扫描可能读到中间值，紧接着一路变小的几次读数算同一次骤降。
- 拖卡界面：骤降之前出现过侧视机位（左侧有信息面板，页签只有「特性」的也算），或者找到了朝向选择 UI。
- 确认信号，任一成立即可，干员、召唤物和关卡装置都一样：
  - 检测器：骤降之后的常规机位画面里，候选格上检测到了单位；
  - 待部署区卡片：费用和降幅对得上的那张卡，拖卡前后数量角标减少、进入冷却或者卡片消失（见 card_change）；
  - 剩余可放置角色：拖卡前后减 1。
  有拖卡界面和骤降、却没有任何确认时，仍然算部署，加上“未确认”标记，草稿里列为操作型待确认项。
- 0 费单位没有费用骤降：一段拖卡界面之后，待部署区里 0 费的卡发生变化，就算一次部署。
自动出现的单位（望的跟子、维什戴尔的魂灵之影）没有拖卡界面，也不扣费，不会形成部署。

名字、类别和几技能读拖卡时左侧的信息面板（见 identity.py）。
格子的证据，按优先次序：朝向选择 UI 的中心在侧视机位下离哪个投影格心最近；部署后常规机位的检测框；放下那一刻
常规机位画面上哪个格子变了（拖卡前和放下后的画面逐格比较，见 _drop_tiles）。检测框确认了某个格子时，其他格子的
把握降低；召唤物和关卡装置的检测框落在放下前后没有变化的格子上、别的格子却变了时，不用这个检测框。
候选只取当时没有被占用的格子；干员认得准时还要求格子类型和干员能放置的位置对得上（见
Operator.tile_positions），召唤物和关卡装置只要求在地图内（望的三技能能把棋子放到不可部署的地面上）。
朝向看朝向选择 UI 最后一段出现的各帧（见 direction.py）。
"""

import itertools
import math
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from maavideo2copilot.analyze import evidence
from maavideo2copilot.analyze.detector import Box, OperatorDetector, occupied_tiles
from maavideo2copilot.analyze.direction import DEFAULT_DIRECTION_THRESHOLDS, DirectionJudgement, judge_direction
from maavideo2copilot.analyze.direction_ui import DirectionUi, find_direction_ui
from maavideo2copilot.analyze.identity import COST_ABOVE, COST_BELOW, Identifier, Identity
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import (
    COST_REGION,
    PANEL_LEVEL_REGION,
    PANEL_NAME_REGION,
    PANEL_SKILL_REGION,
    REMAINING_REGION,
    Card,
    PanelText,
    Screen,
    ScreenReader,
)
from maavideo2copilot.analyze.video import Video
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    DeploySignals,
    Direction,
    Evidence,
    Flag,
    Unit,
    UnitKind,
)
from maavideo2copilot.resources import BUILDABLE_POSITIONS

Tile = tuple[int, int]

_DRAG_LOOKBACK = 20.0  # 往前找拖卡界面的最长时间（秒）
_DRAG_GAP = 1.0  # 拖卡界面最晚在骤降前多久结束（秒）
_BEFORE = 3.0  # 拖卡之前取多长时间的常规机位画面判断格子占用（秒）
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
_PATCH = 0.3  # 比较格子变化的范围：格心左右各取相邻格心间距的这么多倍，向上取两倍（单位立在格子上方）
NO_DIRECTION_UI_NOTE = "没找到朝向选择 UI：这是部署前最后一张侧视机位画面，朝向需要对照视频确认"
NO_DIRECTION_UI_UNIT_NOTE = (
    "部署前没有朝向选择界面：这是部署前最后一张侧视机位画面；召唤物和关卡装置没有朝向选择时朝向写“无”"
)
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
class StageGeometry:
    tiles: list[list[dict]]
    normal: dict[Tile, tuple[float, float]]  # 常规机位的投影格心
    side: dict[Tile, tuple[float, float]]  # 侧视机位的投影格心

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
    zero_cost: bool = False  # 0 费单位的部署：没有骤降，before 是拖卡界面的最后一帧

    @property
    def amount(self) -> int:
        """费用降幅。"""
        return 0 if self.zero_cost else self.before.cost - self.after.cost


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


def card_change(before: Sequence[Card] | None, after: Sequence[Card] | None, amount: int) -> CardChange | None:
    """拖下去的那张卡在部署前后的变化：数量角标减少、进入冷却或者卡片消失；没读到卡片或看不出变化时返回 None。

    那张卡是部署前费用和降幅对得上的卡（0 费部署时是 0 费的卡）。部署前后同一种卡（职业图标和费用都相同）按从右往左
    对应：卡片右对齐排列，左边的卡消失或新出现不影响右边的位置。同一种卡在部署后变少了，就是有一张消失了。
    别的卡的变化（主人部署以后新出现的召唤物卡、费用够了亮起来的卡）不算。"""
    if before is None or after is None:
        return None
    for key in dict.fromkeys((c.role, c.cost) for c in before if _fits(c, amount)):
        was = [c for c in before if (c.role, c.cost) == key][::-1]
        now = [c for c in after if (c.role, c.cost) == key][::-1]
        if len(now) < len(was):
            return CardChange("卡片消失", was[len(now)], None)
        for b, a in zip(was, now, strict=False):
            if b.count is not None and a.count is not None and a.count < b.count:
                return CardChange(f"数量 ×{b.count} → ×{a.count}", b, a)
            if a.cooldown and not b.cooldown:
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
    """拖卡前最后一次和放下后稳定下来的“剩余可放置角色”之差；不是 -1 或 0 时（读错、中间有撤退）当作没读到。"""
    last = next((s.remaining for s in reversed(before) if s.remaining is not None), None)
    settled = _settled(after, lambda s: s.remaining)
    if last is None or settled is None:
        return None
    change = settled.remaining - last
    return change if change in (-1, 0) else None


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


def _majority(values: Iterable[bool | None]) -> bool | None:
    """读到的 True 和 False 里多的一方；一样多或都没读到时为 None。"""
    votes = Counter(v for v in values if v is not None)
    return None if votes[True] == votes[False] else votes[True] > votes[False]


def _blurred(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)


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


def tile_candidates(
    center: tuple[float, float], side: dict[Tile, tuple[float, float]], allowed: set[Tile]
) -> list[Candidate[Tile]]:
    """朝向选择 UI 中心附近的格子，按距离给出把握程度。"""
    dist = sorted((math.dist(center, side[t]), t) for t in allowed if t in side)
    if not dist:
        return []
    nearest = dist[0][0]
    weights = [(math.exp(-(d**2) / (2 * _SIGMA**2)), t) for d, t in dist]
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
    before: list[set[Tile]] = field(default_factory=list)
    after: list[tuple[int, set[Tile], list[Box], np.ndarray]] = field(default_factory=list)
    panels: list[tuple[int, PanelText]] = field(default_factory=list)  # (帧号, 信息面板读数)
    side_frame: tuple[int, np.ndarray] | None = None  # 骤降前最后一张侧视机位画面
    icons: list[tuple[int, bool | None]] = field(default_factory=list)  # (帧号, 信息面板上是不是召唤物图标)
    base: tuple[int, np.ndarray] | None = None  # 拖卡前的常规机位画面，和放下后的画面比较格子上的变化


@dataclass(frozen=True)
class Deployment:
    event: DeployEvent
    tile: Tile | None  # 把握最高的格子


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
    ):
        """roster 是编队名单，没拍到编队界面时为空。devices 是本关的关卡装置（tokenCards），summons 按干员名给出
        这名干员的召唤物。"""
        self.video = video
        self.reader = reader
        self.detector = detector
        self.geo = geometry
        self.out_dir = out_dir
        self.identifier = identifier
        self.roster = roster
        self.devices = tuple(devices)
        self.summons = summons
        self.units: list[Unit] = []  # find 用到的全部召唤物和关卡装置候选

    def _units(self, owners: Sequence[str]) -> list[Unit]:
        """一次部署可能的召唤物和关卡装置：owners 各自的召唤物，加上本关的关卡装置。"""
        units = list(dict.fromkeys([u for name in owners for u in self.summons(name)] + list(self.devices)))
        self.units = list(dict.fromkeys([*self.units, *units]))
        return units

    def find(self, samples: Sequence[Sample]) -> list[DeployEvent]:
        """samples 是对局内的扫描结果，按时间排列。

        召唤物的候选取编队名单里各干员的召唤物；没拍到编队界面时，识别每次部署时取这一局在这次部署之前识别出的
        干员的召唤物（召唤物的卡在主人部署以后才出现在待部署区），全部部署识别完以后 units 再补上这一局识别出的
        全部干员的召唤物，草稿按这个完整的集合判断同名冲突。
        预填的干员名和这一局里更早部署的干员相同时，干员离场后又部署了一次：这次部署加上“再部署”标记。
        召唤物和关卡装置可以反复部署，不加这个标记；类别还没定下来的部署也不算已部署的干员。
        """
        by_index = {s.index: s for s in samples}
        deployed: list[Tile] = []
        names: dict[str, None] = {}  # 这一局已部署、确定是干员的名字，按部署顺序
        events = []
        drops = find_cost_drops([s for s in samples if s.screen in (Screen.BATTLE, Screen.BATTLE_SIDE)])
        dragged = {start.index for d in drops if (start := self._drag_start(d, samples)) is not None}
        drops = sorted([*drops, *self._zero_cost_drops(samples, dragged)], key=lambda d: d.after.index)
        for n, drop in enumerate(drops, 1):
            what = "0 费单位的拖卡" if drop.zero_cost else "费用骤降"
            print(f"分析{what} {n}/{len(drops)}（{drop.after.time:.1f} 秒）", file=sys.stderr, flush=True)
            units = self._units(self.roster or list(names))
            result = self._examine(drop, samples, by_index, deployed, len(events) + 1, units)
            if result is None:
                continue
            event = result.event
            if event.name and [c.value for c in event.kind] == [UnitKind.OPERATOR]:
                name = event.name[0].value
                if name in names:
                    event = replace(event, flags=event.flags | {Flag.REDEPLOY})
                names[name] = None
            events.append(event)
            if result.tile is not None:
                deployed.append(result.tile)
        self._units(self.roster or list(names))
        return events

    def _zero_cost_drops(self, samples: Sequence[Sample], dragged: set[int]) -> list[CostDrop]:
        """0 费单位的部署：不属于任何费用骤降的一段侧视机位画面之后，待部署区里 0 费的卡发生了变化。
        点开场上单位也会切到侧视机位，但不会让 0 费的卡变化。"""
        result = []
        for run in side_runs(samples):
            if run[0].index in dragged:
                continue
            end = run[-1]
            before = [s for s in samples if s.index < run[0].index and run[0].time - s.time <= _BEFORE]
            after = [s for s in samples if s.index > end.index and s.time - end.time <= _AFTER]
            if not after:
                continue
            was = next((s.cards for s in reversed(before) if s.cards is not None), None)
            now = _settled([s for s in after if s.time - end.time >= _SETTLE], lambda s: s.cards)
            if card_change(was, now.cards if now else None, 0) is not None:
                result.append(CostDrop(end, after[0], zero_cost=True))
        return result

    def _drag_start(self, drop: CostDrop, samples: Sequence[Sample]) -> Sample | None:
        """骤降前最后一段连续侧视机位画面的第一帧；这段画面要在骤降前 _DRAG_GAP 秒内结束。"""
        start = None
        for s in reversed([s for s in samples if s.index <= drop.before.index]):
            if drop.before.time - s.time > _DRAG_LOOKBACK:
                break
            if s.screen == Screen.BATTLE_SIDE:
                start = s
            elif start is not None or drop.before.time - s.time > _DRAG_GAP:
                break
        return start

    def _read_window(self, drop: CostDrop, drag_start: Sample | None, by_index: dict[int, Sample]) -> _Window:
        fps = self.video.fps
        first = (drag_start or drop.before).index
        start = first - round(_BEFORE * fps)
        ui_start = first - round(_UI_MARGIN * fps)
        stop = drop.after.index + round(_AFTER * fps) + 1
        w = _Window()
        for i, frame in self.video.frames(start, stop):
            sample = by_index.get(i)
            if w.drop_index is None:
                if drop.before.index < i <= drop.after.index:
                    cost = None if drop.zero_cost else self.reader.cost(frame)
                    if (cost is not None and cost < drop.before.cost) or i == drop.after.index:
                        w.drop_index = i
                        continue
                panel = i >= first and sample is not None and sample.screen == Screen.BATTLE_SIDE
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
            if sample is None or sample.screen != Screen.BATTLE:
                continue
            if i < first:
                w.before.append(occupied_tiles(self.detector(frame), self.geo.normal))
                if self.video.time(first) - self.video.time(i) >= _BASE_LEAD:
                    w.base = (i, frame)
            elif w.drop_index is not None and i > w.drop_index:
                boxes = self.detector(frame)
                w.after.append((i, occupied_tiles(boxes, self.geo.normal), boxes, frame))
        return w

    def _panel_evidence(self, panels: list[tuple[int, PanelText]], identity: Identity, number: int) -> Evidence | None:
        """信息面板的证据图。精英化只给朝向判断用，不写进证据说明（证据说明会进草稿）。"""
        if identity.shown is None:
            return None
        index, text = panels[identity.shown]
        img = self.video.frame(index)
        for region in (PANEL_NAME_REGION, PANEL_LEVEL_REGION, PANEL_SKILL_REGION):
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
    ) -> Deployment | None:
        drag_start = self._drag_start(drop, samples)
        w = self._read_window(drop, drag_start, by_index)
        drop_index = w.drop_index if w.drop_index is not None else drop.after.index
        when = self.video.time(drop_index)
        if drag_start is None and not w.ui:
            print(f"  {when:.1f} 秒：骤降前没有拖卡界面，不算部署", file=sys.stderr)
            return None

        run = last_ui_run(w.ui)
        start = run[0][0] if run else None
        panels = final_card(w.panels, start)
        first = drag_start or drop.before
        before = [s for s in samples if s.index < first.index and first.time - s.time <= _BEFORE]
        after = [s for s in samples if s.index > drop_index and 0 <= s.time - when <= _AFTER]
        settled = [s for s in after if s.time - when >= _SETTLE]
        cards_before = next((s for s in reversed(before) if s.cards is not None), None)
        cards_after = _settled(settled, lambda s: s.cards)
        change = card_change(
            cards_before.cards if cards_before else None, cards_after.cards if cards_after else None, drop.amount
        )
        signals = DeploySignals(
            summon_panel=_majority(v for i, v in w.icons if start is None or i >= start),
            cost_drop=drop.amount,
            remaining_change=remaining_change(before, settled),
        )
        identity = self.identifier.identify([text for _, text in panels], bool(run), units, signals, self.roster)
        signals = replace(
            signals,
            operator_card_waiting=self._operator_card_waiting(identity, cards_before.cards if cards_before else None),
        )

        # 当时被占用的格子：之前部署过、拖卡前仍检测得到的格子（没有可用画面时按仍被占用处理）。
        seen_before = set().union(*w.before) if w.before else None
        occupied = {t for t in deployed if seen_before is None or t in seen_before}
        if all(c.value == UnitKind.OPERATOR for c in identity.kind):
            allowed = self.geo.deployable(identity.tile_positions(self.roster)) - occupied
        else:  # 可能是召唤物或关卡装置：只要求在地图内
            allowed = self.geo.in_map() - occupied

        ui_center = None
        if run:
            xs, ys = zip(*(ui.center for _, ui in run), strict=True)
            ui_center = (float(np.median(xs)), float(np.median(ys)))
        primary = tile_candidates(ui_center, self.geo.side, allowed) if ui_center else []

        after_sets = [occ for _, occ, _, _ in w.after]
        need = 1 if len(after_sets) <= 2 else 2
        confirmed = {t for t in allowed if sum(t in occ for occ in after_sets) >= need}
        new_tiles = confirmed - (seen_before or set())

        landed = [a for a in w.after if self.video.time(a[0]) - when >= _SETTLE][:_LANDED_FRAMES]
        hud = [COST_REGION, REMAINING_REGION, *(c.box for s in (cards_before, cards_after) if s for c in s.cards)]
        changes, dropped = ({}, {}) if primary else self._drop_tiles(w.base, [a[3] for a in landed], allowed, hud)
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
        location = tuple(
            sorted(
                (Candidate(t, round(s / total, 3)) for t, s in scores.items() if s / total >= _MIN_CONFIDENCE),
                key=lambda c: -c.confidence,
            )
        )
        top = location[0].value if location else None
        others = [c.value for c in location[1:]]
        direction, direction_evidence = self._direction(w, run, ui_center, top, identity, number)

        confirmations = [
            *(["检测器在格子上看到了单位"] if detected else []),
            *([f"待部署区那张卡{change.note}"] if change else []),
            *(["剩余可放置角色减 1"] if signals.remaining_change == -1 else []),
        ]
        flags = identity.flags(self.roster) | (set() if confirmations else {Flag.UNCONFIRMED})

        panel = self._panel_evidence(panels, identity, number)
        items = [panel] if panel else []
        if w.ui:
            last = w.ui[-1]
            img = evidence.draw_grid(w.ui_frames[last[0]], self.geo.side, self.geo.tiles, top, others, ui=last[1])
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-side.jpg", img)
            items.append(
                Evidence(path, "部署前：朝向选择 UI 与侧视机位的格子网格，突出所选格子", self.video.time(last[0]))
            )
        if direction_evidence is not None:
            items.append(direction_evidence)
        if cards_before is not None and cards_after is not None:
            items.append(self._card_evidence(cards_before, cards_after, change, number))
        if dropped:
            items.append(self._drop_evidence(w.base, landed[0], dropped, top, number))
        if w.after:
            index, _, boxes, frame = next((a for a in w.after if top in a[1]), w.after[0])
            img = evidence.draw_grid(frame, self.geo.normal, self.geo.tiles, top, others, boxes=boxes)
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-grid.jpg", img)
            items.append(Evidence(path, "部署后：常规机位的格子网格与检测框，突出所选格子", self.video.time(index)))
        if not items:  # 没有信息面板、侧视机位和部署后的常规机位画面：至少留下部署那一帧
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-grid.jpg", self.video.frame(drop_index))
            items.append(Evidence(path, "部署时刻的画面", when))

        event = DeployEvent(
            video_time=round(when, 3),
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
        )
        name = identity.name[0].value if identity.name else "未定"
        what = "/".join(_KIND_NAMES[c.value] for c in identity.kind)
        facing = direction[0].value if direction else "未定"
        confirmed_by = "、".join(confirmations) or "没有确认信号，列为待确认"
        print(
            f"  {when:.2f} 秒：部署，{what} {name}，格子 {list(top) if top else '未定'}，朝向 {facing}（{confirmed_by}）",
            file=sys.stderr,
        )
        return Deployment(event, top)

    def _operator_card_waiting(self, identity: Identity, cards: Sequence[Card] | None) -> bool | None:
        """部署的可能是召唤物或关卡装置、又有同名干员时，同名干员的卡这时还在不在待部署区：找职业图标和干员的职业
        相同、费用和干员的部署费用对得上的卡。没读到卡片、或者部署的确定是干员时为 None。"""
        if cards is None or not identity.name or all(c.value == UnitKind.OPERATOR for c in identity.kind):
            return None
        forms = self.identifier.same_name_operators(identity.name[0].value)
        if not forms:
            return None
        return any(
            card.role == form.profession.lower()
            and (
                not costs or card.cost is not None and any(c - COST_BELOW <= card.cost <= c + COST_ABOVE for c in costs)
            )
            for card in cards
            for form, costs in forms
        )

    def _drop_tiles(
        self,
        base: tuple[int, np.ndarray] | None,
        landed: list[np.ndarray],
        allowed: set[Tile],
        hud: Sequence[tuple[int, int, int, int]],
    ) -> tuple[dict[Tile, float], dict[Tile, float]]:
        """放下那一刻的格子证据：拖卡前的常规机位画面和放下后的几张画面逐格比较，取变化在每一张上都在的格子。
        被 HUD（hud 里的区域：费用、剩余可放置角色、待部署区的卡片）挡住的格子不比较，卡片冷却的倒计时也在变。
        返回（各格的变化量，候选格子 -> 把握）：候选最多 _DROP_CANDIDATES 个，把握合计为 1；前后画面整体变了时
        两项都为空，没有哪个格子变化够大时候选为空。"""
        if base is None or not landed:
            return {}, {}
        reference = _blurred(base[1])
        diffs = [np.abs(_blurred(frame) - reference) for frame in landed]
        height, width = reference.shape
        r = self._patch()
        values = {}
        for t in allowed:
            if t not in self.geo.normal:
                continue
            x, y = (round(v) for v in self.geo.normal[t])
            x0, y0, x1, y1 = max(0, x - r), max(0, y - 2 * r), min(width, x + r), min(height, y + r // 2)
            if (
                x0 >= x1
                or y0 >= y1
                or any(x0 < hx1 and hx0 < x1 and y0 < hy1 and hy0 < y1 for hx0, hy0, hx1, hy1 in hud)
            ):
                continue
            values[t] = min(float(d[y0:y1, x0:x1].mean()) for d in diffs)
        if not values or float(np.median(list(values.values()))) > _DROP_NOISE:
            return {}, {}
        top = max(values.values())
        weights = {t: math.exp((v - top) / _DROP_SPREAD) for t, v in values.items() if v >= _DROP_MIN}
        best = sorted(weights.items(), key=lambda item: -item[1])[:_DROP_CANDIDATES]
        total = sum(w for _, w in best)
        return values, {t: w / total for t, w in best}

    def _patch(self) -> int:
        """比较格子变化的半宽（像素）：相邻格心间距的 _PATCH 倍。"""
        centers = np.array(list(self.geo.normal.values()))
        if len(centers) < 2:
            return 10
        gaps = np.sqrt(((centers[:, None] - centers[None]) ** 2).sum(-1))
        np.fill_diagonal(gaps, np.inf)
        return max(6, round(float(np.median(gaps.min(axis=1))) * _PATCH))

    def _card_evidence(self, before: Sample, after: Sample, change: CardChange | None, number: int) -> Evidence:
        """待部署区卡片的前后对比：上面是拖卡前，下面是放下后，黄框标出那张卡。"""
        boxes = [c.box for c in (*before.cards, *after.cards)]
        x0 = min((b[0] for b in boxes), default=self.video.frame(before.index).shape[1] // 2)
        y0 = min((b[1] for b in boxes), default=0)
        strips = []
        for sample, card, label in (
            (before, change.before if change else None, "before"),
            (after, change.after if change else None, "after"),
        ):
            img = self.video.frame(sample.index)
            if card is not None:
                img = evidence.mark_region(img, card.box)
            strip = img[max(0, y0 - 28) :, max(0, x0 - 4) :].copy()
            # OpenCV 的字体没有汉字，图上只写英文和时间，说明写在证据的文字里
            text = f"{label} {self.video.time(sample.index):.1f}s"
            for color, thick in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                cv2.putText(strip, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
            strips.append(strip)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-cards.jpg", np.vstack(strips))
        if change is None:
            note = "待部署区卡片：上面是拖卡前，下面是放下后；没有看出费用和降幅对得上的卡有变化"
        elif change.after is None:
            note = f"待部署区卡片：上面是拖卡前，下面是放下后；黄框是拖下去的那张卡（{_card_name(change.before)}），放下后卡片消失"
        else:
            note = f"待部署区卡片：上面是拖卡前，下面是放下后；黄框是拖下去的那张卡（{_card_name(change.before)}），{change.note}"
        return Evidence(path, note, self.video.time(after.index))

    def _drop_evidence(
        self, base: tuple[int, np.ndarray], landed: tuple, dropped: dict[Tile, float], top: Tile | None, number: int
    ) -> Evidence:
        """放下那一刻的格子证据：放下后的常规机位画面，叠加格子网格，突出变化最大的格子。"""
        index, _, _, frame = landed
        ranked = sorted(dropped, key=lambda t: -dropped[t])
        img = evidence.draw_grid(frame, self.geo.normal, self.geo.tiles, top, ranked)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-drop.jpg", img)
        tiles = "、".join(f"[{t[0]}, {t[1]}]" for t in ranked)
        note = (
            f"放下那一刻的格子证据：和 {self.video.time(base[0]):.1f} 秒拖卡前的常规机位画面相比，"
            f"放下后一直在变的格子依次是 {tiles}"
        )
        return Evidence(path, note, self.video.time(index))

    def _direction(
        self,
        w: _Window,
        run: list[tuple[int, DirectionUi]],
        ui_center: tuple[float, float] | None,
        tile: Tile | None,
        identity: Identity,
        number: int,
    ) -> tuple[tuple[Candidate[Direction], ...], Evidence | None]:
        """朝向的候选和证据图。参考帧是朝向选择 UI 最后一段出现的第一帧，之后这一段里的各帧用来找选定的方向。
        箭头围绕格心统计；还没有格子时围绕菱形中心。没找到朝向选择 UI 时没有候选，证据图是骤降前最后一张侧视机位画面。"""
        if not run:
            if w.side_frame is None:
                return (), None
            index, frame = w.side_frame
            path = evidence.save(self.out_dir, f"deploy-{number:02d}-direction.jpg", frame)
            note = NO_DIRECTION_UI_NOTE if identity.operator or len(identity.kind) > 1 else NO_DIRECTION_UI_UNIT_NOTE
            return (), Evidence(path, note, self.video.time(index))
        indices = [i for i, _ in run[1:]]
        center = self.geo.side.get(tile, ui_center)
        ranges = self.identifier.attack_ranges(identity, self.roster) if tile is not None else ()
        result = judge_direction(
            w.ui_frames[run[0][0]], [w.ui_frames[i] for i in indices], center, tile, self.geo.side, ranges
        )
        shown = indices[result.chosen[-1]] if result.chosen else run[-1][0]
        top = result.candidates[0].value if result.candidates else None
        img = evidence.draw_direction(w.ui_frames[shown], center, DEFAULT_DIRECTION_THRESHOLDS.ring, result, top)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-direction.jpg", img)
        return result.candidates, Evidence(path, _direction_note(result, bool(ranges)), self.video.time(shown))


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
