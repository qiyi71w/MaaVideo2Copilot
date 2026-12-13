"""部署识别：费用骤降、拖卡界面和检测器三个信号互相印证，并给出部署格子的候选。

- 费用骤降：低帧率扫描里费用变少，而且下一次读数仍然低于骤降前；逐帧读取找到骤降的那一帧，作为部署时刻。费用数字
  减少时有一小段递减动画，扫描可能读到中间值，紧接着一路变小的几次读数算同一次骤降。
- 拖卡界面：骤降之前出现过侧视机位（左侧有干员信息面板），或者找到了朝向选择 UI。
- 检测器：骤降之后的常规机位画面里，候选格上检测到了干员。

干员和几技能读拖卡时左侧的信息面板（见 identity.py）。
格子的主要依据是朝向选择 UI 的中心在侧视机位下离哪个投影格心最近；部署后用常规机位的检测框复核。
候选只取可部署、当时没有被占用、格子类型和干员能放置的位置对得上的格子（见 Operator.tile_positions）。
朝向看朝向选择 UI 最后一段出现的各帧（见 direction.py）。
"""

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from maavideo2copilot.analyze import evidence
from maavideo2copilot.analyze.detector import Box, OperatorDetector, occupied_tiles
from maavideo2copilot.analyze.direction import DEFAULT_DIRECTION_THRESHOLDS, DirectionJudgement, judge_direction
from maavideo2copilot.analyze.direction_ui import DirectionUi, find_direction_ui
from maavideo2copilot.analyze.identity import Identifier, Identity
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import (
    PANEL_LEVEL_REGION,
    PANEL_NAME_REGION,
    PANEL_SKILL_REGION,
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


@dataclass(frozen=True)
class CostDrop:
    before: Sample  # 骤降前最后一次读数
    after: Sample  # 骤降后第一次读数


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
    """真正拖下去的那张卡的信息面板读数（帧号, 读数）：朝向选择 UI 最后一段出现以后读到的。
    这之前可能点过别的卡，面板上换过干员。没找到朝向选择 UI 时（run_start 为 None）用全部读数，
    混了两张卡的干员名会因为把握不足列为待确认项。"""
    return list(panels) if run_start is None else [p for p in panels if p[0] >= run_start]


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
        for n, drop in enumerate(drops, 1):
            print(f"分析费用骤降 {n}/{len(drops)}（{drop.after.time:.1f} 秒）", file=sys.stderr, flush=True)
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
                    cost = self.reader.cost(frame)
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
                    w.side_frame = (i, frame)
            if sample is None or sample.screen != Screen.BATTLE:
                continue
            if i < first:
                w.before.append(occupied_tiles(self.detector(frame), self.geo.normal))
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
        panels = final_card(w.panels, run[0][0] if run else None)
        signals = DeploySignals(cost_drop=drop.before.cost - drop.after.cost)
        identity = self.identifier.identify([text for _, text in panels], bool(run), units, signals, self.roster)

        # 当时被占用的格子：之前部署过、拖卡前仍检测得到的格子（没有可用画面时按仍被占用处理）。
        seen_before = set().union(*w.before) if w.before else None
        occupied = {t for t in deployed if seen_before is None or t in seen_before}
        allowed = self.geo.deployable(identity.tile_positions(self.roster)) - occupied

        ui_center = None
        if run:
            xs, ys = zip(*(ui.center for _, ui in run), strict=True)
            ui_center = (float(np.median(xs)), float(np.median(ys)))
        primary = tile_candidates(ui_center, self.geo.side, allowed) if ui_center else []

        after_sets = [occ for _, occ, _, _ in w.after]
        need = 1 if len(after_sets) <= 2 else 2
        confirmed = {t for t in allowed if sum(t in occ for occ in after_sets) >= need}
        new_tiles = confirmed - (seen_before or set())

        scores: dict[Tile, float] = {c.value: c.confidence for c in primary}
        if not primary:
            for t in new_tiles:
                scores[t] = _DETECTOR_ONLY / len(new_tiles)
        else:
            for t in new_tiles - scores.keys():
                scores[t] = 0.1
        if not any(t in confirmed for t in scores):
            print(f"  {when:.1f} 秒：检测器没有确认候选格上出现干员，不算部署", file=sys.stderr)
            return None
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
        shown = next((a for a in w.after if top in a[1]), w.after[0])
        index, _, boxes, frame = shown
        img = evidence.draw_grid(frame, self.geo.normal, self.geo.tiles, top, others, boxes=boxes)
        path = evidence.save(self.out_dir, f"deploy-{number:02d}-grid.jpg", img)
        items.append(Evidence(path, "部署后：常规机位的格子网格与检测框，突出所选格子", self.video.time(index)))

        event = DeployEvent(
            video_time=round(when, 3),
            name=identity.name,
            skill=identity.skill,
            elite=identity.elite,
            location=location,
            direction=direction,
            evidence=tuple(items),
            flags=identity.flags(self.roster),
            kind=identity.kind,
            role=identity.role,
            direction_ui=bool(run),
            signals=signals,
        )
        name = identity.name[0].value if identity.name else "未定"
        what = "/".join(_KIND_NAMES[c.value] for c in identity.kind)
        facing = direction[0].value if direction else "未定"
        print(
            f"  {when:.2f} 秒：部署，{what} {name}，格子 {list(top) if top else '未定'}，朝向 {facing}",
            file=sys.stderr,
        )
        return Deployment(event, top)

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
