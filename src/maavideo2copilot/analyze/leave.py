"""撤退与离场：部署识别和点选之后，看场上单位什么时候离开、是不是作者撤下的（spec“撤退与离场”）。

- 撤退：点开场上单位以后它离开了场上。
  - 占用部署位的单位（干员，以及放下时“剩余可放置角色”减 1 的召唤物，例如桑特拉）沿用技能判断的口径
    （DeployFinder.left_after）：“剩余可放置角色”加 1，单位之后也不是确定还在。技能判断用同一份撤退结果，同一次
    点选不会既算撤退又算释放。
  - 不占部署位的召唤物和关卡装置（棋子、障碍物）看格子：点选前后常规机位上这一格的画面变了，而且变得更像部署
    之前的样子（见 _gone）。点选只对得上一个这样的单位、它的格子又拿不准时，记下的格子没变就看全图，只有一格这样
    变了的也算（见 _gone_elsewhere）。
  - 同名的召唤物或关卡装置有几个同时在场时，点选对不上是哪一个：看哪一格的单位不见了；分不清时列出各个格子。
  - 点开的是预先摆在地图上的装置、它又不见了：同样算撤退，撤退的是预置单位（草稿列为待确认项）。点开时按了装置的
    技能的不是撤下：装置外观可能随技能变了，记进 device_skills，草稿按格子写技能动作。按了技能的依据：点开前头顶有
    就绪标记、点开以后标记消失或换成生效的样子（见 _pressed）；或者装置的技能消耗费用（cost_devices），点开以后
    费用降了（见 _spent），按的是外观随之变了的那一个。
  - 干员撤退返还这次部署实际付出费用的一半（向下取整）：点选前后费用的跳升和部署时的费用降幅对照（见 _refund）。
- 离场列表：撤退以外的离场（被击倒、到时消失、被触发后消耗），不写成动作。
  - 每次部署从放下以后到同一格的下一次部署（同名干员是下一次部署）、或者对局结束，大约每秒看一次格子：格子的画面
    和刚放下时相比变了、又更像部署之前的样子，连续两次，算离场。占用部署位的单位还要“剩余可放置角色”在这时加 1
    （读得出时）。占用部署位的单位这样离场时，先找离场前后点开过它没有（扫描到的点选，没有时逐帧找）：有就是撤退；
    同名单位分不清的一次点选对上了几个同时离场的单位时只算一次撤退，格子列出这几个。
  - 同一格后来又部署了单位、前一个单位没有撤退也没有看出离场时：不占部署位的单位按新部署拖卡前的画面记离场；
    干员和占用部署位的单位要找到这段时间里“剩余可放置角色”加 1 才记，找不到时草稿按再部署和格子占用的规则提问。
  - 原因按画面推断，只供参考：占用部署位的单位是被击倒；其他单位消失时击杀数增加是被触发后消耗，同名单位都在
    部署后差不多同样久消失是到时消失，其余按被击倒。
格子按每张画面当时的视角换算（StageGeometry.at，见 deploy.py）：两张画面视角不同或者拿不准时不拿来逐格比较。
点选以后紧接着又有点选或拖卡时，只看那以前的画面和读数（_next_side）。
"""

import itertools
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from maavideo2copilot.analyze import evidence
from maavideo2copilot.analyze.deploy import DeployFinder, Sample, blurred, tile_boxes
from maavideo2copilot.analyze.screen import Screen
from maavideo2copilot.analyze.skills import ACTIVE, READY, associate, operator_deploy
from maavideo2copilot.draft import DEFAULT_THRESHOLDS
from maavideo2copilot.draft.compiler import uncertainty
from maavideo2copilot.observation import (
    Candidate,
    Departure,
    DeployEvent,
    DeviceSkill,
    Evidence,
    Flag,
    LeaveReason,
    Retreat,
    UnitSelect,
)

Tile = tuple[int, int]
Classify = Callable[[np.ndarray, Sequence[tuple[int, int, int, int]]], list[str | None]]

_LOOK_BEFORE = 4.0  # 点选以前最多往前这么久找常规机位画面（秒）
_SETTLE = 0.4  # 点选结束以后过这么久，画面回到常规机位（秒）
_LOOK_AFTER = 2.0  # 点选结束以后最多看这么久（秒）
_LANDED = 0.8  # 放下以后过这么久，单位落地、画面稳定，取作“在场”的样子（秒）
_PROBE_STEP = 1.0  # 看离场时相邻两次看格子至少相隔这么久（秒）
_GONE_RUN = 2  # 连续这么多次看出不在了，才算离场
_GONE_MIN = 12.0  # 格子上的平均灰度变化至少这么大，才算单位不见了（同 deploy._DROP_MIN）
_NOISE = 8.0  # 全部格子变化的中位数超过它时，两张画面整体变了（机位、特效），不拿来比较（同 deploy._DROP_NOISE）
_REMAINING_NEAR = 1.0  # 看离场时，“剩余可放置角色”加 1 最多比看出不在早或晚这么久（秒）
_REFUND_WITHIN = 1.0  # 撤退以后这么多秒内的费用跳升算返还（秒）
_REFUND_GAP = 0.6  # 返还前后两次费用读数最多相隔这么久（秒）
_REGEN_LOOK = 5.0  # 推算自然回费速度时，看点选以前这么久的费用读数（秒）
_REGEN_STEP = 2  # 相邻两次费用读数增加不超过这么多，才算自然回费（更多的是技能、撤退返还）
_KILLS_NEAR = 0.6  # 单位消失前后这么多秒内击杀数增加，算被触发后消耗（秒）
_LIFETIME_SPREAD = 1.0  # 同名单位在场的时长相差不超过它，算到时消失（秒）
_HIDDEN_BACK = 1.0  # 占用部署位的单位离场时，从最后一次看到它以前这么多秒起逐帧找没扫描到的点选（秒）
_MARKER_LOOK = 3.0  # 点开预置装置前后各看这么久的技能就绪标记，判断按没按技能（秒）
_ACTIVE_RUN = 2  # 点开以后接连读到这么多次技能生效的深色标记，算装置进入了技能状态
MAX_COST = 99  # 费用封顶时读不出返还
REASON_NOTES = {
    LeaveReason.DEFEATED: "被击倒",
    LeaveReason.EXPIRED: "到时消失",
    LeaveReason.CONSUMED: "被触发后消耗",
}


@dataclass(frozen=True)
class _Seen:
    """一次部署的单位离场的画面依据：最后一次还在、第一次看出不在的扫描帧（帧号, 视频时间）。probed 为假时是按同一格
    后来的部署补记的（见 LeaveFinder._infer），gone 只是那时已经不在。"""

    last: tuple[int, float] | None
    gone: tuple[int, float]
    probed: bool = True


class LeaveFinder:
    """撤退和离场列表，见模块说明。samples 是对局内的扫描结果，events 是部署，selects 是点选（按时间排列），
    kills 是 (视频时间, 击杀数) 读数，end 是对局结束的视频时间；classify 是技能就绪标记的分类器，cost_devices 是技能或
    天赋说明提到费用的关卡装置的名字，两者用来判断点开预置装置时按没按技能（见 _pressed、_spent，按了技能的记进
    device_skills，不算撤下）。"""

    def __init__(
        self,
        finder: DeployFinder,
        samples: Sequence[Sample],
        events: Sequence[DeployEvent],
        selects: Sequence[UnitSelect],
        kills: Sequence[tuple[float, int]],
        end: float,
        classify: Classify | None = None,
        cost_devices: frozenset[str] = frozenset(),
    ):
        self.finder = finder
        self.samples = samples
        self.battle = [s for s in samples if s.screen == Screen.BATTLE]
        self.events = events
        self.selects = selects
        self.kills = kills
        self.end = end
        self.classify = classify
        self.cost_devices = cost_devices
        self.device_skills: list[DeviceSkill] = []  # 点开预置装置放的技能，按点选的先后
        self.tiles = {d: e.location[0].value for d, e in enumerate(events) if e.location}
        self._images: dict[int, np.ndarray] = {}
        self._boxes: dict[int, dict[Tile, tuple[slice, slice]]] = {}  # 视角（投影格心表的 id）-> 各格比较的区域
        self._diffs: dict[tuple[int, int], dict[Tile, float] | None] = {}
        self._number = len(selects)  # 逐帧补找到的点选的证据编号接在点选后面
        self._stayed: set[int] = set()  # 点选以后读数或检测框显示单位还在的点选（selects 的下标），不能再改判成撤退
        self._saved = {"retreat": 0, "leave": 0}  # 已经写了几组撤退、离场的证据图

    # ---- 画面 ----

    def _load(self, indices: set[int]) -> None:
        """解码还没读过的扫描帧，存模糊后的灰度图（逐格比较用）。"""
        for i, frame in self.finder.video.pick(i for i in indices if i not in self._images):
            self._images[i] = blurred(frame)

    def _view(self, index: int) -> dict[Tile, tuple[float, float]] | None:
        """第 index 帧的视角（常规机位的投影格心）：只有一种、而且确定（StageGeometry.at）时才有，否则为 None。"""
        views = self.finder.geo.at(index)
        return views[0].normal if len(views) == 1 and views[0].known else None

    def _diff(self, a: int, b: int) -> dict[Tile, float] | None:
        """两张扫描帧各格的平均灰度变化。两帧的视角不同或者拿不准（移镜）、整幅画面都变了（机位、特效）、画面没读到
        时为 None。"""
        key = (min(a, b), max(a, b))
        if key not in self._diffs:
            view = self._view(a)
            if a not in self._images or b not in self._images or view is None or self._view(b) != view:
                return None
            if id(view) not in self._boxes:
                self._boxes[id(view)] = tile_boxes(view, self._images[a].shape)
            diff = np.abs(self._images[a] - self._images[b])
            result = {t: float(diff[box].mean()) for t, box in self._boxes[id(view)].items()}
            self._diffs[key] = None if not result or float(np.median(list(result.values()))) > _NOISE else result
        return self._diffs[key]

    def _before(self, when: float, within: float = _LOOK_BEFORE) -> Sample | None:
        """when 以前 within 秒内最后一张常规机位扫描帧。"""
        return next((s for s in reversed(self.battle) if when - within <= s.time < when), None)

    def _after(self, when: float, until: float | None = None) -> list[Sample]:
        """when 以后 _SETTLE 到 _LOOK_AFTER 秒内（给了 until 时到 until 以前）最早和最晚的两张常规机位扫描帧。"""
        after = [
            s
            for s in self.battle
            if when + _SETTLE <= s.time <= when + _LOOK_AFTER and (until is None or s.time < until)
        ]
        return [after[0], after[-1]] if len(after) >= 2 else after

    def _next_side(self, when: float) -> float | None:
        """when 以后下一段侧视机位（下一次点选或拖卡，中间隔着常规机位画面）开始的时刻；没有时为 None。"""
        battle = False
        for s in self.samples:
            if s.time <= when:
                continue
            if s.screen == Screen.BATTLE:
                battle = True
            elif s.screen == Screen.BATTLE_SIDE and battle:
                return s.time
        return None

    def _previous_side(self, when: float) -> float | None:
        """when 以前上一段侧视机位（上一次点选或拖卡，中间隔着常规机位画面）结束的时刻；没有时为 None。"""
        battle = False
        for s in reversed(self.samples):
            if s.time >= when:
                continue
            if s.screen == Screen.BATTLE:
                battle = True
            elif s.screen == Screen.BATTLE_SIDE and battle:
                return s.time
        return None

    def _absent(self, d: int) -> Sample | None:
        """第 d 次部署拖卡以前最后一张常规机位扫描帧：格子上还没有这个单位时的样子。"""
        drags = self.finder.drags
        start = drags[d][0] if d < len(drags) else round(self.events[d].video_time * self.finder.video.fps)
        return next((s for s in reversed(self.battle) if s.index < start), None)

    def _gone(
        self, tile: Tile, before: Sample, after: Sequence[Sample], absent: Sample | None, compare: bool = False
    ) -> bool | None:
        """before 时 tile 上的单位到 after 的各张画面上都不见了：格子的画面变化够大，而且（absent 可比时）比起 before
        更像部署以前（absent）的样子。画面不可比时为 None。compare 为真时 absent 也必须可比（视角相同、画面整体没变）：
        不占部署位的单位撤退只有画面这一个依据，只凭格子变了说明不了单位不在（例如装置换了外观）。"""
        if not after:
            return None
        verdicts = []
        for s in after:
            changed = self._diff(before.index, s.index)
            back = self._diff(absent.index, s.index) if absent is not None else None
            if back is not None and tile not in back:
                back = None
            if changed is None or tile not in changed or (compare and absent is not None and back is None):
                return None
            verdicts.append(changed[tile] >= _GONE_MIN and (back is None or back[tile] < changed[tile]))
        return all(verdicts)

    def _image(self, sample: Sample, tile: Tile | None, name: str, note: str) -> Evidence:
        """证据图：tile 按这一帧的视角（有几种可能的视角时取可能性最大的一种）叠加格子网格。"""
        frame = self.finder.video.frame(sample.index)
        views = [g for g in self.finder.geo.at(sample.index) if tile in g.normal]
        if tile is not None and views:
            geo = max(views, key=lambda g: g.weight)
            frame = evidence.draw_grid(frame, geo.normal, geo.tiles, tile)
        return Evidence(evidence.save(self.finder.out_dir, name, frame), note, sample.time)

    # ---- 读数 ----

    def occupies(self, d: int) -> bool:
        """第 d 次部署的单位占用部署位：确定是干员，或者放下时“剩余可放置角色”减 1。"""
        e = self.events[d]
        return operator_deploy(e) or e.signals.remaining_change == -1

    def _remaining_steps(self, start: float, end: float) -> list[tuple[Sample, Sample]] | None:
        """start 到 end 之间“剩余可放置角色”的稳定读数加 1 的前后两次读数；稳定读数不到两次（读不出）时为 None。"""
        reads = [s for s in self.battle if start <= s.time <= end and s.remaining is not None]
        stable = [a for a, b in itertools.pairwise(reads) if a.remaining == b.remaining]
        if len(stable) < 2:
            return None
        return [(a, b) for a, b in itertools.pairwise(stable) if b.remaining - a.remaining == 1]

    def _claimed(self, retreats: Sequence[Retreat]) -> list[float]:
        """撤退占用部署位的单位时“剩余可放置角色”加的那次 1：每次撤退认领前后 _REMAINING_NEAR 秒内离它最近、还没有
        被认领的一次加 1，返回这些加 1 之后第一次稳定读数的时刻。认领了的加 1 不再算别的单位离场的依据。"""
        steps = self._remaining_steps(-math.inf, math.inf) or []
        claimed: list[float] = []
        for r in sorted(retreats, key=lambda r: r.video_time):
            if r.preplaced is not None or (r.deploy is not None and not self.occupies(r.deploy)):
                continue
            near = [
                (abs(r.video_time - b.time), b.time)
                for a, b in steps
                if a.time - _REMAINING_NEAR <= r.video_time <= b.time + _REMAINING_NEAR and b.time not in claimed
            ]
            if near:
                claimed.append(min(near)[1])
        return claimed

    def _remaining_up(self, start: float, end: float, claimed: Sequence[float] = ()) -> bool | None:
        """start 到 end 之间“剩余可放置角色”的稳定读数有过一次没有被撤退认领（见 _claimed）的加 1；读不出时为 None。"""
        steps = self._remaining_steps(start, end)
        if steps is None:
            return None
        return any(not _claimed_step(a, b, claimed) for a, b in steps)

    def _refund(self, select: UnitSelect, until: float | None) -> tuple[int | None, int]:
        """撤退时费用的跳升，以及这次跳升里可能含有的自然回费。跳升取点开以后到面板消失后 _REFUND_WITHIN 秒内（紧接着
        又有点选或拖卡时到 until 为止，之后的跳升算那一次的），相邻两次费用读数（相隔不超过 _REFUND_GAP 秒）最大的一次
        增加，之后的读数没有回落（不是误读）。自然回费按点选以前的回费速度（_regen_rate）乘以这两次读数的间隔，向上
        取整；推不出回费速度时为 0。费用封顶、读不出时跳升为 None。"""
        stop = select.end + _REFUND_WITHIN if until is None else min(select.end + _REFUND_WITHIN, until)
        costs = [
            (s.time, s.cost)
            for s in self.samples
            if s.cost is not None and select.start - _REFUND_GAP <= s.time <= stop
        ]
        best: tuple[int, float] | None = None  # (跳升, 两次读数的间隔)
        for k in range(1, len(costs)):
            (t0, c0), (t1, c1) = costs[k - 1], costs[k]
            if t1 - t0 > _REFUND_GAP or c0 >= MAX_COST or c1 >= MAX_COST:
                continue
            if all(c >= c1 for _, c in costs[k + 1 : k + 3]) and (best is None or c1 - c0 > best[0]):
                best = (c1 - c0, t1 - t0)
        if best is None or any(c >= MAX_COST for _, c in costs):
            return None, 0
        rate = self._regen_rate(select.start)
        return best[0], math.ceil(rate * best[1] - 1e-9) if rate else 0

    def _regen_rate(self, when: float) -> float | None:
        """when 以前 _REGEN_LOOK 秒内常规机位上的自然回费速度（每秒几点）：相邻两次费用读数的小幅增加（不超过
        _REGEN_STEP，更大的是技能或返还）加起来除以这段时间。读数不够、费用封顶时为 None。"""
        costs = [
            (s.time, s.cost)
            for s in self.battle
            if s.cost is not None and s.cost < MAX_COST and when - _REGEN_LOOK <= s.time < when
        ]
        if len(costs) < 2 or costs[-1][0] - costs[0][0] <= 0:
            return None
        gained = sum(c1 - c0 for (_, c0), (_, c1) in itertools.pairwise(costs) if 0 < c1 - c0 <= _REGEN_STEP)
        return gained / (costs[-1][0] - costs[0][0])

    def _expected(self, d: int) -> int | None:
        """第 d 次部署的干员撤退时应返还的费用：部署时的费用降幅（实际付出的费用）的一半，向下取整。不是干员、
        没有费用骤降（费用封顶、部署时返还费用）时为 None。"""
        e = self.events[d]
        paid = e.signals.cost_drop
        return paid // 2 if operator_deploy(e) and paid else None

    def _kills_rose(self, start: float, end: float) -> bool:
        values = [k for t, k in self.kills if start - _KILLS_NEAR <= t <= end + _KILLS_NEAR]
        return len(values) >= 2 and max(values) > values[0]

    # ---- 撤退 ----

    def _candidates(self, select: UnitSelect) -> list[int]:
        """点选可能对应的部署：对上了一次部署时就是它；面板上的名字有几个同名的单位同时在场时是它们全部。"""
        if select.deploy is not None:
            return [select.deploy]
        if not select.name or select.name[0].confidence < 0.5:
            return []
        return associate(self.events, select.start, select.name[0].value)

    def _retreat(self, k: int, select: UnitSelect, retreated: set[int]) -> Retreat | None:
        candidates = [d for d in self._candidates(select) if d in self.tiles and d not in retreated]
        before = self._before(select.start)
        until = self._next_side(select.end)  # 紧接着的下一次操作以后的画面和读数算那一次的
        after = self._after(select.end, until)
        self._load({s.index for s in [*([before] if before else []), *after]} | self._absent_indices(candidates))
        gone: list[int] = []
        if candidates and len(candidates) == 1 and self.occupies(candidates[0]):
            d = candidates[0]
            if self.finder.left_after(self.samples, select, self.tiles[d], until):
                gone = [d]
            elif self.finder.remaining_across(
                self.samples, select.start, select.end, until
            ) == 0 or self.finder.present_after(self.samples, self.tiles[d], select.end, until):
                self._stayed.add(k)  # 读数或检测框显示单位还在：放了技能或只是看了看
                return None
        elif candidates:
            occupying = any(self.occupies(d) for d in candidates)
            change = self.finder.remaining_across(self.samples, select.start, select.end, until)
            triggered = self._kills_rose(select.start, select.end)
            if not occupying and triggered:
                return None  # 不占部署位的单位这时被敌人触发了（例如夹子）：是被触发后消耗，按离场记
            # 剩余数没变时占部署位的单位都还在；同名的召唤物、关卡装置撤下本来就不改剩余数，仍按它那一格空没空判断
            unchanged = occupying and change == 0
            gone = [
                d
                for d in candidates
                if not (unchanged and (triggered or self.occupies(d)))
                and before is not None
                and self._gone(self.tiles[d], before, after, self._absent(d), compare=not self.occupies(d))
            ]
            if unchanged and not gone:
                self._stayed.add(k)  # 放了技能或只是看了看
                return None
            if occupying and change == 1 and not gone:
                gone = candidates  # 有单位撤下了，分不清是哪一个
            if not gone and len(candidates) == 1 and not occupying and before is not None:
                gone = self._gone_elsewhere(candidates[0], before, after)
        if gone:
            tiles = [self.tiles[d] for d in gone]
            deploy, preplaced = (gone[0] if len(gone) == 1 else None), None
        else:
            # 点开的是预先摆在地图上的单位：名字和场上部署的单位相同时，部署的那几个都还在，也看预置单位
            name = select.name[0].value if select.name and select.name[0].confidence >= 0.5 else None
            spots = [t for t, u in self.finder.preplaced.items() if u.name == name]
            if before is None or not spots:
                return None
            pressed = [t for t in spots if self._pressed(select, t, until)]
            if not pressed and name in self.cost_devices and self._spent(select, until):
                # 技能消耗费用的装置：点开以后费用降了，按了技能；按的是外观随之变了的那一个
                pressed = [t for t in spots if self._gone(t, before, after, None)]
            if len(pressed) == 1 and name is not None:
                # 按了装置的技能（外观可能随技能变了，装置还在）：写按格子的技能动作，不算撤下
                self.device_skills.append(DeviceSkill(k, name, pressed[0], select.evidence))
                print(f"  {select.end:.1f} 秒：点开预置装置 {name} {list(pressed[0])} 放了技能", file=sys.stderr)
                return None
            tiles = [t for t in spots if self._gone(t, before, after, None)]
            if not tiles:
                return None
            deploy, preplaced = None, name
        share = round(1 / len(tiles), 3)
        location = tuple(Candidate(t, 1.0 if len(tiles) == 1 else share) for t in tiles)
        refund, regen = (
            self._refund(select, until) if deploy is not None and operator_deploy(self.events[deploy]) else (None, 0)
        )
        expected = self._expected(deploy) if deploy is not None else None
        return self._record(select, k, deploy, location, (refund, regen, expected), before, after, preplaced)

    def _pressed(self, select: UnitSelect, tile: Tile, until: float | None) -> bool:
        """点开预置装置按了技能：点开以前 _MARKER_LOOK 秒内这一格头顶读到过技能就绪标记，面板消失以后（到下一次操作
        为止）读得到标记、却一次也不是就绪（标记随按技能消失或换成生效的样子）；或者面板消失以后接连读到技能生效的
        深色标记。检测框看得出装置随点选不见了（DeployFinder.boxes_vanished）时不算。没有读标记的模型（classify 为
        None）时看不出来。"""
        if self.classify is None or self.finder.boxes_vanished(self.samples, select, tile, until):
            return False
        stop = select.end + _MARKER_LOOK if until is None else min(select.end + _MARKER_LOOK, until)
        before = self.finder.marker_reads(self.samples, tile, select.start - _MARKER_LOOK, select.start, self.classify)
        after = self.finder.marker_reads(self.samples, tile, select.end + _SETTLE, stop, self.classify)
        seen = [c for _, c in after if c is not None]
        if sum(c == ACTIVE for c in seen) >= _ACTIVE_RUN:
            return True
        return any(c == READY for _, c in before) and bool(seen) and READY not in seen

    def _spent(self, select: UnitSelect, until: float | None) -> bool:
        """点开以后费用降了：面板消失以后到下一次操作（until）以前第一次稳定的费用读数（相邻两次相同）比点开以前、
        上一次操作结束以后最后一次稳定的读数低。自然回费和撤退返还只会让费用涨，前后紧挨着的部署都算别的操作、扣的
        费用不在这两段读数之间，所以降下去的只能是这次点开花的。读不出稳定读数时为 False。"""

        def stable(start: float, stop: float) -> list[int]:
            reads = [s.cost for s in self.samples if s.cost is not None and start < s.time < stop]
            return [a for a, b in itertools.pairwise(reads) if a == b]

        since = self._previous_side(select.start)
        start = select.start - _LOOK_BEFORE if since is None else max(select.start - _LOOK_BEFORE, since)
        before = stable(start, select.start)
        after = stable(select.end, math.inf if until is None else until)
        return bool(before and after) and after[0] < before[-1]

    def _gone_elsewhere(self, d: int, before: Sample, after: Sequence[Sample]) -> list[int]:
        """不占部署位的单位格子拿不准（部署时的格子要列为待确认项）、在记下的格子上又看不出不见了时，看全图：只有一格
        在点开前后变了、又回到这个单位部署以前的样子（见 _gone），就是它撤下了，返回 [d]；没有或不止一格时为空。
        这时之前部署记下的格子都不算，那里的变化可能是那个单位的。"""
        if not uncertainty(self.events[d].location, DEFAULT_THRESHOLDS.location):
            return []
        absent, view = self._absent(d), self._view(before.index)
        if absent is None or view is None:
            return []
        others = {t for n, t in self.tiles.items() if n != d and self.events[n].video_time < before.time}
        spots = [t for t in self.finder.geo.in_map() if t in view and t not in others]
        hits = [t for t in spots if self._gone(t, before, after, absent, compare=True)]
        return [d] if len(hits) == 1 else []

    def _absent_indices(self, candidates: Sequence[int]) -> set[int]:
        return {s.index for d in candidates if (s := self._absent(d)) is not None}

    def _record(
        self,
        select: UnitSelect,
        k: int | None,
        deploy: int | None,
        location: tuple[Candidate[Tile], ...],
        paid: tuple[int | None, int, int | None],
        before: Sample | None,
        after: Sequence[Sample],
        preplaced: str | None,
    ) -> Retreat:
        self._saved["retreat"] += 1
        n = self._saved["retreat"]
        tile = location[0].value if len(location) == 1 else None
        items = list(select.evidence)
        if before is not None:
            items.append(
                self._image(before, tile, f"retreat-{n:02d}-before.jpg", "撤退前：常规机位画面，突出这名单位的格子")
            )
        if after:
            items.append(self._image(after[-1], tile, f"retreat-{n:02d}-after.jpg", "撤退后：这名单位已经不在格子上"))
        what = (
            f"第 {deploy + 1} 次部署的单位"
            if deploy is not None
            else f"预置单位 {preplaced}"
            if preplaced
            else "同名单位之一"
        )
        cells = "、".join(f"[{c.value[0]}, {c.value[1]}]" for c in location)
        refund, regen, expected = paid
        note = f"，返还 {refund}，应返还 {expected}" if expected is not None else ""
        print(f"  {select.end:.1f} 秒：撤退，{what}（格子 {cells}{note}）", file=sys.stderr)
        return Retreat(
            video_time=select.end,
            select=k,
            deploy=deploy,
            location=location,
            refund=refund,
            expected=expected,
            evidence=tuple(items),
            preplaced=preplaced,
            regen=regen,
        )

    # ---- 离场 ----

    def _next(self, d: int) -> int | None:
        """第 d 次部署之后，同一格（干员还有同名干员）的下一次确定的部署：那时这个单位一定已经不在原来的格子上了。
        格子拿不准（把握不够、视角拿不准）或者没有确认的部署不算：它的格子只是猜的，说明不了前一个单位已经不在。"""
        e = self.events[d]
        tile = self.tiles.get(d)
        for n in range(d + 1, len(self.events)):
            later = self.events[n]
            if later.flags & {Flag.UNCONFIRMED, Flag.VIEW_UNKNOWN, Flag.VIEW_MOVING}:
                continue
            same_tile = (
                tile is not None
                and later.location
                and later.location[0].value == tile
                and not uncertainty(later.location, DEFAULT_THRESHOLDS.location)
            )
            same_operator = operator_deploy(e) and operator_deploy(later) and later.name[0].value == e.name[0].value
            if same_tile or same_operator:
                return n
        return None

    def _window(self, d: int, retreats: Sequence[Retreat]) -> float:
        """第 d 次部署的单位最晚在场到什么时候：撤退、同一格的下一次部署、同名干员的下一次部署或者对局结束。"""
        later = self._next(d)
        stops = [r.video_time for r in retreats if r.deploy == d]
        return min([*stops, *([self.events[later].video_time] if later is not None else []), self.end])

    def _probe(self, d: int, stop: float, claimed: Sequence[float]) -> _Seen | None:
        """第 d 次部署的单位放下以后到 stop 之间第一次连续看出不在的时刻；看不出时为 None。claimed 是撤退认领的
        “剩余可放置角色”加 1（见 _claimed），不算这个单位离场的依据。"""
        tile = self.tiles.get(d)
        absent = self._absent(d)
        start = self.events[d].video_time + _LANDED
        picks: list[Sample] = []
        for s in self.battle:
            if start <= s.time < stop and (not picks or s.time - picks[-1].time >= _PROBE_STEP):
                picks.append(s)
        if tile is None or absent is None or len(picks) < 1 + _GONE_RUN:
            return None
        self._load({absent.index, *(s.index for s in picks)})
        present = picks[0]
        shown = self._diff(absent.index, present.index)
        if shown is None or tile not in shown or shown[tile] < _GONE_MIN:
            return None  # 放下以后格子看不出有单位（例如落地即消耗），跟不住
        run: list[Sample] = []
        last = present
        for s in picks[1:]:
            verdict = self._gone(tile, present, [s], absent)
            if verdict is None:
                continue
            if not verdict:
                run, last = [], s
                continue
            run.append(s)
            if len(run) < _GONE_RUN:
                continue
            if (
                self.occupies(d)
                and self._remaining_up(last.time - _REMAINING_NEAR, run[0].time + _REMAINING_NEAR, claimed) is False
            ):
                run, last = [], s  # 剩余可放置角色没有加 1：格子上是别的东西挡住了
                continue
            return _Seen((last.index, last.time), (run[0].index, run[0].time))
        return None

    def _missed_select(self, d: int, seen: _Seen, used: set[int]) -> tuple[int | None, UnitSelect] | None:
        """占用部署位的单位离场前后这名单位的点选（selects 的下标，点选）：扫描到的点选（同名单位分不清的点选也算，
        used 是已经算作撤退的点选）里没有时逐帧找。有就是撤退。点选以后单位还在的不算：第一次判断时读数或检测框显示
        它还在（_stayed；逐帧找到的面板和这样的点选是同一次时也不算），或者面板消失、画面稳定以后最后一次看到它还在
        （seen.last）。"""
        last = seen.last[1] if seen.last else seen.gone[1] - _PROBE_STEP
        for k, s in enumerate(self.selects):
            if (
                k not in used
                and k not in self._stayed
                and d in self._candidates(s)
                and last - _SETTLE < s.end <= seen.gone[1]
            ):
                return k, s
        fps = self.finder.video.fps
        self._number += 1
        read = self.finder.hidden_select(round((last - _HIDDEN_BACK) * fps), seen.gone[0], self.events, self._number, d)
        stayed = [self.selects[k] for k in self._stayed]
        if (
            read is None
            or read.select.end <= last - _SETTLE
            or any(s.start <= read.select.end and read.select.start <= s.end for s in stayed)
        ):
            return None
        return None, read.select

    def _departure(self, d: int, seen: _Seen, reason: LeaveReason) -> Departure:
        self._saved["leave"] += 1
        n = self._saved["leave"]
        tile = self.tiles.get(d)
        by_index = {s.index: s for s in self.battle}
        items = []
        if seen.last is not None and seen.last[0] in by_index:
            items.append(
                self._image(by_index[seen.last[0]], tile, f"leave-{n:02d}-before.jpg", "离场前：这名单位还在格子上")
            )
        gone = by_index[seen.gone[0]]
        items.append(self._image(gone, tile, f"leave-{n:02d}-after.jpg", "离场后：这名单位已经不在格子上"))
        print(f"  {gone.time:.1f} 秒：离场，第 {d + 1} 次部署的单位（{REASON_NOTES[reason]}）", file=sys.stderr)
        return Departure(d, round(gone.time, 3), reason, tuple(items))

    def find(self) -> tuple[list[Retreat], list[Departure]]:
        """撤退和离场列表，各按时间排列。"""
        retreats: list[Retreat] = []
        for k, select in enumerate(self.selects):
            r = self._retreat(k, select, {r.deploy for r in retreats if r.deploy is not None})
            if r is not None:
                retreats.append(r)
        seen: dict[int, _Seen] = {}
        claimed = self._claimed(retreats)
        for d in range(len(self.events)):
            if not any(r.deploy == d for r in retreats):
                found = self._probe(d, self._window(d, retreats), claimed)
                if found is not None:
                    seen[d] = found
        for d in range(len(self.events)):
            if d not in seen and not any(r.deploy == d for r in retreats):
                found = self._infer(d, claimed)
                if found is not None:
                    seen[d] = found
        used = {r.select for r in retreats if r.select is not None}
        missed = {d: found for d in seen if self.occupies(d) and (found := self._missed_select(d, seen[d], used))}
        by_select: dict[int | None, list[int]] = {}
        for d, (k, _) in missed.items():
            by_select.setdefault(k, []).append(d)
        for d, (k, select) in missed.items():
            # 占用部署位的单位离场前后点开过它：是撤退。同名单位分不清的一次点选，对上了几个同时离场的单位时只算一次
            # 撤退，格子列出这几个
            group = by_select[k] if k is not None else [d]
            if d != group[0]:
                continue
            for g in group:
                del seen[g]
            share = 1.0 if len(group) == 1 else round(1 / len(group), 3)
            location = tuple(Candidate(self.tiles[g], share) for g in group)
            one = d if len(group) == 1 else None
            until = self._next_side(select.end)
            refund, regen = (
                self._refund(select, until) if one is not None and operator_deploy(self.events[d]) else (None, 0)
            )
            expected = self._expected(d) if one is not None else None
            before, after = self._before(select.start), self._after(select.end, until)
            paid = (refund, regen, expected)
            retreats.append(self._record(select, k, one, location, paid, before, after, None))
        reasons = self._reasons(seen)
        departures = [self._departure(d, s, reasons[d]) for d, s in sorted(seen.items(), key=lambda x: x[1].gone)]
        return sorted(retreats, key=lambda r: r.video_time), departures

    def _infer(self, d: int, claimed: Sequence[float]) -> _Seen | None:
        """同一格（同名干员）后来又确定部署了（见 _next）、第 d 次部署的单位没有撤退也没有看出离场时补记离场：不占
        部署位的单位要新部署拖卡前最后一张常规机位画面上这一格确实空了（和刚放下时比较，见 _gone）；占用部署位的单位要
        在这段时间里看到没有被撤退认领（见 _claimed）的“剩余可放置角色”加 1。"""
        later = self._next(d)
        if later is None:
            return None
        free = self._absent(later)
        start = self.events[d].video_time
        if free is None or free.time <= start:
            return None
        if self.occupies(d):
            return self._remaining_step(start, free.time, claimed)
        present = next((s for s in self.battle if start + _LANDED <= s.time < free.time), None)
        absent, tile = self._absent(d), self.tiles.get(d)
        if present is None or tile is None:
            return None
        self._load({present.index, free.index, *([absent.index] if absent else [])})
        if self._gone(tile, present, [free], absent) is not True:
            return None
        last = self._before(free.time, free.time - start)
        return _Seen((last.index, last.time) if last else None, (free.index, free.time), probed=False)

    def _remaining_step(self, start: float, end: float, claimed: Sequence[float]) -> _Seen | None:
        """start 到 end 之间最后一次没有被撤退认领的“剩余可放置角色”加 1 的前后两张扫描帧。"""
        for a, b in reversed(self._remaining_steps(start + 1e-9, end) or []):
            if not _claimed_step(a, b, claimed):
                return _Seen((a.index, a.time), (b.index, b.time))
        return None

    def _reasons(self, seen: dict[int, _Seen]) -> dict[int, LeaveReason]:
        """各次离场的原因：占用部署位的单位是被击倒。其他单位：消失前后击杀数增加是被触发后消耗；其余的里同名的至少
        两次离场、每次在场的时长相差不超过 _LIFETIME_SPREAD 秒是到时消失，再其余按被击倒。"""
        reasons = {}
        lifetimes: dict[str, list[int]] = {}
        for d, s in seen.items():
            if self.occupies(d):
                reasons[d] = LeaveReason.DEFEATED
                continue
            start = s.last[1] if s.last else s.gone[1]
            if self._kills_rose(start, s.gone[1]):
                reasons[d] = LeaveReason.CONSUMED
                continue
            reasons[d] = LeaveReason.DEFEATED
            if self.events[d].name and s.probed:
                lifetimes.setdefault(self.events[d].name[0].value, []).append(d)
        for members in lifetimes.values():
            spans = [seen[d].gone[1] - self.events[d].video_time for d in members]
            if len(members) >= 2 and max(spans) - min(spans) <= _LIFETIME_SPREAD:
                reasons.update(dict.fromkeys(members, LeaveReason.EXPIRED))
        return reasons


def _claimed_step(a: Sample, b: Sample, claimed: Sequence[float]) -> bool:
    """a、b 两次稳定读数之间的那次加 1 被撤退认领了（claimed 里有落在 a 之后、b 及以前的时刻）。"""
    return any(a.time < t <= b.time for t in claimed)
