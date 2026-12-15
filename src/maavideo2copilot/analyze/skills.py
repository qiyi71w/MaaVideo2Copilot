"""技能就绪、释放与后续证据：部署识别之后，看点选场上单位和场上单位头顶的技能就绪标记。

- 点选场上单位（DeployFinder.selects 读画面）：作者点开场上的单位时，画面切到侧视机位，左侧出现这名单位的信息面板，
  单位周围出现菱形和技能、撤退按钮。它和拖卡部署的区别是没有费用骤降、面板来自场上的单位：不属于任何一次部署的
  那段侧视机位画面，面板上的名字对得上这时还在场上的部署（见 associate），才算点选了这名单位。点选时镜头会移到
  被点开的单位上（评估视频上不同格子的单位，菱形都在画面同一处），菱形的位置因此定不了格子。
- 技能就绪标记：手动触发的技能点满以后，场上单位头顶出现黄色菱形的就绪标记。用 MAA 判断技能好了没有的同一个模型
  （skill_ready_cls.onnx）在常规机位的扫描帧上逐个单位判断，裁图的位置也和 MAA 相同：格心向左 28、向上 140 像素起
  64×64 的方块（见 marker_box）。模型分三类：就绪（READY）、没有标记（IDLE）、标记换成深色（ACTIVE，评估视频上
  手动释放以后技能生效期间是这样）。就绪标记会闪，一两秒里有一秒左右读成没有，相隔不超过 _READY_GAP 秒的就绪
  读数连成一段（见 ready_spans）。自动触发的技能没有就绪标记。
- 释放（见 skill_events）：手动技能要点开单位、点技能按钮才放。就绪的一段里有这名单位的点选，点选以后标记消失
  （或者换成深色），这次点选就是释放，释放时刻取面板消失的时刻。点开以后标记还在（最后一次就绪读数比面板消失
  晚 _RELEASE_LAG 秒以上）的点选没有放技能，可能还有充能时除外：那时看不出点没点技能，记为拿不准的点选。点选以后
  单位不在了（撤退）不算释放。
- 后续证据（见 revise）：之后点开同一名单位时面板上再读到的名字和几技能、攻击范围高亮给出的朝向，
  部署后常规机位检测框持续框到的格子，以及就绪标记（手动技能才有）都用来修正部署时拿不准的读数，修正以后草稿再
  按阈值决定要不要列待确认项。
格子都按部署识别用的同一份 StageGeometry 换算（见 deploy.py）。
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
import onnxruntime as ort

from maavideo2copilot.analyze.identity import Identity
from maavideo2copilot.analyze.ocr import session_options
from maavideo2copilot.draft import DEFAULT_THRESHOLDS
from maavideo2copilot.draft.compiler import Thresholds, uncertainty
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    Evidence,
    Flag,
    SkillEvent,
    SkillInfo,
    SkillTrigger,
    UnitKind,
    UnitSelect,
)

Tile = tuple[int, int]
Region = tuple[int, int, int, int]  # (x0, y0, x1, y1)

READY, IDLE, ACTIVE = "ready", "idle", "active"
_CLASSES = (ACTIVE, IDLE, READY)  # 模型输出的顺序（MAA 的 c、n、y）
_MARKER_MOVE = (-28, -140, 64, 64)  # 就绪标记的裁图相对格心的位置和大小（MAA 的 BattleSkillReady.rectMove）
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_MIN_PROB = 0.6  # 最可能的一类至少有这么大的概率，才算读出了；否则这一帧按读不到处理

_READY_GAP = 1.6  # 两次就绪读数相隔不超过它（秒），算同一段就绪：标记闪烁时最长约 1.2 秒读成没有
_READY_MIN = 2  # 一段就绪至少要有这么多次就绪读数，只读到一次的是误读
_SELECT_LEAD = 0.3  # 点选最早可以比第一次就绪读数早这么久（秒）：标记出现在两张扫描帧之间
_RELEASE_LAG = 0.6  # 释放以后标记还会留一会儿（评估视频上约 0.3 秒）：点选开始不晚于最后一次就绪读数加这么久
_ACTIVE_WITHIN = 3.0  # 点选结束以后这么多秒内读到深色标记，算这次点选放了技能
_READABLE = 0.5  # 这名单位在场的常规机位扫描帧里，至少有这么多比例读得到标记位置，才算看得出放没放过技能


def marker_box(center: tuple[float, float]) -> Region:
    """格心在 center 的场上单位，头顶就绪标记的裁图区域。"""
    dx, dy, w, h = _MARKER_MOVE
    x, y = round(center[0]) + dx, round(center[1]) + dy
    return x, y, x + w, y + h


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


def ready_groups(readings: Sequence[Reading]) -> list[Span]:
    """就绪读数连成的各段，按时间排列，含只读到一次的段。相隔不超过 _READY_GAP 秒的就绪读数算同一段（标记会闪）。"""
    groups: list[list[float]] = []
    for t, c in readings:
        if c != READY:
            continue
        if groups and t - groups[-1][-1] <= _READY_GAP:
            groups[-1].append(t)
        else:
            groups.append([t])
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


def skill_events(
    deploys: Sequence[DeployEvent],
    selects: Sequence[UnitSelect],
    readings: Mapping[int, Sequence[Reading]],
    left: Callable[[int], bool] = lambda k: False,
    ready_evidence: Callable[[int, Span], tuple[Evidence, ...]] = lambda d, span: (),
) -> list[SkillEvent]:
    """技能就绪和释放的事件，按时间排列。readings 是各部署（deployments 的下标）在场时常规机位扫描帧上的标记读数；
    left(k) 说第 k 次点选以后这名单位不在原来的格子上了（撤退），这样的点选不算释放；ready_evidence 给出一段就绪的
    证据图。规则见模块说明。"""
    events: list[SkillEvent] = []
    for d, event in enumerate(deploys):
        auto = _possible(event, SkillTrigger.AUTO)
        if auto:
            events.append(
                SkillEvent(d, SkillTrigger.AUTO, event.video_time, None, None, _agreed(s.gives_cost for s in auto))
            )
        manual = _possible(event, SkillTrigger.MANUAL)
        gives = _agreed(s.gives_cost for s in manual)
        mine = [(k, s) for k, s in enumerate(selects) if s.deploy == d]
        for span in ready_groups(readings.get(d, ())):
            near = [(k, s) for k, s in mine if corroborates(s, span) and not left(k)]
            # 标记在点开以后才消失的点选才可能是释放；点开时看了一眼、标记还在的不是（之后撤退的那次点选已经剔除）
            vanished = [(k, s) for k, s in near if span.last <= s.end + _RELEASE_LAG]
            if span.end is not None and vanished:
                released = vanished[-1]
            else:
                released = next(
                    (
                        (k, s)
                        for k, s in near
                        if any(c == ACTIVE and s.end < t <= s.end + _ACTIVE_WITHIN for t, c in readings[d])
                    ),
                    None,
                )
            if not span.certain and released is None:
                continue  # 只读到一次就绪、又没有点开放技能佐证的，按误读处理
            items = ready_evidence(d, span)
            if released is not None:
                k, s = released
                events.append(
                    SkillEvent(d, SkillTrigger.MANUAL, span.start, span.end, s.end, gives, k, False, items + s.evidence)
                )
            unsure = [(k, s) for k, s in near if (k, s) != released] if multi_charge(event) else []
            for k, s in unsure:
                events.append(
                    SkillEvent(d, SkillTrigger.MANUAL, span.start, span.end, None, gives, k, True, items + s.evidence)
                )
            if released is None and not unsure:
                events.append(SkillEvent(d, SkillTrigger.MANUAL, span.start, span.end, None, gives, None, False, items))
    return sorted(events, key=lambda e: (e.released or e.ready_start or 0.0, e.deploy))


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
_FOLLOW_UP = 0.95  # 后续证据定下来的取值的把握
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
    """用本局的后续证据修正一次部署里拿不准的字段（判定顺序的第 1 步，见 ADR-0003）：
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
            event = replace(event, location=(Candidate(best, _FOLLOW_UP),))
    if not event.direction_free and not event.direction and operator_deploy(event):
        faced = next((r for r in reads if r.select.direction is not None), None)
        if faced is not None:
            event = replace(event, direction=(Candidate(faced.select.direction, _HIGHLIGHT_ONLY),))
            notes += faced.select.evidence
    elif not event.direction_free and event.direction and uncertainty(event.direction, thresholds.direction):
        top = max(event.direction, key=lambda c: c.confidence).value
        faced = next((r for r in reads if r.select.direction == top), None)
        if faced is not None:
            event = replace(event, direction=(Candidate(top, _FOLLOW_UP),))
            notes += faced.select.evidence
    extra = tuple(dict.fromkeys(e for e in notes if e not in event.evidence))
    return replace(event, evidence=event.evidence + extra) if extra else event


def operator_deploy(event: DeployEvent) -> bool:
    """确定是干员的部署：只有这样的部署才有技能用法。"""
    return bool(event.name) and [c.value for c in event.kind] == [UnitKind.OPERATOR]
