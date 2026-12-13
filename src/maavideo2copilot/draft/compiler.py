"""草稿编译：把一份部署观测编译成草稿。"""

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, TypeVar

from maavideo2copilot.draft.format import (
    ACTION,
    DELETE,
    FIELD,
    FORMAT_VERSION,
    GENERATED,
    KEEP,
    CandidateJSON,
    DraftJSON,
    EvidenceJSON,
    PendingJSON,
    ResourcesJSON,
)
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    DeploymentObservation,
    Evidence,
    Flag,
    Source,
)

T = TypeVar("T")


@dataclass(frozen=True)
class Thresholds:
    """判定待确认项的阈值。"""

    min_confidence: float = 0.9  # 最高把握低于它时待确认
    min_margin: float = 0.2  # 最高与次高把握之差低于它时待确认


DEFAULT_THRESHOLDS = Thresholds()

TOOL_MARK = "由工具生成（MaaVideo2Copilot）"
REDEPLOY_REASON = "同一名干员离场后再次部署；里程碑 1 不生成撤退动作"
NOT_IN_ROSTER_REASON = "识别出的干员不在编队名单内"
OPENING_SPEED_REASON = "视频开局时已经是 2 倍速，切到 2 倍速的那次操作不在对局内；MAA 开局是 1 倍速，这里补一个倍速动作"
SKILL_USAGE_REASON = "里程碑 1 不判断技能用法；可选 0 不自动使用、1 好了就用、2 使用 X 次、3 自动判断使用时机"


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_json_value(v) for v in value]
    return value


def _evidence(items: tuple[Evidence, ...]) -> list[EvidenceJSON]:
    return [{"image": e.image, "note": e.note, "video_time": e.video_time} for e in items]


def _ranked(candidates: tuple[Candidate[T], ...]) -> list[Candidate[T]]:
    return sorted(candidates, key=lambda c: c.confidence, reverse=True)


def _decimal(value: float) -> Decimal:
    """按把握程度的十进制写法取值（例如 0.95、0.75），相减时没有二进制浮点误差：0.95 − 0.75 正好是 0.2，
    0.8999999995 也仍然低于 0.9。"""
    return Decimal(repr(value))


def _shown(value: Decimal) -> str:
    """原因里显示的数值：按原来的位数写出，不四舍五入，免得写出“0.90 低于 0.90”。"""
    return f"{value.normalize():f}"


def uncertainty(candidates: tuple[Candidate[Any], ...], thresholds: Thresholds) -> list[str]:
    """候选为什么拿不准；拿得准时返回空列表。"""
    ranked = _ranked(candidates)
    if not ranked:
        return ["没有候选"]
    reasons = []
    top = _decimal(ranked[0].confidence)
    second = _decimal(ranked[1].confidence) if len(ranked) > 1 else Decimal(0)
    min_confidence, min_margin = _decimal(thresholds.min_confidence), _decimal(thresholds.min_margin)
    if top < min_confidence:
        reasons.append(f"最高把握 {_shown(top)} 低于 {_shown(min_confidence)}")
    if top - second < min_margin:
        reasons.append(f"最高与次高把握之差 {_shown(top - second)} 低于 {_shown(min_margin)}")
    return reasons


def _details(source: Source) -> str:
    parts = []
    if source.bv:
        url = f"https://www.bilibili.com/video/{source.bv}"
        parts.append(url + (f"?p={source.part}" if source.part is not None else ""))
    elif source.part is not None:
        parts.append(f"分 P {source.part}")
    if source.up:
        parts.append(f"UP 主：{source.up}")
    lines = ["来源：" + "，".join(parts)] if parts else []
    return "\n".join([*lines, TOOL_MARK])


class _Builder:
    def __init__(self, thresholds: Thresholds):
        self.thresholds = thresholds
        self.pending: list[PendingJSON] = []

    def add(
        self,
        pointer: str,
        kind: str,
        reasons: list[str],
        candidates: list[CandidateJSON],
        evidence: tuple[Evidence, ...],
    ) -> None:
        self.pending.append(
            {
                "id": f"p{len(self.pending) + 1}",
                "pointer": pointer,
                "kind": kind,
                "reason": "；".join(reasons),
                "candidates": candidates,
                "evidence": _evidence(evidence),
                "chosen": None,
            }
        )

    def field(
        self,
        pointer: str,
        candidates: tuple[Candidate[Any], ...],
        evidence: tuple[Evidence, ...],
        extra_reasons: tuple[str, ...] = (),
        extra_values: tuple[Any, ...] = (),
    ) -> Any:
        """返回字段应填的值（把握最高的候选，没有候选时为 None）；需要确认时登记待确认项。

        extra_values 是工具没有给出把握程度的补充候选，排在识别出的候选之后。
        """
        ranked = _ranked(candidates)
        reasons = [*extra_reasons, *uncertainty(candidates, self.thresholds)]
        if reasons:
            listed: list[CandidateJSON] = [{"value": _json_value(c.value), "confidence": c.confidence} for c in ranked]
            seen = [c["value"] for c in listed]
            for v in extra_values:
                if _json_value(v) not in seen:
                    listed.append({"value": _json_value(v), "confidence": None})
                    seen.append(_json_value(v))
            self.add(pointer, FIELD, reasons, listed, evidence)
        return _json_value(ranked[0].value) if ranked else None

    def operation(self, pointer: str, reason: str, evidence: tuple[Evidence, ...]) -> None:
        candidates: list[CandidateJSON] = [{"value": KEEP, "confidence": None}, {"value": DELETE, "confidence": None}]
        self.add(pointer, ACTION, [reason], candidates, evidence)


def compile_draft(
    obs: DeploymentObservation,
    resources: ResourcesJSON,
    minimum_required: str,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> DraftJSON:
    """编译草稿。resources 是本次实际使用的两个上游的完整 SHA，
    minimum_required 取自该 MAA 提交的作业协议（见 protocol.load_protocol）。"""
    b = _Builder(thresholds)
    stage_name = b.field("/stage_name", obs.stage.candidates, obs.stage.evidence)

    # 动作序列：(视频时间, 先后次序, 动作, 证据, 部署事件)。同一时刻部署在倍速切换之前。
    timeline: list[tuple[float, int, dict[str, Any], tuple[Evidence, ...], DeployEvent | None]] = []
    for event in obs.deployments:
        timeline.append((event.video_time, 0, {"type": "Deploy"}, event.evidence, event))
    for toggle in obs.speed_toggles:
        timeline.append((toggle.video_time, 1, {"type": "SpeedUp"}, toggle.evidence, None))
    timeline.sort(key=lambda item: item[:2])
    if obs.initial_speed.speed == 2:
        timeline.insert(0, (obs.battle.start, 0, {"type": "SpeedUp"}, obs.initial_speed.evidence, None))
        b.operation("/actions/0", OPENING_SPEED_REASON, obs.initial_speed.evidence)

    actions: list[dict[str, Any]] = []
    evidence: list[list[EvidenceJSON]] = []
    first_deploy: dict[str, DeployEvent] = {}  # 干员名 -> 首次部署
    deployed: set[str] = set()
    for index, (_, _, action, items, event) in enumerate(timeline):
        actions.append(action)
        evidence.append(_evidence(items))
        if event is None:
            continue
        where = f"/actions/{index}"
        if Flag.NOT_IN_ROSTER in event.flags:
            name = b.field(
                f"{where}/name",
                event.operator,
                event.evidence,
                extra_reasons=(NOT_IN_ROSTER_REASON,),
                extra_values=tuple(n for n in obs.roster if n not in deployed),
            )
        else:
            name = b.field(f"{where}/name", event.operator, event.evidence)
        action["name"] = name
        action["location"] = b.field(f"{where}/location", event.location, event.evidence)
        action["direction"] = b.field(f"{where}/direction", event.direction, event.evidence)
        if Flag.REDEPLOY in event.flags:
            b.operation(where, REDEPLOY_REASON, event.evidence)
        if name is not None:
            first_deploy.setdefault(name, event)
            deployed.add(name)

    opers = []
    for i, (name, event) in enumerate(first_deploy.items()):
        skill = b.field(f"/opers/{i}/skill", event.skill, event.evidence)
        b.add(f"/opers/{i}/skill_usage", FIELD, [SKILL_USAGE_REASON], [], event.evidence)
        opers.append({"name": name, "skill": skill, "skill_usage": None, GENERATED: True})

    actions.append({"type": "SkillDaemon"})
    evidence.append(_evidence((obs.battle_end,)))

    title = " ".join(str(part) for part in (stage_name, "、".join(first_deploy)) if part)
    return {
        "format": FORMAT_VERSION,
        "copilot": {
            "minimum_required": minimum_required,
            "stage_name": stage_name,
            "difficulty": int(obs.difficulty.value),
            "doc": {"title": title, "details": _details(obs.source)},
            "opers": opers,
            "actions": actions,
        },
        "pending": b.pending,
        "source": {
            "video": obs.source.video,
            "battle": {"start": obs.battle.start, "end": obs.battle.end},
            "bv": obs.source.bv,
            "part": obs.source.part,
            "up": obs.source.up,
        },
        "difficulty_basis": {"note": obs.difficulty.basis.value, "evidence": _evidence(obs.difficulty.evidence)},
        "resources": {"maa": resources["maa"], "gamedata": resources["gamedata"]},
        "generated_opers": list(first_deploy),
        "evidence": evidence,
    }
