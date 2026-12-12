"""草稿的 JSON 格式（版本 1）。用户手工编辑的就是这份 JSON，字段说明见 docs/draft.md。"""

from typing import Any, Literal, TypedDict

FORMAT_VERSION = 1

# 待确认项的两种类型。
FIELD = "field"  # 指向作业里的一个字段，候选是这个字段可能的取值
ACTION = "action"  # 指向整个动作，候选只有保留和删除；不改作业内容

KEEP = "keep"
DELETE = "delete"


class EvidenceJSON(TypedDict):
    image: str  # 相对输出目录的图片路径
    note: str
    video_time: float


class CandidateJSON(TypedDict):
    value: Any
    confidence: float | None  # null 表示工具没有给出把握程度


class PendingJSON(TypedDict):
    id: str
    pointer: str  # 作业内的 JSON Pointer，按草稿里的原始位置
    kind: Literal["field", "action"]
    reason: str
    candidates: list[CandidateJSON]
    evidence: list[EvidenceJSON]
    chosen: Any  # 初始为 null，由人填写


class BattleJSON(TypedDict):
    start: float
    end: float


class SourceJSON(TypedDict):
    video: str
    battle: BattleJSON
    bv: str | None
    part: int | None
    up: str | None


class ResourcesJSON(TypedDict):
    maa: str  # 完整提交 SHA
    gamedata: str


class DraftJSON(TypedDict):
    format: int
    copilot: dict[str, Any]  # MAA 作业协议的结构
    pending: list[PendingJSON]
    source: SourceJSON
    resources: ResourcesJSON
    generated_opers: list[str]  # 由编译器生成的干员表条目（干员名）
    evidence: list[list[EvidenceJSON]]  # 下标与 copilot.actions 的原始下标一致
