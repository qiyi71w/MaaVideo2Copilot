"""部署观测：识别流水线交给草稿编译器的内部契约。

一份部署观测描述一个对局里识别到的全部内容。各字段的取值都以候选列表给出，
每个候选带 0–1 的把握程度；列表可以为空，表示没有识别出来。
视频时间的单位是秒。
"""

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Generic, TypeVar

T = TypeVar("T")


class Direction(StrEnum):
    """部署朝向，取值与作业协议一致。"""

    UP = "Up"
    RIGHT = "Right"
    DOWN = "Down"
    LEFT = "Left"


class Difficulty(IntEnum):
    """作业的难度字段：1 普通，2 突袭，3 兼容（普通和突袭都可用）。"""

    NORMAL = 1
    RAID = 2
    BOTH = 3


class DifficultyBasis(StrEnum):
    """难度的依据，原样写进草稿和报告。"""

    RAID_BUTTON = "拍到了“开始突袭”的画面"
    NORMAL_PRE_BATTLE = "拍到了普通的开战前画面"
    NO_PRE_BATTLE = "没有拍到开战前画面，按普通"
    ARGUMENT = "由参数 --difficulty 指定"


class Flag(StrEnum):
    """部署事件的标记。"""

    REDEPLOY = "redeploy"  # 同一名干员离场后再次部署
    NOT_IN_ROSTER = "not_in_roster"  # 识别出的干员不在编队名单内


@dataclass(frozen=True)
class Evidence:
    """一条证据：图片路径（相对输出目录）、说明、视频时间。"""

    image: str
    note: str
    video_time: float


@dataclass(frozen=True)
class Candidate(Generic[T]):
    value: T
    confidence: float

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"把握程度必须在 0–1 之间：{self.confidence}")


@dataclass(frozen=True)
class Estimate(Generic[T]):
    """一个对局级字段的候选和证据，用于关卡。"""

    candidates: tuple[Candidate[T], ...]
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class DifficultyDecision:
    """作业的难度和它的依据。难度有安全的默认值（普通），不列为待确认项。"""

    value: Difficulty
    basis: DifficultyBasis
    evidence: tuple[Evidence, ...] = ()  # 开战前画面；没拍到或由参数指定时为空


@dataclass(frozen=True)
class DeployEvent:
    video_time: float  # 部署时刻：费用骤降的那一帧
    operator: tuple[Candidate[str], ...]
    skill: tuple[Candidate[int], ...]  # 几技能，1–3
    elite: tuple[Candidate[int], ...]  # 精英化阶段，只用于内部判断朝向
    location: tuple[Candidate[tuple[int, int]], ...]  # 格子 (列, 行)，行号自上而下
    direction: tuple[Candidate[Direction], ...]
    evidence: tuple[Evidence, ...]
    flags: frozenset[Flag] = field(default_factory=frozenset)

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.video_time} 秒的部署事件没有证据")


@dataclass(frozen=True)
class SpeedState:
    """开局时的倍速状态。"""

    speed: int  # 1 或 2
    evidence: tuple[Evidence, ...]

    def __post_init__(self):
        if self.speed not in (1, 2):
            raise ValueError(f"倍速只能是 1 或 2：{self.speed}")
        if not self.evidence:
            raise ValueError("开局倍速状态没有证据")


@dataclass(frozen=True)
class SpeedToggle:
    """一次倍速切换。"""

    video_time: float
    evidence: tuple[Evidence, ...]

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.video_time} 秒的倍速切换没有证据")


@dataclass(frozen=True)
class TimeSpan:
    start: float
    end: float


@dataclass(frozen=True)
class Source:
    video: str  # 视频文件名
    bv: str | None = None
    part: int | None = None
    up: str | None = None  # UP 主


@dataclass(frozen=True)
class DeploymentObservation:
    source: Source
    battle: TimeSpan  # 对局的视频时间段
    stage: Estimate[str]  # 候选值直接写进作业的 stage_name
    difficulty: DifficultyDecision
    roster: tuple[str, ...]  # 编队名单，没拍到编队界面时为空
    initial_speed: SpeedState
    speed_toggles: tuple[SpeedToggle, ...]
    deployments: tuple[DeployEvent, ...]
    battle_end: Evidence  # 第一张结算画面
