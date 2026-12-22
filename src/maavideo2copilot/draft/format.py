"""草稿的 JSON 格式（版本 1）。用户手工编辑的就是这份 JSON，字段说明见 docs/draft.md。"""

from typing import Any, Literal, NotRequired, TypedDict

FORMAT_VERSION = 1

# 待确认项的四种类型。
FIELD = "field"  # 指向作业里的一个字段，候选是这个字段可能的取值
ACTION = "action"  # 指向整个动作，候选只有保留和删除；不改作业内容
CATEGORY = "category"  # 指向一个部署动作，候选是单位的类别（observation.UnitKind 的取值）：干员、召唤物或关卡装置
# 核对型：指向两个动作之间的位置（/actions/N 指第 N+1 个动作（从 0 数的第 N 个）之前），这里可能剪掉了一段、或者漏认了部署，
# 少了动作。候选是没有漏掉和已补上；补上时把漏掉的动作写进这一项的 actions，定稿处理完其他待确认项以后插到这个位置。
REVIEW = "review"

KEEP = "keep"
DELETE = "delete"
NONE_MISSING = "none_missing"
INSERTED = "inserted"

# 工具生成的干员表条目带 "generated": true，定稿写出作业时去掉。
GENERATED = "generated"


class EvidenceJSON(TypedDict):
    image: str  # 相对输出目录的图片路径
    note: str
    video_time: float


class CandidateJSON(TypedDict):
    value: Any
    confidence: float | None  # null 表示工具没有给出把握程度


class AddedDepartureJSON(TypedDict):
    """核对型待确认项里补上的部署的离场（被击倒、到时消失等，不是撤退），由人填写；定稿的格子占用检查用它。"""

    unit: int  # 部署动作在这一项 actions 里的下标（从 0 数）
    pointer: str  # 离场的位置，同 DepartureJSON


class PendingJSON(TypedDict):
    id: str
    pointer: str  # 作业内的 JSON Pointer，按草稿里的原始位置
    kind: Literal["field", "action", "category", "review"]
    reason: str
    candidates: list[CandidateJSON]
    evidence: list[EvidenceJSON]
    chosen: Any  # 初始为 null，由人填写
    actions: NotRequired[list[Any]]  # 只有核对型有：补上的动作，写法同作业里的动作，初始为空
    departures: NotRequired[list[AddedDepartureJSON]]  # 只有核对型可以写：补上的部署里后来离场的
    missed_deploys: NotRequired[int]  # 只有漏认了部署的核对型有：这里缺几次部署
    # 只有漏认了部署、位置说不准的核对型有：可能的全部位置（/actions/N），按先后排，第一个就是工具写的 pointer
    positions: NotRequired[list[str]]


class BattleJSON(TypedDict):
    start: float
    end: float


class SourceJSON(TypedDict):
    video: str
    battle: BattleJSON
    bv: str | None
    part: int | None
    up: str | None


class DifficultyBasisJSON(TypedDict):
    note: str  # 难度的依据，例如“拍到了“开始突袭”的画面”
    evidence: list[EvidenceJSON]  # 开战前画面、读到目标生命的画面；都没有或由参数指定时为空


# 提示的类型：镜头移动。pointer 指向一个位置（/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前），作业要在这里补移动
# 镜头动作。
CAMERA_MOVE = "camera_move"


class HintJSON(TypedDict):
    """提示：不阻止定稿的说明，例如同名冲突时 MAA 可能拖错卡、对局中途镜头移动了。不写进作业。"""

    id: str  # 如 h1
    pointer: str  # 作业内的 JSON Pointer，指向提示涉及的动作（按草稿里的原始位置）
    message: str
    kind: NotRequired[Literal["camera_move"]]  # 只有镜头移动的提示有：pointer 指向一个位置，见 CAMERA_MOVE
    evidence: NotRequired[list[EvidenceJSON]]  # 只有镜头移动的提示有：移动前后的画面


class UnitEventJSON(TypedDict):
    """动作时间线上的点选场上单位和技能事件，供报告显示。不写进作业。"""

    id: str  # 如 e1
    kind: Literal["select", "skill"]  # 点选场上单位（没有放技能）；技能（就绪、释放或自动触发）
    pointer: str  # 事件之后的第一个动作之前（/actions/N，同核对型待确认项）
    unit: str | None  # 这名单位的部署动作（/actions/M）
    video_time: float  # 释放时刻；没有释放时是就绪标记出现或点选开始的时刻
    game_time: float | None  # video_time 时的游戏时钟（秒）；没有游戏时钟时为 null
    game_time_error: float | None  # 落在后期变速分界附近说不准的时间段里时，游戏时钟可能差的秒数；其余为 null
    ready: list[float | None] | None  # 手动技能：就绪标记出现和消失的时刻（消失读不到时为 null）
    released: float | None  # 释放时刻
    trigger: str | None  # 技能的触发方式："manual" 手动、"auto" 自动；点选为 null
    gives_cost: bool | None  # 技能会不会直接给部署费用；不知道时为 null
    unsure: bool | None  # 技能：看不出放没放、要核对的为 true，其余为 false；点选为 null
    message: str
    evidence: list[EvidenceJSON]


class DepartureJSON(TypedDict):
    """离场列表的一项：撤退以外的离场（被击倒、到时消失、被触发后消耗）。不写进作业；定稿的格子占用检查用它。"""

    id: str  # 如 l1
    unit: str  # 离场的单位的部署动作（/actions/M，按草稿里的原始位置）
    pointer: str  # 离场的位置：离场之后的第一个动作之前（/actions/N，同核对型待确认项）
    video_time: float
    game_time: float | None  # video_time 时的游戏时钟（秒）；没有游戏时钟时为 null
    game_time_error: float | None  # 同 UnitEventJSON
    reason: Literal["defeated", "expired", "consumed"]  # 被击倒、到时消失、被触发后消耗
    message: str
    evidence: list[EvidenceJSON]


class RetreatUnitJSON(TypedDict):
    """撤退动作撤下的是哪一次部署：定稿时部署的类别由类别型待确认项定下来以后，撤退动作跟着改写（干员按名字，召唤物
    和关卡装置按格子）。"""

    retreat: str  # 撤退动作，/actions/N
    unit: str  # 撤下的单位的部署动作，/actions/M


class BulletTimeJSON(TypedDict):
    """子弹时间动作和紧跟其后的那个动作：定稿删掉后面那个动作时，子弹时间跟着删掉。报告用 message 说明为什么写。"""

    pointer: str  # 子弹时间动作，/actions/N
    next: str  # 紧跟其后的动作，/actions/N+1
    message: str  # 作者点开干员以后在慢放（或暂停）里做了什么


class ResourcesJSON(TypedDict):
    maa: str  # 完整提交 SHA
    gamedata: str


class TimeJSON(TypedDict):
    """一个动作的时刻：视频时间和那时的游戏时钟（秒）。"""

    video_time: float
    game_time: float | None  # 没有游戏时钟时为 null
    game_time_error: float | None  # 同 UnitEventJSON


class AnchorJSON(TypedDict):
    """时机条件：写进作业的击杀数（kills），以及画面上达到它的时刻。"""

    field: Literal["kills"]
    value: int
    time: TimeJSON


class ActionTimingJSON(TypedDict):
    """部署、技能和撤退动作的即时与择时判断，供报告显示（时机条件本身写在动作里）。"""

    # 条件满足的依据：available 待部署区那张卡变为可部署，ready 头顶出现技能就绪标记，previous 上一个动作结束；
    # bullet：紧跟在子弹时间后面的动作，从子弹时间开始算，只带慢放中的 pre_delay（等待写在子弹时间动作上）；
    # unknown：看不出条件满足时刻、按即时处理的部署（或后面接部署的子弹时间）
    condition: Literal["available", "ready", "previous", "bullet", "unknown"]
    condition_time: TimeJSON | None  # 条件满足的时刻：早于上一个动作结束时取上一个动作结束；unknown 时为 null
    execute: TimeJSON  # 执行的时刻：拿起卡、点开单位
    previous: TimeJSON  # 上一个动作结束的时刻
    delay: float | None  # 条件满足到执行的游戏秒数；unknown 时为 null
    # 择时动作：延迟超过界线；游戏时钟说不准、延迟离界线不超过误差秒数时，不看延迟，有击杀数锚点才算择时
    timed: bool
    # 写进动作的击杀数条件：择时动作是上一个动作结束以后涨过的击杀数（没涨过时为空，全部用 pre_delay）；即时部署是
    # 击杀数下限（执行那一刻的击杀数，为 0 时为空）；其余即时动作为空。生成的作业不写费用条件
    anchors: list[AnchorJSON]
    # 前置延时（毫秒）：择时动作的；即时部署有击杀数下限、又量到了条件满足时刻时，是从击杀数达到和条件满足中较晚的
    # 那一刻补到执行的（后面接部署的子弹时间从击杀数达到算起，早于上一个动作结束时按上一个动作结束）。没有补足的
    # 时间时为 null
    pre_delay: int | None
    clock_error: float | None  # 这段时间落在变速分界附近时游戏时钟可能差的秒数，其余为 null
    evidence: list[EvidenceJSON]  # 条件满足时刻和执行时刻的画面


class ClockSegmentJSON(TypedDict):
    """视频剪辑时中途变过速、分段换算时的一段。"""

    start: float  # 视频时间
    end: float
    scale: float  # 本段的换算比例
    ratio: float  # 本段实测的比例
    increments: int  # 本段用到的回费次数
    seconds: float  # 本段用到的游戏秒数（按画面状态重建）


class UnsureJSON(TypedDict):
    """变速分界附近说不准变速确切时刻的一段视频时间，这段里量的延迟不可靠。"""

    start: float
    end: float
    error: float  # 游戏时钟可能差的秒数


class GameClockJSON(TypedDict):
    """游戏时钟的核对结果，供报告显示。游戏时钟只在草稿和报告里，不写进作业。"""

    scale: float | None  # 整局的后期变速换算比例；没有后期变速时为 1，分段换算时为 null
    ratio: float | None  # 只有自然回费的区间里，按回费推出的游戏时间和按画面状态重建的之比；没能核对时为 null
    increments: int  # 核对用到的回费次数
    seconds: float  # 核对用到的游戏秒数（按画面状态重建）
    segments: list[ClockSegmentJSON]  # 分段换算时的各段；只有一个比例时为空
    unsure: list[UnsureJSON]  # 各变速分界附近说不准的时间段；只有一个比例时为空


class DraftJSON(TypedDict):
    format: int
    copilot: dict[str, Any]  # MAA 作业协议的结构；生成的干员表条目另带 GENERATED 标记
    pending: list[PendingJSON]
    source: SourceJSON
    difficulty_basis: DifficultyBasisJSON  # copilot.difficulty 的依据，供报告使用
    resources: ResourcesJSON
    generated_opers: list[str]  # 生成的干员表条目的干员名，依次对应 copilot.opers 最前面的条目
    evidence: list[list[EvidenceJSON]]  # 下标与 copilot.actions 的原始下标一致
    unit_kinds: list[str | None]  # 每个动作部署的单位类别（UnitKind 的取值），不是部署动作时为 None；下标同上
    hints: list[HintJSON]  # 提示列表
    unit_events: list[UnitEventJSON]  # 点选和技能事件
    departures: list[DepartureJSON]  # 离场列表
    retreat_units: list[RetreatUnitJSON]  # 撤退动作撤下的部署
    skill_stops: list[str]  # 提前结束技能的技能动作（/actions/N）：不算一次释放
    bullet_times: list[BulletTimeJSON]  # 子弹时间动作和紧跟其后的动作
    action_timing: list[ActionTimingJSON | None]  # 每个动作的即时与择时判断，下标同 evidence；不判断的动作为 None
    action_times: list[TimeJSON]  # 每个动作的时刻，下标同 evidence
    game_clock: GameClockJSON | None  # 游戏时钟的核对结果；没有游戏时钟时为 None
