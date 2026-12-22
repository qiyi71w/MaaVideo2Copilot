"""部署观测：识别流水线交给草稿编译器的内部契约。

一份部署观测描述一个对局里识别到的全部内容。各字段的取值都以候选列表给出，
每个候选带 0–1 的把握程度；列表可以为空，表示没有识别出来。
视频时间的单位是秒。
"""

import bisect
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from functools import cached_property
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
    NO_PRE_BATTLE = "没有拍到本关的开战前画面，难度列为待确认项"
    NO_RAID_VERSION = "没有拍到本关的开战前画面，本关没有突袭版本，按普通"
    ARGUMENT = "由参数 --difficulty 指定"
    LIFE_POINTS = "按目标生命判断"
    # 对局里的目标生命是突袭的，开战前画面却是普通的
    LIFE_OVER_PRE_BATTLE = "按目标生命判断：拍到的开战前画面是普通，对局里的目标生命是突袭，两者不一致，采用目标生命"
    # 开战前画面是“开始突袭”，对局里的目标生命却是普通的
    LIFE_CONFLICT = "拍到了“开始突袭”的画面，对局里的目标生命却是普通，两者不一致，难度列为待确认项，暂按突袭"


class Flag(StrEnum):
    """部署事件的标记。"""

    REDEPLOY = "redeploy"  # 同一名干员离场后再次部署
    NOT_IN_ROSTER = "not_in_roster"  # 识别出的干员不在编队名单内
    # 有拖卡界面和费用骤降，但没有确认这次部署（见 DeployEvent.doubts：没有确认信号，或者有否定线索）
    UNCONFIRMED = "unconfirmed"
    # 部署在镜头移动以后，移动后的视角从画面上估不出来：格子是在推测的几种视角下换算的，要列为待确认项
    VIEW_UNKNOWN = "view_unknown"
    # 部署在镜头移动的过程中（移镜前最后一张画面之后、新视角稳定之前）：格子是在移镜前后的各种视角下换算的，要列为
    # 待确认项
    VIEW_MOVING = "view_moving"


class Doubt(StrEnum):
    """部署没有确认的原因（否定线索），草稿按它写操作型待确认项的原因。"""

    NO_SIGNAL = "no_signal"  # 检测器、待部署区卡片和“剩余可放置角色”都没有看出变化
    REMAINING_UP = "remaining_up"  # “剩余可放置角色”加 1：部署不会让它增加
    PREPLACED_NAME = "preplaced_name"  # 名字既是可部署的单位、又是本关预置在地图上的装置，分不清是部署还是点开了装置
    PREPLACED_TILE = "preplaced_tile"  # 名字没读出，菱形中心落在预置装置的格子上，又没有别的线索


class SkillTrigger(StrEnum):
    """技能的触发方式（技能表的 skillType）。"""

    MANUAL = "manual"  # 手动：技能点满后场上单位头顶出现就绪标记，点开单位、点技能按钮才释放
    AUTO = "auto"  # 自动：技能点满后自己释放，没有就绪标记
    PASSIVE = "passive"  # 被动：一直生效，不释放


@dataclass(frozen=True)
class SkillInfo:
    """干员的一个技能：几技能、触发方式、会不会直接给部署费用、最多充能几次，以及技能机制（见 resources.Skill）：
    持续的游戏秒数、技力回满要的游戏秒数（都是区间，说不准时为 None）、放过以后会不会自己再次生效，放出来以后待部署区
    会不会立即多出召唤物卡。"""

    number: int
    trigger: SkillTrigger
    gives_cost: bool = False
    charges: int = 1
    passive_effect: bool = (
        False  # 手动技能也带着不开技能就生效的效果（说明里的“被动：”、换召唤物），带哪个技能会影响执行
    )
    duration: tuple[float, float] | None = None
    recharge: tuple[float, float] | None = None
    reactivates: bool = False
    gives_token: bool = False


class UnitKind(StrEnum):
    """部署的单位的类别。"""

    OPERATOR = "operator"  # 干员
    SUMMON = "summon"  # 召唤物
    DEVICE = "device"  # 关卡装置


@dataclass(frozen=True)
class Unit:
    """这个对局可能部署的一种召唤物或关卡装置。"""

    name: str
    kind: UnitKind  # SUMMON 或 DEVICE
    costs: tuple[int, ...] = ()  # 数据里的部署费用（各阶段），用来和费用降幅比对
    directional: bool = False  # 攻击范围随朝向变化，部署时会出现朝向选择界面（见 resources.Token）
    leave_damage: bool = False  # 离场时会造成伤害，例如棋子、自爆榴弹（见 resources.Token）


@dataclass(frozen=True)
class DeploySignals:
    """部署时刻前后的画面读数：区分同名的干员、召唤物和关卡装置，以及判断同名冲突要不要提示。None 表示没读到。"""

    # 拖下去那张卡的信息面板上是召唤物图标（召唤物面板）。召唤物和关卡装置的面板都是这个图标，干员的面板是职业图标，
    # 所以 True 表示不是干员、False 表示是干员
    summon_panel: bool | None = None
    cost_drop: int | None = None  # 费用降幅：骤降前的读数减去骤降后的读数
    remaining_change: int | None = None  # “剩余可放置角色”在部署前后的变化：-1、0 或 +1（+1 说明不是部署）
    operator_card_waiting: bool | None = None  # 部署这一刻，同名干员的卡还在待部署区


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
    notes: tuple[str, ...] = ()  # 列为待确认项时附在原因后面的说明，例如格子按哪一关的地图换算
    doubts: tuple[str, ...] = ()  # 不管把握多高都要列为待确认项的原因，例如草稿写的关卡和格子换算用的关卡不同


@dataclass(frozen=True)
class CardCost:
    """一名干员第一次部署时，待部署区里拖下去的那张卡上读到的费用，和游戏数据里这名干员在普通、突袭下应有的费用。
    没拍到开战前画面时用来给难度的候选排先后。"""

    name: str
    seen: int  # 卡上读到的费用
    data: tuple[int, ...]  # 数据里的部署费用（可能的精英阶段，没减潜能），从小到大
    elite: int | None  # 精英阶段，认得准时才有；data 只有这一阶段的费用
    potential: int  # 潜能最多减几点费用
    # 普通、突袭下卡上可能显示的费用：潜能减费和本关对这种难度生效、改干员部署费用的 runes 都算上（见
    # resources.StageLevel.char_costs）
    normal: frozenset[int]
    raid: frozenset[int]
    evidence: Evidence  # 待部署区卡片的前后对比

    @property
    def fits_normal(self) -> bool:
        return self.seen in self.normal

    @property
    def fits_raid(self) -> bool:
        return self.seen in self.raid


@dataclass(frozen=True)
class DifficultyDecision:
    """作业的难度和它的依据。由参数指定、读得出目标生命或拍到本关的开战前画面时定下来；都没有，或者拍到“开始突袭”、
    目标生命却是普通时列为待确认项：candidates 是普通和突袭，更可能的在前，value 是第一个候选。"""

    value: Difficulty
    basis: DifficultyBasis
    evidence: tuple[Evidence, ...] = ()  # 开战前画面、读到目标生命的画面；都没有或由参数指定时为空
    candidates: tuple[Difficulty, ...] = ()  # 列为待确认项时的候选；定下来时为空
    cards: tuple[CardCost, ...] = ()  # 排候选先后用到的卡片费用，只在列为待确认项时有


@dataclass(frozen=True)
class CardRead:
    """拖下去的那张卡：拖卡前卡上读到的部署费用，和待部署区卡片的前后对比图。"""

    cost: int
    evidence: Evidence


@dataclass(frozen=True)
class DeployEvent:
    """一次部署。部署的可以是干员、召唤物或关卡装置：name 是名字，kind 是类别。"""

    video_time: float  # 部署时刻：费用骤降的那一帧；没有费用骤降的部署取拖卡界面结束后的第一帧
    name: tuple[Candidate[str], ...]
    skill: tuple[Candidate[int], ...]  # 几技能，1–3；没有技能的干员只有一个把握 1.0 的 0；只对干员有意义
    elite: tuple[Candidate[int], ...]  # 精英化阶段，只用于内部判断朝向
    location: tuple[Candidate[tuple[int, int]], ...]  # 格子 (列, 行)，行号自上而下
    direction: tuple[Candidate[Direction], ...]
    evidence: tuple[Evidence, ...]
    flags: frozenset[Flag] = field(default_factory=frozenset)
    kind: tuple[Candidate[UnitKind], ...] = (Candidate(UnitKind.OPERATOR, 1.0),)  # 名字最可能的那个单位的类别
    role: tuple[Candidate[str], ...] = ()  # 干员的职业，按作业 role 的写法（如 "medic"）；同名冲突时写进动作
    # 部署前找到了朝向选择界面。没找到时，没有方向的召唤物和关卡装置朝向写“无”；攻击范围随朝向变化的单位仍要选朝向，
    # 朝向列为待确认项
    direction_ui: bool = True
    signals: DeploySignals = DeploySignals()
    # 认得准的干员，攻击范围在四个方向旋转下完全相同，技能和天赋也和朝向无关（见 Identifier.direction_free）：朝向不影响执行，草稿写最可能的朝向、
    # 不列待确认项
    direction_free: bool = False
    # 部署识别出的干员（各形态）可能带的技能，按几技能排列；召唤物、关卡装置和没读出名字的部署为空
    skills: tuple[SkillInfo, ...] = ()
    doubts: frozenset[Doubt] = field(default_factory=frozenset)  # 有 UNCONFIRMED 标记时：没有确认的原因
    # 作者拿起卡的时刻：这次拖卡的侧视机位第一次出现的视频时间（找不到拖卡开头时取骤降前最后一次读数）。择时动作的
    # 执行时刻
    drag_start: float | None = None
    # 待部署区里这张卡在画面上变为可部署（费用读数够、卡片不在冷却）的视频时间：择时判断里部署的“条件满足”时刻。
    # 看不出来（例如再部署时读不出卡片冷却）时为 None
    available: float | None = None
    # 拖下去的那张卡（待部署区里费用和降幅对得上、部署前后有变化的卡）；认不出是哪张卡时为 None
    card: CardRead | None = None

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
class ClockSegment:
    """视频剪辑时中途变过速的对局里，按一个比例换算的一段（视频时间 start–end）：scale 是本段的换算比例，ratio 是本段
    实测的比例（偏离 1 很少时 scale 取 1），increments、seconds 是本段用到的回费次数和按画面状态重建的游戏秒数。"""

    start: float
    end: float
    scale: float
    ratio: float
    increments: int
    seconds: float


@dataclass(frozen=True)
class UnsureSpan:
    """变速分界附近说不准变速确切时刻的一段视频时间：这段里（以及以后）的游戏时钟最多可能差 error 秒，在这段里量的
    延迟不可靠。"""

    start: float
    end: float
    error: float


@dataclass(frozen=True)
class GameClock:
    """游戏时钟：对局开始（第一个战斗帧）以来经过的游戏秒数，按扫描帧的画面状态和视频时间重建（见 analyze/gameclock.py）。

    - times 是各扫描帧的视频时间，rates 是各帧所处状态下游戏时钟相对视频时间的比例（已按后期变速换算）。两帧之间以中点
      为界，前一半按前一帧的比例、后一半按后一帧的比例。
    - scale 是整局的后期变速换算比例：视频剪辑时整体加速了（例如 1.5 倍速上传）时大于 1，没有后期变速时是 1；中途变过速、
      分段换算时为 None，各段见 segments。
    - ratio 是在只有自然回费的区间里，按回费推出的游戏秒数和按画面状态重建的游戏秒数之比（整局）；increments、seconds 是
      用到的回费次数和（按画面状态重建的）游戏秒数。这样的区间不够、没有核对时 ratio 为 None。
    - segments 是分段换算时的各段，unsure 是各个变速分界附近说不准的时间段；只有一个比例时都为空。"""

    times: tuple[float, ...]
    rates: tuple[float, ...]
    scale: float | None = 1.0
    ratio: float | None = None
    increments: int = 0
    seconds: float = 0.0
    segments: tuple[ClockSegment, ...] = ()
    unsure: tuple[UnsureSpan, ...] = ()

    def __post_init__(self):
        if not self.times or len(self.times) != len(self.rates):
            raise ValueError("游戏时钟的视频时间和比例要一一对应，且不能为空")

    @cached_property
    def _elapsed(self) -> tuple[float, ...]:
        """到各扫描帧为止的游戏秒数。"""
        total, out = 0.0, [0.0]
        for k in range(1, len(self.times)):
            total += (self.times[k] - self.times[k - 1]) * (self.rates[k - 1] + self.rates[k]) / 2
            out.append(total)
        return tuple(out)

    def at(self, video_time: float) -> float:
        """视频时间 video_time 时的游戏时钟（秒）。对局开始以前是 0，最后一个扫描帧以后停在最后的读数。"""
        if video_time <= self.times[0]:
            return 0.0
        if video_time >= self.times[-1]:
            return self._elapsed[-1]
        k = bisect.bisect_right(self.times, video_time) - 1
        a, b = self.times[k], self.times[k + 1]
        middle = (a + b) / 2
        first = min(video_time, middle) - a
        return self._elapsed[k] + first * self.rates[k] + max(0.0, video_time - middle) * self.rates[k + 1]

    def error(self, video_time: float) -> float | None:
        """视频时间 video_time 落在变速分界附近说不准的时间段里时，那里的游戏时钟可能差的秒数；不在时为 None。"""
        return next((s.error for s in self.unsure if s.start <= video_time <= s.end), None)


@dataclass(frozen=True)
class PossibleCut:
    """对局里可能剪掉了一段的位置：前后两张扫描画面之间画面整体突变、击杀数一下子多了好几个，技能释放和召唤物爆炸又
    解释不了；或者费用一下子多了 2 点以上，技能、撤退返还和关卡机制都解释不了（见 analyze/jumpcut.py）。草稿在这里列
    一个核对型待确认项，问这里有没有少了动作。"""

    start: float  # 变化前最后一张画面的视频时间
    end: float  # 变化后第一张画面的视频时间
    reason: str  # 给用户看的说明：读数怎样变化
    evidence: tuple[Evidence, ...]  # 变化前后的画面

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.start} 秒处可能剪掉了一段的位置没有证据")


@dataclass(frozen=True)
class MissedDeploy:
    """漏认了部署的位置：“剩余可放置角色”减少了，说明有人上场，却找不到对应的部署（见 analyze/missed.py）。草稿在这里
    列一个核对型待确认项。"""

    start: float  # 减少前最后一次读数的视频时间
    end: float  # 减少后第一次读数的视频时间
    before: int  # 减少前后的“剩余可放置角色”
    after: int
    count: int  # 缺几次部署；一次减少几个、只认出一部分时比减少的少
    evidence: tuple[Evidence, ...]  # 减少前后的画面

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.start} 秒处漏认了部署的位置没有证据")


@dataclass(frozen=True)
class CameraMove:
    """对局中途的一次镜头移动（移镜）：整体平移了视角，人写作业里对应移动镜头动作 MoveCamera。工具不写这个动作，
    草稿在这里给一条提示。"""

    start: float  # 移动前最后一张常规机位画面的视频时间
    end: float  # 新视角稳定下来的第一张画面的视频时间
    kills: int | None  # 移动前读到的击杀数，MoveCamera 一般按击杀数触发；没读到时为 None
    estimated: bool  # 移动后的视角从画面上估出来了；估不出来时之后部署的格子列为待确认项
    evidence: tuple[Evidence, ...]  # 移动前后的画面

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.start} 秒处的镜头移动没有证据")


@dataclass(frozen=True)
class Source:
    video: str  # 视频文件名
    bv: str | None = None
    part: int | None = None
    up: str | None = None  # UP 主


@dataclass(frozen=True)
class UnitSelect:
    """点选场上单位：作者点开场上的单位，画面切到侧视机位，左侧出现这名单位的信息面板（以及技能、撤退按钮）。
    点选没有费用骤降，面板来自场上的单位，这是它和拖卡部署的区别。"""

    start: float  # 面板第一次出现的视频时间
    end: float  # 面板最后一次出现的视频时间；作者点了技能按钮时，面板随即消失
    deploy: int | None  # 被点开的单位对应的部署（deployments 的下标）；对不上时为 None
    name: tuple[Candidate[str], ...]  # 面板上读到的名字
    skill: tuple[Candidate[int], ...]  # 面板上读到的几技能（只对干员有意义）
    direction: Direction | None  # 攻击范围高亮给出的朝向；分不出或没有可比的范围时为 None
    evidence: tuple[Evidence, ...]
    # 面板上技能按钮显示 STOP：技能正在持续、按下就提前结束（见 screen.ScreenReader.skill_stop）
    stop: bool = False
    # 作者点开以后又暂停了，面板关上时游戏还在暂停：恢复运行（第一张没有暂停的常规机位画面）的视频时间。这段暂停里
    # 做的动作也在这次点选的慢放里（子弹时间）。没有暂停、或面板关上以前已经恢复运行时为 None
    hold: float | None = None
    # 面板上技能按钮最早显示 READY（技力满了）的视频时间：点开时已经显示的是点开时刻（start）；没显示过、面板开得很短
    # 没去找、或读不出时为 None（见 analyze.deploy 的 _panel_ready）
    ready: float | None = None


class ReleaseBasis(StrEnum):
    """手动技能一次释放（或可能的释放）的依据。"""

    SELECT = "select"  # 点开这名单位以后就绪标记消失：点了技能按钮
    # 只凭技能生效的深色标记推断的释放（都 unsure）：逐帧补看也没找到点开；或者点开过、但点开以前没读到就绪标记
    # （select 指向那次点选），没看到按技能的直接后果
    ACTIVE = "active"
    COST = "cost"  # 会直接给费用的技能，点开这名单位以后费用随即跳升
    # 放出来以后会立即多出召唤物卡的技能，点开这名单位（面板只开了一会儿、或者面板上读到过 READY）以后待部署区随即多出
    # 召唤物卡
    TOKEN = "token"
    VANISHED = "vanished"  # 就绪标记消失，没有看到点开或生效的画面：只是可能放了，要核对
    # 点开这名单位时，按技能机制技能早该又好了，就绪标记却很久没读到（画面上没有标记、或者读不出），点开后也看不到
    # 按技能的直接后果：看不出放没放，按放了算，要核对
    UNSEEN = "unseen"


@dataclass(frozen=True)
class SkillEvent:
    """场上单位的一次技能就绪或释放。

    - 手动技能（trigger 为 MANUAL）：头顶的技能就绪标记出现（ready_start）到消失（ready_end）是一段；released 是
      释放时刻，basis 是依据（见 ReleaseBasis）。点开后释放的，released 是那次点选面板消失的时刻、select 指向那次
      点选；没有点选、按标记判断的，released 是标记消失以后第一次读到别的读数的时刻。会直接给费用的技能点开后费用
      跳升、会立即多出召唤物卡的技能点开后待部署区随即多出召唤物卡，却没读到就绪标记的，ready_start、ready_end 为
      None。就绪了却一直没放时 released、basis 为 None。
    - unsure 为真：看不出放没放，要核对。点开时标记还在、还有充能（basis SELECT，released None）；标记消失、没看到
      点开或生效的画面（basis VANISHED）：单位还在场上时按放了算、released 有值，看不出单位还在不在时 released None；
      只凭深色标记推断的释放（basis ACTIVE）按放了算、released 有值。
    - 自动触发的技能（trigger 为 AUTO）：没有就绪标记，释放时刻画面上读不出；每次部署一条，ready_start 是部署时刻，
      表示从这时起技能可能自己释放，其余时刻为 None。
    gives_cost：这个技能会不会直接给部署费用；几技能没定、各候选不一致时为 None。"""

    deploy: int  # 这名单位的部署（deployments 的下标）
    trigger: SkillTrigger
    ready_start: float | None
    ready_end: float | None  # 到这名单位的观察时段结束仍在时为 None
    released: float | None
    gives_cost: bool | None
    select: int | None = None  # selects 的下标
    unsure: bool = False
    evidence: tuple[Evidence, ...] = ()
    basis: ReleaseBasis | None = None


@dataclass(frozen=True)
class Retreat:
    """撤退：作者点开场上单位以后，它离开了场上。

    - deploy 是撤下的单位的部署（deployments 的下标）。同名的召唤物或关卡装置有几个同时在场、分不清撤下的是哪一个时，
      deploy 为 None，location 列出各个可能的格子；撤下的是预先摆在地图上的单位时，deploy 也为 None，preplaced 是
      它的名字。
    - location 是撤下的单位所在的格子：召唤物、关卡装置和预置单位的撤退按格子写。
    - 干员撤退返还这次部署实际付出费用的一半（向下取整）：expected 是按部署时的费用降幅算出的应返还量，refund 是
      点选前后读到的费用变化；读不出、费用封顶或者不是干员时为 None。regen 是读到的跳升里可能含有的自然回费：按点选
      之前的回费速度和跳升前后两次读数的间隔推算，推不出时为 0。"""

    video_time: float  # 离场的时刻：点选面板最后一次出现的时刻
    select: int | None  # 撤退的那次点选（selects 的下标）
    deploy: int | None
    location: tuple[Candidate[tuple[int, int]], ...]
    refund: int | None
    expected: int | None
    evidence: tuple[Evidence, ...]
    preplaced: str | None = None
    regen: int = 0

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.video_time} 秒的撤退没有证据")


class LeaveReason(StrEnum):
    """离场列表里离场的原因；撤退不在离场列表里，写成撤退动作。原因按画面推断，只供参考。"""

    DEFEATED = "defeated"  # 被击倒：占用部署位的单位不是撤退而离场，或者别的单位离场时没有别的线索
    EXPIRED = "expired"  # 到时消失：同名单位每次都在部署后差不多同样久消失（例如自爆榴弹爆炸）
    CONSUMED = "consumed"  # 被触发后消耗：单位消失的那一刻击杀数增加（例如棋子被敌人踩到后爆炸）


@dataclass(frozen=True)
class Departure:
    """离场列表的一项：撤退以外的离场（被击倒、到时消失、被触发后消耗），不写成动作。"""

    deploy: int  # 离场的单位的部署（deployments 的下标）
    video_time: float  # 看到它已经不在场上的时刻
    reason: LeaveReason
    evidence: tuple[Evidence, ...]

    def __post_init__(self):
        if not self.evidence:
            raise ValueError(f"{self.video_time} 秒的离场没有证据")


@dataclass(frozen=True)
class SkillStop:
    """提前结束技能：技能持续期间作者点开这名单位，面板上技能按钮显示 STOP，按下以后技能结束。写一个技能动作，
    不算一次释放，不改变技能用法。"""

    deploy: int  # 这名单位的部署（deployments 的下标）
    select: int  # 那次点选（selects 的下标）；执行时刻是点选开始，结束时刻是面板消失
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class UnitMove:
    """自己移动的单位（技能、天赋说明里写着移动至别处，例如凯尔希·思衡托、予愿安洁莉娜）在按名字写的技能或撤退之前
    已经不在部署的格子上：草稿在那个动作之前写一个设置单位坐标动作，把 MAA 登记的格子改成当前格子。
    location 是常规机位检测框给出的当前格子；拿不准时有几个候选（含部署格），草稿列为待确认项。"""

    deploy: int
    before: float  # 紧接着的按名字的动作的执行时刻（视频时间）：设置单位坐标写在它前面
    location: tuple[Candidate[tuple[int, int]], ...]
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class DeviceSkill:
    """点开预先摆在地图上的关卡装置放了技能（MAA 只能按格子操作预置装置）：草稿写一个按格子的技能动作。依据是
    点开前装置头顶有技能就绪标记、点开以后标记消失或换成技能生效的标记。"""

    select: int  # 那次点选（selects 的下标）
    name: str  # 装置的名字
    location: tuple[int, int]
    evidence: tuple[Evidence, ...]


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
    units: tuple[Unit, ...] = ()  # 这个对局识别身份时用到的召唤物和关卡装置候选；名字和干员相同时是同名冲突
    possible_cuts: tuple[PossibleCut, ...] = ()  # 可能剪掉了一段的位置
    camera_moves: tuple[CameraMove, ...] = ()  # 对局中途的镜头移动
    selects: tuple[UnitSelect, ...] = ()  # 点选场上单位，按时间排列
    skill_events: tuple[SkillEvent, ...] = ()  # 技能就绪和释放，按时间排列
    # 头顶的技能就绪标记大半时间读不到（在画面外或被界面挡住）的部署（deployments 的下标）：看不出放没放过技能
    skill_unread: tuple[int, ...] = ()
    retreats: tuple[Retreat, ...] = ()  # 撤退，按时间排列
    departures: tuple[Departure, ...] = ()  # 离场列表：撤退以外的离场，按时间排列
    # 游戏时钟（只进草稿的证据和报告，不写进作业）；没有时报告只显示视频时间
    game_clock: GameClock | None = None
    skill_stops: tuple[SkillStop, ...] = ()  # 提前结束技能，按时间排列
    unit_moves: tuple[UnitMove, ...] = ()  # 自己移动的单位在按名字的动作之前的当前格子
    device_skills: tuple[DeviceSkill, ...] = ()  # 点开预置装置放的技能
    # 对局里扫描帧上的击杀数和费用读数（视频时间, 读数），按时间排列：择时动作的时机条件只按击杀数选锚点
    kills: tuple[tuple[float, int], ...] = ()
    costs: tuple[tuple[float, int], ...] = ()
    missed_deploys: tuple[MissedDeploy, ...] = ()  # 漏认了部署的位置，按时间排列
