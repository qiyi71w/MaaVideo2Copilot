"""草稿编译：把一份部署观测编译成草稿。"""

import math
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from itertools import accumulate, islice, pairwise
from typing import Any, TypeVar

from maavideo2copilot.draft.format import (
    ACTION,
    CAMERA_MOVE,
    CATEGORY,
    DELETE,
    FIELD,
    FORMAT_VERSION,
    GENERATED,
    INSERTED,
    KEEP,
    NONE_MISSING,
    REVIEW,
    ActionTimingJSON,
    AnchorJSON,
    BulletTimeJSON,
    CandidateJSON,
    DepartureJSON,
    DraftJSON,
    EvidenceJSON,
    GameClockJSON,
    HintJSON,
    PendingJSON,
    ResourcesJSON,
    RetreatUnitJSON,
    TimeJSON,
    UnitEventJSON,
)
from maavideo2copilot.draft.timing import (
    BOUNDARY,
    PREVIOUS,
    QUICK_PRESS,
    Step,
    Timing,
    plan,
    step_rates,
    usage_slot,
)
from maavideo2copilot.draft.usage import release_effect, same_release, usage_for
from maavideo2copilot.observation import (
    CameraMove,
    Candidate,
    CardCost,
    DeployEvent,
    DeploymentObservation,
    DeviceSkill,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Direction,
    Doubt,
    Evidence,
    Flag,
    GameClock,
    LeaveReason,
    MissedDeploy,
    ReleaseBasis,
    Retreat,
    SkillEvent,
    SkillStop,
    SkillTrigger,
    Source,
    UnitKind,
    UnitMove,
    UnitSelect,
)

T = TypeVar("T")
# 动作序列的一项：(排序时刻, 先后次序, 动作, 证据, 对象)。对象是部署事件、撤退、技能事件、提前结束技能、装置技能、
# 技能用法（_Usage）、设置单位坐标（_Move）或子弹时间（_Bullet）；倍速为 None
_Item = tuple[float, int, dict[str, Any], tuple[Evidence, ...], Any]


@dataclass(frozen=True)
class Threshold:
    """一组待确认阈值。"""

    min_confidence: float = 0.9  # 最高把握低于它时待确认
    min_margin: float = 0.2  # 最高与次高把握之差低于它时待确认


@dataclass(frozen=True)
class Thresholds:
    """判定待确认项的阈值：干员名、几技能、格子、朝向各一组，在校准集上定（见 docs/draft.md）；关卡、职业 role 和
    单位类别用 other。不在编队名单里的干员，名字用 off_roster。

    校准集上（工单 07，按最终代码扫描；差距阈值 0.2）：干员名受影响的 95 项最高候选都对、把握都在 0.937 以上，0.95
    会多问 6 项，保持 0.9；几技能 75 项都对，最低的两项是 0.709 和 0.833，放到 0.7；格子最高候选错的项把握最高
    0.833，0.85 和 0.9 都没有静默错误，阈值还要高于 deploy._DROP_ONLY 和 deploy._DETECTOR_ONLY（都是 0.85），
    保持 0.9；朝向最高候选错的项把握最高 0.802（鼠标指针停在菱形的另一个角上），放到 0.85。最高候选错的各项和
    次高的差距大多在 0.2 以上，差距帮不上忙，各字段都保持 0.2。"""

    name: Threshold = Threshold(min_confidence=0.9, min_margin=0.2)
    off_roster: Threshold = Threshold(min_confidence=0.95, min_margin=0.2)
    skill: Threshold = Threshold(min_confidence=0.7, min_margin=0.2)
    location: Threshold = Threshold(min_confidence=0.9, min_margin=0.2)
    direction: Threshold = Threshold(min_confidence=0.85, min_margin=0.2)
    other: Threshold = Threshold(min_confidence=0.9, min_margin=0.2)


DEFAULT_THRESHOLDS = Thresholds()
FREE_DIRECTION = Direction.RIGHT  # 朝向不影响执行、又没有朝向候选时写的朝向：拖卡时攻击范围的预览默认朝右

TOOL_MARK = "由工具生成（MaaVideo2Copilot）"
REDEPLOY_REASON = (
    "同一名干员再次部署，但没有看到上一次部署的它撤退或离场：可能读错了名字，也可能漏看了撤退；"
    "对照证据图和视频决定保留还是删除"
)
OCCUPIED_REASON = "这一格上 {} 部署的单位还没有看到撤退或离场，同一格不能再部署：对照视频确认格子"
SAME_UNIT_REASON = "撤下的是 {} 部署的单位，和那次部署填同一个值"
NAMED_UNIT_REASON = "按名字指向的是 {} 部署的单位，和那次部署填同一个值"
RETREAT_WHICH_REASON = "同名的单位有几个同时在场，看不出撤下的是哪一格的：按视频选格子"
RETREAT_PREPLACED_REASON = (
    "点开本关预先摆在地图上的单位 {} 以后，它在格子上的样子变了，工具按撤下写了撤退；也可能是按了这个装置的技能、"
    "装置外观随之变了。工具不专门支持撤下预置单位，对照证据图和视频决定保留还是删除（按了技能时删除这个撤退，"
    "改在作业里按格子写技能动作）"
)
RETREAT_REFUND_REASON = (
    "撤退时费用跳升了 {refund}，这次部署付出 {paid} 费，应返还一半（向下取整）即 {expected}，两者对不上："
    "可能不是撤退（例如单位被击倒时正好点开了它）；对照证据图和视频决定保留还是删除"
)
DEPARTURE_MESSAGES = {
    LeaveReason.DEFEATED: "离场（被击倒）：单位不是被撤下而离开了场上",
    LeaveReason.EXPIRED: "离场（到时消失）：同名的单位每次都在部署后差不多同样久消失",
    LeaveReason.CONSUMED: "离场（被触发后消耗）：单位消失的同时击杀数增加",
}
# 部署没有确认的原因，按实际的否定线索写（DeployEvent.doubts）；结尾都接 UNCONFIRMED_TAIL
DOUBT_REASONS = {
    Doubt.NO_SIGNAL: (
        "拖卡界面和费用骤降都有，但检测器没有在格子上看到单位，待部署区的卡片和“剩余可放置角色”也没有看出变化"
    ),
    Doubt.REMAINING_UP: "拖卡界面和费用骤降都有，但“剩余可放置角色”加了 1，部署不会让它增加，待部署区的卡片也没有看出变化",
    Doubt.PREPLACED_NAME: "面板上的名字既是可部署的单位、又是本关预先摆在地图上的装置，分不清这次是部署还是点开了预置的装置",
    Doubt.PREPLACED_TILE: "面板上的名字没读出，菱形中心落在本关预置装置的格子上，又没有别的线索，分不清这次是部署还是点开了装置",
}
UNCONFIRMED_TAIL = "不能确定这次真的部署了；对照证据图和视频决定保留还是删除"
NOT_IN_ROSTER_REASON = "识别出的干员不在编队名单内"
KIND_NAMES = {UnitKind.OPERATOR: "干员", UnitKind.SUMMON: "召唤物", UnitKind.DEVICE: "关卡装置"}
NO_DIRECTION = "None"  # 作业协议里“无”朝向的写法；部署动作必须带朝向
CATEGORY_DIRECTION_REASON = '没有找到朝向选择界面：部署的是召唤物或关卡装置时填 "None"，是干员时按视频填朝向'
UNIT_DIRECTION_REASON = (
    "没有找到朝向选择界面，但这个单位的攻击范围随朝向变化，部署时应该出现过朝向选择界面：按视频填朝向"
)
CATEGORY_UNIT_DIRECTION_REASON = (
    "没有找到朝向选择界面；同名的召唤物攻击范围随朝向变化，部署时应该出现过朝向选择界面：部署的是它或干员时按视频填朝向"
)
CATEGORY_DEVICE_DIRECTION_REASON = '是攻击范围不随朝向变化的召唤物或关卡装置时填 "None"'
OPENING_SPEED_REASON = "视频开局时已经是 2 倍速，切到 2 倍速的那次操作不在对局内；MAA 开局是 1 倍速，这里补一个倍速动作"
USAGE_CHOICES = "可选 0 不自动使用、1 好了就用、2 好了就用、有次数限制（skill_times，默认 1 次）、3 自动判断使用时机"
SKILL_UNREAD_REASON = "这名干员头顶的技能就绪标记大半时间在画面外或被界面挡住，看不出放过几次技能"
SKILL_UNSURE_REASON = "点开这名干员时技能是就绪的，但之后就绪标记还在（技能还有充能），看不出那次放没放技能"
SKILL_VANISHED_REASON = (
    "这名干员头顶的技能就绪标记消失了，逐帧补看也没找到点开它、技能生效或费用跳升的画面：单位还在场上的按放了一次"
    "技能算，看不出单位还在不在的没有算"
)
SKILL_ACTIVE_REASON = (
    "这名干员头顶换成了技能生效的标记，逐帧补看也没找到点开它的画面：按放了一次算，也可能是技能自己又生效了"
)
SKILL_SELECT_ACTIVE_REASON = (
    "点开过这名干员、之后头顶开始一段技能生效的标记，但点开以前没读到就绪标记，没看到按技能的直接后果：按放了一次算，"
    "也可能只是点开看了看、技能自己生效了"
)
SKILL_UNSEEN_REASON = (
    "点开过这名干员，按技能机制技能早该又好了，头顶却很久没读到就绪标记，点开后也没看到按技能的直接后果：看不出那次"
    "放没放技能，按放了一次算"
)
CUT_REASON = (
    "这里可能剪掉了一段视频，可能少了动作；也可能是工具没能定位的技能、召唤物爆炸或别的费用来源（例如敌人掉落的费用）。"
    '对照前后画面和视频：没有漏掉动作时选 "none_missing"；漏掉了动作时，把它们按作业里动作的写法依次写进这一项的 '
    'actions，再选 "inserted"'
)
MISSED_DEPLOY_REASON = (
    '对照前后画面和视频：没有漏时选 "none_missing"；漏了时，把缺的部署按作业里动作的写法依次写进这一项的 actions，再选 '
    '"inserted"。补上的是干员时，干员表里已有这名干员的，沿用原条目并核对技能用法；没有的，在末尾加上并写好技能用法。'
    "工具也没有认出这名干员这次上场以后的技能动作和撤退，要在它们的位置手工加核对型待确认项补上"
)
VIEW_UNKNOWN_REASON = (
    "这次部署在镜头移动以后，移动后的视角从画面上估不出来：候选是在按朝向选择界面推测的几种视角下换算出的格子，"
    "对照视频确认"
)
VIEW_MOVING_REASON = (
    "这次部署在镜头移动的过程中，说不准是按移动前还是移动后的视角放下的：候选是在两种视角下换算出的格子，对照视频确认"
)
CAMERA_MOVE_HINT = (
    "工具不写移动镜头动作：定稿以后，在作业的这个位置补一个移动镜头动作（MoveCamera），否则 MAA 仍按移动前的视角"
    "点格子，之后按格子写的动作都会点错位置。"
)
UNIT_MOVE_REASON = (
    "这名单位部署后会自己移动，MAA 按名字找它时用的是登记的格子：这里先把登记的格子改成它现在所在的格子。"
    "候选含它登记的格子（部署格或上一次改过的格子），按视频选作者点开它时它所在的格子"
)
_DIFFICULTY_STAKES = "MAA 按这一项生成普通或突袭任务，选错了会在另一种模式下打：部署费用和敌人都不一样，整局节奏会错位"
DIFFICULTY_REASON = f"没有拍到本关的开战前画面，看不出打的是普通还是突袭。{_DIFFICULTY_STAKES}"
DIFFICULTY_CONFLICT_REASON = (
    f"开战前画面的按钮是“开始突袭”，对局里的目标生命却是普通，两者不一致，要对照两张证据图选定。{_DIFFICULTY_STAKES}"
)
DIFFICULTY_CONFLICT_HINT = "突袭排在前面，分析时暂按突袭"
_ELITES = ("精零", "精一", "精二")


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


def uncertainty(candidates: tuple[Candidate[Any], ...], threshold: Threshold) -> list[str]:
    """候选为什么拿不准；拿得准时返回空列表。"""
    ranked = _ranked(candidates)
    if not ranked:
        return ["没有候选"]
    reasons = []
    top = _decimal(ranked[0].confidence)
    second = _decimal(ranked[1].confidence) if len(ranked) > 1 else Decimal(0)
    min_confidence, min_margin = _decimal(threshold.min_confidence), _decimal(threshold.min_margin)
    if top < min_confidence:
        reasons.append(f"最高把握 {_shown(top)} 低于 {_shown(min_confidence)}")
    if top - second < min_margin:
        reasons.append(f"最高与次高把握之差 {_shown(top - second)} 低于 {_shown(min_margin)}")
    return reasons


def _name_settled(event: DeployEvent, thresholds: Thresholds) -> bool:
    """名字不用列为待确认项。编队名单可能漏读，不在编队名单里的干员名字读得更准时也直接采用。"""
    off_roster = Flag.NOT_IN_ROSTER in event.flags
    return not uncertainty(event.name, thresholds.off_roster if off_roster else thresholds.name)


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
    def __init__(self):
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
        threshold: Threshold,
        extra_reasons: tuple[str, ...] = (),
        extra_values: tuple[Any, ...] = (),
        notes: tuple[str, ...] = (),
    ) -> Any:
        """返回字段应填的值（把握最高的候选，没有候选时为 None）；需要确认时登记待确认项。

        threshold 是这个字段的待确认阈值；extra_values 是工具没有给出把握程度的补充候选，排在识别出的候选之后；
        notes 只在需要确认时附在原因后面。
        """
        ranked = _ranked(candidates)
        reasons = [*extra_reasons, *uncertainty(candidates, threshold)]
        if reasons:
            listed: list[CandidateJSON] = [{"value": _json_value(c.value), "confidence": c.confidence} for c in ranked]
            seen = [c["value"] for c in listed]
            for v in extra_values:
                if _json_value(v) not in seen:
                    listed.append({"value": _json_value(v), "confidence": None})
                    seen.append(_json_value(v))
            self.add(pointer, FIELD, [*reasons, *notes], listed, evidence)
        return _json_value(ranked[0].value) if ranked else None

    def operation(self, pointer: str, reason: str, evidence: tuple[Evidence, ...]) -> None:
        candidates: list[CandidateJSON] = [{"value": KEEP, "confidence": None}, {"value": DELETE, "confidence": None}]
        self.add(pointer, ACTION, [reason], candidates, evidence)

    def review(self, pointer: str, reasons: list[str], evidence: tuple[Evidence, ...]) -> None:
        """核对型待确认项：pointer 指向一个位置（/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前），这里可能少了动作。"""
        candidates: list[CandidateJSON] = [
            {"value": NONE_MISSING, "confidence": None},
            {"value": INSERTED, "confidence": None},
        ]
        self.add(pointer, REVIEW, reasons, candidates, evidence)
        self.pending[-1]["actions"] = []

    def category(self, pointer: str, name: Any, event: DeployEvent) -> None:
        """类别型待确认项：同名的干员、召唤物、关卡装置分不开。"""
        kinds = _ranked(event.kind)
        names = "、".join(KIND_NAMES[c.value] for c in kinds)
        reason = (
            f"{names}都有叫 {name} 的，画面上读到的编队名单、召唤物面板、费用降幅和剩余可放置角色都区分不开；"
            "选干员时这次部署写进干员表并写上职业 role，选召唤物或关卡装置时不进干员表、不写 role"
        )
        candidates: list[CandidateJSON] = [{"value": c.value.value, "confidence": c.confidence} for c in kinds]
        self.add(pointer, CATEGORY, [reason], candidates, event.evidence)


def compile_draft(
    obs: DeploymentObservation,
    resources: ResourcesJSON,
    minimum_required: str,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> DraftJSON:
    """编译草稿。resources 是本次实际使用的两个上游的完整 SHA，
    minimum_required 取自该 MAA 提交的作业协议（见 protocol.load_protocol）。"""
    b = _Builder()
    stage = obs.stage
    stage_name = b.field(
        "/stage_name", stage.candidates, stage.evidence, thresholds.other, stage.doubts, notes=stage.notes
    )
    if obs.difficulty.candidates:
        _difficulty_pending(b, obs.difficulty)

    # 动作序列：(排序时刻, 先后次序, 动作, 证据, 对象)。部署按放下的时刻，撤退和技能按面板消失的时刻排；同一时刻部署
    # 在撤退和技能之前，倍速切换在最后；设置单位坐标排在它修正的那个按名字的动作之前（见 _sequence）。技能用法动作
    # 最后按 _place_usages 插进去
    base: list[_Item] = [(e.video_time, 0, {"type": "Deploy"}, e.evidence, e) for e in obs.deployments]
    base += [(r.video_time, 1, {"type": "Retreat"}, r.evidence, r) for r in obs.retreats]
    base += [(obs.selects[s.select].end, 1, {"type": "Skill"}, s.evidence, s) for s in obs.skill_stops]
    base += [
        (obs.selects[s.select].end, 1, {"type": "Skill", "location": list(s.location)}, s.evidence, s)
        for s in obs.device_skills
    ]
    base += [(t.video_time, 2, {"type": "SpeedUp"}, t.evidence, None) for t in obs.speed_toggles]
    opening: list[_Item] = []
    if obs.initial_speed.speed == 2:
        opening.append((obs.battle.start, 0, {"type": "SpeedUp"}, obs.initial_speed.evidence, None))
        b.operation("/actions/0", OPENING_SPEED_REASON, obs.initial_speed.evidence)
    # 技能动作：先把可写的释放都放进去判断即时还是择时，再按技能用法的规则（_skill_plan）定下写哪几次。子弹时间后面的
    # 技能一定写成技能动作
    candidates = _candidate_releases(obs)
    bullets = _bullets(obs, thresholds)
    probe = _sequence(opening, [*base, *(r for rs in candidates.values() for r in rs)], {})
    forced = {id(bullet.then) for bullet in bullets}
    releases, usages, plans = _skill_plan(candidates, probe, _timings(probe, obs), forced)
    unplaced = _sequence(opening, [*base, *releases], {})
    ahead, loose = _unit_moves(obs, unplaced, thresholds.location)
    # 紧接在动作前面的：先是设置单位坐标，再是子弹时间（子弹时间按名字点开她，也要按改过的格子找）
    before = {key: [item] for key, item in ahead.items()}
    for bullet in bullets:
        before.setdefault(id(bullet.then), []).append(
            (bullet.start, 1, {"type": "BulletTime"}, bullet.evidence, bullet)
        )
    timeline = _sequence(opening, [*base, *releases, *loose], before)
    # STOP 后紧接着撤退同一个单位：不写这次技能动作，STOP 的时机条件挪到撤退上（见 _steps）。STOP 前面的设置单位坐标
    # 留在 STOP 的时刻（之后补的改回部署格的设置单位坐标仍排在它后面）；STOP 前面的子弹时间改写在撤退前面，排在撤退
    # 自己的设置单位坐标之后，紧挨着撤退
    stopped = _stops_before_retreat(timeline)
    dropped = {id(stop) for stop in stopped.values()}
    if stopped:
        moved: list[_Item] = []
        for key, stop in stopped.items():
            ahead_of_stop = before.pop(id(stop), [])
            moved += [item for item in ahead_of_stop if isinstance(item[4], _Move)]
            before[key] = before.get(key, []) + [item for item in ahead_of_stop if isinstance(item[4], _Bullet)]
        kept = [item for item in (*base, *releases, *loose, *moved) if id(item[4]) not in dropped]
        timeline = _sequence(opening, kept, before)
    closed = {id(item[4]) for item in ahead.values()} | {id(bullet) for bullet in bullets}
    timeline = _place_usages(timeline, usages, closed, stopped, obs)

    actions: list[dict[str, Any]] = []
    evidence: list[list[EvidenceJSON]] = []
    unit_kinds: list[str | None] = []
    first_deploy: dict[str, DeployEvent] = {}  # 干员名 -> 首次部署；有确定是干员的部署时取它，不取类别未定的部署
    certain: set[str] = set()  # 有确定是干员的部署的名字
    unsure_at: set[int] = set()  # 类别未定的部署动作的下标
    deployed: set[str] = set()
    unit_names = {u.name for u in obs.units}
    position: dict[int, int] = {}  # 部署事件（id）-> 它的动作下标
    retreat_units: list[RetreatUnitJSON] = []
    stops: list[str] = []
    bullet_times: list[BulletTimeJSON] = []
    blocked, left_at = _occupancy(obs)
    index_of = {id(e): d for d, e in enumerate(obs.deployments)}
    for index, (_, _, action, items, event) in enumerate(timeline):
        actions.append(action)
        evidence.append(_evidence(items))
        unit_kinds.append(None)
        if event is None or isinstance(event, DeviceSkill):
            continue
        where = f"/actions/{index}"
        if isinstance(event, Retreat):
            at = _retreat_action(
                b, where, action, event, obs, _Placed(position, actions, unit_kinds, unsure_at), thresholds
            )
            if at is not None:
                retreat_units.append({"retreat": where, "unit": f"/actions/{at}"})
            continue
        if not isinstance(event, DeployEvent):
            # 按名字写的技能、提前结束技能、技能用法、设置单位坐标、子弹时间：名字（同名冲突时连同职业 role）跟着这名
            # 干员的部署动作；部署的名字或 role 待确认时，这里的同一项也要确认，和那次部署填同一个值
            at = position[id(obs.deployments[event.deploy])]
            proof = event.after.evidence if isinstance(event, _Usage) else event.evidence
            _follow_unit(b, where, action, at, actions[at], obs.deployments[event.deploy], proof, thresholds)
            if isinstance(event, SkillStop):
                stops.append(where)
            elif isinstance(event, _Bullet):
                message = event.message + (STOP_RETREAT_BULLET if id(event.then) in dropped else "")
                bullet_times.append({"pointer": where, "next": f"/actions/{index + 1}", "message": message})
            elif isinstance(event, SkillEvent) and event.unsure:
                b.operation(where, f"{_unsure_release_reason(event)}；{UNSURE_RELEASE_ACTION}", event.evidence)
            elif isinstance(event, _Usage):
                action.update(event.fields())
            elif isinstance(event, _Move):
                extra = (event.registered,) if event.registered is not None else ()
                action["location"] = b.field(
                    f"{where}/location",
                    event.location,
                    event.evidence,
                    thresholds.location,
                    extra_values=extra,
                    notes=(UNIT_MOVE_REASON,),
                )
            continue
        d = index_of[id(event)]
        named = _name_settled(event, thresholds)
        if Flag.NOT_IN_ROSTER in event.flags:
            name = b.field(
                f"{where}/name",
                event.name,
                event.evidence,
                thresholds.off_roster,
                extra_reasons=() if named else (NOT_IN_ROSTER_REASON,),
                extra_values=tuple(n for n in obs.roster if n not in deployed),
            )
        else:
            name = b.field(f"{where}/name", event.name, event.evidence, thresholds.name)
        action["name"] = name
        kind = _ranked(event.kind)[0].value if event.kind else UnitKind.OPERATOR
        unit_kinds[index] = kind.value
        unsure = bool(event.kind) and bool(uncertainty(event.kind, thresholds.other))
        if unsure:
            unsure_at.add(index)
            b.category(where, name, event)
        if kind == UnitKind.OPERATOR and name in unit_names:
            # 同名冲突：干员一边写职业 role，MAA 选卡时按职业排除同名的召唤物和装置。
            action["role"] = b.field(f"{where}/role", event.role, event.evidence, thresholds.other)
        occupant = blocked.get(d)
        occupied = (
            (OCCUPIED_REASON.format(f"/actions/{position[id(obs.deployments[occupant])]}"),)
            if occupant is not None and id(obs.deployments[occupant]) in position
            else ()
        )
        action["location"] = b.field(
            f"{where}/location",
            event.location,
            event.evidence,
            thresholds.location,
            extra_reasons=occupied
            + tuple(
                reason
                for flag, reason in ((Flag.VIEW_UNKNOWN, VIEW_UNKNOWN_REASON), (Flag.VIEW_MOVING, VIEW_MOVING_REASON))
                if flag in event.flags
            ),
        )
        if event.direction_free and named and not unsure:
            # 朝向不影响执行的干员（Identifier.direction_free）：写最可能的朝向，不列待确认项。名字或类别还要确认时，换成别的单位
            # 朝向可能就有影响，仍按下面的规则判断。
            action["direction"] = _json_value(_ranked(event.direction)[0].value if event.direction else FREE_DIRECTION)
        elif event.direction_ui or kind == UnitKind.OPERATOR and not unsure:
            action["direction"] = b.field(f"{where}/direction", event.direction, event.evidence, thresholds.direction)
        elif unsure:
            kinds = {c.value for c in event.kind}
            same_name = [u for u in obs.units if u.name == name and u.kind in kinds]
            if any(u.directional for u in same_name):
                # 有方向的召唤物和干员都要朝向；只有候选里还有没方向的召唤物或装置时才可以填 "None"
                still_none = any(not u.directional for u in same_name)
                reasons = (CATEGORY_UNIT_DIRECTION_REASON, *([CATEGORY_DEVICE_DIRECTION_REASON] if still_none else []))
                values = (*Direction, *([NO_DIRECTION] if still_none else []))
            else:
                reasons, values = (CATEGORY_DIRECTION_REASON,), (NO_DIRECTION,)
            action["direction"] = b.field(
                f"{where}/direction",
                event.direction,
                event.evidence,
                thresholds.direction,
                extra_reasons=reasons,
                extra_values=values,
            )
        elif any(u.directional for u in obs.units if u.name == name and u.kind == kind):
            action["direction"] = b.field(
                f"{where}/direction",
                event.direction,
                event.evidence,
                thresholds.direction,
                extra_reasons=(UNIT_DIRECTION_REASON,),
                extra_values=tuple(Direction),
            )
        else:
            action["direction"] = NO_DIRECTION  # 召唤物和关卡装置部署时没有朝向选择界面
        operations = [
            *([REDEPLOY_REASON] if Flag.REDEPLOY in event.flags and not _redeploy_explained(obs, d, left_at) else []),
            *([_unconfirmed_reason(event)] if Flag.UNCONFIRMED in event.flags else []),
        ]
        if operations:
            b.operation(where, "；".join(operations), event.evidence)
        position[id(event)] = index
        maybe_operator = kind == UnitKind.OPERATOR or unsure and any(c.value == UnitKind.OPERATOR for c in event.kind)
        if name is not None and maybe_operator:
            # 类别未定、没有确认信号的部署不占“确定的首次部署”：几技能的证据换成之后确定的那一次
            if not unsure and Flag.UNCONFIRMED not in event.flags and name not in certain:
                certain.add(name)
                first_deploy[name] = event  # 保留首次出现的位置，几技能的证据换成这次确定是干员的部署
            first_deploy.setdefault(name, event)
            if Flag.UNCONFIRMED not in event.flags:
                deployed.add(name)

    # 各动作在草稿里轮到的时刻，用来找补动作的位置：子弹时间这一块（前面的设置单位坐标、子弹时间、后面的动作）不能拆开，都按
    # 后面的动作算；排在别的动作后面的，不早于它前面的动作
    glued = {
        k
        for k, (item, following) in enumerate(pairwise(timeline))
        if isinstance(item[4], _Bullet) or isinstance(item[4], _Move) and isinstance(following[4], _Bullet)
    }
    turns = [item[0] for item in timeline]
    for k in sorted(glued, reverse=True):
        turns[k] = turns[k + 1]
    turns = list(accumulate(turns, max))

    for gap in sorted((*obs.possible_cuts, *obs.missed_deploys), key=lambda g: g.start):
        # 指向变化后的第一个动作之前：变化前（含变化前那一刻）的动作都排在它前面
        first = bisect_right(turns, gap.start)
        if isinstance(gap, MissedDeploy):
            # 只知道部署在减少前后两次读数之间：这段时间里还有别的动作时，在它们前面还是后面说不准，各个位置都列出来
            last = bisect_right(turns, gap.end)
            spots = [f"/actions/{n}" for n in range(first, last + 1) if n - 1 not in glued]
            reasons = [_missed_reason(gap), *([_spots_reason(spots)] if len(spots) > 1 else []), MISSED_DEPLOY_REASON]
            b.review(spots[0], reasons, gap.evidence)
            b.pending[-1]["missed_deploys"] = gap.count
            if len(spots) > 1:
                b.pending[-1]["positions"] = spots
        else:
            b.review(f"/actions/{first}", [gap.reason, CUT_REASON], gap.evidence)

    opers = []
    for i, (name, event) in enumerate(first_deploy.items()):
        mine = [
            d
            for d, e in enumerate(obs.deployments)
            if id(e) in position and actions[position[id(e)]].get("name") == name
        ]
        manual = [e for e in obs.skill_events if e.deploy in mine and e.trigger == SkillTrigger.MANUAL]
        released = sum(e.released is not None for e in manual)
        unread = any(d in obs.skill_unread for d in mine)
        # 可能的释放次数：看到的（不含拿不准的）到再加上每一个拿不准的；标记大半读不到时往上不封顶（两次以上效果一样）
        sure = sum(e.released is not None and not e.unsure for e in manual)
        possible = range(sure, sure + (2 if unread else sum(e.unsure for e in manual)) + 1)
        written = usage_for(released)
        # 各种可能写出来在列候选时都不区分（draft.usage.same_release）时，没有要问的
        alike = all(same_release(release_effect(*usage_for(n)), release_effect(*written)) for n in possible)
        triggers = {s.number: s.trigger for s in event.skills}
        top = _ranked(event.skill)[0].value if event.skill else None
        self_triggered = triggers.get(top) in (SkillTrigger.AUTO, SkillTrigger.PASSIVE)
        # 名字定了、这名干员各次部署读到的技能名合起来也只对得上一个技能：就是它，不看读字的把握。头顶出现过就绪标记
        # （只有手动技能有）而这个技能是自动触发或被动的，两边矛盾，不直接采用
        only = (
            _name_settled(event, thresholds)
            and len({c.value for d in mine for c in obs.deployments[d].skill}) == 1
            and not (self_triggered and any(e.ready_start is not None for e in manual))
        )
        settled = bool(event.skill) and (only or not uncertainty(event.skill, thresholds.skill))
        # 几技能已定、这个技能是自动触发或被动的：MAA 不用去点它，技能用法写 0，看不看得到就绪标记都不影响
        not_pressed = settled and self_triggered
        # 有择时释放的干员干员表里一定写不自动（释放写在技能动作里），拿不准的释放在动作时间线的技能事件里说明
        doubts = (
            []
            if not_pressed or alike or name in plans
            else [
                *([SKILL_UNREAD_REASON] if unread else []),
                *(
                    [SKILL_UNSURE_REASON]
                    if any(e.unsure and e.basis in (None, ReleaseBasis.SELECT) for e in manual)
                    else []
                ),
                *([SKILL_VANISHED_REASON] if any(e.basis == ReleaseBasis.VANISHED for e in manual) else []),
                *(
                    [SKILL_ACTIVE_REASON]
                    if any(e.unsure and e.basis == ReleaseBasis.ACTIVE and e.select is None for e in manual)
                    else []
                ),
                *(
                    [SKILL_SELECT_ACTIVE_REASON]
                    if any(e.unsure and e.basis == ReleaseBasis.ACTIVE and e.select is not None for e in manual)
                    else []
                ),
                *([SKILL_UNSEEN_REASON] if any(e.basis == ReleaseBasis.UNSEEN for e in manual) else []),
            ]
        )
        quiet = not released and not doubts and _skill_free(event, unsure_at, position, thresholds)
        if settled or quiet:
            # quiet：整局没放过技能，各技能都是手动触发、没有被动：带哪个技能都不影响执行，取最可能的，不问
            skill = _json_value(top) if event.skill else min(s.number for s in event.skills)
        else:
            skill = b.field(f"/opers/{i}/skill", event.skill, event.evidence, thresholds.skill)
        if skill == 0:
            # 没有技能的干员：几技能和技能用法都写 0（协议的默认值），不列待确认项
            opers.append({"name": name, "skill": 0, "skill_usage": 0, GENERATED: True})
            continue
        # 每次释放都按即时处理（draft.usage.usage_for）；自动触发的技能没有就绪标记，也算没放过：MAA 不用去点它。
        # 有择时释放的干员（plans）设为不自动，由技能动作和技能用法动作释放
        usage, times = (0, None) if name in plans else written
        entry: dict[str, Any] = {"name": name, "skill": skill, "skill_usage": usage}
        if times is not None:
            entry["skill_times"] = times
        if doubts:
            reason = [*doubts, f"按看到的 {released} 次释放填的是 {usage}", USAGE_CHOICES]
            # 候选是按可能的释放次数写出的技能用法，最高的是按看到的次数填的
            values = dict.fromkeys((usage, *(usage_for(n)[0] for n in possible)))
            choices: list[CandidateJSON] = [{"value": v, "confidence": None} for v in values]
            b.add(f"/opers/{i}/skill_usage", FIELD, reason, choices, event.evidence)
        opers.append({**entry, GENERATED: True})

    steps = _steps(timeline, obs, stopped)
    timings = _plan(timeline, steps, obs)
    for action, timing in zip(actions, timings, strict=True):
        if timing is not None:
            action.update(timing.fields())
    action_timing = [_timing_json(obs, timeline, steps, k, t, stopped) for k, t in enumerate(timings)]
    actions.append({"type": "SkillDaemon"})
    evidence.append(_evidence((obs.battle_end,)))
    unit_kinds.append(None)
    action_timing.append(None)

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
        "unit_kinds": unit_kinds,
        "hints": _all_hints(timeline, actions, unit_kinds, unsure_at, obs),
        "unit_events": _unit_events(obs, timeline, position, actions, bullets, stopped),
        "departures": _departures(obs, timeline, position),
        "retreat_units": retreat_units,
        "skill_stops": stops,
        "bullet_times": bullet_times,
        "action_timing": action_timing,
        "action_times": [
            _time(obs.game_clock, t) for t in (*(item[0] for item in timeline), obs.battle_end.video_time)
        ],
        "game_clock": _game_clock(obs.game_clock),
    }


def _difficulty_pending(b: _Builder, decision: DifficultyDecision) -> None:
    """难度待确认项：候选按观测排好的先后，原因写明为什么要问、选错的后果。开战前画面和目标生命不一致时，证据是这两张
    画面；没拍到本关开战前画面时，原因带上卡片费用的提示，证据是普通和突袭不都对得上的那几张卡的前后对比图。"""
    candidates: list[CandidateJSON] = [{"value": int(d), "confidence": None} for d in decision.candidates]
    if decision.basis == DifficultyBasis.LIFE_CONFLICT:
        reason = [DIFFICULTY_CONFLICT_REASON, DIFFICULTY_CONFLICT_HINT]
        b.add("/difficulty", FIELD, reason, candidates, decision.evidence)
        return
    cards = decision.cards
    shown = [c for c in cards if not (c.fits_normal and c.fits_raid)]
    raid_only = sum(c.fits_raid and not c.fits_normal for c in cards)
    normal_only = sum(c.fits_normal and not c.fits_raid for c in cards)
    if decision.candidates[0] == Difficulty.RAID:
        lead = "待部署区的卡片费用更像突袭，突袭排在前面"
    elif normal_only > raid_only:
        lead = "待部署区的卡片费用更像普通，普通排在前面"
    elif shown:
        lead = "待部署区的卡片费用看不准是哪种难度，普通排在前面"
    elif cards:
        lead = "读到的卡片费用在普通和突袭下都一样，看不出难度，普通排在前面"
    else:
        lead = "没有读到能和游戏数据比较的卡片费用，普通排在前面"
    hint = lead + ("：" + "；".join(_card_line(c) for c in shown) if shown else "")
    b.add("/difficulty", FIELD, [DIFFICULTY_REASON, hint], candidates, tuple(c.evidence for c in shown))


def _card_line(card: CardCost) -> str:
    """一张卡的费用和数据的比较，例如“塔露拉的卡 46 费，数据里 23 费（精二，潜能最多减 2 费），普通下应是 21–23 费，
    差 23 费，突袭下应是 42、44、46 费，对得上”。"""
    notes = [_ELITES[card.elite]] if card.elite is not None and card.elite < len(_ELITES) else []
    if card.potential:
        notes.append(f"潜能最多减 {card.potential} 费")
    text = f"{card.name}的卡 {card.seen} 费，数据里 {_costs(card.data)} 费" + (
        f"（{'，'.join(notes)}）" if notes else ""
    )
    if card.fits_normal:
        return f"{text}，和普通对得上，突袭下应是 {_costs(card.raid)} 费"
    gap = min(abs(card.seen - v) for v in card.normal)
    raid = "对得上" if card.fits_raid else "也对不上"
    return f"{text}，普通下应是 {_costs(card.normal)} 费，差 {gap} 费，突袭下应是 {_costs(card.raid)} 费，{raid}"


def _costs(values: Iterable[int]) -> str:
    """几个费用的写法：连续的写成“21–23”，不连续的用顿号隔开。"""
    ordered = sorted(set(values))
    if len(ordered) > 1 and ordered[-1] - ordered[0] == len(ordered) - 1:
        return f"{ordered[0]}–{ordered[-1]}"
    return "、".join(str(v) for v in ordered)


def _game_time(game: GameClock | None, t: float) -> float | None:
    return round(game.at(t), 1) if game is not None else None


def _game_time_error(game: GameClock | None, t: float) -> float | None:
    return game.error(t) if game is not None else None


def _time(game: GameClock | None, t: float) -> TimeJSON:
    return {"video_time": t, "game_time": _game_time(game, t), "game_time_error": _game_time_error(game, t)}


def _game_clock(game: GameClock | None) -> GameClockJSON | None:
    if game is None:
        return None
    return {
        "scale": game.scale,
        "ratio": game.ratio,
        "increments": game.increments,
        "seconds": game.seconds,
        "segments": [
            {
                "start": s.start,
                "end": s.end,
                "scale": s.scale,
                "ratio": s.ratio,
                "increments": s.increments,
                "seconds": s.seconds,
            }
            for s in game.segments
        ],
        "unsure": [{"start": u.start, "end": u.end, "error": u.error} for u in game.unsure],
    }


@dataclass(frozen=True)
class _Usage:
    """技能用法动作：最后一次择时释放之后还有即时释放时，把技能用法改回好了就用。排在那次技能动作（after）之后，
    离它至少 USAGE_GAP，pre_delay 是补足的现实毫秒（见 _place_usages）。"""

    deploy: int
    after: SkillEvent
    usage: int
    times: int | None
    pre_delay: int | None = None

    def fields(self) -> dict[str, int]:
        return {
            "skill_usage": self.usage,
            **({"skill_times": self.times} if self.times is not None else {}),
            **({"pre_delay": self.pre_delay} if self.pre_delay is not None else {}),
        }


@dataclass(frozen=True)
class _Move:
    """设置单位坐标动作：自己移动的单位当前所在的格子和 MAA 登记的格子（registered，部署格或上一次改过的格子）不同，
    或者看不准当前格子。"""

    deploy: int
    location: tuple[Candidate[tuple[int, int]], ...]
    registered: tuple[int, int] | None
    evidence: tuple[Evidence, ...]


def _candidate_releases(obs: DeploymentObservation) -> dict[str, list[_Item]]:
    """可以写成技能动作的释放，按干员名分组：手动触发的技能看到了释放（含拿不准放没放的那几次，写出时列为操作型待确认项）。"""
    result: dict[str, list[_Item]] = {}
    for e in obs.skill_events:
        if e.trigger != SkillTrigger.MANUAL or e.released is None:
            continue
        deploy = obs.deployments[e.deploy]
        if not deploy.name or (deploy.kind and _ranked(deploy.kind)[0].value != UnitKind.OPERATOR):
            continue
        items = (*obs.selects[e.select].evidence, *e.evidence) if e.select is not None else e.evidence
        result.setdefault(_ranked(deploy.name)[0].value, []).append((e.released, 1, {"type": "Skill"}, items, e))
    return result


UNSURE_RELEASE_ACTION = "这里按放了写成技能动作：保留就是放了，删除就是没放"
STOP_RETREAT_EVENT = (
    "按 STOP 提前结束了技能，下一个动作就是撤退这名单位：撤退本身就会结束技能，这里不写技能动作，"
    "时机条件写在后面的撤退上"
)
STOP_RETREAT_BULLET = "；STOP 后紧接着撤退她，只写撤退，子弹时间写在撤退前面"


def _unsure_release_reason(e: SkillEvent) -> str:
    """拿不准放没放的那次释放的依据（和干员表技能用法的待确认说明同一套）。"""
    if e.basis == ReleaseBasis.VANISHED:
        return SKILL_VANISHED_REASON
    if e.basis == ReleaseBasis.ACTIVE:
        return SKILL_SELECT_ACTIVE_REASON if e.select is not None else SKILL_ACTIVE_REASON
    if e.basis == ReleaseBasis.UNSEEN:
        return SKILL_UNSEEN_REASON
    return SKILL_UNSURE_REASON


def _skill_plan(
    candidates: dict[str, list[_Item]], probe: list[_Item], timings: list[Timing | None], forced: set[int]
) -> tuple[list[_Item], dict[int, _Item], set[str]]:
    """按技能用法的规则定下要写的技能动作（docs/draft.md 的“技能与技能用法”）。probe 是放进了全部可写释放的动作
    序列，timings 是它的即时与择时判断。一次释放是不是择时，从就绪量到点开（Timing.held），不夹到上一个动作结束：
    MAA 按技能用法自动释放时技能一就绪就放，所以就绪以后留过界线才放的不能交给技能用法。有择时释放的干员，写到最后
    一次择时释放为止的每次释放；拿不准放没放的释放也都写成技能动作（列为待确认项，删掉就是没放），不并进技能用法动作
    动作。之后还有释放时，在最后写出的那次技能动作之后写技能用法动作（位置见 _place_usages）。返回（技能动作，技能
    事件（id）-> 它的技能用法动作，有择时释放的干员名）。"""
    timed = {
        id(item[4])
        for item, t in zip(probe, timings, strict=True)
        if t is not None and (t.timed or (t.held is not None and t.held > BOUNDARY))
    } | forced
    releases: list[_Item] = []
    usages: dict[int, _Item] = {}
    plans: set[str] = set()
    for name, items in candidates.items():
        if not any(id(item[4]) in timed for item in items):
            continue
        marks = [k for k, item in enumerate(items) if id(item[4]) in timed or item[4].unsure]
        plans.add(name)
        last = items[marks[-1]]
        releases += items[: marks[-1] + 1]
        rest = len(items) - marks[-1] - 1
        if rest:
            usage = _Usage(last[4].deploy, last[4], *usage_for(rest))
            usages[id(last[4])] = (last[0], 1, {"type": "SkillUsage"}, last[3], usage)
    return releases, usages, plans


def _sequence(opening: list[_Item], items: list[_Item], before: dict[int, list[_Item]]) -> list[_Item]:
    """排好的动作序列：开局补的倍速在最前，其余按（排序时刻, 先后次序）排；before 是按对象（id）插在它紧前的动作
    （依次是设置单位坐标、子弹时间）。"""
    result = list(opening)
    for item in sorted(items, key=lambda i: i[:2]):
        result += before.get(id(item[4]), [])
        result.append(item)
    return result


def _place_usages(
    timeline: list[_Item],
    usages: dict[int, _Item],
    closed: set[int],
    stopped: dict[int, SkillStop],
    obs: DeploymentObservation,
) -> list[_Item]:
    """把技能用法动作（usages：技能事件（id）-> 技能用法动作）插进排好的动作序列（docs/draft.md 的“技能与技能用法”）。
    MAA 同一名干员两次自动释放之间至少隔 USAGE_GAP，但不算技能动作的点击；技能真正开始以前头顶的就绪标记还在，
    技能用法动作紧跟着技能动作时，MAA 会马上再点开她：次数被用掉，技能已经开始的话点到 STOP 把它关掉。所以技能
    用法动作排在离技能动作至少 USAGE_GAP 的地方，不推迟别的动作（timing.usage_slot）；closed 是后面不能插入的动作
    （子弹时间、紧接着按名字动作的设置单位坐标，对象的 id）。"""
    if not usages:
        return timeline
    steps = _steps(timeline, obs, stopped)
    rates = step_rates([item[2]["type"] for item in timeline] + ["SkillDaemon"])
    timings = plan(steps, obs.battle.start, obs.game_clock, obs.kills, rates[:-1])
    shut = {k for k, item in enumerate(timeline) if id(item[4]) in closed}
    waits: dict[int, int] = {}
    placed: dict[int, list[_Item]] = {}
    for k, item in enumerate(timeline):
        if id(item[4]) not in usages:
            continue
        _, order, action, proof, usage = usages[id(item[4])]
        j, pre_delay = usage_slot(steps, timings, rates, obs.battle.start, obs.game_clock, k, shut, waits)
        waits[j] = waits.get(j, 0) + (pre_delay or 0)
        placed.setdefault(j, []).append((timeline[j][0], order, action, proof, replace(usage, pre_delay=pre_delay)))
    return [entry for k, item in enumerate(timeline) for entry in (item, *placed.get(k, ()))]


JOIN = 0.25  # 不暂停时，面板关上到下一个动作开始最多隔着的视频秒数（扫描帧的间隔），算作在同一段慢放里紧接着做


@dataclass(frozen=True)
class _Bullet:
    """子弹时间动作：作者点开场上的干员（第 select 次点选，deploy 是她的部署下标）以后，在慢放（或暂停）里做了下一个
    动作 then（部署事件，或者她自己的技能事件、提前结束技能、撤退）。start 是子弹时间的执行时刻：点开的时刻；先按了
    她自己的技能、撤退（算那个动作本身的操作）、又在暂停里部署时，是按下的时刻。then_start 是下一个动作的执行时刻。"""

    deploy: int
    select: int
    then: Any
    start: float
    then_start: float
    message: str
    evidence: tuple[Evidence, ...]


_PRESSES = {SkillEvent: "按技能", SkillStop: "按 STOP 提前结束技能", Retreat: "撤退"}


def _real(clock: GameClock | None, start: float, end: float) -> float:
    """视频时间 start 到 end 是多少现实秒：后期加速过的视频按换算比例折回（分段换算时取 start 所在的一段）。"""
    if clock is None:
        return end - start
    scale = clock.scale
    if scale is None:
        scale = next((s.scale for s in clock.segments if s.start <= start <= s.end), 1.0)
    return (end - start) * scale


def _bullets(obs: DeploymentObservation, thresholds: Thresholds) -> list[_Bullet]:
    """要写的子弹时间（docs/draft.md 的“子弹时间”）。只看点开场上干员的点选（召唤物、关卡装置、类别未定的不算），
    按画面上的先后：
    - 下一个动作是她自己的技能、提前结束技能或撤退（这次点选按下的）：点开到按下超过 QUICK_PRESS 现实秒，作者是在
      慢放里等时机，写在那个动作前面；没超过算那个动作本身的操作，不写。按她自己的技能时等技力不算等时机（MAA 的
      技能动作自己会点开干员等到就绪再按）：点开时还没就绪的，从就绪的时刻（_ready）量到按下。
    - 没按她自己的按钮：面板开着时（或者紧接着，隔着不到 JOIN 秒）拿起卡部署，写在这次部署前面。点开以后又暂停、
      面板关上时还在暂停（UnitSelect.hold）的，到恢复运行以前在暂停里开始的部署也算；先马上按了她自己的按钮、
      游戏还在暂停时，按下以后的部署也算。
    子弹时间后面接技能或撤退时目标要相同（协议要求），所以下一个动作是别的单位的点选（点开别人放技能、撤退）时不写。
    目标已经撤下了也不写：暂停里点开她马上撤退、又在暂停里部署，MAA 在场上找不到她，会去点待部署区里还在冷却的卡。"""
    own: dict[int, Any] = {}
    for e in obs.skill_events:
        if e.select is not None and e.trigger == SkillTrigger.MANUAL and e.released is not None:
            own[e.select] = e
    for s in obs.skill_stops:
        own[s.select] = s
    for r in obs.retreats:
        if r.select is not None:
            own[r.select] = r
    starts = [(e.drag_start if e.drag_start is not None else e.video_time, d) for d, e in enumerate(obs.deployments)]
    result: list[_Bullet] = []
    taken: set[int] = set()
    for k, s in enumerate(obs.selects):
        if s.deploy is None:
            continue
        target = obs.deployments[s.deploy]
        kinds = _ranked(target.kind)
        if (
            not target.name
            or not kinds
            or kinds[0].value != UnitKind.OPERATOR
            or uncertainty(target.kind, thresholds.other)
        ):
            continue
        mine = own.get(k)
        wait = _real(obs.game_clock, s.start, s.end)
        if mine is not None:
            press = _PRESSES[type(mine)]
            ready = _ready(s, mine)
            waited = _real(obs.game_clock, max(s.start, ready), s.end) if ready is not None else wait
            if waited > QUICK_PRESS:
                since = "技能就绪以后" if ready is not None and ready > s.start else "点开这名干员以后"
                message = (
                    f"{since}在慢放里等了 {waited:.1f} 秒（现实时间，超过 {QUICK_PRESS:g} 秒的界线）才{press}："
                    f"等待写在子弹时间上，{press}只带慢放中的 pre_delay"
                )
                result.append(_Bullet(s.deploy, k, mine, s.start, s.end, message, s.evidence))
                continue
            if s.hold is None or isinstance(mine, Retreat):
                continue
            begin, end = s.end, s.hold
            how = f"点开这名干员 {wait:.1f} 秒后{press}（算那个动作本身的操作），这时游戏还在暂停，又在暂停中部署"
        elif s.hold is not None:
            begin, end = s.start, s.hold
            how = "点开这名干员以后又暂停，在暂停中部署"
        else:
            begin, end = s.start, s.end + JOIN
            how = "点开这名干员以后，在慢放中接着部署"
        then = min(((t, d) for t, d in starts if begin <= t < end and d not in taken), default=None)
        other = [o.start for j, o in enumerate(obs.selects) if j != k and begin <= o.start < end]
        if then is None or any(t < then[0] for t in other):
            continue
        taken.add(then[1])
        message = f"{how}：MAA 不能暂停，在这次部署前面写子弹时间（慢放）" if s.hold is not None else how
        result.append(_Bullet(s.deploy, k, obs.deployments[then[1]], begin, then[0], message, s.evidence))
    return result


def _ready(select: UnitSelect, pressed: Any) -> float | None:
    """点开以后按她自己的技能时，技能就绪的最早时刻：面板上技能按钮显示 READY，或者头顶的就绪标记出现（按下以后才
    读到的不算）；都读不到、或按的不是技能时为 None。"""
    if not isinstance(pressed, SkillEvent):
        return None
    marker = pressed.ready_start if pressed.ready_start is not None and pressed.ready_start <= select.end else None
    return min((t for t in (select.ready, marker) if t is not None), default=None)


def _step(item: _Item, obs: DeploymentObservation) -> Step:
    """动作序列里一项的执行、结束和条件满足时刻（见 draft.timing.Step）。子弹时间的条件满足是后一个动作的。"""
    t, _, _, _, event = item
    if isinstance(event, DeployEvent):
        return Step(event.drag_start if event.drag_start is not None else t, t, event.available, floor=True)
    if isinstance(event, Retreat):
        return Step(obs.selects[event.select].start if event.select is not None else t, t, PREVIOUS)
    if isinstance(event, SkillStop):
        select = obs.selects[event.select]
        return Step(select.start, select.end, PREVIOUS)
    if isinstance(event, SkillEvent) and event.select is not None:
        return Step(obs.selects[event.select].start, t, event.ready_start)
    if isinstance(event, DeviceSkill):
        select = obs.selects[event.select]
        return Step(select.start, select.end, None)
    if isinstance(event, _Move | _Usage):
        return Step(t, -math.inf, None)  # MAA 随上一个动作立即执行，不算“上一个动作结束”
    if isinstance(event, _Bullet):
        then = _step((t, 1, {}, (), event.then), obs)
        return Step(event.start, event.start, then.condition, floor=then.floor, waits=False)
    return Step(t, t, None)


def _steps(timeline: list[_Item], obs: DeploymentObservation, stopped: dict[int, SkillStop]) -> list[Step]:
    """动作序列各项的 Step。子弹时间后面的动作从按下（部署是拿起卡）算执行，只带慢放中的 pre_delay（Step.slow）。
    stopped 是 STOP 后紧接着的撤退（id）-> 那次提前结束技能：撤退替 STOP 执行，按 STOP 的点开算执行，时机条件同 STOP。"""
    steps = []
    for k, item in enumerate(timeline):
        stop = stopped.get(id(item[4]))
        step = _step(item, obs) if stop is None else Step(obs.selects[stop.select].start, item[0], PREVIOUS)
        bullet = timeline[k - 1][4] if k else None
        if isinstance(bullet, _Bullet):
            step = Step(bullet.then_start, step.end, PREVIOUS, slow=True)
        steps.append(step)
    return steps


def _plan(timeline: list[_Item], steps: list[Step], obs: DeploymentObservation) -> list[Timing | None]:
    rates = step_rates([item[2]["type"] for item in timeline])
    return plan(steps, obs.battle.start, obs.game_clock, obs.kills, rates)


def _timings(timeline: list[_Item], obs: DeploymentObservation) -> list[Timing | None]:
    return _plan(timeline, _steps(timeline, obs, {}), obs)


def _unit_moves(
    obs: DeploymentObservation, timeline: list[_Item], threshold: Threshold
) -> tuple[dict[int, _Item], list[_Item]]:
    """自己移动的单位要写的设置单位坐标动作。MAA 按名字的技能、撤退，以及按技能用法自动释放（逐个看登记格子上的
    就绪标记），都按它登记的格子找这个单位，所以当前格子（UnitMove）和登记的对不上时要改：按名字的动作（技能、提前
    结束技能、撤退）紧前的，返回 对象（id）-> 动作；没有写成动作的释放（即时释放，靠技能用法自动放）之前的，按那次
    释放的时刻单独排进动作序列。当前格子和登记的相同、又拿得准（threshold 是格子的待确认阈值）时不写；登记的格子
    来自拿不准的读数（部署格或上一次改的格子列为待确认项）时照写：使用者可能改选了别的候选，MAA 登记的就是那一格。"""
    keys = {(item[4].deploy, _step(item, obs).start) for item in timeline if _named(item[4])}
    loose = [(m.before, 1, None, (), m) for m in obs.unit_moves if (m.deploy, m.before) not in keys]
    seen = {(m.deploy, m.before): m for m in obs.unit_moves}
    registered: dict[int, tuple[int, int] | None] = {}
    unsure: set[int] = set()  # 登记的格子来自拿不准的读数的部署（id）
    result: dict[int, _Item] = {}
    extra: list[_Item] = []
    for item in sorted([*timeline, *loose], key=lambda i: i[:2]):
        event = item[4]
        if isinstance(event, DeployEvent):
            registered[id(event)] = _ranked(event.location)[0].value if event.location else None
            if event.location and uncertainty(event.location, threshold):
                unsure.add(id(event))
            continue
        if isinstance(event, UnitMove):
            move = event
        elif _named(event):
            move = seen.get((event.deploy, _step(item, obs).start))
        else:
            continue
        if move is None or not move.location:
            continue
        key = id(obs.deployments[move.deploy])
        top = _ranked(move.location)[0].value
        doubtful = bool(uncertainty(move.location, threshold))
        if top == registered.get(key) and not doubtful and key not in unsure:
            continue
        action = _Move(move.deploy, move.location, registered.get(key), move.evidence)
        if isinstance(event, UnitMove):
            extra.append((move.before, 1, {"type": "SetUnitLocation"}, move.evidence, action))
        else:
            result[id(event)] = (item[0], item[1], {"type": "SetUnitLocation"}, move.evidence, action)
        registered[key] = top
        if doubtful:
            unsure.add(key)
        else:
            unsure.discard(key)
    return result, extra


def _stops_before_retreat(timeline: list[_Item]) -> dict[int, SkillStop]:
    """STOP 后紧接着撤退同一个单位：撤退（id）-> 那次提前结束技能。中间只许有工具给这名单位补的设置单位坐标（不是
    作者的操作），隔着子弹时间或作者的其他操作时不算。撤退本身就会结束技能；MAA 的技能动作点下去时技能已经结束的话，
    会一直等下一次就绪，后面的动作都执行不到，所以只写撤退。"""
    result: dict[int, SkillStop] = {}
    for k, item in enumerate(timeline):
        stop = item[4]
        if not isinstance(stop, SkillStop):
            continue
        rest = (later[4] for later in islice(timeline, k + 1, None))
        after = next((e for e in rest if not (isinstance(e, _Move) and e.deploy == stop.deploy)), None)
        if isinstance(after, Retreat) and after.deploy == stop.deploy:
            result[id(after)] = stop
    return result


def _named(event: Any) -> bool:
    """按名字找单位的动作：技能、提前结束技能、撤退（有部署下标的）。"""
    return isinstance(event, SkillEvent | SkillStop | Retreat) and event.deploy is not None


def _timing_json(
    obs: DeploymentObservation,
    timeline: list[_Item],
    steps: list[Step],
    k: int,
    t: Timing | None,
    stopped: dict[int, SkillStop],
) -> ActionTimingJSON | None:
    """第 k 个动作的即时与择时判断（报告用）；证据取这个动作和上一个动作的证据里离条件满足、执行最近的画面。
    上一个动作不算随它立即执行的设置单位坐标、技能用法动作（见 _step）。子弹时间的条件满足是后一个动作的；子弹时间
    后面的动作的“条件”是子弹时间开始（bullet）；看不出条件满足时刻、按即时处理的部署是 unknown。替 STOP 执行的撤退
    （stopped）按 STOP 的点开算执行，那次 STOP 的画面也是候选。"""
    if t is None:
        return None
    item = timeline[k]
    event = item[4].then if isinstance(item[4], _Bullet) else item[4]
    start = steps[k].start
    clock = obs.game_clock
    before = next((timeline[j] for j in range(k - 1, -1, -1) if steps[j].end > -math.inf), None)
    stop = stopped.get(id(item[4]))
    pool = [*item[3], *(stop.evidence if stop is not None else ()), *(before[3] if before is not None else ())]
    moments = [when for when in (t.condition, start) if when is not None]
    picked = dict.fromkeys(min(pool, key=lambda e: abs(e.video_time - when)) for when in moments if pool)
    anchors: list[AnchorJSON] = (
        [{"field": "kills", "value": t.kills.value, "time": _time(clock, t.kills.time)}] if t.kills else []
    )
    return {
        "condition": "bullet"
        if steps[k].slow
        else "unknown"
        if t.condition is None
        else "available"
        if isinstance(event, DeployEvent)
        else "ready"
        if isinstance(event, SkillEvent)
        else "previous",
        "condition_time": _time(clock, t.condition) if t.condition is not None else None,
        "execute": _time(clock, start),
        "previous": _time(clock, t.previous),
        "delay": t.delay,
        "timed": t.timed,
        "anchors": anchors,
        "pre_delay": t.pre_delay,
        "clock_error": t.error,
        "evidence": _evidence(tuple(picked)),
    }


def _all_hints(
    timeline: list[_Item],
    actions: list[dict[str, Any]],
    unit_kinds: list[str | None],
    unsure_at: set[int],
    obs: DeploymentObservation,
) -> list[HintJSON]:
    """全部提示，按涉及的位置排列、依次编号：镜头移动（排在它之后的第一个动作之前）和同名冲突。"""
    placed: list[tuple[int, int, HintJSON]] = []
    for move in obs.camera_moves:
        position = sum(1 for item in timeline if item[0] <= move.start)
        deploys_after = any(isinstance(item[4], DeployEvent | Retreat) for item in timeline[position:])
        placed.append((position, 0, _camera_hint(position, move, deploys_after)))
    for hint in _hints(timeline, actions, unit_kinds, unsure_at, obs.roster):
        placed.append((int(hint["pointer"].rsplit("/", 1)[1]), 1, hint))
    placed.sort(key=lambda item: item[:2])
    return [{**hint, "id": f"h{n}"} for n, (_, _, hint) in enumerate(placed, 1)]


def _camera_hint(position: int, move: CameraMove, deploys_after: bool) -> HintJSON:
    """镜头移动的提示：pointer 指向一个位置（/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前），要在这里补移动镜头
    动作。deploys_after：这以后还有部署。"""
    kills = f"（移动前击杀数 {move.kills}）" if move.kills is not None else ""
    if not deploys_after:
        after = "这以后草稿里没有部署；作业里之后还有按格子写的动作（例如技能、撤退）时，同样要先补上这个动作。"
    elif move.estimated:
        after = "移动后的视角从画面上估出来了，之后部署的格子按移动后的视角写。"
    else:
        after = "移动后的视角从画面上估不出来，之后部署的格子都列为待确认项。"
    return {
        "id": "",
        "pointer": f"/actions/{position}",
        "kind": CAMERA_MOVE,
        "message": f"这里镜头移动了{kills}。{CAMERA_MOVE_HINT}{after}",
        "evidence": _evidence(move.evidence),
    }


def _missed_reason(gap: MissedDeploy) -> str:
    """漏认部署的核对原因：读数怎么变、认出了几次、缺几次。"""
    entered = gap.before - gap.after
    known = f"只认出了 {entered - gap.count} 次" if gap.count < entered else "却没有认出来"
    return (
        f"这里缺 {gap.count} 次部署：“剩余可放置角色”从 {gap.before} 减到 {gap.after}，说明有 {entered} 个单位上场，"
        f"工具{known}"
    )


def _spots_reason(spots: list[str]) -> str:
    """漏认的部署可能在几个位置时的说明。"""
    return (
        f"这两次读数之间还有别的动作，漏掉的部署可能在 {'、'.join(spots)} 中任何一个位置：对照视频，不在 {spots[0]} 时"
        "把这一项的 pointer 改成对的位置；缺的几次不在同一个位置时，在其他位置手工加核对型待确认项"
    )


def _unconfirmed_reason(event: DeployEvent) -> str:
    """部署未确认的待确认原因：按实际的否定线索写（DeployEvent.doubts）。"""
    doubts = [DOUBT_REASONS[d] for d in Doubt if d in event.doubts] or [DOUBT_REASONS[Doubt.NO_SIGNAL]]
    return "；".join([*doubts, UNCONFIRMED_TAIL])


def _asked(b: _Builder, pointer: str) -> bool:
    return any(p["pointer"] == pointer for p in b.pending)


def _follow_unit(
    b: _Builder,
    where: str,
    action: dict[str, Any],
    at: int,
    target: dict[str, Any],
    deploy: DeployEvent,
    evidence: tuple[Evidence, ...],
    thresholds: Thresholds,
) -> None:
    """按名字指向第 at 个动作部署的干员：名字和 role 照部署动作写；部署的名字或 role 列了待确认项时，这里的同一项也
    列为待确认项，和那次部署填同一个值（用户换了名字，按名字的后续动作跟着换）。"""
    same = (NAMED_UNIT_REASON.format(f"/actions/{at}"),)
    if _asked(b, f"/actions/{at}/name"):
        action["name"] = b.field(f"{where}/name", deploy.name, evidence, thresholds.name, extra_reasons=same)
    else:
        action["name"] = target.get("name")
    _follow_role(b, where, action, at, target, deploy, evidence, thresholds, same)


def _follow_role(
    b: _Builder,
    where: str,
    action: dict[str, Any],
    at: int,
    target: dict[str, Any],
    deploy: DeployEvent,
    evidence: tuple[Evidence, ...],
    thresholds: Thresholds,
    same: tuple[str, ...],
) -> None:
    """同名冲突时带上部署动作的职业 role；部署的 role 待确认时，这里的 role 也要确认，和那次部署填同一个值。"""
    if "role" not in target:
        return
    if _asked(b, f"/actions/{at}/role"):
        action["role"] = b.field(f"{where}/role", deploy.role, evidence, thresholds.other, extra_reasons=same)
    else:
        action["role"] = target["role"]


@dataclass(frozen=True)
class _Placed:
    """已经写下的动作：部署事件（id）-> 动作下标，动作，各动作部署的单位类别，类别未定的部署动作的下标。"""

    position: dict[int, int]
    actions: list[dict[str, Any]]
    unit_kinds: list[str | None]
    unsure_at: set[int]


def _retreat_action(
    b: _Builder,
    where: str,
    action: dict[str, Any],
    retreat: Retreat,
    obs: DeploymentObservation,
    placed: _Placed,
    thresholds: Thresholds,
) -> int | None:
    """撤退动作：干员按名字写（同名冲突时带上部署动作的职业 role）；召唤物、关卡装置、类别未定的单位和预置单位按格子写。
    名字、格子跟着撤下的那次部署：部署的这一项列了待确认项（不论原因：把握不够、视角拿不准、格子被占用）时，撤退的
    同一项也要确认。干员的返还对不上、撤下的是预置单位时，列操作型待确认项。返回撤下的那次部署的动作下标（不知道是
    哪一次部署时为 None）。"""
    deploy = obs.deployments[retreat.deploy] if retreat.deploy is not None else None
    at = placed.position.get(id(deploy)) if deploy is not None else None
    if at is not None:
        same = (SAME_UNIT_REASON.format(f"/actions/{at}"),)
        operator = placed.unit_kinds[at] == UnitKind.OPERATOR and at not in placed.unsure_at
        field = "name" if operator and placed.actions[at].get("name") is not None else "location"
        asked = any(p["pointer"] == f"/actions/{at}/{field}" for p in b.pending)
        action[field] = b.field(
            f"{where}/{field}",
            deploy.name if field == "name" else deploy.location,
            retreat.evidence,
            thresholds.name if field == "name" else thresholds.location,
            extra_reasons=same if asked else (),
        )
        if field == "name":
            _follow_role(b, where, action, at, placed.actions[at], deploy, retreat.evidence, thresholds, same)
    else:
        which = (RETREAT_WHICH_REASON,) if len(retreat.location) > 1 else ()
        action["location"] = b.field(
            f"{where}/location", retreat.location, retreat.evidence, thresholds.location, extra_reasons=which
        )
    operations = []
    if retreat.preplaced is not None:
        operations.append(RETREAT_PREPLACED_REASON.format(retreat.preplaced))
    if not refund_matches(retreat):
        paid = deploy.signals.cost_drop if deploy is not None else None
        operations.append(RETREAT_REFUND_REASON.format(refund=retreat.refund, paid=paid, expected=retreat.expected))
    if operations:
        b.operation(where, "；".join(operations), retreat.evidence)
    return at


def refund_matches(retreat: Retreat) -> bool:
    """干员撤退返还的费用和应返还的对得上：读到的跳升里可能含有至多 retreat.regen 点自然回费（按点选前的回费速度
    推算，推不出时为 0）。读不出时不算对不上。"""
    if retreat.refund is None or retreat.expected is None:
        return True
    return retreat.expected <= retreat.refund <= retreat.expected + retreat.regen


def _occupancy(obs: DeploymentObservation) -> tuple[dict[int, int], dict[int, float]]:
    """按时间走一遍部署、撤退和离场，返回（落在别的单位还在场的格子上的部署 -> 占着格子的部署，各次部署的单位撤退
    或离场的时刻）。下标都是 deployments 的下标。撤退认出了部署时按部署，没认出时（同名的几个分不清、预置单位）按
    最可能的格子；离场按部署。同一时刻先离开再部署。"""
    steps: list[tuple[float, int, Any]] = [
        *((e.video_time, 1, d) for d, e in enumerate(obs.deployments)),
        *((r.video_time, 0, r) for r in obs.retreats),
        *((x.video_time, 0, x) for x in obs.departures),
    ]
    field: dict[tuple[int, int], int] = {}  # 格子 -> 占着它的部署
    blocked: dict[int, int] = {}
    left_at: dict[int, float] = {}
    for t, _, item in sorted(steps, key=lambda s: s[:2]):
        if isinstance(item, int):
            e = obs.deployments[item]
            if e.location:
                tile = _ranked(e.location)[0].value
                if tile in field:
                    blocked[item] = field[tile]
                field[tile] = item
            continue
        d = item.deploy
        if d is None and isinstance(item, Retreat) and item.location:
            d = field.get(_ranked(item.location)[0].value)
        if d is None:
            continue
        left_at.setdefault(d, t)
        for tile in [tile for tile, held in field.items() if held == d]:
            del field[tile]
    return blocked, left_at


def _redeploy_explained(obs: DeploymentObservation, d: int, left_at: dict[int, float]) -> bool:
    """第 d 次部署的干员之前部署过，上一次部署的这名干员在这以前撤退或离场了。只看干员的部署：同名的召唤物或关卡装置
    （例如召唤物 Mon3tr）撤下了，不说明干员离开了场上。"""
    event = obs.deployments[d]
    name = _ranked(event.name)[0].value if event.name else None
    earlier = [
        p
        for p, e in enumerate(obs.deployments[:d])
        if e.name
        and _ranked(e.name)[0].value == name
        and (not e.kind or _ranked(e.kind)[0].value == UnitKind.OPERATOR)
        and e.video_time <= event.video_time
    ]
    return bool(earlier) and left_at.get(earlier[-1], math.inf) <= event.video_time


def _skill_free(event: DeployEvent, unsure_at: set[int], position: dict[int, int], thresholds: Thresholds) -> bool:
    """这名干员带哪个技能都不影响执行（判定顺序第 4 步）：名字和类别都定了，可能的各技能（各形态的全部技能，不只是
    暂定的那个）都是手动触发、也没有被动。调用方另外要求整局没放过技能。"""
    return (
        bool(event.skills)
        and all(s.trigger == SkillTrigger.MANUAL and not s.passive_effect for s in event.skills)
        and _name_settled(event, thresholds)
        and position.get(id(event)) not in unsure_at
    )


def _skill_message(event: SkillEvent) -> str:
    cost = "；这个技能会直接给部署费用" if event.gives_cost else ""
    if event.trigger == SkillTrigger.AUTO:
        return f"技能自动触发：技能点满以后自己释放，画面上没有就绪标记，读不出释放时刻{cost}"
    if event.basis == ReleaseBasis.VANISHED:
        if event.released is not None:
            return f"可能释放了技能：就绪标记消失时单位还在场上，但逐帧补看也没找到点开它或技能生效的画面，要核对{cost}"
        return f"看不出放没放技能：就绪标记消失了，没有看到点开或技能生效的画面，也看不出单位还在不在场上{cost}"
    if event.unsure and event.basis == ReleaseBasis.ACTIVE and event.select is not None:
        return (
            "可能放了技能：点开这名单位以后头顶开始一段技能生效的标记，但点开以前没读到就绪标记，也可能只是点开看了看、"
            f"技能自己生效了{cost}"
        )
    if event.unsure and event.basis == ReleaseBasis.ACTIVE:
        return f"可能放了技能：头顶换成技能生效的标记，但逐帧补看也没找到点开这名单位，也可能是技能自己又生效了{cost}"
    if event.basis == ReleaseBasis.UNSEEN:
        return (
            "可能放了技能：点开了这名单位，按技能机制技能早该又好了，头顶却很久没读到就绪标记，点开后也没看到按技能的"
            f"直接后果，要核对{cost}"
        )
    if event.unsure:
        return f"点开这名单位时技能是就绪的，之后就绪标记还在（技能还有充能），看不出放没放技能{cost}"
    if event.basis == ReleaseBasis.COST:
        return "释放技能：作者点开这名单位以后部署费用随即跳升（这个技能会直接给部署费用）"
    if event.basis == ReleaseBasis.TOKEN:
        return f"释放技能：作者点开这名单位以后待部署区随即多出召唤物卡（这个技能放出来会立即获得召唤物）{cost}"
    if event.released is not None:
        return f"释放技能：头顶出现就绪标记以后，作者点开这名单位、点了技能按钮{cost}"
    return f"技能就绪，没有释放{cost}"


def _at(timeline: list[_Item], t: float) -> str:
    """视频时间 t 之后的第一个动作之前的位置（同 /actions/N 的核对型待确认项）。"""
    return f"/actions/{sum(1 for item in timeline if item[0] <= t)}"


def _departures(obs: DeploymentObservation, timeline: list[_Item], position: dict[int, int]) -> list[DepartureJSON]:
    """离场列表（不写进作业）：unit 指向离场的单位的部署动作，pointer 是离场的位置（离场之后的第一个动作之前）。"""
    rows: list[DepartureJSON] = []
    for x in obs.departures:
        event = obs.deployments[x.deploy]
        if id(event) not in position:
            continue
        rows.append(
            {
                "id": f"l{len(rows) + 1}",
                "unit": f"/actions/{position[id(event)]}",
                "pointer": _at(timeline, x.video_time),
                "video_time": x.video_time,
                "game_time": _game_time(obs.game_clock, x.video_time),
                "game_time_error": _game_time_error(obs.game_clock, x.video_time),
                "reason": x.reason.value,
                "message": DEPARTURE_MESSAGES[x.reason],
                "evidence": _evidence(x.evidence),
            }
        )
    return rows


def _unit_events(
    obs: DeploymentObservation,
    timeline: list[_Item],
    position: dict[int, int],
    actions: list[dict[str, Any]],
    bullets: list[_Bullet],
    stopped: dict[int, SkillStop],
) -> list[UnitEventJSON]:
    """动作时间线上的点选和技能事件（不写进作业）。pointer 指向事件之后的第一个动作之前（同 /actions/N 的核对型
    待确认项），unit 指向这名单位的部署动作。释放技能和撤退的那次点选并进技能事件和撤退动作，写成子弹时间的点选
    并进子弹时间动作（它的证据就是这次点选的面板），都不单列。STOP 后紧接着撤退、没写成技能动作的那次点选单列
    （stopped：撤退（id）-> 提前结束技能），附 STOP 的画面。"""
    deploy_action = {d: position[id(e)] for d, e in enumerate(obs.deployments) if id(e) in position}

    def at(t: float) -> str:
        return _at(timeline, t)

    def unit(d: int | None) -> str | None:
        return f"/actions/{deploy_action[d]}" if d in deploy_action else None

    used = {e.select for e in obs.skill_events if e.select is not None}
    used |= {r.select for r in obs.retreats if r.select is not None}
    merged = {s.select: s for s in stopped.values()}
    used |= {s.select for s in (*obs.skill_stops, *obs.device_skills) if s.select not in merged}
    used |= {b.select for b in bullets}
    rows: list[tuple[float, UnitEventJSON]] = []
    for k, s in enumerate(obs.selects):
        if k in used:
            continue
        item: UnitEventJSON = {
            "id": "",
            "kind": "select",
            "pointer": at(s.start),
            "unit": unit(s.deploy),
            "video_time": s.start,
            "game_time": _game_time(obs.game_clock, s.start),
            "game_time_error": _game_time_error(obs.game_clock, s.start),
            "ready": None,
            "released": None,
            "trigger": None,
            "gives_cost": None,
            "unsure": None,
            "message": STOP_RETREAT_EVENT if k in merged else "点开了这名场上单位，没有放技能",
            "evidence": _evidence(merged[k].evidence if k in merged else s.evidence),
        }
        rows.append((s.start, item))
    for e in obs.skill_events:
        t = e.released if e.released is not None else e.ready_start if e.ready_start is not None else 0.0
        item = {
            "id": "",
            "kind": "skill",
            "pointer": at(t),
            "unit": unit(e.deploy),
            "video_time": t,
            "game_time": _game_time(obs.game_clock, t),
            "game_time_error": _game_time_error(obs.game_clock, t),
            "ready": [e.ready_start, e.ready_end] if e.trigger == SkillTrigger.MANUAL else None,
            "released": e.released,
            "trigger": e.trigger.value,
            "gives_cost": e.gives_cost,
            "unsure": e.unsure,
            "message": _skill_message(e),
            "evidence": _evidence(e.evidence),
        }
        rows.append((t, item))
    rows.sort(key=lambda row: row[0])
    for n, (_, item) in enumerate(rows, 1):
        item["id"] = f"e{n}"
    return [item for _, item in rows]


def _hints(
    timeline: list[_Item],
    actions: list[dict[str, Any]],
    unit_kinds: list[str | None],
    unsure_at: set[int],
    roster: tuple[str, ...],
) -> list[HintJSON]:
    """同名冲突的提示：部署召唤物或关卡装置的那一刻，同名干员的卡还在待部署区时，MAA 按名字选卡可能拖错卡。
    类别未定的部署（unsure_at）也要看：选召唤物或关卡装置时同样可能拖错卡。

    卡在不在待部署区以画面读数（DeploySignals.operator_card_waiting）为准；没读到时按编队名单和部署顺序推断：
    同名干员在编队名单里、或者这个对局确定部署过，而在这一步之前还没有部署，卡就还在待部署区。"""
    operators = set(roster) | {
        a.get("name")
        for i, (a, k) in enumerate(zip(actions, unit_kinds))
        if k == UnitKind.OPERATOR and i not in unsure_at
    }
    hints: list[HintJSON] = []
    deployed: set[str] = set()
    for index, (_, _, action, _, event) in enumerate(timeline):
        name = action.get("name")
        if not isinstance(event, DeployEvent) or name is None:
            continue
        unsure = index in unsure_at
        if unit_kinds[index] == UnitKind.OPERATOR and not unsure:
            deployed.add(name)
            continue
        waiting = event.signals.operator_card_waiting
        if waiting is None:
            waiting = name in operators and name not in deployed
            seen = f"按编队名单和部署顺序，同名干员 {name} 这时还没有部署，卡在待部署区"
        else:
            seen = f"画面上同名干员 {name} 的卡这时还在待部署区"
        if not waiting:
            continue
        if unsure:
            what = f"这一步部署的类别还没定（{name}），选召唤物或关卡装置时这一步 MAA 可能拖错卡（MAA 协议的限制）"
        else:
            what = f"这一步 MAA 可能拖错卡（MAA 协议的限制）：部署的是{KIND_NAMES[UnitKind(unit_kinds[index])]} {name}"
        hints.append(
            {
                "id": f"h{len(hints) + 1}",
                "pointer": f"/actions/{index}",
                "message": (
                    f"{what}，{seen}。"
                    "MAA 按名字找卡，召唤物和关卡装置的部署不能写职业 role，同名的卡里先找到哪张就拖哪张。"
                ),
            }
        )
    return hints
