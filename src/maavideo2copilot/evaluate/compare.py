"""比较一份草稿和人写作业。规则见 docs/evaluation.md 的“比较规则”。

比较部署、技能、撤退、子弹时间、设置单位坐标和技能用法，其他动作只计数量。部署按部署顺序一一对应：数量相同时逐位
对应；草稿多出的部署能用删除候选去掉时，用名字和类别判断剩下的部署是否与人写作业一致，留下的名字序列相同的几种删法里
再按格子挑一种；其他情况按名字和类别找对应得最多的一种，漏掉和多出的部署单独计分。技能、撤退和设置单位坐标按目标单位
各自按顺序对应，子弹时间按写在哪个动作前对应，技能用法按干员比较释放效果。部署的可以是干员，也可以是召唤物或关卡装置，
判断规则见 reference_deploys。标签更正写了 null 的字段参照无法核对，不比较，哪些字段可以标见 _check_marks。
"""

from bisect import bisect
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import islice, product
from typing import Any

from maavideo2copilot.draft.format import ACTION, CATEGORY, DELETE, FIELD, REVIEW
from maavideo2copilot.draft.protocol import (
    CopilotProtocol,
    action_type,
    check_human_copilot,
    is_int,
    is_location,
    role_profession,
)
from maavideo2copilot.draft.usage import EVERY, JUDGE, release_effect, same_release
from maavideo2copilot.observation import SkillTrigger, UnitKind

DEPLOY = "Deploy"
SKILL = "Skill"
RETREAT = "Retreat"
BULLET_TIME = "BulletTime"
SKILL_USAGE = "SkillUsage"
SET_UNIT_LOCATION = "SetUnitLocation"
# 写目标单位、参与比较的动作类型（部署另外对应）。其他类型（二倍速、摆完挂机、移动镜头、打印等）只计数量。
TARGETED = (SKILL, RETREAT, BULLET_TIME, SKILL_USAGE, SET_UNIT_LOCATION)
NO_DIRECTION = "None"  # 协议里“无”朝向的英文写法

# 比较的字段：部署的干员、几技能、格子、朝向、部署顺序，以及技能动作、撤退、子弹时间、设置单位坐标、技能用法和难度。
FIELDS = (
    "operator",
    "skill",
    "location",
    "direction",
    "order",
    "skill_action",
    "retreat",
    "bullet_time",
    "set_unit_location",
    "skill_usage",
    "difficulty",
)
DEPLOY_FIELDS = FIELDS[:5]

# 每个字段的四类结果。
CORRECT = "correct"  # 正确
PENDING_HIT = "pending_hit"  # 待确认且候选中有正确值
PENDING_MISS = "pending_miss"  # 待确认但候选中没有正确值
SILENT_ERROR = "silent_error"  # 静默错误：没有列为待确认项，而且是错的
CATEGORIES = (CORRECT, PENDING_HIT, PENDING_MISS, SILENT_ERROR)
# 技能用法的另一种结果，不属于四类：一边是好了就用、另一边合计放 N 次，视频里也正好放了 N 次、没有好了却放着不用，只能证明
# 本局表现相同，判断不了配置是否等效（ADR-0004）。单独计数，不算正确，也不算静默错误。
UNDETERMINED = "undetermined"
# 部署顺序的结果按成因拆成三份：漏掉的部署、多出的部署（包括问要不要删除的），以及数量对得上时的先后。三份加起来就是部署顺序
# 字段的计数，所以不计入字段总计和静默错误合计。
MISSING, EXTRA, REORDERED = ORDER_PARTS = ("missing", "extra", "reordered")
# 逐位对照里不参加比较的字段：召唤物和关卡装置以及没有技能的干员的几技能，工具有“没有朝向选择界面”证据的部署的朝向，
# 朝向不影响执行（analyze.identity.facing_irrelevant）、工具没有问朝向的干员的朝向，以及参照无法核对（标签更正写了 null）的字段。
NOT_COMPARED = "not_compared"
# 一边单独写的技能动作，与另一边的技能用法释放效果相同，归入技能用法比较，不单独计分。
NORMALIZED = "normalized"
# 标签更正可以写 null、表示参照无法核对的字段。
UNVERIFIABLE_FIELDS = (
    "operator",
    "skill",
    "location",
    "direction",
    "skill_action",
    "retreat",
    "bullet_time",
    "skill_usage",
    "difficulty",
)
DIFFICULTY = "/difficulty"
SYMMETRIC_NOTE = "攻击范围在四个方向旋转下完全相同、技能和天赋也和朝向无关，朝向不影响执行，工具没有问朝向，不比较"

# 时机条件：写了其中任何一个（取值不是“直接执行”的默认值）的动作是择时写法，否则是即时写法。
_TIMING_DEFAULTS = {"kills": 0, "costs": 0, "cost_changes": 0, "cooling": -1, "elapsed_time": 0, "pre_delay": 0}


class InvalidReference(Exception):
    """人写作业的写法不能用来比较；消息是给用户看的原因。"""


@dataclass(frozen=True)
class _RefDeploy:
    action: int  # 在人写作业 actions 里的下标
    operator: str | None  # 部署名：干员、召唤物或关卡装置的名字；None：参照无法核对
    is_operator: bool  # 部署名参照无法核对时类别也不知道，记为 False
    skill: int | None  # 召唤物和关卡装置没有几技能（None）；没有技能的干员是 0；干员的 None：参照无法核对
    location: list[int] | None  # None：参照无法核对
    direction: str | None  # 协议里的英文写法；召唤物和关卡装置没写或写 null 时是 "None"；None：参照无法核对


def reference_deploys(
    copilot: Any,
    protocol: CopilotProtocol,
    units: Collection[str] = (),
    skill_less: Collection[str] = (),
    unverifiable: Collection[str] = (),
) -> list[_RefDeploy]:
    """人写作业里的部署动作，几技能取自干员的条目（operator_entries：干员表，以及经标签更正换上的干员组里的干员）。
    units 是这份作业里可以部署的召唤物和关卡装置的名字（draft.finalize.copilot_units）。部署的类别：role 写的是
    MAA 认识的职业名的是干员；没写 role 或写了别的值（例如 "Token"，MAA 当作没写）时，名字是召唤物或关卡装置的按召唤物
    或装置，否则名字有干员条目的是干员，没有的也按召唤物或装置。召唤物和关卡装置可以不写朝向或写 null（当作“无”）；
    干员必须写朝向。部署的名字仍是干员组的，不能比较。

    skill_less 是干员表里没有技能的干员（draft.finalize.skill_less_operators）：几技能写 0 或不写，记为 0。
    unverifiable 是标签更正写了 null 的位置（JSON Pointer）：部署的名字、格子、朝向，或者干员条目的几技能是 null 时，记为
    参照无法核对；其他部署照常要求写了这些字段。名字无法核对的部署不知道类别，要写朝向（没有朝向的写“无”）或把朝向也标上。"""
    if not isinstance(copilot, dict) or not isinstance(copilot.get("actions"), list):
        raise InvalidReference("不是作业：没有动作列表 actions")
    opers = operator_entries(copilot)
    groups = _group_names(copilot)
    ambiguous = _ambiguous_members(copilot)
    blind_skills = _marked_operators(copilot, unverifiable, "skill")
    deploys = []
    for i, action in enumerate(copilot["actions"]):
        where = f"/actions/{i}"
        if not isinstance(action, dict):
            raise InvalidReference(f"{where} 不是 JSON 对象")
        kind = action_type(action, protocol)
        if kind is None:
            raise InvalidReference(f"{where} 的动作类型不认识：{action.get('type')!r}")
        if kind != DEPLOY:
            continue
        name = action.get("name")
        if isinstance(name, str) and name in groups:
            raise InvalidReference(f"{where} 部署的是干员组 {name}；用标签更正把名字换成组里实际部署的干员后才能比较")
        unnamed = name is None and f"{where}/name" in unverifiable
        if not unnamed and (not isinstance(name, str) or not name.strip()):
            raise InvalidReference(f"{where} 没有写部署的名字 name：{name!r}")
        if name in ambiguous:
            raise InvalidReference(
                f"{where} 部署的 {name} 不在干员表 opers 里，又出现在几个干员组里、几技能或技能用法不同，"
                "定不下用哪一条；用标签更正把实际上场的那一条写进干员表，或者把干员组里的条目更正一致"
            )
        oper = opers.get(name)
        is_operator = not unnamed and (
            role_profession(action.get("role")) is not None or (name not in units and oper is not None)
        )
        skill = None
        if is_operator:
            if oper is None:
                raise InvalidReference(
                    f"{where} 写了职业 role，部署的是干员，但干员 {name!r} 不在干员表 opers 和干员组里"
                )
            skill = oper.get("skill")
            if name in skill_less:
                if not (skill is None or is_int(skill) and skill == 0):
                    raise InvalidReference(f"干员表里 {name} 没有技能，几技能 skill 只能写 0 或不写：{skill!r}")
                skill = 0
            elif not (skill is None and name in blind_skills or is_int(skill) and 1 <= skill <= 3):
                raise InvalidReference(f"干员表里 {name} 的几技能 skill 不是 1–3：{skill!r}")
        location = action.get("location")
        if not (location is None and f"{where}/location" in unverifiable or is_location(location)):
            raise InvalidReference(f"{where} 的格子 location 不是两个整数：{location!r}")
        direction = action.get("direction")
        if direction is None and f"{where}/direction" in unverifiable:
            pass
        elif direction is None:
            if is_operator:
                raise InvalidReference(f"{where} 部署的是干员 {name}，没有写朝向 direction")
            if unnamed:
                raise InvalidReference(
                    f'{where} 的名字参照无法核对，不知道有没有朝向，要写朝向 direction（没有朝向的写 "None"），'
                    "或者把朝向也标为参照无法核对"
                )
            direction = NO_DIRECTION  # 召唤物和关卡装置的部署常常不写朝向，按“无”比较
        elif not isinstance(direction, str) or direction not in protocol.directions:
            raise InvalidReference(f"{where} 的朝向 direction 不认识：{direction!r}")
        else:
            direction = protocol.directions[direction]
        deploys.append(_RefDeploy(i, name, is_operator, skill, location, direction))
    return deploys


def operator_entries(copilot: Any) -> dict[str, dict[str, Any]]:
    """人写作业里各干员的条目：先取干员表 opers，干员表里没有的再取干员组 groups 里的。动作里的干员组经标签更正换成组里
    实际上场的干员以后，这名干员的几技能和技能用法取自组里的条目。干员表里没有、在几个干员组里设置又不同的干员
    （_ambiguous_members）部署时不能比较，所以这里取哪一组的条目不影响结果。"""
    entries: dict[str, dict[str, Any]] = {}
    for oper in _members(copilot):
        entries.setdefault(oper["name"], oper)
    return entries


def _members(copilot: Any) -> list[dict[str, Any]]:
    """干员表的条目，加上各干员组里的条目（按作业里的先后）。"""
    return [oper for _, oper in _located_members(copilot)]


def _located_members(copilot: Any) -> list[tuple[str, dict[str, Any]]]:
    """_members 的条目和它们的位置（JSON Pointer）。"""
    lists: list[tuple[str, Any]] = []
    if isinstance(copilot, dict):
        lists.append(("/opers", copilot.get("opers")))
        for g, group in enumerate(copilot.get("groups") or []):
            if isinstance(group, dict):
                lists.append((f"/groups/{g}/opers", group.get("opers")))
    return [
        (f"{where}/{i}", oper)
        for where, opers in lists
        if isinstance(opers, list)
        for i, oper in enumerate(opers)
        if isinstance(oper, dict) and isinstance(oper.get("name"), str)
    ]


def _marked_operators(copilot: Any, unverifiable: Collection[str], key: str) -> set[str]:
    """条目里的 key（几技能或技能用法）标为参照无法核对的干员。"""
    return {oper["name"] for where, oper in _located_members(copilot) if f"{where}/{key}" in unverifiable}


def _ambiguous_members(copilot: Any) -> set[str]:
    """干员表里没有、出现在几个干员组里而几技能、技能用法或使用次数不同的干员：评估不知道实际上场的是哪一条。"""
    opers = copilot.get("opers") if isinstance(copilot, dict) else None
    listed = {o.get("name") for o in opers or [] if isinstance(o, dict)}
    settings: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
    for oper in _members(copilot):
        if oper["name"] not in listed:
            settings[oper["name"]].add(tuple(repr(oper.get(k)) for k in ("skill", "skill_usage", "skill_times")))
    return {name for name, seen in settings.items() if len(seen) > 1}


def _group_names(copilot: dict[str, Any]) -> set[Any]:
    return {g.get("name") for g in copilot.get("groups") or [] if isinstance(g, dict)}


def _check_usage(where: str, item: dict[str, Any], required: bool) -> None:
    usage, times = item.get("skill_usage"), item.get("skill_times")
    if not (usage is None and not required or is_int(usage) and 0 <= usage <= 3):
        raise InvalidReference(f"{where} 的技能用法 skill_usage 不是 0–3：{usage!r}")
    if not (times is None or is_int(times) and times >= 1):
        raise InvalidReference(f"{where} 的技能使用次数 skill_times 不是正整数：{times!r}")


def check_reference(
    copilot: Any,
    protocol: CopilotProtocol,
    units: Collection[str] = (),
    skill_less: Collection[str] = (),
    unverifiable: Collection[str] = (),
) -> list[_RefDeploy]:
    """检查人写作业能不能用来比较，返回其中的部署动作（见 reference_deploys）；不能比较时抛 InvalidReference。先按
    作业协议检查结构（check_structure），再做比较用的语义检查。"""
    check_structure(copilot, protocol, unverifiable)
    deploys = reference_deploys(copilot, protocol, units, skill_less, unverifiable)
    _check_targeted(copilot, protocol, unverifiable)
    _check_marks(copilot, protocol, deploys, units, skill_less, unverifiable)
    return deploys


# 各类动作里可以标为参照无法核对的字段。
_MARKABLE = {
    DEPLOY: ("name", "location", "direction"),
    SKILL: ("name", "location"),
    RETREAT: ("name", "location"),
    BULLET_TIME: ("name", "location"),
    SKILL_USAGE: ("skill_usage",),
}


def _check_marks(
    copilot: dict[str, Any],
    protocol: CopilotProtocol,
    deploys: list[_RefDeploy],
    units: Collection[str],
    skill_less: Collection[str],
    unverifiable: Collection[str],
) -> None:
    """标签更正写了 null 的位置要是可以标为参照无法核对的字段：难度，_MARKABLE 里的动作字段，以及干员条目的几技能和技能
    用法。条目要是评估采用的那一条（opers 里有这名干员时是其中第一条，否则各干员组里的都算），干员要部署过而且有技能；技能
    用法动作写的目标是干员时，也要部署过而且有技能。否则标注不起作用，按清单写错处理。"""
    allowed = {DIFFICULTY}
    entries = operator_entries(copilot)
    deployed = {d.operator for d in deploys if d.is_operator} - set(skill_less)
    for i, action in enumerate(copilot["actions"]):
        kind = action_type(action, protocol)
        if kind == SKILL_USAGE:
            name, location = action.get("name"), action.get("location")
            is_operator = role_profession(action.get("role")) is not None or (name not in units and name in entries)
            if is_location(location):
                # 写了格子时以格子为准：前面最近一次部署在这一格上的单位；没有部署过的是预先摆在地图上的单位
                there = [d for d in deploys if d.action < i and d.location == location]
                name, is_operator = (there[-1].operator, there[-1].is_operator) if there else (None, False)
            if is_operator and name not in deployed:
                continue
        allowed |= {f"/actions/{i}/{key}" for key in _MARKABLE.get(kind, ())}
    names = {oper["name"] for oper in copilot.get("opers") or []}
    for where, oper in _located_members(copilot):
        name = oper["name"]
        if name in deployed and (oper is entries[name] or name not in names):
            allowed |= {f"{where}/skill", f"{where}/skill_usage"}
    wrong = sorted(set(unverifiable) - allowed)
    if wrong:
        raise InvalidReference(
            f"标签更正把 {'、'.join(wrong)} 写成了 null，但这里不能标为参照无法核对。可以标的是：难度，部署的名字、格子和"
            "朝向，技能、撤退和子弹时间动作的名字和格子，技能用法动作的技能用法，以及部署过的干员所用条目的几技能和技能用法"
        )


def check_structure(copilot: Any, protocol: CopilotProtocol, unverifiable: Collection[str] = ()) -> None:
    """人写作业的结构和字段类型不符合作业协议时抛 InvalidReference，列出动作下标和字段（draft.protocol 的
    check_human_copilot）。要在按干员表、动作取召唤物名之类的信息之前做。标为参照无法核对（unverifiable）的必填字段不算
    缺少。"""
    issues = check_human_copilot(_filled(copilot, protocol, unverifiable), protocol)
    if issues:
        more = f"（另有 {len(issues) - 3} 处）" if len(issues) > 3 else ""
        raise InvalidReference("不符合作业协议：" + "；".join(issues[:3]) + more)


def _filled(copilot: Any, protocol: CopilotProtocol, unverifiable: Collection[str]) -> Any:
    """给标为参照无法核对、因此空着的必填字段填上占位值的副本，只用来检查结构。"""
    actions = copilot.get("actions") if isinstance(copilot, dict) else None
    if not unverifiable or not isinstance(actions, list):
        return copilot
    filled = []
    for i, action in enumerate(actions):
        kind = action_type(action, protocol) if isinstance(action, dict) else None
        if kind == SKILL_USAGE and action.get("skill_usage") is None and f"/actions/{i}/skill_usage" in unverifiable:
            action = {**action, "skill_usage": 0}
        elif kind in (SKILL, RETREAT, BULLET_TIME) and _blind_target(action, f"/actions/{i}", unverifiable) == 2:
            action = {**action, "name": "?"}
        filled.append(action)
    return {**copilot, "actions": filled}


def _blind_target(action: dict[str, Any], where: str, unverifiable: Collection[str]) -> int:
    """技能、撤退或子弹时间动作的目标是不是参照无法核对：0 不是；1 是，但名字和格子里还写着一项；2 是，两项都没有。"""
    if f"{where}/name" not in unverifiable and f"{where}/location" not in unverifiable:
        return 0
    return 2 if action.get("name") is None and action.get("location") is None else 1


def _check_targeted(copilot: dict[str, Any], protocol: CopilotProtocol, unverifiable: Collection[str]) -> None:
    """技能、撤退、子弹时间和技能用法动作要写目标（name 或 location），目标不能是干员组；技能用法动作和干员条目的
    技能用法要在协议的取值范围内。标为参照无法核对的可以空着。"""
    groups = _group_names(copilot)
    for name, oper in operator_entries(copilot).items():
        _check_usage(f"干员 {name} 的条目", oper, required=False)
    for i, action in enumerate(copilot["actions"]):
        kind = action_type(action, protocol)
        if kind not in TARGETED:
            continue
        where = f"/actions/{i}"
        name, location = action.get("name"), action.get("location")
        if isinstance(name, str) and name in groups:
            raise InvalidReference(f"{where} 的目标是干员组 {name}；用标签更正把名字换成组里实际上场的干员后才能比较")
        if not (name is None or isinstance(name, str) and name.strip()):
            raise InvalidReference(f"{where} 的名字 name 不是非空字符串：{name!r}")
        if not (location is None or is_location(location)):
            raise InvalidReference(f"{where} 的格子 location 不是两个整数：{location!r}")
        if name is None and location is None and not _blind_target(action, where, unverifiable):
            raise InvalidReference(f"{where} 的 {kind} 动作没有写目标：name 和 location 都没有")
        if kind == SKILL_USAGE:
            _check_usage(where, action, required=f"{where}/skill_usage" not in unverifiable)


@dataclass(frozen=True)
class _Field:
    value: Any  # 草稿里填的值，即把握最高的候选
    pending: dict[str, Any] | None  # 指向这个字段的字段型待确认项

    def options(self) -> list[Any]:
        """填的值，加上待确认项的全部候选。"""
        extra = [c["value"] for c in self.pending["candidates"]] if self.pending else []
        return [self.value, *extra]


@dataclass(frozen=True)
class _ToolDeploy:
    action: int  # 在草稿 copilot.actions 里的原始下标
    operator: _Field
    kind: _Field  # 单位类别（UnitKind 的取值）；pending 是类别型待确认项
    skill: _Field | None  # None：干员表里没有这个名字的条目
    location: _Field
    direction: _Field
    deletable: bool  # 有操作型待确认项，候选里有删除

    @property
    def name_unknown(self) -> bool:
        """名字列为待确认项、而且没有候选：名字没有读出来，草稿里的类别也只是默认值，不是判定。"""
        return self.operator.pending is not None and not self.operator.pending["candidates"]

    @property
    def name(self) -> Any:
        """比较部署顺序用的名字：最高候选；名字没有读出来时是 None。"""
        return None if self.name_unknown else self.operator.value

    def consistent(self, ref: _RefDeploy) -> bool:
        """名字和类别的最高候选或待确认候选里，包含人写作业的值；不看格子。名字没有读出来的部署和任何单位都对得上，人写作业的
        名字参照无法核对时，和草稿的任何部署都对得上。"""
        if self.name_unknown or ref.operator is None:
            return True
        return ref.operator in self.operator.options() and any(
            (kind == UnitKind.OPERATOR) == ref.is_operator for kind in self.kind.options()
        )

    def no_direction_ui(self, protocol: CopilotProtocol) -> bool:
        """工具有“没有朝向选择界面”的画面证据：召唤物或关卡装置的部署，朝向直接写了“无”、没有待确认项。"""
        return (
            self.kind.pending is None
            and self.kind.value != UnitKind.OPERATOR
            and self.direction.pending is None
            and protocol.directions.get(self.direction.value) == NO_DIRECTION
        )


def _deletable(draft: dict[str, Any]) -> set[str]:
    """带删除候选的操作型待确认项指向的动作（/actions/N）。"""
    return {
        p["pointer"]
        for p in draft["pending"]
        if p["kind"] == ACTION and any(c["value"] == DELETE for c in p["candidates"])
    }


def _tool_deploys(draft: dict[str, Any], protocol: CopilotProtocol) -> list[_ToolDeploy]:
    copilot = draft["copilot"]
    fields = {p["pointer"]: p for p in draft["pending"] if p["kind"] == FIELD}
    categories = {p["pointer"]: p for p in draft["pending"] if p["kind"] == CATEGORY}
    deletable = _deletable(draft)
    kinds = draft.get("unit_kinds") or []
    oper_index: dict[Any, int] = {}
    for j, oper in enumerate(copilot["opers"]):
        oper_index.setdefault(oper.get("name"), j)

    def field(pointer: str, value: Any) -> _Field:
        return _Field(value, fields.get(pointer))

    deploys = []
    for i, action in enumerate(copilot["actions"]):
        if action_type(action, protocol) != DEPLOY:
            continue
        where = f"/actions/{i}"
        name = action.get("name")
        j = oper_index.get(name)
        skill = None if j is None else field(f"/opers/{j}/skill", copilot["opers"][j].get("skill"))
        kind = kinds[i] if i < len(kinds) and kinds[i] else UnitKind.OPERATOR
        deploys.append(
            _ToolDeploy(
                action=i,
                operator=field(f"{where}/name", name),
                kind=_Field(kind, categories.get(where)),
                skill=skill,
                location=field(f"{where}/location", action.get("location")),
                direction=field(f"{where}/direction", action.get("direction")),
                deletable=where in deletable,
            )
        )
    return deploys


def _judge(field: _Field, truth: Any, normalize=lambda v: v) -> str:
    if field.pending is not None:
        hit = any(normalize(c["value"]) == truth for c in field.pending["candidates"])
        return PENDING_HIT if hit else PENDING_MISS
    return CORRECT if normalize(field.value) == truth else SILENT_ERROR


def _worst(*results: str) -> str:
    """几部分合成一个字段时取最差的结果：静默错误 > 待确认无正确值 > 待确认有正确值 > 正确。"""
    order = (SILENT_ERROR, PENDING_MISS, PENDING_HIT, CORRECT)
    return min(results, key=order.index)


def _misordered(known: list[Any], truths: list[Any]) -> bool:
    """读出来的名字（按先后）都在人写作业里，却不能按同样的先后在人写作业里依次找到：有两个名字的先后颠倒了。
    人写作业里参照无法核对的名字（None）可以是任何一个名字。"""
    blind = truths.count(None)
    if (Counter(known) - Counter(truths)).total() > blind:
        return False
    rest = iter(truths)
    return not all(any(truth is None or truth == name for truth in rest) for name in known)


def _deletions(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> tuple[int, bool, list[int]]:
    """从带删除候选的部署里删掉一部分，使剩下的部署逐位与人写作业一致（_ToolDeploy.consistent）的删法。

    留下的名字序列相同的删法算一种；名字没有读出来的部署按它对上的人写作业名字计入名字序列。只有一种名字序列、
    但名字没读出来的部署在不同删法里对上的位置不同时，歧义只来自读不出的名字。对上的人写作业名字参照无法核对时，留下哪个
    名字都一样，不算不同的删法。
    返回（种数，最多数到 2；有多种时是否只因为名字没有读出来；要删除的部署在 tool 里的位置）。有删法时返回其中一种：
    优先留下名字读出来的部署，再优先格子也对得上的。
    """
    m = len(ref)
    # states[j]：已经对上人写作业前 j 个部署。名字序列 -> [读不出的名字记为 None 的序列, 得分, 删除的位置]。
    # 每个状态最多留两种名字序列、每种最多留两种 None 序列：只需要知道有没有多种，状态数是 len(tool) × len(ref) 的多项式。
    State = dict[tuple[Any, ...], list[Any]]
    states: list[State] = [{} for _ in range(m + 1)]
    states[0][()] = [[()], (0, 0), []]

    def put(
        state: State, names: tuple[Any, ...], raws: list[tuple[Any, ...]], score: tuple[int, int], deleted: list[int]
    ) -> None:
        entry = state.get(names)
        if entry is None:
            if len(state) < 2:
                state[names] = [raws[:2], score, deleted]
            return
        for raw in raws:
            if len(entry[0]) < 2 and raw not in entry[0]:
                entry[0].append(raw)
        if entry[1] < score:
            entry[1], entry[2] = score, deleted

    for i, t in enumerate(tool):
        after: list[State] = [{} for _ in range(m + 1)]
        for j, state in enumerate(states):
            for names, (raws, (known, placed), deleted) in state.items():
                if t.deletable:
                    put(after[j], names, raws, (known, placed), [*deleted, i])
                if j < m and t.consistent(ref[j]):
                    r = ref[j]
                    hit = r.location is None or r.location in t.location.options()
                    blind = r.operator is None
                    resolved = r.operator if t.name is None or blind else t.name
                    raw_name = "" if blind and t.name is not None else t.name
                    score = (known + (t.name is not None), placed + hit)
                    put(after[j + 1], (*names, resolved), [(*raw, raw_name) for raw in raws], score, deleted)
        states = after
    found = states[m]
    if not found:
        return 0, False, []
    if len(found) > 1:
        return 2, False, []
    ((raws, _, deleted),) = found.values()
    return min(2, len(raws)), len(raws) > 1, deleted


@dataclass(frozen=True)
class _DeployAlignment:
    results: list[tuple[str, str]]  # 部署顺序字段的结果（ORDER_PARTS 之一, 四类之一）；missing、extra 里的部署另外计分
    note: str
    pairs: list[tuple[int, int]] | None  # 对应上的部署（草稿里的序号，人写作业里的序号）；None 表示部署对应不上
    missing: list[int]  # 人写作业有、草稿里没有的部署（人写作业里的序号）
    extra: list[int]  # 草稿多出、人写作业没有的部署（草稿里的序号）


def _order(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> _DeployAlignment:
    """部署顺序字段的结果、说明，以及部署的对应。

    只按名字和类别比较，格子错误只算在“格子”里。名字没有读出来的部署和任何单位都对得上，但部署顺序因此最多算待确认。
    数量相同，或草稿多出的部署能用删除候选去掉时，逐位对应；否则见 _realign。名字参照无法核对的部署和草稿的任何部署都对得上；
    数量相同、写了名字的部署却因为漏掉了这样的部署而错位时，也用 _realign。
    """
    n, m = len(tool), len(ref)
    deletable = [t for t in tool if t.deletable]
    if not 0 <= n - m <= len(deletable):
        return _realign(tool, ref)
    positional = list(zip(range(n), range(m)))

    def unknown(kept: list[int]) -> str:
        missing = [str(tool[i].action) for i in kept if tool[i].name_unknown]
        return f"名字没有读出来的部署（动作下标 {'、'.join(missing)}）按和人写作业对得上处理" if missing else ""

    if n == m:
        # 读出来的名字都在人写作业里、先后却和人写作业不同：顺序错了。名字没读出来的部署不参加这项判断。
        known = [t.name for t in tool if t.name is not None]
        if _misordered(known, [r.operator for r in ref]):
            if any(r.operator is None for r in ref):
                shifted = _realign(tool, ref)
                if shifted.missing and all(ref[j].operator is None for j in shifted.missing):
                    return shifted
            return _DeployAlignment(
                [(REORDERED, SILENT_ERROR)], "读出来的名字都在人写作业里，但先后与人写作业不同", positional, [], []
            )
        if not deletable:
            results = [(REORDERED, PENDING_MISS) for t in tool if t.name_unknown]
            return _DeployAlignment(results or [(REORDERED, CORRECT)], unknown(list(range(n))), positional, [], [])
    ways, only_unknown, deleted = _deletions(tool, ref)
    if ways == 1 or only_unknown:
        actions = "、".join(str(tool[i].action) for i in deleted) or "无"
        kept = [i for i in range(n) if i not in deleted]
        if ways == 1:
            note = f"删除候选只有一种可行的删法，删除的动作下标：{actions}"
        else:
            note = (
                f"删除候选有多种可行的删法，只是因为有部署的名字没有读出来；按其中一种比较，删除的动作下标：{actions}"
            )
        # 每个带删除候选或名字没有读出来的部署计一次待确认：留下的部署名字没读出来、或删法只能按其中一种时，候选里没有正确值
        results = [
            (REORDERED, PENDING_MISS)
            if t.name_unknown and i not in deleted
            else (EXTRA, PENDING_HIT if ways == 1 else PENDING_MISS)
            for i, t in enumerate(tool)
            if t.deletable or (t.name_unknown and i not in deleted)
        ]
        return _DeployAlignment(
            results, "；".join(filter(None, (note, unknown(kept)))), list(zip(kept, range(m))), [], []
        )
    if ways == 0 and n != m:
        return _realign(tool, ref)
    reason = "找不到" if ways == 0 else "有多种"
    note = f"{reason}从带删除候选的部署里删掉 {n - m} 个、使剩下的部署与人写作业的名字逐位一致的删法"
    # 数量相同时不用删，仍按位置比较其他字段；数量不同、删法又有多种时，部署对应不上。
    if n == m:
        return _DeployAlignment([(REORDERED, SILENT_ERROR)], note, positional, [], [])
    return _DeployAlignment([(EXTRA, SILENT_ERROR)], note, None, [], [])


def _realign(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> _DeployAlignment:
    """部署逐位对不上、又不能只用删除候选补齐时，按名字和类别（_ToolDeploy.consistent）按先后找对应：对应上的最多，
    其次多出的部署里不带删除候选的最少，再其次两边名字都读得出来的、格子也对得上的最多。对应上的部署照常比较其他字段，
    名字没有读出来的在部署顺序上计“待确认但候选中没有正确值”；漏掉和多出的部署在 compare 里计分。"""
    n, m = len(tool), len(ref)

    def pair(i: int, j: int) -> tuple[int, ...] | None:
        t, r = tool[i], ref[j]
        if not t.consistent(r):
            return None
        named = t.name is not None and r.operator is not None
        return 1, 0, named, r.location is None or r.location in t.location.options()

    pairs = _align(n, m, pair, 4, lambda i: (0, -(not tool[i].deletable), 0, 0))
    matched_tool, matched_ref = {i for i, _ in pairs}, {j for _, j in pairs}
    missing = [j for j in range(m) if j not in matched_ref]
    extra = [i for i in range(n) if i not in matched_tool]
    head = "部署数量对不上" if n != m else "部署错位"
    note = f"{head}：工具 {n} 个，人写作业 {m} 个；按名字和类别按先后对应上 {len(pairs)} 个"
    if missing:
        note += "，人写作业有、草稿里没有的动作下标 " + "、".join(str(ref[j].action) for j in missing)
    if extra:
        note += "，草稿多出的动作下标 " + "、".join(str(tool[i].action) for i in extra)
    unread = [str(tool[i].action) for i, _ in pairs if tool[i].name_unknown]
    if unread:
        note += f"；名字没有读出来的部署（动作下标 {'、'.join(unread)}）按和人写作业对得上处理"
    return _DeployAlignment([(REORDERED, PENDING_MISS)] * len(unread), note, pairs, missing, extra)


def _align(
    n: int,
    m: int,
    pair: Callable[[int, int], tuple[int, ...] | None],
    width: int,
    skip_tool: Callable[[int], tuple[int, ...]] | None = None,
) -> list[tuple[int, int]]:
    """按先后对应两串动作（草稿 n 个，人写作业 m 个）：pair(i, j) 是这两个动作对应时的得分，不能对应时是 None；
    跳过草稿第 i 个动作的得分是 skip_tool(i)（默认全 0），跳过人写作业的动作不得分。得分是 width 项、逐项相加、
    按字典序比较的元组，返回总分最高的对应 [(i, j), …]；同分时优先对应，其次跳过草稿的动作。"""
    zero = (0,) * width
    best = [[zero] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]  # 1 对应，2 跳过草稿的动作，3 跳过人写作业的动作

    def add(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(x + y for x, y in zip(a, b, strict=True))

    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            options: list[tuple[tuple[int, ...], int]] = []
            if i < n and j < m and (score := pair(i, j)) is not None:
                options.append((add(score, best[i + 1][j + 1]), 1))
            if i < n:
                options.append((add(skip_tool(i) if skip_tool else zero, best[i + 1][j]), 2))
            if j < m:
                options.append((best[i][j + 1], 3))
            if options:
                best[i][j], move[i][j] = max(options, key=lambda option: option[0])
    pairs = []
    i = j = 0
    while i < n or j < m:
        step = move[i][j]
        if step == 1:
            pairs.append((i, j))
        i, j = i + (step != 3), j + (step != 2)
    return pairs


def compare(
    draft: dict[str, Any],
    reference: dict[str, Any],
    protocol: CopilotProtocol,
    units: Collection[str] = (),
    skill_less: Collection[str] = (),
    unverifiable: Collection[str] = (),
    symmetric: Collection[str] = (),
    self_triggered: Mapping[str, Collection[int]] | None = None,
    stops: Collection[int] = (),
    releases: Mapping[str, tuple[int | None, bool | None]] | None = None,
    difficulty: int | None = None,
) -> dict[str, Any]:
    """返回 JSON 结构的比较结果：各字段四类计数，部署的逐位对照，其他动作的对照和技能用法的对照。
    units、skill_less、unverifiable 见 reference_deploys；symmetric 是人写作业里朝向不影响执行的干员
    （analyze.identity.symmetric_operators）；self_triggered 是干员名到它的自动触发和被动技能（几技能）的映射
    （evaluate.manifest.self_triggered_skills），见 _usages；stops 是人写作业里表示提前结束技能的技能动作的下标（清单的
    skill_stops 标注），草稿一边取草稿的 skill_stops；releases 是干员名到（视频里放了几次技能，有没有好了却放着不用）的
    标注（清单的 skill_releases），看不清的一项是 None，见 _same_battle；difficulty 是清单标的难度（1 普通，2 突袭），没标或
    参照无法核对时是 None，不比较。
    人写作业不能用来比较时抛 InvalidReference（见 check_reference）。"""
    ref = check_reference(reference, protocol, units, skill_less, unverifiable)
    tool = _tool_deploys(draft, protocol)
    counts = {f: dict.fromkeys(CATEGORIES, 0) for f in FIELDS}
    breakdown = {part: dict.fromkeys(CATEGORIES, 0) for part in ORDER_PARTS}
    alignment = _order(tool, ref)
    for part, category in alignment.results:
        counts["order"][category] += 1
        breakdown[part][category] += 1
    asked = next((p for p in draft["pending"] if p["kind"] == FIELD and p["pointer"] == DIFFICULTY), None)
    level = _Field(draft["copilot"].get("difficulty"), asked)
    played = NOT_COMPARED if difficulty is None else _judge(level, difficulty)
    if played != NOT_COMPARED:
        counts["difficulty"][played] += 1

    def direction(value: Any) -> Any:
        return protocol.directions.get(value, value) if isinstance(value, str) else value

    def is_operator(value: Any) -> bool:
        return value == UnitKind.OPERATOR

    positions = []
    no_direction_ui = 0
    direction_symmetric = 0
    for i, j in alignment.pairs or ():
        t, r = tool[i], ref[j]
        # 干员一项同时比较名字和类别（干员，还是召唤物或关卡装置）。名字没有读出来时，类别只是默认值，只看名字的结果。
        # 人写作业的名字参照无法核对时，名字、类别和跟着名字走的几技能都不比较。
        named = NOT_COMPARED if r.operator is None else _judge(t.operator, r.operator)
        if named == NOT_COMPARED or t.name_unknown:
            operator = named
        else:
            operator = _worst(named, _judge(t.kind, r.is_operator, is_operator))
        if not r.is_operator:
            skill = NOT_COMPARED  # 召唤物和关卡装置没有几技能
        elif not r.skill:
            skill = NOT_COMPARED  # 没有技能的干员（0），或者参照无法核对（None）
        elif t.name_unknown:
            # 名字没有读出来：几技能由用户定稿时在干员表里补上，工具没有写下值，算待确认、候选里没有正确值。
            skill = PENDING_MISS
        elif t.skill is None:
            # 草稿的干员表里没有这个名字（认成了召唤物、关卡装置）时，也就没有几技能的值和待确认项。
            skill = SILENT_ERROR
        else:
            skill = _judge(t.skill, r.skill)
        # 人写作业的名字参照无法核对时，只能按草稿写的干员看朝向有没有影响
        symmetric_here = (
            t.operator.value in symmetric
            and (r.operator is None or r.is_operator and t.operator.value == r.operator)
            and t.kind.value == UnitKind.OPERATOR
            and t.direction.pending is None
        )
        if r.direction is None:
            facing = NOT_COMPARED  # 参照无法核对，单列数量
        elif t.no_direction_ui(protocol):
            facing = NOT_COMPARED  # 工具有“没有朝向选择界面”的证据，朝向不比较，单列数量
            no_direction_ui += 1
        elif symmetric_here:
            facing = NOT_COMPARED  # 朝向不影响执行，工具按规则没有问，单列数量
            direction_symmetric += 1
        else:
            facing = _judge(t.direction, r.direction, direction)
        place = NOT_COMPARED if r.location is None else _judge(t.location, r.location)
        results = {
            "operator": (t.operator.value, r.operator, operator),
            "skill": (t.skill.value if t.skill else None, r.skill, skill),
            "location": (t.location.value, r.location, place),
            "direction": (t.direction.value, r.direction, facing),
        }
        entry: dict[str, Any] = {"tool_action": t.action, "reference_action": r.action}
        for name, (value, truth, category) in results.items():
            if category != NOT_COMPARED:
                counts[name][category] += 1
            entry[name] = {"tool": value, "reference": truth, "result": category}
        entry["operator"]["tool_kind"] = t.kind.value
        kind = UnitKind.OPERATOR.value if r.is_operator else "summon_or_device"
        entry["operator"]["reference_kind"] = None if r.operator is None else kind
        if facing == NOT_COMPARED and symmetric_here and r.direction is not None:
            entry["direction"]["note"] = SYMMETRIC_NOTE
        # 即时还是择时只记录，不计分。
        tool_timing = _timing(draft["copilot"]["actions"][t.action])
        entry["timing"] = {"tool": tool_timing, "reference": _timing(reference["actions"][r.action])}
        positions.append(entry)
    # 参照无法核对的字段：按人写作业里的标注计，部署对应不上时这些字段同样没有比较。动作和技能用法的在 _compare_actions 里数。
    blind = dict.fromkeys(UNVERIFIABLE_FIELDS, 0)
    blind["operator"] = sum(r.operator is None for r in ref)
    blind["skill"] = sum(r.is_operator and r.skill is None for r in ref)
    blind["location"] = sum(r.location is None for r in ref)
    blind["direction"] = sum(r.direction is None for r in ref)
    blind["difficulty"] = int(DIFFICULTY in unverifiable)
    return {
        "deploys": {"tool": len(tool), "reference": len(ref)},
        "compared": alignment.pairs is not None,
        "order_note": alignment.note,
        "fields": counts,
        "order_breakdown": breakdown,
        "difficulty": {"tool": level.value, "reference": difficulty, "result": played},
        "direction_not_compared": no_direction_ui,
        "direction_symmetric": direction_symmetric,
        "reference_unverifiable": blind,
        "positions": positions,
        **_best_history(
            lambda history, totals: _compare_actions(
                draft,
                reference,
                protocol,
                units,
                skill_less,
                self_triggered or {},
                tool,
                ref,
                alignment,
                totals,
                stops,
                releases or {},
                unverifiable,
                history,
            ),
            (counts, breakdown, blind),
        ),
    }


MISSING_NOTE = "人写作业有、草稿里没有"
EXTRA_NOTE = "草稿多出、人写作业没有"
REORDERED_NOTE = "与部署之间的先后和人写作业不同，只记录"
NORMALIZED_NOTE = "与另一边的技能用法释放效果相同，归入技能用法比较"
UNDETERMINED_NOTE = "和另一边的技能用法是同一批释放，归入技能用法的未定"
DELETION_NOTE = "给带删除候选的技能动作选“删除”以后"
BLIND_PAIR_NOTE = "人写作业的这个动作参照无法核对，草稿的这个动作算作它，不比较"
BLIND_MISSING_NOTE = "人写作业的这个动作参照无法核对，草稿里没有，不算漏掉"
BLIND_USAGE_NOTE = "这个单位的技能用法参照无法核对，说不准是不是技能用法里的释放，不比较"
CAPPED_NOTE = "目标说不准的动作太多，没有试完所有对应，这里可能多报"

# 待确认项的候选：(写下的值加上各候选, 候选；没有列为待确认项时是 None)
Options = Callable[[str, Any], tuple[list[Any], list[Any] | None]]


@dataclass(frozen=True)
class _Unit:
    """一次部署放上场的单位。"""

    name: Any  # 这一边写下的名字
    is_operator: bool
    # 两边共用的单位标识：对应上的部署是 ("pair", 人写作业里的部署序号)，否则 ("unit", 名字, 是否干员)
    key: tuple[Any, ...]
    # 按名字认出这个单位时，名字和类别要与它相同才算同一个单位：对应上的部署取人写作业的名字和类别
    label: tuple[Any, bool]
    # 草稿里部署格列为待确认项、又对应上了人写作业部署的单位：（人写作业的格子，这个格子在不在候选里）。按格子认目标时，
    # 用户把部署格改对以后它在哪一格（见 _fixed）。人写作业的格子参照无法核对时是 (None, False)：改对以后不在任何写下的
    # 格子上，正确值也不在候选里。其他单位是 None
    fix: tuple[tuple[Any, ...] | None, bool] | None = None


@dataclass(frozen=True)
class _Phase:
    """一次技能用法的设定（干员条目，或技能用法动作）：skill_usage 和 skill_times 可能的取值，列为待确认项时是候选。"""

    usages: list[Any]
    times: list[Any]
    pending: bool
    value: tuple[Any, Any]  # 写下的 skill_usage 和 skill_times


@dataclass(frozen=True)
class _Act:
    """技能、撤退、子弹时间或技能用法动作。目标是 _Unit.key，或者 ("tile", 列, 行)：这一格没有部署过单位，是预先摆在
    地图上的单位。"""

    index: int  # 在动作列表里的原始下标
    top: tuple[Any, ...] | None  # 按写下的值（草稿里是最高候选）认出的目标
    keys: frozenset[tuple[Any, ...]]  # 加上待确认项各候选认出的目标
    hits: frozenset[tuple[Any, ...]]  # 只按待确认项的候选认出的目标
    pending: bool  # 目标列为待确认项
    # 写下的值和各候选认出的单位的名字和类别（名字, 是否干员）；按格子认出的预先摆在地图上的单位没有名字
    names: frozenset[tuple[Any, bool]]
    tiles: frozenset[tuple[Any, ...]]  # 动作的格子字段写下的值和各候选
    place: tuple[Any, ...] | None  # 按写下的值认出的单位所在的格子（动作只写了名字时用）
    subject: tuple[Any, ...] | None  # 技能用法的对象：干员是 ("op", 名字)，其他单位同目标
    anchor: tuple[Any, ...] | None  # 前面最近一次部署的单位标识
    attach: tuple[str, int] | None  # 子弹时间：紧接着的部署、技能或撤退动作（类型，在这一类动作里的序号）
    deletable: bool  # 有操作型待确认项，候选里有删除
    usage: _Phase | None  # 技能用法动作的设定
    # 设置单位坐标动作改到的格子：写下的值，以及列为待确认项时的候选（没有列为待确认项时为 None）
    to: tuple[Any, ...] | None = None
    to_hits: frozenset[tuple[Any, ...]] | None = None
    # 按格子认出的目标是部署格列为待确认项的单位时，用户把部署格改对以后认出的目标，以及改对用的格子在不在候选里
    # （见 _fixed）；不依赖这样的待确认项时是 None
    fix: tuple[tuple[Any, ...], bool] | None = None
    # 人写作业的动作参照无法核对：技能、撤退、子弹时间见 _blind_target；技能用法动作标了技能用法时是 1
    blind: int = 0
    # keys 里当时可能在场的：在场上的单位，以及从来没有部署过、可能预先摆在地图上的
    present: frozenset[tuple[Any, ...]] = frozenset()
    # 参照无法核对的撤退可能撤了哪些单位（_walk），None 表示还可能是没有部署过的单位；整个是 None 时，写着的名字或格子上没有
    # 认得出的单位，只看写着的（_hits）
    left: frozenset[tuple[Any, ...] | None] | None = None


class _History:
    """人写作业里参照无法核对的撤退各撤了谁的一种说法。只在后面看得清的动作指的是谁要看它撤了谁时才分开说（_walk）：plan 是
    依次选的第几种，没有写到的选第一种；第一种是那时要认的单位还在场，guided 时先照草稿的样子，草稿那时已经撤下它就先选撤下。
    capped 是说法太多、没有试完。"""

    def __init__(self, plan: Collection[int] = (), guided: bool = False, capped: bool = False) -> None:
        self.plan, self.guided, self.capped = list(plan), guided, capped
        self.departures: dict[Any, int] = {}  # 草稿在第几个动作撤下了哪些单位
        self.sizes: list[int] = []  # 走一遍时依次有几种可选
        self.valid = True  # 看得清的动作都说得通
        self.work = 0  # 比较这一种说法走了多少步

    def choose(self, size: int, unit: tuple[Any, ...], index: int) -> int:
        """第 index 个动作要认的单位 unit：0 是还在场，其他是哪一次撤退撤下的。"""
        self.sizes.append(size)
        chosen = self.plan[len(self.sizes) - 1] if len(self.sizes) <= len(self.plan) else 0
        return (chosen + 1) % size if self.departures.get(unit, index) < index else chosen

    def following(self) -> list[int] | None:
        """走完以后，下一种说法；没有时返回 None。"""
        plan = [*self.plan, *[0] * (len(self.sizes) - len(self.plan))]
        while plan and plan[-1] + 1 == self.sizes[len(plan) - 1]:
            plan.pop()
        return [*plan[:-1], plan[-1] + 1] if plan else None


def _phase(options: Options, pointer: str, item: dict[str, Any]) -> _Phase:
    usages, usage_candidates = options(f"{pointer}/skill_usage", item.get("skill_usage"))
    times, times_candidates = options(f"{pointer}/skill_times", item.get("skill_times"))
    return _Phase(
        usages[:1] if usage_candidates is None else usage_candidates,
        times[:1] if times_candidates is None else times_candidates,
        usage_candidates is not None or times_candidates is not None,
        (usages[0], times[0]),
    )


def _resolve(
    field: list[list[Any]],
    units: Collection[str],
    operators: Collection[str],
    role: Any,
    name: Any,
    location: Any,
) -> tuple[tuple[Any, ...] | None, _Unit | None]:
    """动作的目标：写了格子时按格子（协议规定同时写了名字时以格子为准），是这一格上最近放上去、还在场上的单位，这一格
    没有部署过单位时是预先摆在地图上的单位；只写名字时，是场上第一个同名、同类别的单位，场上没有就按名字和类别。
    类别与部署相同（见 reference_deploys）：写了 MAA 认识的职业 role 的是干员；否则名字是召唤物或关卡装置的按召唤物
    或装置，名字有干员条目（operators）的是干员，其余按召唤物或装置。
    按名字认出的单位，名字和类别还要与它的 label 相同，才算这个单位（MAA 按名字和职业找单位）；不同时按名字和类别。"""
    if is_location(location):
        for unit, tile in reversed(field):
            if tile == location:
                return unit.key, unit
        return ("tile", *location), None
    if isinstance(name, str) and name.strip():
        is_operator = role_profession(role) is not None or (name not in units and name in operators)
        written = ("unit", name, is_operator)
        for unit, _ in field:
            if unit.name == name and unit.is_operator == is_operator:
                return (unit.key if unit.label == (name, is_operator) else written), unit
        return written, None
    return None, None


def _fixed(field: list[list[Any]], location: Any) -> tuple[tuple[Any, ...], bool] | None:
    """按格子认目标、这一格上最近放上去的单位的部署格列为待确认项时，用户把部署格改成人写作业的格子以后认出的目标：
    改到别的格子的单位（人写作业的格子参照无法核对时，也当作改到了别处）不在这一格上，往前找这一格上更早放上去的
    单位，都没有时是预先摆在地图上的单位。返回（目标，改对用的格子都在候选里）；最近放上去的单位不是这样的单位、
    或者改对以后仍在这一格时返回 None。"""
    if not is_location(location):
        return None
    hit, moved = True, False
    for unit, tile in reversed(field):
        if tile != location:
            continue
        if unit.fix is None or unit.fix[0] is not None and list(unit.fix[0]) == list(location):
            return (unit.key, hit) if moved else None
        hit, moved = hit and unit.fix[1], True
    return (("tile", *location), hit) if moved else None


def _walk(
    actions: list[Any],
    protocol: CopilotProtocol,
    units: Collection[str],
    operators: Collection[str],
    deploys: list[_Unit | None],
    options: Options,
    deletable: Collection[str],
    history: _History,
    unverifiable: Collection[str] = (),
) -> tuple[dict[str, list[_Act]], Counter[str]]:
    """按先后走一遍动作列表，记下场上有哪些单位、各在哪一格，认出技能、撤退、子弹时间、技能用法和设置单位坐标动作的目标
    （见 _resolve；设置单位坐标动作的 location 是改到的格子，目标只按名字认）；撤退的单位离开场上，设置单位坐标动作改单位
    所在的格子。其他类型的动作只计数量。deploys 是各次部署放上场的单位，None 表示部署对应选定删除的部署，不上场。
    参照无法核对（unverifiable）的撤退不知道撤了谁，先记下可能撤了哪些。后面看得清的动作认出其中一个时，它就还没有撤下；没有它
    也认得出别的单位（同名的，或者同一格上更早的）时，也可能是前面某一次撤退撤下了它，按 history 选一种。选了以后，后面看得清的
    动作只能指已经撤下的单位时，这种说法不成立。又部署了场上的干员时，才知道他已经离场。"""
    acts: dict[str, list[_Act]] = {kind: [] for kind in TARGETED}
    others: Counter[str] = Counter()
    field: list[list[Any]] = []  # 场上的单位：[单位, 格子]
    used: set[Any] = set()  # 部署过的单位的名字和类别，以及有过单位的格子
    placed = 0
    anchor = None  # 前面最近一次上场的部署的单位标识
    unsure: dict[int, list[list[Any]]] = {}  # 参照无法核对的撤退（在撤退里的序号）-> 可能撤下的单位（field 里的项）
    left: list[list[Any]] = []  # 按 history 已经撤下的单位

    def forget(entry: list[Any]) -> None:
        """这个单位不是还没有定下来的撤退撤的。"""
        for k, entries in unsure.items():
            unsure[k] = [e for e in entries if e is not entry]

    def settle(index: int, role: Any, name: Any, location: Any) -> None:
        """看得清的动作的目标可能已经撤下时，按 history 定下来。写着的一样、前面都没有子弹时间的几次撤退里，算可能撤下的单位最少的
        一次就行：另外几次撤下的可以是它能撤的任何一个。"""
        while (unit := _resolve(field, units, operators, role, name, location)[1]) is not None:
            entry = next(e for e in field if e[0] is unit)
            suspects: list[int] = []
            alike: dict[Any, list[set[int]]] = defaultdict(list)
            for k, entries in sorted(unsure.items(), key=lambda item: len(item[1])):
                possible = set(map(id, entries))
                if id(entry) in possible:
                    act = acts[RETREAT][k]
                    timed = any(b.attach == (RETREAT, k) for b in acts[BULLET_TIME])
                    others_alike = alike[k if timed else (act.blind, act.names, act.tiles)]
                    if not any(fewer <= possible for fewer in others_alike):
                        others_alike.append(possible)
                        suspects.append(k)
            rest = [e for e in field if e is not entry]
            if not suspects or _resolve(rest, units, operators, role, name, location)[1] is None:
                return
            chosen = history.choose(1 + len(suspects), unit.key, index)
            if not chosen:
                return
            k = suspects[chosen - 1]
            del unsure[k]
            forget(entry)
            field[:] = rest
            left.append(entry)
            acts[RETREAT][k] = replace(acts[RETREAT][k], left=frozenset({unit.key}))

    for i, action in enumerate(actions):
        kind = action_type(action, protocol)
        if kind == DEPLOY:
            unit = deploys[placed]
            if unit is not None:
                if unit.is_operator and any(act.left is not None for act in acts[RETREAT]):
                    field[:] = [e for e in field if not (e[0].is_operator and e[0].name == unit.name)]
                field.append([unit, action.get("location")])
                used |= {(unit.name, unit.is_operator), tuple(action.get("location") or ())}
                anchor = unit.key
            placed += 1
            continue
        if kind not in TARGETED:
            others[str(kind)] += 1
            continue
        moving = kind == SET_UNIT_LOCATION
        where = f"/actions/{i}"
        role = action.get("role")
        names, name_candidates = options(f"{where}/name", action.get("name"))
        locations, location_candidates = options(f"{where}/location", action.get("location"))
        targets = [None] if moving else locations
        if kind == SKILL_USAGE:
            blind = int(f"{where}/skill_usage" in unverifiable)
        else:
            blind = _blind_target(action, where, unverifiable)

        def resolve(name: Any, location: Any) -> tuple[tuple[Any, ...] | None, _Unit | None]:
            return _resolve(field, units, operators, role, name, location)  # noqa: B023

        clear = kind == SKILL_USAGE or not blind
        if clear or is_location(targets[0]):
            settle(i, role, names[0], targets[0])
        top, unit = resolve(names[0], targets[0])
        entry = next((e for e in field if e[0] is unit), None)
        if clear and entry is not None:
            forget(entry)
        elif clear and any(top[1:] in ((e[0].name, e[0].is_operator), tuple(e[1] or ())) for e in left):
            history.valid = False
        resolved = [resolve(n, loc) for n in names for loc in targets]
        keys = {key for key, _ in resolved}
        present = {key for key, found in resolved if key and (found is not None or key[1:] not in used)}
        # 部署格列为待确认项的单位：按用户改对部署格以后认出的目标也算可能的目标（见 _fixed）
        fixes = {} if moving else {tuple(loc): f for loc in locations if (f := _fixed(field, loc)) is not None}
        keys |= {key for key, _ in fixes.values()}
        present |= {key for key, _ in fixes.values()}
        fix = fixes.get(tuple(locations[0])) if not moving and is_location(locations[0]) else None
        pending = name_candidates is not None or (location_candidates is not None and not moving)
        hits = set()
        if pending:
            hit_names = names[:1] if name_candidates is None else name_candidates
            hit_locations = targets[:1] if location_candidates is None or moving else location_candidates
            hits = {resolve(n, loc)[0] for n in hit_names for loc in hit_locations}
            hits |= {f[0] for loc in hit_locations if is_location(loc) and (f := fixes.get(tuple(loc))) and f[1]}
        labels = {_label(*found) for found in resolved}
        tiles = {tuple(loc) for loc in locations if is_location(loc)}
        place = next((tuple(tile) for entry, tile in field if entry is unit and is_location(tile)), None)
        if unit is not None:
            subject = ("op", unit.name) if unit.is_operator else unit.key
        elif top is not None and top[0] == "unit" and top[2]:
            subject = ("op", top[1])
        else:
            subject = top
        attach = None
        if kind == BULLET_TIME and i + 1 < len(actions):
            following = action_type(actions[i + 1], protocol)
            if following == DEPLOY:
                attach = (DEPLOY, placed)
            elif following in (SKILL, RETREAT):
                attach = (following, len(acts[following]))
        if kind == RETREAT and blind:
            suspects = [e for e in field if blind == 2 or (e is entry if tiles else e[0].label in labels)]
            # 写着的名字或格子上没有认得出的单位：场上有名字或格子不知道的单位时可能是它们，不然是这段历史里已经离场了
            unknown = any(e[0].name is None or e[1] is None for e in field) or not left
            if suspects or blind == 2 or not unknown:
                unsure[len(acts[RETREAT])] = suspects
        acts[kind].append(
            _Act(
                index=i,
                top=top,
                keys=frozenset(keys - {None}),
                hits=frozenset(hits - {None}),
                pending=pending,
                names=frozenset(labels - {None}),
                tiles=frozenset(tiles),
                place=place,
                subject=subject,
                anchor=anchor,
                attach=attach,
                deletable=where in deletable,
                usage=_phase(options, where, action) if kind == SKILL_USAGE else None,
                to=tuple(locations[0]) if moving and is_location(locations[0]) else None,
                to_hits=(
                    frozenset(tuple(loc) for loc in location_candidates if is_location(loc))
                    if moving and location_candidates is not None
                    else None
                ),
                fix=fix,
                blind=blind,
                present=frozenset(present),
                left=frozenset({None}) if kind == RETREAT and len(acts[RETREAT]) in unsure else None,
            )
        )
        if kind == RETREAT and not blind and entry is not None:
            field[:] = [e for e in field if e is not entry]
        if moving and entry is not None:
            entry[1] = locations[0]
            used.add(tuple(locations[0] or ()))
    for k, entries in unsure.items():
        acts[RETREAT][k] = replace(acts[RETREAT][k], left=frozenset({None, *(e[0].key for e in entries)}))
    return acts, others


def _label(key: tuple[Any, ...] | None, unit: _Unit | None) -> tuple[Any, bool] | None:
    """认出的目标的名字和类别：按名字认出、又不是对应上的那个单位时取写下的名字和类别，认出了场上的单位时取它的 label，
    按格子认出的预先摆在地图上的单位没有名字。"""
    if key is not None and key[0] == "unit":
        return key[1], key[2]
    return unit.label if unit is not None else None


def _same_target(tool: _Act, ref: _Act) -> bool:
    """草稿动作和人写作业的动作对象对得上：人写作业目标的名字和类别是草稿写下的值或候选认出的单位之一（同名单位按
    类别区分），或者人写作业的格子（只写名字时是目标单位所在的格子）是草稿格子字段写下的值或候选之一。"""
    if any(name in tool.names for name in ref.names):
        return True
    tiles = ref.tiles or ({ref.place} if ref.place is not None else set())
    return bool(tiles & tool.tiles)


def _departed(tool: _Act, ref: _Act) -> set[tuple[Any, ...]]:
    """草稿的撤退算作人写作业里参照无法核对的撤退（left 不是 None）时，撤下的可能是哪些单位：那时可能撤下的，或者写着的一样、
    没有部署过的。"""
    written = ref.tiles or ref.names
    return {
        key
        for key in tool.present
        if key in ref.left or None in ref.left and key[0] != "pair" and (ref.blind == 2 or key[1:] in written)
    }


def _hits(tool: _Act, ref: _Act) -> bool:
    """草稿动作的目标（写下的值或候选）里有人写作业的目标。人写作业的目标参照无法核对时：还写着名字的，要是这个名字的单位；
    还写着格子的，要是那时在这一格上的单位，有一边认不出这一格上是谁时格子相同就行；两项都没有时任何目标都算。撤退要是那时
    可能撤下的单位（left），或者写着的一样、没有部署过的单位。"""
    if ref.left is not None:
        return bool(_departed(tool, ref))
    if ref.blind == 2:
        return True
    if ref.blind and not ref.tiles:
        return bool(ref.names & tool.names)
    if ref.keys & tool.keys:
        return True
    if not ref.blind:
        return False
    if ref.top[0] == "tile":
        return bool(ref.tiles & (tool.tiles | {tool.place}))
    return any(("tile", *tile) in tool.keys for tile in ref.tiles)


def _match_targets(tool: list[_Act], ref: list[_Act]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """技能或撤退动作的对应：先按先后对应目标相同的动作；目标列为待确认项、候选里又没有人写作业的目标的草稿动作，在剩下
    的位置上也可以和人写作业的动作占位对应。对应得一样多时优先前面最近一次部署也相同的，再优先把带删除候选的草稿动作
    当作多出。剩下的动作里目标相同的再依次配对，这些动作和其他动作的先后与人写作业不同。最后去掉对象对不上
    （_same_target）的占位对应：两边各按漏掉、多出计分，其余对应（包括目标相同的）不因此改变。
    返回（按先后对应的，先后不同的）。"""

    def pair(i: int, j: int) -> tuple[int, ...] | None:
        t, r = tool[i], ref[j]
        anchor = int(t.anchor == r.anchor)
        if _hits(t, r):
            return 1, 0, anchor, 0
        return (0, 1, anchor, 0) if t.pending else None

    ordered = _align(len(tool), len(ref), pair, 4, lambda i: (0, 0, 0, int(tool[i].deletable)))
    used_tool, used_ref = {i for i, _ in ordered}, {j for _, j in ordered}
    moved = []
    for j, r in enumerate(ref):
        if j in used_ref:
            continue
        candidates = [i for i, t in enumerate(tool) if i not in used_tool and _hits(t, r)]
        if candidates:
            i = min(candidates, key=lambda i: tool[i].deletable)
            used_tool.add(i)
            moved.append((i, j))
    kept = [(i, j) for i, j in ordered if _hits(tool[i], ref[j]) or _same_target(tool[i], ref[j])]
    return kept, moved


def _paired_result(tool: _Act, ref: _Act) -> str:
    """对应上的一对动作的结果：目标列为待确认项时，候选里有人写作业的目标计“待确认且候选中有正确值”，没有计“待确认但
    候选中没有正确值”；没有列为待确认项时，写下的目标就是人写作业的目标才算正确。写下的目标不对、但按格子认出的目标
    取决于部署格列为待确认项的单位，用户把部署格改对以后目标对上时（见 _fixed），按改对用的格子在不在候选里计这两种
    待确认；否则是静默错误。"""
    if tool.pending:
        return PENDING_HIT if ref.top in tool.hits else PENDING_MISS
    if tool.top == ref.top:
        return CORRECT
    if tool.fix is not None and tool.fix[0] == ref.top:
        return PENDING_HIT if tool.fix[1] else PENDING_MISS
    return SILENT_ERROR


def _moved_result(tool: _Act, ref: _Act) -> str:
    """对应上的一对设置单位坐标动作：目标单位按 _paired_result，改到的格子同理（列为待确认项时看候选）；取较差的。"""
    if tool.to_hits is not None:
        to = PENDING_HIT if ref.to in tool.to_hits else PENDING_MISS
    else:
        to = CORRECT if tool.to == ref.to else SILENT_ERROR
    return _worst(_paired_result(tool, ref), to)


def _plus(a: Any, b: Any) -> Any:
    for token in (EVERY, JUDGE):
        if token in (a, b):
            return token
    return a + b


def _segments(settings: list[tuple[int, Any]], explicit: list[int]) -> tuple[Any, ...]:
    """按先后算的释放效果。settings 是各次技能用法设定（位置，_auto 的值），explicit 是单独写的技能动作的位置；
    干员条目的位置是 -1。每次设定开始新的一段，段里的技能动作加到这一段上（好了就用、自动判断的段里不再增加）。
    然后归并：有限次数的段和后面的段相加（次数相加，遇到好了就用即好了就用）；好了就用、自动判断之后的“不自动”留作
    一段（关掉了自动释放），其他 0 次的段去掉。"""
    segments: list[Any] = [0]
    events = sorted([(pos, 0, value) for pos, value in settings] + [(pos, 1, None) for pos in explicit])
    for _, is_skill, value in events:
        if is_skill:
            segments[-1] = _plus(segments[-1], 1)
        else:
            segments.append(value)
    merged: list[Any] = []
    for value in segments:
        if value == 0:
            if merged and merged[-1] in (EVERY, JUDGE):
                merged.append(0)
        elif merged and is_int(merged[-1]):
            merged[-1] = _plus(merged[-1], value)
        elif not merged or merged[-1] != value:
            merged.append(value)
    return tuple(merged)


def _effect(phases: list[tuple[int, _Phase]], explicit: list[int]) -> list[tuple[Any, ...]]:
    """释放效果的各种可能（_segments）：列为待确认项的设定按各个候选算，候选为空时没有可能的取值。"""
    choices = [[(pos, release_effect(u, t)) for u, t in product(p.usages, p.times)] for pos, p in phases]
    return [_segments(list(combo), explicit) for combo in islice(product(*choices), 4096)]


def _same_effect(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    """列候选时不区分的释放效果：段数相同，每一段都不区分（draft.usage.same_release）。只用于列为待确认项的技能用法：候选之间
    “好了就用”和两次以上不分，和草稿编译列候选时一样。没有列为待确认项的按取值严格比较。"""
    if len(a) != len(b):
        return False
    return all(same_release(x, y) for x, y in zip(a, b, strict=True))


def _limited(a: tuple[Any, ...], b: tuple[Any, ...]) -> int | None:
    """归并后一边是好了就用、另一边合计放有限的 N 次（N ≥ 1）时，返回 N；其他情况返回 None。"""
    for auto, other in ((a, b), (b, a)):
        if auto == (EVERY,) and len(other) == 1 and is_int(other[0]):
            return other[0]
    return None


def _same_battle(count: int, noted: tuple[int | None, bool | None] | None, events: list[dict[str, Any]]) -> bool | None:
    """视频里是不是正好放了 count 次、又没有好了却放着不用。返回 True：是，次数和放着不用都按清单标注核对过；False：
    是，但有一项没标或看不清，按草稿的技能事件判断，没核对过；None：不是，或者说不准，要严格比较。

    noted 是清单标注（放了几次，有没有放着不用），标了的一项以标注为准，两项都标了就不看草稿。events 是草稿里这个对象的手动
    技能事件（_release_events），有一项要靠它判断时，里面不能有拿不准的，确定的释放也要正好 count 次：对不上说明草稿漏看或
    多看了，不能用来判断。"""
    times, unused = noted or (None, None)
    if unused or times not in (None, count):
        return None
    if times is not None and unused is not None:
        return True
    if any(e["unsure"] for e in events):
        return None
    released = sum(e["released"] is not None for e in events)
    if released != count or unused is None and released != len(events):
        return None
    return False


def _release_events(
    draft: dict[str, Any], tool: list[_ToolDeploy], ref: list[_RefDeploy], pairs: Mapping[int, int]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """草稿的手动技能事件，按技能用法的对象归集。pairs 是对应上的部署（草稿里的序号 -> 人写作业里的序号）。

    部署和人写作业对应上、名字和类别也对得上的，算人写作业里那个单位的；没有对应上、名字和类别都确定的，算写下的单位的。
    说不准是谁放的，对每个可能的单位都按拿不准（unsure）处理：名字没读出来，对应上的部署名字或类别不同，待确认的部署还能和
    另一个没有对应上的部署换着对应，没有对应上、名字或类别待确认或者带删除候选的部署，以及人写作业的名字参照无法核对的部署。"""

    def owner(j: int) -> tuple[Any, ...]:
        return ("op", ref[j].operator) if ref[j].is_operator else ("pair", j)

    loose_tool = [t for i, t in enumerate(tool) if i not in pairs]
    loose_ref = [j for j in range(len(ref)) if j not in set(pairs.values())]

    def owners(i: int, t: _ToolDeploy) -> tuple[set[tuple[Any, ...]], bool]:
        """第 i 次部署的单位可能是哪些对象，是不是确定。"""
        pending = t.operator.pending is not None or t.kind.pending is not None
        possible = {("op", name) for name in t.operator.options()}
        possible |= {owner(j) for j in loose_ref if t.consistent(ref[j])}
        if i not in pairs:
            if t.name_unknown:
                return possible | {owner(j) for j in range(len(ref))}, False
            if pending or t.deletable:
                return possible, False
            name = t.operator.value
            return {("op", name) if t.kind.value == UnitKind.OPERATOR else ("unit", name, False)}, True
        r, key = ref[pairs[i]], owner(pairs[i])
        swappable = pending and (
            any(t.consistent(ref[j]) and owner(j) != key for j in loose_ref) or any(o.consistent(r) for o in loose_tool)
        )
        if t.name_unknown or r.operator is None or not t.consistent(r) or swappable:
            return possible | {key}, False
        return {key}, True

    deploys = {f"/actions/{t.action}": owners(i, t) for i, t in enumerate(tool)}
    events: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for event in draft.get("unit_events", []):
        if event["trigger"] != SkillTrigger.MANUAL or event["unit"] not in deploys:
            continue
        keys, sure = deploys[event["unit"]]
        for key in keys:
            events[key].append(event if sure else {**event, "unsure": True})
    return events


def _judge_release(
    effect: tuple[Any, ...],
    reference: tuple[Any, ...],
    noted: tuple[int | None, bool | None] | None,
    events: list[dict[str, Any]],
) -> tuple[str, str, bool | None]:
    """草稿的释放效果 effect 和人写作业的 reference（都是归并后的）比较：正确、未定或静默错误，以及说明、未定有没有按清单标注
    核对过（见 _same_battle；不是未定时为 None）。"""
    if effect == reference:
        return CORRECT, "", None
    count = _limited(effect, reference)
    verified = None if count is None else _same_battle(count, noted, events)
    if verified is None:
        return SILENT_ERROR, "", None
    limited = f"合计放 {count} 次"
    tool, ref = ("好了就用", limited) if effect == (EVERY,) else (limited, "好了就用")
    basis = "次数和放着不用按清单标注" if verified else "按草稿的技能事件判断，没核对过"
    note = f"草稿{tool}，人写作业{ref}，视频里正好放了 {count} 次，没有好了却放着不用（{basis}）"
    return UNDETERMINED, note, verified


def _skill_deletions(starts: list[int], deletable: list[int], matched: Collection[int]) -> list[tuple[int, ...]]:
    """给带删除候选的技能动作（deletable，动作下标）选“删除”的各种删法，删得少的在前，再优先删没有对应上的（matched 是
    对应上的）。starts 是各次技能用法设定的位置：同一段设定里删哪几个释放效果都一样，只取一种。"""
    groups: dict[int, list[int]] = defaultdict(list)
    for index in sorted(deletable, key=lambda index: index in matched):
        groups[bisect(starts, index)].append(index)
    ways = product(*([group[:n] for n in range(len(group) + 1)] for group in groups.values()))
    deletions = [tuple(index for part in way for index in part) for way in islice(ways, 4096)]
    return sorted(filter(None, deletions), key=lambda d: (len(d), sum(index in matched for index in d)))


def _subject_label(subject: tuple[Any, ...], ref: list[_RefDeploy]) -> Any:
    if subject[0] in ("op", "unit"):
        return subject[1]
    if subject[0] == "pair":
        return ref[subject[1]].operator
    return list(subject[1:])  # 预先摆在地图上的单位：格子


@dataclass(frozen=True)
class _Verdict:
    """一个对象的技能用法按某一种人写作业的释放效果比较的结果。"""

    result: str
    absorbed: bool = False  # 释放效果对得上（包括未定），没有对应上的技能动作归入技能用法
    note: str = ""
    verified: bool | None = None  # 见 _judge_release
    deleted: tuple[int, ...] = ()  # 选“删除”才和人写作业一致的草稿技能动作


def _capacity(phases: list[tuple[int, _Phase]]) -> int | None:
    """草稿的技能用法设定最多会放几次；没有设定时是 0，没有上限或者要由用户填时是 None。"""
    effects = _effect(phases, [])
    if not effects or any(not is_int(value) for effect in effects for value in effect):
        return None
    return max(sum(effect) for effect in effects)


@dataclass(frozen=True)
class _Usage:
    """技能用法的一个对象：两边的设定（干员条目和技能用法动作），以及判断要用的东西。"""

    tool_phases: list[tuple[int, _Phase]]
    ref_phases: list[tuple[int, _Phase]]
    explicit: list[int]  # 草稿写给这个对象的技能动作（在这一类动作里的序号），提前结束技能的除外
    noted: tuple[int | None, bool | None] | None  # 清单标注的释放
    seen: list[dict[str, Any]]  # 草稿里这个对象的手动技能事件
    unprompted: bool  # 见 _unprompted
    why: str  # 技能用法不比较的原因；要比较时为空

    @property
    def pending(self) -> bool:
        return any(p.pending for _, p in self.tool_phases)

    def adds(self, index: int) -> bool:
        """人写作业在第 index 个动作的位置多放一次，释放效果会不会变（_segments）。有限次数的段和后面的段相加，好了就用、自动判断的
        段里不再增加，所以从那里开始都是有限次数时才会变。"""
        later = self.ref_phases[max(0, bisect([pos for pos, _ in self.ref_phases], index) - 1) :]
        return not self.why and all(is_int(release_effect(*p.value)) for _, p in later)

    def verdict(self, skills: list[_Act], ids: list[int], full: list[int], matched: Collection[int]) -> _Verdict:
        """草稿的释放和人写作业比较。skills 是草稿的全部技能动作，ids 是其中算作这个对象的释放的（序号），full 是人写作业里这个
        对象的技能动作的下标，matched 是已经对应上的草稿技能动作的下标。释放效果不同时只比较两边的设定；设定也不同时，再看选
        “删除”能不能纠正。"""
        if self.unprompted:
            return _Verdict(PENDING_HIT if self.pending else CORRECT, True, UNPROMPTED_NOTE)
        explicit = [skills[k].index for k in ids]
        reference_all, reference_auto = _effect(self.ref_phases, full)[0], _effect(self.ref_phases, [])[0]
        if self.pending:
            absorbed = any(_same_effect(v, reference_all) for v in _effect(self.tool_phases, explicit))
            same = absorbed or any(_same_effect(v, reference_auto) for v in _effect(self.tool_phases, []))
            return _Verdict(PENDING_HIT if same else PENDING_MISS, absorbed)
        effect = _effect(self.tool_phases, explicit)[0]
        result, note, verified = _judge_release(effect, reference_all, self.noted, self.seen)
        if result != SILENT_ERROR:
            return _Verdict(result, True, note, verified)
        if _effect(self.tool_phases, [])[0] == reference_auto:
            return _Verdict(CORRECT)
        deletable = [skills[k].index for k in ids if skills[k].deletable]
        for removed in _skill_deletions([pos for pos, _ in self.tool_phases], deletable, matched):
            effect = _effect(self.tool_phases, [index for index in explicit if index not in removed])[0]
            found, reason, verified = _judge_release(effect, reference_all, self.noted, self.seen)
            if found != SILENT_ERROR:
                note = DELETION_NOTE + (f"：{reason}" if reason else "和人写作业的释放相同")
                return _Verdict(PENDING_HIT if found == CORRECT else found, True, note, verified, removed)
        return _Verdict(SILENT_ERROR)


def _usages(
    copilot: dict[str, Any],
    reference: dict[str, Any],
    tool: list[_ToolDeploy],
    ref: list[_RefDeploy],
    acts: tuple[dict[str, list[_Act]], dict[str, list[_Act]]],
    options: tuple[Options, Options],
    skill_less: Collection[str],
    self_triggered: Mapping[str, Collection[int]],
    stops: tuple[Collection[int], Collection[int]],
    events: Mapping[tuple[Any, ...], list[dict[str, Any]]],
    releases: Mapping[str, tuple[int | None, bool | None]],
    pairs: Mapping[int, int],
    marked: Collection[tuple[Any, ...]],
) -> dict[tuple[Any, ...], _Usage]:
    """技能用法要比较的对象。pairs 是对应上的部署，marked 是技能用法参照无法核对的对象。

    比较的对象：两边都按干员部署、草稿干员表里也有条目的干员（没有技能的干员除外），以及两边技能用法动作的其他对象。
    释放效果按先后算（_segments）：干员条目和技能用法动作的各次设定，加上这个对象上所有的技能动作（不管有没有和对面
    对应上：对应关系只用来给技能动作计分，释放效果不随配对变化）；两边相同时，这个对象上没有对应上的技能动作归入技能
    用法、不单独计分。不同时技能动作照常按漏掉、多出计分，技能用法只比较设定的释放。
    写下的释放和人写作业不同、但给带删除候选的技能动作选“删除”就相同时，计“待确认且候选中有正确值”，留下的技能动作归入
    技能用法，要删的那几个按多出计分。要删的已经和人写作业这个对象的技能动作对应上时，解除这个对应，人写作业的那个技能动作
    也归入技能用法；对应的是别的对象时不解除（用户把目标改对就行，不用删）。
    一边是好了就用、另一边合计放 N 次时，视频里也正好这样放（_same_battle；events 是草稿里各对象的手动技能事件，
    releases 是清单标注）就记为未定（UNDETERMINED），技能动作同样归入技能用法；否则按不同处理。
    提前结束技能的技能动作（stops：草稿、人写作业各自的动作下标）不是一次释放，不算进释放效果，照常按目标比较。
    两边用的是同一个自动触发或被动技能（_unprompted）时，MAA 不会点它释放，释放效果一律算相同，这个干员身上没有对应上的
    技能动作也归入技能用法。

    下面几种情况技能用法不比较（why）：技能用法无法核对；干员只出现在名字无法核对的部署上；几技能无法核对，草稿写的又是自动
    触发或被动技能，人写作业里也没有她确实放过手动技能的依据，不知道这个设定起不起作用。"""
    tool_acts, ref_acts = acts
    tool_options, ref_options = options
    tool_index: dict[Any, int] = {}
    for j, oper in enumerate(copilot["opers"]):
        tool_index.setdefault(oper.get("name"), j)
    tool_operators = {t.operator.value for t in tool if t.kind.value == UnitKind.OPERATOR}
    entries = operator_entries(reference)
    Phases = dict[Any, list[tuple[int, _Phase]]]
    phases: tuple[Phases, Phases] = (defaultdict(list), defaultdict(list))
    why = dict.fromkeys(marked, "技能用法参照无法核对")
    named = dict.fromkeys(r.operator for r in ref if r.is_operator)
    subjects = [("op", n) for n in named if n in tool_operators and n in tool_index]
    for i, j in pairs.items():
        subject = ("op", tool[i].operator.value)
        if ref[j].operator is None and tool[i].kind.value == UnitKind.OPERATOR and subject not in subjects:
            # 只在名字参照无法核对的部署上出现的干员：不知道人写作业的技能用法是哪一条
            subjects.append(subject)
            why.setdefault(subject, "部署的名字参照无法核对，不知道人写作业的技能用法是哪一条")
    subjects = [subject for subject in subjects if subject[1] not in skill_less]
    for subject in subjects:
        name = subject[1]
        if name in tool_index:
            k = tool_index[name]
            phases[0][subject].append((-1, _phase(tool_options, f"/opers/{k}", copilot["opers"][k])))
        if name in named:
            phases[1][subject].append((-1, _phase(ref_options, "", entries[name])))
    compared_operators = set(subjects)
    for side, side_acts in enumerate(acts):
        for act in side_acts[SKILL_USAGE]:
            if act.subject is None or act.subject[0] == "op" and act.subject not in compared_operators:
                continue
            phases[side][act.subject].append((act.index, act.usage))
            if act.subject not in subjects:
                subjects.append(act.subject)
    usages = {}
    for subject in subjects:
        noted = releases.get(subject[1]) if subject[0] == "op" else None
        compared = subject[0] == "op" and subject not in why
        if compared and entries[subject[1]].get("skill") is None:
            released = (noted is not None and noted[0]) or any(
                a.subject == subject and not a.blind and a.index not in stops[1] for a in ref_acts[SKILL]
            )
            used = copilot["opers"][tool_index[subject[1]]].get("skill")
            if used in self_triggered.get(subject[1], ()) and not released:
                why[subject] = "几技能参照无法核对，草稿写的是自动触发或被动技能，不知道技能用法起不起作用"
        usages[subject] = _Usage(
            tool_phases=phases[0][subject],
            ref_phases=phases[1][subject],
            explicit=[k for k, a in enumerate(tool_acts[SKILL]) if a.subject == subject and a.index not in stops[0]],
            noted=noted,
            seen=events.get(subject, []),
            unprompted=compared and _unprompted(subject[1], copilot, tool_index, entries, self_triggered),
            why=why.get(subject, ""),
        )
    return usages


def _usage_rows(usages: Mapping[tuple[Any, ...], _Usage], plan: "_Plan", ref: list[_RefDeploy]) -> list[dict[str, Any]]:
    """技能用法逐个对象的结果。"""
    rows = []
    paired = [{pair[side] for pair in plan.clear[SKILL]} for side in (0, 1)]
    for subject, usage in usages.items():
        written = None
        if not any(p.value[0] is None for _, p in usage.tool_phases if p.pending):
            written = _segments([(pos, release_effect(*p.value)) for pos, p in usage.tool_phases], [])
        extra = set(usage.explicit) - paired[0]
        missing = set(plan.releases[subject]) - paired[1]
        verdict, counted = plan.verdicts.get(subject, (_Verdict(NOT_COMPARED, note=usage.why), 0))
        entry: dict[str, Any] = {
            "subject": _subject_label(subject, ref),
            "tool": {"skill_usage": written, "pending": usage.pending, "unmatched_skills": len(extra)},
            "reference": {
                "skill_usage": None if usage.why else _effect(usage.ref_phases, [])[0],
                "unmatched_skills": len(missing),
            },
            "result": verdict.result,
            "normalized": list(plan.free.values()).count(subject) + len(missing) if verdict.absorbed else 0,
        }
        if verdict.verified is not None:
            entry["verified"] = verdict.verified
        used = f"人写作业里参照无法核对的技能动作有 {counted} 个算作这个单位的释放" if counted else ""
        capped = CAPPED_NOTE if plan.capped and verdict.result == SILENT_ERROR else ""
        if note := "；".join(filter(None, (verdict.note, used, capped))):
            entry["note"] = note
        rows.append(entry)
    return rows


# ---- 动作的对应，以及参照无法核对的动作算作草稿的哪个动作 ----

# 看得清的动作对应上的数量取负（只在 _aligned 里用），静默错误、待确认、前面最近一次部署不同的数量；先比前面的
Cost = tuple[int, ...]
Decision = tuple[Any, ...]  # 见 _Allocator._plan
Step = tuple[Cost, tuple[int, ...], tuple[Decision, ...]]  # 一步的代价，用掉的名额（_Allocator.stock 的序号），决定
Ways = dict[tuple[int, ...], tuple[Cost, tuple[Decision, ...]]]  # 各种名额用掉的数量 -> 代价最小的一种分法
NOTHING, SILENT, ASKED = (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)
_COSTS = {CORRECT: NOTHING, UNDETERMINED: ASKED, PENDING_HIT: ASKED, PENDING_MISS: (0, 0, 2, 0), SILENT_ERROR: SILENT}
GROUPS = (SKILL, SKILL, RETREAT)  # 动作分三组对应：放技能（RELEASE）、提前结束技能、撤退
RELEASE = 0
HISTORY_LIMIT = 64  # 最多试多少种撤退的说法，见 _best_history
WORK_LIMIT = 1_000_000  # 合计走多少步（_Allocator.work）以后，就不再试别的归法和说法
HOME_LIMIT = 256  # 最多试多少种归法，见 _Allocator._homes
WAY_LIMIT = 256  # 每一步最多留多少种分法，见 _Allocator._trim


def _sum(a: Cost, b: Cost) -> Cost:
    return tuple(map(int.__add__, a, b))


def _keep(ways: Ways, used: tuple[int, ...], cost: Cost, chosen: tuple[Decision, ...]) -> None:
    if used not in ways or cost < ways[used][0]:
        ways[used] = cost, chosen


@dataclass(frozen=True)
class _Plan:
    """_Allocator 的结果。动作都用在这一类动作里的序号（草稿，人写作业）。"""

    clear: dict[str, list[tuple[int, int]]]  # 和人写作业里看得清的动作对应上的
    marks: dict[str, list[tuple[int, int]]]  # 算作人写作业里参照无法核对的动作的
    free: dict[int, tuple[Any, ...]]  # 归入技能用法的草稿技能动作 -> 归入哪个对象的
    covered: set[int]  # 归入技能用法的人写作业技能动作
    verdicts: dict[tuple[Any, ...], tuple[_Verdict, int]]  # 技能用法的对象 -> 结果，算作它的释放的参照无法核对的动作数
    releases: dict[tuple[Any, ...], list[int]]  # 技能用法的对象 -> 人写作业里它的看得清的技能动作
    capped: bool  # 说不准的太多，没有试完所有分法：静默错误可能比最少的多，不会少


class _Allocator:
    """决定人写作业里参照无法核对的动作（标注）各算作草稿的哪个动作；技能动作、撤退、子弹时间和技能用法都用这一个结果。

    一个标注最多用一次，要满足已经知道的条件：还写着的名字或格子（_hits），放技能和提前结束技能分开，以及清单标明的释放次数
    （人写作业里看得清的释放加上算给这个对象的，不超过这个次数）。一次释放只在它算给的那个对象的格里用（_take），那一格的
    总数由 _spend 限制。放技能的标注也可以算作一个对象的释放而不对应草稿的技能动作
    （包含在草稿的技能用法里）。两边都看得清、目标相同的动作先尽量对应上，不能为了解释别的差异让它们各自落空。满足条件的分配里
    取静默错误最少的，其次待确认最少的，再其次前面最近一次部署相同最多的。

    动作按组和对象分成格。一格里草稿的动作和看得清的动作按先后对应（_aligned），得到用掉哪些名额时代价最少是多少；各格再合起来
    取合计最少的（_combined）。条件和用处都相同的标注是同一种名额，只记数量，状态数随标注的种类增长，不随组合数增长；仍然太多时只留
    一部分（_trim），得到的分法照样满足所有条件，只是静默错误不一定最少。
    没有任何标注时，保持 _match_targets 的对应；有标注、代价相同时也优先它。
    漏掉的动作有没有核对型待确认项，这里只按前后的部署估计（missed）。"""

    def __init__(
        self,
        acts: tuple[dict[str, list[_Act]], dict[str, list[_Act]]],
        members: list[tuple[list[int], list[int]]],
        matched: dict[str, list[tuple[int, int]]],
        deploys: Mapping[int, int],
        known: list[tuple[Any, bool]],
        usages: Mapping[tuple[Any, ...], _Usage],
        releases: Mapping[str, tuple[int | None, bool | None]],
        follows: Mapping[int, int],
        dropped: Collection[int],
        missed: Callable[[int], bool],
    ) -> None:
        """members 是 GROUPS 各组的动作（草稿，人写作业），matched 是看得清的动作按 _match_targets 的对应，deploys 是对应上的
        部署，known 是人写作业各次部署的名字和类别，follows 是草稿的子弹时间后面的动作（下标），dropped 是选“删除”就去掉的
        草稿部署（下标）。"""
        self.tool, self.ref = acts
        self.members, self.matched, self.deploys, self.known = members, matched, deploys, known
        self.usages, self.releases = usages, releases
        self.follows, self.dropped, self.missed = follows, dropped, missed
        # 后面的动作 -> 写在它前面的、看得清的子弹时间
        self.before = [
            {a.attach: k for k, a in enumerate(side[BULLET_TIME]) if a.attach is not None and not a.blind}
            for side in acts
        ]
        kinds: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        for number, (tool_ids, ref_ids) in enumerate(members):
            kind = GROUPS[number]
            for k in ref_ids:
                mark = self.ref[kind][k]
                if mark.blind:
                    takers = frozenset(i for i in tool_ids if _hits(self.tool[kind][i], mark))
                    owners = frozenset(s for s in usages if number == RELEASE and self._may_own(s, mark))
                    bullet = self.before[1].get((kind, k))
                    same = None  # 前面看得清的子弹时间能和草稿的哪些对应；相同的标注用处相同
                    if bullet is not None:
                        clear = self.ref[BULLET_TIME][bullet]
                        results = [_same_target(a, clear) and _paired_result(a, clear) for a in self.tool[BULLET_TIME]]
                        same = self._miss(clear.index), tuple(results)
                    who: Any = None if mark.blind == 2 else (mark.names, mark.keys)
                    if mark.left is not None:
                        who = tuple(frozenset(_departed(self.tool[kind][i], mark)) for i in sorted(takers))
                    adds = frozenset(s for s, usage in usages.items() if number == RELEASE and usage.adds(mark.index))
                    kinds[number, takers, owners, same, adds, who].append(k)
        for k, mark in enumerate(self.ref[BULLET_TIME]):
            if mark.blind:
                takers = frozenset(i for i, a in enumerate(self.tool[BULLET_TIME]) if _hits(a, mark))
                kinds[BULLET_TIME, takers].append(k)
        # 名额：各种标注；最后两种只在一格里用，是技能用法不比较的对象归入技能用法的草稿、人写作业技能动作
        self.kinds, self.stock = list(kinds), list(kinds.values())
        self.free, self.cover = len(kinds), len(kinds) + 1
        self.empty = (0,) * (len(kinds) + 2)
        self.marked = bool(kinds) or any(usage.why for usage in usages.values())
        self.capped = False
        self.work = 0

    def _trim(self, ways: Ways) -> Ways:
        """去掉用的名额不比别的分法少、代价也不比它小的分法。还是太多时留代价最小的，另留用名额最少的一种，后面总有得用。"""
        kept: Ways = {}
        for used, way in sorted(ways.items(), key=lambda item: (item[1][0], sum(item[0]))):
            if any(all(map(int.__le__, other, used)) for other in kept):
                continue
            if len(kept) == WAY_LIMIT:
                self.capped = True
                fewest = min(ways, key=sum)
                kept[fewest] = ways[fewest]
                break
            kept[used] = way
        return kept

    def _owner(self, key: tuple[Any, ...]) -> tuple[Any, ...]:
        """目标在人写作业里是技能用法的哪个对象。"""
        name, is_operator = self.known[key[1]] if key[0] == "pair" else key[1:] if key[0] == "unit" else (None, False)
        return ("op", name) if is_operator else key

    def _may_own(self, subject: tuple[Any, ...], mark: _Act) -> bool:
        """参照无法核对的释放可能是这个对象放的。"""
        if mark.blind == 2 or mark.subject == subject:
            return True
        if mark.tiles:  # 只写着格子（两项都有的看得清）：当时可能在这一格上的
            return subject in map(self._owner, mark.keys)
        if subject[0] == "tile":
            return False
        return (self.known[subject[1]] if subject[0] == "pair" else (subject[1], subject[0] == "op")) in mark.names

    def _miss(self, index: int) -> Cost:
        return ASKED if self.missed(index) else SILENT

    def _bullet(self, tool: int | None, ref: int | None, doomed: bool = False, counted: bool = False) -> list[Step]:
        """两边动作前面的子弹时间（没有时是 None）怎样计分。doomed：草稿后面的动作选“删除”，子弹时间跟着删除；counted：人写
        作业的子弹时间在标注前面，没有对应上时总是漏掉，这里只算对应上以后减掉的。"""
        lost = NOTHING if ref is None else self._miss(self.ref[BULLET_TIME][ref].index)
        base = NOTHING if counted else lost
        if tool is None:
            return [(base, (), ())]
        act = self.tool[BULLET_TIME][tool]
        if ref is not None and _same_target(act, self.ref[BULLET_TIME][ref]):
            cost = _COSTS[_paired_result(act, self.ref[BULLET_TIME][ref])]
            return [(tuple(map(int.__sub__, cost, lost)) if counted else cost, (), ())]
        steps: list[Step] = [(_sum(base, ASKED if act.deletable or doomed else SILENT), (), ())]
        for slot, kind in enumerate(self.kinds):
            if kind[0] == BULLET_TIME and tool in kind[1]:
                steps.append((base, (slot,), ((BULLET_TIME, tool, slot),)))
        return steps

    def _pair(self, number: int, i: int, j: int) -> list[Step]:
        kind = GROUPS[number]
        t, r = self.tool[kind][i], self.ref[kind][j]
        cost = _sum(_COSTS[_paired_result(t, r)], (-1, 0, 0, int(t.anchor != r.anchor)))
        bullets = self._bullet(self.before[0].get((kind, i)), self.before[1].get((kind, j)))
        return _with(cost, (), ("clear", number, i, j), bullets)

    def _take(self, number: int, i: int, subject: tuple[Any, ...]) -> list[Step]:
        """草稿的动作算作一个标注。放技能时算 subject 的一次释放，撤退时算 subject 离场，所以草稿的动作和标注都要可能是它的：
        目标列为待确认项的动作归到别的对象的格里时，也只能用那个对象的标注。"""
        steps, kind = [], GROUPS[number]
        act = self.tool[kind][i]
        if number == RELEASE and subject not in ({self._owner(key) for key in act.keys} or {act.subject}):
            return steps
        for slot, sort in enumerate(self.kinds):
            if sort[0] == number and i in sort[1]:
                mark = self.ref[kind][self.stock[slot][0]]
                unknown = bool(mark.tiles) and mark.top[0] == "tile"  # 认不出这一格上是谁，格子相同就行（_hits）
                if number == RELEASE and not unknown and not self._may_own(subject, mark):
                    continue
                if mark.left is not None and subject not in map(self._owner, _departed(act, mark)):
                    continue
                near = any(self.ref[kind][k].anchor == self.tool[kind][i].anchor for k in self.stock[slot])
                bullet = self.before[1].get((kind, self.stock[slot][0]))
                bullets = self._bullet(self.before[0].get((kind, i)), bullet, counted=True)
                steps += _with((0, 0, 0, int(not near)), (slot,), ("mark", number, i, slot), bullets)
        return steps

    def _counted(self, i: int, subject: tuple[Any, ...]) -> bool:
        """归到 subject 的格里的草稿技能动作，也算作它的释放：按写下的目标算。目标列为待确认项、又有标注时按归到的格算，和它
        怎样对应用的是同一个单位。写错名字的部署的动作可能归到别的对象的格，但它的释放算在写下的名字上。"""
        act = self.tool[SKILL][i]
        return act.subject == subject or self.marked and act.pending

    def _extra(self, number: int, i: int, subject: tuple[Any, ...], fold: tuple[int, ...] | None) -> list[Step]:
        """草稿多出的动作。fold 是归入技能用法要用掉的名额，不能归入时是 None；不用名额时一律归入。代价相同时宁可对应上、不归入。"""
        bullet = self.before[0].get((GROUPS[number], i))
        steps = [] if fold is None else _with((0, 0, 0, 1), fold, ("free", i, subject), self._bullet(bullet, None))
        if fold != ():
            deletable = self.tool[GROUPS[number]][i].deletable
            steps += self._deleted(number, i) if deletable else _with(SILENT, (), (), self._bullet(bullet, None))
        return steps

    def _deleted(self, number: int, i: int) -> list[Step]:
        kind = GROUPS[number]
        bullet = self.before[0].get((kind, i))
        doomed = (
            bullet is not None and self.follows.get(self.tool[BULLET_TIME][bullet].index) == self.tool[kind][i].index
        )
        return _with(ASKED, (), (), self._bullet(bullet, None, doomed))

    def _lost(self, number: int, j: int, fold: tuple[int, ...] | None) -> list[Step]:
        """人写作业有、草稿没有的动作。fold 同 _extra。"""
        bullets = self._bullet(None, self.before[1].get((GROUPS[number], j)))
        steps = [] if fold is None else _with((0, 0, 0, 1), fold, ("cover", j), bullets)
        if fold != ():
            steps += _with(self._miss(self.ref[GROUPS[number]][j].index), (), (), bullets)
        return steps

    def _spend(self, into: Ways, ways: Ways, steps: list[Step], room: int | None = None, cover: int = 0) -> None:
        """在 ways 的每一种之后再走一步，记进 into。room 是放技能（或者撤退）的标注和归入技能用法的草稿技能动作合计的上限（None
        不限），cover 是归入技能用法的人写作业技能动作的上限。"""
        self.work += len(ways) * len(steps)
        for used, (cost, chosen) in ways.items():
            for more, slots, decided in steps:
                now = used
                if slots:
                    counts = list(used)
                    for slot in slots:
                        counts[slot] += 1
                    if any(n > len(marks) for n, marks in zip(counts, self.stock)) or counts[self.cover] > cover:
                        continue
                    marks = sum(n for n, kind in zip(counts, self.kinds) if kind[0] != BULLET_TIME)
                    released = counts[self.free] + marks
                    if room is not None and released > room:
                        continue
                    now = tuple(counts)
                _keep(into, now, _sum(cost, more), chosen + decided)

    def _aligned(
        self,
        number: int,
        subject: tuple[Any, ...],
        tool: list[int],
        ref: list[int],
        folds: tuple[tuple[int, ...] | None, tuple[int, ...] | None],
        limits: tuple[int | None, int],
    ) -> Ways:
        """一格里草稿动作和看得清的动作的对应，folds 见 _extra 和 _lost，limits 见 _spend。有 _match_targets 的那一种；有标注时还有
        按先后重新对应的各种。"""
        kind = GROUPS[number]
        start: Ways = {self.empty: (NOTHING, ())}
        partner = {i: j for i, j in self.matched[kind] if i in tool and j in ref}
        folded = {i: folds[0] if folds[0] is not None and self._counted(i, subject) else None for i in tool}
        extras = {i: self._extra(number, i, subject, folded[i]) for i in tool}
        losses = {j: self._lost(number, j, folds[1]) for j in ref}
        ways = start
        steps = [self._pair(number, i, partner[i]) if i in partner else extras[i] for i in tool]
        for step in steps + [losses[j] for j in ref if j not in partner.values()]:
            after: Ways = {}
            self._spend(after, ways, step, *limits)
            ways = self._trim(after)
        if self.marked:
            row = [start]
            for j in ref:
                row.append({})
                self._spend(row[-1], row[-2], losses[j], *limits)
            for i in tool:
                alone = self._take(number, i, subject) + extras[i]
                below: list[Ways] = []
                for n, above in enumerate(row):
                    cell: Ways = {}
                    if n and _hits(self.tool[kind][i], self.ref[kind][ref[n - 1]]):
                        self._spend(cell, row[n - 1], self._pair(number, i, ref[n - 1]), *limits)
                    self._spend(cell, above, alone, *limits)
                    if n:
                        self._spend(cell, below[-1], losses[ref[n - 1]], *limits)
                    below.append(self._trim(cell))
                row = below
            for used, (cost, chosen) in row[-1].items():
                _keep(ways, used, cost, chosen)
        # 只留看得清的动作对应得最多的
        fewest = min(cost[0] for cost, _ in ways.values())
        return {used: ((0, *cost[1:]), chosen) for used, (cost, chosen) in ways.items() if cost[0] == fewest}

    def _cell(self, number: int, subject: tuple[Any, ...], tool: list[int], ref: list[int]) -> Ways:
        """一格（一组动作里的一个对象）的各种分法。"""
        slots = [
            slot
            for slot, kind in enumerate(self.kinds)
            if kind[0] == number and (kind[1] & set(tool) or subject in kind[2])
        ]
        usage = self.usages.get(subject) if number == RELEASE else None
        noted = self.releases.get(subject[1]) if number == RELEASE and subject[0] == "op" else None
        limit = None if noted is None else noted[0]
        if GROUPS[number] == RETREAT:
            # 一个单位只离场一次：看得清的撤退撤下的，不会又被看不清的那次撤下；草稿的几个动作可能撤的是同一个时也只算一次
            keys = [key for i in tool for key in self.tool[RETREAT][i].keys if self._owner(key) == subject]
            units = {key for key in keys if key[0] == "pair"} - {self.ref[RETREAT][j].top for j in ref}
            room = len(units) + sum(key[0] != "pair" for key in keys)
            return self._trim(self._aligned(number, subject, tool, ref, (None, None), (room, 0)))
        if usage is None or usage.why:
            room = None if limit is None else max(0, limit - len(ref))
            if usage is None:
                return self._trim(self._aligned(number, subject, tool, ref, (None, None), (room, 0)))
            # 技能用法不比较：草稿多出的可能是人写作业技能用法里的释放，人写作业有的可能包含在草稿的技能用法里
            capacity = _capacity(usage.tool_phases)
            folds = (self.free,), () if capacity is None else (self.cover,)
            found = self._aligned(number, subject, tool, ref, folds, (room, capacity or 0))
            ways: Ways = {}
            for used, (cost, chosen) in found.items():
                _keep(ways, (*used[: self.free], 0, 0), cost, chosen)
            return self._trim(ways)
        return self._compared_cell(usage, subject, tool, ref, slots, limit)

    def _compared_cell(
        self,
        usage: _Usage,
        subject: tuple[Any, ...],
        tool: list[int],
        ref: list[int],
        slots: list[int],
        limit: int | None,
    ) -> Ways:
        """技能用法要比较的对象的释放：逐一试算几个标注给它（只数会改变它的释放效果的，见 _Usage.adds），按它的释放效果判断技能
        用法，再对应技能动作。"""
        skills = self.tool[SKILL]
        full = [self.ref[SKILL][j].index for j in ref]
        total = _effect(usage.ref_phases, full)[0]
        room = None
        if limit is not None:
            room = max(0, limit - (sum(total) if all(map(is_int, total)) else len(ref)))
        # 算作它的释放的草稿技能动作
        written = [i for i in usage.explicit if i in tool or not (self.marked and skills[i].pending)]
        ids = sorted({*written, *(i for i in tool if self._counted(i, subject))})
        # 再多算也没有用的数量：草稿的动作都有了对应，释放也不会再相同
        most = _capacity(usage.tool_phases)
        if most is None:
            most = max(2, limit or 0, sum(e["released"] is not None for e in usage.seen))
        most = max(len(tool), most + len(ids) - len(ref))
        most = most if room is None else min(most, room)
        matched = {skills[i].index for i, _ in self.matched[SKILL]}
        counting = [slot for slot in slots if subject in self.kinds[slot][4]]
        indexes = [self.ref[SKILL][k].index for slot in counting for k in self.stock[slot]]
        hide: list[Step] = [(NOTHING, (slot,), ()) for slot in counting if subject in self.kinds[slot][2]]
        aligned: dict[Any, Ways] = {}
        ways: Ways = {}
        for count in range(min(len(indexes), most) + 1):
            verdict = usage.verdict(skills, ids, full + indexes[:count], matched)
            gone = [i for i in tool if skills[i].index in verdict.deleted]
            key = verdict.absorbed, tuple(gone)
            if key not in aligned:
                fold = () if verdict.absorbed else None
                rest = [i for i in tool if i not in gone]
                aligned[key] = self._aligned(RELEASE, subject, rest, ref, (fold, fold), (room, 0))
                for i in gone:
                    after: Ways = {}
                    self._spend(after, aligned[key], self._deleted(RELEASE, i))
                    aligned[key] = after
            level = aligned[key]
            while level:
                deeper: Ways = {}
                for used, (cost, chosen) in level.items():
                    taken = sum(used[slot] for slot in counting)
                    if taken == count:
                        decided = "verdict", subject, verdict, sum(used[slot] for slot in slots)
                        _keep(ways, used, _sum(cost, _COSTS[verdict.result]), (*chosen, decided))
                    elif verdict.absorbed and taken < count:
                        # 释放相同时，算给它的标注可以不对应草稿的技能动作：包含在草稿的技能用法里
                        self._spend(deeper, {used: (cost, chosen)}, hide, room)
                level = deeper if len(deeper) <= WAY_LIMIT else self._trim(deeper)
        return self._trim(ways)

    def _loose_bullets(self) -> Ways:
        """草稿里后面不是技能、撤退动作的子弹时间：后面的部署对应上、人写作业那里也有时对应，其余只能算作标注。"""
        ways: Ways = {self.empty: (NOTHING, ())}
        for i, act in enumerate(self.tool[BULLET_TIME]):
            if act.attach is not None and act.attach[0] != DEPLOY:
                continue
            other = None if act.attach is None else self.before[1].get((DEPLOY, self.deploys.get(act.attach[1])))
            if other is None or not _same_target(act, self.ref[BULLET_TIME][other]):
                after: Ways = {}
                self._spend(after, ways, self._bullet(i, None, self.follows.get(act.index) in self.dropped))
                ways = self._trim(after)
        return ways

    def _homes(self) -> dict[tuple[int, int, int], list[tuple[Any, ...]]]:
        """各动作（组，哪一边，序号）可以归到哪些对象的格。第一个按 _match_targets 的对应；目标列为待确认项、部署写错了名字等说不准
        的动作，还有别的归法。"""
        homes: dict[tuple[int, int, int], list[tuple[Any, ...]]] = {}
        for number, sides in enumerate(self.members):
            kind = GROUPS[number]
            pairs = dict(self.matched[kind])
            for side in (1, 0):
                for k in sides[side]:
                    act = (self.tool, self.ref)[side][kind][k]
                    if act.blind:
                        continue
                    possible = [self._owner(key) for key in sorted(act.keys, key=repr)]
                    if number == RELEASE or not possible:
                        possible.insert(0, act.subject)
                    if side == 0 and k in pairs:
                        possible.insert(0, homes[number, 1, pairs[k]][0])
                    homes[number, side, k] = list(dict.fromkeys(possible))
        return homes

    def _clear(self, number: int, tool: list[int], ref: list[int]) -> int:
        """一格里草稿的动作最多能和几个看得清的动作对应上。"""
        kind = GROUPS[number]
        kept = sum(i in tool and j in ref for i, j in self.matched[kind])

        def pair(a: int, b: int) -> tuple[int, ...] | None:
            return (1,) if _hits(self.tool[kind][tool[a]], self.ref[kind][ref[b]]) else None

        return max(kept, len(_align(len(tool), len(ref), pair, 1)))

    def solve(self) -> _Plan:
        homes = self._homes()
        if not self.marked:
            homes = {which: possible[:1] for which, possible in homes.items()}
        bullets = self._loose_bullets()
        found: dict[Any, Ways] = {}
        best = clear = None
        for tried, choice in enumerate(product(*homes.values())):
            if tried == HOME_LIMIT or best is not None and self.work > WORK_LIMIT:
                self.capped = True
                break
            cells: dict[tuple[int, tuple[Any, ...]], tuple[list[int], list[int]]] = {
                (RELEASE, subject): ([], []) for subject in self.usages
            }
            for (number, side, k), subject in zip(homes, choice):
                cells.setdefault((number, subject), ([], []))[side].append(k)
            # 目标说不准的动作换一种归法，也不能让本来对应得上的看得清的动作落空
            pairs = sum(self._clear(number, *sides) for (number, _), sides in cells.items())
            if clear is None:
                clear = pairs
            elif pairs < clear:
                continue
            options = [bullets]
            for (number, subject), (tool, ref) in cells.items():
                key = number, subject, tuple(tool), tuple(ref)
                if key not in found:
                    found[key] = self._cell(number, subject, tool, ref)
                options.append(found[key])
            cost, chosen = self._combined(options)
            if best is None or cost < best[0]:
                releases = {subject: ref for (number, subject), (_, ref) in cells.items() if number == RELEASE}
                best = cost, chosen, releases
        return self._plan(*best[1:])

    def _combined(self, options: list[Ways]) -> tuple[Cost, tuple[Decision, ...]]:
        """各格合起来代价最少的一种。后面的格都用不上的名额不用再记。"""
        last = {slot: n for n, ways in enumerate(options) for used in ways for slot, count in enumerate(used) if count}
        total: Ways = {self.empty: (NOTHING, ())}
        for n, ways in enumerate(options):
            after: Ways = {}
            self.work += len(total) * len(ways)
            for used, (cost, chosen) in total.items():
                for more, (extra, decided) in ways.items():
                    counts = tuple(map(int.__add__, used, more))
                    if all(count <= len(marks) for count, marks in zip(counts, self.stock)):
                        left = tuple(count if last.get(slot, n) > n else 0 for slot, count in enumerate(counts))
                        _keep(after, left, _sum(cost, extra), chosen + decided)
            total = self._trim(after)
        return min(total.values(), key=lambda way: way[0])

    def _plan(self, chosen: tuple[Decision, ...], releases: dict[tuple[Any, ...], list[int]]) -> _Plan:
        marks: dict[str, list[tuple[int, int]]] = {SKILL: [], RETREAT: [], BULLET_TIME: []}
        plan = _Plan({SKILL: [], RETREAT: []}, marks, {}, set(), {}, releases, self.capped)
        takers: dict[tuple[str, int], list[int]] = defaultdict(list)
        for name, *rest in filter(None, chosen):
            if name == "clear":
                number, i, j = rest
                plan.clear[GROUPS[number]].append((i, j))
            elif name == "mark":
                number, i, slot = rest
                takers[GROUPS[number], slot].append(i)
            elif name == BULLET_TIME:
                i, slot = rest
                takers[BULLET_TIME, slot].append(i)
            elif name == "verdict":
                subject, verdict, counted = rest
                plan.verdicts[subject] = verdict, counted
            elif name == "free":
                i, subject = rest
                plan.free[i] = subject
            else:
                plan.covered.add(rest[0])
        for (kind, slot), ids in takers.items():
            # 同一种标注按先后分给草稿的动作，优先前面最近一次部署相同的
            tool, ref = [self.tool[kind][i] for i in sorted(ids)], self.stock[slot]
            near = [[int(act.anchor == self.ref[kind][k].anchor) for k in ref] for act in tool]
            order = _align(len(tool), len(ref), lambda a, b: (1, near[a][b]), 2)  # noqa: B023
            plan.marks[kind] += [(sorted(ids)[a], ref[b]) for a, b in order]
        return plan


def _with(cost: Cost, used: tuple[int, ...], decision: Decision, steps: list[Step]) -> list[Step]:
    """在 steps 的每一种前面加上同一个决定。"""
    return [(_sum(cost, more), used + slots, (decision, *decided)) for more, slots, decided in steps]


UNPROMPTED_NOTE = "两边用的是同一个自动触发或被动技能，MAA 不会点它释放，技能用法写什么效果都一样"


def _unprompted(
    name: str,
    copilot: dict[str, Any],
    tool_index: Mapping[Any, int],
    entries: Mapping[str, dict[str, Any]],
    self_triggered: Mapping[str, Collection[int]],
) -> bool:
    """人写作业里这名干员用的几技能是自动触发或被动技能，草稿干员表里写的（最高候选的）几技能也是这一个。
    两边几技能不同时不归一：几技能的错误或待确认已经计在“几技能”字段，技能用法按写下的值照常比较。人写作业的几技能参照
    无法核对时见 _usages。"""
    skill = entries[name].get("skill")
    return skill in self_triggered.get(name, ()) and copilot["opers"][tool_index[name]].get("skill") == skill


def _timed(action: dict[str, Any]) -> bool:
    """动作写了时机条件（择时写法）。"""
    for key, default in _TIMING_DEFAULTS.items():
        value = action.get(key, default)
        if isinstance(value, int | float) and not isinstance(value, bool) and value != default:
            return True
    return False


def _timing(action: dict[str, Any]) -> str:
    return "timed" if _timed(action) else "immediate"


def _same_deploy(tool: _ToolDeploy, ref: _RefDeploy) -> bool:
    """草稿的部署和人写作业的部署名字、类别和格子（写下的值或候选）都相同。名字或格子参照无法核对时说不准，不算。"""
    return (
        tool.name is not None
        and tool.name == ref.operator
        and (tool.kind.value == UnitKind.OPERATOR) == ref.is_operator
        and ref.location is not None
        and ref.location in tool.location.options()
    )


def _best_history(
    compare_history: Callable[[_History, tuple[Any, ...]], dict[str, Any] | None], totals: tuple[Any, ...]
) -> dict[str, Any]:
    """人写作业里参照无法核对的撤退撤了谁有几种说法时（_History），按每一种各比较一遍，取静默错误最少的，其次待确认最少的，
    一样时取前面的。看得清的动作因此都在同一种说法里比较。compare_history 是 _compare_actions，totals 见那里。"""

    def cost(counts: dict[str, dict[str, int]]) -> tuple[int, int]:
        rows = counts.values()
        return sum(row[SILENT_ERROR] for row in rows), sum(row[PENDING_HIT] + row[PENDING_MISS] for row in rows)

    def attempt(history: _History) -> tuple[tuple[int, int], _History, tuple[Any, ...], dict[str, Any] | None]:
        found = deepcopy(totals)
        result = compare_history(history, found)
        return cost(found[0]), history, found, result

    best = attempt(_History())  # 要认的单位都还在场，总是说得通
    plan: list[int] | None = [] if best[1].sizes else None
    tried, work = 1, best[1].work
    while plan is not None and best[0] > cost(totals[0]):
        if tried == HISTORY_LIMIT or work > WORK_LIMIT:
            best = attempt(_History(best[1].plan, best[1].guided, capped=True))
            break
        found = attempt(_History(plan, guided=True))
        if found[3] is not None and found[0] < best[0]:
            best = found
        plan, tried, work = found[1].following(), tried + 1, work + found[1].work
    for total, part in zip(totals, best[2]):
        total.update(part)
    return best[3]


def _compare_actions(
    draft: dict[str, Any],
    reference: dict[str, Any],
    protocol: CopilotProtocol,
    units: Collection[str],
    skill_less: Collection[str],
    self_triggered: Mapping[str, Collection[int]],
    tool: list[_ToolDeploy],
    ref: list[_RefDeploy],
    alignment: _DeployAlignment,
    totals: tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], dict[str, int]],
    stops: Collection[int],
    releases: Mapping[str, tuple[int | None, bool | None]],
    unverifiable: Collection[str],
    history: _History,
) -> dict[str, Any] | None:
    """部署以外的动作的比较，以及漏掉和多出的部署的计分；返回要并入比较结果的部分。totals 是（各字段的计数，部署顺序按成因
    拆开的计数，参照无法核对的字段数），结果加到里面。

    人写作业有、草稿里没有的动作：草稿在对应的间隙（前后对应上的动作之间）里有核对型待确认项时计“待确认且候选中有
    正确值”，否则计静默错误。草稿多出的动作：有带删除候选的操作型待确认项指向它时计“待确认且候选中有正确值”，否则计
    静默错误；多出的子弹时间后面的动作也是选“删除”就去掉的（多出、带删除候选，或部署对应选定删除的部署）时，定稿
    跟着删除这个子弹时间，同样计“待确认且候选中有正确值”。即时还是择时、技能和撤退与部署之间的先后只记录，不计分。
    stops 是人写作业里提前结束技能的技能动作，releases 是清单标注的释放。技能、撤退、子弹时间和技能用法的对应，以及人写作业里
    参照无法核对（unverifiable）的动作算作草稿的哪个动作，由 _Allocator 一起决定；草稿里没有时不算漏掉。人写作业的动作按 history
    这一种说法认目标，说不通时返回 None。"""
    counts, breakdown, blind_counts = totals
    copilot = draft["copilot"]
    tool_actions, ref_actions = copilot["actions"], reference["actions"]
    fields = {p["pointer"]: p for p in draft["pending"] if p["kind"] == FIELD}
    reviews = [int(p["pointer"].rsplit("/", 1)[1]) for p in draft["pending"] if p["kind"] == REVIEW]

    def tool_options(pointer: str, value: Any) -> tuple[list[Any], list[Any] | None]:
        item = fields.get(pointer)
        if item is None:
            return [value], None
        candidates = [c["value"] for c in item["candidates"]]
        return [value, *candidates], candidates

    def ref_options(pointer: str, value: Any) -> tuple[list[Any], list[Any] | None]:
        return [value], None

    pairs = alignment.pairs or []
    tool_pair = dict(pairs)
    # 人写作业各次部署的名字和类别；名字参照无法核对时，对应上的部署按草稿写的认，两边都用这一个
    known = [(r.operator, r.is_operator) for r in ref]
    for i, j in pairs:
        if ref[j].operator is None:
            known[j] = tool[i].operator.value, tool[i].kind.value == UnitKind.OPERATOR
    tool_units: list[_Unit | None] = []
    removed: set[int] = set()  # 选“删除”就去掉的草稿动作（下标）
    for i, t in enumerate(tool):
        written = t.operator.value, t.kind.value == UnitKind.OPERATOR
        if i in tool_pair:
            j = tool_pair[i]
            # 部署格列为待确认项：记下用户改对以后的格子（人写作业的格子）和它在不在候选里；参照无法核对时格子无从得知，
            # 只知道正确值不能算在候选里
            fix, location = None, ref[j].location
            if t.location.pending is not None:
                cands = [c["value"] for c in t.location.pending["candidates"]]
                fix = (None, False) if location is None else (tuple(location), location in cands)
            tool_units.append(_Unit(*written, ("pair", j), known[j], fix))
        elif alignment.pairs is not None and t.deletable:
            tool_units.append(None)  # 部署对应选定删除这次部署（选“删除”），不上场
            removed.add(t.action)
        else:
            tool_units.append(_Unit(*written, ("unit", *written), written))
    ref_units: list[_Unit | None] = []
    for j, who in enumerate(known):
        # 名字参照无法核对、又没有对应上的部署，标识里不写类别，和草稿的任何单位都不同
        alone = "unit", who[0], None if who[0] is None else who[1]
        ref_units.append(_Unit(*who, ("pair", j) if j in tool_pair.values() else alone, who))
    tool_operators = {o.get("name") for o in copilot["opers"]}
    tool_acts, tool_other = _walk(
        tool_actions, protocol, units, tool_operators, tool_units, tool_options, _deletable(draft), _History()
    )
    if history.guided:
        history.departures = {act.top: act.index for act in tool_acts[RETREAT]}
    ref_acts, ref_other = _walk(
        ref_actions, protocol, units, operator_entries(reference), ref_units, ref_options, (), history, unverifiable
    )
    if not history.valid:
        return None
    ordered: dict[str, list[tuple[int, int]]] = {}
    moved: dict[str, list[tuple[int, int]]] = {}
    tool_stops = {int(p.rsplit("/", 1)[1]) for p in draft.get("skill_stops", [])}
    # 技能动作里，提前结束技能只和提前结束技能对应，释放只和释放对应
    members = [
        (
            [i for i, a in enumerate(tool_acts[SKILL]) if (a.index in tool_stops) == stop],
            [j for j, a in enumerate(ref_acts[SKILL]) if (a.index in stops) == stop],
        )
        for stop in (False, True)
    ]
    members.append((list(range(len(tool_acts[RETREAT]))), list(range(len(ref_acts[RETREAT])))))
    everything = list(range(len(tool_acts[SET_UNIT_LOCATION]))), list(range(len(ref_acts[SET_UNIT_LOCATION])))
    for kind, (tool_ids, ref_ids) in zip((*GROUPS, SET_UNIT_LOCATION), [*members, everything]):
        clear = [j for j in ref_ids if not ref_acts[kind][j].blind]
        kept, shifted = _match_targets([tool_acts[kind][i] for i in tool_ids], [ref_acts[kind][j] for j in clear])
        ordered.setdefault(kind, []).extend((tool_ids[a], clear[b]) for a, b in kept)
        moved.setdefault(kind, []).extend((tool_ids[a], clear[b]) for a, b in shifted)
    marked = {("op", name) for name in _marked_operators(reference, unverifiable, "skill_usage")}
    marked |= {act.subject for act in ref_acts[SKILL_USAGE] if act.blind and act.subject is not None}
    for kind, field in ((SKILL, "skill_action"), (RETREAT, "retreat"), (BULLET_TIME, "bullet_time")):
        blind_counts[field] = sum(act.blind > 0 for act in ref_acts[kind])
    blind_counts["skill_usage"] = len(marked)

    def checked(index: int, matched: list[tuple[int, int]]) -> bool:
        """草稿在人写作业第 index 个动作所在的间隙里有核对型待确认项（/actions/N 指从 0 数的第 N 个动作之前）。间隙从前面对应上的
        动作（matched，按先后对应上的动作的下标对）在草稿里最靠后的位置，到后面对应上的动作在草稿里最靠前的位置；对应上的
        动作交叉时（前者不在后者之前），草稿里没有能补上这个动作的间隙。"""
        low = max((t for t, r in matched if r < index), default=-1)
        high = min((t for t, r in matched if r > index), default=len(tool_actions))
        return low < high and any(low < n <= high for n in reviews)

    # 定稿删除一个动作时，写在它前面的子弹时间跟着删除
    follows = {
        int(b["pointer"].rsplit("/", 1)[1]): int(b["next"].rsplit("/", 1)[1]) for b in draft.get("bullet_times", [])
    }
    placed = [(tool[i].action, ref[j].action) for i, j in pairs]
    usages = _usages(
        copilot,
        reference,
        tool,
        ref,
        (tool_acts, ref_acts),
        (tool_options, ref_options),
        skill_less,
        self_triggered,
        (tool_stops, stops),
        _release_events(draft, tool, ref, tool_pair),
        releases,
        tool_pair,
        marked,
    )
    allocator = _Allocator(
        (tool_acts, ref_acts),
        members,
        {kind: ordered[kind] + moved[kind] for kind in (SKILL, RETREAT)},
        tool_pair,
        known,
        usages,
        releases,
        follows,
        removed | {tool[i].action for i in alignment.extra if tool[i].deletable},
        lambda index: checked(index, placed),
    )
    plan = allocator.solve()
    plan, history.work = replace(plan, capped=plan.capped or history.capped), allocator.work
    for kind in (SKILL, RETREAT):
        chosen = set(plan.clear[kind])
        if not chosen <= set(ordered[kind] + moved[kind]):
            # 有标注时重新对应过：先后不交叉的最多的一组算按先后对应
            sizes = len(tool_acts[kind]), len(ref_acts[kind])
            ordered[kind] = _align(*sizes, lambda i, j: (1,) if (i, j) in chosen else None, 1)  # noqa: B023
            moved[kind] = sorted(chosen - set(ordered[kind]))
        # 技能用法选定删除的技能动作按多出计分，后面的子弹时间、间隙都按解除对应以后算
        for matches in (ordered, moved):
            matches[kind] = [pair for pair in matches[kind] if pair in chosen]
    usage = _usage_rows(usages, plan, ref)
    for entry in usage:
        if entry["result"] in CATEGORIES:
            counts["skill_usage"][entry["result"]] += 1

    def folded(subject: tuple[Any, ...]) -> tuple[str, str]:
        """归入这个对象的技能用法的技能动作的结果和说明。"""
        if subject not in plan.verdicts:
            return NOT_COMPARED, BLIND_USAGE_NOTE
        undetermined = plan.verdicts[subject][0].result == UNDETERMINED
        return NORMALIZED, UNDETERMINED_NOTE if undetermined else NORMALIZED_NOTE

    # 子弹时间按写在哪个动作前对应：两边紧接着的动作是对应上的同一对动作，而且对象对得上（_same_target）。
    counterpart: dict[Any, tuple[str, int]] = {(DEPLOY, i): (DEPLOY, j) for i, j in pairs}
    for kind in (SKILL, RETREAT):
        counterpart.update({(kind, i): (kind, j) for i, j in plan.clear[kind] + plan.marks[kind]})
    ref_bullets = {a.attach: j for j, a in enumerate(ref_acts[BULLET_TIME]) if a.attach is not None and not a.blind}
    bullet_pairs = []
    for i, act in enumerate(tool_acts[BULLET_TIME]):
        j = ref_bullets.get(counterpart.get(act.attach))
        if j is not None and _same_target(act, ref_acts[BULLET_TIME][j]):
            bullet_pairs.append((i, j))

    # 按先后对应上的动作（下标对），用来找漏掉的动作在草稿里对应的间隙。
    matched = list(placed)
    for kind in (SKILL, RETREAT, SET_UNIT_LOCATION):
        matched += [(tool_acts[kind][i].index, ref_acts[kind][j].index) for i, j in ordered[kind]]
    matched += [(tool_acts[BULLET_TIME][i].index, ref_acts[BULLET_TIME][j].index) for i, j in bullet_pairs]

    positions: list[dict[str, Any]] = []

    def record(kind: str, field: str, tool_index: int | None, ref_index: int | None, result: str, note: str) -> None:
        entry: dict[str, Any] = {"type": kind, "tool_action": tool_index, "reference_action": ref_index}
        entry["result"] = result
        if tool_index is not None and ref_index is not None and result != NOT_COMPARED:
            entry["timing"] = {"tool": _timing(tool_actions[tool_index]), "reference": _timing(ref_actions[ref_index])}
        if plan.capped and result == SILENT_ERROR and kind in plan.marks:
            note = "；".join(filter(None, (note, CAPPED_NOTE)))
        if note:
            entry["note"] = note
        positions.append(entry)
        if result in CATEGORIES:
            counts[field][result] += 1

    def missing(kind: str, field: str, ref_index: int) -> None:
        found = checked(ref_index, matched)
        record(kind, field, None, ref_index, PENDING_HIT if found else SILENT_ERROR, MISSING_NOTE)

    def extra(kind: str, field: str, tool_index: int, deletable: bool) -> None:
        if deletable:
            removed.add(tool_index)
        record(kind, field, tool_index, None, PENDING_HIT if deletable else SILENT_ERROR, EXTRA_NOTE)

    # 漏掉和多出的部署名字、类别和格子都相同时是同一次部署换了先后，两项都算先后不同
    swapped_tool: set[int] = set()
    swapped_ref: set[int] = set()
    for j in alignment.missing:
        i = next((i for i in alignment.extra if i not in swapped_tool and _same_deploy(tool[i], ref[j])), None)
        if i is not None:
            swapped_tool.add(i)
            swapped_ref.add(j)

    def sort_order(part: str) -> None:
        """把刚记下的漏掉或多出的部署计入部署顺序拆开的计数。"""
        positions[-1]["order_part"] = part
        breakdown[part][positions[-1]["result"]] += 1

    for j in alignment.missing:
        missing(DEPLOY, "order", ref[j].action)
        sort_order(REORDERED if j in swapped_ref else MISSING)
    for i in alignment.extra:
        extra(DEPLOY, "order", tool[i].action, tool[i].deletable)
        sort_order(REORDERED if i in swapped_tool else EXTRA)
    reordered = 0
    for kind, field in ((SKILL, "skill_action"), (RETREAT, "retreat"), (SET_UNIT_LOCATION, "set_unit_location")):
        tool_kind, ref_kind = tool_acts[kind], ref_acts[kind]
        for i, j in ordered[kind] + moved[kind]:
            t, r = tool_kind[i], ref_kind[j]
            result = _moved_result(t, r) if kind == SET_UNIT_LOCATION else _paired_result(t, r)
            shifted = (i, j) in moved[kind] or t.anchor != r.anchor
            reordered += shifted
            record(kind, field, t.index, r.index, result, REORDERED_NOTE if shifted else "")
        unsure = plan.marks.get(kind, [])
        for i, j in unsure:
            record(kind, field, tool_kind[i].index, ref_kind[j].index, NOT_COMPARED, BLIND_PAIR_NOTE)
        used_tool = {i for i, _ in ordered[kind] + moved[kind] + unsure}
        used_ref = {j for _, j in ordered[kind] + moved[kind] + unsure}
        for i, t in enumerate(tool_kind):
            if i in used_tool:
                continue
            if kind == SKILL and i in plan.free:
                record(kind, field, t.index, None, *folded(plan.free[i]))
            else:
                extra(kind, field, t.index, t.deletable)
        for j, r in enumerate(ref_kind):
            if j in used_ref:
                continue
            if r.blind:
                record(kind, field, None, r.index, NOT_COMPARED, BLIND_MISSING_NOTE)
            elif kind == SKILL and j in plan.covered:
                record(kind, field, None, r.index, *folded(next(s for s, ids in plan.releases.items() if j in ids)))
            else:
                missing(kind, field, r.index)
    for i, j in bullet_pairs:
        t, r = tool_acts[BULLET_TIME][i], ref_acts[BULLET_TIME][j]
        record(BULLET_TIME, "bullet_time", t.index, r.index, _paired_result(t, r), "")
    paired_bullets = {i for i, _ in bullet_pairs}, {j for _, j in bullet_pairs}
    spare = {
        i: act.deletable or follows.get(act.index) in removed
        for i, act in enumerate(tool_acts[BULLET_TIME])
        if i not in paired_bullets[0]
    }
    unsure = plan.marks[BULLET_TIME]
    for i, j in unsure:
        tool_index, ref_index = tool_acts[BULLET_TIME][i].index, ref_acts[BULLET_TIME][j].index
        record(BULLET_TIME, "bullet_time", tool_index, ref_index, NOT_COMPARED, BLIND_PAIR_NOTE)
        del spare[i]
    for i, deletable in spare.items():
        extra(BULLET_TIME, "bullet_time", tool_acts[BULLET_TIME][i].index, deletable)
    for j, act in enumerate(ref_acts[BULLET_TIME]):
        if j in paired_bullets[1] or j in {b for _, b in unsure}:
            continue
        if act.blind:
            record(BULLET_TIME, "bullet_time", None, act.index, NOT_COMPARED, BLIND_MISSING_NOTE)
        else:
            missing(BULLET_TIME, "bullet_time", act.index)

    timing = [(tool[i].action, ref[j].action) for i, j in pairs]
    timing += [(e["tool_action"], e["reference_action"]) for e in positions if "timing" in e]
    return {
        "actions": {
            side: {DEPLOY: len(deploys), **{kind: len(acts[kind]) for kind in TARGETED}}
            for side, deploys, acts in (("tool", tool, tool_acts), ("reference", ref, ref_acts))
        },
        "other_actions": {"tool": dict(sorted(tool_other.items())), "reference": dict(sorted(ref_other.items()))},
        "action_positions": positions,
        "skill_usage": usage,
        "undetermined": sum(entry["result"] == UNDETERMINED for entry in usage),
        "timing": {
            "matched": len(timing),
            "immediate_vs_timed": sum(_timed(tool_actions[a]) != _timed(ref_actions[b]) for a, b in timing),
            "reordered": reordered,
        },
    }
