"""比较一份草稿和人写作业。规则见 docs/evaluation.md 的“比较规则”。

比较部署、技能、撤退、子弹时间、设置单位坐标和技能用法，其他动作只计数量。部署按部署顺序一一对应：数量相同时逐位
对应；草稿多出的部署能用删除候选去掉时，用名字和类别判断剩下的部署是否与人写作业一致，留下的名字序列相同的几种删法里
再按格子挑一种；其他情况按名字和类别找对应得最多的一种，漏掉和多出的部署单独计分。技能、撤退和设置单位坐标按目标单位
各自按顺序对应，子弹时间按写在哪个动作前对应，技能用法按干员比较释放效果。部署的可以是干员，也可以是召唤物或关卡装置，
判断规则见 reference_deploys。
"""

from bisect import bisect
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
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

# 比较的字段：部署的干员、几技能、格子、朝向、部署顺序，以及技能动作、撤退、子弹时间、设置单位坐标和技能用法。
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
# 逐位对照里不参加比较的字段：召唤物和关卡装置以及没有技能的干员的几技能，工具有“没有朝向选择界面”证据的部署的朝向，
# 朝向不影响执行（analyze.identity.facing_irrelevant）、工具没有问朝向的干员的朝向，以及参照无法核对（标签更正写了 null）的格子和朝向。
NOT_COMPARED = "not_compared"
# 一边单独写的技能动作，与另一边的技能用法释放效果相同，归入技能用法比较，不单独计分。
NORMALIZED = "normalized"
# 标签更正可以写 null、表示参照无法核对的字段。
UNVERIFIABLE_FIELDS = ("location", "direction")
SYMMETRIC_NOTE = "攻击范围在四个方向旋转下完全相同、技能和天赋也和朝向无关，朝向不影响执行，工具没有问朝向，不比较"

# 时机条件：写了其中任何一个（取值不是“直接执行”的默认值）的动作是择时写法，否则是即时写法。
_TIMING_DEFAULTS = {"kills": 0, "costs": 0, "cost_changes": 0, "cooling": -1, "elapsed_time": 0, "pre_delay": 0}


class InvalidReference(Exception):
    """人写作业的写法不能用来比较；消息是给用户看的原因。"""


@dataclass(frozen=True)
class _RefDeploy:
    action: int  # 在人写作业 actions 里的下标
    operator: str  # 部署名：干员、召唤物或关卡装置的名字
    skill: int | None  # 召唤物和关卡装置没有几技能（None）；没有技能的干员是 0
    location: list[int] | None  # None：参照无法核对
    direction: str | None  # 协议里的英文写法；召唤物和关卡装置没写或写 null 时是 "None"；None：参照无法核对

    @property
    def is_operator(self) -> bool:
        return self.skill is not None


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
    unverifiable 是标签更正写了 null 的位置（JSON Pointer）：这些部署的格子或朝向是 null 时，记为参照无法核对；
    其他部署照常要求写了格子。"""
    if not isinstance(copilot, dict) or not isinstance(copilot.get("actions"), list):
        raise InvalidReference("不是作业：没有动作列表 actions")
    opers = operator_entries(copilot)
    groups = _group_names(copilot)
    ambiguous = _ambiguous_members(copilot)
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
        if not isinstance(name, str) or not name.strip():
            raise InvalidReference(f"{where} 没有写部署的名字 name：{name!r}")
        if name in ambiguous:
            raise InvalidReference(
                f"{where} 部署的 {name} 不在干员表 opers 里，又出现在几个干员组里、几技能或技能用法不同，"
                "定不下用哪一条；用标签更正把实际上场的那一条写进干员表，或者把干员组里的条目更正一致"
            )
        oper = opers.get(name)
        is_operator = role_profession(action.get("role")) is not None or (name not in units and oper is not None)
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
            elif not (is_int(skill) and 1 <= skill <= 3):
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
            direction = NO_DIRECTION  # 召唤物和关卡装置的部署常常不写朝向，按“无”比较
        elif not isinstance(direction, str) or direction not in protocol.directions:
            raise InvalidReference(f"{where} 的朝向 direction 不认识：{direction!r}")
        else:
            direction = protocol.directions[direction]
        deploys.append(_RefDeploy(i, name, skill, location, direction))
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
    members: list[Any] = []
    if isinstance(copilot, dict):
        if isinstance(copilot.get("opers"), list):
            members += copilot["opers"]
        for group in copilot.get("groups") or []:
            if isinstance(group, dict) and isinstance(group.get("opers"), list):
                members += group["opers"]
    return [oper for oper in members if isinstance(oper, dict) and isinstance(oper.get("name"), str)]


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
    check_structure(copilot, protocol)
    deploys = reference_deploys(copilot, protocol, units, skill_less, unverifiable)
    _check_targeted(copilot, protocol)
    return deploys


def check_structure(copilot: Any, protocol: CopilotProtocol) -> None:
    """人写作业的结构和字段类型不符合作业协议时抛 InvalidReference，列出动作下标和字段（draft.protocol 的
    check_human_copilot）。要在按干员表、动作取召唤物名之类的信息之前做。"""
    issues = check_human_copilot(copilot, protocol)
    if issues:
        more = f"（另有 {len(issues) - 3} 处）" if len(issues) > 3 else ""
        raise InvalidReference("不符合作业协议：" + "；".join(issues[:3]) + more)


def _check_targeted(copilot: dict[str, Any], protocol: CopilotProtocol) -> None:
    """技能、撤退、子弹时间和技能用法动作要写目标（name 或 location），目标不能是干员组；技能用法动作和干员条目的
    技能用法要在协议的取值范围内。"""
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
        if name is None and location is None:
            raise InvalidReference(f"{where} 的 {kind} 动作没有写目标：name 和 location 都没有")
        if kind == SKILL_USAGE:
            _check_usage(where, action, required=True)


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
        """名字和类别的最高候选或待确认候选里，包含人写作业的值；不看格子。名字没有读出来的部署和任何单位都对得上。"""
        if self.name_unknown:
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
    """读出来的名字（按先后）都在人写作业里，却不能按同样的先后在人写作业里依次找到：有两个名字的先后颠倒了。"""
    if not Counter(known) <= Counter(truths):
        return False
    rest = iter(truths)
    return not all(name in rest for name in known)


def _deletions(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> tuple[int, bool, list[int]]:
    """从带删除候选的部署里删掉一部分，使剩下的部署逐位与人写作业一致（_ToolDeploy.consistent）的删法。

    留下的名字序列相同的删法算一种；名字没有读出来的部署按它对上的人写作业名字计入名字序列。只有一种名字序列、
    但名字没读出来的部署在不同删法里对上的位置不同时，歧义只来自读不出的名字。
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
                    resolved = r.operator if t.name is None else t.name
                    score = (known + (t.name is not None), placed + hit)
                    put(after[j + 1], (*names, resolved), [(*raw, t.name) for raw in raws], score, deleted)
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
    results: list[str]  # 部署顺序字段的结果；missing、extra 里的部署另外计分
    note: str
    pairs: list[tuple[int, int]] | None  # 对应上的部署（草稿里的序号，人写作业里的序号）；None 表示部署对应不上
    missing: list[int]  # 人写作业有、草稿里没有的部署（人写作业里的序号）
    extra: list[int]  # 草稿多出、人写作业没有的部署（草稿里的序号）


def _order(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> _DeployAlignment:
    """部署顺序字段的结果、说明，以及部署的对应。

    只按名字和类别比较，格子错误只算在“格子”里。名字没有读出来的部署和任何单位都对得上，但部署顺序因此最多算待确认。
    数量相同，或草稿多出的部署能用删除候选去掉时，逐位对应；否则见 _realign。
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
            return _DeployAlignment(
                [SILENT_ERROR], "读出来的名字都在人写作业里，但先后与人写作业不同", positional, [], []
            )
        if not deletable:
            results = [PENDING_MISS for t in tool if t.name_unknown]
            return _DeployAlignment(results or [CORRECT], unknown(list(range(n))), positional, [], [])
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
            PENDING_MISS if (t.name_unknown and i not in deleted) or ways != 1 else PENDING_HIT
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
    return _DeployAlignment([SILENT_ERROR], note, positional if n == m else None, [], [])


def _realign(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> _DeployAlignment:
    """部署数量对不上、又不能只用删除候选补齐时，按名字和类别（_ToolDeploy.consistent）按先后找对应：对应上的最多，
    其次多出的部署里不带删除候选的最少，再其次名字读出来的、格子也对得上的最多。对应上的部署照常比较其他字段，
    名字没有读出来的在部署顺序上计“待确认但候选中没有正确值”；漏掉和多出的部署在 compare 里计分。"""
    n, m = len(tool), len(ref)

    def pair(i: int, j: int) -> tuple[int, ...] | None:
        t, r = tool[i], ref[j]
        if not t.consistent(r):
            return None
        return 1, 0, t.name is not None, r.location is None or r.location in t.location.options()

    pairs = _align(n, m, pair, 4, lambda i: (0, -(not tool[i].deletable), 0, 0))
    matched_tool, matched_ref = {i for i, _ in pairs}, {j for _, j in pairs}
    missing = [j for j in range(m) if j not in matched_ref]
    extra = [i for i in range(n) if i not in matched_tool]
    note = f"部署数量对不上：工具 {n} 个，人写作业 {m} 个；按名字和类别按先后对应上 {len(pairs)} 个"
    if missing:
        note += "，人写作业有、草稿里没有的动作下标 " + "、".join(str(ref[j].action) for j in missing)
    if extra:
        note += "，草稿多出的动作下标 " + "、".join(str(tool[i].action) for i in extra)
    unread = [str(tool[i].action) for i, _ in pairs if tool[i].name_unknown]
    if unread:
        note += f"；名字没有读出来的部署（动作下标 {'、'.join(unread)}）按和人写作业对得上处理"
    return _DeployAlignment([PENDING_MISS] * len(unread), note, pairs, missing, extra)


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
) -> dict[str, Any]:
    """返回 JSON 结构的比较结果：各字段四类计数，部署的逐位对照，其他动作的对照和技能用法的对照。
    units、skill_less、unverifiable 见 reference_deploys；symmetric 是人写作业里朝向不影响执行的干员
    （analyze.identity.symmetric_operators）；self_triggered 是干员名到它的自动触发和被动技能（几技能）的映射
    （evaluate.manifest.self_triggered_skills），见 _usage；stops 是人写作业里表示提前结束技能的技能动作的下标（清单的
    skill_stops 标注），草稿一边取草稿的 skill_stops；releases 是干员名到（视频里放了几次技能，有没有好了却放着不用）的
    标注（清单的 skill_releases），看不清的一项是 None，见 _same_battle。
    人写作业不能用来比较时抛 InvalidReference（见 check_reference）。"""
    ref = check_reference(reference, protocol, units, skill_less, unverifiable)
    tool = _tool_deploys(draft, protocol)
    counts = {f: dict.fromkeys(CATEGORIES, 0) for f in FIELDS}
    alignment = _order(tool, ref)
    for category in alignment.results:
        counts["order"][category] += 1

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
        named = _judge(t.operator, r.operator)
        operator = named if t.name_unknown else _worst(named, _judge(t.kind, r.is_operator, is_operator))
        if not r.is_operator:
            skill = NOT_COMPARED  # 召唤物和关卡装置没有几技能
        elif r.skill == 0:
            skill = NOT_COMPARED  # 没有技能的干员
        elif t.name_unknown:
            # 名字没有读出来：几技能由用户定稿时在干员表里补上，工具没有写下值，算待确认、候选里没有正确值。
            skill = PENDING_MISS
        elif t.skill is None:
            # 草稿的干员表里没有这个名字（认成了召唤物、关卡装置）时，也就没有几技能的值和待确认项。
            skill = SILENT_ERROR
        else:
            skill = _judge(t.skill, r.skill)
        symmetric_here = (
            r.is_operator
            and r.operator in symmetric
            and t.operator.value == r.operator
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
        entry["operator"]["reference_kind"] = UnitKind.OPERATOR.value if r.is_operator else "summon_or_device"
        if facing == NOT_COMPARED and symmetric_here and r.direction is not None:
            entry["direction"]["note"] = SYMMETRIC_NOTE
        # 即时还是择时只记录，不计分。
        tool_timing = _timing(draft["copilot"]["actions"][t.action])
        entry["timing"] = {"tool": tool_timing, "reference": _timing(reference["actions"][r.action])}
        positions.append(entry)
    return {
        "deploys": {"tool": len(tool), "reference": len(ref)},
        "compared": alignment.pairs is not None,
        "order_note": alignment.note,
        "fields": counts,
        "direction_not_compared": no_direction_ui,
        "direction_symmetric": direction_symmetric,
        # 参照无法核对的字段：按人写作业的全部部署计，部署对应不上时这些字段同样没有比较。
        "reference_unverifiable": {f: sum(getattr(r, f) is None for r in ref) for f in UNVERIFIABLE_FIELDS},
        "positions": positions,
        **_compare_actions(
            draft,
            reference,
            protocol,
            units,
            skill_less,
            self_triggered or {},
            tool,
            ref,
            alignment,
            counts,
            stops,
            releases or {},
        ),
    }


MISSING_NOTE = "人写作业有、草稿里没有"
EXTRA_NOTE = "草稿多出、人写作业没有"
REORDERED_NOTE = "与部署之间的先后和人写作业不同，只记录"
NORMALIZED_NOTE = "与另一边的技能用法释放效果相同，归入技能用法比较"
UNDETERMINED_NOTE = "和另一边的技能用法是同一批释放，归入技能用法的未定"
DELETION_NOTE = "给带删除候选的技能动作选“删除”以后"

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
) -> tuple[dict[str, list[_Act]], Counter[str]]:
    """按先后走一遍动作列表，记下场上有哪些单位、各在哪一格，认出技能、撤退、子弹时间、技能用法和设置单位坐标动作的目标
    （见 _resolve；设置单位坐标动作的 location 是改到的格子，目标只按名字认）；撤退的单位离开场上，设置单位坐标动作改单位
    所在的格子。其他类型的动作只计数量。deploys 是各次部署放上场的单位，None 表示部署对应选定删除的部署，不上场。"""
    acts: dict[str, list[_Act]] = {kind: [] for kind in TARGETED}
    others: Counter[str] = Counter()
    field: list[list[Any]] = []  # 场上的单位：[单位, 格子]
    placed = 0
    anchor = None  # 前面最近一次上场的部署的单位标识
    for i, action in enumerate(actions):
        kind = action_type(action, protocol)
        if kind == DEPLOY:
            unit = deploys[placed]
            if unit is not None:
                field.append([unit, action.get("location")])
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

        def resolve(name: Any, location: Any) -> tuple[tuple[Any, ...] | None, _Unit | None]:
            return _resolve(field, units, operators, role, name, location)  # noqa: B023

        top, unit = resolve(names[0], targets[0])
        keys = {resolve(n, loc)[0] for n in names for loc in targets}
        # 部署格列为待确认项的单位：按用户改对部署格以后认出的目标也算可能的目标（见 _fixed）
        fixes = {} if moving else {tuple(loc): f for loc in locations if (f := _fixed(field, loc)) is not None}
        keys |= {key for key, _ in fixes.values()}
        fix = fixes.get(tuple(locations[0])) if not moving and is_location(locations[0]) else None
        pending = name_candidates is not None or (location_candidates is not None and not moving)
        hits = set()
        if pending:
            hit_names = names[:1] if name_candidates is None else name_candidates
            hit_locations = targets[:1] if location_candidates is None or moving else location_candidates
            hits = {resolve(n, loc)[0] for n in hit_names for loc in hit_locations}
            hits |= {f[0] for loc in hit_locations if is_location(loc) and (f := fixes.get(tuple(loc))) and f[1]}
        labels = {_label(*resolve(n, loc)) for n in names for loc in targets}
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
            )
        )
        if kind == RETREAT and unit is not None:
            field[:] = [entry for entry in field if entry[0] is not unit]
        if moving and unit is not None:
            for entry in field:
                if entry[0] is unit:
                    entry[1] = locations[0]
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


def _match_targets(tool: list[_Act], ref: list[_Act]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """技能或撤退动作的对应：先按先后对应目标相同的动作；目标列为待确认项、候选里又没有人写作业的目标的草稿动作，在剩下
    的位置上也可以和人写作业的动作占位对应。对应得一样多时优先前面最近一次部署也相同的，再优先把带删除候选的草稿动作
    当作多出。剩下的动作里目标相同的再依次配对，这些动作和其他动作的先后与人写作业不同。最后去掉对象对不上
    （_same_target）的占位对应：两边各按漏掉、多出计分，其余对应（包括目标相同的）不因此改变。
    返回（按先后对应的，先后不同的）。"""

    def pair(i: int, j: int) -> tuple[int, ...] | None:
        t, r = tool[i], ref[j]
        anchor = int(t.anchor == r.anchor)
        if r.top in t.keys:
            return 1, 0, anchor, 0
        return (0, 1, anchor, 0) if t.pending else None

    ordered = _align(len(tool), len(ref), pair, 4, lambda i: (0, 0, 0, int(tool[i].deletable)))
    used_tool, used_ref = {i for i, _ in ordered}, {j for _, j in ordered}
    moved = []
    for j, r in enumerate(ref):
        if j in used_ref:
            continue
        candidates = [i for i, t in enumerate(tool) if i not in used_tool and r.top in t.keys]
        if candidates:
            i = min(candidates, key=lambda i: tool[i].deletable)
            used_tool.add(i)
            moved.append((i, j))
    kept = [(i, j) for i, j in ordered if ref[j].top in tool[i].keys or _same_target(tool[i], ref[j])]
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
    """释放效果相同：段数相同，每一段在执行上相同（draft.usage.same_release）。只用于列为待确认项的技能用法：候选之间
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
    另一个没有对应上的部署换着对应，以及没有对应上、名字或类别待确认或者带删除候选的部署。"""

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
        if t.name_unknown or not t.consistent(r) or swappable:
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


def _usage(
    copilot: dict[str, Any],
    reference: dict[str, Any],
    tool: list[_ToolDeploy],
    ref: list[_RefDeploy],
    acts: tuple[dict[str, list[_Act]], dict[str, list[_Act]]],
    skill_pairs: list[tuple[int, int]],
    options: tuple[Options, Options],
    skill_less: Collection[str],
    self_triggered: Mapping[str, Collection[int]],
    stops: tuple[Collection[int], Collection[int]],
    events: Mapping[tuple[Any, ...], list[dict[str, Any]]],
    releases: Mapping[str, tuple[int | None, bool | None]],
) -> tuple[list[dict[str, Any]], dict[int, str], dict[int, str], set[int]]:
    """技能用法按对象比较释放效果，返回（逐个对象的结果，归入技能用法的草稿技能动作，归入技能用法的人写作业技能动作，要解除
    对应的草稿技能动作）；归入的技能动作带说明。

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
    技能动作也归入技能用法。"""
    tool_acts, ref_acts = acts
    tool_options, ref_options = options
    tool_index: dict[Any, int] = {}
    for j, oper in enumerate(copilot["opers"]):
        tool_index.setdefault(oper.get("name"), j)
    tool_operators = {t.operator.value for t in tool if t.kind.value == UnitKind.OPERATOR}
    entries = operator_entries(reference)
    Phases = dict[Any, list[tuple[int, _Phase]]]
    phases: tuple[Phases, Phases] = (defaultdict(list), defaultdict(list))
    subjects: list[tuple[Any, ...]] = []
    for name in dict.fromkeys(r.operator for r in ref if r.is_operator and r.operator not in skill_less):
        if name in tool_operators and name in tool_index:
            j = tool_index[name]
            subjects.append(("op", name))
            phases[0][("op", name)].append((-1, _phase(tool_options, f"/opers/{j}", copilot["opers"][j])))
            phases[1][("op", name)].append((-1, _phase(ref_options, "", entries[name])))
    compared_operators = set(subjects)
    for side, side_acts in enumerate((tool_acts, ref_acts)):
        for act in side_acts[SKILL_USAGE]:
            if act.subject is None or act.subject[0] == "op" and act.subject not in compared_operators:
                continue
            phases[side][act.subject].append((act.index, act.usage))
            if act.subject not in subjects:
                subjects.append(act.subject)
    # 这个对象上的技能动作（提前结束的除外）：全部的下标，和没有对应上的（在这一类动作里的序号, 在动作列表里的下标）
    Skills = dict[Any, list[tuple[int, int]]]
    every: tuple[Skills, Skills] = (defaultdict(list), defaultdict(list))
    unmatched: tuple[Skills, Skills] = (defaultdict(list), defaultdict(list))
    for side, side_acts in enumerate((tool_acts, ref_acts)):
        used = {pair[side] for pair in skill_pairs}
        for k, act in enumerate(side_acts[SKILL]):
            if act.index in stops[side]:
                continue
            every[side][act.subject].append((k, act.index))
            if k not in used:
                unmatched[side][act.subject].append((k, act.index))
    results: list[dict[str, Any]] = []
    absorbed_tool: dict[int, str] = {}
    absorbed_ref: dict[int, str] = {}
    unpaired: set[int] = set()
    for subject in subjects:
        tool_phases, extra, missing = phases[0][subject], unmatched[0][subject], unmatched[1][subject]
        reference_auto = _effect(phases[1][subject], [])[0]
        reference_all = _effect(phases[1][subject], [index for _, index in every[1][subject]])[0]
        explicit = [index for _, index in every[0][subject]]
        pending = any(p.pending for _, p in tool_phases)
        note, verified = "", None
        deleted: tuple[int, ...] = ()  # 选“删除”才和人写作业一致的草稿技能动作
        if subject[0] == "op" and _unprompted(subject[1], copilot, tool_index, entries, self_triggered):
            # 两边用的是同一个自动触发或被动技能：MAA 不会去点它，技能用法写什么、写没写技能动作，效果都一样。
            absorbed, note = True, UNPROMPTED_NOTE
            result = PENDING_HIT if pending else CORRECT
        elif pending:
            absorbed = any(_same_effect(v, reference_all) for v in _effect(tool_phases, explicit))
            same = absorbed or any(_same_effect(v, reference_auto) for v in _effect(tool_phases, []))
            result = PENDING_HIT if same else PENDING_MISS
        else:
            noted = releases.get(subject[1]) if subject[0] == "op" else None
            seen = events.get(subject, [])
            result, note, verified = _judge_release(_effect(tool_phases, explicit)[0], reference_all, noted, seen)
            absorbed = result != SILENT_ERROR
            if not absorbed and _effect(tool_phases, [])[0] == reference_auto:
                result = CORRECT
            elif not absorbed:
                paired = set(explicit) - {index for _, index in extra}
                deletable = [tool_acts[SKILL][k].index for k, _ in every[0][subject] if tool_acts[SKILL][k].deletable]
                for removed in _skill_deletions([pos for pos, _ in tool_phases], deletable, paired):
                    kept = [index for index in explicit if index not in removed]
                    found, reason, checked = _judge_release(_effect(tool_phases, kept)[0], reference_all, noted, seen)
                    if found != SILENT_ERROR:
                        result = PENDING_HIT if found == CORRECT else found
                        note = DELETION_NOTE + (f"：{reason}" if reason else "和人写作业的释放相同")
                        absorbed, deleted, verified = True, removed, checked
                        break
        dropped = [
            (i, j)
            for i, j in skill_pairs
            if tool_acts[SKILL][i].index in deleted and ref_acts[SKILL][j].subject == subject
        ]
        unpaired.update(i for i, _ in dropped)
        extra = extra + [(i, tool_acts[SKILL][i].index) for i, _ in dropped]
        missing = missing + [(j, ref_acts[SKILL][j].index) for _, j in dropped]
        gone = [k for k, index in extra if index in deleted]
        if absorbed:
            folded = UNDETERMINED_NOTE if result == UNDETERMINED else NORMALIZED_NOTE
            absorbed_tool.update({k: folded for k, _ in extra if k not in gone})
            absorbed_ref.update({k: folded for k, _ in missing})
        written = None
        if not any(p.value[0] is None for _, p in tool_phases if p.pending):
            written = _segments([(pos, release_effect(*p.value)) for pos, p in tool_phases], [])
        entry = {
            "subject": _subject_label(subject, ref),
            "tool": {"skill_usage": written, "pending": pending, "unmatched_skills": len(extra)},
            "reference": {"skill_usage": reference_auto, "unmatched_skills": len(missing)},
            "result": result,
            "normalized": len(extra) - len(gone) + len(missing) if absorbed else 0,
        }
        if verified is not None:
            entry["verified"] = verified
        if note:
            entry["note"] = note
        results.append(entry)
    return results, absorbed_tool, absorbed_ref, unpaired


UNPROMPTED_NOTE = "两边用的是同一个自动触发或被动技能，MAA 不会点它释放，技能用法写什么效果都一样"


def _unprompted(
    name: str,
    copilot: dict[str, Any],
    tool_index: Mapping[Any, int],
    entries: Mapping[str, dict[str, Any]],
    self_triggered: Mapping[str, Collection[int]],
) -> bool:
    """人写作业里这名干员用的几技能是自动触发或被动技能，草稿干员表里写的（最高候选的）几技能也是这一个。
    两边几技能不同时不归一：几技能的错误或待确认已经计在“几技能”字段，技能用法按写下的值照常比较。"""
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
    counts: dict[str, dict[str, int]],
    stops: Collection[int],
    releases: Mapping[str, tuple[int | None, bool | None]],
) -> dict[str, Any]:
    """部署以外的动作的比较，以及漏掉和多出的部署的计分，结果计入 counts；返回要并入比较结果的部分。

    人写作业有、草稿里没有的动作：草稿在对应的间隙（前后对应上的动作之间）里有核对型待确认项时计“待确认且候选中有
    正确值”，否则计静默错误。草稿多出的动作：有带删除候选的操作型待确认项指向它时计“待确认且候选中有正确值”，否则计
    静默错误；多出的子弹时间后面的动作也是选“删除”就去掉的（多出、带删除候选，或部署对应选定删除的部署）时，定稿
    跟着删除这个子弹时间，同样计“待确认且候选中有正确值”。即时还是择时、技能和撤退与部署之间的先后只记录，不计分。
    stops 是人写作业里提前结束技能的技能动作，releases 是清单标注的释放（见 _usage）。"""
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
    ref_paired = set(tool_pair.values())
    tool_units: list[_Unit | None] = []
    removed: set[int] = set()  # 选“删除”就去掉的草稿动作（下标）
    for i, t in enumerate(tool):
        if alignment.pairs is not None and i not in tool_pair and t.deletable:
            tool_units.append(None)  # 部署对应选定删除这次部署（选“删除”），不上场
            removed.add(t.action)
            continue
        is_operator = t.kind.value == UnitKind.OPERATOR
        if i in tool_pair:
            r = ref[tool_pair[i]]
            # 部署格列为待确认项：记下用户改对以后的格子（人写作业的格子）和它在不在候选里；参照无法核对时格子无从得知，
            # 只知道正确值不能算在候选里
            fix = None
            if t.location.pending is not None:
                cands = [c["value"] for c in t.location.pending["candidates"]]
                fix = (None, False) if r.location is None else (tuple(r.location), r.location in cands)
            unit = _Unit(t.operator.value, is_operator, ("pair", tool_pair[i]), (r.operator, r.is_operator), fix)
        else:
            label = (t.operator.value, is_operator)
            unit = _Unit(t.operator.value, is_operator, ("unit", *label), label)
        tool_units.append(unit)
    ref_units: list[_Unit | None] = [
        _Unit(
            r.operator,
            r.is_operator,
            ("pair", j) if j in ref_paired else ("unit", r.operator, r.is_operator),
            (r.operator, r.is_operator),
        )
        for j, r in enumerate(ref)
    ]
    tool_operators = {o.get("name") for o in copilot["opers"]}
    tool_acts, tool_other = _walk(
        tool_actions, protocol, units, tool_operators, tool_units, tool_options, _deletable(draft)
    )
    ref_acts, ref_other = _walk(ref_actions, protocol, units, operator_entries(reference), ref_units, ref_options, ())
    ordered: dict[str, list[tuple[int, int]]] = {}
    moved: dict[str, list[tuple[int, int]]] = {}
    for kind in (RETREAT, SET_UNIT_LOCATION):
        ordered[kind], moved[kind] = _match_targets(tool_acts[kind], ref_acts[kind])
    tool_stops = {int(p.rsplit("/", 1)[1]) for p in draft.get("skill_stops", [])}
    # 技能动作里，提前结束技能只和提前结束技能对应，释放只和释放对应
    ordered[SKILL], moved[SKILL] = [], []
    for stop in (False, True):
        ti = [i for i, a in enumerate(tool_acts[SKILL]) if (a.index in tool_stops) == stop]
        ri = [j for j, a in enumerate(ref_acts[SKILL]) if (a.index in stops) == stop]
        kept, shifted = _match_targets([tool_acts[SKILL][i] for i in ti], [ref_acts[SKILL][j] for j in ri])
        ordered[SKILL] += [(ti[a], ri[b]) for a, b in kept]
        moved[SKILL] += [(ti[a], ri[b]) for a, b in shifted]
    usage, absorbed_tool, absorbed_ref, unpaired = _usage(
        copilot,
        reference,
        tool,
        ref,
        (tool_acts, ref_acts),
        ordered[SKILL] + moved[SKILL],
        (tool_options, ref_options),
        skill_less,
        self_triggered,
        (tool_stops, stops),
        _release_events(draft, tool, ref, tool_pair),
        releases,
    )
    for entry in usage:
        if entry["result"] in CATEGORIES:
            counts["skill_usage"][entry["result"]] += 1
    # 技能用法选定删除的技能动作按多出计分，后面的子弹时间、间隙都按解除对应以后算
    for matches in (ordered, moved):
        matches[SKILL] = [(i, j) for i, j in matches[SKILL] if i not in unpaired]

    # 子弹时间按写在哪个动作前对应：两边紧接着的动作是对应上的同一对动作，而且对象对得上（_same_target）。
    counterpart: dict[Any, tuple[str, int]] = {(DEPLOY, i): (DEPLOY, j) for i, j in pairs}
    for kind in (SKILL, RETREAT):
        counterpart.update({(kind, i): (kind, j) for i, j in ordered[kind] + moved[kind]})
    ref_bullets: dict[tuple[str, int], int] = {}
    for j, act in enumerate(ref_acts[BULLET_TIME]):
        if act.attach is not None:
            ref_bullets.setdefault(act.attach, j)
    bullet_pairs = []
    for i, act in enumerate(tool_acts[BULLET_TIME]):
        key = counterpart.get(act.attach) if act.attach is not None else None
        j = ref_bullets.get(key) if key is not None else None
        if j is not None and _same_target(act, ref_acts[BULLET_TIME][j]):
            del ref_bullets[key]
            bullet_pairs.append((i, j))

    # 按先后对应上的动作（下标对），用来找漏掉的动作在草稿里对应的间隙。
    matched = [(tool[i].action, ref[j].action) for i, j in pairs]
    for kind in (SKILL, RETREAT, SET_UNIT_LOCATION):
        matched += [(tool_acts[kind][i].index, ref_acts[kind][j].index) for i, j in ordered[kind]]
    matched += [(tool_acts[BULLET_TIME][i].index, ref_acts[BULLET_TIME][j].index) for i, j in bullet_pairs]

    def checked(index: int) -> bool:
        """草稿在人写作业第 index 个动作所在的间隙里有核对型待确认项（/actions/N 指从 0 数的第 N 个动作之前）。间隙从前面对应上的
        动作在草稿里最靠后的位置，到后面对应上的动作在草稿里最靠前的位置；对应上的动作交叉时（前者不在后者之前），
        草稿里没有能补上这个动作的间隙。"""
        low = max((t for t, r in matched if r < index), default=-1)
        high = min((t for t, r in matched if r > index), default=len(tool_actions))
        return low < high and any(low < n <= high for n in reviews)

    positions: list[dict[str, Any]] = []

    def record(kind: str, field: str, tool_index: int | None, ref_index: int | None, result: str, note: str) -> None:
        entry: dict[str, Any] = {"type": kind, "tool_action": tool_index, "reference_action": ref_index}
        entry["result"] = result
        if tool_index is not None and ref_index is not None:
            entry["timing"] = {"tool": _timing(tool_actions[tool_index]), "reference": _timing(ref_actions[ref_index])}
        if note:
            entry["note"] = note
        positions.append(entry)
        if result in CATEGORIES:
            counts[field][result] += 1

    def missing(kind: str, field: str, ref_index: int) -> None:
        record(kind, field, None, ref_index, PENDING_HIT if checked(ref_index) else SILENT_ERROR, MISSING_NOTE)

    def extra(kind: str, field: str, tool_index: int, deletable: bool) -> None:
        if deletable:
            removed.add(tool_index)
        record(kind, field, tool_index, None, PENDING_HIT if deletable else SILENT_ERROR, EXTRA_NOTE)

    for j in alignment.missing:
        missing(DEPLOY, "order", ref[j].action)
    for i in alignment.extra:
        extra(DEPLOY, "order", tool[i].action, tool[i].deletable)
    reordered = 0
    for kind, field in ((SKILL, "skill_action"), (RETREAT, "retreat"), (SET_UNIT_LOCATION, "set_unit_location")):
        tool_kind, ref_kind = tool_acts[kind], ref_acts[kind]
        for i, j in ordered[kind] + moved[kind]:
            t, r = tool_kind[i], ref_kind[j]
            result = _moved_result(t, r) if kind == SET_UNIT_LOCATION else _paired_result(t, r)
            shifted = (i, j) in moved[kind] or t.anchor != r.anchor
            reordered += shifted
            record(kind, field, t.index, r.index, result, REORDERED_NOTE if shifted else "")
        used_tool = {i for i, _ in ordered[kind] + moved[kind]}
        used_ref = {j for _, j in ordered[kind] + moved[kind]}
        for i, t in enumerate(tool_kind):
            if i in used_tool:
                continue
            if kind == SKILL and i in absorbed_tool:
                record(kind, field, t.index, None, NORMALIZED, absorbed_tool[i])
            else:
                extra(kind, field, t.index, t.deletable)
        for j, r in enumerate(ref_kind):
            if j in used_ref:
                continue
            if kind == SKILL and j in absorbed_ref:
                record(kind, field, None, r.index, NORMALIZED, absorbed_ref[j])
            else:
                missing(kind, field, r.index)
    for i, j in bullet_pairs:
        t, r = tool_acts[BULLET_TIME][i], ref_acts[BULLET_TIME][j]
        record(BULLET_TIME, "bullet_time", t.index, r.index, _paired_result(t, r), "")
    paired_bullets = {i for i, _ in bullet_pairs}, {j for _, j in bullet_pairs}
    # 定稿删除一个动作时，写在它前面的子弹时间跟着删除
    follows = {b["pointer"]: int(b["next"].rsplit("/", 1)[1]) for b in draft.get("bullet_times", [])}
    for i, act in enumerate(tool_acts[BULLET_TIME]):
        if i not in paired_bullets[0]:
            deletable = act.deletable or follows.get(f"/actions/{act.index}") in removed
            extra(BULLET_TIME, "bullet_time", act.index, deletable)
    for j, act in enumerate(ref_acts[BULLET_TIME]):
        if j not in paired_bullets[1]:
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
