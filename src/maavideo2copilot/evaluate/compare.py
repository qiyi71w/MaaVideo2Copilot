"""比较一份草稿和人写作业。规则见 docs/evaluation.md 的“比较规则”。

只看两边的部署动作，按部署顺序一一对应；比较的字段本身不用来决定对应关系，只在部署数量对不上、
需要从带删除候选的部署里挑出多出来的那几个时，用名字和类别判断剩下的部署是否与人写作业一致；留下的名字序列
相同的几种删法里，再按格子挑一种。
部署的可以是干员，也可以是召唤物或关卡装置，判断规则见 reference_deploys。
"""

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from maavideo2copilot.draft.format import ACTION, CATEGORY, DELETE, FIELD
from maavideo2copilot.draft.protocol import CopilotProtocol, action_type, is_int, is_location, role_profession
from maavideo2copilot.observation import UnitKind

DEPLOY = "Deploy"
NO_DIRECTION = "None"  # 协议里“无”朝向的英文写法

# 比较的字段，依次是干员、几技能、格子、朝向、部署顺序。
FIELDS = ("operator", "skill", "location", "direction", "order")

# 每个字段的四类结果。
CORRECT = "correct"  # 正确
PENDING_HIT = "pending_hit"  # 待确认且候选中有正确值
PENDING_MISS = "pending_miss"  # 待确认但候选中没有正确值
SILENT_ERROR = "silent_error"  # 静默错误：没有列为待确认项，而且是错的
CATEGORIES = (CORRECT, PENDING_HIT, PENDING_MISS, SILENT_ERROR)
# 逐位对照里不参加比较的字段：召唤物和关卡装置以及没有技能的干员的几技能，工具有“没有朝向选择界面”证据的部署的朝向，
# 朝向不影响执行（analyze.identity.facing_irrelevant）、工具没有问朝向的干员的朝向，以及参照无法核对（标签更正写了 null）的格子和朝向。
NOT_COMPARED = "not_compared"
# 标签更正可以写 null、表示参照无法核对的字段。
UNVERIFIABLE_FIELDS = ("location", "direction")
SYMMETRIC_NOTE = "攻击范围在四个方向旋转下完全相同、技能和天赋也和朝向无关，朝向不影响执行，工具没有问朝向，不比较"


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
    """人写作业里的部署动作，几技能取自干员表。units 是这份作业里可以部署的召唤物和关卡装置的名字
    （draft.finalize.copilot_units）。部署的类别：role 写的是 MAA 认识的职业名的是干员；没写 role 或写了别的值
    （例如 "Token"，MAA 当作没写）时，名字是召唤物或关卡装置的按召唤物或装置，否则名字在干员表里的是干员，
    不在的也按召唤物或装置。召唤物和关卡装置可以不写朝向或写 null（当作“无”）；干员必须写朝向。

    skill_less 是干员表里没有技能的干员（draft.finalize.skill_less_operators）：几技能写 0 或不写，记为 0。
    unverifiable 是标签更正写了 null 的位置（JSON Pointer）：这些部署的格子或朝向是 null 时，记为参照无法核对；
    其他部署照常要求写了格子。"""
    if not isinstance(copilot, dict) or not isinstance(copilot.get("actions"), list):
        raise InvalidReference("不是作业：没有动作列表 actions")
    opers: dict[str, dict[str, Any]] = {}
    if isinstance(copilot.get("opers"), list):
        for oper in copilot["opers"]:
            if isinstance(oper, dict) and isinstance(oper.get("name"), str):
                opers.setdefault(oper["name"], oper)
    groups = {g.get("name") for g in copilot.get("groups") or [] if isinstance(g, dict)}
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
        if name in groups:
            raise InvalidReference(f"{where} 部署的是干员组 {name}；评估只比较直接写干员名的部署")
        if not isinstance(name, str) or not name.strip():
            raise InvalidReference(f"{where} 没有写部署的名字 name：{name!r}")
        oper = opers.get(name)
        is_operator = role_profession(action.get("role")) is not None or (name not in units and oper is not None)
        skill = None
        if is_operator:
            if oper is None:
                raise InvalidReference(f"{where} 写了职业 role，部署的是干员，但干员 {name!r} 不在干员表 opers 里")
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


def _tool_deploys(draft: dict[str, Any], protocol: CopilotProtocol) -> list[_ToolDeploy]:
    copilot = draft["copilot"]
    fields = {p["pointer"]: p for p in draft["pending"] if p["kind"] == FIELD}
    categories = {p["pointer"]: p for p in draft["pending"] if p["kind"] == CATEGORY}
    deletable = {
        p["pointer"]
        for p in draft["pending"]
        if p["kind"] == ACTION and any(c["value"] == DELETE for c in p["candidates"])
    }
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


def _order(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> tuple[list[str], str, list[_ToolDeploy] | None]:
    """部署顺序字段的结果、说明，以及与人写作业逐位对应的工具部署（None 表示无法对应）。

    只按名字和类别比较，格子错误只算在“格子”里。名字没有读出来的部署和任何单位都对得上，但部署顺序因此最多算待确认。
    """
    n, m = len(tool), len(ref)
    deletable = [t for t in tool if t.deletable]
    if not 0 <= n - m <= len(deletable):
        note = f"部署数量对不上：工具 {n} 个，人写作业 {m} 个"
        if deletable:
            note += f"，工具里带删除候选的只有 {len(deletable)} 个"
        return [SILENT_ERROR], note, None

    def unknown(kept: list[_ToolDeploy]) -> str:
        missing = [str(t.action) for t in kept if t.name_unknown]
        return f"名字没有读出来的部署（动作下标 {'、'.join(missing)}）按和人写作业对得上处理" if missing else ""

    if n == m:
        # 读出来的名字都在人写作业里、先后却和人写作业不同：顺序错了。名字没读出来的部署不参加这项判断。
        known = [t.name for t in tool if t.name is not None]
        if _misordered(known, [r.operator for r in ref]):
            return ([SILENT_ERROR], "读出来的名字都在人写作业里，但先后与人写作业不同", tool)
        if not deletable:
            results = [PENDING_MISS for t in tool if t.name_unknown]
            return results or [CORRECT], unknown(tool), tool
    ways, only_unknown, deleted = _deletions(tool, ref)
    if ways == 1 or only_unknown:
        actions = "、".join(str(tool[i].action) for i in deleted) or "无"
        kept = [t for i, t in enumerate(tool) if i not in deleted]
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
        return results, "；".join(filter(None, (note, unknown(kept)))), kept
    reason = "找不到" if ways == 0 else "有多种"
    note = f"{reason}从带删除候选的部署里删掉 {n - m} 个、使剩下的部署与人写作业的名字逐位一致的删法"
    # 数量相同时不用删，仍按位置比较其他字段；数量不同又定不下删哪几个时，部署对应不上。
    return [SILENT_ERROR], note, tool if n == m else None


def compare(
    draft: dict[str, Any],
    reference: dict[str, Any],
    protocol: CopilotProtocol,
    units: Collection[str] = (),
    skill_less: Collection[str] = (),
    unverifiable: Collection[str] = (),
    symmetric: Collection[str] = (),
) -> dict[str, Any]:
    """返回 JSON 结构的比较结果：各字段四类计数，以及逐位的对照。units、skill_less、unverifiable 见 reference_deploys；
    symmetric 是人写作业干员表里朝向不影响执行的干员（analyze.identity.symmetric_operators）。"""
    tool = _tool_deploys(draft, protocol)
    ref = reference_deploys(reference, protocol, units, skill_less, unverifiable)
    counts = {f: dict.fromkeys(CATEGORIES, 0) for f in FIELDS}
    order, note, aligned = _order(tool, ref)
    for category in order:
        counts["order"][category] += 1

    def direction(value: Any) -> Any:
        return protocol.directions.get(value, value) if isinstance(value, str) else value

    def is_operator(value: Any) -> bool:
        return value == UnitKind.OPERATOR

    positions = []
    no_direction_ui = 0
    direction_symmetric = 0
    for t, r in zip(aligned, ref, strict=True) if aligned is not None else ():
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
        positions.append(entry)
    return {
        "deploys": {"tool": len(tool), "reference": len(ref)},
        "compared": aligned is not None,
        "order_note": note,
        "fields": counts,
        "direction_not_compared": no_direction_ui,
        "direction_symmetric": direction_symmetric,
        # 参照无法核对的字段：按人写作业的全部部署计，部署对应不上时这些字段同样没有比较。
        "reference_unverifiable": {f: sum(getattr(r, f) is None for r in ref) for f in UNVERIFIABLE_FIELDS},
        "positions": positions,
    }
