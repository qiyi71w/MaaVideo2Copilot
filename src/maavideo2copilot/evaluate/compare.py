"""比较一份草稿和人写作业。规则见 docs/evaluation.md 的“比较规则”。

只看两边的部署动作，按部署顺序一一对应；比较的字段本身不用来决定对应关系，只在部署数量对不上、
需要从带删除候选的部署里挑出多出来的那几个时，用干员和格子判断剩下的部署是否与人写作业一致。
"""

from collections import Counter
from dataclasses import dataclass
from math import comb
from typing import Any

from maavideo2copilot.draft.format import ACTION, DELETE, FIELD
from maavideo2copilot.draft.protocol import CopilotProtocol, action_type, is_int, is_location

DEPLOY = "Deploy"

# 比较的字段，依次是干员、几技能、格子、朝向、部署顺序。
FIELDS = ("operator", "skill", "location", "direction", "order")

# 每个字段的四类结果。
CORRECT = "correct"  # 正确
PENDING_HIT = "pending_hit"  # 待确认且候选中有正确值
PENDING_MISS = "pending_miss"  # 待确认但候选中没有正确值
SILENT_ERROR = "silent_error"  # 静默错误：没有列为待确认项，而且是错的
CATEGORIES = (CORRECT, PENDING_HIT, PENDING_MISS, SILENT_ERROR)


class InvalidReference(Exception):
    """人写作业的写法不能用来比较；消息是给用户看的原因。"""


@dataclass(frozen=True)
class _RefDeploy:
    action: int  # 在人写作业 actions 里的下标
    operator: str
    skill: int
    location: list[int]
    direction: str  # 协议里的英文写法


def reference_deploys(copilot: Any, protocol: CopilotProtocol) -> list[_RefDeploy]:
    """人写作业里的部署动作，几技能取自干员表。"""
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
        oper = opers.get(name) if isinstance(name, str) else None
        if oper is None:
            raise InvalidReference(f"{where} 的干员 {name!r} 不在干员表 opers 里")
        skill = oper.get("skill")
        if not (is_int(skill) and 1 <= skill <= 3):
            raise InvalidReference(f"干员表里 {name} 的几技能 skill 不是 1–3：{skill!r}")
        location = action.get("location")
        if not is_location(location):
            raise InvalidReference(f"{where} 的格子 location 不是两个整数：{location!r}")
        direction = action.get("direction")
        if not isinstance(direction, str) or direction not in protocol.directions:
            raise InvalidReference(f"{where} 的朝向 direction 不认识：{direction!r}")
        deploys.append(_RefDeploy(i, name, skill, location, protocol.directions[direction]))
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
    skill: _Field | None  # None：干员表里没有这名干员的条目
    location: _Field
    direction: _Field
    deletable: bool  # 有操作型待确认项，候选里有删除

    def consistent(self, ref: _RefDeploy) -> bool:
        """干员和格子的最高候选或待确认候选里，包含人写作业的值。"""
        return ref.operator in self.operator.options() and ref.location in self.location.options()


def _tool_deploys(draft: dict[str, Any], protocol: CopilotProtocol) -> list[_ToolDeploy]:
    copilot = draft["copilot"]
    fields = {p["pointer"]: p for p in draft["pending"] if p["kind"] == FIELD}
    deletable = {
        p["pointer"]
        for p in draft["pending"]
        if p["kind"] == ACTION and any(c["value"] == DELETE for c in p["candidates"])
    }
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
        deploys.append(
            _ToolDeploy(
                action=i,
                operator=field(f"{where}/name", name),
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


def _deletions(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> tuple[int, list[int]]:
    """有几种删除方式（最多数到 2）：从带删除候选的部署里删掉一部分，剩下的逐位与人写作业一致。

    只有一种时，同时返回要删除的部署在 tool 里的位置。
    """
    n, m = len(tool), len(ref)
    ways = [[0] * (m + 1) for _ in range(n + 1)]
    ways[0][0] = 1
    for i, t in enumerate(tool):
        for j in range(m + 1):
            if ways[i][j]:
                if t.deletable:
                    ways[i + 1][j] = min(2, ways[i + 1][j] + ways[i][j])
                if j < m and t.consistent(ref[j]):
                    ways[i + 1][j + 1] = min(2, ways[i + 1][j + 1] + ways[i][j])
    if ways[n][m] != 1:
        return ways[n][m], []
    deleted = []
    j = m
    for i in range(n, 0, -1):
        t = tool[i - 1]
        if t.deletable and ways[i - 1][j]:
            deleted.append(i - 1)
        else:
            j -= 1
    return 1, deleted[::-1]


def _key(deploy: _ToolDeploy | _RefDeploy) -> tuple[Any, Any]:
    if isinstance(deploy, _RefDeploy):
        return deploy.operator, tuple(deploy.location)
    location = deploy.location.value
    return deploy.operator.value, tuple(location) if isinstance(location, list) else location


def _order(tool: list[_ToolDeploy], ref: list[_RefDeploy]) -> tuple[list[str], str, list[_ToolDeploy] | None]:
    """部署顺序字段的结果、说明，以及与人写作业逐位对应的工具部署（None 表示无法对应）。"""
    n, m = len(tool), len(ref)
    deletable = [t for t in tool if t.deletable]
    if not 0 <= n - m <= len(deletable):
        note = f"部署数量对不上：工具 {n} 个，人写作业 {m} 个"
        if deletable:
            note += f"，工具里带删除候选的只有 {len(deletable)} 个"
        return [SILENT_ERROR], note, None
    if not deletable:
        tops, truths = [_key(t) for t in tool], [_key(r) for r in ref]
        if tops != truths and Counter(tops) == Counter(truths):
            return [SILENT_ERROR], "按干员和格子的最高候选能一一配对，但顺序与人写作业不同", tool
        return [CORRECT], "", tool
    ways, deleted = _deletions(tool, ref)
    if ways == 1:
        actions = "、".join(str(tool[i].action) for i in deleted) or "无"
        kept = [t for i, t in enumerate(tool) if i not in deleted]
        return [PENDING_HIT] * len(deletable), f"删除候选只有一种可行的删法，删除的动作下标：{actions}", kept
    reason = "找不到" if ways == 0 else "有多种"
    note = f"{reason}从带删除候选的部署里删掉 {n - m} 个、使剩下的部署与人写作业逐位一致的删法"
    if comb(len(deletable), n - m) == 1:
        # 要删的个数只允许一种挑法（全删或全不删），对应关系仍然确定。
        drop = n - m == len(deletable)
        return [SILENT_ERROR], note, [t for t in tool if not (drop and t.deletable)]
    return [SILENT_ERROR], note, None


def compare(draft: dict[str, Any], reference: dict[str, Any], protocol: CopilotProtocol) -> dict[str, Any]:
    """返回 JSON 结构的比较结果：各字段四类计数，以及逐位的对照。"""
    tool = _tool_deploys(draft, protocol)
    ref = reference_deploys(reference, protocol)
    counts = {f: dict.fromkeys(CATEGORIES, 0) for f in FIELDS}
    order, note, aligned = _order(tool, ref)
    for category in order:
        counts["order"][category] += 1

    def direction(value: Any) -> Any:
        return protocol.directions.get(value, value) if isinstance(value, str) else value

    positions = []
    for t, r in zip(aligned, ref, strict=True) if aligned is not None else ():
        if t.skill is not None:
            skill = _judge(t.skill, r.skill)
        else:
            # 草稿的干员表里没有这名干员（干员名没有候选），几技能要人在定稿前补上。
            skill = PENDING_MISS if t.operator.pending is not None else SILENT_ERROR
        results = {
            "operator": (t.operator.value, r.operator, _judge(t.operator, r.operator)),
            "skill": (t.skill.value if t.skill else None, r.skill, skill),
            "location": (t.location.value, r.location, _judge(t.location, r.location)),
            "direction": (t.direction.value, r.direction, _judge(t.direction, r.direction, direction)),
        }
        entry: dict[str, Any] = {"tool_action": t.action, "reference_action": r.action}
        for name, (value, truth, category) in results.items():
            counts[name][category] += 1
            entry[name] = {"tool": value, "reference": truth, "result": category}
        positions.append(entry)
    return {
        "deploys": {"tool": len(tool), "reference": len(ref)},
        "compared": aligned is not None,
        "order_note": note,
        "fields": counts,
        "positions": positions,
    }
