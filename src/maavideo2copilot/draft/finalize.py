"""定稿：把处理完待确认项的草稿转成作业，并检查作业。

检查分三段，前一段有问题时只报告这一段：
1. 草稿结构；
2. 待确认项：都已选定，指向的位置存在；干员表里生成的条目没有被插入、删除、挪动或改名；离场列表指向部署动作；
3. 作业：先按原始位置应用选定值（含类别型待确认项）、删除选了删除的动作，再把核对型待确认项里补上的动作插到
   它指向的位置，清理干员表，最后按作业协议和资源做检查。格子占用按撤退动作、离场列表和补上的部署的离场释放：离场跟着它
   指向的那个部署动作走，部署被删掉时离场记录也不再释放格子。部署或设置单位坐标落到召唤物、关卡装置占着的格子上时，
   推定它已经离场（离场识别跟不上放下就爆、被触发后消耗的单位）；占着格子的是干员时报占用。
"""

import json
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from maavideo2copilot.draft.format import (
    ACTION,
    CATEGORY,
    DELETE,
    FIELD,
    FORMAT_VERSION,
    GENERATED,
    INSERTED,
    KEEP,
    NONE_MISSING,
    REVIEW,
)
from maavideo2copilot.draft.protocol import (
    ROLES,
    CopilotProtocol,
    action_type,
    check_copilot,
    is_int,
    is_location,
    load_protocol,
    role_profession,
)
from maavideo2copilot.observation import UnitKind
from maavideo2copilot.resources import (
    BUILDABLE_POSITIONS,
    MissingResource,
    Operator,
    Resources,
    StageMap,
    UnknownOperator,
    open_resources,
)
from maavideo2copilot.resources.upstream import FULL_SHA

_INDEX = re.compile(r"0|[1-9][0-9]*")
_ACTION_POINTER = re.compile(r"/actions/(0|[1-9][0-9]*)")
_RAID_SUFFIX = "#f#"

_TILE_KIND = {1: "近战位", 2: "远程位", 3: "近战位和远程位"}
_POSITION = {"MELEE": "近战", "RANGED": "远程"}
# 按名字找场上单位、写了 role 时要核对干员形态的动作（英文名 -> 报错时的叫法）
_ROLE_CHECKED = {
    "Retreat": "撤退",
    "Skill": "技能",
    "SkillUsage": "技能用法",
    "BulletTime": "子弹时间",
    "SetUnitLocation": "设置单位坐标",
}
_KIND_LABELS = {ACTION: "操作型", CATEGORY: "类别型"}
_CHOICES = {ACTION: (KEEP, DELETE), CATEGORY: tuple(UnitKind), REVIEW: (NONE_MISSING, INSERTED)}


class DraftRejected(Exception):
    def __init__(self, issues: list[str]):
        super().__init__(f"定稿检查发现 {len(issues)} 个问题")
        self.issues = issues


def _departures(
    copilot: dict[str, Any], data: dict[str, Any], protocol: CopilotProtocol
) -> tuple[list[tuple[int, int]], list[str]]:
    """离场列表各项（部署动作的原始下标, 离场位置：原始的第 N 个动作之前），以及格式不对的问题。旧草稿没有离场列表。"""
    raw = data.get("departures", [])
    if not isinstance(raw, list):
        return [], ["草稿 /departures：必须是数组"]
    actions = copilot["actions"]
    result: list[tuple[int, int]] = []
    issues: list[str] = []
    for i, item in enumerate(raw):
        unit, gap = (item.get(k) if isinstance(item, dict) else None for k in ("unit", "pointer"))
        m = _ACTION_POINTER.fullmatch(unit) if isinstance(unit, str) else None
        n = _ACTION_POINTER.fullmatch(gap) if isinstance(gap, str) else None
        if m is None or n is None:
            issues.append(f"草稿 /departures/{i}：离场记录必须有 unit（/actions/M）和 pointer（/actions/N）")
            continue
        at, before = int(m.group(1)), int(n.group(1))
        target = actions[at] if at < len(actions) else None
        if not (isinstance(target, dict) and action_type(target, protocol) == "Deploy" and at < before <= len(actions)):
            issues.append(
                f"草稿 /departures/{i}：unit 要指向一个部署动作，pointer 要是这个部署动作之后的位置；"
                "离场列表由工具生成，不要改动"
            )
            continue
        result.append((at, before))
    return result, issues


def _retreat_units(
    copilot: dict[str, Any], data: dict[str, Any], protocol: CopilotProtocol
) -> tuple[list[tuple[int, int]], list[str]]:
    """撤退动作撤下的部署（撤退动作的原始下标, 部署动作的原始下标），以及格式不对的问题。旧草稿没有这一项。"""
    raw = data.get("retreat_units", [])
    if not isinstance(raw, list):
        return [], ["草稿 /retreat_units：必须是数组"]
    actions = copilot["actions"]
    result: list[tuple[int, int]] = []
    issues: list[str] = []
    for i, item in enumerate(raw):
        retreat, unit = (item.get(k) if isinstance(item, dict) else None for k in ("retreat", "unit"))
        n = _ACTION_POINTER.fullmatch(retreat) if isinstance(retreat, str) else None
        m = _ACTION_POINTER.fullmatch(unit) if isinstance(unit, str) else None
        kinds = (
            tuple(
                action_type(a, protocol) if isinstance(a, dict) else None
                for a in (actions[int(n.group(1))], actions[int(m.group(1))])
            )
            if n and m and max(int(n.group(1)), int(m.group(1))) < len(actions)
            else None
        )
        if kinds != ("Retreat", "Deploy") or int(m.group(1)) >= int(n.group(1)):
            issues.append(
                f"草稿 /retreat_units/{i}：retreat 要指向一个撤退动作，unit 要指向它之前的一个部署动作；"
                "这一项由工具生成，不要改动"
            )
            continue
        result.append((int(n.group(1)), int(m.group(1))))
    return result, issues


def _bullet_times(
    copilot: dict[str, Any], data: dict[str, Any], protocol: CopilotProtocol
) -> tuple[dict[int, int], list[str]]:
    """子弹时间动作紧跟其后的动作（后面那个动作的原始下标 -> 子弹时间动作的原始下标），以及格式不对的问题。旧草稿
    没有这一项。"""
    raw = data.get("bullet_times", [])
    if not isinstance(raw, list):
        return {}, ["草稿 /bullet_times：必须是数组"]
    actions = copilot["actions"]
    result: dict[int, int] = {}
    issues: list[str] = []
    for i, item in enumerate(raw):
        bullet, follower = (item.get(k) if isinstance(item, dict) else None for k in ("pointer", "next"))
        m = _ACTION_POINTER.fullmatch(bullet) if isinstance(bullet, str) else None
        n = _ACTION_POINTER.fullmatch(follower) if isinstance(follower, str) else None
        at = int(m.group(1)) if m else None
        target = actions[at] if at is not None and at < len(actions) else None
        if n is None or not isinstance(target, dict) or action_type(target, protocol) != "BulletTime":
            issues.append(
                f"草稿 /bullet_times/{i}：pointer 要指向一个子弹时间动作，next 要指向紧跟其后的动作；这一项由工具生成，"
                "不要改动"
            )
            continue
        if int(n.group(1)) != at + 1:
            issues.append(f"草稿 /bullet_times/{i}：next 要是紧跟在子弹时间后面的动作；这一项由工具生成，不要改动")
            continue
        result[at + 1] = at
    return result, issues


def _follow_categories(copilot: dict[str, Any], pending: list[dict[str, Any]], links: list[tuple[int, int]]) -> None:
    """类别型待确认项定下了部署的类别以后，撤下它的撤退动作跟着改写：干员按名字写（部署动作写了 role 时带上同一个
    role），召唤物和关卡装置按格子写（部署动作的格子，已经写回了格子的选定值）。"""
    decided = {int(item["pointer"].rsplit("/", 1)[1]) for item in pending if item["kind"] == CATEGORY}
    actions = copilot["actions"]
    for n, m in links:
        if m not in decided:
            continue
        retreat, deploy = actions[n], actions[m]
        for key in ("name", "location", "role"):
            retreat.pop(key, None)
        if "role" in deploy:
            retreat.update(name=deploy.get("name"), role=deploy["role"])
        else:
            retreat["location"] = deploy.get("location")


def _added_departures(
    copilot: dict[str, Any], pending: list[dict[str, Any]], protocol: CopilotProtocol
) -> tuple[list[tuple[Any, Any, int, int]], list[str]]:
    """核对型待确认项里补上的部署的离场（部署动作, 这一项补上的最后一个动作, 这一项的位置, 离场位置），以及写错的问题。
    每条的 unit 是这一项 actions 里的下标，pointer 同离场列表，不能早于这一项的位置。"""
    result: list[tuple[Any, Any, int, int]] = []
    issues: list[str] = []
    for item in pending:
        raw = item.get("departures", []) if item["kind"] == REVIEW else []
        label = f"待确认项 {item['id']}（{item['pointer']}）"
        if not isinstance(raw, list):
            issues.append(f"{label}：departures 必须是数组")
            continue
        added = item["actions"] if raw else []
        for i, leave in enumerate(raw):
            unit, gap = (leave.get(k) if isinstance(leave, dict) else None for k in ("unit", "pointer"))
            target = added[unit] if is_int(unit) and 0 <= unit < len(added) else None
            if not (isinstance(target, dict) and action_type(target, protocol) == "Deploy"):
                issues.append(
                    f"{label}：departures 第 {i + 1} 条的 unit 要是这一项 actions 里一个部署动作的下标（从 0 数），"
                    f"现在是 {unit!r}"
                )
                continue
            start = int(item["pointer"].rsplit("/", 1)[1])
            n = _ACTION_POINTER.fullmatch(gap) if isinstance(gap, str) else None
            if n is None or not start <= int(n.group(1)) <= len(copilot["actions"]):
                issues.append(
                    f"{label}：departures 第 {i + 1} 条的 pointer 要是 /actions/N，写离场之后的第一个动作，"
                    f"不能早于这一项的位置，现在是 {gap!r}"
                )
                continue
            result.append((target, added[-1], start, int(n.group(1))))
    return result, issues


def _frees(
    originals: list[Any],
    actions: list[Any],
    slots: list[int],
    departures: list[tuple[int, int]],
    added: list[tuple[Any, Any, int, int]],
) -> dict[int, list[int]]:
    """离场换算到删除、补上动作以后的位置：第 k 个动作之前离场的部署动作（id）。slots 是最终各动作在原始动作里
    的位置（留下的原始动作是它的原始下标，补上的动作是它补在第几个原始动作之前）。离场在原始的第 N 个动作之前，换算成
    最终第一个位置不早于 N 的动作之前：补在 N 之前的动作排在离场之后，补在更早位置的排在离场之前。指向的部署被删掉时
    不再释放。added 是补上的部署的离场（_added_departures）：离场位置就是它补上的位置时，排在同一项补上的动作之后。"""
    at = {id(a): k for k, a in enumerate(actions)}
    frees: dict[int, list[int]] = {}

    def free(deploy: Any, n: int) -> None:
        k = next((k for k, slot in enumerate(slots) if slot >= n), len(actions))
        frees.setdefault(k, []).append(id(deploy))

    for m, n in departures:
        if id(originals[m]) in at:
            free(originals[m], n)
    for deploy, last, start, n in added:
        if n > start:
            free(deploy, n)
        else:
            frees.setdefault(at[id(last)] + 1, []).append(id(deploy))
    return frees


@dataclass
class _Held:
    """占着格子的单位：部署动作的位置（报告用）、名字、部署动作的 id、是不是按干员部署的（不是干员的是召唤物或
    关卡装置，别的单位落到它的格子上时推定它已经离场）、部署的先后、是不是在核对型待确认项里补上的。"""

    where: str
    name: str | None
    action: int
    operator: bool
    order: int
    added: bool


def _holder(occupied: dict[tuple[int, int], _Held], action: dict[str, Any], by_name: bool) -> tuple[int, int] | None:
    """撤退、设置单位坐标动作指的那个场上单位所在的格子。撤退写了格子时是那一格（协议规定同时写了名字时以格子为准）；
    按名字找时（by_name，或者撤退只写了名字）是最早部署、还在场上的同名单位（MAA 按名字找它登记的第一个单位），写了
    role 时只找按干员部署的。"""
    if not by_name and is_location(action.get("location")):
        cell = tuple(action["location"])
        return cell if cell in occupied else None
    name, role = action.get("name"), role_profession(action.get("role"))
    held = [(h.order, c) for c, h in occupied.items() if h.name == name and (role is None or h.operator)]
    return min(held)[1] if held else None


def _occupied_issue(where: str, cell: tuple[int, int], held: _Held) -> str:
    x, y = cell
    hint = (
        "；它是补上的，后来被击倒或到时消失的话，在补上它的待确认项里用 departures 写明它在哪里离场"
        if held.added
        else ""
    )
    return (
        f"{where}：格子 [{x}, {y}] 已经被 {held.where} 部署的 {held.name} 占用，之后没有撤退它的动作，"
        f"离场列表里也没有它离场{hint}"
    )


def _tokens(pointer: str) -> list[str] | None:
    if not pointer.startswith("/"):
        return None
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def locate(doc: Any, pointer: str) -> tuple[Any, Any] | None:
    """JSON Pointer 指向的（容器, 键）；位置不存在时返回 None。"""
    tokens = _tokens(pointer)
    if not tokens:
        return None
    node: Any = doc
    for i, token in enumerate(tokens):
        if isinstance(node, dict) and token in node:
            key: Any = token
        elif isinstance(node, list) and _INDEX.fullmatch(token) and int(token) < len(node):
            key = int(token)
        else:
            return None
        if i == len(tokens) - 1:
            return node, key
        node = node[key]
    return None


def _structure_issues(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return ["草稿必须是 JSON 对象"]
    issues = []
    if data.get("format") != FORMAT_VERSION:
        issues.append(f"草稿 /format：不支持的草稿格式版本 {data.get('format')!r}，应为 {FORMAT_VERSION}")
    copilot = data.get("copilot")
    if not isinstance(copilot, dict):
        issues.append("草稿 /copilot：必须是对象")
    else:
        if not isinstance(copilot.get("actions"), list):
            issues.append("草稿 /copilot/actions：必须是数组")
        if not isinstance(copilot.get("opers", []), list):
            issues.append("草稿 /copilot/opers：必须是数组")
    pending = data.get("pending")
    if not isinstance(pending, list):
        issues.append("草稿 /pending：必须是数组")
    else:
        for i, item in enumerate(pending):
            if not (
                isinstance(item, dict)
                and isinstance(item.get("id"), str)
                and isinstance(item.get("pointer"), str)
                and item.get("kind") in (FIELD, ACTION, CATEGORY, REVIEW)
                and "chosen" in item
            ):
                issues.append(
                    f"草稿 /pending/{i}：待确认项必须有 id、pointer、kind（field、action、category 或 review）和 chosen"
                )
    resources = data.get("resources")
    for key in ("maa", "gamedata"):
        sha = resources.get(key) if isinstance(resources, dict) else None
        if not (isinstance(sha, str) and FULL_SHA.fullmatch(sha)):
            issues.append(f"草稿 /resources/{key}：必须是完整的提交 SHA")
    generated = data.get("generated_opers")
    if not (isinstance(generated, list) and all(isinstance(n, str) for n in generated)):
        issues.append("草稿 /generated_opers：必须是干员名的数组")
    return issues


def _pending_issues(copilot: dict[str, Any], pending: list[dict[str, Any]], generated: list[str]) -> list[str]:
    issues = []
    # 生成的条目带 generated 标记，按 generated_opers 的顺序排在最前面；待确认项按下标指向它们。
    opers = copilot.get("opers", [])
    for i in range(max(len(generated), len(opers))):
        oper = opers[i] if i < len(opers) else None
        current = oper.get("name") if isinstance(oper, dict) else None
        marked = isinstance(oper, dict) and oper.get(GENERATED) is True
        if i >= len(generated):
            if marked:
                issues.append(
                    f"作业 /opers/{i}：只有工具生成的条目带 {GENERATED} 标记；手工加的条目不要写这个字段，也不要复制生成的条目"
                )
            continue
        if marked and current == generated[i]:
            continue
        if not isinstance(current, str):
            now = "现在没有这个条目"
        elif not marked:
            now = f"现在是一个手工条目（{current}）"
        else:
            now = f"现在是 {current}"
        issues.append(
            f"作业 /opers/{i}：生成草稿时这里是工具生成的干员 {generated[i]} 的条目，{now}。"
            "工具生成的条目不要插入、删除、挪动或改名；新条目加在末尾，用不到的生成条目定稿时会自动删除"
        )
    for item in pending:
        label = f"待确认项 {item['id']}（{item['pointer']}）"
        chosen = item["chosen"]
        if item["kind"] == FIELD:
            tokens = _tokens(item["pointer"])
            if tokens and tokens[0] in ("actions", "opers") and len(tokens) < 3:
                issues.append(f"{label}：字段型待确认项必须指向某个动作或干员条目里的字段")
            elif locate(copilot, item["pointer"]) is None:
                issues.append(f"{label}：指向的位置在作业里不存在")
        elif item["kind"] == REVIEW:
            issues += _review_issues(copilot, item, label)
        else:
            m = _ACTION_POINTER.fullmatch(item["pointer"])
            if m is None or int(m.group(1)) >= len(copilot["actions"]):
                issues.append(f"{label}：{_KIND_LABELS[item['kind']]}待确认项必须指向作业里的一个动作")
            elif item["kind"] == CATEGORY and not isinstance(copilot["actions"][int(m.group(1))], dict):
                issues.append(f"{label}：类别型待确认项指向的动作必须是对象")
            elif chosen is not None and chosen not in _CHOICES[item["kind"]]:
                allowed = "、".join(f'"{c}"' for c in _CHOICES[item["kind"]])
                issues.append(f"{label}：chosen 只能是 {allowed} 之一，现在是 {chosen!r}")
        if chosen is None:
            issues.append(f"{label}：还没有选定值（chosen 为 null）")
    return issues


def _review_issues(copilot: dict[str, Any], item: dict[str, Any], label: str) -> list[str]:
    """核对型待确认项：指向一个位置（/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前，N 可以等于动作数），选了已补上
    时 actions 里要有补上的动作，选了没有漏掉时 actions 和 departures 要是空的。"""
    m = _ACTION_POINTER.fullmatch(item["pointer"])
    if m is None or int(m.group(1)) > len(copilot["actions"]):
        where = "/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前"
        return [f"{label}：核对型待确认项必须指向作业里的一个位置，{where}"]
    chosen, added = item["chosen"], item.get("actions")
    if not isinstance(added, list):
        return [f"{label}：核对型待确认项必须有 actions 数组，用来写补上的动作"]
    if chosen is None:
        return []
    if chosen not in _CHOICES[REVIEW]:
        allowed = "、".join(f'"{c}"' for c in _CHOICES[REVIEW])
        return [f"{label}：chosen 只能是 {allowed} 之一，现在是 {chosen!r}"]
    if chosen == INSERTED and not added:
        return [f'{label}：选了 "inserted"，但 actions 是空的；把漏掉的动作按作业里动作的写法写进 actions']
    if chosen == NONE_MISSING and added:
        return [
            (
                f'{label}：选了 "none_missing"，但 actions 里写了 {len(added)} 个动作；'
                '要补上这些动作就选 "inserted"，不补就清空 actions'
            )
        ]
    if chosen == NONE_MISSING and item.get("departures"):
        return [f'{label}：选了 "none_missing"，但还写着补上的部署的离场（departures）；没有补上动作就清空它']
    return []


def _duplicate_opers(opers: list[Any], oper_ids: list[int]) -> list[str]:
    """一支编队里每名干员只有一个；同名干员的不同形态用条目里的 role 区分，也只占一个条目。"""
    issues = []
    seen: dict[str, int] = {}
    for i, oper in zip(oper_ids, opers):
        name = oper.get("name") if isinstance(oper, dict) else None
        if not isinstance(name, str):
            continue
        if name in seen:
            issues.append(
                f"/opers/{i}：干员 {name} 在干员表里已经有条目（/opers/{seen[name]}）；同一名干员只能有一个条目。"
                "要调整这名干员，在原来的条目上改：有待确认项指向的字段改对应的 chosen，其他字段直接改"
            )
        else:
            seen[name] = i
    return issues


def _apply_choices(copilot: dict[str, Any], pending: list[dict[str, Any]]) -> list[str]:
    """按原始位置写回字段型选定值。动作和干员条目本身不会被替换，所以下标保持不变。"""
    issues = []
    for item in pending:
        if item["kind"] != FIELD:
            continue
        target = locate(copilot, item["pointer"])
        if target is None:
            issues.append(
                f"待确认项 {item['id']}（{item['pointer']}）：写回前面的选定值后这个位置已经不存在；"
                "两个待确认项不要指向互相包含的位置"
            )
            continue
        container, key = target
        container[key] = item["chosen"]
    return issues


def _stage_maps(res: Resources, stage_name: Any, difficulty: Any) -> list[StageMap] | str:
    """作业对应的关卡地图；难度没有限定普通或突袭时两张都返回。找不到时返回原因。"""
    if not isinstance(stage_name, str) or not stage_name.strip():
        return []  # 协议检查已经报告
    found = res.find_stages(stage_name)
    if not found:
        return f"资源里找不到关卡 {stage_name!r}；stage_name 请填关卡 id 或关卡代号"
    bases = sorted({s.stage_id.removesuffix(_RAID_SUFFIX) for s in found})
    if len(bases) > 1:
        return f"关卡名 {stage_name!r} 对应多个关卡（{'、'.join(bases)}），请改成关卡 id"
    base = bases[0]
    variants = {
        stage_id: [s for s in res.find_stages(stage_id) if s.stage_id == stage_id]
        for stage_id in (base, base + _RAID_SUFFIX)
    }
    if difficulty == 1:
        wanted = variants[base]
    elif difficulty == 2:
        wanted = variants[base + _RAID_SUFFIX]
    else:
        wanted = variants[base] + variants[base + _RAID_SUFFIX]
    if not wanted:
        return f"关卡 {base} 没有{'突袭' if difficulty == 2 else '普通'}版本"
    return [res.stage_map(s) for s in wanted]


def _role(*values: Any) -> str | None:
    """依次看各处写的 role，返回第一个 MAA 认识的 role 对应的 profession；都没有时返回 None。"""
    for v in values:
        if (profession := role_profession(v)) is not None:
            return profession
    return None


def _groups(copilot: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    raw = copilot.get("groups", [])
    return [
        (g, group)
        for g, group in enumerate(raw if isinstance(raw, list) else [])
        if isinstance(group, dict) and isinstance(group.get("name"), str) and isinstance(group.get("opers"), list)
    ]


def _entries(copilot: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """部署名 -> 可能被部署的干员条目：干员表里的同名条目，或群组里的成员。"""
    entries: dict[str, list[dict[str, Any]]] = {}
    for oper in copilot.get("opers", []):
        if isinstance(oper, dict) and isinstance(oper.get("name"), str):
            entries.setdefault(oper["name"], []).append(oper)
    for _, group in _groups(copilot):
        members = [o for o in group["opers"] if isinstance(o, dict) and isinstance(o.get("name"), str)]
        entries.setdefault(group["name"], []).extend(members)
    return entries


def _deploys_operator(action: dict[str, Any], units: set[str]) -> bool:
    """部署动作部署的是不是干员。写了 role 的按干员；没写 role 时，名字是召唤物或关卡装置的按召唤物或装置，
    否则按干员。同名冲突时只能靠 role 区分，MAA 选卡也是这样。"""
    name = action.get("name")
    return "role" in action or not (isinstance(name, str) and name in units)


def copilot_units(res: Resources, protocol: CopilotProtocol, copilot: Any) -> set[str]:
    """作业里可以部署的召唤物和关卡装置的名字：干员表和群组里各干员的召唤物，加上本关 tokenCards 里的装置。
    评估按它判断人写作业里每次部署的类别，规则与定稿相同。"""
    if not isinstance(copilot, dict):
        return set()
    return _Semantics(res, protocol, copilot).units(_entries(copilot))


def _apply_categories(copilot: dict[str, Any], pending: list[dict[str, Any]], semantics: "_Semantics") -> list[str]:
    """按类别型待确认项的选定值改写部署动作：选干员时写上这名干员的职业 role，选召唤物或关卡装置时去掉 role，
    并记下这个动作：之后一律按召唤物或装置处理，不再按名字退回去当干员。
    干员表里工具生成的同名条目，在清理干员表时按动作有没有 role 保留或删除。"""
    issues = []
    for item in pending:
        if item["kind"] != CATEGORY:
            continue
        action = copilot["actions"][int(item["pointer"].rsplit("/", 1)[1])]
        if item["chosen"] != UnitKind.OPERATOR:
            action.pop("role", None)
            semantics.chosen_units.add(id(action))
            continue
        if role_profession(action.get("role")) is not None:
            continue
        name = action.get("name")
        roles = semantics.roles(name) if isinstance(name, str) else []
        if len(roles) == 1:
            action["role"] = roles[0]
        else:
            issues.append(
                f"待确认项 {item['id']}（{item['pointer']}）：选了干员，但干员 {name} 的职业定不下来；"
                "请在这个部署动作里写上它的职业 role"
            )
    return issues


def _skill_fits(skill: Any, count: int) -> bool:
    """几技能和技能数量相符：没有技能的干员（技能数量 0）写 0 或不写，有技能的干员写 1 到技能数量。
    不是 0–3 整数的写法由协议检查报告，这里不重复。"""
    if skill is None or is_int(skill) and skill == 0:
        return count == 0
    return not is_int(skill) or skill <= count


def skill_less_operators(res: Resources, copilot: Any) -> set[str]:
    """作业干员表和群组里没有技能的干员的名字：游戏数据里这个名字的各形态都没有技能（例如 Lancet-2）。
    评估读人写作业时，这些干员的几技能可以写 0 或不写，也不比较。"""
    if not isinstance(copilot, dict):
        return set()
    names = {entry["name"] for members in _entries(copilot).values() for entry in members}
    result = set()
    for name in names:
        forms = res.operators(name)
        try:
            if forms and not any(res.skills(f.char_id) for f in forms):
                result.add(name)
        except UnknownOperator:  # MAA 有、游戏数据里还没有的干员，技能数量不明
            pass
    return result


class _Semantics:
    """按资源做的语义检查。同名干员有多种形态时，用 role 筛选；没写 role 时，任一形态同时满足格子类型和几技能即可。
    部署的召唤物和关卡装置只检查格子在地图内，不检查格子类型。格子占用对全部场上单位检查，召唤物和关卡装置推定离场
    （见 check）。"""

    def __init__(self, res: Resources, protocol: CopilotProtocol, copilot: dict[str, Any]):
        self.res = res
        self.protocol = protocol
        self.issues: list[str] = []
        self.chosen_units: set[int] = set()  # 类别型待确认项选了召唤物或关卡装置的部署动作（id）
        self.added: set[int] = set()  # 核对型待确认项里补上的动作（id）
        self._operators: dict[str, list[Operator]] = {}
        self._skill_counts: dict[str, int] = {}
        self._summons: dict[str, set[str]] = {}
        self.directional: set[str] = set()  # 攻击范围随朝向变化、部署时要选朝向的召唤物的名字
        maps = _stage_maps(res, copilot.get("stage_name"), copilot.get("difficulty"))
        if isinstance(maps, str):
            self.issues.append(f"/stage_name：{maps}")
            maps = []
        self.maps: list[StageMap] = maps
        self.devices: set[str] = set()
        # 关卡装置核对不了时补在问题后面的说明：游戏数据里没有剧情模式关卡（easy_）的单关文件
        self.devices_unknown = ""
        for info in {m.info.level_id: m.info for m in maps}.values():  # 普通和突袭共用一个单关文件
            try:
                self.devices |= {c.token.name for c in res.stage_level(info).token_cards}
            except MissingResource:
                self.devices_unknown = f"（游戏数据里没有关卡 {info.stage_id} 的单关文件，核对不了本关的关卡装置）"

    def forms(self, name: str, profession: str | None) -> list[Operator]:
        if name not in self._operators:
            self._operators[name] = self.res.operators(name)
        return [f for f in self._operators[name] if profession is None or f.profession == profession]

    def roles(self, name: str) -> list[str]:
        """这个名字的干员各形态的职业，按作业 role 的写法。"""
        return sorted({p.lower() for f in self.forms(name, None) if (p := f.profession).lower() in ROLES})

    def units(self, entries: dict[str, list[dict[str, Any]]]) -> set[str]:
        """部署名可以用的召唤物和关卡装置：干员表和群组里各干员的召唤物，加上本关 tokenCards 里的装置。"""
        names = set(self.devices)
        for members in entries.values():
            for entry in members:
                for form in self.forms(entry["name"], None):
                    if form.char_id not in self._summons:
                        try:
                            tokens = self.res.summons(form.char_id)
                        except UnknownOperator:  # MAA 有、游戏数据里还没有的干员
                            tokens = []
                        self._summons[form.char_id] = {t.name for t in tokens}
                        self.directional |= {t.name for t in tokens if t.directional}
                    names |= self._summons[form.char_id]
        return names

    def skill_count(self, form: Operator) -> int:
        if form.char_id not in self._skill_counts:
            self._skill_counts[form.char_id] = len(self.res.skills(form.char_id))
        return self._skill_counts[form.char_id]

    def check_oper(self, where: str, oper: Any) -> None:
        if not isinstance(oper, dict) or not isinstance(oper.get("name"), str):
            return
        name, skill, role = oper["name"], oper.get("skill"), oper.get("role")
        forms = self.forms(name, _role(role))
        if not forms:
            if self.forms(name, None):
                self.issues.append(f"{where}：干员 {name} 没有职业为 {role} 的形态")
            else:
                self.issues.append(f"{where}：资源里找不到干员 {name}")
            return
        counts = [self.skill_count(f) for f in forms]
        if any(_skill_fits(skill, c) for c in counts):
            return
        count = max(counts)
        if is_int(skill) and skill > count:
            self.issues.append(f"{where}：几技能 {skill} 超出干员 {name} 的技能数量 {count}")
        else:
            now = "没有写" if skill is None else f"是 {skill}"
            self.issues.append(f"{where}：干员 {name} 有 {count} 个技能，几技能（skill）要写 1–{count}，现在{now}")

    def check(
        self,
        copilot: dict[str, Any],
        action_where: list[str],
        oper_ids: list[int],
        frees: Mapping[int, Collection[int]] = MappingProxyType({}),
    ) -> list[str]:
        """frees 是离场列表和补上的部署的离场：第 n 个动作之前离场的部署动作（id）。"""
        for i, oper in zip(oper_ids, copilot.get("opers", [])):
            self.check_oper(f"/opers/{i}", oper)
        for g, group in _groups(copilot):
            for j, oper in enumerate(group["opers"]):
                self.check_oper(f"/groups/{g}/opers/{j}", oper)

        entries = _entries(copilot)
        units = self.units(entries)
        # 格子占用：从部署起被占用，到撤退这个单位的动作、或者离场列表里它离场为止；设置单位坐标动作把它挪到别的格子。
        # 部署到召唤物或关卡装置占着的格子上时，推定它在这之前已经离场，这一格换成新部署的单位
        occupied: dict[tuple[int, int], _Held] = {}
        previous: dict[str, Any] | None = None  # 上一个动作是子弹时间时是它
        for n, (where, action) in enumerate(zip(action_where, copilot["actions"])):
            for gone in frees.get(n, ()):
                for cell in [c for c, held in occupied.items() if held.action == gone]:
                    del occupied[cell]
            if not isinstance(action, dict):
                previous = None
                continue
            kind = action_type(action, self.protocol)
            if kind in _ROLE_CHECKED:
                self.check_role(where, kind, action)
            if previous is not None and kind in ("Skill", "Retreat"):
                self.check_bullet_target(where, occupied, previous, action)
            previous = action if kind == "BulletTime" else None
            if kind == "Retreat":
                cell = _holder(occupied, action, by_name=False)
                if cell is not None:
                    del occupied[cell]
            elif kind == "SetUnitLocation":
                self.move(where, occupied, action)
            if kind != "Deploy":
                continue
            name = action.get("name")
            if not isinstance(name, str):
                name = None
            chosen_unit = id(action) in self.chosen_units
            operator = not chosen_unit and _deploys_operator(action, units)
            if chosen_unit and name is not None and name not in units:
                self.issues.append(
                    f"{where}：这次部署的类别选了召唤物或关卡装置，但 {name} 不是干员表里干员的召唤物，"
                    f"也不是本关的关卡装置{self.devices_unknown}；请在干员表里补上它的主人，或者改选干员"
                )
            elif name is not None and name.strip() and name not in entries:
                if name not in units:
                    self.issues.append(
                        f"{where}：部署的 {name} 不在干员表里，也不是干员表里干员的召唤物或本关的关卡装置"
                        f"{self.devices_unknown}；如果是干员，请先在草稿的干员表（copilot.opers）末尾补上这名干员的条目，"
                        "写明几技能（skill）和技能用法（skill_usage）"
                    )
                elif operator:
                    self.issues.append(
                        f"{where}：写了 role 的部署按干员检查，干员 {name} 不在干员表里；"
                        f"部署的是召唤物或关卡装置 {name} 时不要写 role"
                    )
            if not is_location(action.get("location")):
                continue
            x, y = action["location"]
            if not operator:
                self.check_in_map(where, (x, y))
                direction = action.get("direction")
                facing = self.protocol.directions.get(direction) if isinstance(direction, str) else None
                if facing == "None" and name in self.directional and name not in self.devices:
                    self.issues.append(
                        f"{where}：召唤物 {name} 的攻击范围随朝向变化，部署时要选朝向，朝向不能写 None（无）；"
                        "请按视频填 Up、Right、Down 或 Left"
                    )
            else:
                candidates = [
                    (entry, form)
                    for entry in entries.get(name, [])
                    for form in self.forms(entry["name"], _role(action.get("role"), entry.get("role")))
                ]
                if (
                    not candidates
                    and _role(action.get("role"))
                    and any(self.forms(e["name"], None) for e in entries.get(name, []))
                ):
                    self.issues.append(f"{where}：干员 {name} 没有职业为 {action['role']} 的形态")
                self.check_tile(where, name, (x, y), candidates)
            cell = (x, y)
            if cell in occupied and occupied[cell].operator:
                self.issues.append(_occupied_issue(where, cell, occupied[cell]))
            else:
                occupied[cell] = _Held(where, name, id(action), operator, n, id(action) in self.added)
        return self.issues

    def check_role(self, where: str, kind: str, action: dict[str, Any]) -> None:
        """按名字找单位的动作写了职业 role（同名冲突时找干员）：这名干员要有这个职业的形态，否则 MAA 找不到这个单位。"""
        role, name = action.get("role"), action.get("name")
        profession = role_profession(role)
        if profession is not None and isinstance(name, str) and not self.forms(name, profession):
            self.issues.append(f"{where}：{_ROLE_CHECKED[kind]}写了职业 role {role}，但干员 {name} 没有这个职业的形态")

    def check_bullet_target(
        self, where: str, occupied: dict[tuple[int, int], _Held], bullet: dict[str, Any], action: dict[str, Any]
    ) -> None:
        """子弹时间和紧跟的技能、撤退要指向同一个单位（协议要求）。两者各自写了格子时以格子为准、只写名字时按名字找
        （见 _holder）；指到场上两个不同的单位时，MAA 点开的和随后操作的不是同一个，拒收。"""
        first, second = _holder(occupied, bullet, by_name=False), _holder(occupied, action, by_name=False)
        if first is not None and second is not None and first != second:
            self.issues.append(
                f"{where}：子弹时间指向 {occupied[first].name}（格子 {list(first)}），紧接着的动作指向 "
                f"{occupied[second].name}（格子 {list(second)}），两者要是同一个单位"
            )

    def move(self, where: str, occupied: dict[tuple[int, int], _Held], action: dict[str, Any]) -> None:
        """设置单位坐标：按名字找到的场上单位（见 _holder）挪到 location 那一格。那一格在地图外时拒收、单位留在原格；
        那一格有干员时报占用；有召唤物或关卡装置时推定它已经离场，这一格换成挪过来的单位。"""
        if not is_location(action.get("location")):
            return
        target = (action["location"][0], action["location"][1])
        before = len(self.issues)
        self.check_in_map(where, target)
        cell = _holder(occupied, action, by_name=True)
        if cell is None or target == cell or len(self.issues) > before:
            return
        if target in occupied and occupied[target].operator:
            self.issues.append(_occupied_issue(where, target, occupied[target]))
        else:
            occupied[target] = occupied.pop(cell)

    def check_in_map(self, where: str, cell: tuple[int, int]) -> None:
        """召唤物和关卡装置的格子只要求在地图内：游戏允许的放置以画面为准（例如望的三技能把棋子放到不可部署的地面上）。"""
        x, y = cell
        found = [
            f"{where}：格子 [{x}, {y}] 在地图外（地图 {stage.width}×{stage.height}）"
            for stage in self.maps
            if not (0 <= x < stage.width and 0 <= y < stage.height)
        ]
        self.issues += list(dict.fromkeys(found))

    def check_tile(
        self,
        where: str,
        name: str | None,
        cell: tuple[int, int],
        candidates: list[tuple[dict[str, Any], Operator]],
    ) -> None:
        """格子在地图内、可部署，并且至少有一种（条目, 形态）同时满足格子类型和几技能。"""
        x, y = cell
        found: list[str] = []
        for stage in self.maps:
            if not (0 <= x < stage.width and 0 <= y < stage.height):
                found.append(f"{where}：格子 [{x}, {y}] 在地图外（地图 {stage.width}×{stage.height}）")
                continue
            buildable = stage.tiles[y][x].get("buildableType", 0)
            if buildable not in BUILDABLE_POSITIONS:
                found.append(f"{where}：格子 [{x}, {y}] 不可部署")
                continue
            if not candidates:
                continue
            fits = [(e, f) for e, f in candidates if f.tile_positions & BUILDABLE_POSITIONS[buildable]]
            if not fits:
                kinds = "或".join(_POSITION.get(p, p) for p in sorted({f.position for _, f in candidates}))
                found.append(f"{where}：格子 [{x}, {y}] 是{_TILE_KIND[buildable]}，{name} 是{kinds}干员")
            elif not any(_skill_fits(e.get("skill"), self.skill_count(f)) for e, f in fits):
                count = max(self.skill_count(f) for _, f in fits)
                skills = "、".join(sorted({str(e.get("skill")) for e, _ in fits}))
                if any(is_int(e.get("skill")) and e["skill"] > count for e, _ in fits):
                    problem = f"只有 {count} 个技能，几技能 {skills} 超出"
                else:
                    problem = f"有 {count} 个技能，几技能要写 1–{count}"
                found.append(f"{where}：格子 [{x}, {y}] 是{_TILE_KIND[buildable]}，{name} 能部署在这里的形态{problem}")
        self.issues += list(dict.fromkeys(found))


def finalize_draft(text: str, open_res: Callable[..., Resources] = open_resources) -> dict[str, Any]:
    """返回定稿后的作业；检查不通过时抛出 DraftRejected。资源取不到时抛出 ResourceError。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise DraftRejected([f"草稿不是合法的 JSON：第 {e.lineno} 行第 {e.colno} 列，{e.msg}"]) from None
    except RecursionError:
        raise DraftRejected(["草稿的 JSON 嵌套层数太多"]) from None
    issues = _structure_issues(data)
    if issues:
        raise DraftRejected(issues)
    copilot: dict[str, Any] = data["copilot"]
    pending: list[dict[str, Any]] = data["pending"]
    generated: list[str] = data["generated_opers"]
    issues = _pending_issues(copilot, pending, generated)
    if issues:
        raise DraftRejected(issues)
    issues = _apply_choices(copilot, pending)
    if issues:
        raise DraftRejected(issues)

    res = open_res(data["resources"]["maa"], data["resources"]["gamedata"])
    protocol = load_protocol(res)
    semantics = _Semantics(res, protocol, copilot)
    issues = _apply_categories(copilot, pending, semantics)
    departures, problems = _departures(copilot, data, protocol)
    issues += problems
    links, problems = _retreat_units(copilot, data, protocol)
    issues += problems
    bullets, problems = _bullet_times(copilot, data, protocol)
    issues += problems
    added, problems = _added_departures(copilot, pending, protocol)
    issues += problems
    if issues:
        raise DraftRejected(issues)
    _follow_categories(copilot, pending, links)

    # 从后往前删除选了删除的动作。action_where 是各动作在报告问题时的位置。
    actions: list[Any] = copilot["actions"]
    originals = list(actions)
    action_where = [f"/actions/{i}" for i in range(len(actions))]
    # 后面那个动作选了删除时，写在它前面的子弹时间跟着删除（子弹时间只为它而写）
    doomed = {
        int(item["pointer"].rsplit("/", 1)[1])
        for item in pending
        if item["kind"] == ACTION and item["chosen"] == DELETE
    }
    doomed |= {bullets[i] for i in doomed if i in bullets}
    for index in sorted(doomed, reverse=True):
        del actions[index]
        del action_where[index]
    slots = [i for i in range(len(originals)) if i not in doomed]  # 各动作在原始动作里的位置，见 _frees
    _insert_missing(actions, action_where, slots, pending, doomed)
    semantics.added = {id(a) for a in actions} - {id(a) for a in originals}
    frees = _frees(originals, actions, slots, departures, added)

    # 干员表：只删除工具生成、已经没有部署动作把它当干员部署的条目；留下的条目去掉 generated 标记。
    entries = _entries(copilot)
    units = semantics.units(entries)
    deployed = {
        a["name"]
        for a in actions
        if isinstance(a, dict)
        and action_type(a, protocol) == "Deploy"
        and isinstance(a.get("name"), str)
        and _deploys_operator(a, units)
        and id(a) not in semantics.chosen_units
    }
    oper_ids: list[int] = []
    if "opers" in copilot:
        kept = []
        for i, oper in enumerate(copilot["opers"]):
            if i < len(generated) and isinstance(oper.get("name"), str) and oper["name"] not in deployed:
                continue
            kept.append({k: v for k, v in oper.items() if k != GENERATED} if isinstance(oper, dict) else oper)
            oper_ids.append(i)
        copilot["opers"] = kept

    issues = _duplicate_opers(copilot.get("opers", []), oper_ids)
    issues += check_copilot(copilot, protocol, action_where, oper_ids)
    issues += semantics.check(copilot, action_where, oper_ids, frees)
    if issues:
        raise DraftRejected([f"作业 {m}" for m in issues])
    return copilot


def _insert_missing(
    actions: list[Any], action_where: list[str], slots: list[int], pending: list[dict[str, Any]], doomed: set[int]
) -> None:
    """把核对型待确认项里补上的动作插到它指向的位置。指向的是原始下标，先减去它前面删掉的动作。删掉动作以后几项
    落在同一个位置时，先按原始下标排（删掉的动作之前补的在之后补的前面），原始下标也相同时按待确认项的先后排。
    slots 跟着插入：补上的动作记它补在第几个原始动作之前。"""
    inserts = []
    for order, item in enumerate(pending):
        if item["kind"] == REVIEW and item["chosen"] == INSERTED:
            n = int(item["pointer"].rsplit("/", 1)[1])
            inserts.append((n - sum(1 for d in doomed if d < n), n, order, item))
    for position, n, _, item in sorted(inserts, key=lambda x: x[:3], reverse=True):
        added = item["actions"]
        actions[position:position] = added
        slots[position:position] = [n] * len(added)
        action_where[position:position] = [
            f"/actions/{n} 之前补上的第 {m} 个动作（待确认项 {item['id']}）" for m in range(1, len(added) + 1)
        ]
