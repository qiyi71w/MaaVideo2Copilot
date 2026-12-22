"""MAA 作业协议：从固定提交的协议文档读出取值范围，并检查作业是否符合协议。"""

import math
import re
from dataclasses import dataclass
from typing import Any

from maavideo2copilot.resources import ResourceError, Resources

# 时机条件和前置延时：字段 -> 允许的最小值（None 表示可以是任意整数，例如 cost_changes 可以是负数）。生成的作业只写
# kills 和 pre_delay（ADR-0002），人写的其他条件也按协议检查。
TIMING_FIELDS: dict[str, int | None] = {
    "kills": 0,
    "costs": 0,
    "cost_changes": None,
    "cooling": -1,
    "elapsed_time": 0,
    "pre_delay": 0,
    "post_delay": 0,
}

# 各动作类型（英文名）的必填字段；元组表示其中至少填一个。
REQUIRED_FIELDS: dict[str, tuple[str | tuple[str, ...], ...]] = {
    "Deploy": ("name", "location", "direction"),
    "Skill": (("name", "location"),),
    "SkillUsage": (("name", "location"), "skill_usage"),
    "BulletTime": (("name", "location"),),
    "Retreat": (("name", "location"),),
    "MoveCamera": ("distance",),
    "Click": (("rect", "location"),),
    "Swipe": ("begin", "end"),
    "SetUnitLocation": ("name", "location"),
}

# MAA 读作业时 role 只认这 8 个职业名（不区分大小写，见 MaaCore 的 parse_role_type），其他写法当作没写。
# 值是干员数据的 profession。
ROLES = {
    role: role.upper() for role in ("caster", "medic", "pioneer", "sniper", "special", "support", "tank", "warrior")
}


def role_profession(role: Any) -> str | None:
    """作业里 role 的写法对应的 profession；不是 8 个职业名之一时返回 None。"""
    return ROLES.get(role.lower()) if isinstance(role, str) else None


def _role_issue(where: str, owner: dict[str, Any]) -> list[str]:
    if "role" in owner and role_profession(owner["role"]) is None:
        names = "、".join(ROLES)
        return [f"{where}：role 必须是 MAA 认识的职业名之一（{names}，不区分大小写），现在是 {owner['role']!r}"]
    return []


_ALTERNATIVES = re.compile(r'^\s*//\s*("[^"]+"(?:\s*\|\s*"[^"]+")+)\s*$', re.MULTILINE)
_MINIMUM_REQUIRED = re.compile(r'"minimum_required"\s*:\s*"([^"]+)"')
_VERSION = re.compile(r"v\d+(\.\d+)*(-[0-9A-Za-z.]+)?")


@dataclass(frozen=True)
class CopilotProtocol:
    minimum_required: str  # 协议文档示例里的版本号
    action_types: dict[str, str]  # 中英文写法 -> 英文名
    directions: dict[str, str]  # 中英文写法 -> 英文名


def parse_protocol(doc: str) -> CopilotProtocol:
    """从协议文档（docs/zh-cn/protocol/copilot-schema.md）的注释里读出取值列表。"""
    lists = [re.findall(r'"([^"]+)"', m.group(1)) for m in _ALTERNATIVES.finditer(doc)]
    version = _MINIMUM_REQUIRED.search(doc)
    if version is None:
        raise ResourceError("MAA 作业协议文档里找不到 minimum_required 的示例")
    return CopilotProtocol(
        minimum_required=version.group(1),
        action_types=_aliases(lists, "Deploy"),
        directions=_aliases(lists, "Left"),
    )


def _aliases(lists: list[list[str]], anchor: str) -> dict[str, str]:
    """找到含 anchor 的英文取值列表；紧接着的等长列表是对应的中文写法。"""
    for i, names in enumerate(lists):
        if anchor in names:
            aliases = {n: n for n in names}
            if i + 1 < len(lists) and len(lists[i + 1]) == len(names):
                aliases.update(zip(lists[i + 1], names))
            return aliases
    raise ResourceError(f"MAA 作业协议文档里找不到含 {anchor} 的取值列表")


def load_protocol(res: Resources) -> CopilotProtocol:
    return parse_protocol(res.copilot_protocol())


def action_type(action: dict[str, Any], protocol: CopilotProtocol) -> str | None:
    """动作类型的英文名；没写 type 时按协议默认为 Deploy，写了不认识的值时返回 None。"""
    t = action.get("type", "Deploy")
    return protocol.action_types.get(t) if isinstance(t, str) else None


def is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _is_name(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def is_location(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(is_int(c) for c in v)


def _is_rect(v: Any) -> bool:
    """720p 基准的像素矩形 [x, y, 宽, 高]；与 MAA 的解析一致，宽和高不能为 0。"""
    return isinstance(v, list) and len(v) == 4 and all(is_int(c) for c in v) and v[2] != 0 and v[3] != 0


# 干员条目 requirements（练度要求）里各项的取值范围；-1 表示不作要求。module_level、potential 协议标明暂不支持，只要求是整数。
_REQUIREMENTS = {
    "elite": range(-1, 3),
    "level": None,
    "skill_level": range(-1, 11),
    "module": range(-1, 6),
    "module_level": None,
    "potential": None,
}


def _check_oper(where: str, oper: Any, human: bool = False) -> list[str]:
    """干员条目的协议检查。human：人写作业（见 check_human_copilot），技能用法可以不写，role 写的不是职业名时 MAA 当作
    没写，不算问题。"""
    if not isinstance(oper, dict):
        return [f"{where}：干员条目必须是对象"]
    if human:
        oper = {k: v for k, v in oper.items() if v is not None}
    issues = []
    if not _is_name(oper.get("name")):
        issues.append(f"{where}：name 必须是非空字符串")
    skill = oper.get("skill")
    # 协议里 skill 可以不写（默认 0），取值 0–3；与这名干员实际技能数量的对照在语义检查里做。
    if "skill" in oper and not (is_int(skill) and 0 <= skill <= 3):
        issues.append(f"{where}：几技能（skill）必须是 0–3 的整数，现在是 {skill!r}")
    usage = oper.get("skill_usage")
    if not (human and "skill_usage" not in oper or is_int(usage) and 0 <= usage <= 3):
        issues.append(f"{where}：技能用法（skill_usage）必须是 0–3 的整数，现在是 {usage!r}")
    if "skill_times" in oper and not (is_int(oper["skill_times"]) and oper["skill_times"] >= 1):
        issues.append(f"{where}：技能使用次数（skill_times）必须是正整数，现在是 {oper['skill_times']!r}")
    requirements = oper.get("requirements", {})
    if not isinstance(requirements, dict):
        issues.append(f"{where}：练度要求（requirements）必须是对象，现在是 {requirements!r}")
        requirements = {}
    for key, allowed in _REQUIREMENTS.items():
        value = requirements.get(key)
        if key in requirements and not (is_int(value) and (allowed is None or value in allowed)):
            span = f" {allowed.start}–{allowed.stop - 1} 的" if allowed is not None else "一个"
            issues.append(f"{where}：练度要求 requirements.{key} 必须是{span}整数，现在是 {value!r}")
    return issues if human else issues + _role_issue(where, oper)


def _check_action(where: str, action: Any, protocol: CopilotProtocol, human: bool = False) -> list[str]:
    """动作的协议检查。human：人写作业（见 check_human_copilot），部署的必填字段留给比较时的语义检查（召唤物可以不写
    朝向，标签更正可以把格子、朝向设成 null 表示不比较），role 写的不是职业名时当作没写。"""
    if not isinstance(action, dict):
        return [f"{where}：动作必须是对象"]
    if human:
        action = {k: v for k, v in action.items() if v is not None}
    issues = []
    kind = action_type(action, protocol)
    if kind is None:
        issues.append(f"{where}：动作类型 {action.get('type')!r} 不在作业协议里")
    for required in () if human and kind == "Deploy" else REQUIRED_FIELDS.get(kind, ()):
        options = required if isinstance(required, tuple) else (required,)
        if not any(action.get(f) is not None for f in options):
            issues.append(f"{where}：{kind} 动作缺少必填字段 {' 或 '.join(options)}")
    if "name" in action and not _is_name(action["name"]):
        issues.append(f"{where}：name 必须是非空字符串，现在是 {action['name']!r}")
    if not human:
        issues += _role_issue(where, action)
    if "location" in action and not is_location(action["location"]):
        issues.append(f"{where}：location 必须是两个整数 [列, 行]，现在是 {action['location']!r}")
    if "direction" in action and not (
        isinstance(action["direction"], str) and action["direction"] in protocol.directions
    ):
        issues.append(f"{where}：朝向 {action['direction']!r} 不在作业协议里")
    for key in ("rect", "begin", "end"):
        if key in action and not _is_rect(action[key]):
            issues.append(f"{where}：{key} 必须是四个整数 [x, y, 宽, 高]，宽和高不能为 0，现在是 {action[key]!r}")
    if "distance" in action and not (
        isinstance(action["distance"], list)
        and len(action["distance"]) == 2
        and all(map(_is_number, action["distance"]))
    ):
        issues.append(f"{where}：distance 必须是两个数 [x, y]，现在是 {action['distance']!r}")
    if "skill_usage" in action and not (is_int(action["skill_usage"]) and 0 <= action["skill_usage"] <= 3):
        issues.append(f"{where}：技能用法（skill_usage）必须是 0–3 的整数，现在是 {action['skill_usage']!r}")
    if "skill_times" in action and not (is_int(action["skill_times"]) and action["skill_times"] >= 1):
        issues.append(f"{where}：技能使用次数（skill_times）必须是正整数，现在是 {action['skill_times']!r}")
    for key, low in TIMING_FIELDS.items():
        if key in action and not (is_int(action[key]) and (low is None or action[key] >= low)):
            bound = "整数" if low is None else f"不小于 {low} 的整数"
            issues.append(f"{where}：{key} 必须是{bound}，现在是 {action[key]!r}")
    return issues


def check_copilot(
    copilot: dict[str, Any],
    protocol: CopilotProtocol,
    action_where: list[str],
    oper_ids: list[int],
) -> list[str]:
    """按作业协议检查作业。action_where 是各动作报告问题时的位置（草稿里的原始位置，补上的动作另有写法），
    oper_ids 是干员条目在草稿里的原始下标。"""
    issues = []
    if not _is_name(copilot.get("stage_name")):
        issues.append("/stage_name：必填，必须是非空字符串")
    version = copilot.get("minimum_required")
    if not (isinstance(version, str) and _VERSION.fullmatch(version)):
        issues.append(f"/minimum_required：必填，必须是 MAA 版本号，例如 v6.7.0，现在是 {version!r}")
    difficulty = copilot.get("difficulty", 0)
    if not (is_int(difficulty) and 0 <= difficulty <= 3):
        issues.append(f"/difficulty：必须是 0–3 的整数，现在是 {difficulty!r}")
    if not isinstance(copilot.get("doc", {}), dict):
        issues.append("/doc：必须是对象")
    for i, oper in zip(oper_ids, copilot.get("opers", [])):
        issues += _check_oper(f"/opers/{i}", oper)
    groups = copilot.get("groups", [])
    if not isinstance(groups, list):
        issues.append("/groups：必须是数组")
        groups = []
    for g, group in enumerate(groups):
        if not (isinstance(group, dict) and _is_name(group.get("name")) and isinstance(group.get("opers"), list)):
            issues.append(f"/groups/{g}：群组必须有非空的 name 和 opers 数组")
            continue
        if not group["opers"]:
            issues.append(f"/groups/{g}：群组里至少要有一名干员")
        for j, oper in enumerate(group["opers"]):
            issues += _check_oper(f"/groups/{g}/opers/{j}", oper)
    actions = copilot["actions"]
    for where, action in zip(action_where, actions):
        issues += _check_action(where, action, protocol)
    for where, action, following in zip(action_where, actions, actions[1:]):
        issues += _check_bullet(where, action, following, protocol)
    return issues


def check_human_copilot(copilot: Any, protocol: CopilotProtocol) -> list[str]:
    """人写作业的结构和字段类型检查（评估拿它当参照之前）：动作列表、干员表和干员组是数组，各动作、各干员条目按协议
    检查字段类型和非部署动作的必填字段（设置单位坐标要同时写 name 和 location）。值为 null 的字段当作没写（标签更正
    用 null 表示不比较）；部署的必填字段、role 不是职业名（MAA 当作没写）、技能用法没写，由比较时的语义检查处理。"""
    if not isinstance(copilot, dict):
        return ["/：作业必须是对象"]
    actions = copilot.get("actions")
    if not isinstance(actions, list):
        return ["/actions：必须是数组"]
    issues = []
    for key in ("opers", "groups"):
        if copilot.get(key) is not None and not isinstance(copilot[key], list):
            issues.append(f"/{key}：必须是数组")
    for i, oper in enumerate(copilot.get("opers") if isinstance(copilot.get("opers"), list) else []):
        issues += _check_oper(f"/opers/{i}", oper, human=True)
    for g, group in enumerate(copilot.get("groups") if isinstance(copilot.get("groups"), list) else []):
        if not (isinstance(group, dict) and _is_name(group.get("name")) and isinstance(group.get("opers"), list)):
            issues.append(f"/groups/{g}：群组必须有非空的 name 和 opers 数组")
            continue
        for j, oper in enumerate(group["opers"]):
            issues += _check_oper(f"/groups/{g}/opers/{j}", oper, human=True)
    for i, action in enumerate(actions):
        issues += _check_action(f"/actions/{i}", action, protocol, human=True)
    return issues


def _check_bullet(where: str, action: Any, following: Any, protocol: CopilotProtocol) -> list[str]:
    """子弹时间后面紧接着技能或撤退时，要填和那个动作相同的 name 或 location（协议文档的写法）。"""
    if not (isinstance(action, dict) and isinstance(following, dict)) or action_type(action, protocol) != "BulletTime":
        return []
    kind = action_type(following, protocol)
    if kind not in ("Skill", "Retreat"):
        return []
    same = any(action.get(key) is not None and action.get(key) == following.get(key) for key in ("name", "location"))
    if same:
        return []
    return [
        f"{where}：子弹时间后面紧接着{'技能' if kind == 'Skill' else '撤退'}，要填和那个动作相同的 name 或 location"
    ]
