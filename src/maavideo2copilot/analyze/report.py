"""报告：把草稿写成一份离线的 HTML（report.html），和草稿、证据图放在同一层，供人逐个处理待确认项。

只读草稿，不重新分析视频。证据按草稿里的通用证据条目（图片、说明、视频时间）原样渲染，新增的证据类型不需要改这里。
页面不引用任何外部资源：样式内联，图片用相对路径。
"""

import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from maavideo2copilot.analyze.admission import clock
from maavideo2copilot.draft.format import (
    ACTION,
    CAMERA_MOVE,
    CATEGORY,
    DELETE,
    INSERTED,
    KEEP,
    NONE_MISSING,
    REVIEW,
    ActionTimingJSON,
    BulletTimeJSON,
    DepartureJSON,
    DifficultyBasisJSON,
    DraftJSON,
    EvidenceJSON,
    GameClockJSON,
    HintJSON,
    PendingJSON,
    UnitEventJSON,
)
from maavideo2copilot.draft.timing import BOUNDARY

REPORT_FILE = "report.html"

_ACTION_TYPES = {
    "Deploy": "部署",
    "Retreat": "撤退",
    "Skill": "技能",
    "SkillUsage": "改技能用法",
    "SetUnitLocation": "设置单位坐标",
    "BulletTime": "子弹时间",
    "SpeedUp": "切换倍速",
    "SkillDaemon": "摆完挂机（SkillDaemon）",
}
# 即时与择时：条件满足的依据（ActionTimingJSON.condition）
_CONDITIONS = {"available": "卡片可部署", "ready": "技能就绪", "previous": "上一个动作结束", "bullet": "子弹时间开始"}
_ANCHORS = {"kills": "击杀数达到 {}"}
_LEAVE_REASONS = {"defeated": "被击倒", "expired": "到时消失", "consumed": "被触发后消耗"}
_FIELDS = {
    "name": "干员",
    "role": "职业（role）",
    "location": "格子",
    "direction": "朝向",
    "skill": "几技能",
    "skill_usage": "技能用法",
}
_DIRECTIONS = {"Up": "上", "Right": "右", "Down": "下", "Left": "左", "None": "无"}
_DIFFICULTIES = {1: "普通", 2: "突袭", 3: "兼容"}
_SKILL_USAGES = {0: "不自动使用", 1: "好了就用", 2: "好了就用，有次数限制", 3: "自动判断使用时机"}
_OPERATIONS = {KEEP: "保留这个动作", DELETE: "删除这个动作"}
_REVIEWS = {NONE_MISSING: "没有漏掉动作", INSERTED: "已在这里补上漏掉的动作"}
_KINDS = {"operator": "干员", "summon": "召唤物", "device": "关卡装置"}


def write_report(out_dir: Path, draft: DraftJSON) -> str:
    """把报告写成 out_dir/report.html，返回相对 out_dir 的路径。"""
    (out_dir / REPORT_FILE).write_text(render_report(draft), "utf-8")
    return REPORT_FILE


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _literal(value: Any) -> str:
    """取值按草稿 JSON 里的写法显示，就是要写进 chosen 的样子。"""
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def _tokens(pointer: str) -> list[str]:
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer.split("/")[1:]]


def _index(tokens: list[str], key: str) -> int | None:
    """tokens 是 [key, 下标, ...] 时返回下标。"""
    if len(tokens) >= 2 and tokens[0] == key and tokens[1].isdigit():
        return int(tokens[1])
    return None


def _resolve(document: Any, tokens: list[str]) -> Any:
    for t in tokens:
        if isinstance(document, list) and t.isdigit() and int(t) < len(document):
            document = document[int(t)]
        elif isinstance(document, dict) and t in document:
            document = document[t]
        else:
            return None
    return document


def _gloss(field: str | None, value: Any) -> str | None:
    """取值的中文含义；没有固定含义时返回 None。field 为 None 表示操作型待确认项，"category" 表示类别型。"""
    if isinstance(value, bool):
        return None
    table: dict[Any, str] = {
        None: _OPERATIONS,
        "category": _KINDS,
        "review": _REVIEWS,
        "direction": _DIRECTIONS,
        "difficulty": _DIFFICULTIES,
        "skill_usage": _SKILL_USAGES,
    }.get(field, {})
    try:
        return table.get(value)
    except TypeError:  # 不可哈希的取值，例如格子
        return None


def _value(field: str | None, value: Any, literal: bool = True) -> str:
    """取值和它的中文含义。literal 为真时按 JSON 写法显示（要写进 chosen 的样子），否则字符串不带引号。"""
    gloss = _gloss(field, value)
    text = _literal(value) if literal or not isinstance(value, str) else value
    text = f"<code>{_e(text)}</code>" if literal else _e(text)
    return f'{text} <span class="gloss">{_e(gloss)}</span>' if gloss else text


def _action_title(action: Any, kind: str | None = None, stop: bool = False) -> str:
    """动作标题。召唤物和关卡装置的部署标出类别，干员的部署照旧只写名字；撤退和技能写名字，按格子写时写“按格子”；
    提前结束技能（stop）写明。"""
    if not isinstance(action, dict):
        return "动作"
    kind_of_action = action.get("type")
    title = "提前结束技能" if stop else _ACTION_TYPES.get(kind_of_action, str(kind_of_action))
    if kind_of_action == "Deploy":
        unit = _KINDS.get(kind) if kind not in (None, "operator") else None
        title += f"{unit or ''} {action.get('name') or ('（名字未定）' if unit else '（干员未定）')}"
    elif kind_of_action in ("Retreat", "Skill", "BulletTime"):
        title += f" {action['name']}" if action.get("name") else "（按格子）"
    elif kind_of_action in ("SkillUsage", "SetUnitLocation") and action.get("name"):
        title += f" {action['name']}"
    return title


def _action_label(actions: list[Any], kinds: list[Any], i: int) -> str:
    """“第 N 个动作（部署 塔露拉，格子 [5, 3]）”。"""
    action = actions[i] if i < len(actions) else None
    detail = _action_title(action, kinds[i] if i < len(kinds) else None)
    if isinstance(action, dict) and action.get("type") in _TARGETED and action.get("location") is not None:
        detail += f"，格子 {_literal(action['location'])}"
    return f"第 {i + 1} 个动作（{detail}）"


def _gap(count: int, i: int) -> str:
    """核对型待确认项指向的位置（第 i 个动作之前，从 0 数），count 是动作数。"""
    if i == 0:
        return "第 1 个动作之前"
    if i >= count:
        return f"第 {count} 个动作之后"
    return f"第 {i} 个动作和第 {i + 1} 个动作之间"


def _field(key: str, kind: Any) -> str:
    """动作字段的说法。召唤物和关卡装置的部署，name 是“名字”；干员的部署（类别未定时按干员写）是“干员”。"""
    if key == "name" and kind not in (None, "operator"):
        return "名字"
    return _FIELDS.get(key, key)


def _gaps(actions: list[Any], item: PendingJSON) -> str:
    """核对型待确认项的位置；漏认的部署可能在几个位置时都写出来。"""
    spots = [i for p in item.get("positions", [item["pointer"]]) if (i := _index(_tokens(p), "actions")) is not None]
    return "，或者".join(_gap(len(actions), i) for i in spots)


def _target(copilot: dict[str, Any], kinds: list[Any], item: PendingJSON) -> str:
    """待确认项指向哪里，用户能看懂的说法。"""
    tokens = _tokens(item["pointer"])
    if tokens == ["stage_name"]:
        return "关卡"
    if tokens == ["difficulty"]:
        return "难度：普通还是突袭"
    i = _index(tokens, "actions")
    kind = kinds[i] if i is not None and i < len(kinds) else None
    field = _field(tokens[2], kind) if len(tokens) == 3 else None
    if item["kind"] == REVIEW and i is not None:
        missed = item.get("missed_deploys")
        what = f"可能漏认了 {missed} 次部署" if missed else "可能剪掉了一段，有没有少了动作"
        return f"{_gaps(copilot.get('actions', []), item)}：{what}"
    if i is not None and len(tokens) in (2, 3):
        label = _action_label(copilot.get("actions", []), kinds, i)
        if field:
            return f"{label}的{field}"
        if item["kind"] == CATEGORY:
            options = "还是".join(_KINDS.get(c["value"], str(c["value"])) for c in item["candidates"])
            return f"{label}：部署的是{options}"
        return f"{label}：保留还是删除"
    i = _index(tokens, "opers")
    if i is not None and field:
        oper = _resolve(copilot, ["opers", str(i)])
        name = oper.get("name") if isinstance(oper, dict) else None
        return f"干员表第 {i + 1} 项（{name or '干员未定'}）的{field}"
    return "/" + "/".join(tokens)


def _anchor(tokens: list[str]) -> tuple[str, str]:
    """待确认项在报告里对应的位置：(锚点, 链接文字)。"""
    i = _index(tokens, "actions")
    if i is not None:
        return f"#a{i + 1}", "在时间线里看这个动作"
    if _index(tokens, "opers") is not None:
        return "#opers", "在干员表里看"
    return "#battle", "在对局信息里看"


def _evidence(items: list[EvidenceJSON]) -> str:
    if not items:
        return '<p class="quiet">没有证据图。</p>'
    figures = []
    for item in items:
        src = _e(quote(str(item.get("image", ""))))
        note = _e(item.get("note", ""))
        time = item.get("video_time")
        stamp = f'<span class="time">{_e(clock(time))}</span> ' if isinstance(time, int | float) else ""
        figures.append(
            f'<figure><a href="{src}" target="_blank"><img src="{src}" alt="{note}" loading="lazy"></a>'
            f"<figcaption>{stamp}{note}</figcaption></figure>"
        )
    return f'<div class="evidence">{"".join(figures)}</div>'


def _confidence(value: Any) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:.2f}"
    return '<span class="quiet">未给出</span>'


def _pending_item(copilot: dict[str, Any], kinds: list[Any], item: PendingJSON) -> str:
    pid = _e(item["id"])
    tokens = _tokens(item["pointer"])
    field = {ACTION: None, CATEGORY: "category", REVIEW: "review"}.get(item["kind"], tokens[-1] if tokens else None)
    href, link = (f"#cut-{pid}", "在时间线里看这个位置") if item["kind"] == REVIEW else _anchor(tokens)
    parts = [
        f'<section class="item" id="{pid}" aria-labelledby="{pid}-h">',
        f'<div class="item-head"><h3 id="{pid}-h"><span class="pid">{pid}</span>{_e(_target(copilot, kinds, item))}</h3>',
        f'<a href="{href}">{link}</a></div>',
        f'<p class="reason">{_e(item["reason"])}</p>',
    ]
    if item["kind"] == CATEGORY:
        i = _index(tokens, "actions")
        current = kinds[i] if i is not None and i < len(kinds) else None
        if current is not None:
            parts.append(f'<p class="current">草稿里现在按 {_value(field, current)} 写</p>')
    elif item["kind"] not in (ACTION, REVIEW):
        current = _resolve(copilot, tokens)
        shown = _value(field, current) if current is not None else '<span class="quiet">空（null）</span>'
        parts.append(f'<p class="current">草稿里现在填的是 {shown}</p>')
    if item["candidates"]:
        rows = "".join(
            f'<tr><td>{_value(field, c["value"])}</td><td class="num">{_confidence(c.get("confidence"))}</td></tr>'
            for c in item["candidates"]
        )
        parts.append(
            '<table class="candidates"><thead><tr><th scope="col">候选值</th><th scope="col" class="num">把握程度</th>'
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )
    else:
        parts.append('<p class="none">没有候选。对照证据图确定取值，按作业里这个字段的格式写进 chosen。</p>')
    parts.append(_evidence(item["evidence"]))
    parts.append("</section>")
    return "".join(parts)


# 时间线上要列出格子、朝向等字段的动作
_TARGETED = ("Deploy", "Retreat", "Skill", "SetUnitLocation", "BulletTime")


def _deploy_fields(action: dict[str, Any]) -> str:
    rows = []
    for key in ("role", "location", "direction", "skill_usage"):  # 名字已经写在动作标题里
        if key not in action:
            continue
        value = action[key]
        shown = _value(key, value, literal=False) if value is not None else '<span class="quiet">未定</span>'
        if key == "skill_usage" and _number(action.get("skill_times")):
            shown += f'<span class="gloss">，{_e(action["skill_times"])} 次</span>'
        rows.append(f"<div><dt>{_FIELDS[key]}</dt><dd>{shown}</dd></div>")
    return f'<dl class="fields">{"".join(rows)}</dl>' if rows else ""


def _moment(label: str, item: Any) -> str:
    """即时与择时里的一个时刻：游戏时钟和视频时间，读不到的不写。"""
    parts = []
    if isinstance(item, dict) and _number(item.get("game_time")):
        parts.append(f'游戏时钟 <span class="time">{_e(clock(item["game_time"]))}</span>')
    if isinstance(item, dict) and _number(item.get("video_time")):
        parts.append(f'视频 <span class="time">{_e(clock(item["video_time"]))}</span>')
    shown = " · ".join(parts) or '<span class="quiet">读不到</span>'
    return f"<div><dt>{_e(label)}</dt><dd>{shown}</dd></div>"


def _timing(timing: ActionTimingJSON | None, action: Any) -> tuple[str, set[str]]:
    """动作的即时与择时：即时动作一行带过；择时动作写延迟、条件满足和执行的时刻、所选的时机条件，附上这两个时刻的
    画面。返回（HTML，已经在这里显示过的证据图，时间线不再重复）。"""
    if not isinstance(timing, dict):
        return "", set()
    condition = _CONDITIONS.get(timing.get("condition", ""), "条件满足")
    delay = timing.get("delay")
    waited = f"{delay:.1f} 游戏秒" if _number(delay) else "读不到"
    error = timing.get("clock_error")
    unsure = (
        f'<p class="when unsure">这段时间落在变速分界附近，游戏时钟可能差 ±{error:.1f} 秒</p>' if _number(error) else ""
    )
    if timing.get("condition") == "bullet":
        pre_delay = action.get("pre_delay") if isinstance(action, dict) else None
        then = (
            f"再等 <code>pre_delay</code> {_e(pre_delay)} 毫秒执行（按慢放约 1/5 速换算）"
            if _number(pre_delay)
            else "紧接着执行"
        )
        line = f"子弹时间里：从子弹时间开始到执行过了 {_e(waited)}，{then}；时机条件写在子弹时间动作上"
        return f'<p class="timing-line">{line}</p>{unsure}', set()
    anchors = [a for a in timing.get("anchors") or () if isinstance(a, dict)]
    if not timing.get("timed"):
        if timing.get("condition") == "unknown":
            head = "即时：看不出卡片什么时候可部署，按即时处理"
        else:
            head = f"即时：{_e(condition)}后 {_e(waited)}执行"
        floor = next((a for a in anchors if a.get("field") == "kills"), None)
        pre_delay = action.get("pre_delay") if isinstance(action, dict) else None
        if floor is None:
            tail = "，不加条件"
        elif _number(pre_delay):
            # 子弹时间只等击杀数，不等后面那次部署的卡片（docs/draft.md 的“即时部署的击杀数下限”）
            since = (
                "从击杀数达到下限算起，早于上一个动作结束时从上一个动作结束算起"
                if action.get("type") == "BulletTime"
                else "从卡片可部署和击杀数达到中较晚的那一刻算起"
            )
            tail = (
                f"，写击杀数下限 <code>kills</code> {_e(floor.get('value'))}（执行那一刻的击杀数），"
                f"再等 <code>pre_delay</code> {_e(pre_delay)} 毫秒（{since}）"
            )
        else:
            tail = (
                f"，只写击杀数下限 <code>kills</code> {_e(floor.get('value'))}（执行那一刻的击杀数），"
                "不写 <code>pre_delay</code>"
            )
        return f'<p class="timing-line">{head}{tail}</p>{unsure}', set()
    wait = []
    for anchor in anchors:
        reached = anchor.get("time")
        at = (
            f'（游戏时钟 <span class="time">{_e(clock(reached["game_time"]))}</span> 达成）'
            if isinstance(reached, dict) and _number(reached.get("game_time"))
            else ""
        )
        text = _ANCHORS.get(anchor.get("field", ""), "{}").format(anchor.get("value"))
        wait.append(f"<code>{_e(anchor.get('field'))}</code> {_e(text)}{at}")
    pre_delay = action.get("pre_delay") if isinstance(action, dict) else None
    if _number(pre_delay):
        since = "达成后" if wait else "从上一个动作结束算起，"
        wait.append(f"{since}再等 <code>pre_delay</code> {_e(pre_delay)} 毫秒")
    conditions = "，".join(wait) or '<span class="quiet">没有</span>'
    rows = [
        _moment(f"条件满足（{condition}）", timing.get("condition_time")),
        _moment("执行", timing.get("execute")),
        f"<div><dt>时机条件</dt><dd>{conditions}</dd></div>",
    ]
    shown = timing.get("evidence") or []
    figures = _evidence(shown) if shown else ""
    # 游戏时钟说不准、延迟离界线不超过误差时，择时由画面上的击杀数决定，不能说延迟一定超过了界线
    near = _number(error) and _number(delay) and abs(delay - BOUNDARY) <= error
    verdict = "离即时的界线不超过时钟误差，按画面上的击杀数写成择时" if near else "超过即时的界线"
    html_ = (
        f'<div class="timing"><p class="timing-line"><strong>择时</strong>：{_e(condition)}以后等了 {_e(waited)}'
        f'才执行，{verdict}</p>{unsure}<dl class="timing-facts">{"".join(rows)}</dl>{figures}</div>'
    )
    return html_, {str(e.get("image")) for e in shown}


def _pending_links(items: list[tuple[PendingJSON, list[str]]], kind: Any) -> str:
    """时间线里一个动作的待确认项链接；kind 是这个动作部署的单位类别。"""
    if not items:
        return ""
    links = []
    for item, tokens in items:
        what = {ACTION: "保留还是删除", CATEGORY: "类别"}.get(item["kind"]) or _field(tokens[-1], kind)
        links.append(f'<a href="#{_e(item["id"])}">{_e(item["id"])} {_e(what)}</a>')
    return f'<p class="flags">待确认：{"、".join(links)}</p>'


def _hint_links(hints: list[HintJSON]) -> str:
    if not hints:
        return ""
    links = "、".join(f'<a href="#{_e(h["id"])}">{_e(h["id"])}</a>' for h in hints)
    return f'<p class="hint-links">提示：{links}</p>'


def _by_action(items: list[Any]) -> dict[int, list[Any]]:
    """按指向的动作下标分组。"""
    groups: dict[int, list[Any]] = {}
    for item in items:
        i = _index(_tokens(item["pointer"]), "actions")
        if i is not None:
            groups.setdefault(i, []).append(item)
    return groups


def _cut_row(item: PendingJSON, actions: list[Any]) -> str:
    """时间线里核对型待确认项指向的位置；可能在几个位置时显示在最早的一个，写明其他的。"""
    pid = _e(item["id"])
    span = _span(item["evidence"])
    missed = item.get("missed_deploys")
    label, what, ask = (
        ("可能漏认", f"可能漏认了 {_e(missed)} 次部署", "有没有漏掉部署")
        if missed
        else ("可能剪辑", "可能剪掉了一段", "有没有少了动作")
    )
    spots = f"，位置可能是{_e(_gaps(actions, item))}" if "positions" in item else ""
    return (
        f'<li class="cut" id="cut-{pid}"><div class="n">{label}</div><div class="body">'
        f'<p class="flags">{span}这里{what}{spots}。待确认：<a href="#{pid}">{pid} {ask}</a></p></div></li>'
    )


def _span(items: list[EvidenceJSON]) -> str:
    """几张证据图的视频时间范围。"""
    times = [e["video_time"] for e in items if isinstance(e.get("video_time"), int | float)]
    return f'<span class="time">{_e(clock(min(times)))}–{_e(clock(max(times)))}</span> ' if times else ""


def _camera_row(hint: HintJSON) -> str:
    """时间线里镜头移动的位置。"""
    hid = _e(hint["id"])
    span = _span(hint.get("evidence", []))
    return (
        f'<li class="move" id="camera-{hid}"><div class="n">镜头移动</div><div class="body">'
        f'<p class="note">{span}这里要补移动镜头动作。提示：<a href="#{hid}">{hid}</a></p></div></li>'
    )


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _when(item: Any) -> str:
    """时间线左栏标题下面的时刻：游戏时钟和视频时间，item 是带 game_time、video_time 的一项；读不到的不写。落在后期
    变速分界附近说不准的时间段里时，游戏时钟下面另起一行写上可能差的秒数。"""
    if not isinstance(item, dict):
        return ""
    lines = []
    for key, label in (("game_time", "游戏时钟"), ("video_time", "视频时间")):
        if not _number(item.get(key)):
            continue
        lines.append(f'<span class="when">{label} <span class="time">{_e(clock(item[key]))}</span></span>')
        error = item.get("game_time_error") if key == "game_time" else None
        if _number(error):
            lines.append(f'<span class="when unsure">±{error:.1f} 秒，变速分界附近说不准</span>')
    return "".join(lines)


def _event_label(item: UnitEventJSON) -> str:
    """时间线左栏的事件名。"""
    if item["kind"] == "select":
        return "点选单位"
    if item.get("trigger") == "auto":
        return "自动技能"
    if item.get("unsure"):
        return "可能释放"
    return "技能释放" if item.get("released") is not None else "技能就绪"


def _leave_row(item: DepartureJSON, actions: list[Any], kinds: list[Any]) -> str:
    """时间线里离场列表的一项：时刻、原因、是哪个单位（链接到它的部署动作），以及离场前后的画面。"""
    lid = _e(item["id"])
    unit = _index(_tokens(item["unit"]), "actions")
    who = (
        f'<p class="event-unit">单位：<a href="#a{unit + 1}">{_e(_action_label(actions, kinds, unit))}</a></p>'
        if unit is not None and unit < len(actions)
        else ""
    )
    return (
        f'<li class="leave" id="{lid}"><div class="n">离场{_when(item)}</div><div class="body">'
        f'<p class="event-line">{_e(item["message"])}</p>{who}{_evidence(item["evidence"])}</div></li>'
    )


def _leave_links(items: list[DepartureJSON]) -> str:
    """部署动作下面标出这个单位后来的离场（不写成动作）。"""
    if not items:
        return ""
    links = "、".join(
        f'<a href="#{_e(x["id"])}">{_e(x["id"])} {_e(_LEAVE_REASONS.get(x.get("reason"), "离场"))}</a>' for x in items
    )
    return f'<p class="leave-links">之后离场（不写成动作）：{links}</p>'


def _event_row(item: UnitEventJSON, actions: list[Any], kinds: list[Any]) -> str:
    """时间线里的点选场上单位和技能事件：时刻、发生了什么、是哪个单位（链接到它的部署动作），以及证据图。"""
    eid = _e(item["id"])
    unit = _index(_tokens(item["unit"]), "actions") if item.get("unit") else None
    who = (
        f'<p class="event-unit">单位：<a href="#a{unit + 1}">{_e(_action_label(actions, kinds, unit))}</a></p>'
        if unit is not None
        else ""
    )
    ready = item.get("ready")
    span = ""
    if isinstance(ready, list) and ready and isinstance(ready[0], int | float):
        gone = (
            f'，<span class="time">{_e(clock(ready[1]))}</span> 消失'
            if len(ready) > 1 and isinstance(ready[1], int | float)
            else "，之后一直在"
        )
        span = f'<p class="event-unit">就绪标记 <span class="time">{_e(clock(ready[0]))}</span> 出现{gone}</p>'
    return (
        f'<li class="event" id="{eid}"><div class="n">{_e(_event_label(item))}{_when(item)}</div><div class="body">'
        f'<p class="event-line">{_e(item["message"])}</p>{who}{span}{_evidence(item["evidence"])}</div></li>'
    )


def _timeline(draft: DraftJSON) -> str:
    actions = draft["copilot"].get("actions", [])
    evidence = draft.get("evidence", [])
    kinds = draft.get("unit_kinds", [])
    times = draft.get("action_times", [])
    pending = _by_action([item for item in draft["pending"] if item["kind"] != REVIEW])
    cuts = _by_action([item for item in draft["pending"] if item["kind"] == REVIEW])
    hints = _by_action([h for h in draft.get("hints", []) if h.get("kind") != CAMERA_MOVE])
    moves = _by_action([h for h in draft.get("hints", []) if h.get("kind") == CAMERA_MOVE])
    events = _by_action(draft.get("unit_events", []))
    leaves = _by_action(draft.get("departures", []))
    left_from: dict[int, list[DepartureJSON]] = {}  # 部署动作的下标 -> 这个单位的离场
    for x in draft.get("departures", []):
        unit = _index(_tokens(x["unit"]), "actions")
        if unit is not None:
            left_from.setdefault(unit, []).append(x)

    def happenings(i: int) -> list[str]:
        """第 i 个动作之前的离场、镜头移动、点选和技能事件，按时间排列，时刻相同时按这个次序；镜头移动按开始的时刻。"""
        rows = [(item.get("video_time"), _leave_row(item, actions, kinds)) for item in leaves.get(i, [])]
        for hint in moves.get(i, []):
            times = [e["video_time"] for e in hint.get("evidence", []) if _number(e.get("video_time"))]
            rows.append((min(times, default=None), _camera_row(hint)))
        rows += [(item.get("video_time"), _event_row(item, actions, kinds)) for item in events.get(i, [])]
        return [row for _, row in sorted(rows, key=lambda r: r[0] or 0.0)]

    timings = draft.get("action_timing", [])
    stops = {i for p in draft.get("skill_stops", []) if (i := _index(_tokens(p), "actions")) is not None}
    bullets = {
        i: item
        for item in draft.get("bullet_times", [])
        if (i := _index(_tokens(item["pointer"]), "actions")) is not None
    }
    rows = []
    for i, action in enumerate(actions):
        rows += [_cut_row(item, actions) for item in cuts.get(i, [])]
        rows += happenings(i)
        # 动作的时刻（部署是费用骤降的那一帧，没有骤降的部署是拖卡界面结束后的第一帧）写在左栏：游戏时钟和视频时间。
        # 各条证据的视频时间写在每张证据图下面。
        items = evidence[i] if i < len(evidence) else []
        targeted = isinstance(action, dict) and action.get("type") in (*_TARGETED, "SkillUsage")
        fields = _deploy_fields(action) if targeted else ""
        kind = kinds[i] if i < len(kinds) else None
        title = _action_title(action, kind, i in stops)
        flags = _pending_links([(item, _tokens(item["pointer"])) for item in pending.get(i, [])], kind)
        timing, shown = _timing(timings[i] if i < len(timings) else None, action)
        bullet = _bullet_line(bullets[i], actions, kinds) if i in bullets else ""
        rest = [e for e in items if str(e.get("image")) not in shown]
        # 证据图都已经在即时与择时里显示过时，不再写“没有证据图”
        figures = _evidence(rest) if rest or not shown else ""
        rows.append(
            f'<li class="action" id="a{i + 1}"><div class="n">动作 {i + 1}{_when(times[i] if i < len(times) else None)}</div>'
            f'<div class="body"><h3>{_e(title)}</h3>{fields}{bullet}{timing}'
            f"{flags}{_hint_links(hints.get(i, []))}{_leave_links(left_from.get(i, []))}{figures}</div></li>"
        )
    rows += [_cut_row(item, actions) for i, group in sorted(cuts.items()) if i >= len(actions) for item in group]
    rows += [row for i in sorted({*events, *leaves, *moves}) if i >= len(actions) for row in happenings(i)]
    return f'<ol class="timeline">{"".join(rows)}</ol>'


def _bullet_line(item: BulletTimeJSON, actions: list[Any], kinds: list[Any]) -> str:
    """子弹时间动作下面：作者点开干员以后在慢放（或暂停）里做了什么，以及它写在哪个动作前面。"""
    following = _index(_tokens(item["next"]), "actions")
    where = (
        f'写在<a href="#a{following + 1}">{_e(_action_label(actions, kinds, following))}</a>前面，'
        "删除那个动作时子弹时间跟着删除。"
        if following is not None and following < len(actions)
        else ""
    )
    return f'<p class="bullet-line">{_e(item["message"])}。{where}</p>'


def _hints(draft: DraftJSON) -> str:
    """提示区：不阻止定稿的说明，每条链接到它涉及的动作。"""
    hints = draft.get("hints", [])
    if not hints:
        return '<p class="quiet">没有提示。</p>'
    actions = draft["copilot"].get("actions", [])
    kinds = draft.get("unit_kinds", [])
    items = []
    for hint in hints:
        hid = _e(hint["id"])
        i = _index(_tokens(hint["pointer"]), "actions")
        if hint.get("kind") == CAMERA_MOVE:
            where = f"{_gap(len(actions), i)}：镜头移动" if i is not None else hint["pointer"]
            link = f'<a href="#camera-{hid}">在时间线里看这个位置</a>'
        else:
            where = _action_label(actions, kinds, i) if i is not None else hint["pointer"]
            link = f'<a href="#a{i + 1}">在时间线里看这个动作</a>' if i is not None else ""
        shown = _evidence(hint["evidence"]) if hint.get("evidence") else ""
        items.append(
            f'<li class="hint" id="{hid}"><div class="item-head"><h3><span class="hid">{hid}</span>{_e(where)}</h3>'
            f'{link}</div><p class="reason">{_e(hint["message"])}</p>{shown}</li>'
        )
    if any(hint.get("kind") == CAMERA_MOVE for hint in hints):
        lead = (
            '<p class="lead">提示不影响定稿。镜头移动的提示要在定稿后的作业里补上移动镜头动作；'
            "其他提示在用 MAA 运行作业时留意。</p>"
        )
    else:
        lead = '<p class="lead">提示不用处理，也不影响定稿；用 MAA 运行作业时，留意这些步骤。</p>'
    return f'{lead}<ul class="hints">{"".join(items)}</ul>'


def _optional(value: Any) -> str:
    return _e(value) if value not in (None, "") else '<span class="quiet">未提供</span>'


def _difficulty(value: Any, basis: DifficultyBasisJSON, pid: str | None) -> str:
    """难度、它的依据和证据图（开战前画面、读到目标生命的画面）；列为待确认项时链接到那一项。"""
    link = f' <a href="#{_e(pid)}">{_e(pid)}</a>' if pid else ""
    shown = f'{_value("difficulty", value)}{link}<p class="basis">依据：{_e(basis["note"])}</p>'
    return shown + (_evidence(basis["evidence"]) if basis["evidence"] else "")


def _game_clock(info: GameClockJSON) -> str:
    """游戏时钟怎么来的、用费用回复核对的结果。"""
    lead = "按画面上的倍速、暂停和慢放（拖卡、点开场上单位）重建，只写在草稿和报告里，不写进作业。"
    ratio, scale = info.get("ratio"), info.get("scale")
    segments, unsure = info.get("segments") or [], info.get("unsure") or []
    if not _number(ratio):
        check = "只有自然回费的区间不够长，没有用费用回复核对。"
    elif segments:
        shown = "；".join(
            f"{clock(s['start'])}–{clock(s['end'])}：{s['increments']} 次回费，{s['ratio']:.2f} 倍"
            + (f"，按 {s['scale']:.2f} 倍换算" if s["scale"] != 1 else "，看作没有变速")
            for s in segments
        )
        windows = "、".join(f"{clock(u['start'])}–{clock(u['end'])}（可能差 {u['error']:.1f} 秒）" for u in unsure)
        check = (
            "在只有自然回费的区间里用费用回复核对，按回费推出的游戏时间和重建的之比在对局中途变了，视频在剪辑时对其中"
            f"一段变过速，各段分别换算：{shown}。变速时刻说不准的地方，游戏时钟不精确，这里量的延迟不可靠：{windows}。"
        )
    else:
        check = (
            f"在只有自然回费的区间里用费用回复核对：{info.get('increments')} 次回费，按回费推出的游戏时间是重建的 "
            f"{ratio:.2f} 倍，"
        )
        if _number(scale) and scale != 1:
            check += f"视频在剪辑时整体变速过，游戏时钟已按 {scale:.2f} 倍换算。"
        else:
            check += "看作视频没有后期变速。"
    return f'{_e(lead)}<p class="basis">{_e(check)}</p>'


def _battle_info(draft: DraftJSON) -> str:
    copilot, source, resources = draft["copilot"], draft["source"], draft["resources"]
    battle = source.get("battle", {})
    span = f"{clock(battle['start'])}–{clock(battle['end'])}" if {"start", "end"} <= battle.keys() else "未知"
    pending = {item["pointer"]: item["id"] for item in draft["pending"]}
    rows = [
        ("关卡", f"<code>{_e(copilot.get('stage_name'))}</code>"),
        ("难度", _difficulty(copilot.get("difficulty"), draft["difficulty_basis"], pending.get("/difficulty"))),
        ("作业标题", _e(copilot.get("doc", {}).get("title", ""))),
        ("视频文件", _e(source.get("video", ""))),
        ("对局的视频时间段", f'<span class="time">{_e(span)}</span>'),
        *([("游戏时钟", _game_clock(draft["game_clock"]))] if draft.get("game_clock") else []),
        ("BV 号", _optional(source.get("bv"))),
        ("分 P", _optional(source.get("part"))),
        ("UP 主", _optional(source.get("up"))),
        ("最低 MAA 版本", f"<code>{_e(copilot.get('minimum_required', ''))}</code>"),
        ("MAA 资源提交", f'<code class="sha">{_e(resources.get("maa", ""))}</code>'),
        ("游戏数据提交", f'<code class="sha">{_e(resources.get("gamedata", ""))}</code>'),
    ]
    facts = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in rows)

    oper_rows = []
    for i, oper in enumerate(copilot.get("opers", [])):
        cells = []
        for key in ("skill", "skill_usage"):
            value = oper.get(key)
            shown = _value(key, value) if value is not None else '<span class="quiet">未定</span>'
            if key == "skill_usage" and isinstance(oper.get("skill_times"), int):
                shown += f'<span class="gloss">，{_e(oper["skill_times"])} 次</span>'
            pid = pending.get(f"/opers/{i}/{key}")
            if pid:
                shown += f' <a href="#{_e(pid)}">{_e(pid)}</a>'
            cells.append(f"<td>{shown}</td>")
        oper_rows.append(f"<tr><td>{_e(oper.get('name') or '未定')}</td>{''.join(cells)}</tr>")
    opers = (
        '<table class="opers" id="opers"><caption>干员表</caption><thead><tr><th scope="col">干员</th>'
        f'<th scope="col">几技能</th><th scope="col">技能用法</th></tr></thead><tbody>{"".join(oper_rows)}</tbody></table>'
        if oper_rows
        else '<p class="quiet" id="opers">干员表是空的。</p>'
    )
    return f'<dl class="info">{facts}</dl>{opers}'


def render_report(draft: DraftJSON) -> str:
    """报告的 HTML。"""
    copilot = draft["copilot"]
    pending = draft["pending"]
    hints = draft.get("hints", [])
    kinds = draft.get("unit_kinds", [])
    actions = copilot.get("actions", [])
    stage = copilot.get("stage_name") or "关卡未定"
    battle = draft["source"].get("battle", {})
    span = f"对局 {clock(battle['start'])}–{clock(battle['end'])}" if {"start", "end"} <= battle.keys() else ""
    counts = (f"待确认项 {len(pending)} 个", f"提示 {len(hints)} 个", f"动作 {len(actions)} 个")
    summary = " · ".join(p for p in (draft["source"].get("video", ""), span, *counts) if p)
    finalize = "在这份报告所在的目录里运行 <code>mv2c finalize draft.json --out 作业.json</code>。"
    if pending:
        categories = (
            '类别型的项填 <code>"operator"</code>（干员）、<code>"summon"</code>（召唤物）或 <code>"device"</code>（关卡装置）；'
            if any(item["kind"] == CATEGORY for item in pending)
            else ""
        )
        reviews = (
            '核对型的项填 <code>"none_missing"</code>（没有漏掉动作）或 <code>"inserted"</code>（已补上），'
            "补上的动作按作业里动作的写法写进这一项的 <code>actions</code>；"
            if any(item["kind"] == REVIEW for item in pending)
            else ""
        )
        guide = (
            "逐项对照证据图选定取值：在同一目录的 <code>draft.json</code> 里，找到 <code>pending</code> 中同一 id 的项，"
            '把取值按候选里的写法填进 <code>chosen</code>；操作型的项填 <code>"keep"</code>（保留）或 '
            f'<code>"delete"</code>（删除）；{categories}{reviews}全部填完后，{finalize}'
        )
        items = "".join(_pending_item(copilot, kinds, item) for item in pending)
    else:
        guide = f"没有待确认项。核对时间线没有问题后，{finalize}"
        items = '<p class="quiet">没有待确认项。</p>'
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>草稿报告：{_e(stage)}</title>
<style>{_STYLE}</style>
</head>
<body>
<header class="page">
<h1>草稿报告：<code>{_e(stage)}</code></h1>
<p class="summary">{_e(summary)}</p>
<p class="guide" id="guide">{guide}</p>
</header>
<nav aria-label="报告目录"><a href="#pending">待确认项 <span class="count">{len(pending)}</span></a><a href="#hints">提示 <span class="count">{len(hints)}</span></a><a href="#timeline">动作时间线 <span class="count">{len(actions)}</span></a><a href="#battle">对局信息</a></nav>
<main>
<section id="pending" aria-labelledby="pending-h"><h2 id="pending-h">待确认项</h2>{items}</section>
<section id="hints" aria-labelledby="hints-h"><h2 id="hints-h">提示</h2>{_hints(draft)}</section>
<section id="timeline" aria-labelledby="timeline-h"><h2 id="timeline-h">动作时间线</h2>{_timeline(draft)}</section>
<section id="battle" aria-labelledby="battle-h"><h2 id="battle-h">对局信息与资源版本</h2>{_battle_info(draft)}</section>
</main>
</body>
</html>
"""


_STYLE = """
:root {
  --bg: #f7f6f3; --surface: #ffffff; --ink: #1c2128; --muted: #535c66; --line: #dedad3;
  --link: #1f5c99; --attention: #a8480b; --attention-soft: #fbefe2;
  color-scheme: light;
  font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", system-ui, sans-serif;
  font-size: 15px; line-height: 1.6; color: var(--ink); background: var(--bg);
  scrollbar-color: #b9b3a9 var(--bg);
}
* { box-sizing: border-box; }
body { margin: 0; }
::selection { background: #f3d3b4; color: var(--ink); }
a { color: var(--link); text-underline-offset: 0.2em; }
a:hover { color: var(--attention); }
a:focus-visible { outline: 2px solid var(--attention); outline-offset: 2px; border-radius: 2px; }
code { font-family: ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", monospace; font-size: 0.92em; }
.sha { word-break: break-all; }
.time, .num, .count, .n { font-variant-numeric: tabular-nums; }
.quiet { color: var(--muted); }
header.page, main, nav { max-width: 1180px; margin: 0 auto; padding-left: 24px; padding-right: 24px; }
header.page { padding-top: 32px; padding-bottom: 8px; }
h1 { font-size: 1.6rem; line-height: 1.3; margin: 0 0 6px; font-weight: 650; text-wrap: balance; }
h1 code { font-size: 0.85em; }
.summary { margin: 0 0 12px; color: var(--muted); }
.guide { margin: 0; max-width: 72ch; }
nav { position: sticky; top: 0; z-index: 1; display: flex; gap: 24px; padding-top: 10px; padding-bottom: 10px;
  background: var(--bg); border-bottom: 1px solid var(--line); max-width: none;
  padding-left: max(24px, calc((100% - 1180px) / 2 + 24px)); }
nav a { text-decoration: none; font-weight: 600; }
nav .count { color: var(--muted); font-weight: 400; margin-left: 2px; }
main > section { padding-top: 40px; scroll-margin-top: 48px; }
h2 { font-size: 1.25rem; margin: 0 0 16px; font-weight: 650; }
h3 { font-size: 1.05rem; margin: 0; font-weight: 600; line-height: 1.45; }
.item, .hint { padding: 20px 0 28px; border-top: 1px solid var(--line); scroll-margin-top: 48px; }
.item:target, .hint:target, .action:target, .cut:target, .move:target, .event:target, .leave:target { background: var(--attention-soft); margin: 0 -12px; padding-left: 12px; padding-right: 12px; }
.item-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 4px 16px; }
.pid { color: var(--attention); font-weight: 700; margin-right: 10px; font-variant-numeric: tabular-nums; }
.hid { color: var(--muted); font-weight: 700; margin-right: 10px; font-variant-numeric: tabular-nums; }
.lead { margin: 0 0 8px; max-width: 72ch; color: var(--muted); }
.hints { list-style: none; margin: 0; padding: 0; }
.reason { margin: 8px 0 0; max-width: 75ch; }
.current { margin: 6px 0 0; color: var(--muted); }
.current code, .candidates code, .fields code { color: var(--ink); }
.gloss { color: var(--muted); }
.none { margin: 12px 0 0; color: var(--attention); font-weight: 600; }
table { border-collapse: collapse; }
.candidates { margin-top: 12px; min-width: 320px; }
th, td { text-align: left; padding: 6px 24px 6px 0; border-bottom: 1px solid var(--line); vertical-align: baseline; }
th { font-weight: 600; font-size: 0.9em; color: var(--muted); }
th.num, td.num { text-align: right; padding-right: 0; }
.evidence { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; margin-top: 16px; }
.item .evidence, .hint .evidence, .info .evidence { grid-template-columns: repeat(auto-fill, minmax(min(100%, 380px), 1fr)); }
.info .evidence { margin-top: 8px; }
figure { margin: 0; }
figure a { display: block; border-radius: 6px; }
figure img { display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #1c2128;
  border-radius: 6px; border: 1px solid var(--line); }
figure a:hover img { border-color: var(--attention); }
figcaption { margin-top: 6px; font-size: 0.88em; color: var(--muted); line-height: 1.5; }
figcaption .time { color: var(--ink); font-weight: 600; margin-right: 4px; }
.timeline { list-style: none; margin: 0; padding: 0; }
.action { display: grid; grid-template-columns: 112px 1fr; gap: 16px; padding: 20px 0 28px;
  border-top: 1px solid var(--line); scroll-margin-top: 48px; }
.action .n { font-weight: 600; line-height: 1.45; }
.when { display: block; font-size: 0.85em; font-weight: 400; line-height: 1.5; color: var(--muted); white-space: nowrap; }
.n > .when:first-of-type { margin-top: 4px; }
.when .time { color: var(--ink); font-weight: 600; }
.when.unsure { white-space: normal; color: var(--attention); }
.cut { display: grid; grid-template-columns: 112px 1fr; gap: 16px; padding: 12px 0 14px;
  border-top: 1px dashed var(--attention); scroll-margin-top: 48px; }
.cut .n { font-weight: 600; line-height: 1.45; color: var(--attention); }
.cut .flags { margin: 0; }
.cut .time { color: var(--ink); margin-right: 4px; }
.move { display: grid; grid-template-columns: 112px 1fr; gap: 16px; padding: 12px 0 14px;
  border-top: 1px dashed var(--muted); scroll-margin-top: 48px; }
.move .n { font-weight: 600; line-height: 1.45; }
.move .note { margin: 0; color: var(--muted); }
.move .time { color: var(--ink); font-weight: 600; margin-right: 4px; }
.event { display: grid; grid-template-columns: 112px 1fr; gap: 16px; padding: 12px 0 16px;
  border-top: 1px dotted var(--line); scroll-margin-top: 48px; }
.event .n { font-weight: 600; line-height: 1.45; color: var(--muted); }
.event-line, .bullet-line { margin: 0; max-width: 75ch; }
.bullet-line { margin-top: 8px; }
.event-unit .time { color: var(--ink); font-weight: 600; margin-right: 4px; }
.event-unit { margin: 4px 0 0; color: var(--muted); }
.event .evidence, .leave .evidence { margin-top: 10px; }
.leave { display: grid; grid-template-columns: 112px 1fr; gap: 16px; padding: 12px 0 16px;
  border-top: 1px dotted var(--line); scroll-margin-top: 48px; }
.leave .n { font-weight: 600; line-height: 1.45; color: var(--muted); }
.fields { display: flex; flex-wrap: wrap; gap: 4px 32px; margin: 8px 0 0; }
.fields > div, .info > div, .timing-facts > div { display: flex; gap: 8px; }
.timing-line { margin: 8px 0 0; color: var(--muted); }
.timing-line strong { color: var(--ink); font-weight: 600; }
.timing { margin-top: 12px; padding-top: 10px; border-top: 1px dotted var(--line); }
.timing .timing-line { margin-top: 0; }
.timing p.when.unsure { display: block; margin: 4px 0 0; }
.timing-facts { display: grid; gap: 2px; margin: 8px 0 0; }
.timing-facts dt { flex: 0 0 11em; }
.timing-facts .time { color: var(--ink); font-weight: 600; }
dt { color: var(--muted); }
dd { margin: 0; }
.info dd { flex: 1; min-width: 0; }
.basis { margin: 2px 0 0; color: var(--muted); }
.flags { margin: 8px 0 0; color: var(--attention); font-weight: 600; }
.flags a { font-weight: 600; }
.hint-links, .leave-links { margin: 8px 0 0; color: var(--muted); }
.info { display: grid; gap: 8px; margin: 0; }
.info dt { flex: 0 0 9em; }
.opers { margin: 32px 0 64px; scroll-margin-top: 48px; }
.opers caption { text-align: left; font-weight: 600; padding-bottom: 8px; }
@media (max-width: 640px) {
  header.page, main { padding-left: 16px; padding-right: 16px; }
  nav { gap: 16px; padding-left: 16px; }
  .action, .cut, .move, .event, .leave { grid-template-columns: 1fr; gap: 4px; }
  .when { display: inline; margin-left: 12px; }
  .n > .when:first-of-type { margin-top: 0; }
  .candidates { min-width: 0; width: 100%; }
}
"""
