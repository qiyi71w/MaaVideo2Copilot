"""样本清单：读取并检查清单，找到每个样本的视频，取得人写作业并应用标签更正。格式见 docs/evaluation.md。"""

import copy
import http.client
import json
import re
import urllib.request
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from maavideo2copilot.draft.finalize import locate
from maavideo2copilot.draft.protocol import CopilotProtocol, action_type, is_int
from maavideo2copilot.evaluate.compare import (
    DIFFICULTY,
    InvalidReference,
    check_reference,
    check_structure,
    operator_entries,
)
from maavideo2copilot.observation import SkillTrigger
from maavideo2copilot.resources import Resources, UnknownOperator

# MAA 不会点技能按钮释放的两种技能：自动触发和被动。
SELF_TRIGGERED = {SkillTrigger.AUTO, SkillTrigger.PASSIVE}

COPILOT_SITE = "https://prts.maa.plus/copilot/get/{id}"
_SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_INDEX = re.compile(r"0|[1-9][0-9]*")


class ManifestError(Exception):
    """清单或人写作业有问题，评估没有开始；消息是给用户看的原因。"""


@dataclass(frozen=True)
class Correction:
    pointer: str  # 人写作业内的 JSON Pointer；对象成员可以原来没有，数组元素必须已存在
    value: Any
    reason: str


@dataclass(frozen=True)
class StopNote:
    """提前结束技能的标注：人写作业（应用标签更正后）第 action 个动作是按 STOP 提前结束技能的技能动作，不是一次释放。"""

    action: int
    reason: str


@dataclass(frozen=True)
class ReleaseNote:
    """一名干员在这个对局里放技能的标注：放了几次（提前结束技能不算），有没有技能好了却放着不用。看不清的一项是 None。"""

    operator: str
    releases: int | None
    unused: bool | None
    reason: str


@dataclass(frozen=True)
class Sample:
    id: str
    video: str  # 视频根目录下的相对路径，或者绝对路径
    battle: int
    copilot: int | str  # 作业站 id，或者本地作业文件（相对清单所在目录）
    bv: str
    part: int
    notes: str
    corrections: tuple[Correction, ...]
    stops: tuple[StopNote, ...] = ()
    releases: tuple[ReleaseNote, ...] = ()

    @property
    def unverifiable(self) -> frozenset[str]:
        """标签更正写了 null 的位置：这个字段参照无法核对，评估不比较（见 compare.reference_deploys 和 compare.compare）。
        更正按顺序生效：后面的更正又改了同一处，或者换掉了它所在的对象时，标注不再有效。"""
        marks: set[str] = set()
        for c in self.corrections:
            marks = {m for m in marks if m != c.pointer and not m.startswith(f"{c.pointer}/")}
            if c.value is None:
                marks.add(c.pointer)
        return frozenset(marks)

    @property
    def difficulty(self) -> int | None:
        """标签更正标的难度（见 compare.compare）；没标，或者标为参照无法核对时是 None。人写作业原来写的难度没有核对过，不用。"""
        return next((c.value for c in reversed(self.corrections) if c.pointer == DIFFICULTY), None)

    @property
    def skill_stops(self) -> frozenset[int]:
        """人写作业里表示提前结束技能的技能动作的下标（见 compare.compare 的 stops）。"""
        return frozenset(s.action for s in self.stops)

    @property
    def skill_releases(self) -> dict[str, tuple[int | None, bool | None]]:
        """各干员放了几次技能、有没有好了却放着不用（见 compare.compare 的 releases）。"""
        return {r.operator: (r.releases, r.unused) for r in self.releases}


@dataclass(frozen=True)
class Case:
    """准备好的样本：视频路径、应用过标签更正的人写作业，以及这份作业里可以部署的召唤物和关卡装置的名字、
    干员表里没有技能的干员的名字、干员表里朝向不影响执行的干员的名字，以及各干员的自动触发和被动技能（几技能）。"""

    sample: Sample
    video: Path
    reference: dict[str, Any]
    units: frozenset[str] = frozenset()
    skill_less: frozenset[str] = frozenset()
    symmetric: frozenset[str] = frozenset()
    self_triggered: Mapping[str, frozenset[int]] = field(default_factory=dict)


def _text(item: dict[str, Any], key: str, where: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{where} 的 {key} 必须是非空字符串")
    return value


def _positive(item: dict[str, Any], key: str, where: str) -> int:
    value = item.get(key)
    if not is_int(value) or value < 1:
        raise ManifestError(f"{where} 的 {key} 必须是从 1 开始的整数")
    return value


def _corrections(item: dict[str, Any], where: str) -> tuple[Correction, ...]:
    raw = item.get("corrections", [])
    if not isinstance(raw, list):
        raise ManifestError(f"{where} 的 corrections 必须是列表")
    result = []
    for n, c in enumerate(raw, 1):
        at = f"{where} 的第 {n} 条标签更正"
        if not isinstance(c, dict) or "value" not in c:
            raise ManifestError(f"{at} 必须是含 pointer、value、reason 的对象")
        pointer = _text(c, "pointer", at)
        if not pointer.startswith("/"):
            raise ManifestError(f"{at} 的 pointer 必须是以 / 开头的 JSON Pointer")
        value = c["value"]
        if pointer == DIFFICULTY and not (value is None or is_int(value) and value in (1, 2)):
            raise ManifestError(f"{at} 标的难度必须是对局里打的那一种：1（普通）或 2（突袭），看不出来时写 null")
        result.append(Correction(pointer, value, _text(c, "reason", at)))
    return tuple(result)


def _stops(item: dict[str, Any], where: str) -> tuple[StopNote, ...]:
    raw = item.get("skill_stops", [])
    if not isinstance(raw, list):
        raise ManifestError(f"{where} 的 skill_stops 必须是列表")
    result = []
    for n, s in enumerate(raw, 1):
        at = f"{where} 的第 {n} 条提前结束技能标注"
        if not isinstance(s, dict) or not is_int(s.get("action")) or s["action"] < 0:
            raise ManifestError(f"{at} 必须是含 action（人写作业动作的下标，从 0 数）和 reason 的对象")
        result.append(StopNote(s["action"], _text(s, "reason", at)))
    return tuple(result)


def _releases(item: dict[str, Any], where: str) -> tuple[ReleaseNote, ...]:
    raw = item.get("skill_releases", [])
    if not isinstance(raw, list):
        raise ManifestError(f"{where} 的 skill_releases 必须是列表")
    result: list[ReleaseNote] = []
    for n, r in enumerate(raw, 1):
        at = f"{where} 的第 {n} 条放技能标注"
        if not isinstance(r, dict) or not {"releases", "unused"} <= r.keys():
            raise ManifestError(f"{at} 必须是含 operator、releases、unused 和 reason 的对象，看不清的写 null")
        operator = _text(r, "operator", at)
        releases, unused = r["releases"], r["unused"]
        if not (releases is None or is_int(releases) and releases >= 0):
            raise ManifestError(f"{at} 的 releases 必须是放技能的次数（从 0 开始的整数），看不清时写 null")
        if not (unused is None or isinstance(unused, bool)):
            raise ManifestError(f"{at} 的 unused 必须是 true 或 false，看不清时写 null")
        if any(note.operator == operator for note in result):
            raise ManifestError(f"{at} 的干员 {operator} 前面已经标注过")
        result.append(ReleaseNote(operator, releases, unused, _text(r, "reason", at)))
    return tuple(result)


def _sample(item: Any, n: int) -> Sample:
    where = f"第 {n} 个样本"
    if not isinstance(item, dict):
        raise ManifestError(f"{where} 必须是 JSON 对象")
    sample_id = _text(item, "id", where)
    if not _SAMPLE_ID.fullmatch(sample_id):
        raise ManifestError(f"{where} 的 id 只能用字母、数字、点、下划线和连字符，并以字母或数字开头：{sample_id}")
    where = f"样本 {sample_id}"
    copilot = item.get("copilot")
    if not ((is_int(copilot) and copilot > 0) or (isinstance(copilot, str) and copilot.strip())):
        raise ManifestError(f"{where} 的 copilot 必须是作业站 id（正整数）或本地作业文件的路径")
    return Sample(
        id=sample_id,
        video=_text(item, "video", where),
        battle=_positive(item, "battle", where),
        copilot=copilot,
        bv=_text(item, "bv", where),
        part=_positive(item, "part", where),
        notes=_text(item, "notes", where),
        corrections=_corrections(item, where),
        stops=_stops(item, where),
        releases=_releases(item, where),
    )


def parse_manifest(text: str) -> list[Sample]:
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ManifestError(f"清单不是合法的 JSON：{e}") from None
    if not isinstance(data, dict) or not isinstance(data.get("samples"), list) or not data["samples"]:
        raise ManifestError("清单必须是含非空 samples 列表的 JSON 对象")
    samples = [_sample(item, n) for n, item in enumerate(data["samples"], 1)]
    seen: set[str] = set()
    for s in samples:
        if s.id in seen:
            raise ManifestError(f"样本 id 重复：{s.id}")
        seen.add(s.id)
    return samples


def resolve_video(sample: Sample, root: Path | None) -> Path:
    path = Path(sample.video).expanduser()
    if path.is_absolute():
        return path
    if root is None:
        raise ManifestError(
            f"样本 {sample.id} 的视频 {sample.video} 不是绝对路径，需要用 --video-root 或环境变量 MV2C_VIDEO_ROOT 指定视频根目录"
        )
    return root / path


def fetch_copilot(copilot_id: int) -> Any:
    """从作业站取作业；作业 JSON 以字符串形式放在响应的 data.content 里。"""
    url = COPILOT_SITE.format(id=copilot_id)
    request = urllib.request.Request(url, headers={"User-Agent": "MaaVideo2Copilot"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.load(response)
        return json.loads(body["data"]["content"])
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as e:
        raise ManifestError(f"取不到作业站的作业 {copilot_id}：{e}") from None


def _read_copilot(path: Path) -> Any:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as e:
        raise ManifestError(f"读不到作业文件 {path}：{e}") from None


def _container(doc: Any, pointer: str) -> Any:
    if pointer == "":
        return doc
    target = locate(doc, pointer)
    return None if target is None else target[0][target[1]]


def apply_corrections(copilot: Any, corrections: tuple[Correction, ...]) -> Any:
    """返回应用了标签更正的副本：把每条更正的 value 写到 pointer 指向的位置。

    pointer 指向对象的成员时，成员可以原来没有（例如补上干员表里没写的 skill）；指向数组元素时，元素必须已存在。
    """
    corrected = copy.deepcopy(copilot)
    for c in corrections:
        parent_pointer, _, last = c.pointer.rpartition("/")
        key: Any = last.replace("~1", "/").replace("~0", "~")
        parent = _container(corrected, parent_pointer)
        if isinstance(parent, list) and _INDEX.fullmatch(key) and int(key) < len(parent):
            key = int(key)
        elif not isinstance(parent, dict):
            raise ManifestError(f"标签更正指向的位置在人写作业里不存在：{c.pointer}")
        parent[key] = copy.deepcopy(c.value)
    return corrected


def prepare(
    manifest: Path,
    video_root: Path | None,
    protocol: CopilotProtocol,
    fetch: Callable[[int], Any] = fetch_copilot,
    units: Callable[[Any], Collection[str]] = lambda copilot: (),
    skill_less: Callable[[Any], Collection[str]] = lambda copilot: (),
    symmetric: Callable[[Any], Collection[str]] = lambda copilot: (),
    self_triggered: Callable[[Any], Mapping[str, frozenset[int]]] = lambda copilot: {},
) -> list[Case]:
    """读清单，找到各样本的视频，取得人写作业并应用标签更正；有任何问题都在运行 analyze 之前报出。
    units 给出一份作业里可以部署的召唤物和关卡装置的名字（draft.finalize.copilot_units），用来判断部署的类别；
    skill_less 给出干员表里没有技能的干员的名字（draft.finalize.skill_less_operators），这些干员不比较几技能；
    symmetric 给出干员表里朝向不影响执行的干员的名字（analyze.identity.symmetric_operators；经标签更正换上的干员组里的
    干员也算），工具没有问朝向时这些干员的朝向不比较；self_triggered 给出各干员的自动触发和被动技能
    （self_triggered_skills），用这些技能时技能用法不影响执行。"""
    try:
        text = manifest.read_text("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ManifestError(f"读不到样本清单 {manifest}：{e}") from None
    cases = []
    for sample in parse_manifest(text):
        video = resolve_video(sample, video_root)
        if not video.is_file():
            raise ManifestError(f"样本 {sample.id} 的视频文件不存在：{video}")
        if isinstance(sample.copilot, int):
            raw = fetch(sample.copilot)
        else:
            raw = _read_copilot(manifest.parent / Path(sample.copilot).expanduser())
        try:
            reference = apply_corrections(raw, sample.corrections)
        except ManifestError as e:
            raise ManifestError(f"样本 {sample.id}：{e}") from None
        try:
            check_structure(reference, protocol, sample.unverifiable)  # 取召唤物名、技能表之前先确认结构
            names = frozenset(units(reference))
            no_skills = frozenset(skill_less(reference))
            deploys = check_reference(reference, protocol, names, no_skills, sample.unverifiable)
        except InvalidReference as e:
            raise ManifestError(f"样本 {sample.id} 的人写作业不能用来比较：{e}") from None
        actions = reference.get("actions", [])
        for s in sample.stops:
            if not (s.action < len(actions) and action_type(actions[s.action], protocol) == "Skill"):
                raise ManifestError(f"样本 {sample.id} 的提前结束技能标注指向的 /actions/{s.action} 不是技能动作")
        operators = {d.operator for d in deploys if d.is_operator}
        for r in sample.releases:
            if r.operator not in operators:
                raise ManifestError(f"样本 {sample.id} 的放技能标注写的 {r.operator} 不是人写作业里部署的干员")
        symmetric_names = frozenset(symmetric({"opers": list(operator_entries(reference).values())}))
        triggered = self_triggered(reference)
        cases.append(Case(sample, video, reference, names, no_skills, symmetric_names, triggered))
    return cases


def self_triggered_skills(res: Resources, copilot: Any) -> dict[str, frozenset[int]]:
    """人写作业干员表和干员组里各干员的自动触发和被动技能（几技能，从 1 数），按资源层的触发方式（Skill.trigger）判断。
    MAA 只点手动技能的按钮，这些技能不论技能用法写什么都一样。同名的几个形态都有第 n 个技能时，都是自动或被动才算；
    游戏数据里没有的干员不算。"""
    result = {}
    for name in operator_entries(copilot):
        kinds: dict[int, set[SkillTrigger]] = {}
        for form in res.operators(name):
            try:
                skills = res.skills(form.char_id)
            except UnknownOperator:
                continue
            for n, skill in enumerate(skills, 1):
                kinds.setdefault(n, set()).add(skill.trigger)
        triggered = frozenset(n for n, seen in kinds.items() if seen <= SELF_TRIGGERED)
        if triggered:
            result[name] = triggered
    return result
