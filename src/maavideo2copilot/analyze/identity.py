"""干员身份与几技能：把信息面板和编队界面上读到的文字对到干员数据上。

- 干员名：在干员数据的全部名字里取最接近的。
- 技能名：只在这名干员自己的技能列表里取最接近的，换算成几技能。
- 精英化：面板上的精英化是图标，读不成文字；读它旁边的等级，按这名干员各精英阶段的等级上限排除不可能的阶段。
- 把握程度 = OCR 置信度 × 文字相似度，再在读到的各帧之间取平均。

一帧里读到的文字和任何名字都不像（相似度低于 _MIN_SIMILARITY），按这一帧没读到处理，不计入平均。
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText
from maavideo2copilot.observation import Candidate, Flag
from maavideo2copilot.resources import Operator, ResourceError, Skill

_MIN_SIMILARITY = 0.5  # 文字与名字的相似度低于它就不算这个名字
_MAX_CANDIDATES = 5
_MIN_CONFIDENCE = 0.01
_POSITION_MARGIN = 0.2  # 把握与最高候选相差不超过它的干员，都参与格子类型约束
_ROSTER_CONFIDENCE = 0.8  # 编队界面上一张卡的读数至少要有这个把握才算这名干员
_ROSTER_SHARE = 0.5  # 在编队界面这么多比例的帧里都读到，才算进编队名单


class OperatorCatalog(Protocol):
    """识别干员要用到的游戏数据，由 Resources 提供。"""

    def operator_names(self) -> list[str]: ...

    def operators(self, name: str) -> list[Operator]: ...

    def skills(self, char_id: str) -> list[Skill]: ...

    def max_levels(self, char_id: str) -> tuple[int, ...]: ...


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def similarity(a: str, b: str) -> float:
    """1 减去编辑距离占较长一方长度的比例。"""
    longest = max(len(a), len(b))
    return 1.0 - edit_distance(a, b) / longest if longest else 1.0


@dataclass(frozen=True)
class Identity:
    """一次部署的干员、几技能和精英化候选。"""

    operator: tuple[Candidate[str], ...]
    skill: tuple[Candidate[int], ...]  # 几技能，从 1 开始
    elite: tuple[Candidate[int], ...]
    positions: frozenset[str]  # 用来约束格子类型的 position；空集表示不约束

    def flags(self, roster: Sequence[str]) -> frozenset[Flag]:
        """拍到了编队界面、而识别出的干员不在编队名单里时，标记“不在编队名单内”。"""
        if roster and self.operator and self.operator[0].value not in roster:
            return frozenset({Flag.NOT_IN_ROSTER})
        return frozenset()


def _average(reads: Iterable[Text | None], match: Callable[[str], dict]) -> dict:
    """各帧的 OCR 读数对到名字上，返回 名字 -> 平均把握。没读到或和哪个名字都不像的帧不计入。"""
    total: defaultdict = defaultdict(float)
    frames = 0
    for text in reads:
        if text is None:
            continue
        similar = match(text.text)
        if not similar:
            continue
        frames += 1
        for value, sim in similar.items():
            total[value] += text.score * sim
    return {value: s / frames for value, s in total.items()} if frames else {}


def _ranked(scores: dict, limit: int = _MAX_CANDIDATES) -> tuple[Candidate, ...]:
    best = sorted(scores.items(), key=lambda item: -item[1])[:limit]
    return tuple(Candidate(value, round(min(s, 1.0), 3)) for value, s in best if s >= _MIN_CONFIDENCE)


class Identifier:
    def __init__(self, catalog: OperatorCatalog):
        self._catalog = catalog
        self._names = list(dict.fromkeys(catalog.operator_names()))
        self._matches: dict[str, dict[str, float]] = {}

    def match_name(self, text: str) -> dict[str, float]:
        """读到的文字与干员名的相似度，只保留不低于 _MIN_SIMILARITY 的。"""
        if text not in self._matches:
            scores = {n: similarity(text, n) for n in self._names}
            self._matches[text] = {n: s for n, s in scores.items() if s >= _MIN_SIMILARITY}
        return self._matches[text]

    def _skills(self, operator: Operator) -> list[Skill]:
        try:
            return self._catalog.skills(operator.char_id)
        except ResourceError:  # 两个上游分别固定版本，MAA 有、游戏数据里还没有的干员
            return []

    def _max_levels(self, operator: Operator) -> tuple[int, ...]:
        try:
            return self._catalog.max_levels(operator.char_id)
        except ResourceError:
            return ()

    def identify(self, panels: Sequence[PanelText]) -> Identity:
        """panels 是同一次拖卡时各帧的信息面板读数。"""
        operator = _ranked(_average((p.name for p in panels), self.match_name))
        if not operator:
            return Identity((), (), (), frozenset())
        forms = self._catalog.operators(operator[0].value)

        def match_skill(text: str) -> dict[int, float]:
            """技能名只和这名干员自己的技能比；同名干员有几种形态时，同一个几技能取最像的那个。"""
            result: dict[int, float] = {}
            for form in forms:
                for number, skill in enumerate(self._skills(form), 1):
                    s = similarity(text, skill.name)
                    if s >= _MIN_SIMILARITY:
                        result[number] = max(result.get(number, 0.0), s)
            return result

        skill = _ranked(_average((p.skill for p in panels), match_skill))
        elite = self._elite([p.level for p in panels if p.level is not None], forms)
        top = operator[0].confidence
        positions = frozenset(
            form.position
            for c in operator
            if c.confidence >= top - _POSITION_MARGIN
            for form in self._catalog.operators(c.value)
            if form.position
        )
        return Identity(operator, skill, elite, positions)

    def _elite(self, levels: list[int], forms: list[Operator]) -> tuple[Candidate[int], ...]:
        """等级不超过某个精英阶段的等级上限，这个阶段就有可能；可能的阶段平分把握。"""
        if not levels:
            return ()
        level = Counter(levels).most_common(1)[0][0]
        possible = sorted({e for form in forms for e, limit in enumerate(self._max_levels(form)) if level <= limit})
        return tuple(Candidate(e, round(1 / len(possible), 3)) for e in possible)

    def roster(self, frames: Sequence[Sequence[Text]]) -> tuple[str, ...]:
        """编队界面各帧上读到的干员卡名字。在至少一半的帧里都有把握读到的干员算进编队名单，按第一次读到的顺序排列。"""
        seen: list[dict[str, None]] = []  # 每帧读到的干员，按卡的顺序
        for texts in frames:
            names: dict[str, None] = {}
            for text in texts:
                similar = self.match_name(text.text)
                if similar:
                    name, s = max(similar.items(), key=lambda item: item[1])
                    if text.score * s >= _ROSTER_CONFIDENCE:
                        names[name] = None
            seen.append(names)
        counts = Counter(n for names in seen for n in names)
        order = dict.fromkeys(n for names in seen for n in names)
        return tuple(n for n in order if counts[n] >= _ROSTER_SHARE * len(frames))
