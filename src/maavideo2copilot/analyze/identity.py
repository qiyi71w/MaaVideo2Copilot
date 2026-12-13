"""干员身份与几技能：把信息面板和编队界面上读到的内容对到干员数据上。

- 干员名：在干员数据的全部名字里取最接近的。
- 技能名：只在这名干员自己的技能列表里取最接近的，换算成几技能。同名干员有几种形态（如阿米娅）时，
  技能名能区分形态就只用对得上的形态。
- 精英化：面板上的精英化是图标。和 MAA 的精英化图标模板比对，认得出就取那个阶段；
  认不出时读图标旁边的等级，按各精英阶段的等级上限排除不可能的阶段。精英化只用来查攻击范围，供朝向交叉验证。
- 把握程度 = OCR 置信度 × 文字相似度，再在读到的各帧之间取平均。

一帧里读到的文字和任何名字都不像（相似度低于 _MIN_SIMILARITY），按这一帧没读到处理，不计入平均。
调用方只交来真正拖下去的那张卡的读数（见 deploy.final_card）；分不出时由 one_card 标明。
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Protocol

from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText
from maavideo2copilot.draft import DEFAULT_THRESHOLDS
from maavideo2copilot.draft.compiler import uncertainty
from maavideo2copilot.observation import Candidate, Flag
from maavideo2copilot.resources import Operator, Skill, UnknownOperator

_MIN_SIMILARITY = 0.5  # 文字与名字的相似度低于它就不算这个名字
_MAX_CANDIDATES = 5
_MIN_CONFIDENCE = 0.01
_ELITE_MIN_SCORE = 0.8  # 图标与最像的模板的匹配分至少要有这么高
_ELITE_MARGIN = 0.15  # 并且比第二像的模板高出这么多，才算认出了精英化
_ROSTER_CONFIDENCE = 0.8  # 编队界面上一张卡的读数至少要有这个把握才算这名干员
_ROSTER_SHARE = 0.5  # 在编队界面这么多比例的帧里都读到，才算进编队名单
_CONFLICT_CAP = 0.5  # 读数来自两张卡、又分不出拖下去的是哪张时，任一干员名的把握最多这么高


class OperatorCatalog(Protocol):
    """识别干员要用到的游戏数据，由 Resources 提供。"""

    def operator_names(self) -> list[str]: ...

    def operators(self, name: str) -> list[Operator]: ...

    def skills(self, char_id: str) -> list[Skill]: ...

    def max_levels(self, char_id: str) -> tuple[int, ...]: ...

    def attack_range(self, range_id: str) -> tuple[tuple[int, int], ...]: ...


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
    forms: tuple[Operator, ...]  # 把握最高的干员的形态；技能名能区分形态时只有对得上的形态
    shown: int | None  # 用作证据的那一帧在 panels 里的下标：干员名读得最有把握的一帧，同样有把握时取靠后的

    def flags(self, roster: Sequence[str]) -> frozenset[Flag]:
        """拍到了编队界面、而识别出的干员不在编队名单里时，标记“不在编队名单内”。"""
        if roster and self.operator and self.operator[0].value not in roster:
            return frozenset({Flag.NOT_IN_ROSTER})
        return frozenset()

    def known(self, roster: Sequence[str]) -> bool:
        """干员名不会列为待确认项（把握达标，也不在编队名单外）。只有这时才用干员的数据约束格子、核对朝向：
        按一个拿不准的干员排除格子，可能把真正部署的格子排除掉，连这次部署都认不出来。"""
        return not self.flags(roster) and not uncertainty(self.operator, DEFAULT_THRESHOLDS)

    def tile_positions(self, roster: Sequence[str]) -> frozenset[str]:
        """约束格子类型用的 position（含职业特性额外允许的）；空集表示不约束（干员拿不准时）。"""
        if not self.known(roster):
            return frozenset()
        return frozenset(p for form in self.forms for p in form.tile_positions)

    def range_ids(self, roster: Sequence[str]) -> tuple[str, ...]:
        """核对朝向用的攻击范围 id：各形态在可能的精英阶段（精英化没有候选时每个阶段）的 rangeId，不重复。
        干员拿不准时为空，不核对。"""
        if not self.known(roster):
            return ()
        phases = {c.value for c in self.elite}
        return tuple(
            dict.fromkeys(
                rid for form in self.forms for e, rid in enumerate(form.range_ids) if not phases or e in phases
            )
        )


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
        except UnknownOperator:  # 两个上游分别固定版本，MAA 有、游戏数据里还没有的干员；其他资源错误照常抛出
            return []

    def _max_levels(self, operator: Operator) -> tuple[int, ...]:
        try:
            return self._catalog.max_levels(operator.char_id)
        except UnknownOperator:
            return ()

    def identify(self, panels: Sequence[PanelText], one_card: bool = True) -> Identity:
        """panels 是拖卡时各帧的信息面板读数，按时间排列。one_card 为 False 表示读数可能来自不止一张卡
        （没找到朝向选择 UI，分不出哪些帧是真正拖下去的那张卡）：这时读数里有两个互不相像的干员名都读得有把握，
        就是换过卡，各名字的把握最多 _CONFLICT_CAP，干员名列为待确认项。"""
        name_score = [p.name.score if p.name else 0.0 for p in panels]
        shown = max(reversed(range(len(panels))), key=lambda k: name_score[k]) if panels else None
        scores = _average((p.name for p in panels), self.match_name)
        if not one_card and self._two_cards(panels):
            scores = {name: min(s, _CONFLICT_CAP) for name, s in scores.items()}
        operator = _ranked(scores)
        if not operator:
            return Identity((), (), (), (), shown)
        forms = self._forms(operator[0].value, [p.skill for p in panels])

        def match_skill(text: str) -> dict[int, float]:
            """技能名只和这名干员自己的技能比；几种形态都对得上时，同一个几技能取最像的那个。"""
            result: dict[int, float] = {}
            for form in forms:
                for number, s in self._skill_similarity(form, text).items():
                    result[number] = max(result.get(number, 0.0), s)
            return result

        skill = _ranked(_average((p.skill for p in panels), match_skill))
        elite = self._elite(panels, forms)
        return Identity(operator, skill, elite, tuple(forms), shown)

    def _two_cards(self, panels: Sequence[PanelText]) -> bool:
        """读数里有没有两个互不相像（相似度低于 _MIN_SIMILARITY）、又都读得有把握的干员名。
        只是读丢了几个字（缄默德克萨斯 → 德克萨斯）的两个名字彼此相像，不算两张卡。"""
        clear = set()
        for p in panels:
            similar = self.match_name(p.name.text) if p.name else {}
            if similar:
                name, s = max(similar.items(), key=lambda item: item[1])
                if p.name.score * s >= DEFAULT_THRESHOLDS.min_confidence:
                    clear.add(name)
        return any(similarity(a, b) < _MIN_SIMILARITY for a, b in combinations(sorted(clear), 2))

    def _skill_similarity(self, form: Operator, text: str) -> dict[int, float]:
        """读到的技能名与这个形态各技能的相似度（几技能 -> 相似度），只保留不低于 _MIN_SIMILARITY 的。"""
        result = {}
        for number, skill in enumerate(self._skills(form), 1):
            s = similarity(text, skill.name)
            if s >= _MIN_SIMILARITY:
                result[number] = s
        return result

    def _forms(self, name: str, skills: Sequence[Text | None]) -> list[Operator]:
        """这个名字的各形态里，技能名有把握地对上的那些：每帧的 OCR 置信度 × 相似度取平均（和几技能一样，
        对不上任何形态技能的帧不计入），至少达到草稿不再列为待确认项的把握。没有哪个形态对得这么有把握时，全部形态。"""
        forms = self._catalog.operators(name)
        totals = [0.0] * len(forms)
        frames = 0
        for text in skills:
            if text is None:
                continue
            sims = [max(self._skill_similarity(f, text.text).values(), default=0.0) for f in forms]
            if not any(sims):
                continue
            frames += 1
            totals = [total + text.score * s for total, s in zip(totals, sims, strict=True)]
        scores = [total / frames for total in totals] if frames else totals
        best = max(scores, default=0.0)
        if best < DEFAULT_THRESHOLDS.min_confidence:
            return forms
        return [f for f, s in zip(forms, scores, strict=True) if s == best]

    def attack_ranges(self, identity: Identity, roster: Sequence[str]) -> tuple[tuple[tuple[int, int], ...], ...]:
        """核对朝向用的攻击范围（格子偏移，按干员朝右给出），见 Identity.range_ids。"""
        return tuple(self._catalog.attack_range(rid) for rid in identity.range_ids(roster))

    def _elite(self, panels: Sequence[PanelText], forms: list[Operator]) -> tuple[Candidate[int], ...]:
        """先看图标：和某个模板明显最像、而且这个阶段在等级上可能，就取这个阶段，把握是匹配分。
        认不出图标时按等级：等级不超过某个精英阶段的等级上限，这个阶段就有可能；可能的阶段平分把握。"""
        limits = [self._max_levels(form) for form in forms]
        levels = [p.level for p in panels if p.level is not None]
        level = Counter(levels).most_common(1)[0][0] if levels else None
        possible = sorted({e for lim in limits for e, top in enumerate(lim) if level is None or level <= top})
        icons = [p.elite for p in panels if p.elite]
        if icons:
            scores = [sum(s) / len(icons) for s in zip(*icons, strict=True)]
            ranked = sorted(range(len(scores)), key=lambda e: -scores[e])
            best, second = scores[ranked[0]], (scores[ranked[1]] if len(ranked) > 1 else 0.0)
            if best >= _ELITE_MIN_SCORE and best - second >= _ELITE_MARGIN and ranked[0] in possible:
                return (Candidate(ranked[0], round(min(best, 1.0), 3)),)
        if level is None:
            return ()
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
