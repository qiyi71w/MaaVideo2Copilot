"""部署的身份与几技能：把信息面板和编队界面上读到的内容对到干员、召唤物和关卡装置的数据上。

- 名字：在干员数据的全部名字，加上这次部署可能的召唤物和关卡装置（调用方给出，见 DeployFinder）的名字里取最接近的。
- 类别：名字只对应一种单位时就是它；干员和召唤物、关卡装置同名（如 Mon3tr）时是跨类别同名，依次用编队名单、
  召唤物面板、剩余可放置角色的变化和费用降幅排除不可能的类别（见 _kinds），仍剩几种时类别列为待确认项。
- 技能名：只在这名干员自己的技能列表里取最接近的，换算成几技能。同名干员有几种形态（如阿米娅）时，
  技能名能区分形态就只用对得上的形态。没有技能的干员（如 Lancet-2）几技能是 0，不读技能名。
  召唤物和关卡装置不读几技能。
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
from maavideo2copilot.draft.protocol import ROLES
from maavideo2copilot.observation import Candidate, DeploySignals, Flag, SkillInfo, Unit, UnitKind
from maavideo2copilot.resources import Operator, Skill, UnknownOperator, range_turns

_MIN_SIMILARITY = 0.5  # 文字与名字的相似度低于它就不算这个名字
_MAX_CANDIDATES = 5
_MIN_CONFIDENCE = 0.01
_ELITE_MIN_SCORE = 0.8  # 图标与最像的模板的匹配分至少要有这么高
_ELITE_MARGIN = 0.15  # 并且比第二像的模板高出这么多，才算认出了精英化
_ROSTER_CONFIDENCE = 0.8  # 编队界面上一张卡的读数至少要有这个把握才算这名干员
_ROSTER_SHARE = 0.5  # 在编队界面这么多比例的帧里都读到，才算进编队名单
_CONFLICT_CAP = 0.5  # 读数来自两张卡、又分不出拖下去的是哪张时，任一干员名的把握最多这么高
# 费用降幅和数据费用对得上的范围：骤降前后可能回了 1–2 点费，潜能、天赋也可能降费（望的棋子数据 3 费，实际 2 费），
# 所以降幅可以比数据少 COST_BELOW；扫描误读可能多读 COST_ABOVE。待部署区卡片上的费用和降幅也按这个范围比对。
COST_BELOW = 3
COST_ABOVE = 1
NO_SIGNALS = DeploySignals()  # 画面上没有读到任何区分类别的信号


class OperatorCatalog(Protocol):
    """识别干员要用到的游戏数据，由 Resources 提供。"""

    def operator_names(self) -> list[str]: ...

    def operators(self, name: str) -> list[Operator]: ...

    def skills(self, char_id: str) -> list[Skill]: ...

    def max_levels(self, char_id: str) -> tuple[int, ...]: ...

    def attack_range(self, range_id: str) -> tuple[tuple[int, int], ...]: ...

    def costs(self, char_id: str) -> tuple[int, ...]: ...

    def skills_use_facing(self, char_id: str) -> bool: ...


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
    """一次部署的名字、类别、几技能和精英化候选。几技能、精英化、形态和职业只对干员有意义。"""

    name: tuple[Candidate[str], ...]
    skill: tuple[Candidate[int], ...]  # 几技能，从 1 开始；没有技能的干员只有一个把握 1.0 的 0
    elite: tuple[Candidate[int], ...]
    forms: tuple[Operator, ...]  # 把握最高的名字的干员形态；技能名能区分形态时只有对得上的形态
    shown: int | None  # 用作证据的那一帧在 panels 里的下标：名字读得最有把握的一帧，同样有把握时取靠后的
    kind: tuple[Candidate[UnitKind], ...] = (Candidate(UnitKind.OPERATOR, 1.0),)  # 把握最高的名字的类别
    role: tuple[Candidate[str], ...] = ()  # 干员的职业，按作业 role 的写法

    @property
    def operator(self) -> bool:
        """最可能是干员（没读出名字时也按干员处理，和里程碑 1 一样）。"""
        return not self.kind or self.kind[0].value == UnitKind.OPERATOR

    def flags(self, roster: Sequence[str]) -> frozenset[Flag]:
        """拍到了编队界面、而识别出的干员不在编队名单里时，标记“不在编队名单内”。召唤物和关卡装置本来就不在编队名单里。"""
        if roster and self.name and self.operator and self.name[0].value not in roster:
            return frozenset({Flag.NOT_IN_ROSTER})
        return frozenset()

    def known(self, roster: Sequence[str]) -> bool:
        """名字和类别都读得准，干员也不在编队名单外。只有这时才用干员的数据约束格子、核对朝向：按一个拿不准的干员排除
        格子，可能把真正部署的格子排除掉，连这次部署都认不出来。不在编队名单里的干员读得很准时草稿不问名字，这里仍不用。"""
        return (
            not self.flags(roster)
            and not uncertainty(self.name, DEFAULT_THRESHOLDS.name)
            and not uncertainty(self.kind, DEFAULT_THRESHOLDS.other)
        )

    def tile_positions(self, roster: Sequence[str]) -> frozenset[str]:
        """约束格子类型用的 position（含职业特性额外允许的）；空集表示不约束：干员拿不准时，以及召唤物和关卡装置
        （它们的格子不按同名干员的 position 约束）。"""
        if not self.operator or not self.known(roster):
            return frozenset()
        return frozenset(p for form in self.forms for p in form.tile_positions)

    def range_ids(self, roster: Sequence[str]) -> tuple[str, ...]:
        """核对朝向用的攻击范围 id：各形态在可能的精英阶段（精英化没有候选时每个阶段）的 rangeId，不重复。
        干员拿不准时、以及召唤物和关卡装置为空，不核对。"""
        if not self.operator or not self.known(roster):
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

    def _matcher(self, units: Sequence[Unit]) -> Callable[[str], dict[str, float]]:
        """读到的文字与干员名、以及这次部署可能的召唤物和关卡装置名字的相似度。名字按 units 的先后收集（不用集合），
        相似度打平时候选的先后跟着 units 走，同一个输入每次运行的结果都一样。"""
        unit_names = list(dict.fromkeys(u.name for u in units))

        def match(text: str) -> dict[str, float]:
            result = dict(self.match_name(text))
            for name in unit_names:
                if (s := similarity(text, name)) >= _MIN_SIMILARITY:
                    result[name] = s
            return result

        return match

    def identify(
        self,
        panels: Sequence[PanelText],
        one_card: bool = True,
        units: Sequence[Unit] = (),
        signals: DeploySignals = NO_SIGNALS,
        roster: Sequence[str] = (),
    ) -> Identity:
        """panels 是拖卡时各帧的信息面板读数，按时间排列。one_card 为 False 表示读数可能来自不止一张卡
        （没找到朝向选择 UI，分不出哪些帧是真正拖下去的那张卡）：这时读数里有两个互不相像的名字都读得有把握，
        就是换过卡，各名字的把握最多 _CONFLICT_CAP，名字列为待确认项。拖下去的那张卡最后显示，所以最后读得清的
        名字排在最前（把握取各名字里最高的那个），读得多的前一张卡不会因为帧数多排到前面。

        units 是这次部署可能的召唤物和关卡装置，signals 和 roster（编队名单，没拍到时为空）用来区分跨类别同名。"""
        match = self._matcher(units)
        name_score = [p.name.score if p.name else 0.0 for p in panels]
        shown = max(reversed(range(len(panels))), key=lambda k: name_score[k]) if panels else None
        scores = _average((p.name for p in panels), match)
        last = None if one_card else self._two_cards(panels, match)
        if last is not None:
            scores = {name: min(s, _CONFLICT_CAP) for name, s in scores.items()}
            scores = {last: max(scores.values()), **{n: s for n, s in scores.items() if n != last}}
        name = _ranked(scores)
        if not name:
            return Identity((), (), (), (), shown)
        kind = self._kinds(name[0].value, units, signals, roster)
        if all(c.value != UnitKind.OPERATOR for c in kind):
            return Identity(name, (), (), (), shown, kind)
        forms = self._forms(name[0].value, [p.skill for p in panels])

        def match_skill(text: str) -> dict[int, float]:
            """技能名只和这名干员自己的技能比；几种形态都对得上时，同一个几技能取最像的那个。"""
            result: dict[int, float] = {}
            for form in forms:
                for number, s in self._skill_similarity(form, text).items():
                    result[number] = max(result.get(number, 0.0), s)
            return result

        if self._skill_less(forms):
            skill: tuple[Candidate[int], ...] = (Candidate(0, 1.0),)
        else:
            skill = _ranked(_average((p.skill for p in panels), match_skill))
        elite = self._elite(panels, forms)
        roles = list(dict.fromkeys(r for f in forms if (r := f.profession.lower()) in ROLES))
        role = tuple(Candidate(r, round(1 / len(roles), 3)) for r in roles)
        return Identity(name, skill, elite, tuple(forms), shown, kind, role)

    def _kinds(
        self, name: str, units: Sequence[Unit], signals: DeploySignals, roster: Sequence[str]
    ) -> tuple[Candidate[UnitKind], ...]:
        """名字对应的单位类别。名字只对应一种类别时就是它；跨类别同名时依次排除不可能的类别：
        1. 召唤物面板（召唤物和关卡装置共用的图标）：不是干员；面板上是职业图标：是干员；
        2. 剩余可放置角色不变：不是干员（干员都占位）；减 1：不是关卡装置（装置都不占位）；
        3. 费用降幅只和一部分类别的数据费用对得上：只留这些类别；
        4. 拍到了编队界面、干员不在编队名单里：不是干员。
        前三项是部署这一刻的画面读数。某项读数和前面留下的类别都对不上、却和别的类别对得上时，画面读数互相矛盾
        （例如面板图标说召唤物，费用降幅和剩余可放置角色说干员），哪一项都不采信，类别列为待确认项；和哪个类别都
        对不上的读数（读错了）不用。
        编队名单放在最后：画面读数以部署这一刻的画面为准，编队名单可能漏读；画面读数已经定下是干员时，
        不因为编队名单里没有就改判成召唤物或装置（名字读得不够准时，干员名会列为待确认项）。
        仍剩几种时平分把握，类别列为待确认项。"""
        options: dict[UnitKind, set[int]] = {}
        forms = self._catalog.operators(name)
        if forms:
            options[UnitKind.OPERATOR] = set()
        for unit in units:
            if unit.name == name:
                options.setdefault(unit.kind, set()).update(unit.costs)
        if len(options) > 1:
            every = dict(options)
            conflict = False

            def narrow(keep: Callable[[UnitKind], bool], screen: bool = True) -> None:
                nonlocal options, conflict
                kept = {k: v for k, v in options.items() if keep(k)}
                if kept:
                    options = kept
                elif screen and any(keep(k) for k in every):
                    conflict = True

            if signals.summon_panel is not None:
                narrow(lambda k: (k != UnitKind.OPERATOR) == signals.summon_panel)
            if signals.remaining_change == 0:
                narrow(lambda k: k != UnitKind.OPERATOR)
            elif signals.remaining_change == -1:
                narrow(lambda k: k != UnitKind.DEVICE)
            if signals.cost_drop is not None:
                drop = signals.cost_drop
                if UnitKind.OPERATOR in every:
                    every[UnitKind.OPERATOR] = {c for f in forms for c in self._costs(f)}
                narrow(lambda k: any(c - COST_BELOW <= drop <= c + COST_ABOVE for c in every[k]))
            if conflict:
                options = every
            if roster and name not in roster:
                narrow(lambda k: k != UnitKind.OPERATOR, screen=False)
        return tuple(Candidate(k, round(1 / len(options), 3)) for k in options) or (Candidate(UnitKind.OPERATOR, 1.0),)

    def _costs(self, operator: Operator) -> tuple[int, ...]:
        try:
            return self._catalog.costs(operator.char_id)
        except UnknownOperator:
            return ()

    def same_name_operators(self, name: str) -> list[tuple[Operator, tuple[int, ...]]]:
        """叫这个名字的干员（各形态）和各自的部署费用，用来在待部署区里找同名干员的卡。"""
        return [(form, self._costs(form)) for form in self._catalog.operators(name)]

    def skill_infos(self, identity: Identity) -> tuple[SkillInfo, ...]:
        """识别出的干员（技能名能区分形态时只算对得上的形态）可能带的技能：几技能、触发方式、会不会直接给费用、
        充能次数、技能机制和会不会立即多出召唤物卡，不重复。召唤物、关卡装置和没读出名字时为空。"""
        if not identity.operator:
            return ()
        return tuple(
            dict.fromkeys(
                SkillInfo(
                    n,
                    s.trigger,
                    s.gives_cost,
                    s.charges,
                    s.passive_effect,
                    s.duration,
                    s.recharge,
                    s.reactivates,
                    s.gives_token,
                )
                for form in identity.forms
                for n, s in enumerate(self._skills(form), 1)
            )
        )

    def _two_cards(self, panels: Sequence[PanelText], match: Callable[[str], dict[str, float]]) -> str | None:
        """读数里有两个互不相像（相似度低于 _MIN_SIMILARITY）、又都读得有把握的名字时，返回最后读得有把握的那个；
        没有时为 None。只是读丢了几个字（缄默德克萨斯 → 德克萨斯）的两个名字彼此相像，不算两张卡。"""
        clear: dict[str, None] = {}
        for p in panels:
            similar = match(p.name.text) if p.name else {}
            if similar:
                name, s = max(similar.items(), key=lambda item: item[1])
                if p.name.score * s >= DEFAULT_THRESHOLDS.name.min_confidence:
                    clear.pop(name, None)
                    clear[name] = None
        two = any(similarity(a, b) < _MIN_SIMILARITY for a, b in combinations(sorted(clear), 2))
        return next(reversed(clear)) if two else None

    def _skill_similarity(self, form: Operator, text: str) -> dict[int, float]:
        """读到的技能名与这个形态各技能的相似度（几技能 -> 相似度），只保留不低于 _MIN_SIMILARITY 的。"""
        result = {}
        for number, skill in enumerate(self._skills(form), 1):
            s = similarity(text, skill.name)
            if s >= _MIN_SIMILARITY:
                result[number] = s
        return result

    def _skill_less(self, forms: list[Operator]) -> bool:
        """各形态在游戏数据里都没有技能。MAA 有、游戏数据里还没有的干员技能数量不明，不算。"""
        try:
            return bool(forms) and not any(self._catalog.skills(f.char_id) for f in forms)
        except UnknownOperator:
            return False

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
        if best < DEFAULT_THRESHOLDS.skill.min_confidence:
            return forms
        return [f for f, s in zip(forms, scores, strict=True) if s == best]

    def attack_ranges(self, identity: Identity, roster: Sequence[str]) -> tuple[tuple[tuple[int, int], ...], ...]:
        """核对朝向用的攻击范围（格子偏移，按干员朝右给出），见 Identity.range_ids。"""
        return tuple(self._catalog.attack_range(rid) for rid in identity.range_ids(roster))

    def direction_free(self, identity: Identity, roster: Sequence[str]) -> bool:
        """朝向不影响执行：干员认得准（见 Identity.range_ids），可能的各形态在可能的精英阶段的攻击范围都旋转对称，
        技能和天赋也和朝向无关（见 facing_irrelevant）。"""
        return facing_irrelevant(self._catalog, identity.forms, identity.range_ids(roster))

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


def facing_irrelevant(catalog: OperatorCatalog, forms: Sequence[Operator], range_ids: Sequence[str]) -> bool:
    """朝向不影响执行：range_ids（各形态在要看的精英阶段的攻击范围）旋转后不变，并且各形态的技能和天赋都和朝向
    无关（OperatorCatalog.skills_use_facing：改用的攻击范围旋转后不变，说明文字里没有和方向有关的词）；没有要看的
    攻击范围时不算。模组不在游戏数据里，不看。
    草稿不问朝向（Identifier.direction_free）和评估不比较朝向（symmetric_operators）都用它判断。"""
    if not range_ids or any(range_turns(catalog.attack_range(rid)) for rid in range_ids):
        return False
    try:
        return not any(catalog.skills_use_facing(form.char_id) for form in forms)
    except UnknownOperator:  # MAA 有、游戏数据里还没有的干员，查不到技能和天赋
        return False


def symmetric_operators(catalog: OperatorCatalog, copilot: object) -> set[str]:
    """作业干员表里朝向不影响执行的干员的名字（见 facing_irrelevant）：这个名字的各形态在各精英阶段都算。"""
    opers = copilot.get("opers") if isinstance(copilot, dict) else None
    names = {o["name"] for o in opers or [] if isinstance(o, dict) and isinstance(o.get("name"), str)}
    result = set()
    for name in names:
        forms = catalog.operators(name)
        if forms and facing_irrelevant(catalog, forms, [rid for f in forms for rid in f.range_ids]):
            result.add(name)
    return result
