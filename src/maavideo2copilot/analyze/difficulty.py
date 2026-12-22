"""判断难度的两种读数：对局里的目标生命和关卡文件里普通、突袭的目标生命比较，定下打的是哪种；没有别的依据时，拿各名
干员第一次部署时待部署区卡片上读到的费用，和游戏数据在普通、突袭下应有的费用比较，只用来给候选排先后、写提示，难度由
用户在定稿时选。"""

from collections.abc import Sequence

from maavideo2copilot.observation import CardCost, DeployEvent, Difficulty, UnitKind
from maavideo2copilot.resources import Resources, StageLevel, UnknownOperator

_LIFE_DELAYS = (1.5, 4.0, 8.0)  # 对局开始后这么多秒读目标生命
_LIFE_SHARES = (0.35, 0.7)  # 以及对局进行到这些比例时
_LIFE_READS = 2  # 至少这么多张画面读到同一个对得上的值才算


def life_times(start: float, end: float) -> list[float]:
    """读目标生命的视频时间；start、end 是对局的开始和结束，对局太短、落在结束以后的不要。"""
    times = {start + d for d in _LIFE_DELAYS} | {start + share * (end - start) for share in _LIFE_SHARES}
    return sorted(t for t in times if t < end)


def life_difficulty(reads: Sequence[int | None], normal: int | None, raid: int | None) -> Difficulty | None:
    """按各张画面读到的目标生命判断难度，normal、raid 是本关普通、突袭的目标生命。两者相同或说不准、对得上的读数不到
    两张、两种难度的值都读到过（例如普通漏怪以后掉到突袭的值）时为 None。两种难度都对不上的读数不管。"""
    if normal is None or raid is None or normal == raid:
        return None
    normals, raids = reads.count(normal), reads.count(raid)
    if (normals and raids) or max(normals, raids) < _LIFE_READS:
        return None
    return Difficulty.RAID if raids else Difficulty.NORMAL


def card_costs(resources: Resources, level: StageLevel, deployments: Sequence[DeployEvent]) -> list[CardCost]:
    """各名干员第一次部署时拖下去的那张卡上读到的费用，和数据里普通、突袭下应有的费用（见 CardCost）。只看类别确定是
    干员、认得出是哪张卡的部署；同名的单位之前部署过的不看：再部署的费用会涨。

    数据里的费用取部署识别出的可能精英阶段（认不出时取全部阶段），潜能减 0 到满潜能的费用都算；同名的几种形态（例如
    阿米娅）合在一起算。游戏数据里没有这名干员、或者本关有说不准是否作用到它的费用 runes 时不比较。"""
    result = []
    seen: set[str] = set()
    for event in deployments:
        name = event.name[0].value if event.name else None
        if name is None:
            continue
        first = name not in seen
        seen.add(name)
        if not first or event.card is None or [c.value for c in event.kind] != [UnitKind.OPERATOR]:
            continue
        data: set[int] = set()
        normal: set[int] | None = set()
        raid: set[int] | None = set()
        potential = 0
        elites = sorted({c.value for c in event.elite})
        for op in resources.operators(name):
            try:
                phases = resources.costs(op.char_id)
                cut = resources.potential_cost_cut(op.char_id)
            except UnknownOperator:
                continue
            potential = max(potential, cut)
            for elite in [e for e in elites if e < len(phases)] or range(len(phases)):
                data.add(phases[elite])
                for p in range(cut + 1):
                    normal = _union(normal, level.char_costs(op, phases[elite] - p, raid=False))
                    raid = _union(raid, level.char_costs(op, phases[elite] - p, raid=True))
        if not data or normal is None or raid is None:
            continue
        result.append(
            CardCost(
                name=name,
                seen=event.card.cost,
                data=tuple(sorted(data)),
                elite=elites[0] if len(elites) == 1 else None,
                potential=potential,
                normal=frozenset(normal),
                raid=frozenset(raid),
                evidence=event.card.evidence,
            )
        )
    return result


def _union(acc: set[int] | None, costs: frozenset[int] | None) -> set[int] | None:
    """说不准（None）的一项让整体说不准。"""
    return None if acc is None or costs is None else acc | costs


def rank_difficulties(cards: Sequence[CardCost]) -> tuple[Difficulty, Difficulty]:
    """难度候选的先后：只有突袭解释得了的卡比只有普通解释得了的卡多时突袭在前，否则（包括看不出来）普通在前。"""
    raid_only = sum(c.fits_raid and not c.fits_normal for c in cards)
    normal_only = sum(c.fits_normal and not c.fits_raid for c in cards)
    if raid_only > normal_only:
        return Difficulty.RAID, Difficulty.NORMAL
    return Difficulty.NORMAL, Difficulty.RAID
