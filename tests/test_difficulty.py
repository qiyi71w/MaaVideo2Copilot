"""难度的两种读数：单关文件里普通、突袭的目标生命；没拍到开战前画面时候选的先后，也就是卡片费用和游戏数据（潜能减费、
突袭词条）的比较。各种依据的先后在 test_stage_variants.py 里走完整的 analyze 路径测。"""

from dataclasses import replace

import pytest
from test_draft_compiler import cands, deploy

from maavideo2copilot.analyze.difficulty import card_costs, rank_difficulties
from maavideo2copilot.observation import CardRead, Difficulty, Evidence, UnitKind
from maavideo2copilot.resources import CostOptions, Operator, StageLevel
from maavideo2copilot.resources.data import char_cost_runes, life_points, potential_cost_cut

OPTIONS = CostOptions(10, 99, 1.0)
TALULAH = Operator("char_4247_oxi", "塔露拉", "MELEE", "WARRIOR", ())
ANGELINA = Operator("char_1015_aglna2", "予愿安洁莉娜", "RANGED", "SPECIAL", ())
PHASES = {"char_4247_oxi": (19, 21, 23), "char_1015_aglna2": (16, 18, 18)}
POTENTIAL = {"char_4247_oxi": 2, "char_1015_aglna2": 1}


def rune(key, mask, scale_key="scale", value=2.0, professions=5, buildable="ALL", extra=()):
    board = [{"key": scale_key, "value": value, "valueStr": None}, *extra]
    return {
        "key": key,
        "difficultyMask": mask,
        "professionMask": professions,
        "buildableMask": buildable,
        "blackboard": board,
    }


# OS-S-5 的单关文件：突袭下近卫（WARRIOR）和重装（TANK）的部署费用 ×2，另外几条和部署费用无关
OS_S_5 = {
    "runes": [
        {"key": "enemy_attribute_mul", "difficultyMask": "FOUR_STAR", "blackboard": [{"key": "atk", "value": 1.2}]},
        {"key": "global_lifepoint", "difficultyMask": "FOUR_STAR", "blackboard": [{"key": "value", "value": 1.0}]},
        rune("char_cost_mul", "FOUR_STAR"),
    ]
}


def level(data=OS_S_5) -> StageLevel:
    return StageLevel((), (), OPTIONS, OPTIONS, frozenset(), char_cost_runes(data, "act46side_s05"))


class FakeResources:
    def operators(self, name):
        return [op for op in (TALULAH, ANGELINA) if op.name == name]

    def costs(self, char_id):
        return PHASES[char_id]

    def potential_cost_cut(self, char_id):
        return POTENTIAL[char_id]


def dragged(t, name, cost, *, elite=2, kind=UnitKind.OPERATOR):
    event = deploy(t, name)
    card = CardRead(cost, Evidence(f"deploy-{t:.0f}-cards.jpg", "待部署区卡片", t))
    return replace(event, elite=cands((elite, 0.95)), card=card, kind=cands((kind, 1.0)))


def test_raid_rune_doubles_only_the_professions_it_names():
    stage = level()
    assert stage.char_costs(TALULAH, 22, raid=False) == {22}
    assert stage.char_costs(TALULAH, 22, raid=True) == {44}
    assert stage.char_costs(ANGELINA, 18, raid=True) == {18}


@pytest.mark.parametrize(
    ("data", "raid", "expected"),
    [
        ({"runes": [rune("cbuff_char_cost", "FOUR_STAR", professions="WARRIOR", value=1.5)]}, True, {34, 35}),
        ({"runes": [rune("char_cost_mul", "FOUR_STAR", professions=1023, buildable="RANGED")]}, True, {23}),
        ({"runes": [rune("char_cost_add", "ALL", scale_key="value", value=-10.0, professions="TRAP")]}, False, {23}),
        (
            {"runes": [rune("char_cost_mul", "ALL", extra=[{"key": "char", "value": 0, "valueStr": "char_4247_oxi"}])]},
            False,
            {46},
        ),
        ({"runes": [rune("char_cost_mul", "SIX_STAR")]}, True, None),
        ({"runes": [rune("char_cost_mul", "FOUR_STAR", professions="UNKNOWN")]}, True, None),
    ],
    ids=[
        "string-mask-rounds-both-ways",
        "other-buildable",
        "other-profession",
        "named-char",
        "unknown-mask",
        "bad-mask",
    ],
)
def test_char_cost_runes(data, raid, expected):
    assert level(data).char_costs(TALULAH, 23, raid=raid) == expected


def test_potential_cost_cut_adds_every_cost_reduction():
    def rank(attribute, value):
        modifier = {"attributeType": attribute, "formulaItem": "ADDITION", "value": value}
        return {"type": "BUFF", "buff": {"attributes": {"attributeModifiers": [modifier]}}}

    entry = {
        "potentialRanks": [rank("COST", -1.0), {"type": "CUSTOM", "buff": None}, rank("ATK", 35.0), rank("COST", -1.0)]
    }
    assert potential_cost_cut(entry) == 2
    assert potential_cost_cut({}) == 0


def test_doubled_card_that_the_raid_rune_explains_puts_raid_first():
    deployments = [dragged(13.4, "予愿安洁莉娜", 18), dragged(38.2, "塔露拉", 46), dragged(100.1, "塔露拉", 69)]
    cards = card_costs(FakeResources(), level(), deployments)
    angelina, talulah = cards  # 再部署的费用会涨，不比较
    assert angelina.fits_normal and angelina.fits_raid
    assert (talulah.seen, talulah.data, talulah.elite, talulah.potential) == (46, (23,), 2, 2)
    assert talulah.normal == {21, 22, 23} and talulah.raid == {42, 44, 46}
    assert not talulah.fits_normal and talulah.fits_raid
    assert talulah.evidence.image == "deploy-38-cards.jpg"
    assert rank_difficulties(cards) == (Difficulty.RAID, Difficulty.NORMAL)


@pytest.mark.parametrize("seen", [21, 22, 23], ids=["full-potential", "one-potential", "no-potential"])
def test_potential_difference_is_not_a_mismatch(seen):
    [talulah] = card_costs(FakeResources(), level(), [dragged(38.2, "塔露拉", seen)])
    assert talulah.fits_normal and not talulah.fits_raid
    assert rank_difficulties([talulah]) == (Difficulty.NORMAL, Difficulty.RAID)


def test_mismatch_that_no_difficulty_explains_keeps_normal_first():
    [talulah] = card_costs(FakeResources(), level({"runes": []}), [dragged(38.2, "塔露拉", 46)])
    assert not talulah.fits_normal and not talulah.fits_raid
    assert rank_difficulties([talulah]) == (Difficulty.NORMAL, Difficulty.RAID)
    assert rank_difficulties([]) == (Difficulty.NORMAL, Difficulty.RAID)


def test_only_known_operator_cards_are_compared():
    unread = replace(dragged(30.0, "塔露拉", 46), card=None)
    summon = dragged(40.0, "塔露拉", 46, kind=UnitKind.SUMMON)
    unknown = dragged(50.0, "Mon3tr", 10)
    assert card_costs(FakeResources(), level(), [unread, summon, unknown]) == []
    uncertain = {"runes": [rune("char_cost_mul", "FOUR_STAR", professions="UNKNOWN")]}
    assert card_costs(FakeResources(), level(uncertain), [dragged(38.2, "塔露拉", 46)]) == []


def life_rune(key, mask, value):
    return {"key": key, "difficultyMask": mask, "blackboard": [{"key": "value", "value": value, "valueStr": None}]}


@pytest.mark.parametrize(
    ("runes", "normal", "raid"),
    [
        ([], 3, 3),
        ([life_rune("global_lifepoint", "FOUR_STAR", 1.0)], 3, 1),
        ([life_rune("gbuff_lifepoint", "FOUR_STAR", 1.0)], 3, 1),
        ([life_rune("global_lifepoint", "NORMAL", 5.0)], 5, 3),
        ([life_rune("global_lifepoint", "ALL", 2.0), life_rune("gbuff_lifepoint", "FOUR_STAR", 1.0)], 2, 1),
        ([life_rune("global_lifepoint", "SIX_STAR", 1.0)], None, None),
        ([life_rune("enemy_attribute_mul", "FOUR_STAR", 1.0)], 3, 3),
    ],
    ids=["no-runes", "raid", "raid-gbuff", "normal", "all-then-raid", "unknown-mask", "unrelated"],
)
def test_life_points_of_each_difficulty(runes, normal, raid):
    data = {"options": {"maxLifePoint": 3}, "runes": runes}
    assert (life_points(data, "x_01"), life_points(data, "x_01#f#")) == (normal, raid)
