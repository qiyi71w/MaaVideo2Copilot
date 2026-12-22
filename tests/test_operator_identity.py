"""干员身份、几技能、编队名单和格子类型约束：合成的游戏数据和面板读数。"""

from types import SimpleNamespace

import pytest

from maavideo2copilot import cli
from maavideo2copilot.analyze.deploy import StageGeometry, final_card, tile_candidates
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText
from maavideo2copilot.draft import compile_draft
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    DeploymentObservation,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Estimate,
    Evidence,
    Flag,
    Source,
    SpeedState,
    TimeSpan,
)
from maavideo2copilot.resources import GAMEDATA, Operator, ResourceCache, Skill, UnknownOperator, open_resources
from maavideo2copilot.resources import upstream as up

# 名字 -> [(char_id, position, 技能名, 各精英阶段的等级上限)]。阿米娅有近战、远程两种形态；Lancet-2 没有技能。
OPERATORS = {
    "冻河": [("char_a", "RANGED", ["冰河之息", "寒潮"], (50, 80, 90))],
    "塔露拉": [("char_b", "MELEE", ["焚烬", "灼痕", "寒潮"], (50, 80, 90))],
    "德克萨斯": [("char_c", "MELEE", ["冲锋号令·γ型", "剑雨"], (50, 70, 80))],
    "缄默德克萨斯": [("char_d", "MELEE", ["暗锋", "剑影"], (50, 80, 90))],
    "阿米娅": [
        ("char_e", "RANGED", ["战术咏唱·γ型", "精神爆发", "奇美拉"], (50, 80, 90)),
        ("char_f", "MELEE", ["影霄", "铳影"], (50, 80, 90)),
    ],
    "歌蕾蒂娅": [("char_g", "MELEE", ["攻防一体", "潮涌", "怒潮凛冬"], (50, 80, 90))],
    "Lancet-2": [("char_h", "RANGED", [], (30,))],
}
# 职业特性额外允许放置的位置：歌蕾蒂娅是钩索师，特性“可以放置于远程位”。
TRAITS = {"char_g": frozenset({"RANGED"})}


class Catalog:
    def operator_names(self):
        return list(OPERATORS)

    def operators(self, name):
        forms = OPERATORS.get(name, [])
        return [Operator(cid, name, pos, "", (), TRAITS.get(cid, frozenset())) for cid, pos, _, _ in forms]

    def _entry(self, char_id):
        for forms in OPERATORS.values():
            for cid, _, skills, levels in forms:
                if cid == char_id:
                    return skills, levels
        raise UnknownOperator(f"游戏数据里没有干员 {char_id}")

    def skills(self, char_id):
        return [Skill(f"{char_id}_{n}", s) for n, s in enumerate(self._entry(char_id)[0], 1)]

    def max_levels(self, char_id):
        return self._entry(char_id)[1]


def panels(name, skill, level=60, frames=5, elite=()):
    return [PanelText(Text(name, 0.99), Text(skill, 0.99), level, elite) for _ in range(frames)]


def identify(*args, **kwargs):
    return Identifier(Catalog()).identify(panels(*args, **kwargs))


def values(candidates):
    return [c.value for c in candidates]


def compile_one(identity, roster=()):
    evidence = (Evidence("deploy-01-panel.jpg", "信息面板", 18.0),)
    event = DeployEvent(
        video_time=18.0,
        name=identity.name,
        skill=identity.skill,
        elite=identity.elite,
        location=(Candidate((1, 1), 0.99),),
        direction=(),
        evidence=evidence,
        flags=identity.flags(roster),
    )
    observation = DeploymentObservation(
        source=Source("sample.mp4"),
        battle=TimeSpan(12.0, 104.0),
        stage=Estimate((Candidate("act56side_ex04", 1.0),), evidence),
        difficulty=DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON),
        roster=tuple(roster),
        initial_speed=SpeedState(1, evidence),
        speed_toggles=(),
        deployments=(event,),
        battle_end=Evidence("battle-end.jpg", "结算", 104.0),
    )
    return compile_draft(observation, {"maa": "a" * 40, "gamedata": "b" * 40}, "v6.7.0")


def pending_at(draft, pointer):
    return [p for p in draft["pending"] if p["pointer"] == pointer]


def test_clear_panel_gives_operator_and_skill_number():
    identity = identify("德克萨斯", "冲锋号令·γ型")
    assert identity.name[0] == Candidate("德克萨斯", 0.99)
    assert identity.name[0].confidence - identity.name[1].confidence >= 0.2  # 缄默德克萨斯 只是相近
    assert values(identity.skill) == [1]
    draft = compile_one(identity)
    assert draft["copilot"]["actions"][0]["name"] == "德克萨斯"
    assert draft["copilot"]["opers"][0]["skill"] == 1
    assert not pending_at(draft, "/actions/0/name") and not pending_at(draft, "/opers/0/skill")


def test_skill_name_is_matched_only_within_the_operators_own_skills():
    # 塔露拉的三技能也叫“寒潮”，但冻河的“寒潮”是二技能。
    assert values(identify("冻河", "寒潮").skill) == [2]
    # 面板读到别人的技能名：只在冻河自己的技能里找，找不到相近的就没有候选，不会换成塔露拉的几技能。
    identity = identify("冻河", "灼痕")
    assert identity.skill == ()
    assert pending_at(compile_one(identity), "/opers/0/skill")[0]["candidates"] == []


def test_half_read_skill_name_that_matches_only_one_skill_is_adopted():
    # 只读出“冰河之息”的一半：把握 0.99 × 0.5，低于几技能的阈值，但冻河的其他技能都对不上
    identity = identify("冻河", "冰之")
    assert values(identity.skill) == [1] and identity.skill[0].confidence < 0.7
    draft = compile_one(identity)
    assert draft["copilot"]["opers"][0]["skill"] == 1
    assert not pending_at(draft, "/opers/0/skill")


def test_skill_less_operator_gets_skill_zero_and_no_skill_items():
    # 面板上没有技能名可读：几技能直接是 0，草稿里技能用法也写 0，两项都不列待确认项。
    identity = identify("Lancet-2", "")
    assert identity.skill == (Candidate(0, 1.0),)
    draft = compile_one(identity)
    assert draft["copilot"]["opers"] == [{"name": "Lancet-2", "skill": 0, "skill_usage": 0, "generated": True}]
    assert not pending_at(draft, "/opers/0/skill") and not pending_at(draft, "/opers/0/skill_usage")


def test_operator_read_clearly_is_adopted_even_when_the_roster_lacks_it():
    identity = identify("冻河", "寒潮")
    assert identity.flags(("塔露拉", "冻河")) == frozenset()
    assert identity.flags(()) == frozenset()  # 没拍到编队界面时不核对
    assert identity.flags(("塔露拉", "德克萨斯")) == {Flag.NOT_IN_ROSTER}
    draft = compile_one(identity, roster=("塔露拉", "德克萨斯"))
    assert draft["copilot"]["actions"][0]["name"] == "冻河"
    assert not pending_at(draft, "/actions/0/name")


def test_name_not_in_operator_data_is_pending():
    identity = identify("某位新干员", "新技能")
    assert identity.name == () and identity.skill == ()
    draft = compile_one(identity)
    assert draft["copilot"]["actions"][0]["name"] is None
    assert pending_at(draft, "/actions/0/name")[0]["candidates"] == []


class WithNewOperator(Catalog):
    """MAA 的干员数据里有、游戏数据里还没有的干员（两个上游分别固定版本时会出现）。"""

    def operator_names(self):
        return [*OPERATORS, "新干员"]

    def operators(self, name):
        return [Operator("char_new", name, "MELEE", "", ())] if name == "新干员" else super().operators(name)


def test_operator_missing_from_game_data_keeps_its_name_without_skill_or_elite_candidates():
    identity = Identifier(WithNewOperator()).identify(panels("新干员", "新技能"))
    assert values(identity.name) == ["新干员"]
    assert identity.skill == () and identity.elite == ()


@pytest.mark.parametrize("table", [up.SKILL_TABLE, up.CHARACTER_TABLE], ids=["skill-table", "character-table"])
def test_game_data_download_failure_while_identifying_fails_analyze_without_a_draft(
    tmp_path, fake, monkeypatch, capsys, table
):
    fake.publish_both("v1")
    assert cli.main(["resources", "update"]) == 0
    (ResourceCache().file_path(GAMEDATA, open_resources().gamedata_sha, table)).unlink()
    fake.stop()  # 缺的表补下载不了

    def identifying(video, staging, source, resources, battle=None, difficulty=None):
        Identifier(resources).identify(panels("德克萨斯", "剑雨"))
        (staging / "draft.json").write_text("{}", "utf-8")
        return {"copilot": {"actions": [], "stage_name": "act56side_ex04"}, "pending": []}

    monkeypatch.setattr(cli, "Video", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli, "analyze", identifying)
    video, out = tmp_path / "clip.mp4", tmp_path / "out"
    video.write_bytes(b"video")
    capsys.readouterr()
    assert cli.main(["analyze", str(video), "--out", str(out)]) == 1
    assert "无法访问" in capsys.readouterr().out
    assert not out.exists()


def test_partly_read_name_is_pending_and_keeps_the_closest_operator():
    draft = compile_one(identify("塔露", "焚烬"))
    [item] = pending_at(draft, "/actions/0/name")
    assert item["candidates"][0]["value"] == "塔露拉"


def test_unknown_name_keeps_a_panel_frame_for_evidence():
    unknown = [PanelText(Text("某位新干员", s), Text("新技能", 0.99), 60, ()) for s in (0.9, 0.99, 0.95)]
    assert Identifier(Catalog()).identify(unknown).shown == 1


def test_elite_is_narrowed_by_level_and_left_out_of_the_draft():
    assert values(identify("冻河", "寒潮", level=60).elite) == [1, 2]
    assert values(identify("冻河", "寒潮", level=85).elite) == [2]
    assert values(identify("冻河", "寒潮", level=40).elite) == [0, 1, 2]
    assert identify("冻河", "寒潮", level=None).elite == ()
    draft = compile_one(identify("冻河", "寒潮", level=85))
    assert "elite" not in str(draft["copilot"]) and not [p for p in draft["pending"] if "elite" in p["pointer"]]


def test_elite_icon_decides_the_stage_when_it_clearly_matches_one_template():
    # 匹配分依次是精英 0、1、2 的模板。
    assert identify("冻河", "寒潮", level=40, elite=(0.56, 0.68, 0.97)).elite == (Candidate(2, 0.97),)
    assert identify("冻河", "寒潮", level=None, elite=(0.95, 0.6, 0.5)).elite == (Candidate(0, 0.95),)
    # 两个模板差不多像，或者最像的阶段和等级矛盾：按等级给候选。
    assert values(identify("冻河", "寒潮", level=60, elite=(0.5, 0.9, 0.85)).elite) == [1, 2]
    assert values(identify("冻河", "寒潮", level=60, elite=(0.97, 0.6, 0.5)).elite) == [1, 2]


def test_one_truncated_read_does_not_change_the_operator():
    # 同一张卡，最后一帧把“缄默德克萨斯”读丢了前缀，丢掉后正好是另一名干员。
    reads = panels("缄默德克萨斯", "暗锋", frames=6) + panels("德克萨斯", "暗锋", frames=1)
    draft = compile_one(Identifier(Catalog()).identify(reads))
    name = draft["copilot"]["actions"][0]["name"]
    pending = [c["value"] for p in pending_at(draft, "/actions/0/name") for c in p["candidates"]]
    assert name == "缄默德克萨斯" or "缄默德克萨斯" in pending


def test_switched_card_only_counts_from_the_direction_ui_of_the_final_drag():
    # 先点了冻河的卡（帧 10–15），又换成塔露拉拖下去；朝向选择 UI 从帧 30 开始。
    reads = [(i, panels("冻河", "寒潮", frames=1)[0]) for i in range(10, 16)]
    reads += [(i, panels("塔露拉", "焚烬", frames=1)[0]) for i in range(30, 33)]
    final = final_card(reads, 30)
    assert [i for i, _ in final] == [30, 31, 32]
    identity = Identifier(Catalog()).identify([t for _, t in final])
    assert identity.name == (Candidate("塔露拉", 0.99),)
    assert values(identity.skill) == [1]
    # 拖动时技能名一栏换成“拖回中心区域取消”：同一张卡在朝向选择 UI 出现前的读数也算，技能名从那里来。
    held = [(i, panels("塔露拉", "焚烬", frames=1)[0]) for i in range(20, 30)]
    dragged = [(i, panels("塔露拉", "拖回中心区域取消", frames=1)[0]) for i in range(33, 36)]
    final = final_card(reads[:6] + held + dragged, 33)
    assert [i for i, _ in final] == [*range(20, 30), 33, 34, 35]
    assert values(Identifier(Catalog()).identify([t for _, t in final]).skill) == [1]
    # 没找到朝向选择 UI 时用全部读数：混了两张卡，干员名列为待确认项。
    ident = Identifier(Catalog())
    mixed = ident.identify([t for _, t in final_card(reads, None)], one_card=False)
    [item] = pending_at(compile_one(mixed), "/actions/0/name")
    assert {c["value"] for c in item["candidates"]} >= {"冻河", "塔露拉"}
    # 前一张卡读得多、拖下去的那张只读到一帧，也要列为待确认项；拖下去的那张最后显示，预填它。
    skewed = panels("冻河", "寒潮", frames=11) + panels("塔露拉", "焚烬", frames=1)
    [item] = pending_at(compile_one(ident.identify(skewed, one_card=False)), "/actions/0/name")
    assert [c["value"] for c in item["candidates"]][:2] == ["塔露拉", "冻河"]
    # 只是读丢了前缀（相像的名字）不算换卡。
    truncated = panels("缄默德克萨斯", "暗锋", frames=6) + panels("德克萨斯", "暗锋", frames=1)
    assert ident.identify(truncated, one_card=False).name[0].value == "缄默德克萨斯"


def test_roster_keeps_names_read_in_most_formation_frames():
    clear = [Text("德克萨斯", 1.0), Text("冻河", 1.0), Text("助战干员", 0.99), Text("ISLAND", 0.95)]
    frames = [clear, clear, [*clear, Text("塔露拉", 1.0)], [*clear[:2], Text("③河", 0.99)]]
    assert Identifier(Catalog()).roster(frames) == ("德克萨斯", "冻河")


def test_tile_type_follows_operator_position():
    # 一行四格：近战位、远程位、两种都可以、不可部署。
    geometry = StageGeometry(
        tiles=[[{"buildableType": 1}, {"buildableType": 2}, {"buildableType": 3}, {"buildableType": 0}]],
        normal={},
        side={(0, 0): (100.0, 100.0), (1, 0): (140.0, 100.0), (2, 0): (180.0, 100.0), (3, 0): (220.0, 100.0)},
    )
    assert geometry.deployable() == {(0, 0), (1, 0), (2, 0)}
    melee = identify("德克萨斯", "剑雨").tile_positions(())
    assert melee == {"MELEE"}
    assert geometry.deployable(melee) == {(0, 0), (2, 0)}
    assert geometry.deployable(identify("冻河", "寒潮").tile_positions(())) == {(1, 0), (2, 0)}
    # 钩索师是近战干员，特性允许放在远程位。
    gladiia = identify("歌蕾蒂娅", "潮涌").tile_positions(())
    assert gladiia == {"MELEE", "RANGED"}
    assert geometry.deployable(gladiia) == {(0, 0), (1, 0), (2, 0)}
    # 朝向选择 UI 的中心落在远程位上，近战干员只能在近战位和两用格里选。
    candidates = tile_candidates((140.0, 100.0), geometry.side, geometry.deployable(melee))
    assert set(values(candidates)) == {(0, 0), (2, 0)}


def test_uncertain_operator_does_not_constrain_tile_type():
    # 只读出“塔露”：塔露拉会列为待确认项，不能按近战位排除格子，否则真正部署的远程位会被排除。
    assert identify("塔露", "焚烬").tile_positions(()) == frozenset()
    # 不在编队名单内的干员，读得准也不按它的数据排除格子。
    assert identify("冻河", "寒潮").tile_positions(("塔露拉",)) == frozenset()
    assert identify("冻河", "寒潮").tile_positions(("冻河",)) == {"RANGED"}


def test_skill_name_picks_the_form_of_an_operator_with_several_forms():
    assert identify("阿米娅", "影霄").tile_positions(()) == {"MELEE"}
    assert identify("阿米娅", "奇美拉").tile_positions(()) == {"RANGED"}
    unread = [PanelText(Text("阿米娅", 0.99), None, 60, ()) for _ in range(3)]
    assert Identifier(Catalog()).identify(unread).tile_positions(()) == {"MELEE", "RANGED"}
    # 技能名只读出一个字、把握很低：不能凭它认定形态。
    weak = [PanelText(Text("阿米娅", 0.99), Text("影", 0.4), 60, ()) for _ in range(3)]
    assert Identifier(Catalog()).identify(weak).tile_positions(()) == {"MELEE", "RANGED"}
    # 技能名读得清楚，只混进一帧对不上任何技能的乱码：照样认定形态。
    noisy = [PanelText(Text("阿米娅", 0.99), Text("影霄", 0.99), 60, ()) for _ in range(4)]
    noisy.append(PanelText(Text("阿米娅", 0.99), Text("乱码", 0.99), 60, ()))
    assert Identifier(Catalog()).identify(noisy).tile_positions(()) == {"MELEE"}
