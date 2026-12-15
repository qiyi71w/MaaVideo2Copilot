"""视频准入：用合成的准入观测序列测试对局切分、开局检查、跳剪判定和 --battle 的选择。"""

from dataclasses import replace

import pytest

from maavideo2copilot.analyze.admission import (
    AdmissionFrame,
    Battle,
    BattleChoiceNeeded,
    SuspectedCut,
    admit,
    battle_list,
    split_battles,
)
from maavideo2copilot.analyze.screen import Card, Screen
from maavideo2copilot.analyze.video import UnsupportedVideo

B, SIDE, T, S, O = Screen.BATTLE, Screen.BATTLE_SIDE, Screen.TRANSITION, Screen.SETTLEMENT, Screen.OTHER
NORMAL_CHANGE = (1.5, 2.5, 3.0, 2.0, 1.0)  # 正常战斗画面每 0.2 秒的整体差异分数


def frames(*runs) -> list[AdmissionFrame]:
    """runs：(画面状态, 帧数, 各帧共同的字段)。每 0.2 秒一帧；战斗画面默认击杀数 0、正常的差异分数、亮度 100；
    转场默认读到开场标题。"""
    result = []
    for screen, n, *fields in runs:
        extra = fields[0] if fields else {}
        for _ in range(n):
            i = len(result)
            values = {}
            if screen in (B, SIDE):
                values = {"kills": 0, "cost": 10, "change": NORMAL_CHANGE[i % len(NORMAL_CHANGE)]}
                if screen == B:
                    values["level"] = 100.0
            elif screen == T:
                values = {"title": "DS-EX-4"}
            values.update(extra)
            result.append(AdmissionFrame(i * 6, round(i * 0.2, 3), screen, **values))
    return result


def at(seq, k, **fields) -> list[AdmissionFrame]:
    """把第 k 帧的字段换掉。"""
    seq = list(seq)
    seq[k] = replace(seq[k], **fields)
    return seq


def hud_jump(seq, k, by=6) -> list[AdmissionFrame]:
    """从第 k 帧起费用都多 by：第 k-1、k 帧之间 HUD 读数断开，像是中间的一段时间被剪掉了。"""
    return [replace(f, cost=f.cost + by) if i >= k and f.cost is not None else f for i, f in enumerate(seq)]


def cut(seq, k, change=12.0) -> list[AdmissionFrame]:
    """第 k-1、k 帧之间剪掉了一段：画面整体突变，费用也接不上。"""
    return hud_jump(at(seq, k, change=change), k)


def no_operators(k):
    return 0


# ---- 开局 ----


def test_battle_after_transition_with_clean_opening_is_admitted():
    seq = frames((T, 10), (B, 60), (S, 5))
    assert admit(seq, no_operators) == Battle(10, 70)


def test_video_starting_mid_battle_is_rejected_as_missing_opening():
    seq = frames((B, 40, {"kills": 7}), (S, 5))
    with pytest.raises(UnsupportedVideo, match="没拍到对局开局") as e:
        admit(seq, lambda k: 2)
    assert "击杀数是 7" in str(e.value)


def test_detector_box_at_first_battle_frame_does_not_reject_when_the_opening_title_was_read():
    # 开场淡入的暗帧上检测器误框出 1 个“干员”；开场标题证明拍到了开局
    seq = frames((T, 10), (B, 40), (S, 5))
    assert admit(seq, lambda k: 1) == Battle(10, 50)


def test_operators_on_field_without_opening_title_mean_missing_opening_even_with_zero_kills():
    seq = frames((T, 10, {"title": None}), (B, 40), (S, 5))
    with pytest.raises(UnsupportedVideo, match="场上检测到 1 名干员"):
        admit(seq, lambda k: 1)


def test_nonzero_kills_with_opening_title_still_mean_missing_opening():
    seq = frames((T, 10), (B, 40, {"kills": 3}), (S, 5))
    with pytest.raises(UnsupportedVideo, match="没拍到对局开局") as e:
        admit(seq, lambda k: 1)
    assert "击杀数是 3；开局时应该是 0" in str(e.value)
    assert "干员" not in str(e.value)


def test_operators_are_counted_on_the_first_battle_frame():
    seq = frames((T, 10), (B, 40), (S, 5))
    asked = []
    admit(seq, lambda k: asked.append(k) or 0)
    assert asked == [10]


# ---- 跳剪 ----


def test_sudden_change_in_battle_is_a_jump_cut():
    seq = cut(frames((T, 10), (B, 60), (S, 5)), 40)
    with pytest.raises(UnsupportedVideo, match="有跳剪") as e:
        admit(seq, no_operators)
    assert "0:07.8–0:08.0" in str(e.value)
    assert "费用从 10 变成 16" in str(e.value)


@pytest.mark.parametrize("panel", [231, 237, 243], ids=["before-the-cut", "between-scans", "right-after"])
def test_select_panel_between_scan_frames_explains_the_sudden_change(panel):
    # 点开场上单位放技能，整段落在两张扫描帧之间，扫描只拍到突变（第 39、40 张扫描帧是视频第 234、240 帧）。面板
    # 在突变之前不久（淡出造成突变）、两帧之间、或者紧接着突变（突变那帧是镜头移向单位的过渡帧）：不算跳剪
    seq = cut(frames((T, 10), (B, 60), (S, 5)), 40)
    assert admit(seq, no_operators, hidden_side=lambda a, b: a <= panel <= b) == Battle(10, 70)


@pytest.mark.parametrize("panel", [None, 249], ids=["no-panel", "unrelated-later-panel"])
def test_jump_cut_without_a_side_panel_that_explains_it_is_still_rejected(panel):
    # 没有面板，或者面板在突变后下一张扫描帧（246）之后才出现，和这次突变无关：仍按跳剪拒收
    seq = cut(frames((T, 10), (B, 60), (S, 5)), 40)
    with pytest.raises(UnsupportedVideo, match="有跳剪"):
        admit(seq, no_operators, hidden_side=lambda a, b: panel is not None and a <= panel <= b)


def test_sudden_change_with_several_kills_at_once_is_a_possible_cut_not_a_jump_cut():
    # 连杀加画面突变：可能是剪掉了一段，也可能是技能或召唤物爆炸。不拒收，在那个位置列一个核对型待确认项。
    seq = at(frames((T, 10), (B, 30), (B, 30, {"kills": 3}), (S, 5)), 40, change=12.0)
    battle = admit(seq, no_operators)
    assert (battle.first, battle.end) == (10, 70)
    (suspect,) = battle.cuts
    assert (suspect.before, suspect.after) == (39, 40)
    assert "0:07.8–0:08.0" in suspect.note and "击杀数从 0 变成 3" in suspect.note


@pytest.mark.parametrize(
    "hud",
    [{}, {"cost": 11}, {"kills": 1}],
    ids=["hud-unchanged", "cost-regenerates-one", "one-more-kill"],
)
def test_sudden_change_while_the_hud_runs_on_is_a_skill_effect_not_a_jump_cut(hud):
    # 大范围技能特效、弹窗：画面整体突变，但费用、击杀数按正常的节奏走，没有一段时间被剪掉。
    seq = frames((T, 10), (B, 30), (B, 30, hud), (S, 5))
    seq = at(seq, 40, change=12.0)
    assert admit(seq, no_operators) == Battle(10, 70)


def test_camera_switch_is_not_a_jump_cut():
    # 拖卡：切到侧视机位、切回常规机位时画面整体突变；切换前一帧镜头已经开始转动，还没读到信息面板。
    seq = frames((T, 10), (B, 20), (SIDE, 5), (B, 30), (S, 5))
    for k, change in ((29, 21.0), (30, 40.0), (35, 45.0), (36, 11.0)):
        seq = cut(seq, k, change)
    assert admit(seq, no_operators) == Battle(10, 65)


def test_pause_dimming_is_not_a_jump_cut():
    # 暂停：画面整体变暗再恢复，进出暂停时整体突变；暂停期间画面几乎不动。
    seq = frames((T, 10), (B, 20), (B, 15, {"level": 55.0, "change": 0.2}), (B, 30), (S, 5))
    for k, change in ((30, 30.0), (45, 30.0), (46, 6.0)):  # 恢复后镜头上的东西一下子都动起来
        seq = cut(seq, k, change)
    assert admit(seq, no_operators) == Battle(10, 75)


def test_busy_battle_with_large_but_steady_changes_is_not_a_jump_cut():
    seq = frames((T, 10), (B, 60, {"change": 8.0}), (S, 5))
    seq = cut(seq, 40, 14.0)  # 比前后大，但没有大到像跳剪
    assert admit(seq, no_operators) == Battle(10, 70)


def test_cost_jump_from_skill_refund_is_not_a_jump_cut():
    seq = frames((T, 10), (B, 30, {"cost": 3}), (B, 30, {"cost": 28}), (S, 5))
    assert admit(seq, no_operators) == Battle(10, 70)


def test_kills_going_back_is_a_jump_cut():
    seq = frames((T, 10), (B, 20), (B, 20, {"kills": 9}), (B, 20, {"kills": 4}), (S, 5))
    with pytest.raises(UnsupportedVideo, match="击杀数从 9 回退到 4"):
        admit(seq, no_operators)
    # 击杀数回退是强依据，扫描帧之间有侧视机位也照样拒收
    with pytest.raises(UnsupportedVideo, match="击杀数从 9 回退到 4"):
        admit(seq, no_operators, hidden_side=lambda a, b: True)


def test_single_misread_of_kills_is_not_a_jump_cut():
    seq = frames((T, 10), (B, 20), (B, 20, {"kills": 9}), (S, 5))
    seq = at(seq, 40, kills=3)
    assert admit(seq, no_operators) == Battle(10, 50)


def damage_digits_in_kills(change=None):
    """伤害数字飘到击杀数左边：“6/83”连续两帧读成“56/83”（第 40、41 帧），随后读回 6、再涨到 7。
    change 给定时，读成 56 的那一帧画面同时整体突变（技能特效）。"""
    seq = frames(
        (T, 10),
        (B, 10),
        (B, 20, {"kills": 6}),
        (B, 2, {"kills": 56}),
        (B, 1, {"kills": 6}),
        (B, 27, {"kills": 7}),
        (S, 5),
    )
    return seq if change is None else at(seq, 40, change=change)


@pytest.mark.parametrize("change", [None, 12.0], ids=["hud-only", "with-skill-effect"])
def test_damage_digits_read_into_kills_are_not_a_jump_cut(change):
    assert admit(damage_digits_in_kills(change), no_operators) == Battle(10, 70)


def mass_kill():
    """大范围技能一次消灭几十个敌人：击杀数从 6 涨到 50（第 30 帧），之后停在高位继续涨。"""
    return frames((T, 10), (B, 10), (B, 10, {"kills": 6}), (B, 20, {"kills": 50}), (B, 20, {"kills": 51}), (S, 5))


def test_kills_jumping_by_dozens_and_staying_up_is_a_mass_kill_not_a_misread():
    assert admit(mass_kill(), no_operators) == Battle(10, 70)


def test_sudden_change_with_a_mass_kill_is_a_possible_cut():
    (suspect,) = admit(at(mass_kill(), 30, change=12.0), no_operators).cuts
    assert suspect == SuspectedCut(29, 30, suspect.note) and "击杀数从 6 变成 50" in suspect.note


def test_kills_jump_with_the_cost_out_of_step_is_still_a_jump_cut():
    seq = hud_jump(at(frames((T, 10), (B, 30), (B, 30, {"kills": 3}), (S, 5)), 40, change=12.0), 40)
    with pytest.raises(UnsupportedVideo, match="费用从 10 变成 16"):
        admit(seq, no_operators)


# ---- 费用变少：有没有部署的迹象 ----

CARDS = (Card("drone", 5, 3, False, (0, 0, 0, 0)), Card("medic", 12, None, False, (0, 0, 0, 0)))
PLACED = (Card("drone", 5, 2, False, (0, 0, 0, 0)), Card("medic", 12, None, False, (0, 0, 0, 0)))


def cost_drop(drag=False, after_cards=CARDS, remaining=(None, None)):
    """第 47 帧（9.4 秒）画面整体突变，费用从 10 降到 5。drag 为真时 8.0–8.4 秒是拖卡界面，比突变早 0.8 秒以上，
    不在画面状态能解释突变的半秒以内；after_cards 是突变后的待部署区，remaining 是突变前后的剩余可放置角色。"""
    before = {"cards": CARDS, "remaining": remaining[0]}
    seq = frames(
        (T, 10),
        (B, 30, before),
        (SIDE if drag else B, 3, before),
        (B, 4, before),
        (B, 23, {"cost": 5, "cards": after_cards, "remaining": remaining[1]}),
        (S, 5),
    )
    return at(seq, 47, change=12.0)


def test_cost_drop_without_any_sign_of_a_deploy_is_a_jump_cut():
    with pytest.raises(UnsupportedVideo, match="费用从 10 变成 5，读数里却没有拖卡界面"):
        admit(cost_drop(), no_operators)


@pytest.mark.parametrize(
    "signs",
    [
        {"drag": True, "after_cards": PLACED},
        {"after_cards": PLACED},
        {"remaining": (7, 6)},
    ],
    ids=["drag-and-card-count", "card-count-only", "remaining-down-one"],
)
def test_cost_drop_with_signs_of_a_deploy_is_not_a_jump_cut(signs):
    # 扫描可能没拍到很快的拖卡：待部署区那张卡少了一张、或者剩余可放置角色减 1，单独也算部署的迹象。
    battle = admit(cost_drop(**signs), no_operators)
    assert (battle.first, battle.end, battle.cuts) == (10, 70, ())


# ---- 黑场 ----


def test_blackout_inside_a_battle_with_the_cost_out_of_step_is_a_jump_cut():
    # 战斗中间画面变黑又恢复（1 秒，不切开对局），费用一下子多了 20：剪掉了一段。
    seq = frames((T, 10), (B, 30), (O, 1), (T, 3, {"title": None}), (B, 30, {"cost": 30}), (S, 5))
    with pytest.raises(UnsupportedVideo, match="0:07.8–0:08.8 之间画面变黑又恢复.*费用从 10 变成 30"):
        admit(seq, no_operators)


def test_blackout_inside_a_battle_with_kills_jumping_is_a_possible_cut():
    seq = frames((T, 10), (B, 30), (O, 1), (T, 3, {"title": None}), (B, 30, {"kills": 17}), (S, 5))
    (suspect,) = admit(seq, no_operators).cuts
    assert (suspect.before, suspect.after) == (39, 44)
    assert "击杀数从 0 变成 17" in suspect.note


def test_unreadable_hud_without_a_blackout_is_not_compared_across():
    # 技能特效挡住了 HUD：中间没有黑场，前后读数不比较。
    seq = frames((T, 10), (B, 30), (O, 3), (B, 30, {"kills": 5}), (S, 5))
    battle = admit(seq, no_operators)
    assert battle.cuts == ()


def test_kills_going_back_right_after_a_brief_rise_is_still_a_jump_cut():
    # 击杀数 9 保持了一段，涨到 12 不到一秒就回退到 4：12 的读数存疑，但回退前已经读准的击杀数比 4 大，回退照样成立。
    seq = frames((T, 10), (B, 10), (B, 20, {"kills": 9}), (B, 3, {"kills": 12}), (B, 17, {"kills": 4}), (S, 5))
    with pytest.raises(UnsupportedVideo, match="回退到 4"):
        admit(seq, no_operators)


def test_kills_held_a_little_over_a_second_then_going_back_is_a_jump_cut():
    # 击杀数从 6 涨到 9，保持 1.2 秒（比误读回落的最长 1 秒久）后回退到 7：9 是读准的，回退成立。
    seq = frames((T, 10), (B, 10), (B, 20, {"kills": 6}), (B, 6, {"kills": 9}), (B, 20, {"kills": 7}), (S, 5))
    with pytest.raises(UnsupportedVideo, match="击杀数从 9 回退到 7"):
        admit(seq, no_operators)


# ---- 对局切分 ----


def two_battles(second_kills=0):
    return frames(
        (T, 10),
        (B, 40),
        (S, 10),
        (O, 20),
        (Screen.FORMATION, 10),
        (T, 10),
        (B, 40, {"kills": second_kills}),
        (S, 5),
    )


def test_battles_are_split_at_settlement_and_transition():
    assert split_battles(two_battles()) == [Battle(10, 50), Battle(100, 140)]


def test_battle_without_settlement_ends_at_its_last_battle_frame_before_a_transition():
    seq = frames((T, 10), (B, 40, {"kills": 3}), (T, 10), (B, 40), (S, 5))
    assert split_battles(seq) == [Battle(10, 49), Battle(60, 100)]


def test_brief_unreadable_frame_inside_battle_does_not_split_it():
    seq = frames((T, 10), (B, 20), (T, 2), (B, 20), (S, 5))
    assert split_battles(seq) == [Battle(10, 52)]


def test_multiple_battles_without_choice_list_every_battle():
    with pytest.raises(BattleChoiceNeeded) as e:
        admit(two_battles(), no_operators)
    battles = e.value.battles
    assert [(b.number, b.start, b.end, b.problem) for b in battles] == [(1, 2.0, 10.0, None), (2, 20.0, 28.0, None)]
    lines = battle_list(e.value)
    assert "--battle" in lines[0]
    assert lines[1:] == ["  1. 0:02.0–0:10.0  受支持", "  2. 0:20.0–0:28.0  受支持"]


def test_battle_list_gives_reason_for_unsupported_battles():
    with pytest.raises(BattleChoiceNeeded) as e:
        admit(two_battles(second_kills=5), no_operators)
    assert e.value.battles[0].problem is None
    assert "没拍到对局开局" in e.value.battles[1].problem
    assert "不受支持，没拍到对局开局" in battle_list(e.value)[2]


def test_choosing_a_supported_battle_ignores_the_others():
    assert admit(two_battles(), no_operators, choice=2) == Battle(100, 140)
    seq = at(two_battles(), 30, change=20.0)  # 第一个对局有跳剪
    assert admit(seq, no_operators, choice=2) == Battle(100, 140)


def test_choosing_an_unsupported_battle_is_rejected():
    with pytest.raises(UnsupportedVideo, match="没拍到对局开局"):
        admit(two_battles(second_kills=5), no_operators, choice=2)


def test_choosing_a_battle_that_does_not_exist_lists_the_battles():
    with pytest.raises(BattleChoiceNeeded) as e:
        admit(two_battles(), no_operators, choice=3)
    assert e.value.requested == 3
    assert "没有第 3 个" in battle_list(e.value)[0]


def test_video_without_battle_screens_is_unsupported():
    with pytest.raises(UnsupportedVideo, match="没有识别到对局"):
        admit(frames((T, 10), (O, 10)), no_operators)


# ---- 按关卡标题切分 ----


def stages_cut_together(gap=(), title_on_battle=True):
    """两关剪在一起：第一关打到击杀数 7，下一关的开场标题叠在战斗画面上（第 50、51 帧），画面整体突变，击杀数归零。
    gap 是两关之间的一小段转场，title_on_battle 为假时标题只出现在这段转场上。"""
    title = {"title": "DS-EX-5"} if title_on_battle else {}
    seq = frames(
        (T, 10),
        (B, 20),
        (B, 20, {"kills": 7}),
        *gap,
        (B, 2, title),
        (B, 28),
        (S, 5),
    )
    return at(seq, 50 + sum(n for _, n, *_ in gap), change=25.0)


def test_stage_title_over_the_battle_screen_starts_a_new_battle():
    assert split_battles(stages_cut_together()) == [Battle(10, 49), Battle(50, 80)]
    with pytest.raises(BattleChoiceNeeded) as e:
        admit(stages_cut_together(), no_operators)
    # 切换处击杀数从 7 归零、画面整体突变，两个对局都不算跳剪
    assert [(b.start, b.end, b.problem) for b in e.value.battles] == [(2.0, 9.8, None), (10.0, 16.0, None)]


def test_stage_title_on_a_short_transition_before_the_next_stage_starts_a_new_battle():
    # 两关之间只隔着 0.8 秒的黑场（不到切开对局的中断），标题读在黑场上。
    seq = stages_cut_together(gap=((T, 4, {"title": "DS-EX-5"}),), title_on_battle=False)
    assert split_battles(seq) == [Battle(10, 49), Battle(54, 84)]


@pytest.mark.parametrize(
    "fields",
    [{"kills": 0}, {"kills": 7}],
    ids=["kills-never-rose", "kills-not-reset"],
)
def test_code_like_text_read_mid_battle_does_not_split_it(fields):
    # 战斗中偶尔把画面上的字读成关卡代号：击杀数没有归零，不切开。
    seq = frames((T, 10), (B, 20, fields), (B, 1, {**fields, "title": "1-2"}), (B, 20, fields), (S, 5))
    assert split_battles(seq) == [Battle(10, 51)]


# ---- 评审修复 ----


def test_sudden_change_near_an_unreadable_frame_is_still_a_jump_cut():
    # 读不出 HUD 的一帧不是机位切换、暂停或拖卡，不能拿来解释旁边的突变。
    seq = cut(frames((T, 10), (B, 30), (O, 1), (B, 30), (S, 5)), 42)
    with pytest.raises(UnsupportedVideo, match="有跳剪"):
        admit(seq, no_operators)


def test_opening_fade_in_right_after_the_first_battle_frame_is_not_a_jump_cut():
    seq = frames((T, 10), (B, 60), (S, 5))
    seq = cut(seq, 11, 19.0)
    seq = cut(seq, 12, 14.0)
    assert admit(seq, no_operators) == Battle(10, 70)


def test_opening_fade_in_exactly_half_a_second_after_the_first_battle_frame_at_12_fps():
    # 12 fps 每 2 帧取一帧：第一个战斗帧是第 22 帧（1.833 秒），淡入的突变落在第 28 帧（2.333 秒）和第 30 帧之间。
    def at12(index, screen, **fields):
        if screen == B:
            change = NORMAL_CHANGE[index // 2 % len(NORMAL_CHANGE)]
            fields = {"kills": 0, "cost": 10, "change": change, "level": 100.0, **fields}
        return AdmissionFrame(index, round(index / 12, 3), screen, **fields)

    seq = [at12(i, T, title="DS-EX-4") for i in range(0, 22, 2)]
    seq += [at12(i, B, **({"change": 12.0} if i == 30 else {})) for i in range(22, 400, 2)]
    seq = hud_jump(seq, 15) + [at12(400, S)]  # 第 15 个观测是第 30 帧
    assert admit(seq, no_operators) == Battle(11, len(seq) - 1)


def battle_with_ending():
    """开局倍速按钮暗一会儿；对局结束时倍速按钮变暗，“任务完成”横幅滑入，画面几次整体突变后转场进入结算。"""
    seq = frames(
        (T, 10),
        (B, 3, {"speed_active": False}),
        (B, 57, {"speed_active": True}),
        (B, 10, {"speed_active": False}),  # 第 70 帧（14.0 秒）起对局结束
        (T, 5),
        (S, 5),
    )
    for k, change in ((70, 18.5), (71, 9.5), (72, 12.0), (76, 10.7)):
        seq = cut(seq, k, change)
    return seq


def test_mission_accomplished_banner_at_battle_end_is_not_a_jump_cut():
    assert admit(battle_with_ending(), no_operators) == Battle(10, 85)


def test_jump_cut_a_second_before_the_battle_end_is_still_a_jump_cut():
    seq = cut(battle_with_ending(), 64, 20.0)
    with pytest.raises(UnsupportedVideo, match="0:12.6–0:12.8"):
        admit(seq, no_operators)


def test_dark_button_at_the_opening_is_not_taken_as_the_battle_end():
    # 开局时按钮是暗的，之后一直读不出按钮（例如被水印挡住）：战斗中的跳剪照样要发现。
    seq = frames((T, 10), (B, 3, {"speed_active": False}), (B, 57), (S, 5))
    seq = cut(seq, 40, 20.0)
    with pytest.raises(UnsupportedVideo, match="0:07.8–0:08.0"):
        admit(seq, no_operators)


def test_interruption_of_exactly_the_break_does_not_split_a_battle():
    def at30(index, screen, **fields):  # 30 fps 视频的帧号和时间（视频时间取到毫秒）
        if screen == B:
            fields = {"kills": 0, "change": 2.0, "level": 100.0, **fields}
        return AdmissionFrame(index, round(index / 30, 3), screen, **fields)

    seq = [at30(90, T, title="DS-EX-4"), at30(96, T, title="DS-EX-4")]
    seq += [at30(102, B)]  # 3.4 秒
    seq += [at30(i, T, title="DS-EX-4") for i in range(108, 132, 6)]  # HUD 一时读不出，标题还在
    seq += [at30(i, B) for i in range(132, 300, 6)]  # 4.4 秒起，与上一个战斗帧恰好相隔 1 秒
    seq += [at30(300, S)]
    assert split_battles(seq) == [Battle(2, len(seq) - 1)]


def test_battle_without_readable_opening_title_is_listed_and_rejected_as_unsupported():
    seq = two_battles()
    seq = [replace(f, title=None) if k >= 60 else f for k, f in enumerate(seq)]  # 第二个对局的开场标题没读出来
    with pytest.raises(BattleChoiceNeeded) as e:
        admit(seq, no_operators)
    assert e.value.battles[0].problem is None
    assert "关卡代号" in e.value.battles[1].problem
    with pytest.raises(UnsupportedVideo, match="关卡代号"):
        admit(seq, no_operators, choice=2)
    assert admit(seq, no_operators, choice=1) == Battle(10, 50)
