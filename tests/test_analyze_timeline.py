import pytest

from maavideo2copilot.analyze.deploy import Sample, find_cost_drops
from maavideo2copilot.analyze.pipeline import (
    AnalysisError,
    Scanned,
    guess_stage,
    judge_difficulty,
    last_formation,
    speed_timeline,
)
from maavideo2copilot.analyze.screen import PARADOX_TITLE, Reading, Screen, SpeedIcon
from maavideo2copilot.analyze.video import UnsupportedVideo
from maavideo2copilot.observation import Difficulty, DifficultyBasis
from maavideo2copilot.resources import StageInfo


def costs(*values, side=()) -> list[Sample]:
    return [Sample(i * 6, i * 0.2, Screen.BATTLE_SIDE if i in side else Screen.BATTLE, v) for i, v in enumerate(values)]


def drop_points(samples):
    return [(d.before.cost, d.after.cost) for d in find_cost_drops(samples)]


def test_deploy_cost_drop_is_found():
    assert drop_points(costs(16, 17, 18, 24, 24, 2, 2, 3, side=(3, 4))) == [(24, 2)]


def test_single_misread_low_or_high_is_not_a_drop():
    assert drop_points(costs(10, 11, 1, 11, 12)) == []
    assert drop_points(costs(10, 61, 11, 12)) == []


def test_unreadable_cost_is_skipped_and_drops_with_a_steady_reading_between_are_kept():
    assert drop_points(costs(20, None, 10, 10, 3, 4)) == [(20, 10), (10, 3)]


def test_falling_cost_counter_is_one_drop():
    # 部署 18 费：费用数字从 20 递减到 2，扫描读到了中间值 11。
    assert drop_points(costs(20, 20, 11, 2, 2, 3, side=(0, 1))) == [(20, 2)]
    assert drop_points(costs(20, None, 11, 2, 2)) == [(20, 2)]


def test_high_misread_just_before_a_drop_does_not_move_the_drop():
    assert drop_points(costs(20, 61, 20, 5, 5)) == [(20, 5)]


def speeds(*items) -> list[Scanned]:
    """items：(倍速, 按钮是否可点)；None 表示没读到。"""
    return [
        Scanned(i * 6, i * 0.2, Reading(Screen.BATTLE, cost=10, speed=None if s is None else SpeedIcon(*s)))
        for i, s in enumerate(items)
    ]


def test_speed_toggle_ignores_dim_button_and_cursor_flicker():
    samples = speeds(
        (1, False),
        (1, False),
        None,  # 开局：按钮还是暗的，1 倍速
        (2, True),
        (1, True),
        (1, True),  # 点击时鼠标盖住箭头
        (2, True),
        (2, True),
        (2, True),
        (1, False),
        (1, False),  # 对局结束，按钮变暗
    )
    timeline = speed_timeline(samples)
    assert timeline.initial == 1
    assert [t.time for t in timeline.toggles] == [samples[6].time]


def test_speed_toggled_back_and_forth():
    timeline = speed_timeline(speeds((2, True), (2, True), (1, True), (1, True), (2, True), (2, True)))
    assert timeline.initial == 2
    assert [t.reading.speed.speed for t in timeline.toggles] == [1, 2]


def test_no_speed_reading():
    assert speed_timeline(speeds(None, None)) is None


STAGES = {
    "DS-EX-4": [
        StageInfo("act56side_ex04#f#", "level_ex04", "DS-EX-4", "硬纸箱", 11, 9, "ex04_f.json"),
        StageInfo("act56side_ex04", "level_ex04", "DS-EX-4", "硬纸箱", 11, 9, "ex04.json"),
    ],
    "DS-EX-6": [StageInfo("act56side_ex06", "level_ex06", "DS-EX-6", "另一关", 11, 9, "ex06.json")],
    # 两个活动都有 DS-2。
    "DS-2": [
        StageInfo("act1dp_s02", "level_dp_s02", "DS-2", "傍晚小憩！", 11, 7, "dp_s02.json"),
        StageInfo("act56side_02", "level_02", "DS-2", "藏宝屋", 9, 6, "02.json"),
    ],
    "DS-3": [StageInfo("act56side_03", "level_03", "DS-3", "兔子洞", 11, 7, "03.json")],
    "1-1": [StageInfo("main_01-01", "level_01-01", "1-1", "孤岛", 9, 7, "01-01.json")],
    "1-11": [StageInfo("main_01-11", "level_01-11", "1-11", "遗忘", 11, 7, "01-11.json")],
    # 同一代号下，一关的名字包含另一关的名字。
    "ISW-NO": [
        StageInfo("act1_isw_a", "level_a", "ISW-NO", "饥渴", 8, 8, "a.json"),
        StageInfo("act1_isw_b", "level_b", "ISW-NO", "饥渴祭坛", 11, 7, "b.json"),
    ],
    # 悖论模拟：MAA 关卡总表里代号就是关卡 id；另有一关普通关卡也叫“玩家”。
    "mem_whitw2_1": [StageInfo("mem_whitw2_1", "level_memory_whitw2_1", "mem_whitw2_1", "玩家", 11, 8, "m1.json")],
    "mem_texas_1": [StageInfo("mem_texas_1", "level_memory_texas_1", "mem_texas_1", "玩家之间", 9, 7, "m2.json")],
    "PL-1": [StageInfo("act_pl_01", "level_pl_01", "PL-1", "玩家", 9, 7, "pl01.json")],
}


class FakeStages:
    def find_stages(self, code):
        return STAGES.get(code, [])

    def stages(self):
        return [info for infos in STAGES.values() for info in infos]

    def paradox_stages(self):
        return [info for info in self.stages() if info.stage_id.startswith("mem_")]


def opening(*runs) -> list[Scanned]:
    """runs：(画面状态, 读到的关卡代号, 帧数)。"""
    samples = []
    for screen, title, n in runs:
        for _ in range(n):
            i = len(samples)
            cost = 10 if screen in (Screen.BATTLE, Screen.BATTLE_SIDE) else None
            samples.append(Scanned(i * 6, i * 0.2, Reading(screen, cost=cost, title=title)))
    return samples


def test_stage_comes_from_opening_title_not_earlier_screens():
    samples = opening(
        (Screen.TRANSITION, "DS-EX-6", 15),  # 选关画面上读到了另一关的代号
        (Screen.FORMATION, None, 5),
        (Screen.TRANSITION, None, 3),
        (Screen.TRANSITION, "DS-EX-4", 7),  # 开场转场标题
        (Screen.BATTLE, "DS-EX-4", 3),  # 标题叠在刚出现的战斗画面上
        (Screen.BATTLE, None, 20),
    )
    guess = guess_stage(samples, samples[30], FakeStages())
    assert [c.value for c in guess.stage] == ["act56side_ex04"]
    assert guess.stage[0].confidence == 1.0
    assert guess.title.reading.title == "DS-EX-4"


EX4 = STAGES["DS-EX-4"][1]  # 本对局的关卡：DS-EX-4 硬纸箱
EX4_HEADER = ("容PERATIONDS-EX-4", "硬纸箱")  # 突袭详情页上读到的样子：代号连着突袭标签和“OPERATION”


def screens(*runs) -> list[Scanned]:
    """runs：(画面状态, 开战前画面按钮上的字, 帧数[, 关卡详情读到的 (代号一行, 关卡名)])；开战前画面默认是本关。"""
    samples = []
    for screen, button, n, *header in runs:
        code, name = header[0] if header else EX4_HEADER if screen == Screen.PRE_BATTLE else (None, None)
        for _ in range(n):
            i = len(samples)
            cost = 10 if screen == Screen.BATTLE else None
            reading = Reading(screen, cost=cost, start_button=button, pre_battle_code=code, pre_battle_name=name)
            samples.append(Scanned(i * 6, i * 0.2, reading))
    return samples


def test_raid_button_before_the_battle_means_raid():
    samples = screens(
        (Screen.PRE_BATTLE, "开始行动", 3),
        (Screen.PRE_BATTLE, "开始突袭", 2),  # 切到了突袭
        (Screen.FORMATION, None, 5),
        (Screen.TRANSITION, None, 3),
        (Screen.BATTLE, None, 10),
    )
    assert judge_difficulty(samples, samples[13], EX4) == (Difficulty.RAID, DifficultyBasis.RAID_BUTTON, samples[4])


def test_normal_pre_battle_screen_means_normal():
    samples = screens(
        (Screen.PRE_BATTLE, "开始突袭", 2),
        (Screen.PRE_BATTLE, "开始行动", 2),  # 又切回了普通
        (Screen.TRANSITION, None, 3),
        (Screen.BATTLE, None, 10),
    )
    assert judge_difficulty(samples, samples[7], EX4) == (
        Difficulty.NORMAL,
        DifficultyBasis.NORMAL_PRE_BATTLE,
        samples[3],
    )


def test_without_pre_battle_screen_difficulty_is_normal():
    samples = screens((Screen.FORMATION, None, 5), (Screen.TRANSITION, None, 3), (Screen.BATTLE, None, 10))
    assert judge_difficulty(samples, samples[8], EX4) == (Difficulty.NORMAL, DifficultyBasis.NO_PRE_BATTLE, None)


def test_raid_button_before_an_earlier_battle_does_not_count():
    samples = screens(
        (Screen.PRE_BATTLE, "开始突袭", 2),
        (Screen.BATTLE, None, 10),
        (Screen.SETTLEMENT, None, 3),
        (Screen.TRANSITION, None, 3),
        (Screen.BATTLE, None, 10),
    )
    assert judge_difficulty(samples, samples[18], EX4) == (Difficulty.NORMAL, DifficultyBasis.NO_PRE_BATTLE, None)
    assert judge_difficulty(samples, samples[2], EX4)[0] == Difficulty.RAID


@pytest.mark.parametrize(
    "header",
    [
        ("容PERATIONDS-EX-3", "红纽扣"),  # 别的关卡
        ("OPERATIONDS-EX-4", "强烈的抱怨"),  # 代号一样、名字不一样（另一个活动的同号关卡）
        ("OPERATIONDS-EX-41", "硬纸箱"),  # 代号只是开头一样
        (None, None),  # 读不出
        ("OFEFISTICAI-EX-4", "硬纸箱"),  # 代号读坏了
    ],
    ids=["other-stage", "same-code-other-name", "longer-code", "unreadable", "garbled-code"],
)
def test_pre_battle_screen_of_another_or_unknown_stage_does_not_count(header):
    samples = screens(
        (Screen.PRE_BATTLE, "开始突袭", 3, header),
        (Screen.FORMATION, None, 5),
        (Screen.BATTLE, None, 10),
    )
    assert judge_difficulty(samples, samples[8], EX4) == (Difficulty.NORMAL, DifficultyBasis.NO_PRE_BATTLE, None)


def test_only_pre_battle_frames_of_this_stage_decide():
    samples = screens(
        (Screen.PRE_BATTLE, "开始行动", 2),  # 本关，普通
        (Screen.PRE_BATTLE, "开始突袭", 2, ("容PATIONDS-EX-3", "红纽扣")),  # 之后翻到别的关卡的突袭详情
        (Screen.PRE_BATTLE, "开始突袭", 1, (None, None)),  # 读不出是哪一关
        (Screen.FORMATION, None, 5),
        (Screen.BATTLE, None, 10),
    )
    assert judge_difficulty(samples, samples[10], EX4) == (
        Difficulty.NORMAL,
        DifficultyBasis.NORMAL_PRE_BATTLE,
        samples[1],
    )


@pytest.mark.parametrize("chosen", list(Difficulty))
def test_chosen_difficulty_overrides_the_screen(chosen):
    samples = screens((Screen.PRE_BATTLE, "开始突袭", 2), (Screen.BATTLE, None, 10))
    assert judge_difficulty(samples, samples[2], EX4, chosen) == (chosen, DifficultyBasis.ARGUMENT, None)


def test_stage_evidence_frame_shows_the_winning_code():
    samples = opening(
        (Screen.TRANSITION, "DS-EX-6", 2),  # 开场标题的头两帧误读成另一关
        (Screen.TRANSITION, "DS-EX-4", 8),
        (Screen.BATTLE, None, 5),
    )
    guess = guess_stage(samples, samples[10], FakeStages())
    assert guess.stage[0].value == "act56side_ex04"
    assert guess.title.reading.title == "DS-EX-4"


def test_fade_frame_between_title_and_battle_keeps_the_opening_title():
    samples = opening(
        (Screen.FORMATION, None, 3),
        (Screen.TRANSITION, "DS-EX-4", 8),
        (Screen.OTHER, None, 1),  # 标题淡出、HUD 还没出现的明亮过渡帧
        (Screen.BATTLE, None, 10),
    )
    guess = guess_stage(samples, samples[12], FakeStages())
    assert guess.stage[0].value == "act56side_ex04"
    assert guess.title.reading.title == "DS-EX-4"


def test_selection_title_without_recognized_formation_screen_is_ignored():
    samples = opening(
        (Screen.TRANSITION, "DS-EX-6", 40),  # 选关画面上读到了另一关的代号
        (Screen.OTHER, None, 5),  # 编队界面没被识别出来
        (Screen.TRANSITION, "DS-EX-4", 4),
        (Screen.BATTLE, None, 10),
    )
    guess = guess_stage(samples, samples[49], FakeStages())
    assert [c.value for c in guess.stage] == ["act56side_ex04"]
    assert guess.title.reading.title == "DS-EX-4"


def test_unread_opening_title_does_not_fall_back_to_selection_screen():
    samples = opening(
        (Screen.TRANSITION, "DS-EX-6", 10),
        (Screen.OTHER, None, 10),  # 开场标题一帧都没读出来
        (Screen.BATTLE, None, 10),
    )
    with pytest.raises(UnsupportedVideo):
        guess_stage(samples, samples[20], FakeStages())


def test_untitled_first_battle_frame_does_not_join_separate_title_runs():
    samples = opening(
        (Screen.TRANSITION, "DS-EX-6", 5),  # 0.0–0.8 秒，误读
        (Screen.OTHER, None, 4),
        (Screen.BATTLE, None, 2),  # 第一个战斗帧在 1.8 秒，没读到标题
        (Screen.BATTLE, "DS-EX-4", 5),  # 2.2 秒起，与上一段相隔 1.4 秒
        (Screen.BATTLE, None, 5),
    )
    guess = guess_stage(samples, samples[9], FakeStages())
    assert [c.value for c in guess.stage] == ["act56side_ex04"]
    assert guess.title.index == samples[11].index


def test_title_on_frames_without_readable_hud_after_start_still_counts():
    samples = opening(
        (Screen.TRANSITION, "DS-EX-6", 5),  # 开场标题末尾误读
        (Screen.BATTLE, None, 1),  # 第一个战斗帧
        (Screen.TRANSITION, "DS-EX-4", 5),  # HUD 一时读不出，标题还在
        (Screen.BATTLE, "DS-EX-4", 3),
        (Screen.BATTLE, None, 5),
    )
    guess = guess_stage(samples, samples[5], FakeStages())
    assert guess.stage[0].value == "act56side_ex04"
    assert guess.title.reading.title == "DS-EX-4"


def test_title_gap_of_exactly_the_limit_stays_in_one_run():
    def at(index, screen, title):  # 30 fps 视频的帧号和时间（Video.time 取到毫秒）
        cost = 10 if screen == Screen.BATTLE else None
        return Scanned(index, round(index / 30, 3), Reading(screen, cost=cost, title=title))

    samples = [at(i, Screen.TRANSITION, "DS-EX-4") for i in (90, 96, 102)]  # 3.0–3.4 秒
    samples += [at(i, Screen.OTHER, None) for i in (108, 114, 120)]
    samples += [at(126, Screen.BATTLE, None), at(132, Screen.BATTLE, "DS-EX-6"), at(138, Screen.BATTLE, None)]
    guess = guess_stage(samples, samples[6], FakeStages())  # 4.4 秒的误读与 3.4 秒恰好相隔 1 秒
    assert guess.stage[0].value == "act56side_ex04"
    assert guess.title.reading.title == "DS-EX-4"


def test_later_battle_without_formation_footage_does_not_reuse_an_earlier_battles_formation():
    samples = opening(
        (Screen.FORMATION, None, 5),  # 第一个对局的编队界面
        (Screen.TRANSITION, "DS-EX-4", 5),
        (Screen.BATTLE, None, 20),
        (Screen.SETTLEMENT, None, 5),
        (Screen.TRANSITION, "DS-EX-4", 5),  # 第二个对局没拍到编队界面
        (Screen.BATTLE, None, 20),
    )
    assert last_formation(samples, samples[40]) == []
    assert last_formation(samples, samples[10]) == samples[:5]


def titled(code: str, name: str | None, n: int = 5) -> list[Scanned]:
    """开场标题 n 帧（读到的关卡代号和关卡名），接着是战斗画面。"""
    samples = [Scanned(i * 6, i * 0.2, Reading(Screen.TRANSITION, title=code, stage_name=name)) for i in range(n)]
    return samples + [Scanned((n + i) * 6, (n + i) * 0.2, Reading(Screen.BATTLE, cost=10)) for i in range(5)]


def test_stage_name_picks_among_stages_sharing_a_code():
    samples = titled("DS-2", "藏宝屋")
    guess = guess_stage(samples, samples[5], FakeStages())
    assert [(c.value, c.confidence) for c in guess.stage] == [("act56side_02", 1.0)]


def test_code_with_background_clutter_is_found_through_the_stage_name():
    samples = titled("A-DS-3AX", "一兔子洞")
    guess = guess_stage(samples, samples[5], FakeStages())
    assert [c.value for c in guess.stage] == ["act56side_03"]


def test_unmatched_stage_name_falls_back_to_the_code():
    samples = titled("DS-2", "一怕向忆")
    guess = guess_stage(samples, samples[5], FakeStages())
    assert {c.value for c in guess.stage} == {"act1dp_s02", "act56side_02"}
    assert guess.stage[0].confidence == 0.5
    # 代号对不上、只凭包含在读数里的代号不算找到。
    with pytest.raises(AnalysisError):
        guess_stage(titled("A-DS-3AX", None), titled("A-DS-3AX", None)[5], FakeStages())


def test_extra_character_forming_another_code_loses_to_the_stage_name():
    samples = titled("1-11", "孤岛")  # 1-1 孤岛，代号多读出一个 1
    assert [c.value for c in guess_stage(samples, samples[5], FakeStages()).stage] == ["main_01-01"]
    samples = titled("1-11", "遗忘")
    assert [c.value for c in guess_stage(samples, samples[5], FakeStages()).stage] == ["main_01-11"]


def test_full_stage_name_beats_a_name_contained_in_it():
    samples = titled("ISW-NO", "饥渴祭坛")
    assert [c.value for c in guess_stage(samples, samples[5], FakeStages()).stage] == ["act1_isw_b"]
    samples = titled("ISW-NO", "饥渴")
    assert [c.value for c in guess_stage(samples, samples[5], FakeStages()).stage] == ["act1_isw_a"]


@pytest.mark.parametrize(
    ("name", "stage"),
    [("玩家", "mem_whitw2_1"), (" 玩家之间", "mem_texas_1"), ("一玩家之间：", "mem_texas_1")],
    ids=["exact", "exact-with-space", "longest-with-clutter"],
)
def test_paradox_simulation_stage_is_found_by_its_name(name, stage):
    samples = titled(PARADOX_TITLE, name)
    guess = guess_stage(samples, samples[5], FakeStages())
    assert [(c.value, c.confidence) for c in guess.stage] == [(stage, 1.0)]


@pytest.mark.parametrize("name", ["玩家之", "一玩家："], ids=["truncated", "clutter"])
def test_paradox_name_that_may_be_cut_short_is_not_guessed(name):
    # 读到的名字里只有“玩家”，可能是“玩家之间”读残了：两关都是候选，把握各半，列为待确认项
    samples = titled(PARADOX_TITLE, name)
    guess = guess_stage(samples, samples[5], FakeStages())
    assert [(c.value, c.confidence) for c in guess.stage] == [("mem_whitw2_1", 0.5), ("mem_texas_1", 0.5)]


@pytest.mark.parametrize("name", [None, "荒芜"], ids=["unread", "unknown"])
def test_paradox_simulation_without_a_known_stage_name_is_an_error(name):
    samples = titled(PARADOX_TITLE, name)
    with pytest.raises(AnalysisError, match="悖论模拟"):
        guess_stage(samples, samples[5], FakeStages())
