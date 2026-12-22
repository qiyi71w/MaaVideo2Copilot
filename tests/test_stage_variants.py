"""同一关卡代号对应几关：第十章起的主线一个代号对应剧情、标准、磨难三关（easy_、main_、tough_），游戏数据里没有
剧情关的单关文件；结算画面左上角的关卡标志是红色时是磨难关。用本地假上游和合成读数序列走完整的 analyze 路径，再定稿。"""

import json

import cv2
import numpy as np
import pytest
from fake_upstream import LEVEL_FILE, NORMAL_STAGE_FILE, RAID_STAGE_FILE, gamedata_files, maa_files
from test_screen_reader import RED, emblem
from test_summon_flow import AnalyzedReader, AnalyzedVideo, fake_models, rejected

from maavideo2copilot.analyze import pipeline
from maavideo2copilot.analyze.screen import Card, Reading, Screen
from maavideo2copilot.draft.format import FIELD
from maavideo2copilot.observation import Difficulty, Source
from maavideo2copilot.resources import GAMEDATA, MAA, CostOptions, open_resources
from maavideo2copilot.resources import upstream as up

CODE, NAME = "12-15", "千疮百孔"
VARIANTS = ("easy_12-13", "main_12-13", "tough_12-13")
OTHER = ("main_12-14", "12-16", "伤痕")  # 另一个代号的关卡


def build(fake, stages, missing=(), other_map=(), template=None, runes=(), life=None):
    """stages：(关卡 id, 代号, 关卡名)。missing 里的关卡在游戏数据里没有单关文件；other_map 里的关卡地图和别的不同。
    template 是关卡标志模板，默认是随机花纹（合成画面上找不到它）。突袭关（id 以 #f# 结尾）和普通关共用单关文件；
    runes 写进单关文件，life 写成单关文件的 maxLifePoint。"""
    maa = maa_files("v1")
    index = json.loads(maa[up.STAGE_INDEX])
    gamedata = gamedata_files("v1")
    level = json.loads(gamedata[LEVEL_FILE])
    level["runes"] = list(runes)
    if life is not None:
        level["options"]["maxLifePoint"] = life
    for stage_id, code, name in stages:
        level_id = f"obt/main/level_{stage_id.removesuffix('#f#')}"
        filename = f"{stage_id}-{level_id.replace('/', '-')}.json"
        index[stage_id] = {
            "stageId": stage_id,
            "levelId": level_id,
            "code": code,
            "name": name,
            "width": 3,
            "height": 2,
            "filename": filename,
        }
        maa[up.TILE_DIR + filename] = maa[
            up.TILE_DIR + (RAID_STAGE_FILE if stage_id in other_map else NORMAL_STAGE_FILE)
        ]
        if stage_id not in missing:
            gamedata[up.LEVEL_DIR + level_id + ".json"] = json.dumps(level, ensure_ascii=False).encode()
    maa[up.STAGE_INDEX] = json.dumps(index, ensure_ascii=False).encode()
    if template is None:
        template = np.random.default_rng(0).integers(0, 256, (48, 54, 3), dtype=np.uint8)
    maa[up.TOUGH_EMBLEM] = cv2.imencode(".png", template)[1].tobytes()
    return open_resources(fake.publish(MAA, maa), fake.publish(GAMEDATA, gamedata))


@pytest.fixture
def res(fake):
    """同一代号的三关，地图相同；游戏数据只有标准关和磨难关的单关文件。"""
    return build(fake, [(s, CODE, NAME) for s in VARIANTS], missing={"easy_12-13"})


class VariantReader(AnalyzedReader):
    """开场标题（帧 0–19）每一帧读到 title_at(帧号) 给出的 (代号, 关卡名)；dark 里的帧是黑场；settle 起是结算画面，
    左上角读到 settled_code。战斗画面同 AnalyzedReader：拖一个障碍物（标准关和磨难关的待部署区里都有）。"""

    def __init__(self, title_at=lambda i: (CODE, NAME), settle=120, dark=range(0), settled_code=CODE):
        super().__init__(Card("drone", 5, 2, False))
        self.title_at, self.settle, self.dark, self.settled_code = title_at, settle, dark, settled_code

    def read(self, img, want_title=False):
        i = self.index(img)
        if i < 20:
            code, name = self.title_at(i) if want_title else (None, None)
            return Reading(Screen.TRANSITION, title=code, stage_name=name)
        if i in self.dark:
            return Reading(Screen.TRANSITION)
        if i >= self.settle:
            return Reading(Screen.SETTLEMENT)
        return super().read(img, want_title)

    def settlement_code(self, img):
        return f"OPERATION{self.settled_code}" if self.index(img) >= self.settle else None


def analyze(res, tmp_path, monkeypatch, emblem_at=None, reader=None, video=None, difficulty=None):
    """emblem_at：结算画面上的关卡标志（见 screen.ToughEmblem）每一帧的读数；None 时用真的模板比对。difficulty 同
    --difficulty。"""
    fake_models(res, monkeypatch, reader or VariantReader())
    if emblem_at is not None:
        monkeypatch.setattr(pipeline, "ToughEmblem", lambda path: lambda frame: emblem_at(AnalyzedReader.index(frame)))
    tmp_path.mkdir(exist_ok=True)
    return pipeline.analyze(video or AnalyzedVideo(), tmp_path, Source("variants.mp4"), res, difficulty=difficulty)


def stage_item(draft):
    return [p for p in draft["pending"] if p["pointer"] == "/stage_name"]


def test_variants_without_evidence_are_listed_with_the_standard_stage_first(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch)
    assert [a["name"] for a in draft["copilot"]["actions"] if a["type"] == "Deploy"] == ["障碍物"]
    # 结算画面上没看到关卡标志：分不开，三关都是候选，按标准、磨难、剧情排，预填标准关
    assert draft["copilot"]["stage_name"] == "main_12-13"
    (item,) = stage_item(draft)
    assert item["kind"] == FIELD
    assert [c["value"] for c in item["candidates"]] == ["main_12-13", "tough_12-13", "easy_12-13"]
    assert "格子按 main_12-13 的地图换算；各候选的地图相同" in item["reason"]


def test_stage_without_a_level_file_is_listed_for_confirmation_with_the_map_used(fake, tmp_path, monkeypatch):
    # 9 帧读成 12-16（游戏数据里没有它的单关文件，地图也不同），1 帧读成 12-15：分析不退出，格子按 12-15 的地图
    # 换算；草稿写的关卡和格子换算用的不是同一关，把握再高也要确认
    res = build(fake, [OTHER, ("main_12-13", CODE, NAME)], missing={"main_12-14"}, other_map={"main_12-14"})
    reader = VariantReader(lambda i: (CODE, NAME) if i == 18 else OTHER[1:])
    draft = analyze(res, tmp_path, monkeypatch, reader=reader)
    (item,) = stage_item(draft)
    assert [c["value"] for c in item["candidates"]] == ["main_12-14", "main_12-13"]
    assert "草稿写的 main_12-14 不是格子换算用的关卡" in item["reason"]
    assert (
        "格子按 main_12-13 的地图换算（游戏数据里没有 main_12-14 的单关文件）；main_12-14 的地图不同" in item["reason"]
    )


def test_red_settlement_emblem_picks_the_adverse_variant(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch, emblem_at=lambda index: True)
    assert draft["copilot"]["stage_name"] == "tough_12-13"
    assert not stage_item(draft)


def test_settlement_emblem_of_another_colour_leaves_standard_and_story_to_confirm(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch, emblem_at=lambda index: False)
    (item,) = stage_item(draft)
    assert [(c["value"], c["confidence"]) for c in item["candidates"]] == [("main_12-13", 0.5), ("easy_12-13", 0.5)]
    assert any("不是磨难关卡" in e["note"] for e in item["evidence"])


def test_settlement_emblem_read_both_ways_is_no_evidence(res, tmp_path, monkeypatch):
    # 结算画面淡入时标志还没变红
    draft = analyze(res, tmp_path, monkeypatch, emblem_at=lambda index: index >= 124)
    (item,) = stage_item(draft)
    assert {c["value"] for c in item["candidates"]} == set(VARIANTS)


class LongVideo(AnalyzedVideo):
    frame_count = 160


@pytest.mark.parametrize("settled_code", ["12-17", "12-151", None], ids=["other-code", "longer-code", "unread"])
def test_settlement_of_another_stage_cut_in_after_a_dark_gap_is_no_evidence(res, tmp_path, monkeypatch, settled_code):
    # 这个对局没拍到结算画面，2 秒黑场之后直接剪进来别的对局的结算画面（标志是红色）：左上角的代号不是本关，不作数
    reader = VariantReader(settle=140, dark=range(120, 140), settled_code=settled_code)
    draft = analyze(res, tmp_path, monkeypatch, emblem_at=lambda i: i >= 140, reader=reader, video=LongVideo())
    (item,) = stage_item(draft)
    assert {c["value"] for c in item["candidates"]} == set(VARIANTS)


class FadingEmblemVideo(AnalyzedVideo):
    """第 124 帧（结算画面）左上角是正在淡入、红色还不够亮的关卡标志，其余结算画面帧上没有标志。"""

    def frame(self, index):
        img = super().frame(index)
        if index == 124:
            img[64:112, 74:128] = (emblem(RED) * 0.4).astype(np.uint8)
        return img


def test_fading_red_emblem_does_not_drop_the_adverse_variant(fake, tmp_path, monkeypatch):
    res = build(fake, [(s, CODE, NAME) for s in VARIANTS], missing={"easy_12-13"}, template=emblem(RED))
    draft = analyze(res, tmp_path, monkeypatch, video=FadingEmblemVideo())
    (item,) = stage_item(draft)
    assert {c["value"] for c in item["candidates"]} == set(VARIANTS)


def test_variant_filter_is_not_applied_when_the_title_was_read_as_two_codes(fake, tmp_path, monkeypatch):
    # 开场标题一半读成 12-16（只有一关），一半读成 12-15（三关）：候选不是同一代号的几种模式，结算标志不能拿来筛
    res = build(fake, [OTHER, *((s, CODE, NAME) for s in VARIANTS)], missing={"easy_12-13"})
    reader = VariantReader(lambda i: OTHER[1:] if i < 10 else (CODE, NAME))
    draft = analyze(res, tmp_path, monkeypatch, emblem_at=lambda i: True, reader=reader)
    (item,) = stage_item(draft)
    assert {c["value"] for c in item["candidates"]} == {OTHER[0], *VARIANTS}


def test_story_variant_finalizes_without_its_stage_level_file(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch)
    for item in draft["pending"]:
        if item["pointer"] == "/stage_name":
            item["chosen"] = "easy_12-13"
        elif item["pointer"].endswith("/location"):
            item["chosen"] = [1, 1]
        else:
            item["chosen"] = item["candidates"][0]["value"]
    # 剧情关没有单关文件，核对不了待部署区的关卡装置：部署障碍物按问题报告并写明原因，定稿不报错退出
    (issue,) = rejected(draft)
    assert "障碍物" in issue and "游戏数据里没有关卡 easy_12-13 的单关文件，核对不了本关的关卡装置" in issue


# 没拍到开战前画面的一关（VariantReader 只有开场标题、战斗和结算画面）
SINGLE = ("x_01", "X-1", "试验场")
RAID = ("x_01#f#", "X-1", "试验场")


def single(fake, tmp_path, monkeypatch, stages, runes=()):
    res = build(fake, stages, runes=runes)
    reader = VariantReader(lambda i: SINGLE[1:], settled_code=SINGLE[1])
    return analyze(res, tmp_path, monkeypatch, reader=reader)


def test_unseen_difficulty_of_a_stage_without_a_raid_version_is_normal_and_not_asked(fake, tmp_path, monkeypatch):
    # 关卡总表里没有 x_01#f#：定稿不接受这一关选突袭，按数据约束直接写普通
    draft = single(fake, tmp_path, monkeypatch, [SINGLE])
    assert draft["copilot"]["stage_name"] == "x_01"
    assert not [p for p in draft["pending"] if p["pointer"] == "/difficulty"]
    assert draft["copilot"]["difficulty"] == 1
    assert draft["difficulty_basis"] == {"note": "没有拍到本关的开战前画面，本关没有突袭版本，按普通", "evidence": []}


def test_unseen_difficulty_of_a_stage_with_a_raid_version_is_asked(fake, tmp_path, monkeypatch):
    draft = single(fake, tmp_path, monkeypatch, [SINGLE, RAID])
    (item,) = [p for p in draft["pending"] if p["pointer"] == "/difficulty"]
    assert [c["value"] for c in item["candidates"]] == [1, 2]
    assert draft["copilot"]["difficulty"] == 1


def test_game_clock_uses_the_cost_options_of_the_first_difficulty_candidate(fake, tmp_path, monkeypatch):
    # 突袭下回费快一倍（只对突袭生效的 rune）。卡片费用让突袭排在前面时，游戏时钟按突袭的费用参数核对，不是两种难度
    # 合起来说不准的参数；跳剪的费用跳涨（jumpcut.weak_cuts 之前的 cost_steps）也用同一份参数
    recovery = {
        "key": "global_cost_recovery_mul",
        "difficultyMask": "FOUR_STAR",
        "blackboard": [{"key": "scale", "value": 2.0}],
    }
    seen = []
    real = pipeline.cost_steps

    def spy(costs, base, options, spans):
        seen.append(options)
        return real(costs, base, options, spans)

    monkeypatch.setattr(pipeline, "rank_difficulties", lambda cards: (Difficulty.RAID, Difficulty.NORMAL))
    monkeypatch.setattr(pipeline, "cost_steps", spy)
    draft = single(fake, tmp_path, monkeypatch, [SINGLE, RAID], runes=[recovery])
    assert draft["copilot"]["difficulty"] == 2
    assert seen and all(options == CostOptions(10, 99, 0.5) for options in seen)


# ---- 难度依据的先后：参数、目标生命、开战前画面、没有依据 ----

RAID_LIFE = {
    "key": "global_lifepoint",
    "difficultyMask": "FOUR_STAR",
    "blackboard": [{"key": "value", "value": 1.0, "valueStr": None}],
}
RAID_RECOVERY = {
    "key": "global_cost_recovery_mul",
    "difficultyMask": "FOUR_STAR",
    "blackboard": [{"key": "scale", "value": 2.0}],
}
LIFE_FRAMES = (35, 55, 60, 90, 100)  # 对局 2–12 秒：开始后 1.5、4、8 秒和 35%、70% 处


class LifeReader(VariantReader):
    """开场标题之前有几帧本关的开战前画面，按钮是 button（None 时没拍到）；lives 依次是 LIFE_FRAMES 各帧的目标生命。"""

    def __init__(self, button, lives):
        super().__init__(lambda i: SINGLE[1:], settled_code=SINGLE[1])
        self.button, self.lives = button, dict(zip(LIFE_FRAMES, lives, strict=True))

    def read(self, img, want_title=False):
        if self.button and self.index(img) < 6:
            return Reading(
                Screen.PRE_BATTLE, start_button=self.button, pre_battle_code=SINGLE[1], pre_battle_name=SINGLE[2]
            )
        return super().read(img, want_title)

    def life(self, img):
        return self.lives[self.index(img)]


@pytest.fixture
def played(fake, tmp_path, monkeypatch):
    """分析一关（普通目标生命 3、突袭 1，突袭回费快一倍），返回草稿、难度待确认项和核对游戏时钟用的回费间隔。"""

    def run(button, lives, *, runes=(RAID_LIFE, RAID_RECOVERY), chosen=None):
        res = build(fake, [SINGLE, RAID], runes=runes, life=3)
        intervals = set()
        real = pipeline.cost_steps

        def spy(costs, base, options, spans):
            intervals.add(options.interval)
            return real(costs, base, options, spans)

        monkeypatch.setattr(pipeline, "cost_steps", spy)
        draft = analyze(res, tmp_path / "out", monkeypatch, reader=LifeReader(button, lives), difficulty=chosen)
        return draft, [p for p in draft["pending"] if p["pointer"] == "/difficulty"], intervals

    return run


def images(items):
    return [e["image"] for e in items]


@pytest.mark.parametrize(
    ("button", "lives", "difficulty", "note", "shown"),
    [
        (None, (1, 1, 1, 1, 1), 2, "按目标生命判断", ["life-points.jpg"]),
        (None, (3, 3, None, 2, 2), 1, "按目标生命判断", ["life-points.jpg"]),
        ("开始突袭", (16, 1, 1, 1, 1), 2, "按目标生命判断", ["pre-battle.jpg", "life-points.jpg"]),
        (
            "开始行动",
            (1, 1, 1, 1, 1),
            2,
            "按目标生命判断：拍到的开战前画面是普通，对局里的目标生命是突袭，两者不一致，采用目标生命",
            ["pre-battle.jpg", "life-points.jpg"],
        ),
        ("开始突袭", (3, None, None, None, None), 2, "拍到了“开始突袭”的画面", ["pre-battle.jpg"]),
        ("开始行动", (1, None, None, 7, None), 1, "拍到了普通的开战前画面", ["pre-battle.jpg"]),
        ("开始行动", (3, 3, 3, 1, 1), 1, "拍到了普通的开战前画面", ["pre-battle.jpg"]),
        ("开始突袭", (3, 3, 3, 3, 1), 2, "拍到了“开始突袭”的画面", ["pre-battle.jpg"]),
    ],
    ids=[
        "raid-life",
        "normal-life-after-leaks",
        "agreeing-with-one-misread",
        "raid-life-over-normal-screen",
        "single-normal-read",
        "single-raid-read",
        "both-values-read",
        "other-value-read-once",
    ],
)
def test_life_decides_before_the_pre_battle_screen(played, button, lives, difficulty, note, shown):
    draft, pending, intervals = played(button, lives)
    assert not pending
    assert draft["copilot"]["difficulty"] == difficulty
    assert draft["difficulty_basis"]["note"] == note
    assert images(draft["difficulty_basis"]["evidence"]) == shown
    assert intervals == {0.5 if difficulty == 2 else 1.0}


def test_raid_button_against_normal_life_is_asked_and_analysed_as_raid(played):
    draft, (item,), intervals = played("开始突袭", (3, 3, 3, 3, 3))
    assert draft["copilot"]["difficulty"] == 2
    assert [c["value"] for c in item["candidates"]] == [2, 1]
    assert images(item["evidence"]) == ["pre-battle.jpg", "life-points.jpg"]
    assert images(draft["difficulty_basis"]["evidence"]) == ["pre-battle.jpg", "life-points.jpg"]
    assert intervals == {0.5}


def test_unusable_life_without_a_pre_battle_screen_is_asked(played):
    draft, (item,), _ = played(None, (3, 3, 1, 1, 1))
    assert "没有拍到本关的开战前画面" in item["reason"]
    assert draft["difficulty_basis"]["evidence"] == []


def test_life_that_is_the_same_in_both_difficulties_is_not_used(played):
    draft, pending, _ = played("开始突袭", (3, 3, 3, 3, 3), runes=(RAID_RECOVERY,))
    assert not pending
    assert draft["copilot"]["difficulty"] == 2
    assert draft["difficulty_basis"]["note"] == "拍到了“开始突袭”的画面"


@pytest.mark.parametrize(
    ("chosen", "interval"), [(Difficulty.NORMAL, 1.0), (Difficulty.RAID, 0.5), (Difficulty.BOTH, None)]
)
def test_chosen_difficulty_overrides_life_and_screen(played, chosen, interval):
    # 画面上两种依据互相矛盾，指定了难度就都不看
    draft, pending, intervals = played("开始突袭", (3, 3, 3, 3, 3), chosen=chosen)
    assert not pending
    assert draft["copilot"]["difficulty"] == chosen
    assert draft["difficulty_basis"] == {"note": "由参数 --difficulty 指定", "evidence": []}
    assert intervals == {interval}
