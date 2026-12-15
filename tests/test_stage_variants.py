"""同一关卡代号对应几关：第十章起的主线一个代号对应剧情、标准、磨难三关（easy_、main_、tough_），游戏数据里没有
剧情关的单关文件。用本地假上游和合成读数序列走完整的 analyze 路径，再定稿。"""

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest
from fake_upstream import LEVEL_FILE, NORMAL_STAGE_FILE, gamedata_files, maa_files
from test_summon_flow import AnalyzedReader, AnalyzedVideo, fake_models, rejected

from maavideo2copilot.analyze import pipeline
from maavideo2copilot.analyze.screen import Card
from maavideo2copilot.draft.format import FIELD
from maavideo2copilot.observation import Source
from maavideo2copilot.resources import GAMEDATA, MAA, open_resources
from maavideo2copilot.resources import upstream as up

CODE, NAME = "12-15", "千疮百孔"
VARIANTS = ("easy_12-13", "main_12-13", "tough_12-13")


@pytest.fixture
def res(fake):
    """MAA 关卡总表里有同一代号的三关，地图相同；游戏数据只有标准关和磨难关的单关文件。"""
    maa = maa_files("v1")
    stages = json.loads(maa[up.STAGE_INDEX])
    for stage_id in VARIANTS:
        level_id = f"obt/main/level_{stage_id}"
        filename = f"{stage_id}-{level_id.replace('/', '-')}.json"
        stages[stage_id] = {
            "stageId": stage_id,
            "levelId": level_id,
            "code": CODE,
            "name": NAME,
            "width": 3,
            "height": 2,
            "filename": filename,
        }
        maa[up.TILE_DIR + filename] = maa[up.TILE_DIR + NORMAL_STAGE_FILE]
    maa[up.STAGE_INDEX] = json.dumps(stages, ensure_ascii=False).encode()
    gamedata = gamedata_files("v1")
    for stage_id in VARIANTS[1:]:
        gamedata[up.LEVEL_DIR + f"obt/main/level_{stage_id}.json"] = gamedata[LEVEL_FILE]
    # 关卡标志模板：随机花纹，合成画面上找不到它
    pattern = np.random.default_rng(0).integers(0, 256, (48, 54, 3), dtype=np.uint8)
    maa[up.TOUGH_EMBLEM] = cv2.imencode(".png", pattern)[1].tobytes()
    return open_resources(fake.publish(MAA, maa), fake.publish(GAMEDATA, gamedata))


class VariantReader(AnalyzedReader):
    """开场标题读到 12-15 千疮百孔，其余同 AnalyzedReader：拖一个障碍物（标准关和磨难关的待部署区里都有）。"""

    def read(self, img, want_title=False):
        reading = super().read(img, want_title)
        return replace(reading, title=CODE, stage_name=NAME) if reading.title else reading


def analyze(res, tmp_path, monkeypatch, emblem=None):
    """emblem：结算画面上的关卡标志（见 screen.ToughEmblem）每一帧的读数；None 时用真的模板比对（合成画面上找不到标志）。"""
    fake_models(res, monkeypatch, VariantReader(Card("drone", 5, 2, False)))
    if emblem is not None:
        monkeypatch.setattr(pipeline, "ToughEmblem", lambda path: lambda frame: emblem(AnalyzedReader.index(frame)))
    tmp_path.mkdir(exist_ok=True)
    return pipeline.analyze(AnalyzedVideo(), tmp_path, Source("variants.mp4"), res)


def stage_item(draft):
    return [p for p in draft["pending"] if p["pointer"] == "/stage_name"]


def test_variant_without_a_stage_level_file_does_not_stop_the_analysis(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch)
    # 部署识别用的是第一个取得到单关文件的候选（标准关）的关卡装置
    assert [a["name"] for a in draft["copilot"]["actions"] if a["type"] == "Deploy"] == ["障碍物"]
    # 结算画面上没看到关卡标志：分不开，三关都是候选
    (item,) = stage_item(draft)
    assert item["kind"] == FIELD
    assert [c["value"] for c in item["candidates"]] == list(VARIANTS)
    assert "格子按 main_12-13 的地图换算（游戏数据里没有 easy_12-13 的单关文件）；各候选的地图相同" in item["reason"]


def test_red_settlement_emblem_picks_the_adverse_variant(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch, emblem=lambda index: True)
    assert draft["copilot"]["stage_name"] == "tough_12-13"
    assert not stage_item(draft)


def test_settlement_emblem_of_another_colour_leaves_story_and_standard_to_confirm(res, tmp_path, monkeypatch):
    draft = analyze(res, tmp_path, monkeypatch, emblem=lambda index: False)
    (item,) = stage_item(draft)
    assert [(c["value"], c["confidence"]) for c in item["candidates"]] == [("easy_12-13", 0.5), ("main_12-13", 0.5)]
    assert any("不是磨难关卡" in e["note"] for e in item["evidence"])


def test_settlement_emblem_read_both_ways_is_no_evidence(res, tmp_path, monkeypatch):
    # 结算画面淡入时标志还没变红
    draft = analyze(res, tmp_path, monkeypatch, emblem=lambda index: index >= 124)
    (item,) = stage_item(draft)
    assert [c["value"] for c in item["candidates"]] == list(VARIANTS)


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
