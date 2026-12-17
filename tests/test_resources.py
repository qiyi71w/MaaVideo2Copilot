import json

import pytest
from fake_upstream import gamedata_files, icon_png, maa_files, onnx_bytes

from maavideo2copilot.cli import main
from maavideo2copilot.resources import GAMEDATA, MAA, ResourceCache, ResourceError, open_resources
from maavideo2copilot.resources import upstream as up
from maavideo2copilot.resources.data import SP_BOOST, gives_token, reactivates, skill_duration, skill_recharge


def cache_files(sha: str, upstream: up.Upstream = MAA):
    return ResourceCache().file_path(upstream, sha, "")


def read_everything(res) -> dict:
    """调用每一种资源查询，返回可比较的结果。"""
    raid = next(s for s in res.find_stages("DS-EX-4") if s.stage_id == "act56side_ex04#f#")
    stage = res.stage_map(raid)
    texas = res.operators("德克萨斯")[0]
    ocr = res.ocr_models()
    return {
        "stage_ids": sorted(s.stage_id for s in res.find_stages("DS-EX-4")),
        "stage": (stage.info.stage_id, stage.width, stage.height, len(stage.tiles), stage.view),
        "texas": texas,
        "range": res.attack_range(texas.range_ids[0]),
        "skills": [s.name for s in res.skills(texas.char_id)],
        "amiya2_skills": [s.name for s in res.skills("char_1001_amiya2")],
        "names": res.operator_names(),
        "amiya2_levels": res.max_levels("char_1001_amiya2"),
        "detector": res.detector_model().read_bytes(),
        "ocr": (ocr.det.read_bytes(), ocr.rec.read_bytes(), ocr.keys.read_text("utf-8")),
        "elite_icons": [p.read_bytes() for p in res.elite_icons()],
        "protocol": res.copilot_protocol(),
    }


def test_status_on_empty_cache_is_unpinned_and_offline(fake, capsys):
    assert main(["resources", "status"]) == 0
    out = capsys.readouterr().out
    assert "MAA（MaaAssistantArknights/MaaAssistantArknights）：尚未固定" in out
    assert "游戏数据（Kengxxiao/ArknightsGameData）：尚未固定" in out
    assert fake.requests == []


def test_first_use_pins_latest_commits_and_records_them(fake, capsys):
    maa_v1, gd_v1 = fake.publish_both("v1")

    res = open_resources()
    assert res.versions == {"maa": maa_v1, "gamedata": gd_v1}
    result = read_everything(res)
    assert result["stage_ids"] == ["act56side_ex04", "act56side_ex04#f#"]
    assert result["stage"][1:4] == (3, 2, 2)
    assert result["texas"].position == "MELEE"
    assert result["texas"].range_ids == ("1-1", "1-1", "1-1")
    assert result["range"] == ((0, 0), (1, 0))
    assert result["skills"] == ["冲锋号令·γ型", "剑雨 v1"]
    assert result["amiya2_skills"] == ["影霄"]
    assert result["names"].count("阿米娅") == 1 and "德克萨斯" in result["names"]
    assert result["amiya2_levels"] == (50, 70, 80)
    assert result["elite_icons"] == [icon_png(f"v1 {e}") for e in range(3)]
    assert "v1" in result["protocol"]

    # 上游前进后，已固定的版本不变。
    fake.publish_both("v2")
    assert open_resources().versions == {"maa": maa_v1, "gamedata": gd_v1}

    assert main(["resources", "status"]) == 0
    out = capsys.readouterr().out
    assert f"MAA（MaaAssistantArknights/MaaAssistantArknights）：{maa_v1}" in out
    assert f"游戏数据（Kengxxiao/ArknightsGameData）：{gd_v1}" in out
    assert "更新时下载的文件：7/7 已缓存" in out
    assert "更新时下载的文件：3/3 已缓存" in out
    assert "用到时下载的文件：已缓存 5 个" in out  # 一张关卡地图、协议文档和三张精英化图标


def test_missing_file_is_downloaded_again_at_pinned_version(fake, capsys):
    maa_v1, _ = fake.publish_both("v1")
    assert main(["resources", "update"]) == 0
    maa_v2, _ = fake.publish_both("v2")

    (cache_files(maa_v1) / up.BATTLE_DATA).unlink()
    assert main(["resources", "status"]) == 0
    assert f"更新时下载的文件：6/7 已缓存，缺少 {up.BATTLE_DATA}" in capsys.readouterr().out

    fake.requests.clear()
    res = open_resources()
    assert res.operators("德克萨斯")[0].position == "MELEE"
    assert "v1" in res.copilot_protocol()
    assert all(maa_v1 in path for path in fake.requests)
    assert (cache_files(maa_v1) / up.BATTLE_DATA).is_file()
    assert not cache_files(maa_v2).exists()


def test_role_icons_come_from_the_pinned_maa_commit(fake):
    fake.publish_both("v1")
    icons = open_resources().role_icons()
    assert {role: path.read_bytes() for role, path in icons.items()} == {
        role: icon_png(f"v1 {role}") for role in up.ROLE_ICONS
    }


def test_cached_resources_work_when_upstream_unreachable(fake, capsys):
    fake.publish_both("v1")
    online = read_everything(open_resources())
    fake.stop()

    assert read_everything(open_resources()) == online
    assert main(["resources", "status"]) == 0
    assert "更新时下载的文件：7/7 已缓存" in capsys.readouterr().out


def test_unreachable_upstream_reports_error_when_file_missing(fake, capsys):
    maa_v1, _ = fake.publish_both("v1")
    assert main(["resources", "update"]) == 0
    fake.stop()

    with pytest.raises(ResourceError, match="无法访问"):
        open_resources().copilot_protocol()
    assert main(["resources", "update"]) == 1
    assert "无法访问" in capsys.readouterr().out
    assert open_resources().maa_sha == maa_v1


def _corrupt_skill_table(gd: dict[str, bytes]) -> None:
    gd[up.SKILL_TABLE] = gd[up.SKILL_TABLE][:-20]


def _drop_skill_table(gd: dict[str, bytes]) -> None:
    del gd[up.SKILL_TABLE]


@pytest.mark.parametrize(
    ("break_maa", "break_gamedata", "message"),
    [
        (lambda maa: maa.update({up.OCR_REC_MODEL: onnx_bytes("x")[:-10]}), None, "文件被截断"),
        (lambda maa: maa.update({up.STAGE_INDEX: b"<html>rate limited</html>"}), None, "校验失败"),
        (None, _corrupt_skill_table, "校验失败"),
        (None, _drop_skill_table, "HTTP 404"),
    ],
    ids=["truncated-onnx", "html-instead-of-json", "truncated-json", "missing-file"],
)
def test_failed_update_keeps_old_version_usable(fake, capsys, break_maa, break_gamedata, message):
    maa_v1, gd_v1 = fake.publish_both("v1")
    assert main(["resources", "update"]) == 0
    before = read_everything(open_resources())
    manifest_path = ResourceCache().root / "manifest.json"
    manifest_before = manifest_path.read_bytes()

    maa_v2, gd_v2 = maa_files("v2"), gamedata_files("v2")
    if break_maa:
        break_maa(maa_v2)
    if break_gamedata:
        break_gamedata(gd_v2)
    fake.publish(MAA, maa_v2)
    fake.publish(GAMEDATA, gd_v2)
    capsys.readouterr()

    assert main(["resources", "update"]) == 1
    out = capsys.readouterr().out
    assert message in out
    assert "固定的版本保持不变" in out
    assert manifest_path.read_bytes() == manifest_before

    fake.stop()
    res = open_resources()
    assert res.versions == {"maa": maa_v1, "gamedata": gd_v1}
    assert read_everything(res) == before


def test_update_to_specified_commit_and_fetch_by_sha(fake, capsys):
    maa_v1, gd_v1 = fake.publish_both("v1")
    gd_release = fake.publish(GAMEDATA, gamedata_files("release"), ref="release")
    maa_v2, gd_v2 = fake.publish_both("v2")

    assert main(["resources", "update", "--maa", maa_v1]) == 0
    out = capsys.readouterr().out
    assert maa_v1 in out and gd_v2 in out
    assert open_resources().versions == {"maa": maa_v1, "gamedata": gd_v2}

    assert main(["resources", "update", "--gamedata", "release"]) == 0
    manifest = json.loads((ResourceCache().root / "manifest.json").read_text("utf-8"))
    assert manifest["upstreams"]["maa"]["sha"] == maa_v2
    assert manifest["upstreams"]["gamedata"]["sha"] == gd_release

    # 按草稿记录的 SHA 取资源，与当前固定的版本无关。
    res = open_resources(maa_sha=maa_v1, gamedata_sha=gd_v1)
    assert "v1" in res.copilot_protocol()
    assert res.skills("char_102_texas")[1].name == "剑雨 v1"
    assert open_resources().versions == {"maa": maa_v2, "gamedata": gd_release}

    with pytest.raises(ResourceError, match="不是完整的提交 SHA"):
        open_resources(maa_sha=maa_v1[:12])


def test_update_to_unknown_commit_fails_and_keeps_pin(fake, capsys):
    maa_v1, gd_v1 = fake.publish_both("v1")
    assert main(["resources", "update"]) == 0

    assert main(["resources", "update", "--maa", "0" * 40]) == 1
    assert "HTTP 404" in capsys.readouterr().out
    assert open_resources().versions == {"maa": maa_v1, "gamedata": gd_v1}


def test_plain_http_upstream_is_rejected(fake, monkeypatch, capsys):
    monkeypatch.setenv("MV2C_GITHUB_RAW", "http://mirror.example.com")
    assert main(["resources", "update"]) == 1
    assert "必须使用 HTTPS" in capsys.readouterr().out


@pytest.mark.parametrize("framing", ["content-length", "chunked"])
def test_connection_dropped_mid_download_keeps_old_version(fake, capsys, framing):
    maa_v1, gd_v1 = fake.publish_both("v1")
    assert main(["resources", "update"]) == 0
    manifest_path = ResourceCache().root / "manifest.json"
    manifest_before = manifest_path.read_bytes()

    # 断在字典中间：收到的前半段仍是 100 多行合法文本。
    keys = maa_files("v2")[up.OCR_KEYS]
    fake.cut_off[up.OCR_KEYS] = (len(keys) - 40, framing)
    fake.publish_both("v2")
    capsys.readouterr()

    assert main(["resources", "update"]) == 1
    out = capsys.readouterr().out
    assert "下载中断" in out
    assert "固定的版本保持不变" in out
    assert manifest_path.read_bytes() == manifest_before
    assert open_resources().versions == {"maa": maa_v1, "gamedata": gd_v1}


def test_redirect_to_plain_http_is_rejected(fake, capsys):
    fake.publish_both("v1")
    fake.redirects[up.BATTLE_DATA] = "http://mirror.invalid/battle_data.json"

    assert main(["resources", "update"]) == 1
    assert "必须使用 HTTPS" in capsys.readouterr().out
    assert not (ResourceCache().root / "manifest.json").exists()


def level(duration, sp_type="INCREASE_WITH_TIME", sp_cost=30, description=""):
    return {"duration": duration, "spData": {"spType": sp_type, "spCost": sp_cost}, "description": description}


def test_skill_mechanics_are_ranges_over_the_unknown_skill_level():
    levels = [level(20, sp_cost=40), level(25, sp_cost=35)]
    assert skill_duration(levels) == (20.0, 25.0)
    # 技力回满最快按外部回复的倍数算，最慢按自然回复
    assert skill_recharge(levels) == (35 / SP_BOOST, 40.0)
    # 瞬发（持续时间 0）、靠攻击回复技力：说不准
    assert skill_duration([level(0)]) is None
    assert skill_recharge([level(20, sp_type="INCREASE_WHEN_ATTACK")]) is None


def test_overload_and_stand_in_operators_reactivate_by_themselves():
    assert reactivates([level(20, description="技能期间技力回满后进入<@ba.vup>过载</>状态")], "")
    assert reactivates([level(20)], "受到致命伤时不撤退，而是切换为另一种状态")
    assert not reactivates([level(20, description="攻击力+100%")], "")


def test_skill_that_gives_summon_cards_right_away_is_told_from_later_or_other_gains():
    pieces = ["棋子"]
    assert gives_token([level(-1, description="停止攻击；立即获得{cnt}枚<@ba.kw>棋子</>\\n装有20发弹药")], pieces)
    assert gives_token([level(30, description="立刻获得战术锚点，攻击力+{atk:0%}")], ["战术锚点"])
    # 技能结束时才获得、只给费用、召唤物只是变得可以部署、或者干员没有召唤物：不算
    assert not gives_token([level(30, description="攻击力+{atk:0%}，技能结束后获得一枚棋子")], pieces)
    assert not gives_token([level(30, description="立即获得{cost}点部署费用\\n技能期间棋子变为可部署")], pieces)
    assert not gives_token([level(30, description="立即获得{cnt}枚棋子")], [])
