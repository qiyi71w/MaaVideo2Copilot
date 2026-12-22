"""mv2c evaluate 的比较和汇总：合成的草稿和人写作业，analyze 用写出合成草稿的替身。"""

import http.client
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fake_upstream import _phases, gamedata_files, maa_files, protocol_doc

from maavideo2copilot import cli
from maavideo2copilot.analyze.identity import Identifier, symmetric_operators
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText
from maavideo2copilot.draft import parse_protocol
from maavideo2copilot.evaluate import (
    Case,
    ManifestError,
    Sample,
    compare,
    evaluate,
    prepare,
    run_analyze,
    self_triggered_skills,
    summary_lines,
)
from maavideo2copilot.evaluate import manifest as manifest_module
from maavideo2copilot.evaluate import run as run_module
from maavideo2copilot.evaluate.compare import InvalidReference, check_reference, reference_deploys
from maavideo2copilot.evaluate.run import OutputConflict
from maavideo2copilot.observation import SkillTrigger
from maavideo2copilot.resources import GAMEDATA, MAA, open_resources
from maavideo2copilot.resources import upstream as up

PROTOCOL = parse_protocol(protocol_doc("v1"))
RESOURCES = {"maa": "1" * 40, "gamedata": "2" * 40}

# 部署写成 (干员, 格子, 朝向)。
A = ("塔露拉", [5, 3], "Up")
B = ("德克萨斯", [5, 5], "Right")
C = ("冻河", [4, 4], "Right")


def reference(*deploys: tuple, skills: dict[str, int] | None = None) -> dict[str, Any]:
    """人写作业：干员表按首次部署排列，几技能默认 1；用中文写动作类型和朝向，确认会换成英文名再比较。"""
    skills = skills or {}
    names = list(dict.fromkeys(d[0] for d in deploys))
    chinese = {"Up": "上", "Right": "右", "Down": "下", "Left": "左"}
    return {
        "stage_name": "act56side_ex04",
        "opers": [{"name": n, "skill": skills.get(n, 1), "skill_usage": 0} for n in names],
        "actions": [
            {"type": "SpeedUp"},
            *({"type": "部署", "name": n, "location": loc, "direction": chinese[d]} for n, loc, d in deploys),
            {"type": "摆完挂机"},
        ],
    }


class Draft:
    """合成的草稿。动作 0 是开局倍速，部署从动作 1 开始；干员表按首次部署排列，几技能默认 1。"""

    def __init__(self, *deploys: tuple, skills: dict[str, int] | None = None):
        skills = skills or {}
        names = list(dict.fromkeys(d[0] for d in deploys))
        actions = [{"type": "SpeedUp"}]
        actions += [{"type": "Deploy", "name": n, "location": loc, "direction": d} for n, loc, d in deploys]
        actions.append({"type": "SkillDaemon"})
        self.data: dict[str, Any] = {
            "format": 1,
            "copilot": {
                "stage_name": "act56side_ex04",
                "opers": [
                    {"name": n, "skill": skills.get(n, 1), "skill_usage": None, "generated": True} for n in names
                ],
                "actions": actions,
            },
            "pending": [],
            "resources": RESOURCES,
            "generated_opers": names,
        }

    def field(self, pointer: str, *values: Any) -> "Draft":
        """登记字段型待确认项，候选依次是 values。"""
        candidates = [{"value": v, "confidence": 0.5} for v in values]
        return self._add(pointer, "field", candidates)

    def deletable(self, deploy: int) -> "Draft":
        """第 deploy 次部署（从 0 数）带保留/删除候选。"""
        candidates = [{"value": "keep", "confidence": None}, {"value": "delete", "confidence": None}]
        return self._add(f"/actions/{deploy + 1}", "action", candidates)

    def review(self, action: int) -> "Draft":
        """核对型待确认项：草稿第 action 个动作之前可能剪掉了一段、漏了动作。"""
        candidates = [{"value": "none_missing", "confidence": None}, {"value": "inserted", "confidence": None}]
        self._add(f"/actions/{action}", "review", candidates)
        self.data["pending"][-1]["actions"] = []
        return self

    def delete_candidate(self, action: int) -> "Draft":
        """草稿第 action 个动作（原始下标）带保留/删除候选。"""
        candidates = [{"value": "keep", "confidence": None}, {"value": "delete", "confidence": None}]
        return self._add(f"/actions/{action}", "action", candidates)

    def _add(self, pointer: str, kind: str, candidates: list[dict[str, Any]]) -> "Draft":
        self.data["pending"].append(
            {
                "id": f"p{len(self.data['pending']) + 1}",
                "pointer": pointer,
                "kind": kind,
                "reason": "合成",
                "candidates": candidates,
                "evidence": [],
                "chosen": None,
            }
        )
        return self


def counts(result: dict[str, Any], field: str) -> dict[str, int]:
    return {k: v for k, v in result["fields"][field].items() if v}


def test_four_categories_per_field():
    draft = (
        Draft(A, B, skills={"塔露拉": 2, "德克萨斯": 1})
        .field("/actions/1/location", [5, 3], [4, 3])  # 待确认，候选里有正确值
        .field("/actions/2/direction", "Right", "Up")  # 待确认，候选里没有正确值（应为 Down）
        .field("/opers/1/skill", 1, 2)  # 德克萨斯的几技能：待确认，候选里有正确值 2
    )
    truth = reference(A, ("德克萨斯", [5, 5], "Down"), skills={"塔露拉": 3, "德克萨斯": 2})
    result = compare(draft.data, truth, PROTOCOL)
    assert result["compared"] is True
    assert counts(result, "operator") == {"correct": 2}
    assert counts(result, "location") == {"pending_hit": 1, "correct": 1}
    assert counts(result, "direction") == {"correct": 1, "pending_miss": 1}
    assert counts(result, "skill") == {"silent_error": 1, "pending_hit": 1}  # 塔露拉 2 ≠ 3，没有待确认项
    assert counts(result, "order") == {"correct": 1}


@pytest.mark.parametrize("checked", [True, False], ids=["间隙里有核对项", "间隙里没有核对项"])
def test_missing_middle_deploy_is_skipped_and_later_deploys_still_align(checked):
    # 人写 [A, B, C]，草稿漏了 B：草稿在 C（动作 2）之前列了核对型待确认项时，选“已补上”就能补对。
    draft = Draft(A, C)
    if checked:
        draft.review(2)
    result = compare(draft.data, reference(A, B, C), PROTOCOL)
    assert result["compared"] is True
    assert counts(result, "order") == ({"pending_hit": 1} if checked else {"silent_error": 1})
    assert [(p["tool_action"], p["reference_action"]) for p in result["positions"]] == [(1, 1), (2, 3)]
    for field in ("operator", "location", "direction", "skill"):
        assert counts(result, field) == {"correct": 2}
    # 核对项在别的间隙（A 之前）时不算。
    elsewhere = compare(Draft(A, C).review(1).data, reference(A, B, C), PROTOCOL)
    assert counts(elsewhere, "order") == {"silent_error": 1}


@pytest.mark.parametrize("deletable", [True, False], ids=["有删除候选", "没有删除候选"])
def test_extra_deploy_counts_by_its_delete_candidate_and_the_rest_still_align(deletable):
    # 人写 [A, B]，草稿多部署了 C。
    draft = Draft(A, C, B)
    if deletable:
        draft.deletable(1)
    result = compare(draft.data, reference(A, B), PROTOCOL)
    assert result["compared"] is True
    assert counts(result, "order") == ({"pending_hit": 1} if deletable else {"silent_error": 1})
    assert [(p["tool_action"], p["reference_action"]) for p in result["positions"]] == [(1, 1), (3, 2)]
    assert counts(result, "operator") == {"correct": 2}


def test_unique_deletion_counts_deletable_actions_as_pending_hit():
    # 第 3 次部署是重复识别出的塔露拉，带删除候选；删掉它后与人写作业逐位一致，第 1 次部署则不能删。
    draft = Draft(A, B, ("塔露拉", [6, 3], "Up")).deletable(0).deletable(2)
    result = compare(draft.data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"pending_hit": 2}
    assert result["compared"] is True
    assert [p["tool_action"] for p in result["positions"]] == [1, 2]
    assert counts(result, "operator") == {"correct": 2}
    assert counts(result, "location") == {"correct": 2}


def test_deletions_leaving_the_same_names_count_as_one():
    # 两次一模一样的塔露拉都带删除候选，删哪一次留下的名字序列都是 [塔露拉, 德克萨斯]：算一种删法。
    result = compare(Draft(A, A, B).deletable(0).deletable(1).data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"pending_hit": 2}
    assert result["compared"] is True
    # 两种删法的格子不同时，按格子也对得上的那一种比较：删掉格子不对的第 1 次。
    draft = Draft(("塔露拉", [9, 9], "Up"), A, B).deletable(0).deletable(1)
    result = compare(draft.data, reference(A, B), PROTOCOL)
    assert [p["tool_action"] for p in result["positions"]] == [2, 3]
    assert counts(result, "location") == {"correct": 2}


def test_different_names_left_by_different_deletions_is_a_silent_order_error():
    # 第 1 次部署的名字是待确认项，候选里有塔露拉；删第 1 次或第 2 次留下的名字序列不同（德克萨斯 / 塔露拉）。
    draft = Draft(B, A, C).field("/actions/1/name", B[0], A[0]).deletable(0).deletable(1)
    result = compare(draft.data, reference(A, C), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    assert result["compared"] is False


def test_wrong_tile_only_counts_in_the_tile_field():
    # 名字和先后都对，第 2 次部署的格子错了，候选里也没有正确的格子；它还带删除候选。
    draft = Draft(A, ("德克萨斯", [1, 1], "Right")).field("/actions/2/location", [1, 1], [1, 2]).deletable(1)
    result = compare(draft.data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"pending_hit": 1}
    assert counts(result, "location") == {"correct": 1, "pending_miss": 1}
    silent = Draft(A, ("德克萨斯", [1, 1], "Right")).deletable(1)
    result = compare(silent.data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"pending_hit": 1}
    assert counts(result, "location") == {"correct": 1, "silent_error": 1}


def unread(draft: Draft, deploy: int) -> Draft:
    """第 deploy 次部署（从 0 数）的名字没有读出来：名字是 null，待确认项没有候选；类别仍是默认的干员。"""
    draft.data["copilot"]["actions"][deploy + 1]["name"] = None
    return draft.field(f"/actions/{deploy + 1}/name")


@pytest.mark.parametrize("deletable", [False, True], ids=["无删除候选", "有删除候选"])
def test_unread_name_is_pending_for_operator_and_order(deletable):
    # 人写作业第 2 次部署的是召唤物 Mon3tr（不在干员表里）；工具没读出名字，类别是默认的干员。
    truth = reference(A, ("Mon3tr", [4, 4], "Right"))
    truth["opers"] = truth["opers"][:1]
    draft = unread(Draft(A, ("Mon3tr", [4, 4], "Right")), 1)
    if deletable:
        draft.deletable(1)
    result = compare(draft.data, truth, PROTOCOL)
    assert result["compared"] is True
    assert counts(result, "operator") == {"correct": 1, "pending_miss": 1}
    # 这次部署带删除候选时也只计一次：名字没读出来，候选里没有正确值。
    assert counts(result, "order") == {"pending_miss": 1}
    assert counts(result, "location") == {"correct": 2}


def test_swap_around_an_unread_name_is_still_a_silent_order_error():
    # 人写 [A, B, C]，工具 [B, ?, A]：读出来的 B、A 先后颠倒，中间那次读不出名字不能把它掩盖掉。
    result = compare(unread(Draft(B, C, A), 1).data, reference(A, B, C), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    assert result["compared"] is True
    # 读出来的名字先后没错时（[A, ?, C]），只因为读不出名字计待确认。
    result = compare(unread(Draft(A, B, C), 1).data, reference(A, B, C), PROTOCOL)
    assert counts(result, "order") == {"pending_miss": 1}


def test_ambiguous_deletion_is_not_blamed_on_an_unread_name():
    # 人写两次塔露拉。工具 [德克萨斯（候选有塔露拉，可删）, ?, 塔露拉（可删）]：就算 ? 是塔露拉，删第 1 次或第 3 次
    # 都行，留下的名字不同（[?, 塔露拉] / [德克萨斯, ?]），歧义不是读不出名字造成的。
    a_x, a_y = ("塔露拉", [5, 3], "Up"), ("塔露拉", [5, 5], "Up")
    draft = Draft(("德克萨斯", [5, 3], "Right"), a_y, a_y).field("/actions/1/name", B[0], A[0])
    draft = unread(draft.deletable(0).deletable(2), 1)
    result = compare(draft.data, reference(a_x, a_y), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    assert result["compared"] is False
    # 歧义只来自读不出的名字时（[?, 塔露拉] 删哪一次都只留下塔露拉），两个带删除候选的部署都计待确认。
    result = compare(unread(Draft(A, A).deletable(0).deletable(1), 0).data, reference(A), PROTOCOL)
    assert counts(result, "order") == {"pending_miss": 2}
    assert result["compared"] is True


def test_deletion_search_stays_small_with_many_unread_names():
    # 人写 24 次塔露拉；工具 16 组 [塔露拉（可删）, ?]：可行的删法很多，名字序列只有一种，应当很快算完。
    draft = Draft(*[A] * 32)
    for k in range(16):
        unread(draft.deletable(2 * k), 2 * k + 1)
    start = time.monotonic()
    result = compare(draft.data, reference(*[A] * 24), PROTOCOL)
    assert time.monotonic() - start < 5
    assert result["compared"] is True
    assert counts(result, "order") == {"pending_miss": 32}


def test_deploy_without_a_working_deletion_still_aligns_by_name():
    # 多出来的是不能删的德克萨斯，带删除候选的塔露拉删掉后也对不上：德克萨斯计一次静默错误，其余照常对应。
    draft = Draft(A, B, C).deletable(0)
    result = compare(draft.data, reference(A, C), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    assert result["compared"] is True
    assert [(p["tool_action"], p["reference_action"]) for p in result["positions"]] == [(1, 1), (3, 2)]
    for field in ("operator", "skill", "location", "direction"):
        assert counts(result, field) == {"correct": 2}


def test_swap_is_a_silent_order_error_even_with_a_deletion_candidate():
    # 数量相同，最高候选把前两次部署对调了；待确认候选能让原位置一致，第 3 次带删除候选。
    draft = (
        Draft(B, A, C)
        .field("/actions/1/name", B[0], A[0])
        .field("/actions/1/location", B[1], A[1])
        .field("/actions/2/name", A[0], B[0])
        .field("/actions/2/location", A[1], B[1])
        .deletable(2)
    )
    result = compare(draft.data, reference(A, B, C), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    assert result["compared"] is True


def test_swapped_deploys_are_a_silent_order_error():
    result = compare(Draft(B, A).data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    # 格子也不同时，两个确定的名字先后颠倒仍是顺序错误。
    moved = Draft(("德克萨斯", [1, 1], "Right"), ("塔露拉", [2, 2], "Up"))
    assert counts(compare(moved.data, reference(A, B), PROTOCOL), "order") == {"silent_error": 1}


def test_operator_with_correct_candidate_is_pending_hit_not_an_order_error():
    # 人写 [A]，工具也只部署一次，干员候选是 [B, A] 且列为待确认项。
    draft = Draft(("德克萨斯", [5, 3], "Up")).field("/actions/1/name", "德克萨斯", "塔露拉")
    result = compare(draft.data, reference(A), PROTOCOL)
    assert counts(result, "operator") == {"pending_hit": 1}
    assert counts(result, "order") == {"correct": 1}
    assert result["compared"] is True
    for field in ("skill", "location", "direction"):
        assert counts(result, field) == {"correct": 1}


def test_unread_name_leaves_skill_pending_without_the_right_value(tmp_path):
    # 干员名没有候选：草稿的干员表里没有这次部署的条目，几技能由用户定稿时补上，算待确认、候选里没有正确值。
    draft = unread(Draft(A), 0)
    draft.data["copilot"]["opers"] = []
    draft.data["generated_opers"] = []
    result = compare(draft.data, reference(A, skills={"塔露拉": 2}), PROTOCOL)
    assert counts(result, "operator") == counts(result, "skill") == {"pending_miss": 1}
    case = Case(sample("s1"), tmp_path / "s1.mp4", reference(A, skills={"塔露拉": 2}))
    summary = evaluate([case], PROTOCOL, tmp_path / "out", fake_analyze({"s1": draft.data}), RESOURCES)
    assert summary["silent_errors"] == 0


def test_missing_skill_of_a_named_deploy_is_still_a_silent_error():
    # 名字有候选（只是列为待确认项），干员表里却没有这名干员的条目：几技能仍是静默错误。
    draft = Draft(A).field("/actions/1/name", "塔露拉")
    draft.data["copilot"]["opers"] = []
    draft.data["generated_opers"] = []
    result = compare(draft.data, reference(A, skills={"塔露拉": 2}), PROTOCOL)
    assert counts(result, "operator") == {"pending_hit": 1}
    assert counts(result, "skill") == {"silent_error": 1}


def fake_analyze(drafts: dict[str, dict[str, Any] | int]):
    """analyze 的替身：按样本 id 写出草稿并返回 0，或者返回给定的非零退出码。"""

    def run(sample: Sample, video: Path, out: Path) -> tuple[int, str]:
        draft = drafts[sample.id]
        if isinstance(draft, int):
            return draft, "视频不受支持：有跳剪\n没有写出草稿。\n"
        out.mkdir(parents=True)
        (out / "draft.json").write_text(json.dumps(draft, ensure_ascii=False), "utf-8")
        return 0, ""

    return run


def sample(sample_id: str) -> Sample:
    return Sample(sample_id, f"{sample_id}.mp4", 1, 1, "BV1xx411c7mD", 1, "合成样本", ())


def test_failed_analyze_breaks_zero_silent_errors(tmp_path):
    cases = [
        Case(sample("ok"), tmp_path / "ok.mp4", reference(A)),
        Case(sample("bad"), tmp_path / "bad.mp4", reference(A)),
    ]
    result = evaluate(cases, PROTOCOL, tmp_path, fake_analyze({"ok": Draft(A).data, "bad": 3}), RESOURCES)
    assert result["silent_errors"] == 0
    assert result["zero_silent_errors"] is False
    assert [(f["id"], f["exit_code"]) for f in result["failed"]] == [("bad", 3)]
    assert result["totals"]["operator"]["correct"] == 1

    passing = evaluate(cases[:1], PROTOCOL, tmp_path / "again", fake_analyze({"ok": Draft(A).data}), RESOURCES)
    assert passing["zero_silent_errors"] is True

    wrong = evaluate(cases[:1], PROTOCOL, tmp_path / "wrong", fake_analyze({"ok": Draft(B).data}), RESOURCES)
    assert wrong["failed"] == []
    assert wrong["silent_errors"] > 0
    assert wrong["zero_silent_errors"] is False


def test_draft_made_with_other_resource_versions_is_a_failed_sample(tmp_path):
    # 评估中途资源清单更新过：第二个样本的草稿用的是新版本，不能拿旧版本的比较数据给它打分。
    other = Draft(B).data | {"resources": {**RESOURCES, "gamedata": "3" * 40}}
    cases = [Case(sample(n), tmp_path / f"{n}.mp4", reference(A)) for n in ("same", "other")]
    result = evaluate(cases, PROTOCOL, tmp_path, fake_analyze({"same": Draft(A).data, "other": other}), RESOURCES)
    assert [f["id"] for f in result["failed"]] == ["other"]
    assert result["totals"]["operator"] == {"correct": 1, "pending_hit": 0, "pending_miss": 0, "silent_error": 0}
    assert result["silent_errors"] == 0 and result["zero_silent_errors"] is False
    [line] = [line for line in summary_lines(result) if line.startswith("失败样本 other")]
    assert "3" * 40 in line and "资源版本" in line


def test_analyze_child_uses_the_versions_the_evaluation_fixed(tmp_path, monkeypatch):
    # 资源清单在评估开始以后换成了别的提交：子进程仍用评估固定的两个提交。
    pinned = {"maa": {"sha": "8" * 40}, "gamedata": {"sha": "9" * 40}}
    (tmp_path / "manifest.json").write_text(json.dumps({"format": 1, "updated_at": "", "upstreams": pinned}), "utf-8")
    monkeypatch.setenv("MV2C_CACHE_DIR", str(tmp_path))
    used = []

    def analyze(video, staging, source, res, *args):
        used.append(res.versions)
        raise cli.AnalysisError("只看资源版本")

    monkeypatch.setattr(cli, "analyze", analyze)
    monkeypatch.setattr(cli, "Video", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(
        run_module.subprocess, "run", lambda argv, **kw: SimpleNamespace(returncode=cli.main(argv[3:]), stdout="")
    )
    video = tmp_path / "s1.mp4"
    video.touch()
    assert run_analyze(sample("s1"), video, tmp_path / "out", resources=RESOURCES) == (1, "")
    assert used == [RESOURCES]


@pytest.mark.parametrize("link", ["samples", "samples/s1"])
def test_linked_sample_directory_is_refused_before_any_analyze(tmp_path, link):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "draft.json").write_text("keep", "utf-8")
    out = tmp_path / "out"
    (out / link).parent.mkdir(parents=True, exist_ok=True)
    (out / link).symlink_to(outside, target_is_directory=True)
    ran = []

    def analyze(sample: Sample, video: Path, dest: Path) -> tuple[int, str]:
        ran.append(sample.id)
        return 1, ""

    case = Case(sample("s1"), tmp_path / "s1.mp4", reference(A))
    with pytest.raises(OutputConflict):
        evaluate([case], PROTOCOL, out, analyze, RESOURCES)
    assert ran == []
    assert [p.name for p in outside.iterdir()] == ["draft.json"]
    assert (outside / "draft.json").read_text("utf-8") == "keep"


def write_manifest(
    tmp_path: Path,
    corrections: list[dict[str, Any]],
    labelled: dict[str, Any] | None = None,
    stops: list[dict[str, Any]] | None = None,
    releases: list[dict[str, Any]] | None = None,
) -> Path:
    # 默认的人写作业把塔露拉的朝向写成了 Left，视频里是 Up。
    labelled = labelled or reference(("塔露拉", [5, 3], "Left"))
    (tmp_path / "111915.json").write_text(json.dumps(labelled, ensure_ascii=False), "utf-8")
    (tmp_path / "videos").mkdir(exist_ok=True)
    (tmp_path / "videos" / "s1.mp4").touch()
    manifest = {
        "samples": [
            {
                "id": "s1",
                "video": "s1.mp4",
                "battle": 1,
                "copilot": "111915.json",
                "bv": "BV18xCizVE3f",
                "part": 4,
                "notes": "合成样本",
                "corrections": corrections,
                **({"skill_stops": stops} if stops is not None else {}),
                **({"skill_releases": releases} if releases is not None else {}),
            }
        ]
    }
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), "utf-8")
    return path


@pytest.mark.parametrize(
    ("corrections", "direction"),
    [
        ([], {"silent_error": 1}),
        ([{"pointer": "/actions/1/direction", "value": "Up", "reason": "视频里朝上"}], {"correct": 1}),
    ],
    ids=["无更正", "更正朝向"],
)
def test_label_correction_applies_before_comparison(tmp_path, corrections, direction):
    cases = prepare(write_manifest(tmp_path, corrections), tmp_path / "videos", PROTOCOL)
    assert cases[0].video == tmp_path / "videos" / "s1.mp4"
    result = evaluate(cases, PROTOCOL, tmp_path / "out", fake_analyze({"s1": Draft(A).data}), RESOURCES)
    assert counts(result["samples"][0], "direction") == direction
    assert result["samples"][0]["corrections"] == corrections


def test_correction_to_a_missing_position_is_rejected(tmp_path):
    path = write_manifest(tmp_path, [{"pointer": "/actions/9/direction", "value": "Up", "reason": "无"}])
    with pytest.raises(ManifestError, match="/actions/9/direction"):
        prepare(path, tmp_path / "videos", PROTOCOL)


def test_correction_can_fill_a_skill_the_copilot_left_out(tmp_path):
    labelled = reference(A)
    del labelled["opers"][0]["skill"]
    with pytest.raises(ManifestError, match="skill"):
        prepare(write_manifest(tmp_path, [], labelled), tmp_path / "videos", PROTOCOL)
    fill = [{"pointer": "/opers/0/skill", "value": 2, "reason": "视频里选的是 2 技能"}]
    cases = prepare(write_manifest(tmp_path, fill, labelled), tmp_path / "videos", PROTOCOL)
    result = evaluate(
        cases, PROTOCOL, tmp_path / "out", fake_analyze({"s1": Draft(A, skills={"塔露拉": 2}).data}), RESOURCES
    )
    assert counts(result["samples"][0], "skill") == {"correct": 1}


@pytest.mark.parametrize("key", ["bv", "part"])
def test_manifest_entry_without_public_identifier_is_rejected(tmp_path, key):
    path = write_manifest(tmp_path, [])
    data = json.loads(path.read_text("utf-8"))
    del data["samples"][0][key]
    path.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    with pytest.raises(ManifestError, match=key):
        prepare(path, tmp_path / "videos", PROTOCOL)


def test_truncated_copilot_site_response_is_a_manifest_error(monkeypatch):
    class Truncated(io.BytesIO):
        def read(self, *args):
            raise http.client.IncompleteRead(b'{"data"', 100)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(manifest_module.urllib.request, "urlopen", lambda *a, **k: Truncated())
    with pytest.raises(ManifestError, match="111915"):
        manifest_module.fetch_copilot(111915)


# ---- 人写作业里部署的类别和朝向 ----


def unit_reference(name: str, direction_fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage_name": "act56side_ex04",
        "opers": [{"name": "塔露拉", "skill": 1, "skill_usage": 0}],
        "actions": [{"type": "Deploy", "name": name, "location": [5, 3], **direction_fields}],
    }


@pytest.mark.parametrize("fields", [{}, {"direction": None}], ids=["不写", "null"])
def test_operator_deploy_without_direction_is_rejected(fields):
    with pytest.raises(InvalidReference, match="没有写朝向"):
        reference_deploys(unit_reference("塔露拉", fields), PROTOCOL, {"Mon3tr"})


@pytest.mark.parametrize("fields", [{}, {"direction": None}, {"direction": "None"}], ids=["不写", "null", "None"])
def test_summon_deploy_without_direction_compares_as_none(fields):
    (deploy,) = reference_deploys(unit_reference("Mon3tr", fields), PROTOCOL, {"Mon3tr"})
    assert deploy.direction == "None" and not deploy.is_operator


@pytest.mark.parametrize("units", [{"Mon3tr"}, set()], ids=["召唤物", "不在干员表"])
def test_role_that_is_not_a_profession_counts_as_unwritten(units):
    # MAA 只认 8 个职业名，"Token" 当作没写：按名字判断，Mon3tr 是召唤物（或不在干员表里），没写朝向按“无”。
    (deploy,) = reference_deploys(unit_reference("Mon3tr", {"role": "Token"}), PROTOCOL, units)
    assert not deploy.is_operator and deploy.skill is None and deploy.direction == "None"


@pytest.mark.parametrize("role", ["medic", "MEDIC"])
def test_profession_role_is_read_as_an_operator(role):
    copilot = unit_reference("Mon3tr", {"role": role, "direction": "Up"})
    copilot["opers"].append({"name": "Mon3tr", "skill": 2, "skill_usage": 0})
    (deploy,) = reference_deploys(copilot, PROTOCOL, {"Mon3tr"})
    assert deploy.is_operator and deploy.skill == 2
    with pytest.raises(InvalidReference, match="没有写朝向"):
        reference_deploys(unit_reference("Mon3tr", {"role": role}) | {"opers": copilot["opers"]}, PROTOCOL, {"Mon3tr"})


LANCET = ("Lancet-2", [4, 4], "Right")


@pytest.mark.parametrize("skill", [{"skill": 0}, {}], ids=["写 0", "不写"])
def test_skill_less_operator_is_read_and_its_skill_is_not_compared(skill):
    truth = reference(A, LANCET)
    truth["opers"][1] = {"name": "Lancet-2", "skill_usage": 0, **skill}
    with pytest.raises(InvalidReference, match="Lancet-2 的几技能 skill 不是 1–3"):
        reference_deploys(truth, PROTOCOL)  # 不知道 Lancet-2 没有技能时，仍按有技能的干员要求 1–3
    result = compare(Draft(A, LANCET, skills={"Lancet-2": 0}).data, truth, PROTOCOL, skill_less={"Lancet-2"})
    assert counts(result, "skill") == {"correct": 1}  # 只有塔露拉
    assert result["positions"][1]["skill"]["result"] == "not_compared"
    assert counts(result, "operator") == {"correct": 2}


def test_skill_less_operator_written_with_a_skill_cannot_be_compared():
    truth = reference(LANCET)
    with pytest.raises(InvalidReference, match="Lancet-2 没有技能"):
        reference_deploys(truth, PROTOCOL, skill_less={"Lancet-2"})


# ---- 参照无法核对的字段：标签更正写 null ----


def null(pointer: str) -> dict[str, Any]:
    return {"pointer": pointer, "value": None, "reason": "放下时相邻两格先后出现棋子，画面上分不出手动放的是哪一格"}


def test_null_correction_leaves_the_field_uncompared_but_name_and_order_still_count(tmp_path):
    # 人写作业 [A, B]；先用 /actions 整体换成 [A, C]，再把第 2 次部署（更正后的下标 2）的格子和朝向设为 null。
    replaced = reference(A, C)["actions"]
    corrections = [
        {"pointer": "/actions", "value": replaced, "reason": "视频里第 2 次部署的是冻河"},
        null("/actions/2/location"),
        null("/actions/2/direction"),
    ]
    labelled = reference(A, B)
    labelled["opers"].append({"name": "冻河", "skill": 1, "skill_usage": 0})
    cases = prepare(write_manifest(tmp_path, corrections, labelled), tmp_path / "videos", PROTOCOL)
    tool = Draft(A, ("冻河", [9, 9], "Down"))  # 格子和朝向都和占位值不同，也不算错
    result = evaluate(cases, PROTOCOL, tmp_path / "out", fake_analyze({"s1": tool.data}), RESOURCES)
    entry = result["samples"][0]
    assert counts(entry, "location") == counts(entry, "direction") == {"correct": 1}
    assert counts(entry, "operator") == {"correct": 2} and counts(entry, "order") == {"correct": 1}
    assert entry["positions"][1]["location"] == {"tool": [9, 9], "reference": None, "result": "not_compared"}
    marked = {
        "operator": 0,
        "skill": 0,
        "location": 1,
        "direction": 1,
        "skill_action": 0,
        "retreat": 0,
        "bullet_time": 0,
        "skill_usage": 0,
        "difficulty": 0,
    }
    assert entry["reference_unverifiable"] == result["reference_unverifiable"] == marked
    assert "参照无法核对、未比较的字段：格子 1 个，朝向 1 个" in summary_lines(result)
    assert "  s1：格子 1 个，朝向 1 个" in summary_lines(result)

    # 名字仍然比较：工具认成了德克萨斯就是错的；顺序也按名字比较，对调仍是顺序错误。
    wrong = compare(
        Draft(A, ("德克萨斯", [9, 9], "Down")).data,
        cases[0].reference,
        PROTOCOL,
        unverifiable=cases[0].sample.unverifiable,
    )
    assert counts(wrong, "operator") == {"correct": 1, "silent_error": 1}
    swapped = compare(
        Draft(("冻河", [9, 9], "Down"), A).data, cases[0].reference, PROTOCOL, unverifiable=cases[0].sample.unverifiable
    )
    assert counts(swapped, "order") == {"silent_error": 1}


def test_copilot_without_a_location_is_still_rejected(tmp_path):
    labelled = reference(A)
    del labelled["actions"][1]["location"]
    with pytest.raises(ManifestError, match="格子 location 不是两个整数"):
        prepare(write_manifest(tmp_path, [], labelled), tmp_path / "videos", PROTOCOL)
    # 只有标签更正写的 null 才表示无法核对；原文写 null 也照样报错。
    labelled["actions"][1]["location"] = None
    with pytest.raises(ManifestError, match="格子 location 不是两个整数"):
        prepare(write_manifest(tmp_path, [], labelled), tmp_path / "videos", PROTOCOL)
    cases = prepare(write_manifest(tmp_path, [null("/actions/1/location")], labelled), tmp_path / "videos", PROTOCOL)
    assert cases[0].sample.unverifiable == {"/actions/1/location"}


# ---- 人写作业先按作业协议检查结构 ----


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"type": "SetUnitLocation", "name": "塔露拉"}, r"/actions/2：SetUnitLocation 动作缺少必填字段 location"),
        ({"type": "SetUnitLocation", "location": [5, 3]}, r"/actions/2：SetUnitLocation 动作缺少必填字段 name"),
        ({"type": "Skill", "name": "塔露拉", "kills": True}, r"/actions/2：kills 必须是不小于 0 的整数"),
        (
            {"type": "Deploy", "name": "塔露拉", "location": [5, 3], "direction": "Up", "costs": "20"},
            r"/actions/2：costs",
        ),
    ],
    ids=["设置单位坐标缺格子", "设置单位坐标缺名字", "击杀数写成 true", "费用写成字符串"],
)
def test_reference_breaking_the_copilot_protocol_cannot_be_compared(extra, message):
    truth = reference(A)
    truth["actions"][-1:-1] = [extra]
    with pytest.raises(InvalidReference, match=message):
        compare(Draft(A).data, truth, PROTOCOL)


def test_reference_whose_opers_is_not_an_array_is_rejected_before_reading_it(tmp_path):
    # 干员表写成单个对象：在取召唤物名、技能表（要遍历干员表）之前就拒收，指出位置
    labelled = reference(A)
    labelled["opers"] = labelled["opers"][0]

    def units(copilot):
        return [oper["name"] for oper in copilot["opers"]]

    with pytest.raises(ManifestError, match="/opers：必须是数组"):
        prepare(write_manifest(tmp_path, [], labelled), tmp_path / "videos", PROTOCOL, units=units)


def test_reference_with_legal_writings_still_passes_the_protocol_check():
    # 费用条件（含负数的费用变化）、role 写的不是职业名（MAA 当作没写）、召唤物不写朝向、干员表不写技能用法
    truth = reference(A, ("棋子", [2, 2], "Up"))
    del truth["actions"][2]["direction"]
    truth["actions"][2]["role"] = "Token"
    truth["actions"][1] |= {"costs": 20, "cost_changes": -3}
    del truth["opers"][1]
    del truth["opers"][0]["skill_usage"]
    deploys = check_reference(truth, PROTOCOL, units={"棋子"})
    assert [(d.operator, d.direction) for d in deploys] == [("塔露拉", "Up"), ("棋子", "None")]


# 攻击范围旋转对称的干员（塞雷娅）：工具没有问朝向时，朝向不同对执行没有影响，不比较。
SARIA = ("塞雷娅", [5, 3], "Up")
SARIA_LEFT = ("塞雷娅", [5, 3], "Left")


def test_symmetric_operator_direction_written_without_an_item_is_not_compared(tmp_path):
    result = compare(Draft(SARIA).data, reference(SARIA_LEFT), PROTOCOL, symmetric={"塞雷娅"})
    assert counts(result, "direction") == {}
    assert result["direction_symmetric"] == 1
    (position,) = result["positions"]
    assert position["direction"]["result"] == "not_compared" and "旋转下完全相同" in position["direction"]["note"]
    case = Case(sample("s1"), tmp_path / "s1.mp4", reference(SARIA_LEFT), symmetric=frozenset({"塞雷娅"}))
    summary = evaluate([case], PROTOCOL, tmp_path / "out", fake_analyze({"s1": Draft(SARIA).data}), RESOURCES)
    assert summary["direction_symmetric"] == 1 and summary["zero_silent_errors"] is True
    assert summary["totals"]["direction"]["correct"] == 0
    assert any("旋转对称" in line and "1 个" in line for line in summary_lines(summary))


def test_symmetric_operator_direction_listed_as_an_item_is_still_compared():
    draft = Draft(SARIA).field("/actions/1/direction", "Up", "Right")
    result = compare(draft.data, reference(SARIA_LEFT), PROTOCOL, symmetric={"塞雷娅"})
    assert counts(result, "direction") == {"pending_miss": 1}
    assert result["direction_symmetric"] == 0


def test_direction_of_an_operator_whose_range_turns_is_still_compared():
    result = compare(Draft(SARIA).data, reference(SARIA_LEFT), PROTOCOL, symmetric=set())
    assert counts(result, "direction") == {"silent_error": 1}
    assert result["direction_symmetric"] == 0


def test_direction_is_compared_when_the_tool_deployed_someone_else():
    # 工具认成了冻河（参照是对称的塞雷娅）：名字和朝向都照常比较
    result = compare(Draft(("冻河", [5, 3], "Up")).data, reference(SARIA_LEFT), PROTOCOL, symmetric={"塞雷娅"})
    assert counts(result, "operator") == {"silent_error": 1}
    assert counts(result, "direction") == {"silent_error": 1}
    assert result["direction_symmetric"] == 0


# 朝向是否影响执行：合成的 MAA 单位数据和游戏数据经过真实的 Resources 查询。各干员各精英阶段的攻击范围默认都是
# 自己和上下左右四格（旋转对称）；只有塞雷娅的技能和天赋也都和朝向无关。
CROSS, AHEAD = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], [[0, 0], [1, 0]]
FACING_CASES = {
    # 名字: (各精英阶段的 rangeId, 技能各等级 (rangeId, 说明), 天赋各候选 (rangeId, 说明))
    "塞雷娅": (["cross"] * 3, [(None, "恢复周围友方的生命"), ("cross", "攻击周围的敌人")], [("cross", "防御力提高")]),
    "后期范围": (["cross"] * 3, [(None, "攻击力提高"), ("ahead", "攻击力提高")], []),  # 只有最后一级技能改用前方范围
    "天赋范围": (["cross"] * 3, [(None, "攻击力提高")], [("ahead", "攻击力提高")]),
    "精二不同": (["cross", "cross", "ahead"], [(None, "攻击力提高")], []),
    "推动": (["cross"] * 3, [(None, "将敌人朝<@ba.kw>部署方向</>推动")], []),  # 说明里有方向，没有单独的范围
    "身后": (["cross"] * 3, [(None, "攻击力提高")], [(None, "自身身后一格内的友方单位防御力提高")]),
}


@pytest.fixture
def facing_res(fake):
    maa, gamedata = maa_files("v1"), gamedata_files("v1")
    battle = json.loads(maa[up.BATTLE_DATA])
    chars, skills = json.loads(gamedata[up.CHARACTER_TABLE]), json.loads(gamedata[up.SKILL_TABLE])
    battle["ranges"].update(cross=CROSS, ahead=AHEAD)
    for i, (name, (phases, levels, talents)) in enumerate(FACING_CASES.items()):
        char_id, skill_id = f"char_8{i:02d}_facing", f"sk_facing_{i}"
        battle["chars"][char_id] = {"name": name, "position": "MELEE", "profession": "TANK", "rangeId": phases}
        skills[skill_id] = {
            "levels": [{"name": f"技能{i}", "skillType": "MANUAL", "rangeId": r, "description": d} for r, d in levels]
        }
        chars[char_id] = {
            "name": name,
            "skills": [{"skillId": skill_id}],
            "phases": _phases(),
            "talents": [{"candidates": [{"rangeId": r, "description": d} for r, d in talents]}],
        }
    maa[up.BATTLE_DATA] = json.dumps(battle).encode()
    gamedata[up.CHARACTER_TABLE] = json.dumps(chars).encode()
    gamedata[up.SKILL_TABLE] = json.dumps(skills).encode()
    return open_resources(fake.publish(MAA, maa), fake.publish(GAMEDATA, gamedata))


def test_draft_and_evaluation_share_the_facing_rule_over_phases_skills_and_talents(facing_res):
    copilot = reference(*((name, [4, 4], "Up") for name in FACING_CASES), ("新干员", [3, 3], "Up"))
    assert symmetric_operators(facing_res, copilot) == {"塞雷娅"}
    identifier = Identifier(facing_res)
    for i, name in enumerate(FACING_CASES):
        identity = identifier.identify([PanelText(Text(name, 0.99), Text(f"技能{i}", 0.99), 40, ())] * 3)
        assert identifier.direction_free(identity, ()) is (name == "塞雷娅"), name


# 部署以外的动作：两边都按 MAA 协议的写法合成。
X, Y = "塔露拉", "德克萨斯"


def deploy(name: str, location: list[int] | None, **extra: Any) -> dict[str, Any]:
    return {"type": "Deploy", "name": name, "location": location, "direction": "Up", **extra}


def act(kind: str, **fields: Any) -> dict[str, Any]:
    return {"type": kind, **fields}


def usage_entry(name: str, usage: int | tuple[int, int] | None) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": name, "skill": 1}
    if isinstance(usage, tuple):
        entry["skill_usage"], entry["skill_times"] = usage
    else:
        entry["skill_usage"] = usage
    return entry


def raw_draft(actions: list[dict[str, Any]], usages: dict[str, Any], kinds: dict[int, str] | None = None) -> Draft:
    """草稿：动作原样写入，干员表按 usages（干员名 -> 技能用法，或 (技能用法, 次数)）；kinds 是各部署动作的单位类别。"""
    draft = Draft()
    draft.data["copilot"]["actions"] = actions
    draft.data["copilot"]["opers"] = [{**usage_entry(n, u), "generated": True} for n, u in usages.items()]
    draft.data["generated_opers"] = list(usages)
    kinds = kinds or {}
    draft.data["unit_kinds"] = [
        kinds.get(i, "operator") if a.get("type") == "Deploy" else None for i, a in enumerate(actions)
    ]
    return draft


def raw_reference(actions: list[dict[str, Any]], usages: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage_name": "act56side_ex04",
        "opers": [usage_entry(n, u) for n, u in usages.items()],
        "actions": actions,
    }


def results(result: dict[str, Any], kind: str) -> list[str]:
    return [p["result"] for p in result["action_positions"] if p["type"] == kind]


def seen(draft: Draft, *releases: str, deploy: int = 0) -> Draft:
    """给草稿第 deploy 个动作部署的单位加手动技能事件：released 确定放了，unsure 拿不准（按放了算），unused 就绪了没放。"""
    for n, kind in enumerate(releases):
        event = {
            "kind": "skill",
            "unit": f"/actions/{deploy}",
            "trigger": "manual",
            "released": None if kind == "unused" else 10.0 * (n + 1),
            "unsure": kind == "unsure",
        }
        draft.data.setdefault("unit_events", []).append(event)
    return draft


@pytest.mark.parametrize(
    ("written", "skills"),
    [((2, 1), 1), ((2, 3), 3)],
    ids=["好了就用仅一次-一次", "使用三次-三次"],
)
def test_skill_actions_normalize_to_the_same_skill_usage(written, skills):
    # 人写每次就绪就放的技能动作，工具写技能用法：释放效果相同，技能动作归入技能用法，不单独计分。
    draft = raw_draft([deploy(X, [5, 3])], {X: written})
    truth = raw_reference([deploy(X, [5, 3]), *[act("Skill", name=X)] * skills], {X: 0})
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"correct": 1}
    assert counts(result, "skill_action") == {}
    assert results(result, "Skill") == ["normalized"] * skills
    # 反过来写（工具写技能动作，人写技能用法）也一样。
    swapped = compare(
        raw_draft([deploy(X, [5, 3]), *[act("Skill", name=X)] * skills], {X: 0}).data,
        raw_reference([deploy(X, [5, 3])], {X: written}),
        PROTOCOL,
    )
    assert counts(swapped, "skill_usage") == {"correct": 1} and counts(swapped, "skill_action") == {}


@pytest.mark.parametrize(
    ("written", "reference_usage", "skills"),
    [(1, 0, 1), ((2, 1), 0, 2), (1, (2, 1), 0), ((2, 2), 0, 3)],
    ids=["好了就用-只放一次", "仅一次-放了两次", "好了就用-人写仅一次", "两次-放了三次"],
)
def test_different_release_counts_do_not_normalize(written, reference_usage, skills):
    draft = raw_draft([deploy(X, [5, 3])], {X: written})
    truth = raw_reference([deploy(X, [5, 3]), *[act("Skill", name=X)] * skills], {X: reference_usage})
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"silent_error": 1}
    # 没有归入技能用法的技能动作按漏掉计分。
    assert counts(result, "skill_action") == ({"silent_error": skills} if skills else {})
    assert "normalized" not in results(result, "Skill")


@pytest.mark.parametrize(
    ("tool", "reference"),
    [((0, 5), (1, 4)), ((1, 4), (0, 5))],
    ids=["工具不自动加五条-人写好了就用加四条", "工具好了就用加四条-人写不自动加五条"],
)
def test_release_effect_counts_every_skill_action_not_just_unmatched_ones(tool, reference):
    # 释放效果按这个对象身上所有的技能动作算：配对掉四条以后只剩一条，也不能拿剩下的一条和“好了就用”比
    (tool_usage, tool_skills), (ref_usage, ref_skills) = tool, reference
    draft = raw_draft([deploy(X, [5, 3]), *[act("Skill", name=X)] * tool_skills], {X: tool_usage})
    truth = raw_reference([deploy(X, [5, 3]), *[act("Skill", name=X)] * ref_skills], {X: ref_usage})
    result = compare(seen(draft, *["released"] * 5).data, truth, PROTOCOL)
    assert result["undetermined"] == 1 and counts(result, "skill_usage") == {}
    # 对应上的四条按目标计分，多出的一条归入技能用法
    assert counts(result, "skill_action") == {"correct": 4}
    assert sorted(results(result, "Skill")) == ["correct"] * 4 + ["normalized"]


def test_paired_skill_actions_do_not_hide_a_different_release_count():
    # 人写“好了就用 + 一条技能动作”，工具写“不自动 + 一条”：一条对应上了，释放次数仍然不同（好了就用和只放一次）
    draft = raw_draft([deploy(X, [5, 3]), act("Skill", name=X)], {X: 0})
    truth = raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 1})
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"silent_error": 1}
    assert counts(result, "skill_action") == {"correct": 1}


def test_mixed_sequence_compares_by_release_effect():
    # 工具：不自动 + 择时的技能动作 + 之后好了就用；人写：同一个择时技能动作，之后两次就绪就放。
    draft = raw_draft(
        [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", name=X, kills=5), act("SkillUsage", name=X, skill_usage=1)],
        {X: 0, Y: 0},
    )
    truth = raw_reference(
        [
            deploy(X, [5, 3]),
            deploy(Y, [5, 5]),
            act("Skill", name=X, kills=5),
            act("Skill", name=X),
            act("Skill", name=X),
        ],
        {X: 0, Y: 0},
    )
    result = compare(seen(draft, *["released"] * 3).data, truth, PROTOCOL)
    assert counts(result, "skill_action") == {"correct": 1}
    assert counts(result, "skill_usage") == {"correct": 1} and result["undetermined"] == 1
    assert results(result, "Skill") == ["correct", "normalized", "normalized"]
    # 择时之后只剩一次即时释放时应写“好了就用仅一次”：工具写成好了就用以外的次数就对不上。
    once = raw_draft(draft.data["copilot"]["actions"][:3] + [act("SkillUsage", name=X, skill_usage=2)], {X: 0, Y: 0})
    result = compare(once.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"correct": 1, "silent_error": 1}
    assert counts(result, "skill_action") == {"correct": 1, "silent_error": 2}
    # 释放对象不同也不能归一：人写的两次即时释放是德克萨斯的。
    other = raw_reference(
        [
            deploy(X, [5, 3]),
            deploy(Y, [5, 5]),
            act("Skill", name=X, kills=5),
            act("Skill", name=Y),
            act("Skill", name=Y),
        ],
        {X: 0, Y: 0},
    )
    result = compare(draft.data, other, PROTOCOL)
    assert counts(result, "skill_usage") == {"silent_error": 1, "correct": 1}
    assert counts(result, "skill_action") == {"correct": 1, "silent_error": 2}


RELEASED, UNSURE, UNUSED = "released", "unsure", "unused"


@pytest.mark.parametrize("tool_every", [True, False], ids=["草稿好了就用", "人写好了就用"])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize(
    ("noted", "extra", "verified"),
    [
        ((0, False), [UNSURE, UNUSED], True),  # 两项都标了：不看草稿的技能事件
        (None, [], False),  # 没标：按草稿的技能事件数
        ((None, None), [], False),  # 看不清：同没标
        ((None, False), [UNUSED], False),  # 放着不用标了没有，次数按草稿数
        ((0, None), [], False),  # 次数标了，放着不用按草稿看
        ((0, True), [], None),  # 放着不用标了有
        ((None, True), [], None),
        ((1, False), [], None),  # 标的次数比 N 多 1
        (None, [RELEASED], None),  # 没标，草稿里多放了一次
        (None, [UNSURE], None),  # 没标，有拿不准的
        (None, [UNUSED], None),  # 没标，草稿里有就绪了没放的
    ],
)
def test_every_against_a_limited_count_is_undetermined_only_when_the_battle_matches(
    tool_every, count, noted, extra, verified
):
    # noted 是（标注的次数减 N，有没有放着不用）；草稿里总有 N 次确定的释放，另加 extra。
    skills = [act("Skill", name=X)] * count
    every, limited = ([deploy(X, [5, 3])], {X: 1}), ([deploy(X, [5, 3]), *skills], {X: 0})
    tool, truth = (every, limited) if tool_every else (limited, every)
    draft = seen(raw_draft(*tool), *[RELEASED] * count, *extra)
    label = {} if noted is None else {X: (None if noted[0] is None else count + noted[0], noted[1])}
    result = compare(draft.data, raw_reference(*truth), PROTOCOL, releases=label)
    [row] = result["skill_usage"]
    if verified is None:
        assert result["undetermined"] == 0 and "verified" not in row
        assert counts(result, "skill_usage") == {"silent_error": 1}
        assert counts(result, "skill_action") == {"silent_error": count}
    else:
        assert result["undetermined"] == 1 and row["verified"] is verified
        assert ("没核对过" in row["note"]) is not verified
        # 既不算正确也不算静默错误；换成技能用法写的那些技能动作不另报漏掉或多出
        assert counts(result, "skill_usage") == {} and counts(result, "skill_action") == {}
        assert results(result, "Skill") == ["normalized"] * count


@pytest.mark.parametrize(("event", "undetermined"), [(RELEASED, 1), (UNSURE, 0)])
def test_unsure_release_is_not_evidence_even_when_the_count_matches(event, undetermined):
    draft = seen(raw_draft([deploy(X, [5, 3])], {X: 1}), event)
    result = compare(draft.data, raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 0}), PROTOCOL)
    assert result["undetermined"] == undetermined
    assert counts(result, "skill_usage") == ({} if undetermined else {"silent_error": 1})


def test_undetermined_usage_only_folds_the_releases_of_that_unit():
    # 塔露拉的一次释放归入未定；她提前结束技能的动作、德克萨斯的技能动作照常计分。
    draft = seen(raw_draft([deploy(X, [5, 3]), deploy(Y, [5, 5])], {X: 1, Y: 0}), RELEASED)
    truth = raw_reference(
        [
            deploy(X, [5, 3]),
            deploy(Y, [5, 5]),
            act("Skill", name=X),
            act("Skill", name=X),
            act("Skill", name=Y),
        ],
        {X: 0, Y: 0},
    )
    result = compare(draft.data, truth, PROTOCOL, stops={3})
    assert result["undetermined"] == 1
    assert {p["reference_action"]: p["result"] for p in result["action_positions"]} == {
        2: "normalized",
        3: "silent_error",
        4: "silent_error",
    }


def test_usage_that_deleting_an_unsure_skill_action_fixes_is_pending():
    # 人写好了就用仅一次；草稿不自动，写了两个技能动作，第二个拿不准、带删除候选：选“删除”就和人写一致。
    actions = [deploy(X, [5, 3]), act("Skill", name=X), act("Skill", name=X)]
    truth = raw_reference([deploy(X, [5, 3])], {X: (2, 1)})
    draft = seen(raw_draft(actions, {X: 0}), RELEASED, UNSURE).delete_candidate(2)
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"pending_hit": 1}
    assert counts(result, "skill_action") == {"pending_hit": 1}  # 要删的那一个；留下的归入技能用法
    assert results(result, "Skill") == ["normalized", "pending_hit"]
    # 没有删除候选，或者删掉也对不上时，仍是静默错误。
    fixed = compare(seen(raw_draft(actions, {X: 0}), RELEASED, RELEASED).data, truth, PROTOCOL)
    assert counts(fixed, "skill_usage") == {"silent_error": 1}
    thrice = compare(draft.data, raw_reference([deploy(X, [5, 3])], {X: (2, 3)}), PROTOCOL)
    assert counts(thrice, "skill_usage") == {"silent_error": 1}


def test_deleting_a_paired_skill_action_is_scored_the_same_everywhere():
    # 人写只放一次；草稿写了子弹时间 + 拿不准的技能动作，之后又设成仅一次。拿不准的那个和人写的技能动作对应上了，但要删掉它
    # 释放才一致：技能动作、跟着删除的子弹时间都算待确认，人写的技能动作归入技能用法，不算漏掉。
    actions = [
        deploy(X, [5, 3]),
        act("BulletTime", name=X),
        act("Skill", name=X),
        act("SkillUsage", name=X, skill_usage=2, skill_times=1),
    ]
    draft = seen(raw_draft(actions, {X: 0}), UNSURE, RELEASED).delete_candidate(2)
    draft.data["bullet_times"] = [{"pointer": "/actions/1", "next": "/actions/2", "message": "合成"}]
    result = compare(draft.data, raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 0}), PROTOCOL)
    for field in ("skill_usage", "skill_action", "bullet_time"):
        assert counts(result, field) == {"pending_hit": 1}
    assert [(p["tool_action"], p["reference_action"], p["result"]) for p in result["action_positions"]] == [
        (2, None, "pending_hit"),
        (None, 1, "normalized"),
        (1, None, "pending_hit"),
    ]


@pytest.mark.parametrize(
    ("candidates", "reference_names"),
    [((), (X, Y)), ((X, Y), (X, Y)), ((X, Y), (X,)), ((), (Y, X))],
    ids=["第二次名字写错", "第二次名字待确认", "多出的部署名字待确认", "第一次名字写错"],
)
def test_release_of_a_deploy_that_may_be_someone_else_is_not_evidence(candidates, reference_names):
    # 草稿两次部署都写塔露拉，其中一次其实是（或者可能是）德克萨斯，技能是那一次部署的单位放的。
    draft = seen(raw_draft([deploy(X, [5, 3]), deploy(X, [5, 5])], {X: (2, 1)}), RELEASED, deploy=1)
    if candidates:
        draft.field("/actions/1/name", *candidates)
    if reference_names == (Y, X):
        draft.data["unit_events"][0]["unit"] = "/actions/0"
    tiles = {X: [5, 3], Y: [5, 5]}
    truth = raw_reference([deploy(n, tiles[n]) for n in reference_names], dict.fromkeys(reference_names, 1))
    result = compare(draft.data, truth, PROTOCOL)
    [row] = [u for u in result["skill_usage"] if u["subject"] == X]
    assert row["result"] == "silent_error"


@pytest.mark.parametrize("pending", [False, True], ids=["名字确定", "名字待确认"])
def test_releases_of_one_operator_add_up_over_deploys(pending):
    # 两次部署各放一次，合计 2 次；名字待确认、但和人写作业的部署对应上的，照样算这名干员的。
    draft = raw_draft([deploy(X, [5, 3]), deploy(X, [5, 5])], {X: (2, 2)})
    seen(seen(draft, RELEASED), RELEASED, deploy=1)
    if pending:
        draft.field("/actions/1/name", X, Y)
    truth = raw_reference([deploy(X, [5, 3]), deploy(X, [5, 5])], {X: 1})
    assert compare(draft.data, truth, PROTOCOL)["undetermined"] == 1


@pytest.mark.parametrize("events", [(), (RELEASED, RELEASED)], ids=["草稿没有技能事件", "草稿多一次释放"])
def test_noted_count_the_draft_events_contradict_is_compared_strictly(events):
    # 只标了放 1 次、没看清有没有放着不用：要靠草稿的技能事件判断，草稿的次数却对不上。两项都标了就不看草稿。
    draft = seen(raw_draft([deploy(X, [5, 3])], {X: (2, 1)}), *events)
    truth = raw_reference([deploy(X, [5, 3])], {X: 1})
    half = compare(draft.data, truth, PROTOCOL, releases={X: (1, None)})
    assert counts(half, "skill_usage") == {"silent_error": 1} and half["undetermined"] == 0
    assert compare(draft.data, truth, PROTOCOL, releases={X: (1, False)})["undetermined"] == 1


def test_release_labels_reach_the_result_and_the_summary_lists_undetermined(tmp_path):
    labelled = raw_reference([deploy(X, [5, 3])], {X: 1})
    note = {"operator": X, "releases": 1, "unused": False, "reason": "30 秒放了一次，之后没再就绪"}
    cases = prepare(write_manifest(tmp_path, [], labelled, releases=[note]), tmp_path / "videos", PROTOCOL)
    draft = raw_draft([deploy(X, [5, 3])], {X: (2, 1)}).data
    result = evaluate(cases, PROTOCOL, tmp_path / "out", fake_analyze({"s1": draft}), RESOURCES)
    assert result["samples"][0]["skill_releases"] == [note]
    assert result["undetermined"] == 1
    assert result["silent_errors"] == 0 and result["zero_silent_errors"] is True
    lines = summary_lines(result)
    assert any("未定" in line and "1 个" in line for line in lines)
    assert any(line.startswith(f"  s1 {X}：") and "清单标注" in line for line in lines)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"operator": Y}, Y),  # 没有部署的干员
        ({"releases": -1}, "releases"),
        ({"releases": True}, "releases"),
        ({"unused": "没有"}, "unused"),
        ({"unused": ...}, "null"),  # 少写一项：看不清也要写 null
        ({"reason": ""}, "reason"),
    ],
)
def test_wrong_release_label_is_rejected_before_running(tmp_path, change, message):
    note = {"operator": X, "releases": 1, "unused": False, "reason": "画面"} | change
    note = {k: v for k, v in note.items() if v is not ...}
    path = write_manifest(tmp_path, [], raw_reference([deploy(X, [5, 3])], {X: 1}), releases=[note])
    with pytest.raises(ManifestError, match=message):
        prepare(path, tmp_path / "videos", PROTOCOL)


def test_skill_usage_listed_as_an_item_counts_as_pending():
    # 和编译出的草稿一样：写下的是最高的候选（按看到的次数填的 1 好了就用），其余候选按把握依次排在后面。写下的值
    # 本身就对，列成待确认项仍按待确认计，不算对
    draft = raw_draft([deploy(X, [5, 3])], {X: 1})
    draft._add("/opers/0/skill_usage", "field", [{"value": 1, "confidence": None}, {"value": 2, "confidence": None}])
    truth = raw_reference([deploy(X, [5, 3]), act("Skill", name=X), act("Skill", name=X)], {X: 0})
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"pending_hit": 1}
    assert results(result, "Skill") == ["normalized", "normalized"]
    # 没有候选（用户自己填）时，候选里没有正确值，技能动作按漏掉计分。
    blank = raw_draft([deploy(X, [5, 3])], {X: None}).field("/opers/0/skill_usage")
    result = compare(blank.data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"pending_miss": 1}
    assert counts(result, "skill_action") == {"silent_error": 2}


MON3TR = "Mon3tr"


def test_retreat_matches_the_unit_and_preplaced_devices_by_tile():
    # 人写按名字撤召唤物，工具按格子撤；预先摆在地图上的装置两边都按格子撤。
    truth = raw_reference(
        [
            deploy("凯尔希", [5, 3]),
            deploy(MON3TR, [6, 3]),
            act("Retreat", name=MON3TR),
            act("Retreat", location=[2, 2]),
        ],
        {"凯尔希": 0},
    )
    actions = [deploy("凯尔希", [5, 3]), deploy(MON3TR, [6, 3]), act("Retreat", location=[6, 3])]
    draft = raw_draft([*actions, act("Retreat", location=[2, 2])], {"凯尔希": 0}, {1: "summon"})
    result = compare(draft.data, truth, PROTOCOL, units={MON3TR})
    assert counts(result, "retreat") == {"correct": 2}
    wrong_tile = raw_draft([*actions, act("Retreat", location=[2, 3])], {"凯尔希": 0}, {1: "summon"})
    result = compare(wrong_tile.data, truth, PROTOCOL, units={MON3TR})
    assert counts(result, "retreat") == {"correct": 1, "silent_error": 2}  # 撤错格子：多出一次，漏掉一次


PIECE = "棋子"


def piece_on_device(draft_tile: list[int], candidates: list[list[int]] | None) -> dict[str, Any]:
    """草稿把棋子部署在 draft_tile（candidates 不为 None 时部署格列为待确认项），之后按格子 [3, 2] 放技能；人写作业的
    棋子在 [4, 1]，[3, 2] 上是预先摆在地图上的装置，技能放给它。"""
    truth = raw_reference([deploy(PIECE, [4, 1]), act("Skill", location=[3, 2])], {})
    draft = raw_draft([deploy(PIECE, draft_tile), act("Skill", location=[3, 2])], {}, {0: "summon"})
    if candidates is not None:
        draft.field("/actions/0/location", *candidates)
    return compare(draft.data, truth, PROTOCOL, units={PIECE})


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [([[3, 2], [4, 1]], "pending_hit"), ([[3, 2], [0, 3]], "pending_miss")],
    ids=["候选里有人写的格子", "候选里没有人写的格子"],
)
def test_tile_skill_after_a_pending_deploy_tile_follows_the_corrected_tile(candidates, expected):
    # 部署格待确认、写下的是装置格：用户把部署格改对以后，按格子 [3, 2] 放的技能就是给装置的，和人写作业相同。
    result = piece_on_device([3, 2], candidates)
    assert counts(result, "skill_action") == {expected: 1}


def test_tile_skill_after_a_wrong_deploy_tile_not_listed_is_still_a_silent_error():
    assert counts(piece_on_device([3, 2], None), "skill_action") == {"silent_error": 2}


def test_tile_skill_after_a_pending_deploy_tile_with_an_unverifiable_reference_tile_is_pending_miss():
    # 人写作业的棋子格子参照无法核对（标签更正写了 null）：用户改了部署格以后它不在 [3, 2]，技能放给装置；正确的格子
    # 无从核对，计“待确认但候选中没有正确值”。
    truth = raw_reference([deploy(PIECE, None), act("Skill", location=[3, 2])], {})
    draft = raw_draft([deploy(PIECE, [3, 2]), act("Skill", location=[3, 2])], {}, {0: "summon"})
    draft.field("/actions/0/location", [3, 2], [4, 1])
    result = compare(draft.data, truth, PROTOCOL, units={PIECE}, unverifiable={"/actions/0/location"})
    assert counts(result, "skill_action") == {"pending_miss": 1}


def test_tile_skill_that_already_hits_the_pending_deploy_stays_correct():
    # 部署格待确认，写下的格子是对的；按这一格放的技能本来就给这个棋子，仍计正确。
    truth = raw_reference([deploy(PIECE, [4, 1]), act("Skill", location=[4, 1])], {})
    draft = raw_draft([deploy(PIECE, [4, 1]), act("Skill", location=[4, 1])], {}, {0: "summon"})
    draft.field("/actions/0/location", [4, 1], [3, 2])
    result = compare(draft.data, truth, PROTOCOL, units={PIECE})
    assert counts(result, "skill_action") == {"correct": 1}


def test_same_name_operator_and_summon_are_told_apart_by_role():
    # 干员 Mon3tr 和凯尔希的召唤物 Mon3tr 都在场上；人写撤的是写了职业的干员 Mon3tr。
    deploys = [deploy(MON3TR, [4, 4], role="Warrior"), deploy("凯尔希", [5, 3]), deploy(MON3TR, [6, 3])]
    truth = raw_reference([*deploys, act("Retreat", name=MON3TR, role="warrior")], {MON3TR: 0, "凯尔希": 0})
    kinds = {2: "summon"}
    for target, expected in (
        ({"name": MON3TR, "role": "Warrior"}, {"correct": 1}),
        ({"location": [4, 4]}, {"correct": 1}),
        ({"name": MON3TR}, {"silent_error": 2}),  # 不写职业：按召唤物撤
        ({"location": [6, 3]}, {"silent_error": 2}),
    ):
        draft = raw_draft([*deploys, act("Retreat", **target)], {MON3TR: 0, "凯尔希": 0}, kinds)
        result = compare(draft.data, truth, PROTOCOL, units={MON3TR})
        assert counts(result, "retreat") == expected, target


def test_bullet_time_is_matched_by_the_action_it_precedes():
    truth = raw_reference(
        [deploy(X, [5, 3]), act("BulletTime", name=X), deploy(Y, [5, 5]), deploy("冻河", [4, 4])],
        {X: 0, Y: 0, "冻河": 0},
    )
    same = raw_draft(
        [deploy(X, [5, 3]), act("BulletTime", location=[5, 3]), deploy(Y, [5, 5]), deploy("冻河", [4, 4])],
        {X: 0, Y: 0, "冻河": 0},
    )
    assert counts(compare(same.data, truth, PROTOCOL), "bullet_time") == {"correct": 1}
    moved = raw_draft(
        [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("BulletTime", name=X), deploy("冻河", [4, 4])],
        {X: 0, Y: 0, "冻河": 0},
    )
    result = compare(moved.data, truth, PROTOCOL)
    assert counts(result, "bullet_time") == {"silent_error": 2}
    # 写错位置的子弹时间带删除候选、原位置（德克萨斯的部署之前）列了核对项时，两项都能纠正。
    result = compare(moved.delete_candidate(2).review(1).data, truth, PROTOCOL)
    assert counts(result, "bullet_time") == {"pending_hit": 2}


@pytest.mark.parametrize("checked", [True, False], ids=["间隙里有核对项", "间隙里没有核对项"])
def test_missing_skill_action_is_skipped_and_later_actions_still_align(checked):
    truth = raw_reference(
        [deploy(X, [5, 3]), act("Skill", name=X, kills=3), deploy(Y, [5, 5]), act("Retreat", name=X)], {X: 0, Y: 0}
    )
    draft = raw_draft([deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Retreat", name=X)], {X: 0, Y: 0})
    if checked:
        draft.review(1)
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_action") == ({"pending_hit": 1} if checked else {"silent_error": 1})
    assert counts(result, "retreat") == {"correct": 1}
    assert counts(result, "order") == {"correct": 1}


@pytest.mark.parametrize("deletable", [True, False], ids=["有删除候选", "没有删除候选"])
def test_extra_skill_action_counts_by_its_delete_candidate(deletable):
    truth = raw_reference([deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", name=Y)], {X: 0, Y: 0})
    draft = raw_draft([deploy(X, [5, 3]), act("Skill", name=X), deploy(Y, [5, 5]), act("Skill", name=Y)], {X: 0, Y: 0})
    if deletable:
        draft.delete_candidate(1)
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "skill_action") == {"correct": 1, ("pending_hit" if deletable else "silent_error"): 1}
    assert counts(result, "skill_usage") == {"correct": 2}


def test_immediate_or_timed_is_only_recorded():
    # 人写的部署、技能都带时机条件，工具写成即时动作，先后也不同：只记录，不算静默错误。
    truth = raw_reference(
        [deploy(X, [5, 3]), deploy(Y, [5, 5], kills=10), act("Skill", name=X, cost_changes=5, pre_delay=300)],
        {X: 0, Y: 0},
    )
    draft = raw_draft([deploy(X, [5, 3]), act("Skill", name=X), deploy(Y, [5, 5])], {X: 0, Y: 0})
    result = compare(draft.data, truth, PROTOCOL)
    assert sum(c["silent_error"] for c in result["fields"].values()) == 0
    assert result["positions"][1]["timing"] == {"tool": "immediate", "reference": "timed"}
    assert result["timing"] == {"matched": 3, "immediate_vs_timed": 2, "reordered": 1}
    assert result["action_positions"][0]["note"]


def test_other_action_types_are_only_counted():
    truth = raw_reference([act("SpeedUp"), deploy(X, [5, 3]), act("Output", doc="字幕"), act("SkillDaemon")], {X: 0})
    result = compare(raw_draft([act("SpeedUp"), deploy(X, [5, 3]), act("SkillDaemon")], {X: 0}).data, truth, PROTOCOL)
    assert result["other_actions"] == {
        "tool": {"SkillDaemon": 1, "SpeedUp": 1},
        "reference": {"Output": 1, "SkillDaemon": 1, "SpeedUp": 1},
    }
    assert sum(c["silent_error"] for c in result["fields"].values()) == 0


GROUP_COPILOT = {
    "stage_name": "act56side_ex04",
    "opers": [{"name": X, "skill": 1, "skill_usage": 0}],
    "groups": [
        {"name": "任意群奶", "opers": [{"name": "夜莺", "skill": 3, "skill_usage": 1}, {"name": "白面鸮", "skill": 2}]}
    ],
    "actions": [
        deploy(X, [5, 3]),
        deploy("任意群奶", [5, 5]),
        act("Skill", name="任意群奶"),
    ],
}


def test_operator_group_becomes_comparable_after_label_correction(tmp_path):
    with pytest.raises(ManifestError, match="干员组"):
        prepare(write_manifest(tmp_path, [], GROUP_COPILOT), tmp_path / "videos", PROTOCOL)
    # 只更正部署、技能动作还写着干员组时仍不能比较。
    fix_deploy = [{"pointer": "/actions/1/name", "value": "夜莺", "reason": "视频里部署的是夜莺"}]
    with pytest.raises(ManifestError, match="干员组"):
        prepare(write_manifest(tmp_path, fix_deploy, GROUP_COPILOT), tmp_path / "videos", PROTOCOL)
    fixes = [*fix_deploy, {"pointer": "/actions/2/name", "value": "夜莺", "reason": "开技能的是夜莺"}]
    cases = prepare(write_manifest(tmp_path, fixes, GROUP_COPILOT), tmp_path / "videos", PROTOCOL)
    # 夜莺的几技能（3）和技能用法（好了就用）取自干员组里的条目。
    draft = raw_draft([deploy(X, [5, 3]), deploy("夜莺", [5, 5])], {X: 0, "夜莺": 1})
    draft.data["copilot"]["opers"][1]["skill"] = 3
    result = evaluate(cases, PROTOCOL, tmp_path / "out", fake_analyze({"s1": draft.data}), RESOURCES)
    sample_result = result["samples"][0]
    assert counts(sample_result, "skill") == {"correct": 2}
    assert counts(sample_result, "skill_usage") == {"correct": 2}
    assert results(sample_result, "Skill") == ["normalized"]
    assert result["zero_silent_errors"] is True


def test_pending_share_of_actions_is_reported_per_battle(tmp_path):
    # 草稿 4 个动作（倍速、两次部署、摆完挂机），其中 1 个字段列为待确认项。
    draft = Draft(A, B).field("/actions/2/direction", "Right", "Up")
    case = Case(sample("s1"), tmp_path / "s1.mp4", reference(A, B))
    result = evaluate([case], PROTOCOL, tmp_path / "out", fake_analyze({"s1": draft.data}), RESOURCES)
    assert result["samples"][0]["pending_ratio"] == pytest.approx(1 / 4)
    lines = summary_lines(result)
    assert any("待确认项占动作数的比例" in line and "25%" in line for line in lines)
    assert any("s1：1/4（25%）" in line for line in lines)


# 待确认目标配对的边界情况。


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [((X,), {"silent_error": 2}), ((X, Y), {"pending_hit": 1})],
    ids=["候选里没有正确目标", "候选里有正确目标"],
)
def test_pending_skill_target_counts_once_by_its_candidates(candidates, expected):
    # 候选里没有 Y、名字和格子也都对不上：不配成一对，草稿多出一次、参照漏掉一次
    truth = raw_reference([deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", name=Y)], {X: 0, Y: 0})
    draft = raw_draft([deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", name=X)], {X: 0, Y: 0})
    result = compare(draft.field("/actions/2/name", *candidates).data, truth, PROTOCOL)
    assert counts(result, "skill_action") == expected


@pytest.mark.parametrize("kind", ["Retreat", "Skill"])
@pytest.mark.parametrize(
    ("deploys", "candidates", "expected"),
    [
        # 草稿对 Y、参照对 X，候选里没有 X 的格子：对象对不上，一多一漏
        ([(X, [5, 3]), (Y, [5, 5])], [[5, 5], [4, 4]], [(2, None, "silent_error"), (None, 2, "silent_error")]),
        # 两边都放了两个 X，草稿对的是另一个 X：名字对得上，配成一对，候选里没有正确的单位
        ([(X, [5, 3]), (X, [5, 5])], [[5, 5], [4, 4]], [(2, 2, "pending_miss")]),
        # 参照的格子在候选里
        ([(X, [5, 3]), (Y, [5, 5])], [[5, 5], [5, 3]], [(2, 2, "pending_hit")]),
    ],
    ids=["对象对不上", "同名的另一个单位", "格子在候选里"],
)
def test_pending_target_pairs_only_when_the_name_or_tile_matches(kind, deploys, candidates, expected):
    units = [deploy(name, tile) for name, tile in deploys]
    usages = {name: 0 for name, _ in deploys}
    truth = raw_reference([*units, act(kind, location=[5, 3])], usages)
    draft = raw_draft([*units, act(kind, location=[5, 5])], usages).field("/actions/2/location", *candidates)
    result = compare(draft.data, truth, PROTOCOL)
    found = [(p["tool_action"], p["reference_action"], p["result"]) for p in result["action_positions"]]
    assert sorted((p for p in found if p[2] != "normalized"), key=str) == expected


def test_bullet_time_on_another_unit_is_not_paired():
    # 两边的子弹时间都写在冻河的部署之前，但点开的单位不同
    units = [deploy(X, [5, 3]), deploy(Y, [5, 5])]
    usages = {X: 0, Y: 0, "冻河": 0}
    truth = raw_reference([*units, act("BulletTime", name=X), deploy("冻河", [4, 4])], usages)
    other = raw_draft([*units, act("BulletTime", name=Y), deploy("冻河", [4, 4])], usages)
    assert counts(compare(other.data, truth, PROTOCOL), "bullet_time") == {"silent_error": 2}
    same = raw_draft([*units, act("BulletTime", location=[5, 3]), deploy("冻河", [4, 4])], usages)
    assert counts(compare(same.data, truth, PROTOCOL), "bullet_time") == {"correct": 1}
    # 草稿写的是 Y，名字列为待确认项、候选里有 X：只在候选里命中，计待确认·有正确值
    asked = raw_draft([*units, act("BulletTime", name=Y), deploy("冻河", [4, 4])], usages).field(
        "/actions/2/name", Y, X
    )
    assert counts(compare(asked.data, truth, PROTOCOL), "bullet_time") == {"pending_hit": 1}


FOLLOWING = [
    (act("Retreat", name=X), "retreat"),
    (act("Skill", name=X), "skill_action"),
    (deploy("冻河", [4, 4]), "order"),
]


@pytest.mark.parametrize(("following", "field"), FOLLOWING, ids=["撤退", "技能", "部署"])
@pytest.mark.parametrize("deletable", [True, False], ids=["后面的动作有删除候选", "后面的动作没有删除候选"])
def test_extra_bullet_time_goes_with_the_deletable_action_after_it(following, field, deletable):
    # 定稿删除一个动作时，写在它前面的子弹时间跟着删除：后面的动作也是多出时，删掉它就连子弹时间一起纠正
    truth = raw_reference([deploy(X, [5, 3]), deploy(Y, [5, 5])], {X: 0, Y: 0})
    draft = raw_draft(
        [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("BulletTime", name=X), following], {X: 0, Y: 0, "冻河": 0}
    )
    draft.data["bullet_times"] = [{"pointer": "/actions/2", "next": "/actions/3", "message": "合成"}]
    if deletable:
        draft.delete_candidate(3)
    result = compare(draft.data, truth, PROTOCOL)
    expected = "pending_hit" if deletable else "silent_error"
    assert counts(result, field) == {expected: 1}
    assert counts(result, "bullet_time") == {expected: 1}


@pytest.mark.parametrize(
    ("following", "field", "paired"),
    [(*f, r) for f, r in zip(FOLLOWING, ["correct", "correct", "pending_hit"], strict=True)],
    ids=["撤退", "技能", "部署"],
)
def test_extra_bullet_time_stays_wrong_when_the_action_after_it_should_be_kept(following, field, paired):
    # 后面的动作和人写作业对应上了，该保留：选“删除”会把它一起删错，没有哪个选项能纠正多出的子弹时间
    truth = raw_reference([deploy(X, [5, 3]), deploy(Y, [5, 5]), following], {X: 0, Y: 0, "冻河": 0})
    draft = raw_draft(
        [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("BulletTime", name=X), following], {X: 0, Y: 0, "冻河": 0}
    ).delete_candidate(3)
    draft.data["bullet_times"] = [{"pointer": "/actions/2", "next": "/actions/3", "message": "合成"}]
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, field) == {paired: 1}
    assert counts(result, "bullet_time") == {"silent_error": 1}


def test_dropping_a_mismatched_placeholder_keeps_the_exact_matches():
    # 参照：技能 Y → 子弹时间 X → 技能 X → 部署冻河；草稿：技能 X（待确认，候选只有 X）→ 部署冻河 → 子弹时间 X → 技能 X。
    # 第一次技能 X 和参照的技能 Y 对象对不上，不占位；最后那次技能 X 仍和参照的技能 X 对应，子弹时间跟着对上
    units = [deploy(X, [5, 3]), deploy(Y, [5, 5])]
    usages = {X: 0, Y: 0, "冻河": 0}
    truth = raw_reference(
        [*units, act("Skill", name=Y), act("BulletTime", name=X), act("Skill", name=X), deploy("冻河", [4, 4])], usages
    )
    draft = raw_draft(
        [*units, act("Skill", name=X), deploy("冻河", [4, 4]), act("BulletTime", name=X), act("Skill", name=X)], usages
    ).field("/actions/2/name", X)
    result = compare(draft.data, truth, PROTOCOL)
    paired = [(p["tool_action"], p["reference_action"], p["result"]) for p in result["action_positions"]]
    assert (5, 4, "correct") in paired and (2, None, "silent_error") in paired and (None, 2, "silent_error") in paired
    assert counts(result, "bullet_time") == {"correct": 1}


def test_deletable_one_of_two_same_target_skills_is_the_extra_one():
    truth = raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 0})
    draft = raw_draft([deploy(X, [5, 3]), act("Skill", name=X), act("Skill", name=X)], {X: 0}).delete_candidate(1)
    assert counts(compare(draft.data, truth, PROTOCOL), "skill_action") == {"correct": 1, "pending_hit": 1}


def test_summon_named_in_a_retreat_is_classed_like_its_deploy():
    # 名字既不在干员表也不在 units 里：部署和按名字的撤退用同一套类别规则，都是召唤物或装置。
    truth = raw_reference(
        [deploy("凯尔希", [5, 3]), deploy(MON3TR, [6, 3]), act("Retreat", name=MON3TR)], {"凯尔希": 0}
    )
    draft = raw_draft(
        [deploy("凯尔希", [5, 3]), deploy(MON3TR, [6, 3]), act("Retreat", location=[6, 3])],
        {"凯尔希": 0},
        {1: "summon"},
    )
    assert counts(compare(draft.data, truth, PROTOCOL, units=set()), "retreat") == {"correct": 1}


def test_switching_auto_off_is_not_the_same_skill_usage():
    # 人写：开局好了就用，之后用技能用法动作关掉；工具：一直好了就用。
    truth = raw_reference([deploy(X, [5, 3]), act("SkillUsage", name=X, skill_usage=0)], {X: 1})
    result = compare(raw_draft([deploy(X, [5, 3])], {X: 1}).data, truth, PROTOCOL)
    assert counts(result, "skill_usage") == {"silent_error": 1}


def test_skill_by_name_follows_the_name_not_the_deploy_pairing():
    # 部署名字待确认（写 Y，候选含正确的 X），之后的技能动作写的仍是 Y：用户选了 X 以后技能放错人，不能算正确。
    truth = raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 0})
    draft = raw_draft([deploy(Y, [5, 3]), act("Skill", name=Y)], {Y: 0}).field("/actions/0/name", Y, X)
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "operator") == {"pending_hit": 1}
    assert counts(result, "skill_action") == {"silent_error": 2}


def test_deleted_deploy_is_not_on_the_field():
    # 草稿：带删除候选的重复部署 X@[5,3]，再部署 X@[6,3]，按名字撤 X；人写：只部署 X@[6,3]，按格子撤。
    truth = raw_reference([deploy(X, [6, 3]), act("Retreat", location=[6, 3])], {X: 0})
    draft = raw_draft([deploy(X, [5, 3]), deploy(X, [6, 3]), act("Retreat", name=X)], {X: 0}).delete_candidate(0)
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "order") == {"pending_hit": 1}
    assert counts(result, "retreat") == {"correct": 1}


def test_review_item_in_a_crossed_gap_does_not_cover_a_missing_skill():
    # 人写：部署 X、Y → 技能 X → 技能 Y → 撤退 Y；草稿：部署 X、Y → 撤退 Y → 技能 X，核对项在技能 X 之前。
    truth = raw_reference(
        [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", name=X), act("Skill", name=Y), act("Retreat", name=Y)],
        {X: 0, Y: 0},
    )
    draft = raw_draft(
        [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Retreat", name=Y), act("Skill", name=X)], {X: 0, Y: 0}
    ).review(3)
    assert counts(compare(draft.data, truth, PROTOCOL), "skill_action") == {"correct": 1, "silent_error": 1}


@pytest.mark.parametrize("swap", [False, True], ids=["组的原有先后", "组的先后对调"])
def test_operator_in_two_groups_with_different_settings_cannot_be_compared(swap):
    groups = [
        {"name": "G1", "opers": [{"name": X, "skill": 1, "skill_usage": 0}, {"name": Y, "skill": 1}]},
        {"name": "G2", "opers": [{"name": X, "skill": 3, "skill_usage": 0}, {"name": "冻河", "skill": 1}]},
    ]
    if swap:
        groups.reverse()
    # 标签更正以后：G1 那一位实际上场的是 Y，G2 那一位是 X；X 取哪一组的条目定不下来，两种组序都拒绝比较。
    corrected = {"stage_name": "act56side_ex04", "opers": [], "groups": groups, "actions": [deploy(Y, [5, 5])]}
    reference_deploys(corrected, PROTOCOL)
    corrected["actions"].append(deploy(X, [5, 3]))
    with pytest.raises(InvalidReference, match="几个干员组"):
        reference_deploys(corrected, PROTOCOL)
    # 把实际上场的那一条写进干员表以后可以比较，结果与组的先后无关。
    corrected["opers"] = [{"name": X, "skill": 3, "skill_usage": 0}]
    assert [d.skill for d in reference_deploys(corrected, PROTOCOL)] == [1, 3]


# 自动触发和被动技能：MAA 只点手动技能的按钮，技能用法写什么都一样。self_triggered 的取值由 self_triggered_skills 读出。


@pytest.mark.parametrize(("written", "reference_usage"), [(0, 1), (1, 0), ((2, 1), 0), (3, 1)])
def test_self_triggered_skill_usage_is_the_same_whatever_is_written(written, reference_usage):
    draft = raw_draft([deploy(X, [5, 3])], {X: written})
    truth = raw_reference([deploy(X, [5, 3])], {X: reference_usage})
    result = compare(draft.data, truth, PROTOCOL, self_triggered={X: {1}})
    assert counts(result, "skill_usage") == {"correct": 1}
    assert result["skill_usage"][0]["note"]
    # 手动技能照旧按释放效果比较。
    assert counts(compare(draft.data, truth, PROTOCOL), "skill_usage") == {"silent_error": 1}


def test_skill_actions_on_a_self_triggered_skill_are_folded_into_skill_usage():
    # 人写作业对自动技能也写了技能动作：MAA 不会点它，归入技能用法，不按漏掉计分。
    draft = raw_draft([deploy(X, [5, 3])], {X: 0})
    truth = raw_reference([deploy(X, [5, 3]), act("Skill", name=X), act("Skill", name=X)], {X: 0})
    result = compare(draft.data, truth, PROTOCOL, self_triggered={X: {1}})
    assert counts(result, "skill_usage") == {"correct": 1}
    assert counts(result, "skill_action") == {}
    assert results(result, "Skill") == ["normalized", "normalized"]


def test_self_triggered_rule_needs_both_sides_on_that_skill():
    # 人写作业用的二技能是自动技能，草稿写成一技能（手动）：几技能计静默错误，技能用法按写下的值照常比较。
    draft = raw_draft([deploy(X, [5, 3])], {X: 0})
    truth = raw_reference([deploy(X, [5, 3])], {X: 1})
    truth["opers"][0]["skill"] = 2
    result = compare(draft.data, truth, PROTOCOL, self_triggered={X: {2}})
    assert counts(result, "skill") == {"silent_error": 1}
    assert counts(result, "skill_usage") == {"silent_error": 1}
    # 技能用法列为待确认项时，候选怎么选都一样，计“待确认且候选中有正确值”。
    pending = raw_draft([deploy(X, [5, 3])], {X: None}).field("/opers/0/skill_usage")
    result = compare(pending.data, raw_reference([deploy(X, [5, 3])], {X: 1}), PROTOCOL, self_triggered={X: {1}})
    assert counts(result, "skill_usage") == {"pending_hit": 1}


@pytest.fixture
def trigger_res(fake):
    maa, gamedata = maa_files("v1"), gamedata_files("v1")
    battle = json.loads(maa[up.BATTLE_DATA])
    chars, skills = json.loads(gamedata[up.CHARACTER_TABLE]), json.loads(gamedata[up.SKILL_TABLE])
    forms = {
        "char_900_trig": ("三种技能", ["MANUAL", "AUTO", "PASSIVE"]),
        "char_901_mixa": ("两种形态", ["AUTO", "AUTO"]),
        "char_902_mixb": ("两种形态", ["MANUAL", "AUTO"]),
    }
    for char_id, (name, types) in forms.items():
        ids = [f"sk_{char_id}_{n}" for n in range(len(types))]
        skills.update({s: {"levels": [{"name": s, "skillType": t}]} for s, t in zip(ids, types, strict=True)})
        battle["chars"][char_id] = {"name": name, "position": "MELEE", "profession": "TANK", "rangeId": ["cross"] * 3}
        chars[char_id] = {"name": name, "skills": [{"skillId": s} for s in ids], "phases": _phases(), "talents": []}
    battle["ranges"].update(cross=CROSS)
    maa[up.BATTLE_DATA] = json.dumps(battle).encode()
    gamedata[up.CHARACTER_TABLE] = json.dumps(chars).encode()
    gamedata[up.SKILL_TABLE] = json.dumps(skills).encode()
    return open_resources(fake.publish(MAA, maa), fake.publish(GAMEDATA, gamedata))


def test_self_triggered_skills_are_read_from_the_skill_type(trigger_res):
    copilot = reference(("三种技能", [4, 4], "Up"), ("两种形态", [3, 3], "Up"), ("新干员", [2, 2], "Up"))
    # 自动和被动都算；同名形态里有一个是手动的那一位不算。
    assert self_triggered_skills(trigger_res, copilot) == {"三种技能": {2, 3}, "两种形态": {2}}


def test_self_triggered_skills_only_need_the_public_trigger():
    # 只有资源层的公开查询，没有内部的技能表。
    skills = [SimpleNamespace(trigger=t) for t in (SkillTrigger.MANUAL, SkillTrigger.AUTO, SkillTrigger.PASSIVE)]
    res = SimpleNamespace(operators=lambda name: [SimpleNamespace(char_id=name)], skills=lambda char_id: skills)
    assert self_triggered_skills(res, reference(A)) == {"塔露拉": {2, 3}}


MOVED = "凯尔希·思衡托"


def moved_actions(tile: list[int]) -> list[dict[str, Any]]:
    return [deploy(MOVED, [5, 3]), act("SetUnitLocation", name=MOVED, location=tile), act("Skill", name=MOVED)]


@pytest.mark.parametrize(("tool_tile", "expected"), [([1, 4], {"correct": 1}), ([2, 4], {"silent_error": 1})])
def test_set_unit_location_compares_the_unit_and_the_tile(tool_tile, expected):
    truth = raw_reference(moved_actions([1, 4]), {MOVED: 0})
    result = compare(raw_draft(moved_actions(tool_tile), {MOVED: 0}).data, truth, PROTOCOL)
    assert counts(result, "set_unit_location") == expected
    # 之后按名字写的技能目标按改过的格子认定，两边是同一个单位
    assert counts(result, "skill_action") == {"correct": 1}


def test_set_unit_location_left_out_of_the_draft_is_missing():
    truth = raw_reference(moved_actions([1, 4]), {MOVED: 0})
    draft = raw_draft([deploy(MOVED, [5, 3]), act("Skill", name=MOVED)], {MOVED: 0})
    result = compare(draft.data, truth, PROTOCOL)
    assert counts(result, "set_unit_location") == {"silent_error": 1}
    assert counts(result, "skill_action") == {"correct": 1}


def test_pending_tile_of_a_set_unit_location_counts_by_its_candidates():
    truth = raw_reference(moved_actions([1, 4]), {MOVED: 0})
    draft = raw_draft(moved_actions([5, 3]), {MOVED: 0}).field("/actions/1/location", [5, 3], [1, 4])
    assert counts(compare(draft.data, truth, PROTOCOL), "set_unit_location") == {"pending_hit": 1}


def test_skill_action_marked_as_a_stop_is_not_a_release():
    # 人写：不自动，放了一次技能，之后按 STOP 提前结束；工具没写提前结束，写的是好了就用仅一次。
    truth = raw_reference([deploy(X, [5, 3]), act("Skill", name=X), act("Skill", name=X)], {X: 0})
    draft = raw_draft([deploy(X, [5, 3])], {X: (2, 1)})
    unmarked = compare(draft.data, truth, PROTOCOL)
    assert counts(unmarked, "skill_usage") == {"silent_error": 1}  # 提前结束被当成第二次释放
    marked = compare(draft.data, truth, PROTOCOL, stops={2})
    assert counts(marked, "skill_usage") == {"correct": 1}
    assert counts(marked, "skill_action") == {"silent_error": 1}  # 漏写的提前结束照常按目标计分
    # 工具写出的提前结束（草稿的 skill_stops）同样不算释放，只和人写的提前结束对应
    draft = raw_draft([deploy(X, [5, 3]), act("Skill", name=X)], {X: (2, 1)})
    draft.data["skill_stops"] = ["/actions/1"]
    both = compare(draft.data, truth, PROTOCOL, stops={2})
    assert counts(both, "skill_usage") == {"correct": 1} and counts(both, "skill_action") == {"correct": 1}
    assert [(p["tool_action"], p["reference_action"]) for p in both["action_positions"]] == [(1, 2), (None, 1)]


def test_stop_annotation_must_point_at_a_skill_action(tmp_path):
    labelled = raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 0})
    stops = [{"action": 1, "reason": "画面上技能按钮显示 STOP"}]
    (case,) = prepare(write_manifest(tmp_path, [], labelled, stops), tmp_path / "videos", PROTOCOL)
    assert case.sample.skill_stops == {1}
    with pytest.raises(ManifestError, match="/actions/0 不是技能动作"):
        prepare(
            write_manifest(tmp_path, [], labelled, [{"action": 0, "reason": "错位"}]), tmp_path / "videos", PROTOCOL
        )


# ---- 难度 ----


def level(value: Any, *candidates: int) -> Draft:
    """部署一次塔露拉的草稿，难度写 value；给了 candidates 时列为待确认项。"""
    draft = Draft(A)
    draft.data["copilot"]["difficulty"] = value
    return draft.field("/difficulty", *candidates) if candidates else draft


def scored(
    tmp_path: Path, draft: Draft, corrections: list[dict[str, Any]], labelled: dict[str, Any], **options: Any
) -> dict[str, Any]:
    """清单带 corrections 时，走完整的清单读取和评估。"""
    cases = prepare(write_manifest(tmp_path, corrections, labelled), tmp_path / "videos", PROTOCOL, **options)
    return evaluate(cases, PROTOCOL, tmp_path / "out", fake_analyze({"s1": draft.data}), RESOURCES)


@pytest.mark.parametrize(
    ("draft", "played", "expected"),
    [
        (level(2), 2, "correct"),
        (level(1), 2, "silent_error"),
        (level(2, 2, 1), 1, "pending_hit"),
        (level(2, 2), 1, "pending_miss"),
        (level(3), 1, "silent_error"),  # 兼容：这一局只证明了一种难度
        (level(3, 3), 2, "pending_miss"),
        (level(None), 1, "silent_error"),
    ],
    ids=["对", "错", "候选有", "候选没有", "兼容", "候选只有兼容", "没写"],
)
def test_labelled_difficulty_is_scored_in_the_four_categories(tmp_path, draft, played, expected):
    label = {"pointer": "/difficulty", "value": played, "reason": "开战前画面"}
    result = scored(tmp_path, draft, [label], reference(A))
    assert {c: n for c, n in result["totals"]["difficulty"].items() if n} == {expected: 1}
    assert result["silent_errors"] == (expected == "silent_error")
    tool = draft.data["copilot"]["difficulty"]
    assert result["samples"][0]["difficulty"] == {"tool": tool, "reference": played, "result": expected}


@pytest.mark.parametrize("marked", [False, True], ids=["没标", "无法核对"])
def test_difficulty_without_a_label_is_not_compared(tmp_path, marked):
    # 人写作业自己写的难度没有核对过，不拿来比较。
    marks = [{"pointer": "/difficulty", "value": None, "reason": "没拍到开战前画面"}] if marked else []
    result = scored(tmp_path, level(2), marks, reference(A) | {"difficulty": 1})
    assert not any(result["totals"]["difficulty"].values()) and result["silent_errors"] == 0
    assert result["samples"][0]["difficulty"]["result"] == "not_compared"
    assert result["reference_unverifiable"]["difficulty"] == marked


@pytest.mark.parametrize("value", [0, 3, True, "突袭"])
def test_difficulty_label_must_be_the_one_that_was_played(tmp_path, value):
    path = write_manifest(tmp_path, [{"pointer": "/difficulty", "value": value, "reason": "画面"}])
    with pytest.raises(ManifestError, match="难度"):
        prepare(path, tmp_path / "videos", PROTOCOL)


# ---- 部署顺序拆开计数 ----


D = ("新约能天使", [1, 1], "Up")


@pytest.mark.parametrize(
    ("draft", "truth", "expected"),
    [
        (Draft(A, B), (A, B), {"reordered": {"correct": 1}}),
        (Draft(A, C), (A, B, C), {"missing": {"silent_error": 1}}),
        (Draft(A, C).review(2), (A, B, C), {"missing": {"pending_hit": 1}}),
        (Draft(A, C, B), (A, B), {"extra": {"silent_error": 1}}),
        (Draft(A, C, B).deletable(1), (A, B), {"extra": {"pending_hit": 1}}),
        (Draft(B, A), (A, B), {"reordered": {"silent_error": 1}}),
        (unread(Draft(A, B), 1), (A, B), {"reordered": {"pending_miss": 1}}),
        # 又多了一次，又换了序：换序的那次在两边各记一项，都算先后，不算漏掉或多出
        (Draft(B, A, C, D), (A, B, C), {"extra": {"silent_error": 1}, "reordered": {"silent_error": 2}}),
        # 名字相同、格子不同的不是同一次部署
        (
            Draft((A[0], [9, 9], "Up"), B, C, D),
            (B, A, C),
            {"missing": {"silent_error": 1}, "extra": {"silent_error": 2}},
        ),
    ],
    ids=["一致", "漏掉", "漏掉有核对项", "多出", "多出可删", "只换序", "没读出名字", "多出加换序", "漏掉加多出"],
)
def test_order_is_split_by_cause_without_counting_twice(tmp_path, draft, truth, expected):
    result = scored(tmp_path, draft, [], reference(*truth))
    split = {part: {c: n for c, n in got.items() if n} for part, got in result["order_breakdown"].items()}
    assert {part: got for part, got in split.items() if got} == expected
    assert result["samples"][0]["order_breakdown"] == result["order_breakdown"]
    for category, count in result["totals"]["order"].items():
        assert count == sum(got[category] for got in result["order_breakdown"].values())
    assert "order_breakdown" not in result["totals"]
    assert result["silent_errors"] == sum(got["silent_error"] for got in result["totals"].values())


def test_scoring_an_existing_draft_equals_the_full_evaluation(tmp_path):
    # 已有草稿打分：换掉分析步骤，从上一次评估的输出目录取草稿。
    marks = [{"pointer": "/difficulty", "value": 1, "reason": "画面"}, null("/actions/2/name")]
    cases = prepare(write_manifest(tmp_path, marks, reference(A, B, C)), tmp_path / "videos", PROTOCOL)
    draft = Draft(A, (D[0], *B[1:]), C)
    draft.data["copilot"]["difficulty"] = 2
    full = evaluate(cases, PROTOCOL, tmp_path / "full", fake_analyze({"s1": draft.data}), RESOURCES)

    def existing(sample: Sample, video: Path, out: Path) -> tuple[int, str]:
        out.mkdir(parents=True)
        (out / "draft.json").write_bytes((tmp_path / "full/samples" / sample.id / "draft.json").read_bytes())
        return 0, ""

    assert full["silent_errors"] == 1
    assert evaluate(cases, PROTOCOL, tmp_path / "again", existing, RESOURCES) == full


# ---- 更多字段标为参照无法核对 ----


def blind(draft: Draft, truth: dict[str, Any], *pointers: str, **options: Any) -> dict[str, Any]:
    """把人写作业的 pointers 标为参照无法核对以后比较。"""
    corrections = tuple(manifest_module.Correction(p, None, "看不清") for p in pointers)
    marked = manifest_module.apply_corrections(truth, corrections)
    return compare(draft.data, marked, PROTOCOL, unverifiable=pointers, **options)


def unverifiable(result: dict[str, Any]) -> dict[str, int]:
    return {f: n for f, n in result["reference_unverifiable"].items() if n}


def silent(result: dict[str, Any]) -> dict[str, int]:
    return {f: got["silent_error"] for f, got in result["fields"].items() if got["silent_error"]}


def parts(result: dict[str, Any]) -> dict[str, dict[str, int]]:
    split = {part: {c: n for c, n in got.items() if n} for part, got in result["order_breakdown"].items()}
    return {part: got for part, got in split.items() if got}


def test_unverifiable_name_leaves_name_and_skill_out_but_not_the_rest():
    # 第 2 次部署看不清是谁：草稿写了别人、几技能也不同，都不算；格子和朝向照样比较，别的部署也照样比较。
    truth = reference(A, B, C)
    result = blind(Draft(A, D, C, skills={D[0]: 3}), truth, "/actions/2/name")
    assert unverifiable(result) == {"operator": 1}
    entry = result["positions"][1]
    assert entry["operator"]["result"] == entry["skill"]["result"] == "not_compared"
    assert entry["operator"]["reference"] is None and entry["operator"]["reference_kind"] is None
    assert silent(result) == {"location": 1, "direction": 1}
    assert counts(result, "operator") == counts(result, "skill") == {"correct": 2}
    assert parts(result) == {"reordered": {"correct": 1}}
    # 没标的第 3 次部署写错了人，仍是错的。
    wrong = blind(Draft(A, B, (D[0], *C[1:])), truth, "/actions/2/name")
    assert silent(wrong) == {"operator": 1}


@pytest.mark.parametrize(
    ("draft", "expected", "matched"),
    [
        (Draft(A, C), {"missing": {"silent_error": 1}}, [(1, 1), (2, 3)]),
        (Draft(A, B, D, C), {"extra": {"silent_error": 1}}, [(1, 1), (2, 2), (4, 3)]),
        # 数量相同：漏掉看不清的那次，又多出一次，后面的部署错了位
        (Draft(A, C, D), {"missing": {"silent_error": 1}, "extra": {"silent_error": 1}}, [(1, 1), (2, 3)]),
        (Draft(C, B, A), {"reordered": {"silent_error": 1}}, [(1, 1), (2, 2), (3, 3)]),
        # 两次都问要不要删，删哪次都说得通：不是静默错误
        (Draft(A, B, D, C).deletable(1).deletable(2), {"extra": {"pending_hit": 2}}, [(1, 1), (2, 2), (4, 3)]),
    ],
    ids=["漏掉", "多出", "漏掉加多出", "换序", "两次都可删"],
)
def test_missing_and_extra_deploys_show_around_an_unverifiable_name(draft, expected, matched):
    result = blind(draft, reference(A, B, C), "/actions/2/name")
    assert parts(result) == expected
    assert [(p["tool_action"], p["reference_action"]) for p in result["positions"]] == matched


def test_skills_of_an_unnamed_unit_follow_the_deploy():
    # 看不清名字的单位，人写作业按格子写技能；草稿按名字写。多出来的一次可能是人写作业里不知道是哪条的技能用法。
    truth = raw_reference([deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", location=[5, 5])], {X: 0, Y: 0})
    names = [act("Skill", name=Y)] * 2
    result = blind(raw_draft([deploy(X, [5, 3]), deploy(Y, [5, 5]), *names], {X: 0, Y: 1}), truth, "/actions/1/name")
    assert silent(result) == {}
    assert results(result, "Skill") == ["correct", "not_compared"]
    assert [(u["subject"], u["result"]) for u in result["skill_usage"]] == [(X, "correct"), (Y, "not_compared")]
    # 放给了看得清的塔露拉，仍是错的。
    wrong = raw_draft([deploy(X, [5, 3]), deploy(Y, [5, 5]), act("Skill", name=X)], {X: 0, Y: 0})
    assert silent(blind(wrong, truth, "/actions/1/name"))["skill_action"] == 2


def test_unverifiable_skill_is_counted_per_deploy_and_only_for_that_operator():
    truth = reference(A, B, A, skills={A[0]: 1, B[0]: 2})
    result = blind(Draft(A, B, A, skills={A[0]: 3, B[0]: 1}), truth, "/opers/0/skill")
    assert unverifiable(result) == {"skill": 2}
    assert counts(result, "skill") == {"silent_error": 1}  # 德克萨斯的没标
    assert counts(result, "operator") == {"correct": 3}


def test_usage_of_a_self_triggered_skill_is_left_out_when_the_skill_is_unverifiable():
    # 草稿写的 1 技能是自动触发，人写作业的几技能看不清：技能用法起不起作用不知道。人写作业里确实放过手动技能时照常比较。
    draft = raw_draft([deploy(X, [5, 3])], {X: 0})
    quiet = raw_reference([deploy(X, [5, 3])], {X: 1})
    result = blind(draft, quiet, "/opers/0/skill", self_triggered={X: {1}})
    assert silent(result) == {} and result["skill_usage"][0]["result"] == "not_compared"
    fired = raw_reference([deploy(X, [5, 3]), act("Skill", name=X)], {X: 1})
    assert silent(blind(draft, fired, "/opers/0/skill", self_triggered={X: {1}})) == {
        "skill_usage": 1,
        "skill_action": 1,
    }


def test_unverifiable_usage_action_marks_that_unit():
    actions = [deploy(X, [5, 3]), act("SkillUsage", name=X, skill_usage=1)]
    # 草稿写好了就用仅一次：不标时和人写作业不同，标了以后不比较，也不会拿 null 当成不自动来比。
    draft, truth = raw_draft(actions[:1], {X: (2, 1)}), raw_reference(actions, {X: 0})
    assert silent(blind(draft, truth)) == {"skill_usage": 1}
    result = blind(draft, truth, "/actions/1/skill_usage")
    assert [u["result"] for u in result["skill_usage"]] == ["not_compared"]
    assert counts(result, "skill_usage") == {} and unverifiable(result) == {"skill_usage": 1}


def test_mark_on_a_group_entry_that_is_not_used_is_rejected_when_the_used_one_omits_the_field(tmp_path):
    labelled = raw_reference([deploy(X, [5, 3])], {X: 0})
    del labelled["opers"][0]["skill_usage"]
    labelled["groups"] = [{"name": "组", "opers": [usage_entry(X, 1)]}]
    videos, wrong = tmp_path / "videos", "/groups/0/opers/0/skill_usage"
    with pytest.raises(ManifestError, match=wrong):
        prepare(write_manifest(tmp_path, [null(wrong)], labelled), videos, PROTOCOL)
    prepare(write_manifest(tmp_path, [null("/opers/0/skill_usage")], labelled), videos, PROTOCOL)


@pytest.mark.parametrize(
    ("target", "accepted"),
    [({"name": Y}, False), ({"name": "山"}, False), ({"location": [5, 5]}, False), ({"location": [4, 4]}, True)],
    ids=["没有技能", "没有部署过", "格子上的干员没有技能", "预先摆好的装置"],
)
def test_usage_action_mark_needs_a_unit_with_a_skill(tmp_path, target, accepted):
    actions = [deploy(X, [5, 3]), deploy(Y, [5, 5]), act("SkillUsage", **target, skill_usage=1)]
    labelled = raw_reference(actions, {X: 0, Y: 0, "山": 0})
    labelled["opers"][1]["skill"] = 0
    path = write_manifest(tmp_path, [null("/actions/2/skill_usage")], labelled)
    if accepted:
        prepare(path, tmp_path / "videos", PROTOCOL, skill_less=lambda _: {Y})
    else:
        with pytest.raises(ManifestError, match="/actions/2/skill_usage"):
            prepare(path, tmp_path / "videos", PROTOCOL, skill_less=lambda _: {Y})


def test_usage_action_mark_uses_the_unit_that_is_on_the_tile_at_that_time(tmp_path):
    # 没有技能的德克萨斯撤下以后，塔露拉挪到这一格：标的是塔露拉的技能用法。
    actions = [deploy(Y, [5, 3]), act("Retreat", name=Y), deploy(X, [5, 5])]
    actions += [act("SetUnitLocation", name=X, location=[5, 3]), act("SkillUsage", location=[5, 3], skill_usage=1)]
    labelled = raw_reference(actions, {X: 0, Y: 0})
    labelled["opers"][1]["skill"] = 0
    result = scored(
        tmp_path, raw_draft(actions[:4], {X: 0}), [null("/actions/4/skill_usage")], labelled, skill_less=lambda _: {Y}
    )
    assert [u["unit"] for u in result["samples"][0]["unchecked"]["units"]] == [X]
    assert result["totals"]["skill_usage"]["silent_error"] == 0


DEVICE, NEAR, FAR = "某装置", [5, 3], [5, 5]


ACTION_FIELDS = ("skill_action", "retreat", "bullet_time", "skill_usage", "set_unit_location")


def unchecked(result: dict[str, Any]) -> tuple[Any, int, int]:
    """（没有核对的单位，整局时是 "整局"；草稿、人写作业没有比较的动作数）。"""
    left = result["unchecked"]
    units = "整局" if left["battle"] else [u["unit"] for u in left["units"]]
    return units, *(sum(left["actions"][side].values()) for side in ("tool", "reference"))


@pytest.mark.parametrize(
    ("pointers", "units"),
    [
        (["/actions/2/location"], [X]),
        (["/actions/3/location"], [X]),
        (["/actions/4/location"], [X]),
        (["/opers/0/skill_usage"], [X]),
        (["/actions/2/name"], "整局"),
        (["/actions/5/location"], "整局"),  # 本来就只写着格子
    ],
    ids=["子弹时间", "技能动作", "撤退", "技能用法", "不知道是谁", "只写格子"],
)
def test_marked_action_or_usage_leaves_the_whole_unit_out(pointers, units):
    # 塔露拉的技能动作、撤退、子弹时间和技能用法全写错了，德克萨斯漏了一次技能：只有没标的单位照常报错。
    deploys = [deploy(X, NEAR), deploy(Y, FAR)]
    act_of_y = act("Skill", location=FAR)
    truth = raw_reference(
        [*deploys, act("BulletTime", name=X), act("Skill", name=X), act("Retreat", name=X), act_of_y], {X: 0, Y: 0}
    )
    draft = raw_draft([*deploys, act("Skill", name=X), act("Skill", name=X)], {X: (2, 3), Y: 0})
    result = blind(draft, truth, *pointers)
    whole = units == "整局"
    assert silent(result) == ({} if whole else {"skill_action": 1})
    assert unchecked(result) == (units, 2, 4 if whole else 3)
    assert {u["subject"]: u["result"] for u in result["skill_usage"]} == {
        X: "not_compared",
        Y: "not_compared" if whole else "correct",
    }
    assert result["unchecked"]["skill_usage"] == (2 if whole else 1)
    # 没有比较的动作逐条列出，带下标和说明；别的动作和不标时一样
    rows = [p for p in result["action_positions"] if p["result"] == "not_compared"]
    assert {p["tool_action"] for p in rows} == {2, 3, None} and all(p["note"] for p in rows)
    assert counts(result, "operator") == {"correct": 2} and counts(result, "order") == {"correct": 1}


def test_name_on_a_mark_covers_every_unit_with_that_name():
    # 两次部署的同名装置，标了其中一次撤退：两个都不核对，别的装置照常比较。
    deploys = [deploy(DEVICE, NEAR), deploy(DEVICE, FAR), deploy("别的装置", [4, 4])]
    truth = raw_reference([*deploys, act("Skill", location=FAR), act("Retreat", name=DEVICE)], {})
    kinds = dict.fromkeys(range(3), "device")
    draft = raw_draft([*deploys, act("Skill", location=NEAR), act("Skill", location=[4, 4])], {}, kinds)
    result = blind(draft, truth, "/actions/4/location")
    assert unchecked(result) == ([DEVICE], 1, 2)
    assert silent(result) == {"skill_action": 1}


def test_only_deploys_are_compared_when_the_whole_battle_is_unchecked():
    actions = [deploy(X, NEAR), act("Skill", name=X), act("SetUnitLocation", name=X, location=[4, 4]), deploy(Y, FAR)]
    truth = raw_reference(actions, {X: 0, Y: 0})
    draft = raw_draft([actions[0], act("SetUnitLocation", name=X, location=[1, 1])], {X: 0})
    result = blind(draft, truth, "/actions/1/name")
    assert silent(result) == {"order": 1}
    assert unchecked(result) == ("整局", 1, 2)


def test_missing_deploy_is_pending_only_when_the_unchecked_actions_cannot_move_its_gap():
    # 漏掉的部署后面有一个对应上的技能动作。核对型待确认项在它之前时补得上；在它之后时补不上，整局不核对时也一样。
    truth = raw_reference([deploy(X, NEAR), deploy(Y, FAR), act("Skill", name=X)], {X: 0, Y: 0})
    for at, expected in ((1, "pending_hit"), (2, "silent_error")):
        draft = raw_draft([deploy(X, NEAR), act("Skill", name=X)], {X: 0}).review(at)
        result = blind(draft, truth, "/actions/2/name")
        assert unchecked(result)[0] == "整局" and counts(result, "order") == {expected: 1}


def test_bullet_time_is_left_out_with_its_unit_or_with_the_action_after_it():
    # 点开塔露拉以后部署德克萨斯，点开德克萨斯以后塔露拉放技能：标了塔露拉，两个都不比较；德克萨斯自己的照常比较。
    deploys = [deploy(X, NEAR), act("BulletTime", name=X), deploy(Y, FAR)]
    around = [act("BulletTime", name=Y), act("Skill", name=X)]
    own = [act("BulletTime", name=Y), act("Skill", name=Y)]
    truth = raw_reference([*deploys, *around, *own], {X: 0, Y: 0})
    draft = raw_draft([deploys[0], deploys[2], own[1]], {X: 0, Y: 0})
    assert counts(blind(draft, truth), "bullet_time") == {"silent_error": 3}
    result = blind(draft, truth, "/actions/4/location")
    assert counts(result, "bullet_time") == {"silent_error": 1}
    assert unchecked(result) == ([X], 0, 3)


@pytest.mark.parametrize("covered", [True, False], ids=["同一格又部署了单位", "这一格没有再部署"])
def test_unit_told_by_a_tile_after_an_unverifiable_retreat(covered):
    # 看不清塔露拉撤没撤。后来部署在这一格上的单位是确定的，照常比较；没有再部署时，按格子写的技能可能是塔露拉的，也可能是
    # 预先摆在那一格的装置的：整局不核对。
    later = [deploy(Y, NEAR)] if covered else []
    truth = raw_reference([deploy(X, NEAR), act("Retreat", name=X), *later, act("Skill", location=NEAR)], {X: 0, Y: 0})
    draft = raw_draft([deploy(X, NEAR), *([act("Retreat", name=X), *later] if covered else [])], {X: 0, Y: 0})
    result = blind(draft, truth, "/actions/1/location")
    assert unchecked(result)[0] == ([X] if covered else "整局")
    assert silent(result) == ({"skill_action": 1} if covered else {})


@pytest.mark.parametrize("later", [False, True], ids=["撤退以后没有再挪", "撤退以后又挪了一次"])
def test_uncertain_retreat_does_not_hide_an_earlier_wrong_move(later):
    # 撤的其实是第二个装置，标注只留了名字。撤退之前挪错的照常报错；撤退以后按名字挪的是哪一个，要看撤了谁，整局不核对。
    deploys = [deploy(DEVICE, NEAR), deploy(DEVICE, FAR)]
    rest = [act("Retreat", name=DEVICE, location=FAR)]
    rest += [act("SetUnitLocation", name=DEVICE, location=[1, 1])] * later
    moves = [act("SetUnitLocation", name=DEVICE, location=[4, y]) for y in (3, 4)]
    draft = raw_draft([*deploys, moves[0], *rest], {}, {0: "device", 1: "device"})
    result = blind(draft, raw_reference([*deploys, moves[1], *rest], {}), "/actions/3/location")
    assert silent(result) == ({} if later else {"set_unit_location": 1})
    assert unchecked(result) == (("整局", 3, 3) if later else ([DEVICE], 1, 1))


@pytest.mark.parametrize("tile", [NEAR, [4, 4]], ids=["部署的装置", "预先摆好的装置"])
def test_usage_mark_on_a_tile_leaves_only_that_unit_out(tile):
    # 装置只靠技能用法动作配置，同一个装置写了两次只算一项；同名的另一次部署漏了技能，照常报错。
    deploys = [deploy(DEVICE, NEAR), deploy(DEVICE, FAR)]
    usage = [act("SkillUsage", location=tile, skill_usage=n) for n in (1, 0)]
    truth = raw_reference([*deploys, *usage, act("Skill", location=FAR)], {})
    result = blind(raw_draft(deploys, {}, {0: "device", 1: "device"}), truth, "/actions/2/skill_usage")
    assert silent(result) == {"skill_action": 1}
    placed = tile == NEAR
    assert [(u["unit"], u["deploy"]) for u in result["unchecked"]["units"]] == [(DEVICE, 0) if placed else (tile, None)]
    assert result["unchecked"]["skill_usage"] == 1
    assert [u["result"] for u in result["skill_usage"]] == ["not_compared"]
    assert unchecked(result)[1:] == (0, 2)


def test_marked_usage_action_with_a_name_is_told_by_its_name():
    # 标的是技能用法，名字看得清：只略过装置，塔露拉漏掉的技能照常报错。
    deploys = [deploy(DEVICE, NEAR), deploy(X, FAR)]
    truth = raw_reference([*deploys, act("SkillUsage", name=DEVICE, skill_usage=1), act("Skill", name=X)], {X: 0})
    result = blind(raw_draft(deploys, {X: 0}, {0: "device"}), truth, "/actions/2/skill_usage")
    assert unchecked(result) == ([DEVICE], 0, 1)
    assert silent(result) == {"skill_action": 1}


def test_bullet_time_before_a_left_out_usage_action_is_left_out():
    deploys = [deploy(X, NEAR), deploy(Y, FAR)]
    actions = [*deploys, act("BulletTime", name=Y), act("SkillUsage", location=NEAR, skill_usage=1)]
    draft, truth = (make(actions, {X: 0, Y: 0}) for make in (raw_draft, raw_reference))
    result = blind(draft, truth, "/actions/3/skill_usage")
    assert unchecked(result) == ([X], 2, 2)
    assert silent(result) == {}


def test_mark_on_a_missing_tile_does_not_make_a_missing_deploy_pending():
    # 装置的技能两边都有，待确认项在它后面，补不上前面漏掉的部署。标掉格子以后仍要当作可能是同一个动作。
    deploys = [deploy(X, NEAR), deploy(Y, FAR)]
    skill = act("Skill", name=DEVICE, location=[4, 4])
    truth = raw_reference([*deploys, skill, act("Retreat", name=X)], {X: 0, Y: 0})
    draft = raw_draft([deploys[0], act("Skill", location=[4, 4])], {X: 0}).review(2)
    marks = "/actions/2/location", "/actions/3/name"
    for pointers in ((), marks):
        result = blind(draft, truth, *pointers)
        assert unchecked(result)[0] == ("整局" if pointers else [])
        assert counts(result, "order") == {"silent_error": 1}


def test_marked_device_that_may_stand_on_the_map_leaves_the_whole_battle_out():
    # 装置是预先摆好的，草稿只写格子，认不出是不是标了的那个：和画面一致的草稿不能因为标注报错。
    actions = [deploy(X, NEAR), act("Skill", name=DEVICE, location=[4, 4])]
    draft = raw_draft([actions[0], act("Skill", location=[4, 4])], {X: 0})
    result = blind(draft, raw_reference(actions, {X: 0}), "/actions/1/location")
    assert unchecked(result) == ("整局", 1, 1) and silent(result) == {}


def test_bullet_times_before_one_action_are_not_split_by_a_mark():
    # 草稿把塔露拉部署错了格子，点开的那一格上没有人。两个子弹时间写在同一个动作前面，只略过塔露拉时，草稿的会变成多出、待确认。
    acts = [act("BulletTime", location=NEAR), act("Skill", name=Y)]
    truth = raw_reference([deploy(X, NEAR), deploy(Y, FAR), *acts], {X: 0, Y: 0})
    draft = raw_draft([deploy(X, [1, 1]), deploy(Y, FAR), *acts], {X: 0, Y: 0}).delete_candidate(2)
    assert counts(blind(draft, truth), "bullet_time") == {"silent_error": 1}
    result = blind(draft, truth, "/opers/0/skill_usage")
    assert unchecked(result)[0] == "整局" and counts(result, "bullet_time") == {}


def test_a_release_and_a_stop_are_not_one_action_behind_two_bullet_times():
    # 略过的装置放技能、德克萨斯提前结束技能，前面都写着子弹时间：两个动作不会对应，只略过装置，德克萨斯的照常核对。
    other = [4, 4]
    actions = [
        *(deploy(DEVICE, NEAR), deploy(DEVICE, other), deploy(Y, FAR)),
        *(act("BulletTime", location=NEAR), act("Skill", name=DEVICE, location=NEAR)),
        *(act("BulletTime", name=Y), act("Skill", name=Y)),
    ]
    draft = raw_draft(actions, {Y: 1}, {0: "device", 1: "device"}).field("/actions/4/location", NEAR, other)
    draft.data["skill_stops"] = ["/actions/6"]
    result = blind(draft, raw_reference(actions, {Y: 1}), "/actions/4/location", stops={6})
    assert unchecked(result) == ([DEVICE], 2, 2)
    assert counts(result, "bullet_time") == counts(result, "skill_action") == {"correct": 1}


@pytest.mark.parametrize("at", [1, 2], ids=["before-the-device", "after-the-device"])
def test_missed_deploy_is_pending_at_every_position_its_review_item_lists(at):
    ends = [deploy(X, NEAR), deploy(DEVICE, [4, 4]), deploy(Y, FAR)]
    draft = raw_draft(ends, {X: 0, Y: 0}, {1: "device"}).review(1)
    truth = raw_reference([*ends[:at], deploy("冻河", [1, 1]), *ends[at:]], {X: 0, Y: 0, "冻河": 0})
    assert blind(draft, truth)["order_breakdown"]["missing"]["pending_hit"] == (at == 1)
    draft.data["pending"][-1]["positions"] = ["/actions/1", "/actions/2"]
    missing = blind(draft, truth)["order_breakdown"]["missing"]
    assert (missing["pending_hit"], missing["silent_error"]) == (1, 0)


def usage_mark_on_a_tile_with_an_unclear_deploy():
    # 装置部署在哪一格看不清，按格子写的技能用法不知道是德克萨斯的还是它的。
    actions = [deploy(Y, NEAR), deploy(DEVICE, NEAR), act("SkillUsage", location=NEAR, skill_usage=1)]
    marks = "/actions/1/location", "/actions/2/skill_usage"
    return raw_draft(actions, {Y: 0}, {1: "device"}), raw_reference(actions, {Y: 0}), *marks


def usage_mark_on_one_of_two_deploys_of_an_operator():
    # 干员的技能用法几次部署合在一起算，不能只略过其中一次。
    deploys = [deploy(X, NEAR), act("Retreat", name=X), deploy(X, FAR)]
    actions = [*deploys, act("SkillUsage", location=FAR, skill_usage=1)]
    return raw_draft(actions, {X: 0}), raw_reference(actions, {X: 0}), "/actions/3/skill_usage"


def draft_action_that_may_be_of_the_marked_unit():
    # 草稿的技能可能是塔露拉的：不能拿它证明德克萨斯的技能用法对了。
    deploys = [deploy(X, NEAR), deploy(Y, FAR)]
    draft = raw_draft([*deploys, act("Skill", name=Y)], {X: 0, Y: 0}).field("/actions/2/name", Y, X)
    return draft, raw_reference(deploys, {X: 0, Y: (2, 1)}), "/opers/0/skill_usage"


def draft_deploy_whose_tile_decides_the_target():
    # 多出的撤退撤的是谁，要看德克萨斯部署在哪一格。
    draft = raw_draft([deploy(X, NEAR), deploy(Y, NEAR), act("Retreat", location=NEAR)], {X: 0, Y: 0})
    draft.field("/actions/1/location", NEAR, FAR)
    return draft, raw_reference([deploy(X, NEAR), deploy(Y, FAR)], {X: 0, Y: 0}), "/opers/0/skill_usage"


def draft_deploy_that_may_be_the_marked_unit():
    # 德克萨斯的一次部署写成了塔露拉，候选里有德克萨斯。
    deploys = [deploy(X, NEAR), deploy(Y, FAR), deploy(Y, [4, 4])]
    actions = [deploys[0], deploy(X, FAR), deploys[2], act("SkillUsage", location=FAR, skill_usage=1)]
    draft = raw_draft(actions, {X: 0, Y: 0}).field("/actions/1/name", X, Y)
    return draft, raw_reference(deploys, {X: 0, Y: 0}), "/opers/0/skill_usage"


def missing_action_next_to_a_left_out_one():
    # 德克萨斯漏掉的技能在装置的技能之后，核对型待确认项在那之前：略过装置以后间隙才变宽。
    deploys = [deploy(DEVICE, NEAR), deploy(DEVICE, FAR), deploy(Y, [4, 4])]
    skills = [act("Skill", name=DEVICE, location=FAR), act("Skill", name=Y)]
    drafted = [act("Skill", location=NEAR), act("Skill", location=FAR)]
    draft = raw_draft([*deploys, *drafted], {Y: 0}, {0: "device", 1: "device"}).review(4)
    return draft, raw_reference([*deploys, *skills], {Y: 0}), "/actions/3/location"


def pending_action_that_pairs_differently_without_the_marked_unit():
    # 草稿的两个撤退目标都没有定下来：第一个的候选是塔露拉，略过她以后，和人写作业的撤退对应的会换成另一个。
    deploys = [deploy(X, [1, 1]), deploy(DEVICE, NEAR), deploy(DEVICE, FAR)]
    truth = raw_reference([*deploys, act("Retreat", location=NEAR), deploy(Y, [4, 4])], {X: 0, Y: 0})
    actions = [*deploys, act("Retreat", location=FAR), deploy(Y, [4, 4]), act("Retreat", location=[9, 9])]
    draft = raw_draft(actions, {X: 0, Y: 0}, {1: "device", 2: "device"})
    draft.field("/actions/3/location", FAR, [1, 1]).field("/actions/5/location", [9, 9])
    return draft, truth, "/opers/0/skill_usage"


@pytest.mark.parametrize(
    "case",
    [
        usage_mark_on_a_tile_with_an_unclear_deploy,
        usage_mark_on_one_of_two_deploys_of_an_operator,
        draft_action_that_may_be_of_the_marked_unit,
        draft_deploy_whose_tile_decides_the_target,
        draft_deploy_that_may_be_the_marked_unit,
        missing_action_next_to_a_left_out_one,
        pending_action_that_pairs_differently_without_the_marked_unit,
    ],
    ids=[
        "认不出是谁",
        "干员部署了两次",
        "动作的目标待确认",
        "部署的格子待确认",
        "部署的名字待确认",
        "漏掉的动作靠核对项",
        "待确认的动作会换对应",
    ],
)
def test_whole_battle_is_unchecked_when_the_marked_unit_cannot_be_set_apart(case):
    draft, truth, *pointers = case()
    result = blind(draft, truth, *pointers)
    assert unchecked(result)[0] == "整局" and result["unchecked"]["battle"]
    assert sum(sum(result["fields"][f].values()) for f in ACTION_FIELDS) == 0 and result["undetermined"] == 0
    listed = {
        (side, p[side])
        for p in result["action_positions"]
        for side in ("tool_action", "reference_action")
        if p["result"] == "not_compared" and p[side] is not None
    }
    assert listed == {
        (side, i)
        for side, copilot in (("tool_action", draft.data["copilot"]), ("reference_action", truth))
        for i, action in enumerate(copilot["actions"])
        if action["type"] != "Deploy"
    }
    assert {u["result"] for u in result["skill_usage"]} == {"not_compared"}


@pytest.mark.parametrize("marks", [(), ("/opers/0/skill_usage",)], ids=["不标", "标了塔露拉"])
def test_leaving_actions_out_does_not_turn_a_missing_one_into_pending(marks):
    # 德克萨斯漏掉的技能在塔露拉的技能之前，核对型待确认项在塔露拉的技能之后，补不上这一次。略过塔露拉以后说不准，整局不核对。
    deploys = [deploy(X, NEAR), deploy(Y, FAR)]
    truth = raw_reference([*deploys, act("Skill", name=Y), act("Skill", name=X)], {X: 0, Y: 0})
    draft = raw_draft([*deploys, act("Skill", name=X)], {X: 0, Y: 0}).review(3)
    result = blind(draft, truth, *marks)
    assert unchecked(result)[0] == ("整局" if marks else [])
    assert counts(result, "skill_action") == ({} if marks else {"correct": 1, "silent_error": 1})


@pytest.mark.parametrize("wrong", [False, True], ids=["没有静默错误", "有静默错误"])
def test_last_summary_line_counts_unverifiable_fields_even_when_every_unit_is_checked(tmp_path, wrong):
    actions = [deploy(X, NEAR), deploy(Y, FAR)]
    drafted = [actions[0], deploy(Y, [1, 1]) if wrong else actions[1]]
    marks = [null("/actions/0/direction"), null("/difficulty")]
    result = scored(tmp_path, raw_draft(drafted, {X: 0, Y: 0}), marks, raw_reference(actions, {X: 0, Y: 0}))
    assert unverifiable(result) == {"direction": 1, "difficulty": 1}
    last = summary_lines(result)[-1]
    assert last.startswith("零静默错误：不成立" if wrong else "零静默错误：成立")
    assert last.endswith(
        "没有核对的还有：参照无法核对的字段 2 个" if not wrong else "没有核对的：参照无法核对的字段 2 个"
    )


def test_every_new_mark_goes_through_the_manifest_and_the_summary(tmp_path):
    actions = [
        deploy(X, [5, 3]),
        deploy(Y, [5, 5]),
        act("BulletTime", name=X),
        act("Skill", name=X),
        act("Retreat", name=X),
    ]
    pointers = [
        "/difficulty",
        "/actions/1/name",
        "/opers/0/skill",
        "/opers/0/skill_usage",
        *(f"/actions/{i}/name" for i in (2, 3, 4)),
    ]
    result = scored(
        tmp_path,
        raw_draft(actions[:2], {X: 1, Y: 0}),
        [null(p) for p in pointers],
        raw_reference(actions, {X: 0, Y: 0}),
    )
    assert result["silent_errors"] == 0 and result["zero_silent_errors"] is True
    marked = dict.fromkeys(("operator", "skill", "difficulty", "skill_usage", "skill_action", "retreat"), 1)
    assert unverifiable(result) == marked | {"bullet_time": 1}
    [line] = [line for line in summary_lines(result) if line.startswith("参照无法核对、未比较的字段：")]
    for label in ("干员", "几技能", "难度", "技能用法", "技能动作", "撤退", "子弹时间"):
        assert f"{label} 1 个" in line
    # 说零静默错误成立时，同时写明还有多少没有核对。
    assert result["unchecked"] == {
        "battles": 1,
        "units": 0,
        "skill_usage": 2,  # 德克萨斯的部署名字也标了，不知道她的技能用法是哪一条
        "actions": {"tool": {}, "reference": {"BulletTime": 1, "Retreat": 1, "Skill": 1}},
    }
    left = "整局单位的对局 1 个，人写作业动作 3 个，技能用法 2 个"
    assert (
        summary_lines(result)[-1]
        == f"零静默错误：成立，只指核对过的部分；没有核对的还有：参照无法核对的字段 7 个；{left}"
    )
    assert f"  s1：{left}" in summary_lines(result)


@pytest.mark.parametrize(
    ("pointer", "message"),
    [
        ("/actions/9/name", "/actions/9/name"),  # 下标越界
        ("/opers/5/skill", "/opers/5/skill"),
        ("/actions/1/direction", "/actions/1/direction"),  # 技能动作没有朝向
        ("/actions/0/skill_usage", "/actions/0/skill_usage"),  # 部署动作没有技能用法
        ("/actions/2/location", "SetUnitLocation"),
        ("/actions/0/kills", "/actions/0/kills"),  # 时机不比较
        ("/opers/0/skill_times", "/opers/0/skill_times"),
        ("/opers/1/skill", "/opers/1/skill"),  # 没有部署过
        ("/groups/0/opers/0/skill", "/groups/0/opers/0/skill"),  # 干员表里有她，用不到组里的条目
    ],
)
def test_mark_in_the_wrong_place_is_rejected_before_running(tmp_path, pointer, message):
    actions = [deploy(X, [5, 3]), act("Skill", name=X), act("SetUnitLocation", name=X, location=[5, 4])]
    labelled = raw_reference(actions, {X: 0, Y: 0})
    labelled["groups"] = [{"name": "组", "opers": [usage_entry(X, 0)]}]
    with pytest.raises(ManifestError, match=message):
        prepare(write_manifest(tmp_path, [null(pointer)], labelled), tmp_path / "videos", PROTOCOL)


def test_original_null_is_not_a_mark(tmp_path):
    labelled = raw_reference([deploy(X, [5, 3])], {X: 0})
    labelled["actions"][0]["name"] = None
    with pytest.raises(ManifestError, match="没有写部署的名字"):
        prepare(write_manifest(tmp_path, [], labelled), tmp_path / "videos", PROTOCOL)


def test_unnamed_deploy_needs_a_direction(tmp_path):
    labelled = raw_reference([deploy(X, [5, 3])], {X: 0})
    del labelled["actions"][0]["direction"]
    with pytest.raises(ManifestError, match="朝向"):
        prepare(write_manifest(tmp_path, [null("/actions/0/name")], labelled), tmp_path / "videos", PROTOCOL)


def test_later_correction_takes_the_mark_back(tmp_path):
    # 标注以后又整体换了动作列表：标注不再有效，没写格子的动作不会被当成看不清。
    marks = [null("/actions/1/location"), {"pointer": "/actions", "value": reference(A)["actions"], "reason": "补动作"}]
    result = scored(tmp_path, Draft((A[0], [9, 9], "Up")), marks, reference(A))
    assert unverifiable(result) == {} and result["silent_errors"] == 1
    # 换上的动作自己把格子写成 null：不是标注，照常拒绝。
    replaced = reference(A)["actions"]
    replaced[1]["location"] = None
    marks[1] = {**marks[1], "value": replaced}
    with pytest.raises(ManifestError, match="/actions/1"):
        prepare(write_manifest(tmp_path, marks, reference(A)), tmp_path / "videos", PROTOCOL)


def test_mark_on_a_group_member_that_took_the_field(tmp_path):
    labelled = raw_reference([deploy(X, [5, 3])], {})
    labelled["groups"] = [{"name": "组", "opers": [usage_entry(X, 0)]}]
    marks = [null("/groups/0/opers/0/skill"), null("/groups/0/opers/0/skill_usage")]
    result = scored(tmp_path, raw_draft([deploy(X, [5, 3])], {X: 1}), marks, labelled)
    assert unverifiable(result) == {"skill": 1, "skill_usage": 1} and result["silent_errors"] == 0
