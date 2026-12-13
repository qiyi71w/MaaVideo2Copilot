"""mv2c evaluate 的比较和汇总：合成的草稿和人写作业，analyze 用写出合成草稿的替身。"""

import json
from pathlib import Path
from typing import Any

import pytest

from fake_upstream import protocol_doc
from maavideo2copilot.draft import parse_protocol
from maavideo2copilot.evaluate import Case, ManifestError, Sample, compare, evaluate, prepare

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


@pytest.mark.parametrize(
    ("tool", "truth"),
    [((A,), (A, B)), ((A, B, C), (A, B))],
    ids=["漏部署", "多部署"],
)
def test_deploy_count_mismatch_is_one_silent_order_error_and_skips_other_fields(tool, truth):
    result = compare(Draft(*tool).data, reference(*truth), PROTOCOL)
    assert result["compared"] is False
    assert counts(result, "order") == {"silent_error": 1}
    for field in ("operator", "skill", "location", "direction"):
        assert counts(result, field) == {}
    assert result["positions"] == []


def test_unique_deletion_counts_deletable_actions_as_pending_hit():
    # 第 3 次部署是重复识别出的塔露拉，带删除候选；删掉它后与人写作业逐位一致，第 1 次部署则不能删。
    draft = Draft(A, B, ("塔露拉", [6, 3], "Up")).deletable(0).deletable(2)
    result = compare(draft.data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"pending_hit": 2}
    assert result["compared"] is True
    assert [p["tool_action"] for p in result["positions"]] == [1, 2]
    assert counts(result, "operator") == {"correct": 2}
    assert counts(result, "location") == {"correct": 2}


def test_several_possible_deletions_is_a_silent_order_error():
    # 两次一模一样的塔露拉都能删，删哪个都一致。
    draft = Draft(A, A, B).deletable(0).deletable(1)
    result = compare(draft.data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}
    assert result["compared"] is False


def test_no_possible_deletion_is_a_silent_order_error():
    # 多出来的是不能删的德克萨斯，带删除候选的塔露拉删掉后也对不上。
    draft = Draft(A, B, C).deletable(0)
    result = compare(draft.data, reference(A, C), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}


def test_swapped_deploys_are_a_silent_order_error():
    result = compare(Draft(B, A).data, reference(A, B), PROTOCOL)
    assert counts(result, "order") == {"silent_error": 1}


def test_operator_with_correct_candidate_is_pending_hit_not_an_order_error():
    # 人写 [A]，工具也只部署一次，干员候选是 [B, A] 且列为待确认项。
    draft = Draft(("德克萨斯", [5, 3], "Up")).field("/actions/1/name", "德克萨斯", "塔露拉")
    result = compare(draft.data, reference(A), PROTOCOL)
    assert counts(result, "operator") == {"pending_hit": 1}
    assert counts(result, "order") == {"correct": 1}
    assert result["compared"] is True
    for field in ("skill", "location", "direction"):
        assert counts(result, field) == {"correct": 1}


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
    return Sample(sample_id, f"{sample_id}.mp4", 1, 1, None, None, "合成样本", ())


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


def write_manifest(tmp_path: Path, corrections: list[dict[str, Any]], labelled: dict[str, Any] | None = None) -> Path:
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
