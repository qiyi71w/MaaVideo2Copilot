"""mv2c finalize：以子进程运行命令行，输入 JSON 草稿夹具，资源来自本地假上游。"""

import errno
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fake_upstream import NORMAL_STAGE_FILE, RAID_STAGE_FILE, maa_files
from test_draft_compiler import cands, deploy, evidence, missed_deploy, observe

from maavideo2copilot.cli import main
from maavideo2copilot.draft import compile_draft
from maavideo2copilot.observation import Difficulty, DifficultyBasis, DifficultyDecision, Direction, Retreat
from maavideo2copilot.resources import MAA
from maavideo2copilot.resources import upstream as up

FIXTURE = Path(__file__).parent / "fixtures" / "draft_valid.json"

EXPECTED_ACTIONS = [
    {"type": "Deploy", "name": "塔露拉", "location": [1, 0], "direction": "Up"},
    {"type": "Deploy", "name": "德克萨斯", "location": [0, 1], "direction": "Right"},
    {"type": "Deploy", "name": "冻河", "location": [2, 0], "direction": "Right"},
    {"type": "SkillDaemon"},
]


@pytest.fixture
def shas(fake):
    """草稿记录 v1。之后上游前进到一个冻河改成近战干员的版本：定稿若错用最新版本，合法草稿会被拒绝。"""
    pinned = fake.publish_both("v1")
    later = maa_files("v2")
    battle_data = json.loads(later[up.BATTLE_DATA])
    battle_data["chars"]["char_9102_tocka"]["position"] = "MELEE"
    later[up.BATTLE_DATA] = json.dumps(battle_data, ensure_ascii=False).encode()
    fake.publish(MAA, later)
    return pinned


@pytest.fixture
def draft(shas):
    data = json.loads(FIXTURE.read_text("utf-8"))
    data["resources"] = {"maa": shas[0], "gamedata": shas[1]}
    return data


def pending(draft: dict, item_id: str) -> dict:
    return next(p for p in draft["pending"] if p["id"] == item_id)


def action(draft: dict, index: int) -> dict:
    return draft["copilot"]["actions"][index]


def run(tmp_path: Path, draft: dict | str, *args: str) -> subprocess.CompletedProcess:
    path = tmp_path / "draft.json"
    path.write_text(draft if isinstance(draft, str) else json.dumps(draft), "utf-8")
    return subprocess.run(
        [sys.executable, "-m", "maavideo2copilot", "finalize", str(path), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def finalize(tmp_path: Path, draft: dict | str, *extra: str) -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp_path / "copilot.json"
    return run(tmp_path, draft, "--out", str(out), *extra), out


def test_valid_draft_writes_expected_copilot(tmp_path, draft):
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8")) == {
        "minimum_required": "v6.7.0",
        "stage_name": "act56side_ex04",
        "difficulty": 2,
        "doc": draft["copilot"]["doc"],
        "opers": [
            {"name": "塔露拉", "skill": 3, "skill_usage": 1},
            {"name": "德克萨斯", "skill": 1, "skill_usage": 0},
            {"name": "冻河", "skill": 2, "skill_usage": 0},
        ],
        "actions": EXPECTED_ACTIONS,
    }


def test_choices_land_on_original_actions_after_deleting_earlier_ones(tmp_path, draft):
    # p1 删除 /actions/0，p3 删除 /actions/4；p2 和新增的 p6 指向它们之间的动作。
    draft["pending"].append(
        {
            "id": "p6",
            "pointer": "/actions/3/location",
            "kind": "field",
            "reason": "最高把握 0.60 低于 0.90",
            "candidates": [{"value": [2, 0], "confidence": 0.6}, {"value": [2, 1], "confidence": 0.3}],
            "evidence": [],
            "chosen": [2, 1],
        }
    )
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    actions = json.loads(out.read_text("utf-8"))["actions"]
    assert actions[1] == {"type": "Deploy", "name": "德克萨斯", "location": [0, 1], "direction": "Right"}
    assert actions[2] == {"type": "Deploy", "name": "冻河", "location": [2, 1], "direction": "Right"}
    assert len(actions) == 4


def test_keep_choice_retains_the_action(tmp_path, draft):
    pending(draft, "p3")["chosen"] = "keep"
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    actions = json.loads(out.read_text("utf-8"))["actions"]
    assert actions[3] == {"type": "Deploy", "name": "德克萨斯", "location": [1, 1], "direction": "Left"}


def _set(target, **values):
    return lambda d: target(d).update(values)


def _add_item(item_id: str, pointer: str, chosen, kind: str = "field"):
    item = {
        "id": item_id,
        "pointer": pointer,
        "kind": kind,
        "reason": "",
        "candidates": [],
        "evidence": [],
        "chosen": chosen,
    }
    return lambda d: d["pending"].append(dict(item))


def _insert_action(new_action: dict):
    """在 SkillDaemon 之前插入一个动作，不影响夹具里待确认项指向的下标。"""
    return lambda d: d["copilot"]["actions"].insert(5, new_action)


def _all(*mutations):
    return lambda d: [m(d) for m in mutations]


def _add_review(item_id: str, pointer: str, chosen, actions: list):
    """核对型待确认项：pointer 指向一个位置（/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前）。"""
    item = {
        "id": item_id,
        "pointer": pointer,
        "kind": "review",
        "reason": "这里可能剪掉了一段视频，少了动作",
        "candidates": [{"value": "none_missing", "confidence": None}, {"value": "inserted", "confidence": None}],
        "evidence": [],
        "chosen": chosen,
        "actions": actions,
    }
    return lambda d: d["pending"].append(item)


def _deploy_amiya(index: int, skill: int, role: str | None = None):
    entry = {"name": "阿米娅", "skill": skill, "skill_usage": 0} | ({"role": role} if role else {})
    return _all(_set(lambda d: action(d, index), name="阿米娅"), lambda d: d["copilot"]["opers"].append(entry))


def _deploy_lancet(**skill):
    """把 /actions/3 换成没有技能的 Lancet-2（远程干员，仍在远程位 [2, 0]），干员表末尾补上它的条目。"""
    entry = {"name": "Lancet-2", "skill_usage": 0, **skill}
    return _all(_set(lambda d: action(d, 3), name="Lancet-2"), lambda d: d["copilot"]["opers"].append(entry))


REJECTIONS = {
    "unresolved-item": (
        _set(lambda d: pending(d, "p2"), chosen=None),
        "待确认项 p2（/actions/2/direction）：还没有选定值",
    ),
    "action-type": (_set(lambda d: action(d, 3), type="Jump"), "/actions/3：动作类型 'Jump' 不在作业协议里"),
    "direction-edited": (
        _set(lambda d: action(d, 3), direction="Northeast"),
        "/actions/3：朝向 'Northeast' 不在作业协议里",
    ),
    "direction-chosen": (_set(lambda d: pending(d, "p2"), chosen="斜上"), "/actions/2：朝向 '斜上' 不在作业协议里"),
    "direction-list": (_set(lambda d: action(d, 3), direction=[]), "/actions/3：朝向 [] 不在作业协议里"),
    "direction-chosen-object": (_set(lambda d: pending(d, "p2"), chosen={}), "/actions/2：朝向 {} 不在作业协议里"),
    "location-shape": (_set(lambda d: action(d, 3), location=[2]), "/actions/3：location 必须是两个整数"),
    "click-rect": (_insert_action({"type": "Click", "rect": []}), "/actions/5：rect 必须是四个整数"),
    "swipe-end": (
        _insert_action({"type": "Swipe", "begin": [0, 0, 10, 10], "end": "x"}),
        "/actions/5：end 必须是四个整数",
    ),
    "camera-distance": (_insert_action({"type": "MoveCamera", "distance": [1]}), "/actions/5：distance 必须是两个数"),
    "minimum-required": (
        _set(lambda d: d["copilot"], minimum_required="not-a-version"),
        "/minimum_required：必填，必须是 MAA 版本号",
    ),
    "skill-range": (
        _set(lambda d: d["copilot"]["opers"][2], skill=4),
        "/opers/2：几技能（skill）必须是 0–3 的整数，现在是 4",
    ),
    "skill-zero": (
        _set(lambda d: d["copilot"]["opers"][2], skill=0),
        "/opers/2：干员 冻河 有 2 个技能，几技能（skill）要写 1–2，现在是 0",
    ),
    "skill-missing": (
        lambda d: d["copilot"]["opers"][2].pop("skill"),
        "/opers/2：干员 冻河 有 2 个技能，几技能（skill）要写 1–2，现在没有写",
    ),
    "skill-less-skill": (_deploy_lancet(skill=1), "/opers/3：几技能 1 超出干员 Lancet-2 的技能数量 0"),
    "skill-usage": (_set(lambda d: pending(d, "p4"), chosen=7), "/opers/0：技能用法（skill_usage）必须是 0–3 的整数"),
    "skill-usage-missing": (
        lambda d: d["copilot"]["opers"][2].pop("skill_usage"),
        "/opers/2：技能用法（skill_usage）必须是 0–3 的整数，现在是 None",
    ),
    "required-field": (lambda d: action(d, 3).pop("direction"), "/actions/3：Deploy 动作缺少必填字段 direction"),
    "stage-name": (lambda d: d["copilot"].pop("stage_name"), "/stage_name：必填"),
    "outside-map": (_set(lambda d: action(d, 3), location=[3, 0]), "/actions/3：格子 [3, 0] 在地图外"),
    "not-buildable": (_set(lambda d: action(d, 1), location=[0, 0]), "/actions/1：格子 [0, 0] 不可部署"),
    "tile-type": (_set(lambda d: action(d, 3), location=[1, 1]), "/actions/3：格子 [1, 1] 是近战位，冻河 是远程干员"),
    "occupied": (
        _set(lambda d: action(d, 1), location=[0, 1]),
        "/actions/2：格子 [0, 1] 已经被 /actions/1 部署的 塔露拉 占用",
    ),
    "not-in-opers": (_set(lambda d: action(d, 3), name="能天使"), "/actions/3：部署的 能天使 不在干员表里"),
    "empty-group": (
        _all(
            lambda d: d["copilot"].update(groups=[{"name": "空群组", "opers": []}]),
            _set(lambda d: action(d, 3), name="空群组"),
        ),
        "/groups/0：群组里至少要有一名干员",
    ),
    "skill-count": (_set(lambda d: d["copilot"]["opers"][2], skill=3), "/opers/2：几技能 3 超出干员 冻河 的技能数量 2"),
    "form-skill-count": (
        _deploy_amiya(1, 3),
        "/actions/1：格子 [1, 0] 是近战位，阿米娅 能部署在这里的形态只有 2 个技能，几技能 3 超出",
    ),
    "form-role": (_deploy_amiya(1, 2, role="caster"), "/actions/1：格子 [1, 0] 是近战位，阿米娅 是远程干员"),
    "action-role": (
        _set(lambda d: action(d, 3), location=[1, 1], role="medic"),
        "/actions/3：干员 冻河 没有职业为 medic 的形态",
    ),
    "timing": (
        _set(lambda d: action(d, 3), pre_delay=-500),
        "/actions/3：pre_delay 必须是不小于 0 的整数，现在是 -500",
    ),
    "opers-inserted": (
        lambda d: d["copilot"]["opers"].insert(0, {"name": "斯卡蒂", "skill": 1, "skill_usage": 2}),
        "作业 /opers/0：生成草稿时这里是工具生成的干员 塔露拉 的条目，现在是一个手工条目（斯卡蒂）",
    ),
    "opers-same-name-inserted": (
        _all(
            lambda d: d["copilot"]["opers"].insert(2, {"name": "冻河", "skill": 1, "skill_usage": 1}),
            _add_item("p6", "/actions/3", "delete", kind="action"),
            _add_item("p7", "/opers/2/skill_usage", 3),  # 原来的冻河条目的选定值，不能落到插入的条目上
        ),
        "作业 /opers/2：生成草稿时这里是工具生成的干员 冻河 的条目，现在是一个手工条目（冻河）",
    ),
    "opers-marker-copied": (
        lambda d: d["copilot"]["opers"].append({"name": "能天使", "skill": 1, "skill_usage": 0, "generated": True}),
        "作业 /opers/3：只有工具生成的条目带 generated 标记",
    ),
    "duplicate-oper": (
        lambda d: d["copilot"]["opers"].append({"name": "德克萨斯", "role": "pioneer", "skill": 2, "skill_usage": 0}),
        "作业 /opers/3：干员 德克萨斯 在干员表里已经有条目（/opers/1）",
    ),
    "distance-infinite": (
        _insert_action({"type": "MoveCamera", "distance": [float("inf"), 0]}),
        "/actions/5：distance 必须是两个数",
    ),
    "non-finite-number": (lambda d: d["copilot"]["doc"].update(score=float("inf")), "作业里有 JSON 不允许的数值"),
    "pointer-whole-list": (
        _add_item("p6", "/actions", []),
        "待确认项 p6（/actions）：字段型待确认项必须指向某个动作或干员条目里的字段",
    ),
    "pointer-non-ascii-index": (
        _set(lambda d: pending(d, "p2"), pointer="/actions/²/direction"),
        "待确认项 p2（/actions/²/direction）：指向的位置在作业里不存在",
    ),
    "pointers-overlap": (
        _all(_add_item("p6", "/doc", {}), _add_item("p7", "/doc/details", "x")),
        "待确认项 p7（/doc/details）：写回前面的选定值后这个位置已经不存在",
    ),
    "lone-surrogate": (lambda d: d["copilot"]["doc"].update(details="\ud800"), "作业里有无法用 UTF-8 保存的字符"),
    "review-unresolved": (_add_review("p6", "/actions/3", None, []), "待确认项 p6（/actions/3）：还没有选定值"),
    "review-choice": (
        _add_review("p6", "/actions/3", "keep", []),
        '待确认项 p6（/actions/3）：chosen 只能是 "none_missing"、"inserted" 之一',
    ),
    "review-inserted-nothing": (_add_review("p6", "/actions/3", "inserted", []), '选了 "inserted"，但 actions 是空的'),
    "review-none-missing-with-actions": (
        _add_review("p6", "/actions/3", "none_missing", [{"type": "SpeedUp"}]),
        '选了 "none_missing"，但 actions 里写了 1 个动作',
    ),
    "review-past-the-end": (
        _add_review("p6", "/actions/7", "none_missing", []),
        "/actions/N 是第 N+1 个动作（从 0 数的第 N 个）之前",
    ),
    "review-inserted-action-is-checked": (
        _add_review(
            "p6", "/actions/3", "inserted", [{"type": "Deploy", "name": "冻河", "location": [1, 1], "direction": "Up"}]
        ),
        "/actions/3 之前补上的第 1 个动作（待确认项 p6）：格子 [1, 1] 是近战位，冻河 是远程干员",
    ),
    "skill-without-target": (_insert_action({"type": "Skill"}), "/actions/5：Skill 动作缺少必填字段 name 或 location"),
    "skill-usage-without-target": (
        _insert_action({"type": "SkillUsage", "skill_usage": 1}),
        "/actions/5：SkillUsage 动作缺少必填字段 name 或 location",
    ),
    "review-inserted-skill-without-target": (
        _add_review("p6", "/actions/3", "inserted", [{"type": "技能"}]),
        "/actions/3 之前补上的第 1 个动作（待确认项 p6）：Skill 动作缺少必填字段 name 或 location",
    ),
    "review-inserted-skill-usage-without-target": (
        _add_review("p6", "/actions/3", "inserted", [{"type": "SkillUsage", "skill_usage": 1}]),
        "/actions/3 之前补上的第 1 个动作（待确认项 p6）：SkillUsage 动作缺少必填字段 name 或 location",
    ),
    "set-location-off-map": (
        _insert_action({"type": "SetUnitLocation", "name": "冻河", "location": [3, 0]}),
        "/actions/5：格子 [3, 0] 在地图外",
    ),
    "skill-role-mismatch": (
        _insert_action({"type": "Skill", "name": "冻河", "role": "medic"}),
        "/actions/5：技能写了职业 role medic，但干员 冻河 没有这个职业的形态",
    ),
    "set-location-role-mismatch": (
        _insert_action({"type": "SetUnitLocation", "name": "冻河", "role": "medic", "location": [2, 0]}),
        "/actions/5：设置单位坐标写了职业 role medic，但干员 冻河 没有这个职业的形态",
    ),
    "skill-usage-role-mismatch": (
        _insert_action({"type": "SkillUsage", "name": "冻河", "role": "medic", "skill_usage": 1}),
        "/actions/5：技能用法写了职业 role medic，但干员 冻河 没有这个职业的形态",
    ),
    "skill-usage-times-zero": (
        _insert_action({"type": "SkillUsage", "name": "冻河", "skill_usage": 2, "skill_times": 0}),
        "/actions/5：技能使用次数（skill_times）必须是正整数，现在是 0",
    ),
    "skill-usage-times-string": (
        _insert_action({"type": "SkillUsage", "name": "冻河", "skill_usage": 2, "skill_times": "2"}),
        "/actions/5：技能使用次数（skill_times）必须是正整数，现在是 '2'",
    ),
    "bullet-and-retreat-on-different-units": (
        _all(
            _insert_action({"type": "Retreat", "name": "塔露拉", "location": [0, 1]}),
            _insert_action({"type": "BulletTime", "name": "塔露拉"}),
        ),
        "/actions/6：子弹时间指向 塔露拉（格子 [1, 0]），紧接着的动作指向 德克萨斯（格子 [0, 1]），两者要是同一个单位",
    ),
}


@pytest.mark.parametrize(
    "actions",
    [
        [{"type": "SetUnitLocation", "name": "冻河", "location": [2, 1]}],
        [{"type": "Skill", "name": "冻河", "role": "support"}],
        [{"type": "SkillUsage", "name": "冻河", "role": "Support", "skill_usage": 2, "skill_times": 1}],
        [{"type": "Skill", "location": [2, 0]}],
        [{"type": "SkillUsage", "location": [2, 0], "skill_usage": 1}],
        [{"type": "BulletTime", "name": "冻河", "role": "support"}, {"type": "Skill", "name": "冻河"}],
        [{"type": "BulletTime", "name": "塔露拉"}, {"type": "Retreat", "name": "塔露拉", "location": [1, 0]}],
    ],
    ids=[
        "设置单位坐标在地图内",
        "技能的职业相符",
        "技能用法的职业相符",
        "技能只写格子",
        "技能用法只写格子",
        "子弹时间的职业相符",
        "子弹时间和撤退同一个单位",
    ],
)
def test_legal_second_segment_actions_still_finalize(tmp_path, draft, actions):
    draft["copilot"]["actions"][5:5] = actions
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert out.exists()


@pytest.mark.parametrize("case", REJECTIONS)
def test_rejected_draft_exits_5_lists_reason_and_writes_nothing(tmp_path, draft, case):
    mutate, reason = REJECTIONS[case]
    mutate(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 5
    assert reason in proc.stdout
    assert "没有写出作业文件" in proc.stdout
    assert not out.exists()


def test_deeply_nested_draft_is_rejected(tmp_path, draft):
    proc, out = finalize(tmp_path, '{"a":' * 100_000 + "1" + "}" * 100_000)
    assert proc.returncode == 5
    assert "嵌套层数太多" in proc.stdout
    assert not out.exists()


@pytest.mark.parametrize(("index", "skill"), [(1, 2), (3, 3)], ids=["melee-form", "ranged-form"])
def test_multi_form_operator_passes_when_one_form_fits(tmp_path, draft, index, skill):
    _deploy_amiya(index, skill)(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8"))["actions"][index - 1]["name"] == "阿米娅"


@pytest.mark.parametrize("skill", [{"skill": 0}, {}], ids=["zero", "omitted"])
def test_skill_less_operator_passes_with_skill_zero_or_omitted(tmp_path, draft, skill):
    _deploy_lancet(**skill)(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    copilot = json.loads(out.read_text("utf-8"))
    assert copilot["opers"][-1] == {"name": "Lancet-2", "skill_usage": 0, **skill}
    assert copilot["actions"][2]["name"] == "Lancet-2"


@pytest.mark.parametrize(
    "field, value",
    [
        ("skill_times", "3"),
        ("skill_times", 0),
        ("requirements", "精二"),
        ("requirements", {"elite": "2"}),
    ],
)
def test_optional_oper_fields_must_follow_the_protocol(tmp_path, draft, field, value):
    draft["copilot"]["opers"][0][field] = value
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 5, proc.stdout
    assert "/opers/0" in proc.stdout and field in proc.stdout
    assert not out.exists()


def test_valid_optional_oper_fields_are_kept(tmp_path, draft):
    draft["copilot"]["opers"][0].update(skill_times=3, requirements={"elite": 2, "level": 90, "module": -1})
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    oper = json.loads(out.read_text("utf-8"))["opers"][0]
    assert oper["skill_times"] == 3 and oper["requirements"] == {"elite": 2, "level": 90, "module": -1}


def test_trait_lets_a_melee_operator_stand_on_a_ranged_tile(tmp_path, draft):
    # 歌蕾蒂娅是近战干员，钩索师的特性允许放置于远程位；[2, 0] 是远程位。
    action(draft, 3)["name"] = "歌蕾蒂娅"
    draft["copilot"]["opers"].append({"name": "歌蕾蒂娅", "skill": 2, "skill_usage": 0})
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8"))["actions"][2] == {
        "type": "Deploy",
        "name": "歌蕾蒂娅",
        "location": [2, 0],
        "direction": "Right",
    }


def test_manual_entry_sharing_a_generated_name_is_kept(tmp_path, draft):
    # 德克萨斯的两次部署都删除，但仍要她留在编队里：在末尾补一个手工条目。
    _add_item("p6", "/actions/2", "delete", kind="action")(draft)
    manual = {"name": "德克萨斯", "role": "pioneer", "skill": 2, "skill_usage": 2}  # 生成条目的选定值是 0
    draft["copilot"]["opers"].append(manual)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8"))["opers"] == [
        {"name": "塔露拉", "skill": 3, "skill_usage": 1},
        {"name": "冻河", "skill": 2, "skill_usage": 0},
        manual,
    ]


def _switch_texas_to_skadi(draft: dict) -> None:
    draft["pending"].append(
        {
            "id": "p6",
            "pointer": "/actions/2/name",
            "kind": "field",
            "reason": "识别出的干员不在编队名单内",
            "candidates": [{"value": "德克萨斯", "confidence": 0.6}, {"value": "斯卡蒂", "confidence": None}],
            "evidence": [],
            "chosen": "斯卡蒂",
        }
    )


def test_switching_operator_requires_an_oper_entry(tmp_path, draft):
    _switch_texas_to_skadi(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 5
    assert "/actions/2：部署的 斯卡蒂 不在干员表里" in proc.stdout
    assert not out.exists()


def test_switching_operator_prunes_only_unused_generated_opers(tmp_path, draft):
    _switch_texas_to_skadi(draft)
    draft["copilot"]["opers"] += [
        {"name": "斯卡蒂", "skill": 2, "skill_usage": 0},
        {"name": "能天使", "skill": 1, "skill_usage": 1},  # 手工加的、没有部署
    ]
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    copilot = json.loads(out.read_text("utf-8"))
    assert [o["name"] for o in copilot["opers"]] == ["塔露拉", "冻河", "斯卡蒂", "能天使"]
    assert copilot["actions"][1]["name"] == "斯卡蒂"


def test_existing_output_is_kept_without_force(tmp_path, draft):
    out = tmp_path / "copilot.json"
    out.write_text("old", "utf-8")
    proc = run(tmp_path, draft, "--out", str(out))
    assert proc.returncode == 1
    assert "已存在" in proc.stdout
    assert out.read_text("utf-8") == "old"

    proc = run(tmp_path, draft, "--out", str(out), "--force")
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8"))["actions"] == EXPECTED_ACTIONS


@pytest.mark.skipif(os.name == "nt", reason="Windows 上不支持硬链接时改用 rename")
def test_without_hard_links_copilot_is_written_and_a_file_appearing_meanwhile_is_kept(
    tmp_path, draft, monkeypatch, capsys
):
    """像 FAT/exFAT 一样不支持硬链接（os.link 抛 EPERM）时，照样写出作业，也照样不覆盖已有文件。"""
    appear = False

    def link(src, dst, *args, **kwargs):
        if appear:  # 检查过输出文件不存在之后，别人在同一位置写了文件
            Path(dst).write_text("user", "utf-8")
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", link)
    path, out = tmp_path / "draft.json", tmp_path / "copilot.json"
    path.write_text(json.dumps(draft), "utf-8")

    assert main(["finalize", str(path), "--out", str(out)]) == 0
    assert json.loads(out.read_text("utf-8"))["actions"] == EXPECTED_ACTIONS
    assert not list(tmp_path.glob(".copilot.json.*"))  # 没有留下临时文件

    out.unlink()
    appear = True
    capsys.readouterr()
    assert main(["finalize", str(path), "--out", str(out)]) == 1
    assert "已存在" in capsys.readouterr().out
    assert out.read_text("utf-8") == "user"


@pytest.mark.parametrize(
    ("args", "reason"),
    [(["finalize", "draft.json"], "mv2c finalize：错误："), (["resources"], "mv2c resources：错误：")],
    ids=["finalize-without-out", "resources-without-action"],
)
def test_usage_error_reason_goes_to_stdout(tmp_path, args, reason):
    proc = subprocess.run(
        [sys.executable, "-m", "maavideo2copilot", *args], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 2
    assert proc.stdout.startswith("usage: ")
    assert reason in proc.stdout
    assert proc.stderr == ""


def test_help_still_exits_0():
    proc = subprocess.run(
        [sys.executable, "-m", "maavideo2copilot", "--help"], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0
    assert "finalize" in proc.stdout


@pytest.mark.parametrize(
    ("difficulty", "code"), [(1, 0), (2, 5), (3, 5), (0, 5)], ids=["normal", "raid", "compatible", "unset"]
)
def test_difficulty_selects_the_map(tmp_path, draft, difficulty, code):
    # [0, 0] 在普通关是近战位，在突袭关不可部署；难度 3（兼容）和 0 时两张地图都要符合。
    draft["copilot"]["difficulty"] = difficulty
    action(draft, 1)["location"] = [0, 0]
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == code, proc.stdout
    assert out.exists() == (code == 0)


@pytest.mark.parametrize(("difficulty", "code"), [(2, 0), (3, 5)], ids=["raid", "compatible"])
def test_compatible_difficulty_also_checks_the_normal_map(tmp_path, fake, draft, difficulty, code):
    # 和上面相反的地图：[0, 0] 在突袭关是近战位、在普通关不可部署。兼容只看突袭地图的实现在这里会放过错误的格子。
    files = maa_files("swapped")
    for name, buildable in ((RAID_STAGE_FILE, 1), (NORMAL_STAGE_FILE, 0)):
        stage = json.loads(files[up.TILE_DIR + name])
        stage["tiles"][0][0]["buildableType"] = buildable
        files[up.TILE_DIR + name] = json.dumps(stage, ensure_ascii=False).encode()
    draft["resources"]["maa"] = fake.publish(MAA, files)
    draft["copilot"]["difficulty"] = difficulty
    action(draft, 1)["location"] = [0, 0]
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == code, proc.stdout
    assert out.exists() == (code == 0)


def test_compiled_draft_finalizes_once_items_are_chosen(tmp_path, shas):
    obs = observe(
        [
            deploy(18.0, "塔露拉", location=(1, 0)),
            deploy(30.0, "德克萨斯", location=(0, 1)),
            deploy(45.0, "冻河", location=(2, 0)),
        ],
        toggles=(60.0,),
        initial=2,
    )
    draft = compile_draft(obs, {"maa": shas[0], "gamedata": shas[1]}, "v6.7.0")
    for item in draft["pending"]:
        item["chosen"] = "keep" if item["kind"] == "action" else 0
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert [a["type"] for a in json.loads(out.read_text("utf-8"))["actions"]] == [
        "SpeedUp",
        "Deploy",
        "Deploy",
        "Deploy",
        "SpeedUp",
        "SkillDaemon",
    ]


@pytest.mark.parametrize("chosen", [2, 1], ids=["raid", "normal"])
def test_pending_difficulty_is_written_as_chosen(tmp_path, shas, chosen):
    unseen = DifficultyDecision(
        Difficulty.RAID, DifficultyBasis.NO_PRE_BATTLE, (), (Difficulty.RAID, Difficulty.NORMAL)
    )
    obs = observe([deploy(18.0, "塔露拉", location=(1, 0))], difficulty=unseen)
    draft = compile_draft(obs, {"maa": shas[0], "gamedata": shas[1]}, "v6.7.0")
    for item in draft["pending"]:
        item["chosen"] = chosen if item["pointer"] == "/difficulty" else 0
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8"))["difficulty"] == chosen


def test_review_item_answered_nothing_missing_finalizes_unchanged(tmp_path, draft):
    _add_review("p6", "/actions/3", "none_missing", [])(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out.read_text("utf-8"))["actions"] == EXPECTED_ACTIONS


def test_inserted_actions_land_where_the_review_item_points_and_other_items_keep_their_actions(tmp_path, draft):
    # 夹具：p1 删除 /actions/0（倍速），p2 改 /actions/2（德克萨斯）的朝向，p3 删除 /actions/4。
    # p6 改 /actions/3（冻河）的格子；p7 在冻河之前补上斯卡蒂，p8 在 SkillDaemon 之前补一个倍速动作。
    _add_item("p6", "/actions/3/location", [2, 1])(draft)
    skadi = {"type": "Deploy", "name": "斯卡蒂", "location": [1, 1], "direction": "Left"}
    _add_review("p7", "/actions/3", "inserted", [skadi])(draft)
    _add_review("p8", "/actions/5", "inserted", [{"type": "SpeedUp"}])(draft)
    draft["copilot"]["opers"].append({"name": "斯卡蒂", "skill": 1, "skill_usage": 0})
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    copilot = json.loads(out.read_text("utf-8"))
    assert copilot["actions"] == [
        {"type": "Deploy", "name": "塔露拉", "location": [1, 0], "direction": "Up"},
        {"type": "Deploy", "name": "德克萨斯", "location": [0, 1], "direction": "Right"},
        skadi,
        {"type": "Deploy", "name": "冻河", "location": [2, 1], "direction": "Right"},
        {"type": "SpeedUp"},
        {"type": "SkillDaemon"},
    ]
    assert [o["name"] for o in copilot["opers"]] == ["塔露拉", "德克萨斯", "冻河", "斯卡蒂"]


@pytest.mark.parametrize("answer", ["inserted", "none_missing"])
def test_missed_deploy_item_finalizes_and_later_items_keep_their_actions(tmp_path, shas, answer):
    # 塔露拉和冻河之间漏认了一次部署；冻河的朝向也待确认，补上动作以后仍要改到冻河上
    unsure = cands((Direction.RIGHT, 0.5), (Direction.UP, 0.5))
    deploys = [
        deploy(18.0, "塔露拉", location=(1, 0)),
        deploy(45.0, "冻河", location=(2, 0), direction=unsure),
    ]
    obs = replace(observe(deploys), missed_deploys=(missed_deploy(30.0),))
    draft = compile_draft(obs, {"maa": shas[0], "gamedata": shas[1]}, "v6.7.0")
    texas = {"type": "Deploy", "name": "德克萨斯", "location": [0, 1], "direction": "Left"}
    for item in draft["pending"]:
        if item["kind"] == "review":
            item["chosen"] = answer
            item["actions"] = [texas] if answer == "inserted" else []
        else:
            assert item["pointer"] == "/actions/1/direction"
            item["chosen"] = "Up"
    if answer == "inserted":
        draft["copilot"]["opers"].append({"name": "德克萨斯", "skill": 2, "skill_usage": 1})
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    actions = json.loads(out.read_text("utf-8"))["actions"]
    assert [(a.get("name"), a.get("direction")) for a in actions] == [
        ("塔露拉", "Right"),
        *([("德克萨斯", "Left")] if answer == "inserted" else []),
        ("冻河", "Up"),
        (None, None),
    ]


def test_missed_redeploy_reuses_the_entry_of_the_operator(tmp_path, shas):
    # 塔露拉第一次部署认出来了，30 秒撤下，40 秒的再部署漏认：补上动作，干员表沿用原来的条目
    deploys = [deploy(18.0, "塔露拉", location=(1, 0)), deploy(45.0, "冻河", location=(2, 0))]
    retreat = Retreat(30.0, None, 0, cands(((1, 0), 0.99)), None, None, evidence(30.0, "撤退"))
    obs = replace(observe(deploys), retreats=(retreat,), missed_deploys=(missed_deploy(40.0),))
    draft = compile_draft(obs, {"maa": shas[0], "gamedata": shas[1]}, "v6.7.0")
    (item,) = draft["pending"]
    assert "已有这名干员的，沿用原条目" in item["reason"]
    item["chosen"] = "inserted"
    item["actions"] = [{"type": "Deploy", "name": "塔露拉", "location": [0, 1], "direction": "Left"}]
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    copilot = json.loads(out.read_text("utf-8"))
    assert [(a["type"], a.get("name")) for a in copilot["actions"]] == [
        ("Deploy", "塔露拉"),
        ("Retreat", "塔露拉"),
        ("Deploy", "塔露拉"),
        ("Deploy", "冻河"),
        ("SkillDaemon", None),
    ]
    assert [o["name"] for o in copilot["opers"]] == ["塔露拉", "冻河"]


def _tile_reused_draft(shas, answer: dict) -> dict:
    """塔露拉（18 秒）和冻河（45 秒，格子 [2, 0]）之间漏认了一次部署：补上斯卡蒂和能天使，能天使也在 [2, 0]。"""
    deploys = [deploy(18.0, "塔露拉", location=(1, 0)), deploy(45.0, "冻河", location=(2, 0))]
    obs = replace(observe(deploys), missed_deploys=(missed_deploy(30.0),))
    draft = compile_draft(obs, {"maa": shas[0], "gamedata": shas[1]}, "v6.7.0")
    (item,) = draft["pending"]
    item["chosen"] = "inserted"
    item["actions"] = [
        {"type": "Deploy", "name": "斯卡蒂", "location": [1, 1], "direction": "Left"},
        {"type": "Deploy", "name": "能天使", "location": [2, 0], "direction": "Left"},
    ]
    item.update(answer)
    draft["copilot"]["opers"] += [{"name": n, "skill": 1, "skill_usage": 0} for n in ("斯卡蒂", "能天使")]
    return draft


def test_inserted_operator_that_left_frees_its_tile(tmp_path, shas):
    # 离场位置就是补上的位置（冻河之前）：排在这一项补上的动作之后，冻河可以部署到同一格；离场不写进作业
    draft = _tile_reused_draft(shas, {"departures": [{"unit": 1, "pointer": "/actions/1"}]})
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    actions = json.loads(out.read_text("utf-8"))["actions"]
    assert [a.get("name") for a in actions] == ["塔露拉", "斯卡蒂", "能天使", "冻河", None]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({}, "已经被 /actions/1 之前补上的第 2 个动作（待确认项 p1） 部署的 能天使 占用"),
        ({}, "用 departures 写明它在哪里离场"),
        ({"departures": [{"unit": 1, "pointer": "/actions/2"}]}, "格子 [2, 0] 已经被"),
        ({"departures": [{"unit": 0, "pointer": "/actions/1"}]}, "格子 [2, 0] 已经被"),
        ({"departures": [{"unit": 2, "pointer": "/actions/1"}]}, "一个部署动作的下标（从 0 数），现在是 2"),
        ({"departures": [{"unit": 1, "pointer": "/actions/0"}]}, "不能早于这一项的位置，现在是 '/actions/0'"),
        ({"departures": [{"unit": 1, "pointer": "/actions/9"}]}, "现在是 '/actions/9'"),
        ({"departures": {}}, "departures 必须是数组"),
        (
            {"chosen": "none_missing", "actions": [], "departures": [{"unit": 1, "pointer": "/actions/1"}]},
            "还写着补上的部署的离场",
        ),
    ],
    ids=[
        *("still-there", "still-there-hint", "leaves-after-the-reuse", "another-unit-leaves"),
        *("no-such-unit", "before-the-item", "past-the-end", "not-a-list", "nothing-inserted"),
    ],
)
def test_inserted_operator_keeps_its_tile_until_it_leaves(tmp_path, shas, answer, expected):
    proc, out = finalize(tmp_path, _tile_reused_draft(shas, answer))
    assert proc.returncode == 5 and expected in proc.stdout, proc.stdout
    assert not out.exists()


def test_inserted_departure_between_two_later_actions(tmp_path, shas):
    # 补在冻河（/actions/1）之前的能天使，到冻河部署以后、德克萨斯再用这一格之前才离场；同一位置补的动作排在离场之后
    deploys = [
        deploy(18.0, "塔露拉", location=(1, 0)),
        deploy(45.0, "冻河", location=(2, 1)),
        deploy(50.0, "德克萨斯", location=(0, 1)),
    ]
    obs = replace(observe(deploys), missed_deploys=(missed_deploy(30.0),))
    draft = compile_draft(obs, {"maa": shas[0], "gamedata": shas[1]}, "v6.7.0")
    (item,) = draft["pending"]
    angel = {"type": "Deploy", "name": "能天使", "location": [2, 0], "direction": "Left"}
    item.update(chosen="inserted", actions=[angel], departures=[{"unit": 0, "pointer": "/actions/2"}])
    _add_review("p9", "/actions/2", "inserted", [{**angel, "name": "阿米娅"}])(draft)
    draft["copilot"]["opers"] += [{"name": n, "skill": 1, "skill_usage": 0} for n in ("能天使", "阿米娅")]
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    names = [a.get("name") for a in json.loads(out.read_text("utf-8"))["actions"]]
    assert names == ["塔露拉", "能天使", "冻河", "阿米娅", "德克萨斯", None]


def test_several_review_items_at_one_position_keep_their_order(tmp_path, draft):
    _add_review("p6", "/actions/5", "inserted", [{"type": "SpeedUp"}])(draft)
    _add_review(
        "p7", "/actions/5", "inserted", [{"type": "Deploy", "name": "冻河", "location": [2, 1], "direction": "Up"}]
    )(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    actions = json.loads(out.read_text("utf-8"))["actions"]
    assert [a["type"] for a in actions[3:]] == ["SpeedUp", "Deploy", "SkillDaemon"]


def test_actions_inserted_around_a_deleted_action_keep_their_sides(tmp_path, draft):
    # 夹具里 p3 删除 /actions/4。先列“在它之后补”（/actions/5 之前），再列“在它之前补”（/actions/4 之前）：
    # 删除以后两项落在同一个位置，仍按原来的先后排，之前补的在前
    _add_review("p6", "/actions/5", "inserted", [{"type": "SpeedUp"}])(draft)
    before = {"type": "Deploy", "name": "冻河", "location": [2, 1], "direction": "Up"}
    _add_review("p7", "/actions/4", "inserted", [before])(draft)
    proc, out = finalize(tmp_path, draft)
    assert proc.returncode == 0, proc.stdout
    actions = json.loads(out.read_text("utf-8"))["actions"]
    assert actions[3:] == [before, {"type": "SpeedUp"}, {"type": "SkillDaemon"}]
