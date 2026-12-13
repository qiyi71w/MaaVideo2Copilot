import json

import pytest

from maavideo2copilot.draft import Thresholds, compile_draft
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    DeploymentObservation,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Direction,
    Estimate,
    Evidence,
    Flag,
    Source,
    SpeedState,
    SpeedToggle,
    TimeSpan,
)

RESOURCES = {"maa": "a" * 40, "gamedata": "b" * 40}
# 时机条件和前置延时，按 ADR-0002 一律不写。这里写死，不引用生产代码的常量。
TIMING_FIELDS = ("kills", "costs", "cost_changes", "cooling", "elapsed_time", "pre_delay")
FULL_SOURCE = Source(video="sample.mp4", bv="BV1xx411c7mD", part=4, up="示例作者")


def evidence(t: float, note: str = "部署") -> tuple[Evidence, ...]:
    return (Evidence(image=f"evidence/{t:06.1f}.png", note=note, video_time=t),)


PRE_BATTLE = evidence(5.0, "开战前画面")


def cands(*pairs) -> tuple[Candidate, ...]:
    return tuple(Candidate(value, confidence) for value, confidence in pairs)


def deploy(t: float, name: str, *, operator=None, direction=None, flags=(), location=(1, 1)) -> DeployEvent:
    return DeployEvent(
        video_time=t,
        operator=operator if operator is not None else cands((name, 0.99)),
        skill=cands((2, 0.99)),
        elite=cands((2, 0.4), (1, 0.35)),
        location=cands((location, 0.99)),
        direction=direction if direction is not None else cands((Direction.RIGHT, 0.99)),
        evidence=evidence(t),
        flags=frozenset(flags),
    )


def observe(
    deployments, *, toggles=(), initial=1, roster=(), source=FULL_SOURCE, difficulty=None
) -> DeploymentObservation:
    return DeploymentObservation(
        source=source,
        battle=TimeSpan(12.0, 104.0),
        stage=Estimate(cands(("act56side_ex04", 0.97)), evidence(10.0, "转场标题")),
        difficulty=difficulty or DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON, PRE_BATTLE),
        roster=tuple(roster),
        initial_speed=SpeedState(initial, evidence(12.0, "倍速指示")),
        speed_toggles=tuple(SpeedToggle(t, evidence(t, "倍速切换")) for t in toggles),
        deployments=tuple(deployments),
        battle_end=Evidence("evidence/end.png", "第一张结算画面", 104.0),
    )


def compile_(obs, **kwargs):
    return compile_draft(obs, RESOURCES, "v6.7.0", **kwargs)


def items_at(draft, pointer):
    return [p for p in draft["pending"] if p["pointer"] == pointer]


def test_speed_actions_sit_where_toggles_happen_and_skill_daemon_is_last():
    obs = observe(
        [deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯"), deploy(45.0, "冻河")],
        toggles=(25.0, 60.0),
    )
    actions = compile_(obs)["copilot"]["actions"]
    assert [(a["type"], a.get("name")) for a in actions] == [
        ("Deploy", "塔露拉"),
        ("SpeedUp", None),
        ("Deploy", "德克萨斯"),
        ("Deploy", "冻河"),
        ("SpeedUp", None),
        ("SkillDaemon", None),
    ]


def test_deploy_actions_follow_deploy_time_not_input_order():
    obs = observe([deploy(45.0, "冻河"), deploy(18.0, "塔露拉")])
    assert [a.get("name") for a in compile_(obs)["copilot"]["actions"]] == ["塔露拉", "冻河", None]


def test_opening_2x_adds_leading_speed_action_with_operation_item():
    obs = observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯")], toggles=(50.0,), initial=2)
    draft = compile_(obs)
    actions = draft["copilot"]["actions"]
    assert [a["type"] for a in actions] == ["SpeedUp", "Deploy", "Deploy", "SpeedUp", "SkillDaemon"]
    [item] = items_at(draft, "/actions/0")
    assert item["kind"] == "action"
    assert [c["value"] for c in item["candidates"]] == ["keep", "delete"]
    assert item["chosen"] is None
    assert item["evidence"] == [{"image": "evidence/0012.0.png", "note": "倍速指示", "video_time": 12.0}]

    one_x = compile_(observe([deploy(18.0, "塔露拉")], toggles=(50.0,), initial=1))
    assert [a["type"] for a in one_x["copilot"]["actions"]] == ["Deploy", "SpeedUp", "SkillDaemon"]
    assert all(p["kind"] == "field" for p in one_x["pending"])


def test_redeploy_item_points_at_the_whole_action_with_keep_or_delete():
    obs = observe([deploy(18.0, "德克萨斯"), deploy(60.0, "德克萨斯", flags=[Flag.REDEPLOY], location=(2, 1))])
    draft = compile_(obs)
    assert draft["copilot"]["actions"][1] == {
        "type": "Deploy",
        "name": "德克萨斯",
        "location": [2, 1],
        "direction": "Right",
    }
    [item] = items_at(draft, "/actions/1")
    assert item["kind"] == "action"
    assert "里程碑 1 不生成撤退动作" in item["reason"]
    assert [c["value"] for c in item["candidates"]] == ["keep", "delete"]
    assert [o["name"] for o in draft["copilot"]["opers"]] == ["德克萨斯"]


def test_not_in_roster_item_offers_recognized_names_then_undeployed_roster():
    obs = observe(
        [
            deploy(18.0, "塔露拉"),
            deploy(30.0, "", operator=cands(("德克萨斯", 0.03), ("能天使", 0.95)), flags=[Flag.NOT_IN_ROSTER]),
            deploy(45.0, "冻河"),
        ],
        roster=("塔露拉", "德克萨斯", "冻河", "斯卡蒂"),
    )
    draft = compile_(obs)
    assert draft["copilot"]["actions"][1]["name"] == "能天使"
    [item] = items_at(draft, "/actions/1/name")
    assert item["kind"] == "field"
    assert "不在编队名单内" in item["reason"]
    assert [(c["value"], c["confidence"]) for c in item["candidates"]] == [
        ("能天使", 0.95),
        ("德克萨斯", 0.03),
        ("冻河", None),
        ("斯卡蒂", None),
    ]


@pytest.mark.parametrize(
    ("direction", "pending"),
    [
        (cands((Direction.UP, 0.9)), False),
        (cands((Direction.UP, 0.89)), True),
        (cands((Direction.UP, 0.899)), True),
        (cands((Direction.UP, 0.8999999995)), True),
        (cands((Direction.UP, 0.95), (Direction.RIGHT, 0.75)), False),
        (cands((Direction.UP, 0.95), (Direction.RIGHT, 0.76)), True),
        (cands((Direction.UP, 0.999), (Direction.RIGHT, 0.8)), True),
        ((), True),
    ],
    ids=[
        "top-at-threshold",
        "top-below",
        "top-just-below",
        "top-a-hair-below",
        "margin-at-threshold",
        "margin-below",
        "margin-just-below",
        "no-candidates",
    ],
)
def test_threshold_boundaries(direction, pending):
    draft = compile_(observe([deploy(18.0, "塔露拉", direction=direction)]))
    assert bool(items_at(draft, "/actions/0/direction")) == pending
    expected = direction[0].value.value if direction else None
    assert draft["copilot"]["actions"][0]["direction"] == expected


@pytest.mark.parametrize(
    ("direction", "reason"),
    [
        (cands((Direction.UP, 0.899)), "最高把握 0.899 低于 0.9"),
        (cands((Direction.UP, 0.999), (Direction.RIGHT, 0.8)), "最高与次高把握之差 0.199 低于 0.2"),
    ],
    ids=["top", "margin"],
)
def test_reason_shows_values_just_below_a_threshold_without_rounding_them_up(direction, reason):
    draft = compile_(observe([deploy(18.0, "塔露拉", direction=direction)]))
    assert [p["reason"] for p in items_at(draft, "/actions/0/direction")] == [reason]


def test_thresholds_are_configurable():
    obs = observe([deploy(18.0, "塔露拉", direction=cands((Direction.UP, 0.6), (Direction.RIGHT, 0.45)))])
    assert items_at(compile_(obs), "/actions/0/direction")
    relaxed = compile_(obs, thresholds=Thresholds(min_confidence=0.5, min_margin=0.1))
    assert not items_at(relaxed, "/actions/0/direction")


def test_doc_names_stage_operators_source_and_tool():
    obs = observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯")])
    doc = compile_(obs)["copilot"]["doc"]
    assert "act56side_ex04" in doc["title"]
    assert "塔露拉" in doc["title"] and "德克萨斯" in doc["title"]
    assert "https://www.bilibili.com/video/BV1xx411c7mD?p=4" in doc["details"]
    assert "UP 主：示例作者" in doc["details"]
    assert "由工具生成" in doc["details"]

    bare = compile_(observe([deploy(18.0, "塔露拉")], source=Source(video="sample.mp4")))["copilot"]["doc"]
    assert "由工具生成" in bare["details"]
    assert "来源" not in bare["details"] and "sample.mp4" not in bare["details"]


@pytest.mark.parametrize(
    ("decision", "value", "note", "images"),
    [
        (DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON, PRE_BATTLE), 2, "拍到了“开始突袭”的画面", 1),
        (
            DifficultyDecision(Difficulty.NORMAL, DifficultyBasis.NORMAL_PRE_BATTLE, PRE_BATTLE),
            1,
            "拍到了普通的开战前画面",
            1,
        ),
        (DifficultyDecision(Difficulty.NORMAL, DifficultyBasis.NO_PRE_BATTLE), 1, "没有拍到开战前画面，按普通", 0),
        (DifficultyDecision(Difficulty.BOTH, DifficultyBasis.ARGUMENT), 3, "由参数 --difficulty 指定", 0),
    ],
    ids=["raid-button", "normal-screen", "no-screen", "argument-both"],
)
def test_difficulty_is_written_with_its_basis_and_never_pending(decision, value, note, images):
    draft = compile_(observe([deploy(18.0, "塔露拉")], difficulty=decision))
    assert draft["copilot"]["difficulty"] == value
    assert draft["difficulty_basis"]["note"] == note
    assert len(draft["difficulty_basis"]["evidence"]) == images
    assert not items_at(draft, "/difficulty")


def test_every_action_has_evidence():
    obs = observe(
        [deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯", flags=[Flag.REDEPLOY])],
        toggles=(25.0,),
        initial=2,
    )
    draft = compile_(obs)
    assert len(draft["evidence"]) == len(draft["copilot"]["actions"]) == 5
    assert all(draft["evidence"])
    assert draft["evidence"][-1] == [{"image": "evidence/end.png", "note": "第一张结算画面", "video_time": 104.0}]


def test_no_action_carries_timing_conditions():
    obs = observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯")], toggles=(25.0,), initial=2)
    for action in compile_(obs)["copilot"]["actions"]:
        assert not set(action) & set(TIMING_FIELDS)


def test_elite_never_reaches_the_draft():
    draft = compile_(observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯")]))
    assert "elite" not in json.dumps(draft)
    assert all(set(o) == {"name", "skill", "skill_usage", "generated"} for o in draft["copilot"]["opers"])


def test_skill_usage_is_always_pending_and_skill_takes_top_candidate():
    draft = compile_(observe([deploy(18.0, "塔露拉")]))
    assert draft["copilot"]["opers"] == [{"name": "塔露拉", "skill": 2, "skill_usage": None, "generated": True}]
    [usage] = items_at(draft, "/opers/0/skill_usage")
    assert usage["kind"] == "field" and usage["candidates"] == []
    assert not items_at(draft, "/opers/0/skill")
