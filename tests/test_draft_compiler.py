import json
import pickle
from dataclasses import replace

import pytest

from maavideo2copilot.draft import Threshold, Thresholds, compile_draft
from maavideo2copilot.observation import (
    CameraMove,
    Candidate,
    CardCost,
    ClockSegment,
    DeployEvent,
    DeploymentObservation,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Direction,
    Doubt,
    Estimate,
    Evidence,
    Flag,
    GameClock,
    MissedDeploy,
    PossibleCut,
    SkillEvent,
    SkillInfo,
    SkillTrigger,
    Source,
    SpeedState,
    SpeedToggle,
    TimeSpan,
    UnitKind,
    UnitSelect,
    UnsureSpan,
)

RESOURCES = {"maa": "a" * 40, "gamedata": "b" * 40}
FULL_SOURCE = Source(video="sample.mp4", bv="BV1xx411c7mD", part=4, up="示例作者")


def evidence(t: float, note: str = "部署") -> tuple[Evidence, ...]:
    return (Evidence(image=f"evidence/{t:06.1f}.png", note=note, video_time=t),)


PRE_BATTLE = evidence(5.0, "开战前画面")


def cands(*pairs) -> tuple[Candidate, ...]:
    return tuple(Candidate(value, confidence) for value, confidence in pairs)


def deploy(t: float, name: str, *, operator=None, direction=None, flags=(), location=(1, 1)) -> DeployEvent:
    return DeployEvent(
        video_time=t,
        name=operator if operator is not None else cands((name, 0.99)),
        skill=cands((2, 0.99)),
        elite=cands((2, 0.4), (1, 0.35)),
        location=cands((location, 0.99)),
        direction=direction if direction is not None else cands((Direction.RIGHT, 0.99)),
        evidence=evidence(t),
        flags=frozenset(flags),
    )


def observe(
    deployments, *, toggles=(), initial=1, roster=(), source=FULL_SOURCE, difficulty=None, cuts=(), moves=()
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
        possible_cuts=tuple(cuts),
        camera_moves=tuple(moves),
    )


def camera_move(t: float, estimated: bool = False) -> CameraMove:
    """t 秒镜头移动，2 秒后新视角稳定下来；移动前击杀数 11。"""
    pictures = (
        Evidence(f"camera-{t:05.1f}-before.jpg", "镜头移动前", t),
        Evidence(f"camera-{t:05.1f}-after.jpg", "镜头移动后", t + 2.0),
    )
    return CameraMove(t, t + 2.0, 11, estimated, pictures)


def test_camera_move_hint_marks_the_position_before_the_next_action():
    deploys = [deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯", flags={Flag.VIEW_UNKNOWN}), deploy(45.0, "冻河")]
    draft = compile_(observe(deploys, moves=(camera_move(25.0),)))
    (hint,) = draft["hints"]
    assert (hint["id"], hint["pointer"], hint["kind"]) == ("h1", "/actions/1", "camera_move")
    assert "击杀数 11" in hint["message"] and "MoveCamera" in hint["message"] and "列为待确认项" in hint["message"]
    assert [e["image"] for e in hint["evidence"]] == ["camera-025.0-before.jpg", "camera-025.0-after.jpg"]
    # 移动以后视角估不出来的部署：格子列为待确认项，原因写明；不写移动镜头动作
    (item,) = items_at(draft, "/actions/1/location")
    assert "镜头移动以后" in item["reason"] and "估不出来" in item["reason"]
    assert all(a["type"] != "MoveCamera" for a in draft["copilot"]["actions"])
    # 估出了视角：提示照样有，说明格子按移动后的视角写
    (hint,) = compile_(observe(deploys, moves=(camera_move(25.0, estimated=True),)))["hints"]
    assert "按移动后的视角写" in hint["message"]


def test_deploy_while_the_camera_moves_is_pending_with_its_own_reason():
    draft = compile_(observe([deploy(26.0, "德克萨斯", flags={Flag.VIEW_MOVING})], moves=(camera_move(25.0),)))
    (item,) = items_at(draft, "/actions/0/location")
    assert "镜头移动的过程中" in item["reason"]


def test_camera_move_after_the_last_deploy_still_has_a_hint():
    draft = compile_(observe([deploy(18.0, "塔露拉")], toggles=(60.0,), moves=(camera_move(50.0),)))
    (hint,) = draft["hints"]
    # 位置在部署之后、倍速切换之前；照样提醒补移动镜头动作，带移动前后的画面；不阻止定稿，也不写这个动作
    assert (hint["pointer"], hint["kind"]) == ("/actions/1", "camera_move")
    assert "MoveCamera" in hint["message"] and "没有部署" in hint["message"]
    assert len(hint["evidence"]) == 2
    assert not [p for p in draft["pending"] if p["pointer"].startswith("/actions/1")]
    assert all(a["type"] != "MoveCamera" for a in draft["copilot"]["actions"])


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


def test_each_action_has_its_video_time_and_game_clock_outside_the_copilot():
    # 12–16 秒 1 倍速，16 秒起 2 倍速（相邻两帧的中点切换）
    game = GameClock((12.0, 20.0, 104.0), (1.0, 2.0, 2.0), scale=1.0, ratio=1.01, increments=80, seconds=75.0)
    obs = replace(observe([deploy(18.0, "塔露拉")], toggles=(20.0,)), game_clock=game)
    draft = compile_(obs)
    assert draft["action_times"] == [
        {"video_time": 18.0, "game_time": 8.0, "game_time_error": None},
        {"video_time": 20.0, "game_time": 12.0, "game_time_error": None},
        {"video_time": 104.0, "game_time": 180.0, "game_time_error": None},
    ]
    assert draft["game_clock"] == {
        "scale": 1.0,
        "ratio": 1.01,
        "increments": 80,
        "seconds": 75.0,
        "segments": [],
        "unsure": [],
    }
    # 游戏时钟不写进作业（ADR-0002）
    assert "game_time" not in json.dumps(draft["copilot"])
    without = compile_(observe([deploy(18.0, "塔露拉")]))
    assert [t["game_time"] for t in without["action_times"]] == [None, None]
    assert without["game_clock"] is None


def test_actions_near_a_post_edit_speed_switch_carry_the_clock_error():
    """中途变过速、分段换算的对局：变速分界附近说不准的时间段里的动作带上游戏时钟可能差的秒数，供量延迟时排除。"""
    segments = (ClockSegment(10.0, 50.0, 1.0, 1.01, 40, 40.0), ClockSegment(50.0, 104.0, 1.6, 1.6, 50, 30.0))
    game = GameClock(
        (10.0, 50.0, 104.0), (1.0, 1.6, 1.6), None, 1.3, 90, 70.0, segments, (UnsureSpan(48.0, 52.0, 1.2),)
    )
    obs = replace(observe([deploy(18.0, "塔露拉"), deploy(51.0, "冻河")]), game_clock=game)
    draft = compile_(obs)
    assert [t["game_time_error"] for t in draft["action_times"]] == [None, 1.2, None]
    assert draft["game_clock"]["scale"] is None
    assert [s["scale"] for s in draft["game_clock"]["segments"]] == [1.0, 1.6]
    assert draft["game_clock"]["unsure"] == [{"start": 48.0, "end": 52.0, "error": 1.2}]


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


def test_unexplained_redeploy_item_points_at_the_whole_action_with_keep_or_delete():
    # 同一名干员第二次部署，之前没有它的撤退，离场列表里也没有它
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
    # 说清为什么要核对（同一名干员又部署了、之前没看到它撤下）和怎么处理
    assert "同一名干员再次部署" in item["reason"] and "没有看到上一次部署的它撤退或离场" in item["reason"]
    assert "保留还是删除" in item["reason"]
    assert [c["value"] for c in item["candidates"]] == ["keep", "delete"]
    assert [o["name"] for o in draft["copilot"]["opers"]] == ["德克萨斯"]


def test_not_in_roster_item_offers_recognized_names_then_undeployed_roster():
    obs = observe(
        [
            deploy(18.0, "塔露拉"),
            deploy(30.0, "", operator=cands(("德克萨斯", 0.03), ("能天使", 0.949)), flags=[Flag.NOT_IN_ROSTER]),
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
        ("能天使", 0.949),
        ("德克萨斯", 0.03),
        ("冻河", None),
        ("斯卡蒂", None),
    ]


@pytest.mark.parametrize(
    ("name", "asked"),
    [
        (cands(("能天使", 0.95)), False),
        (cands(("能天使", 0.949)), True),
        (cands(("能天使", 0.95), ("德克萨斯", 0.8)), True),  # 和次高的差距不够，本来就要问
    ],
    ids=["at-0.95", "just-below", "close-second"],
)
def test_operator_outside_the_roster_is_asked_only_when_the_name_is_not_read_clearly(name, asked):
    event = deploy(18.0, "", operator=name, flags=[Flag.NOT_IN_ROSTER])
    draft = compile_(observe([event], roster=("塔露拉", "冻河")))
    assert draft["copilot"]["actions"][0]["name"] == draft["copilot"]["opers"][0]["name"] == "能天使"
    items = items_at(draft, "/actions/0/name")
    assert bool(items) == asked
    if asked:
        assert "不在编队名单内" in items[0]["reason"]
        assert [c["value"] for c in items[0]["candidates"]][-2:] == ["塔露拉", "冻河"]


@pytest.mark.parametrize(
    ("name", "skill", "flags", "written", "asked"),
    [
        (0.99, cands((3, 0.4)), (), 3, False),
        (0.99, cands((3, 0.4), (1, 0.1)), (), 3, True),
        (0.99, (), (), None, True),
        (0.89, cands((3, 0.4)), (), 3, True),
        (0.95, cands((3, 0.4)), (Flag.NOT_IN_ROSTER,), 3, False),
        (0.94, cands((3, 0.4)), (Flag.NOT_IN_ROSTER,), 3, True),
    ],
    ids=["one-skill", "two-skills", "unread", "name-asked", "off-roster-adopted", "off-roster-asked"],
)
def test_the_only_matching_skill_is_adopted_once_the_name_is_settled(name, skill, flags, written, asked):
    event = replace(deploy(18.0, "", operator=cands(("能天使", name)), flags=flags), skill=skill)
    draft = compile_(observe([event], roster=("塔露拉",)))
    assert draft["copilot"]["opers"][0]["skill"] == written
    assert bool(items_at(draft, "/opers/0/skill")) == asked


@pytest.mark.parametrize(
    ("first", "second", "written", "asked"),
    [
        (cands((3, 0.4)), cands((3, 0.5)), 3, False),
        (cands((3, 0.4)), (), 3, False),
        (cands((3, 0.4)), cands((1, 0.5)), 3, True),
        ((), cands((3, 0.5)), None, True),
    ],
    ids=["same-skill", "second-unread", "different-skills", "first-unread"],
)
def test_redeployed_operator_keeps_the_skill_question_when_the_readings_disagree(first, second, written, asked):
    obs = observe(
        [
            replace(deploy(18.0, "能天使"), skill=first),
            replace(deploy(60.0, "能天使", location=(2, 1)), skill=second),
        ]
    )
    draft = compile_(obs)
    [entry] = draft["copilot"]["opers"]
    assert entry["skill"] == written
    assert bool(items_at(draft, "/opers/0/skill")) == asked


# 边界测试用一组写明的阈值（各字段都是 0.9、0.2），和校准出来的默认值无关。
BAR = Threshold(min_confidence=0.9, min_margin=0.2)
STRICT = Thresholds(name=BAR, skill=BAR, location=BAR, direction=BAR, other=BAR)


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
    draft = compile_(observe([deploy(18.0, "塔露拉", direction=direction)]), thresholds=STRICT)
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
    draft = compile_(observe([deploy(18.0, "塔露拉", direction=direction)]), thresholds=STRICT)
    assert [p["reason"] for p in items_at(draft, "/actions/0/direction")] == [reason]


def test_thresholds_are_configurable_per_field():
    obs = observe([deploy(18.0, "塔露拉", direction=cands((Direction.UP, 0.6), (Direction.RIGHT, 0.45)))])
    assert items_at(compile_(obs, thresholds=STRICT), "/actions/0/direction")
    relaxed = Threshold(min_confidence=0.5, min_margin=0.1)
    assert items_at(compile_(obs, thresholds=replace(STRICT, location=relaxed)), "/actions/0/direction")
    assert not items_at(compile_(obs, thresholds=replace(STRICT, direction=relaxed)), "/actions/0/direction")


def free(event, **changes):
    return replace(event, direction_free=True, **changes)


def test_rotation_symmetric_operator_gets_the_most_likely_direction_without_an_item():
    split = cands((Direction.UP, 0.6), (Direction.RIGHT, 0.45))
    obs = observe([free(deploy(18.0, "塞雷娅", direction=split)), free(deploy(30.0, "米格鲁", direction=()))])
    draft = compile_(obs, thresholds=STRICT)
    assert [a.get("direction") for a in draft["copilot"]["actions"][:2]] == ["Up", "Right"]
    assert not [p for p in draft["pending"] if p["pointer"].endswith("/direction")]


def test_free_direction_is_still_asked_while_the_unit_itself_is_unsettled():
    off_roster = cands(("塞雷娅", 0.94))
    split = cands((Direction.UP, 0.6), (Direction.RIGHT, 0.45))
    either = cands((UnitKind.OPERATOR, 0.5), (UnitKind.SUMMON, 0.5))
    obs = observe(
        [
            free(deploy(18.0, "", operator=cands(("塞雷娅", 0.6)), direction=split)),  # 名字拿不准
            # 不在编队名单内，名字也不够准
            free(deploy(30.0, "", operator=off_roster, direction=split, flags=[Flag.NOT_IN_ROSTER])),
            free(deploy(45.0, "塞雷娅", direction=split), kind=either),  # 类别分不开
        ],
        roster=("米格鲁",),
    )
    draft = compile_(obs, thresholds=STRICT)
    assert all(items_at(draft, f"/actions/{i}/direction") for i in range(3))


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
        (DifficultyDecision(Difficulty.BOTH, DifficultyBasis.ARGUMENT), 3, "由参数 --difficulty 指定", 0),
    ],
    ids=["raid-button", "normal-screen", "argument-both"],
)
def test_decided_difficulty_is_written_with_its_basis_and_not_pending(decision, value, note, images):
    draft = compile_(observe([deploy(18.0, "塔露拉")], difficulty=decision))
    assert draft["copilot"]["difficulty"] == value
    assert draft["difficulty_basis"]["note"] == note
    assert len(draft["difficulty_basis"]["evidence"]) == images
    assert not items_at(draft, "/difficulty")


def card(name, seen, data, normal, raid, *, elite=2, potential=2) -> CardCost:
    return CardCost(
        name,
        seen,
        data,
        elite,
        potential,
        frozenset(normal),
        frozenset(raid),
        Evidence(f"{name}-cards.jpg", "卡片", 20.0),
    )


TALULAH_RAID = card("塔露拉", 46, (23,), range(21, 24), (42, 44, 46))
ANGELINA = card("予愿安洁莉娜", 18, (18,), range(17, 19), range(17, 19), potential=1)


def unseen(*order, cards=()) -> DifficultyDecision:
    return DifficultyDecision(order[0], DifficultyBasis.NO_PRE_BATTLE, (), order, tuple(cards))


def test_unseen_difficulty_is_pending_with_raid_first_when_cards_say_so():
    decision = unseen(Difficulty.RAID, Difficulty.NORMAL, cards=(ANGELINA, TALULAH_RAID))
    draft = compile_(observe([deploy(18.0, "塔露拉")], difficulty=decision))
    [item] = items_at(draft, "/difficulty")
    assert draft["copilot"]["difficulty"] == 2
    assert [c["value"] for c in item["candidates"]] == [2, 1]
    assert all(c["confidence"] is None for c in item["candidates"])
    assert "没有拍到本关的开战前画面" in item["reason"] and "另一种模式下打" in item["reason"]
    assert "突袭排在前面" in item["reason"]
    assert (
        "塔露拉的卡 46 费，数据里 23 费（精二，潜能最多减 2 费），普通下应是 21–23 费，差 23 费，"
        "突袭下应是 42、44、46 费，对得上" in item["reason"]
    )
    assert "予愿安洁莉娜" not in item["reason"]  # 两种难度下都对得上的卡不提
    assert [e["image"] for e in item["evidence"]] == ["塔露拉-cards.jpg"]
    assert draft["difficulty_basis"] == {"note": "没有拍到本关的开战前画面，难度列为待确认项", "evidence": []}


def test_raid_button_against_normal_life_is_pending_with_both_screens():
    screens = (*PRE_BATTLE, *evidence(13.5, "对局里的目标生命是 3"))
    order = (Difficulty.RAID, Difficulty.NORMAL)
    decision = DifficultyDecision(Difficulty.RAID, DifficultyBasis.LIFE_CONFLICT, screens, order)
    draft = compile_(observe([deploy(18.0, "塔露拉")], difficulty=decision))
    [item] = items_at(draft, "/difficulty")
    assert draft["copilot"]["difficulty"] == 2
    assert [(c["value"], c["confidence"]) for c in item["candidates"]] == [(2, None), (1, None)]
    assert "目标生命却是普通，两者不一致" in item["reason"] and "突袭排在前面" in item["reason"]
    assert "没有拍到" not in item["reason"] and "卡片费用" not in item["reason"]
    images = [e.image for e in screens]
    assert [e["image"] for e in item["evidence"]] == images
    assert [e["image"] for e in draft["difficulty_basis"]["evidence"]] == images
    assert "两者不一致" in draft["difficulty_basis"]["note"] and "暂按突袭" in draft["difficulty_basis"]["note"]


@pytest.mark.parametrize(
    ("cards", "lead"),
    [
        ((), "没有读到能和游戏数据比较的卡片费用，普通排在前面"),
        ((ANGELINA,), "读到的卡片费用在普通和突袭下都一样，看不出难度，普通排在前面"),
        ((card("塔露拉", 22, (23,), range(21, 24), (42, 44, 46)),), "待部署区的卡片费用更像普通，普通排在前面"),
    ],
    ids=["no-cards", "same-both", "fits-normal"],
)
def test_unseen_difficulty_keeps_normal_first_and_says_why(cards, lead):
    draft = compile_(
        observe([deploy(18.0, "塔露拉")], difficulty=unseen(Difficulty.NORMAL, Difficulty.RAID, cards=cards))
    )
    [item] = items_at(draft, "/difficulty")
    assert draft["copilot"]["difficulty"] == 1
    assert [c["value"] for c in item["candidates"]] == [1, 2]
    assert lead in item["reason"]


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


def test_elite_never_reaches_the_draft():
    draft = compile_(observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯")]))
    assert "elite" not in json.dumps(draft)
    assert all(set(o) == {"name", "skill", "skill_usage", "generated"} for o in draft["copilot"]["opers"])


MANUAL_SKILLS = (
    SkillInfo(1, SkillTrigger.MANUAL),
    SkillInfo(2, SkillTrigger.MANUAL),
    SkillInfo(3, SkillTrigger.MANUAL),
)


def released(d: int, t: float, *, trigger=SkillTrigger.MANUAL, unsure=False, gives_cost=False) -> SkillEvent:
    if trigger == SkillTrigger.AUTO:
        return SkillEvent(d, trigger, t, None, None, gives_cost)
    return SkillEvent(
        d, trigger, t - 3.0, t, None if unsure else t, gives_cost, unsure=unsure, evidence=evidence(t, "释放技能")
    )


def with_skills(obs, *events, unread=()) -> DeploymentObservation:
    return replace(obs, skill_events=tuple(events), skill_unread=tuple(unread))


@pytest.mark.parametrize(
    ("events", "usage", "times"),
    [
        ((released(0, 30.0), released(0, 60.0)), 1, None),  # 多次即时释放：好了就用
        ((released(0, 30.0),), 2, 1),  # 一次：好了就用，仅一次
        ((), 0, None),  # 没释放：不自动
        ((released(0, 18.0, trigger=SkillTrigger.AUTO),), 0, None),  # 自动触发：不写技能动作，也不用 MAA 去点
    ],
)
def test_skill_usage_follows_releases_seen_and_is_not_pending(events, usage, times):
    draft = compile_(with_skills(observe([deploy(18.0, "塔露拉")]), *events))
    (oper,) = draft["copilot"]["opers"]
    assert (oper["skill_usage"], oper.get("skill_times")) == (usage, times)
    assert not items_at(draft, "/opers/0/skill_usage")
    assert all(a["type"] in ("Deploy", "SkillDaemon") for a in draft["copilot"]["actions"])


def test_unclear_releases_keep_the_guess_and_ask_with_the_reason():
    obs = observe([deploy(18.0, "塔露拉"), deploy(20.0, "冻河", location=(2, 2))])
    draft = compile_(with_skills(obs, released(0, 30.0, unsure=True), unread=(1,)))
    assert [o["skill_usage"] for o in draft["copilot"]["opers"]] == [0, 0]
    [unsure] = items_at(draft, "/opers/0/skill_usage")
    assert "点开这名干员时技能是就绪的" in unsure["reason"] and "就绪标记还在" in unsure["reason"]
    assert [c["value"] for c in unsure["candidates"]] == [0, 2]  # 放了一次或没放
    [unread] = items_at(draft, "/opers/1/skill_usage")
    assert "就绪标记大半时间在画面外或被界面挡住" in unread["reason"] and "看不出放过几次技能" in unread["reason"]


def test_skill_number_is_not_asked_when_it_cannot_change_execution():
    unsure = cands((2, 0.5), (3, 0.4))
    manual = replace(deploy(18.0, "塔露拉"), skill=unsure, skills=MANUAL_SKILLS)
    draft = compile_(observe([manual]))
    assert draft["copilot"]["opers"][0]["skill"] == 2
    assert not items_at(draft, "/opers/0/skill")
    # 放过技能：带哪个技能会影响执行，照问
    draft = compile_(with_skills(observe([manual]), released(0, 30.0)))
    assert items_at(draft, "/opers/0/skill")
    # 可能的技能里有自动触发的（或被动），照问
    auto = replace(manual, skills=(*MANUAL_SKILLS[:2], SkillInfo(3, SkillTrigger.AUTO)))
    assert items_at(compile_(observe([auto])), "/opers/0/skill")
    passive = replace(manual, skills=(*MANUAL_SKILLS[:2], SkillInfo(3, SkillTrigger.PASSIVE)))
    assert items_at(compile_(observe([passive])), "/opers/0/skill")


@pytest.mark.parametrize(
    ("trigger", "confidence", "ready", "asked"),
    [
        (SkillTrigger.AUTO, 0.4, True, True),
        (SkillTrigger.PASSIVE, 0.4, True, True),
        (SkillTrigger.AUTO, 0.4, False, False),
        (SkillTrigger.PASSIVE, 0.4, False, False),
        (SkillTrigger.MANUAL, 0.4, True, False),
        (SkillTrigger.AUTO, 0.7, True, False),  # 技能名读得准，以面板为准
    ],
    ids=["auto", "passive", "auto-no-marker", "passive-no-marker", "manual", "auto-read-clearly"],
)
def test_the_only_matching_skill_is_asked_when_a_ready_marker_contradicts_it(trigger, confidence, ready, asked):
    # 就绪标记只有手动技能有；读得不准的技能名却只对得上自动触发或被动的技能。标记出现在第二次部署时也算
    skills = (*MANUAL_SKILLS[:2], SkillInfo(3, trigger))
    first = replace(deploy(18.0, "塔露拉"), skill=cands((3, confidence)), skills=skills)
    second = replace(first, video_time=60.0, location=cands(((2, 1), 0.99)))
    marker = [released(1, 70.0, unsure=True)] if ready else []
    draft = compile_(with_skills(observe([first, second]), *marker))
    assert draft["copilot"]["opers"][0]["skill"] == 3
    assert bool(items_at(draft, "/opers/0/skill")) == asked
    # 几技能没定时技能用法照看不清的那次释放提问；定下是自动触发或被动的就不问
    usage_asked = ready and (asked or trigger == SkillTrigger.MANUAL)
    assert bool(items_at(draft, "/opers/0/skill_usage")) == usage_asked


def test_select_and_skill_events_sit_on_the_timeline_with_every_field():
    select = UnitSelect(25.0, 26.0, 0, cands(("塔露拉", 0.9)), cands((2, 0.9)), None, evidence(25.0))
    obs = replace(
        observe([deploy(18.0, "塔露拉"), deploy(40.0, "冻河", location=(2, 2))]),
        selects=(select,),
        skill_events=(
            released(0, 30.0, gives_cost=True),
            released(1, 40.0, trigger=SkillTrigger.AUTO),
            released(0, 50.0, unsure=True),
        ),
    )
    events = compile_(obs)["unit_events"]
    assert [(e["id"], e["kind"], e["pointer"], e["unit"], e["video_time"]) for e in events] == [
        ("e1", "select", "/actions/1", "/actions/0", 25.0),
        ("e2", "skill", "/actions/1", "/actions/0", 30.0),
        ("e3", "skill", "/actions/2", "/actions/1", 40.0),
        ("e4", "skill", "/actions/2", "/actions/0", 47.0),
    ]
    assert [(e["ready"], e["released"], e["trigger"], e["gives_cost"], e["unsure"]) for e in events] == [
        (None, None, None, None, None),
        ([27.0, 30.0], 30.0, "manual", True, False),
        (None, None, "auto", False, False),
        ([47.0, 50.0], None, "manual", False, True),
    ]
    assert all(e["message"] and e["evidence"] for e in events[:2])


def test_unconfirmed_reason_names_the_actual_negative_clue():
    event = replace(deploy(18.0, "塔露拉", flags={Flag.UNCONFIRMED}), doubts=frozenset({Doubt.REMAINING_UP}))
    [item] = items_at(compile_(observe([event])), "/actions/0")
    clue, tail = item["reason"].split("；", 1)
    # 写的是这次真正读到的反面线索：剩余可放置角色加了 1，不是别的线索；后面接着说部署没有确认、要决定保留还是删除
    assert "“剩余可放置角色”加了 1" in clue and "检测器没有在格子上看到单位" not in clue
    assert "不能确定这次真的部署了" in tail and "保留还是删除" in tail


def test_operator_without_skills_still_gets_zero_and_no_items():
    event = replace(deploy(18.0, "塔露拉"), skill=cands((0, 0.99)))
    draft = compile_(observe([event]))
    assert draft["copilot"]["opers"] == [{"name": "塔露拉", "skill": 0, "skill_usage": 0, "generated": True}]
    assert not items_at(draft, "/opers/0/skill_usage")


def possible_cut(start: float) -> PossibleCut:
    end = round(start + 0.2, 3)
    before = Evidence(f"cut-{start:05.1f}-before.jpg", "突变前最后一张画面，框出击杀数", start)
    after = Evidence(f"cut-{start:05.1f}-after.jpg", "突变后第一张画面，框出击杀数", end)
    return PossibleCut(start, end, f"{start}–{end} 之间画面突变，击杀数从 3 变成 9", (before, after))


def missed_deploy(start: float, before: int = 7, after: int = 6, count: int = 1) -> MissedDeploy:
    end = round(start + 0.4, 3)
    pictures = (
        Evidence(f"missed-{start:05.1f}-before.jpg", f"减少前最后一次读到 {before}", start),
        Evidence(f"missed-{start:05.1f}-after.jpg", f"减少后第一次读到 {after}", end),
    )
    return MissedDeploy(start, end, before, after, count, pictures)


def test_missed_deploys_are_review_items_with_their_own_reason():
    # 动作：0 塔露拉（18.0）、1 德克萨斯（30.0）、2 冻河（45.0）、3 SkillDaemon。50 秒还有一处可能的剪辑
    deploys = [deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯"), deploy(45.0, "冻河")]
    gaps = (missed_deploy(25.0), missed_deploy(60.0, 5, 2, 2))
    draft = compile_(replace(observe(deploys, cuts=(possible_cut(50.0),)), missed_deploys=gaps))
    first, cut, last = [p for p in draft["pending"] if p["kind"] == "review"]
    assert [(p["pointer"], p.get("missed_deploys")) for p in (first, cut, last)] == [
        ("/actions/1", 1),
        ("/actions/3", None),
        ("/actions/3", 2),
    ]
    assert [c["value"] for c in first["candidates"]] == ["none_missing", "inserted"]
    assert (first["chosen"], first["actions"]) == (None, [])
    assert [e["image"] for e in first["evidence"]] == ["missed-025.0-before.jpg", "missed-025.0-after.jpg"]
    # 原因写明缺几次、读数怎么变，提醒补上的干员的技能和撤退也要补；不说成剪掉了视频
    assert "缺 1 次部署" in first["reason"] and "从 7 减到 6" in first["reason"]
    assert "技能" in first["reason"] and "撤退" in first["reason"]
    assert "剪掉" not in first["reason"] and "剪掉" in cut["reason"]
    # 一次减 3 个、认出了 1 个：合成一项，写明还缺 2 次
    assert "缺 2 次部署" in last["reason"] and "从 5 减到 2" in last["reason"] and "只认出了 1 次" in last["reason"]


def test_missed_deploy_lists_every_position_when_other_actions_happen_between_the_reads():
    # 德克萨斯在减少前后两次读数（30.0、30.4）之间部署：漏掉的那次在她前面还是后面说不准
    deploys = [deploy(18.0, "塔露拉"), deploy(30.2, "德克萨斯"), deploy(45.0, "冻河")]
    draft = compile_(replace(observe(deploys), missed_deploys=(missed_deploy(30.0, 7, 5), missed_deploy(35.0))))
    unclear, clear = [p for p in draft["pending"] if p["kind"] == "review"]
    assert (unclear["pointer"], unclear["positions"]) == ("/actions/1", ["/actions/1", "/actions/2"])
    assert "/actions/1、/actions/2" in unclear["reason"] and "把这一项的 pointer 改成对的位置" in unclear["reason"]
    assert clear["pointer"] == "/actions/2" and "positions" not in clear


def test_observation_saved_before_missed_deploys_existed_still_compiles():
    obs = observe([deploy(18.0, "塔露拉")])
    del obs.__dict__["missed_deploys"]  # 旧版本保存的观测里没有这个字段
    assert compile_(pickle.loads(pickle.dumps(obs))) == compile_(observe([deploy(18.0, "塔露拉")]))


def test_possible_cut_is_a_review_item_at_the_position_between_actions():
    # 动作：0 塔露拉（18.0）、1 德克萨斯（30.0）、2 冻河（45.0）、3 倍速（60.0）、4 SkillDaemon。
    obs = observe(
        [deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯"), deploy(45.0, "冻河")],
        toggles=(60.0,),
        cuts=(possible_cut(30.0), possible_cut(70.0)),
    )
    draft = compile_(obs)
    reviews = [p for p in draft["pending"] if p["kind"] == "review"]
    # 突变前那一刻的部署排在前面；最后一个动作之后的突变指向 SkillDaemon 之前
    assert [(p["pointer"], p["chosen"], p["actions"]) for p in reviews] == [
        ("/actions/2", None, []),
        ("/actions/4", None, []),
    ]
    first = reviews[0]
    assert [c["value"] for c in first["candidates"]] == ["none_missing", "inserted"]
    assert all(c["confidence"] is None for c in first["candidates"])
    assert "击杀数从 3 变成 9" in first["reason"] and "可能剪掉了一段" in first["reason"]
    assert [(e["image"], e["video_time"]) for e in first["evidence"]] == [
        ("cut-030.0-before.jpg", 30.0),
        ("cut-030.0-after.jpg", 30.2),
    ]
    # 动作本身不变：核对型待确认项不改作业
    assert draft["copilot"]["actions"] == compile_(observe(obs.deployments, toggles=(60.0,)))["copilot"]["actions"]
