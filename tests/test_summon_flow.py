"""召唤物与关卡装置：单关文件、部署识别里的身份候选、定稿、评估，以及合成读数序列 → 草稿 → 定稿 → 评估的全流程。
资源来自本地假上游（tests/fake_upstream.py）：凯尔希带召唤物 Mon3tr，另有同名干员 Mon3tr；本关 tokenCards 有障碍物。"""

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fake_upstream import LEVEL_FILE, gamedata_files
from test_deploy_direction import SIDE, canvas, with_arrow, with_diamond
from test_summon_identity import UP, event

from maavideo2copilot.analyze import pipeline
from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.gameclock import ClockCheck
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.pipeline import stage_devices, summons_of
from maavideo2copilot.analyze.screen import Card, PanelText, Reading, Screen
from maavideo2copilot.analyze.video import UnsupportedVideo
from maavideo2copilot.draft import DraftRejected, compile_draft, finalize_draft, load_protocol
from maavideo2copilot.draft.compiler import DOUBT_REASONS
from maavideo2copilot.draft.finalize import copilot_units, skill_less_operators
from maavideo2copilot.draft.format import ACTION, CATEGORY, FIELD
from maavideo2copilot.evaluate.compare import NOT_COMPARED, compare, reference_deploys
from maavideo2copilot.observation import (
    Candidate,
    Departure,
    DeploymentObservation,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Direction,
    Doubt,
    Estimate,
    Evidence,
    Flag,
    LeaveReason,
    Source,
    SpeedState,
    TimeSpan,
    UnitKind,
)
from maavideo2copilot.resources import GAMEDATA, ResourceError, StageInfo, Token, TokenCard, open_resources

REFERENCE = Path(__file__).parent / "fixtures" / "copilot_summon.json"


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


# ---- 资源：召唤物、费用和单关文件 ----


def test_summons_costs_and_stage_level_come_from_the_pinned_data(res):
    # Mon3tr 被击倒后会伤害周围的敌人：写在凯尔希的天赋里
    assert res.summons("char_9108_kalts") == [
        Token("token_9201_kalts_mon3tr", "Mon3tr", (10, 10, 10), directional=True, leave_damage=True)
    ]
    assert res.costs("char_9109_monstr") == (16, 18, 18)
    level = res.stage_level(res.find_stages("act56side_ex04#f#")[0])
    assert level.token_cards == (TokenCard(Token("trap_9301_crate", "障碍物", (5,)), 10, False),)
    # 单关文件的行号自下而上：2 行地图的第 0 行是作业坐标里的第 1 行
    (inst,) = level.token_insts
    assert (inst.token.name, inst.location, inst.hidden) == ("障碍物", (2, 1), False)


def test_stage_level_is_cached_for_offline_use(fake, res):
    info = res.find_stages("act56side_ex04")[0]
    first = res.stage_level(info)
    fake.stop()
    assert open_resources(res.maa_sha, res.gamedata_sha).stage_level(info) == first


def test_malformed_stage_level_is_rejected_and_not_cached(fake):
    files = gamedata_files("v1")
    files[LEVEL_FILE] = json.dumps(
        {"mapData": {"map": [[0]]}, "predefines": {"tokenCards": [{"initialCnt": 1}]}}
    ).encode()
    maa = fake.publish_both("v1")[0]
    res = open_resources(maa, fake.publish(GAMEDATA, files))
    info = res.find_stages("act56side_ex04")[0]
    with pytest.raises(ResourceError, match="校验失败"):
        res.stage_level(info)
    # 没有缓存下来：上游停了以后再取，要重新下载，报的是访问不到，而不是读到缓存里的坏文件
    fake.stop()
    with pytest.raises(ResourceError, match="无法访问"):
        open_resources(res.maa_sha, res.gamedata_sha).stage_level(info)


def test_level_id_must_stay_inside_the_levels_directory(res):
    info = StageInfo("x", "activities/../../excel/character_table", "X-1", "x", 3, 2, "x.json")
    with pytest.raises(ResourceError, match="levelId"):
        res.stage_level(info)


# ---- 部署识别：合成的读数序列 ----
#
# 每一段是一次部署，10 帧/秒、120 帧：帧 40–66 拖卡（侧视机位），有朝向选择界面时 60 起出现菱形、62 起箭头朝 Up，
# 67 起单位落地、费用降下来、检测器在目标格上看到单位。画面左上角的像素记录读数：(0,0) 费用，(0,1) 侧视机位的面板，
# (0,2) 已落地，(0,3) 第几段（信息面板读数按它给出）。假上游的地图是 3 列 2 行，画面上借用朝向测试的格心（右移 4 列、下移 3 行）。

FPS, FRAMES = 10.0, 120
DRAG, DIAMOND, CHOSEN, LANDED = 40, 60, 62, 67
SCREEN = {(c, r): SIDE[(c + 4, r + 3)] for c in range(3) for r in range(2)}


@dataclass(frozen=True)
class Segment:
    name: str
    skill: str | None
    drop: tuple[int, int]  # 骤降前、后的费用
    tile: tuple[int, int]
    diamond: bool = True
    detected: bool = True  # 放下后检测器看得到单位


def frame(segments: list[Segment], i: int) -> np.ndarray:
    n, j = divmod(i, FRAMES)
    seg = segments[n]
    side = DRAG <= j < LANDED
    shown = (seg.tile[0] + 4, seg.tile[1] + 3)
    img = canvas()
    if side and seg.diamond and j >= DIAMOND:
        img = with_diamond(img, shown)
        if j >= CHOSEN:
            img = with_arrow(img, Direction.UP, tile=shown)
    img[0, 0] = (seg.drop[0] if j < LANDED else seg.drop[1], 0, 0)
    img[0, 1] = (200 if side else 0, 0, 0)
    img[0, 2] = (1 if j >= LANDED else 0, 0, 0)
    img[0, 3] = (n, 0, 0)
    return img


class Video:
    fps = FPS

    def __init__(self, segments):
        self.segments = segments
        self.frame_count = FRAMES * len(segments)

    def time(self, index):
        return round(index / FPS, 3)

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, frame(self.segments, i)

    def frame(self, index):
        return frame(self.segments, index)


class Reader:
    def __init__(self, segments):
        self.segments = segments

    def cost(self, img):
        return int(img[0, 0, 0])

    def side_panel(self, img):
        return img[0, 1, 0] == 200

    def summon_panel(self, img):
        return None  # 图标认不出：类别只靠费用降幅和编队名单区分

    def panel(self, img):
        seg = self.segments[int(img[0, 3, 0])]
        return PanelText(Text(seg.name, 0.99), Text(seg.skill, 0.99) if seg.skill else None, 60, ())


def find(res, segments, tmp_path, roster=()):
    def detector(img):
        seg = segments[int(img[0, 3, 0])]
        if img[0, 2, 0] != 1 or not seg.detected:
            return []
        x, y = SCREEN[seg.tile]
        return [Box(round(x) - 30, round(y) + 20, 60, 60, 0.9)]

    tmp_path.mkdir(exist_ok=True)
    stage_map = res.stage_map(res.find_stages("act56side_ex04#f#")[0])
    geometry = StageGeometry(stage_map.tiles, SCREEN, SCREEN)
    finder = DeployFinder(
        Video(segments),
        Reader(segments),
        detector,
        geometry,
        tmp_path,
        Identifier(res),
        tuple(roster),
        stage_devices(res.stage_level(stage_map.info)),
        summons_of(res),
    )
    samples = []
    for i in range(0, FRAMES * len(segments), 2):
        seg, j = segments[i // FRAMES], i % FRAMES
        screen = Screen.BATTLE_SIDE if DRAG <= j < LANDED else Screen.BATTLE
        samples.append(Sample(i, i / FPS, screen, seg.drop[0] if j < LANDED else seg.drop[1]))
    return finder.find(samples), finder


KALTSIT = Segment("凯尔希", "sk_char_9108_kalts_3", (20, 4), (2, 0))
MON3TR = Segment("Mon3tr", None, (20, 10), (1, 0))  # 降 10：凯尔希的召唤物 Mon3tr 的费用
CRATE = Segment("障碍物", None, (20, 15), (1, 1), diamond=False)  # 没有朝向选择界面
MON3TR_UNSURE = Segment("Mon3tr", None, (20, 8), (2, 1))  # 降 12：召唤物和干员的费用都对不上


def kind_of(event):
    return [c.value for c in event.kind]


def test_without_roster_summons_come_from_operators_identified_earlier(res, tmp_path):
    (kaltsit, mon3tr), finder = find(res, [KALTSIT, MON3TR], tmp_path)
    assert kind_of(kaltsit) == [UnitKind.OPERATOR]
    assert mon3tr.name[0].value == "Mon3tr" and kind_of(mon3tr) == [UnitKind.SUMMON]
    assert mon3tr.signals.cost_drop == 10
    assert mon3tr.skill == () and mon3tr.role == ()
    assert {u.name for u in finder.units} == {"Mon3tr", "障碍物"}
    # 之前没有识别出凯尔希时，Mon3tr 只可能是干员
    tocka_first = Segment("冻河", None, (20, 4), (2, 0))
    ranged = Segment("Mon3tr", None, (20, 10), (2, 1))  # 干员 Mon3tr 是远程干员
    (_, alone), _ = find(res, [tocka_first, ranged], tmp_path / "b")
    assert kind_of(alone) == [UnitKind.OPERATOR]


def test_with_roster_summons_come_from_the_roster(res, tmp_path):
    (mon3tr,), finder = find(res, [MON3TR_UNSURE], tmp_path, roster=("凯尔希",))
    # 编队名单里没有干员 Mon3tr：费用对不上也能定下是召唤物
    assert kind_of(mon3tr) == [UnitKind.SUMMON]
    assert {u.name for u in finder.units} == {"Mon3tr", "障碍物"}


def test_devices_come_from_token_cards_and_get_no_direction(res, tmp_path):
    (_, crate), _ = find(res, [KALTSIT, CRATE], tmp_path)
    assert crate.name[0].value == "障碍物" and kind_of(crate) == [UnitKind.DEVICE]
    assert crate.direction_ui is False
    note = next(e.note for e in crate.evidence if e.image.endswith("direction.jpg"))
    assert "朝向写“无”" in note


def test_repeated_summon_deploys_are_not_flagged_as_redeploys(res, tmp_path):
    events, _ = find(res, [KALTSIT, MON3TR, MON3TR], tmp_path)
    assert [bool(e.flags) for e in events] == [False, False, False]


# ---- 草稿 → 定稿 ----

EVIDENCE = (Evidence("stage-title.jpg", "开场标题", 10.0),)


def draft_of(res, events, units=None, roster=(), retreats=(), departures=(), **extra):
    units = (
        units
        if units is not None
        else (*summons_of(res)("凯尔希"), *stage_devices(res.stage_level(res.find_stages("act56side_ex04#f#")[0])))
    )
    obs = DeploymentObservation(
        source=Source("sample.mp4"),
        battle=TimeSpan(10.0, 10.0 + 12.0 * len(events)),
        stage=Estimate((Candidate("act56side_ex04", 1.0),), EVIDENCE),
        difficulty=DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON),
        roster=tuple(roster),
        initial_speed=SpeedState(1, EVIDENCE),
        speed_toggles=(),
        deployments=tuple(events),
        battle_end=Evidence("battle-end.jpg", "结算", 99.0),
        units=tuple(units),
        retreats=tuple(retreats),
        departures=tuple(departures),
        **extra,
    )
    return compile_draft(obs, res.versions, load_protocol(res).minimum_required)


DEFAULTS = {"skill": 1, "skill_usage": 0, "direction": "Up"}


def choose(draft, category=None):
    """模拟用户处理待确认项：字段型取最高候选（没有候选时按字段填一个合法值），类别型选 category，操作型保留。"""
    draft = copy.deepcopy(draft)
    for item in draft["pending"]:
        if item["kind"] == CATEGORY:
            item["chosen"] = category
        elif item["kind"] == ACTION:
            item["chosen"] = "keep"
        elif item["candidates"]:
            item["chosen"] = item["candidates"][0]["value"]
        else:
            item["chosen"] = DEFAULTS[item["pointer"].rsplit("/", 1)[1]]
    return draft


def finalize(draft):
    return finalize_draft(json.dumps(draft, ensure_ascii=False))


def rejected(draft) -> list[str]:
    with pytest.raises(DraftRejected) as e:
        finalize(draft)
    return e.value.issues


def deploy_event(name, tile, kind=UnitKind.OPERATOR, direction=Direction.UP, t=20.0, role=()):
    direction_ui = direction is not None
    return event(
        t,
        name,
        location=tile,
        direction=(Candidate(direction, 0.99),) if direction else (),
        direction_ui=direction_ui,
        kind=(Candidate(kind, 1.0),),
        role=role,
    )


def test_summon_and_device_names_pass_without_tile_type_checks(res):
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("Mon3tr", (0, 0), UnitKind.SUMMON, t=30.0),  # 突袭地图 (0, 0) 不可部署：召唤物不按格子类型拦截
        deploy_event("障碍物", (1, 1), UnitKind.DEVICE, direction=None, t=40.0),
        deploy_event("障碍物", (1, 1), UnitKind.DEVICE, direction=None, t=50.0),  # 同一格再放：前一个已经离场
    ]
    gone = Departure(2, 45.0, LeaveReason.DEFEATED, (Evidence("leave-01-after.jpg", "离场后", 45.0),))
    copilot = finalize(choose(draft_of(res, events, departures=[gone])))
    assert copilot["opers"] == [{"name": "凯尔希", "skill": 1, "skill_usage": 0}]
    assert copilot["actions"][1:4] == [
        {"type": "Deploy", "name": "Mon3tr", "location": [0, 0], "direction": "Up"},
        {"type": "Deploy", "name": "障碍物", "location": [1, 1], "direction": "None"},
        {"type": "Deploy", "name": "障碍物", "location": [1, 1], "direction": "None"},
    ]


@pytest.mark.parametrize(
    ("mutate", "issue"),
    [
        (lambda d: d["copilot"]["actions"][1].update(location=[3, 0]), "/actions/1：格子 [3, 0] 在地图外"),
        (lambda d: d["copilot"]["actions"][1].update(name="棋子"), "/actions/1：部署的 棋子 不在干员表里，也不是"),
        (lambda d: d["copilot"]["actions"][1].update(role="medic"), "/actions/1：写了 role 的部署按干员检查"),
        (lambda d: d["copilot"]["actions"][0].update(role="召唤物"), "/actions/0：role 必须是 MAA 认识的职业名之一"),
        (lambda d: d["copilot"]["actions"][0].update(role="guard"), "/actions/0：role 必须是 MAA 认识的职业名之一"),
        (lambda d: d["copilot"]["opers"][0].update(role="Summon"), "/opers/0：role 必须是 MAA 认识的职业名之一"),
        (lambda d: d["copilot"]["actions"][2].update(location=[2, 0]), "/actions/2：格子 [2, 0] 已经被 /actions/0"),
    ],
)
def test_finalize_rejects(res, mutate, issue):
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=30.0),
        deploy_event("能天使", (2, 1), t=40.0),
    ]
    draft = choose(draft_of(res, events))
    mutate(draft)
    issues = rejected(draft)
    assert any(issue in m for m in issues), issues


def _summon_without_direction(res):
    """凯尔希和她的召唤物 Mon3tr（攻击范围随朝向变化，没找到朝向界面，朝向列为待确认项），还有一个没有朝向的障碍物。"""
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("Mon3tr", (1, 1), UnitKind.SUMMON, direction=None, t=30.0),
        deploy_event("障碍物", (1, 0), UnitKind.DEVICE, None, t=40.0),
    ]
    return choose(draft_of(res, events))


@pytest.mark.parametrize(("direction", "accepted"), [("None", False), ("无", False), ("Left", True), ("左", True)])
def test_directional_summon_direction_is_checked_in_both_spellings(res, direction, accepted):
    # FR-6：字段型待确认项的 chosen
    chosen = _summon_without_direction(res)
    next(p for p in chosen["pending"] if p["pointer"] == "/actions/1/direction")["chosen"] = direction
    if accepted:
        assert finalize(chosen)["actions"][1]["name"] == "Mon3tr"
    else:
        assert any("朝向不能写 None" in issue for issue in rejected(chosen))
    # 核对型待确认项里补上的部署
    added = _summon_without_direction(res)
    next(p for p in added["pending"] if p["pointer"] == "/actions/1/direction")["chosen"] = "Up"
    added["pending"].append(
        {
            "id": "fr6",
            "pointer": "/actions/3",
            "kind": "review",
            "reason": "这里可能剪掉了一段视频，少了动作",
            "candidates": [{"value": "none_missing", "confidence": None}, {"value": "inserted", "confidence": None}],
            "evidence": [],
            "chosen": "inserted",
            "actions": [{"type": "Deploy", "name": "Mon3tr", "location": [0, 1], "direction": direction}],
        }
    )
    if accepted:
        assert finalize(added)["actions"][3]["name"] == "Mon3tr"
    else:
        assert any("朝向不能写 None" in issue for issue in rejected(added))


def test_device_without_facing_may_be_written_without_direction_in_chinese(res):
    chosen = _summon_without_direction(res)
    next(p for p in chosen["pending"] if p["pointer"] == "/actions/1/direction")["chosen"] = "Up"
    chosen["copilot"]["actions"][2]["direction"] = "无"
    assert finalize(chosen)["actions"][2]["direction"] == "无"


def test_role_on_the_operator_side_passes_and_is_checked_against_its_forms(res):
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("Mon3tr", (2, 1), t=30.0, role=(Candidate("medic", 1.0),)),
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=40.0),
    ]
    draft = choose(draft_of(res, events))
    assert draft["copilot"]["actions"][1]["role"] == "medic"
    copilot = finalize(draft)
    assert [o["name"] for o in copilot["opers"]] == ["凯尔希", "Mon3tr"]
    assert "role" not in copilot["actions"][2]
    draft["copilot"]["actions"][1]["role"] = "sniper"
    assert any("干员 Mon3tr 没有职业为 sniper 的形态" in m for m in rejected(draft))


# ---- 全流程：合成读数序列 → 草稿 → 定稿 → 评估 ----


def test_synthetic_readings_to_draft_finalize_and_evaluate(res, tmp_path):
    segments = [KALTSIT, MON3TR, CRATE, MON3TR_UNSURE]
    events, finder = find(res, segments, tmp_path)
    draft = draft_of(res, events, finder.units)
    copilot = draft["copilot"]
    actions = copilot["actions"]

    # 召唤物 Mon3tr：不进干员表、不写 role；跨类别分不开的第二个 Mon3tr 列为类别型待确认项
    assert draft["unit_kinds"] == ["operator", "summon", "device", "operator", None]
    # 卡片可部署以后不到界线就拖了：即时部署，不加条件
    mon3tr = {"type": "Deploy", "name": "Mon3tr", "location": [1, 0], "direction": "Up"}
    assert actions[1] == mon3tr
    assert actions[2]["direction"] == "None"
    assert draft["generated_opers"] == ["凯尔希", "Mon3tr"]
    (category,) = [p for p in draft["pending"] if p["kind"] == CATEGORY]
    assert category["pointer"] == "/actions/3"
    assert {c["value"] for c in category["candidates"]} == {"operator", "summon"}
    assert not [p for p in draft["pending"] if p["kind"] == FIELD and p["pointer"].startswith("/actions/1/")]

    # 评估：对照人写作业（召唤物和装置不在干员表里，装置没写朝向）
    protocol = load_protocol(res)
    reference = json.loads(REFERENCE.read_text("utf-8"))
    result = compare(draft, reference, protocol)
    assert result["compared"]
    summon, device, unsure = result["positions"][1:]
    assert summon["operator"]["result"] == "correct" and summon["operator"]["tool_kind"] == "summon"
    assert summon["skill"]["result"] == NOT_COMPARED
    assert device["direction"]["result"] == NOT_COMPARED and result["direction_not_compared"] == 1
    assert unsure["operator"]["result"] == "pending_hit"
    assert result["fields"]["operator"]["silent_error"] == 0
    assert sum(result["fields"]["skill"].values()) == 1

    # 定稿：类别型待确认项分别选干员和召唤物，作业不同，两种都通过检查
    as_summon = finalize(choose(draft, "summon"))
    as_operator = finalize(choose(draft, "operator"))
    assert [o["name"] for o in as_summon["opers"]] == ["凯尔希"]
    assert "role" not in as_summon["actions"][3]
    assert [o["name"] for o in as_operator["opers"]] == ["凯尔希", "Mon3tr"]
    assert as_operator["actions"][3]["role"] == "medic"
    # 两份作业里没写 role 的召唤物 Mon3tr 都在近战位 [1, 0]：没有被当成远程干员 Mon3tr 检查格子类型
    assert as_summon["actions"][1] == as_operator["actions"][1] == actions[1]
    # 人写作业按召唤物写的那一份，部署和人写作业逐个对得上
    ref = reference_deploys(reference, protocol)
    assert [(a["name"], a["location"]) for a in as_summon["actions"] if a["type"] == "Deploy"] == [
        (r.operator, r.location) for r in ref
    ]


def test_category_choice_must_be_a_unit_kind(res, tmp_path):
    events, finder = find(res, [KALTSIT, MON3TR_UNSURE], tmp_path)
    draft = choose(draft_of(res, events, finder.units), "干员")
    assert any("chosen 只能是" in m for m in rejected(draft))


# ---- 评审修复的回归 ----

MON3TR_OPERATOR = Segment("Mon3tr", None, (20, 4), (2, 1))  # 降 16：干员 Mon3tr，远程位


@pytest.mark.parametrize("tail", [[], [CRATE]], ids=["凯尔希是最后一次骤降", "之后还有一次骤降"])
def test_without_roster_summons_of_owners_identified_later_still_decide_the_role(res, tmp_path, tail):
    # 没拍到编队：干员 Mon3tr 先部署、凯尔希后部署，召唤物候选取这个对局识别出的全部干员的召唤物
    events, finder = find(res, [MON3TR_OPERATOR, KALTSIT, *tail], tmp_path)
    assert "Mon3tr" in {u.name for u in finder.units}
    draft = draft_of(res, events, finder.units)
    assert draft["copilot"]["actions"][0]["role"] == "medic"
    copilot = finalize(choose(draft))
    assert [o["name"] for o in copilot["opers"]] == ["Mon3tr", "凯尔希"]
    moved = choose(draft)
    moved["copilot"]["actions"][0]["location"] = [1, 1]  # 按干员检查格子类型
    assert any("[1, 1] 是近战位，Mon3tr 是远程干员" in m for m in rejected(moved))


def test_unconfirmed_owner_still_decides_the_role_of_the_same_named_operator(res, tmp_path):
    # FR-5：没拍到编队，干员 Mon3tr 先部署；后部署的凯尔希没有任何确认信号，用户选择保留
    kaltsit = Segment("凯尔希", "sk_char_9108_kalts_3", (20, 4), (2, 0), detected=False)
    events, finder = find(res, [MON3TR_OPERATOR, kaltsit], tmp_path)
    assert Flag.UNCONFIRMED in events[1].flags
    draft = draft_of(res, events, finder.units)
    assert draft["copilot"]["actions"][0]["role"] == "medic"
    copilot = finalize(choose(draft))
    assert [o["name"] for o in copilot["opers"]] == ["Mon3tr", "凯尔希"]
    moved = choose(draft)
    moved["copilot"]["actions"][0]["location"] = [1, 1]  # 按干员检查格子类型
    assert any("[1, 1] 是近战位，Mon3tr 是远程干员" in m for m in rejected(moved))


def test_choosing_summon_is_never_turned_back_into_the_operator(res):
    # 编队有凯尔希和干员 Mon3tr，草稿里没有凯尔希的部署：选了召唤物，定稿不能把这次部署当干员
    tie = (Candidate(UnitKind.OPERATOR, 0.5), Candidate(UnitKind.SUMMON, 0.5))
    unsure = event(20.0, "Mon3tr", location=(2, 1), direction=UP, kind=tie, role=(Candidate("medic", 1.0),))
    draft = draft_of(res, [unsure], roster=("凯尔希", "Mon3tr"))
    issues = rejected(choose(draft, "summon"))
    assert any(m.startswith("作业 /actions/0：这次部署的类别选了召唤物或关卡装置") for m in issues), issues
    # 干员表里有主人时，选召唤物照常通过，不写 role，也不留同名干员的条目
    with_owner = choose(draft, "summon")
    with_owner["copilot"]["opers"].append({"name": "凯尔希", "skill": 1, "skill_usage": 0})
    copilot = finalize(with_owner)
    assert "role" not in copilot["actions"][0]
    assert [o["name"] for o in copilot["opers"]] == ["凯尔希"]


def test_reference_same_named_operator_and_summon_are_told_apart_by_role(res):
    reference = {
        "stage_name": "act56side_ex04",
        "difficulty": 2,
        "opers": [{"name": "凯尔希", "skill": 1, "skill_usage": 0}, {"name": "Mon3tr", "skill": 1, "skill_usage": 0}],
        "actions": [
            {"type": "Deploy", "name": "凯尔希", "location": [2, 0], "direction": "Up"},
            {"type": "Deploy", "name": "Mon3tr", "role": "medic", "location": [2, 1], "direction": "Up"},
            {"type": "Deploy", "name": "Mon3tr", "location": [1, 0], "direction": "Up"},
        ],
    }
    events = [
        deploy_event("凯尔希", (2, 0)),
        deploy_event("Mon3tr", (2, 1), t=30.0, role=(Candidate("medic", 1.0),)),
        deploy_event("Mon3tr", (1, 0), UnitKind.SUMMON, t=40.0),
    ]
    protocol = load_protocol(res)
    result = compare(draft_of(res, events), reference, protocol, copilot_units(res, protocol, reference))
    _, operator, summon = result["positions"]
    assert operator["operator"]["result"] == summon["operator"]["result"] == "correct"
    assert operator["skill"]["result"] == "correct"
    assert summon["skill"]["result"] == NOT_COMPARED


def test_reference_skill_less_operator_is_found_from_game_data(res):
    # 人写作业对没有技能的 Lancet-2 不写 skill；凯尔希写了技能，照常比较。
    reference = {
        "stage_name": "act56side_ex04",
        "difficulty": 2,
        "opers": [{"name": "凯尔希", "skill": 1, "skill_usage": 0}, {"name": "Lancet-2", "skill_usage": 0}],
        "actions": [
            {"type": "Deploy", "name": "凯尔希", "location": [2, 0], "direction": "Up"},
            {"type": "Deploy", "name": "Lancet-2", "location": [2, 1], "direction": "Up"},
        ],
    }
    protocol = load_protocol(res)
    assert skill_less_operators(res, reference) == {"Lancet-2"}
    events = [deploy_event("凯尔希", (2, 0)), deploy_event("Lancet-2", (2, 1), t=30.0)]
    units = copilot_units(res, protocol, reference)
    result = compare(draft_of(res, events), reference, protocol, units, skill_less_operators(res, reference))
    kaltsit, lancet = result["positions"]
    assert kaltsit["skill"]["result"] == "correct"
    assert lancet["skill"]["result"] == NOT_COMPARED and lancet["operator"]["result"] == "correct"


def test_unresolved_category_does_not_make_the_next_operator_a_redeploy(res, tmp_path):
    unsure = Segment("Mon3tr", None, (20, 8), (1, 1))  # 降 12：干员和召唤物分不开
    operator = Segment("Mon3tr", "sk_char_9109_monstr_2", (20, 4), (2, 1))  # 降 16：确定是干员
    events, finder = find(res, [KALTSIT, unsure, operator], tmp_path)
    assert len(events[1].kind) == 2 and kind_of(events[2]) == [UnitKind.OPERATOR]
    assert Flag.REDEPLOY not in events[2].flags
    draft = draft_of(res, events, finder.units)
    assert not [p for p in draft["pending"] if p["kind"] == ACTION]
    (entry,) = [o for o in draft["copilot"]["opers"] if o["name"] == "Mon3tr"]
    assert entry["skill"] == 2  # 几技能来自确定是干员的那次部署


# ---- 完整的 analyze 路径：合成读数序列 → 准入 → 部署识别 → 草稿 ----
#
# 10 帧/秒，扫描每 2 帧取一帧。帧 0–19 是开场转场（标题 DS-EX-4），20–119 是战斗，120 起是结算。拖障碍物很快，
# 拖卡界面只出现在没扫描的第 65 帧；第 66 帧放下，镜头切回常规机位，画面整体突变，费用 20 → 15（障碍物 5 费）。
# 扫描帧里看不到拖卡界面，准入只能靠待部署区那张卡的数量 ×3 → ×2 认出这是部署。

FAST_DRAG, DROPPED, BATTLE_END, VIDEO_END = 65, 66, 120, 130


class AnalyzedVideo:
    fps = FPS
    frame_count = VIDEO_END

    def time(self, index):
        return round(index / FPS, 3)

    def frame(self, index):
        img = canvas()
        img[0, 0] = (index % 256, index // 256, 0)
        return img

    def frames(self, start, stop):
        for i in range(max(0, start), min(stop, self.frame_count)):
            yield i, self.frame(i)

    def pick(self, indices):
        for i in sorted(set(indices)):
            if 0 <= i < self.frame_count:
                yield i, self.frame(i)

    def scan(self, step):
        for i in range(0, self.frame_count, step):
            yield i, self.frame(i), 12.0 if i == DROPPED else (1.5, 2.5, 2.0)[i // step % 3]


class AnalyzedReader:
    """按帧号给出读数。placed 是放下后待部署区那张障碍物卡的样子。"""

    def __init__(self, placed: Card):
        self.placed = placed

    @staticmethod
    def index(img):
        return int(img[0, 0, 0]) + 256 * int(img[0, 0, 1])

    def read(self, img, want_title=False):
        i = self.index(img)
        if i < 20:
            return Reading(Screen.TRANSITION, title="DS-EX-4" if want_title else None)
        if i >= BATTLE_END:
            return Reading(Screen.SETTLEMENT)
        if i == FAST_DRAG:
            return Reading(Screen.BATTLE_SIDE, cost=20, kills=0)
        cards = (Card("drone", 5, 3, False) if i < DROPPED else self.placed,)
        return Reading(Screen.BATTLE, cost=self.cost(img), kills=0, level=100.0, cards=cards)

    def cost(self, img):
        return 20 if self.index(img) < DROPPED else 15

    def side_panel(self, img):
        return self.index(img) == FAST_DRAG

    def summon_panel(self, img):
        return True

    def panel(self, img):
        return PanelText(Text("障碍物", 0.99), None, None, ())


def fake_models(res, monkeypatch, reader):
    """识别模型和图标模板都由假的读数代替。"""
    for name in ("elite_icons", "role_icons", "detector_model"):
        monkeypatch.setattr(res, name, lambda: None)
    monkeypatch.setattr(res, "ocr_models", lambda: SimpleNamespace(rec=None, keys=None))
    monkeypatch.setattr(pipeline, "TextRecognizer", lambda *args: None)
    monkeypatch.setattr(pipeline, "EliteIcons", lambda *args: None)
    monkeypatch.setattr(pipeline, "RoleIcons", lambda *args: None)
    monkeypatch.setattr(pipeline, "ScreenReader", lambda *args: reader)
    monkeypatch.setattr(pipeline, "OperatorDetector", lambda *args: lambda img: [])
    monkeypatch.setattr(pipeline, "SkillReadyClassifier", lambda *args: lambda img, boxes: [None] * len(boxes))


def analyze_device_deploy(res, tmp_path, monkeypatch, placed):
    fake_models(res, monkeypatch, AnalyzedReader(placed))
    tmp_path.mkdir(exist_ok=True)
    return pipeline.analyze(AnalyzedVideo(), tmp_path, Source("device.mp4"), res)


def test_fast_device_drag_is_not_rejected_by_admission_before_deploys_are_found(res, tmp_path, monkeypatch):
    draft = analyze_device_deploy(res, tmp_path, monkeypatch, Card("drone", 5, 2, False))
    deploys = [a for a in draft["copilot"]["actions"] if a["type"] == "Deploy"]
    assert [(a["name"], a["direction"]) for a in deploys] == [("障碍物", "None")]
    assert "device" in draft["unit_kinds"]
    assert not [p for p in draft["pending"] if p["kind"] == "review"]
    # 同样的画面，待部署区看不出变化：扫描帧之间的第 65 帧是拖卡界面，准入逐帧补看后不按跳剪拒收；部署识别照样找到
    # 这次拖卡，没有确认信号，保留部署并列为操作型待确认项
    draft = analyze_device_deploy(res, tmp_path / "unconfirmed", monkeypatch, Card("drone", 5, 3, False))
    deploys = [a for a in draft["copilot"]["actions"] if a["type"] == "Deploy"]
    assert [(a["name"], a["direction"]) for a in deploys] == [("障碍物", "None")]
    (item,) = [p for p in draft["pending"] if p["kind"] == ACTION]
    assert item["pointer"] == f"/actions/{draft['copilot']['actions'].index(deploys[0])}"
    assert item["reason"].startswith(DOUBT_REASONS[Doubt.NO_SIGNAL])
    assert [c["value"] for c in item["candidates"]] == ["keep", "delete"]


def test_cut_without_any_panel_between_scanned_frames_is_still_rejected(res, tmp_path, monkeypatch):
    """同样的突变和费用变少，扫描帧之间也没有拖卡界面（真正的剪辑）：仍按跳剪拒收。"""

    class CutReader(AnalyzedReader):
        def side_panel(self, img):
            return False

    fake_models(res, monkeypatch, CutReader(Card("drone", 5, 3, False)))
    with pytest.raises(UnsupportedVideo, match="费用从 20 变成 15，读数里却没有拖卡界面"):
        pipeline.analyze(AnalyzedVideo(), tmp_path, Source("device.mp4"), res)


# ---- 最终评审修复轮 ----


# FR-3：两个对局按转场切开，10 帧/秒，扫描每 2 帧取一帧。帧 0–19 是第一个对局的开场转场，20–79 是第一个对局战斗：60–65 拖障碍物
# （费用一直是 99，没有骤降），之后待部署区读不出，只有第一个对局的最后一个战斗帧 78 读到障碍物的卡 ×3 → ×2。
# 80–119 是转场（100 起是第二局的开场标题），120–179 是第二局战斗，180 起是结算。


class TwoBattleVideo(AnalyzedVideo):
    frame_count = 190

    def scan(self, step):
        for i in range(0, self.frame_count, step):
            yield i, self.frame(i), (1.5, 2.5, 2.0)[i // step % 3]


class TwoBattleReader(AnalyzedReader):
    def __init__(self):
        super().__init__(Card("drone", 5, 2, False))

    def read(self, img, want_title=False):
        i = self.index(img)
        if i < 20 or 80 <= i < 120:
            titled = want_title and (i < 20 or i >= 100)
            return Reading(Screen.TRANSITION, title="DS-EX-4" if titled else None)
        if i >= 180:
            return Reading(Screen.SETTLEMENT)
        if self.side_panel(img):
            return Reading(Screen.BATTLE_SIDE, cost=99, kills=0)
        cards = None if 66 <= i < 78 else (Card("drone", 5, 3 if i < 60 else 2, False),)
        return Reading(Screen.BATTLE, cost=99, kills=0, level=100.0, cards=cards)

    def cost(self, img):
        return 99

    def side_panel(self, img):
        return 60 <= self.index(img) < 66


@pytest.mark.parametrize(("battle", "deploys"), [(1, ["障碍物"]), (2, [])])
def test_last_battle_frame_of_a_battle_reaches_deploy_detection(res, tmp_path, monkeypatch, battle, deploys):
    seen = []
    find_deploys = DeployFinder.find

    def recording(self, samples):
        seen.extend(s.screen for s in samples)
        return find_deploys(self, samples)

    monkeypatch.setattr(DeployFinder, "find", recording)
    fake_models(res, monkeypatch, TwoBattleReader())
    tmp_path.mkdir(exist_ok=True)
    draft = pipeline.analyze(TwoBattleVideo(), tmp_path, Source("two.mp4"), res, battle)
    assert [a["name"] for a in draft["copilot"]["actions"] if a["type"] == "Deploy"] == deploys
    assert Screen.SETTLEMENT not in seen  # 有结算画面的对局，结算画面不传给部署识别


@pytest.mark.parametrize("ratio", [2.0, 1.0], ids=["post-sped-up", "no-speed-change"])
def test_final_skill_events_are_judged_by_the_corrected_game_clock(res, tmp_path, monkeypatch, ratio):
    # 核对出后期加速 2 倍：最终观测里的技能事件按校正后的时钟判定；没有后期变速时只判一次
    calls = []
    judge = pipeline.skill_events

    def recording(*args):
        result = judge(*args)
        calls.append((args[7], result))
        return result

    observed = []
    compile_ = pipeline.compile_draft

    def capture(obs, *args):
        observed.append(obs)
        return compile_(obs, *args)

    fake_models(res, monkeypatch, AnalyzedReader(Card("drone", 5, 2, False)))
    monkeypatch.setattr(pipeline, "skill_events", recording)
    monkeypatch.setattr(pipeline, "compile_draft", capture)
    monkeypatch.setattr(pipeline, "check_clock", lambda *a, **k: ClockCheck(ratio, 100, 100.0))
    tmp_path.mkdir(exist_ok=True)
    pipeline.analyze(AnalyzedVideo(), tmp_path, Source("device.mp4"), res)
    (obs,) = observed
    game, result = calls[-1]
    assert tuple(result) == obs.skill_events
    t = obs.battle.end
    assert game(t) == pytest.approx(obs.game_clock.at(t))
    assert len(calls) == (2 if ratio != 1 else 1)
