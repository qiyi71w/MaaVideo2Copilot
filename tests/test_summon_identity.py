"""召唤物与关卡装置的身份和草稿写法：合成的面板读数、部署时的画面读数（DeploySignals）和游戏数据。"""

import os
import subprocess
import sys

import pytest

from maavideo2copilot.analyze.identity import NO_SIGNALS, Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText
from maavideo2copilot.draft import compile_draft
from maavideo2copilot.draft.format import CATEGORY
from maavideo2copilot.observation import (
    Candidate,
    DeployEvent,
    DeploymentObservation,
    DeploySignals,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Direction,
    Estimate,
    Evidence,
    Flag,
    Source,
    SpeedState,
    TimeSpan,
    Unit,
    UnitKind,
)
from maavideo2copilot.resources import Operator, Skill

OPERATOR, SUMMON, DEVICE = UnitKind.OPERATOR, UnitKind.SUMMON, UnitKind.DEVICE

# 名字 -> (char_id, position, profession, 技能名, 各阶段费用)。干员 Mon3tr 和凯尔希的召唤物 Mon3tr 同名。
OPERATORS = {
    "凯尔希": ("char_kalts", "RANGED", "MEDIC", ["几技能一", "几技能二", "几技能三"], (16, 18, 18)),
    "Mon3tr": ("char_monstr", "RANGED", "MEDIC", ["重构", "协议", "终章"], (16, 18, 18)),
    "冻河": ("char_tocka", "RANGED", "SUPPORT", ["冰河之息", "寒潮"], (9, 11, 11)),
}
MON3TR = Unit("Mon3tr", SUMMON, (10, 10, 10), directional=True)  # 和游戏数据一样，攻击范围随朝向变化
MON3TR_DEVICE = Unit("Mon3tr", DEVICE, (12,))  # 关卡里同名的关卡装置，没有方向
CRATE = Unit("障碍物", DEVICE, (5,))


class Catalog:
    def operator_names(self):
        return list(OPERATORS)

    def operators(self, name):
        if name not in OPERATORS:
            return []
        cid, position, profession, _, _ = OPERATORS[name]
        return [Operator(cid, name, position, profession, ("1-1",))]

    def _entry(self, char_id):
        return next(v for v in OPERATORS.values() if v[0] == char_id)

    def skills(self, char_id):
        return [Skill(f"{char_id}_{n}", s) for n, s in enumerate(self._entry(char_id)[3], 1)]

    def max_levels(self, char_id):
        return (50, 80, 90)

    def attack_range(self, range_id):
        return ((0, 0), (1, 0))

    def costs(self, char_id):
        return self._entry(char_id)[4]


def panels(name, skill=None, frames=3):
    return [PanelText(Text(name, 0.99), Text(skill, 0.99) if skill else None, 60, ()) for _ in range(frames)]


def identify(name, units=(MON3TR,), signals=NO_SIGNALS, roster=(), skill=None):
    return Identifier(Catalog()).identify(panels(name, skill), True, units, signals, roster)


def kinds(identity):
    return [c.value for c in identity.kind]


# ---- 身份候选与跨类别同名 ----


def test_name_only_among_operators_stays_an_operator():
    identity = identify("Mon3tr", units=())
    assert kinds(identity) == [OPERATOR]
    assert identity.role == (Candidate("medic", 1.0),)


def test_summon_name_from_candidates_is_a_summon_without_skill_or_role():
    identity = identify("障碍物", units=(CRATE,))
    assert identity.name[0] == Candidate("障碍物", 0.99)
    assert kinds(identity) == [DEVICE]
    assert identity.skill == () and identity.role == () and identity.forms == ()
    assert identity.tile_positions(()) == frozenset()  # 召唤物和装置的格子不按格子类型约束
    assert identity.flags(("凯尔希",)) == frozenset()  # 召唤物和装置本来就不在编队名单里


def test_summon_names_outside_the_candidates_are_not_matched():
    # 这个对局候选里没有障碍物（不是编队干员的召唤物，也不在本关 tokenCards 里）：不会凭空认出它
    identity = identify("障碍物", units=(MON3TR,))
    assert identity.name == ()


@pytest.mark.parametrize(
    ("signals", "expected"),
    [
        (DeploySignals(summon_panel=True), [SUMMON]),
        (DeploySignals(summon_panel=False), [OPERATOR]),
        (DeploySignals(cost_drop=10), [SUMMON]),
        (DeploySignals(cost_drop=9), [SUMMON]),  # 骤降前后回了 1 点费
        (DeploySignals(cost_drop=17), [OPERATOR]),
        (DeploySignals(cost_drop=12), [OPERATOR, SUMMON]),  # 和哪一边的费用都对不上：不用这个读数
        (DeploySignals(remaining_change=0), [SUMMON]),  # 干员都占位
        (DeploySignals(), [OPERATOR, SUMMON]),
    ],
)
def test_cross_category_name_is_told_apart_by_screen_signals(signals, expected):
    identity = identify("Mon3tr", signals=signals)
    assert kinds(identity) == expected
    if len(expected) > 1:
        assert all(c.confidence == 0.5 for c in identity.kind)


def test_remaining_count_decides_between_operator_and_device():
    assert kinds(identify("Mon3tr", (MON3TR_DEVICE,), DeploySignals(remaining_change=-1))) == [OPERATOR]
    assert kinds(identify("Mon3tr", (MON3TR_DEVICE,), DeploySignals(remaining_change=0))) == [DEVICE]
    # 剩余可放置角色减 1 排除不了占位的召唤物：干员和召唤物仍分不开
    assert kinds(identify("Mon3tr", (MON3TR,), DeploySignals(remaining_change=-1))) == [OPERATOR, SUMMON]


def test_roster_without_the_operator_leaves_the_summon():
    identity = identify("Mon3tr", roster=("凯尔希", "冻河"))
    assert kinds(identity) == [SUMMON]
    assert identity.flags(("凯尔希", "冻河")) == frozenset()


def test_summon_icon_is_shared_by_summons_and_devices():
    # 召唤物和关卡装置的面板都是召唤物图标：只排除干员
    assert kinds(identify("Mon3tr", (MON3TR_DEVICE,), DeploySignals(summon_panel=True))) == [DEVICE]
    assert kinds(identify("Mon3tr", (MON3TR, MON3TR_DEVICE), DeploySignals(summon_panel=True))) == [SUMMON, DEVICE]
    assert kinds(identify("Mon3tr", (MON3TR, MON3TR_DEVICE), DeploySignals(summon_panel=False))) == [OPERATOR]


# ---- 草稿编译 ----

EVIDENCE = (Evidence("deploy-panel.jpg", "信息面板", 20.0),)


def event(
    t, identity_or_name, *, location=(1, 1), direction=(), direction_ui=True, signals=NO_SIGNALS, kind=None, role=()
):
    if isinstance(identity_or_name, str):
        name, skill = (Candidate(identity_or_name, 0.99),), ()
        kind = kind or (Candidate(OPERATOR, 1.0),)
        flags = frozenset()
    else:
        identity = identity_or_name
        name, role, skill = identity.name, identity.role, identity.skill
        kind = kind or identity.kind
        flags = identity.flags(())
    return DeployEvent(
        video_time=t,
        name=name,
        skill=skill or (Candidate(1, 0.99),),
        elite=(),
        location=(Candidate(location, 0.99),),
        direction=direction,
        evidence=(Evidence(f"deploy-{t}.jpg", "部署", t),),
        flags=flags,
        kind=kind,
        role=role,
        direction_ui=direction_ui,
        signals=signals,
    )


def observe(*deployments, units=(MON3TR,), roster=()):
    return DeploymentObservation(
        source=Source("sample.mp4"),
        battle=TimeSpan(10.0, 120.0),
        stage=Estimate((Candidate("act56side_ex04", 1.0),), EVIDENCE),
        difficulty=DifficultyDecision(Difficulty.RAID, DifficultyBasis.RAID_BUTTON),
        roster=tuple(roster),
        initial_speed=SpeedState(1, EVIDENCE),
        speed_toggles=(),
        deployments=tuple(deployments),
        battle_end=Evidence("battle-end.jpg", "结算", 120.0),
        units=tuple(units),
    )


def compile_(obs):
    return compile_draft(obs, {"maa": "a" * 40, "gamedata": "b" * 40}, "v6.7.0")


def pending_at(draft, pointer, kind=None):
    return [p for p in draft["pending"] if p["pointer"] == pointer and (kind is None or p["kind"] == kind)]


UP = (Candidate(Direction.UP, 0.99),)


def test_summon_and_device_deploys_stay_out_of_the_oper_table():
    summon = identify("Mon3tr", signals=DeploySignals(summon_panel=True))
    crate = identify("障碍物", units=(CRATE,))
    draft = compile_(
        observe(
            event(20.0, "凯尔希", direction=UP),
            event(30.0, summon, location=(1, 2), direction=UP),
            event(40.0, crate, location=(2, 2), direction_ui=False),
            units=(MON3TR, CRATE),
        )
    )
    actions = draft["copilot"]["actions"]
    assert actions[:3] == [
        {"type": "Deploy", "name": "凯尔希", "location": [1, 1], "direction": "Up"},
        {"type": "Deploy", "name": "Mon3tr", "location": [1, 2], "direction": "Up"},
        {"type": "Deploy", "name": "障碍物", "location": [2, 2], "direction": "None"},
    ]
    assert [o["name"] for o in draft["copilot"]["opers"]] == draft["generated_opers"] == ["凯尔希"]
    assert draft["unit_kinds"] == ["operator", "summon", "device", None]
    assert not [p for p in draft["pending"] if p["pointer"].startswith(("/actions/1", "/actions/2"))]
    assert draft["copilot"]["doc"]["title"] == "act56side_ex04 凯尔希"
    assert draft["hints"] == []


def test_direction_ui_without_a_readable_arrow_is_pending_not_none():
    crate = identify("障碍物", units=(CRATE,))
    draft = compile_(observe(event(40.0, crate, direction=(), direction_ui=True), units=(CRATE,)))
    assert draft["copilot"]["actions"][0]["direction"] is None
    (item,) = pending_at(draft, "/actions/0/direction")
    assert item["candidates"] == []


def test_operator_without_direction_ui_is_still_pending():
    draft = compile_(observe(event(20.0, "凯尔希", direction=(), direction_ui=False), units=()))
    assert draft["copilot"]["actions"][0]["direction"] is None
    assert pending_at(draft, "/actions/0/direction")


def test_unresolved_cross_category_name_gets_a_category_item():
    # 费用降幅 20 和干员、装置的费用都对不上，类别分不开
    unsure = identify("Mon3tr", (MON3TR_DEVICE,), DeploySignals(cost_drop=20))
    draft = compile_(
        observe(event(20.0, "凯尔希", direction=UP), event(30.0, unsure, direction_ui=False), units=(MON3TR_DEVICE,))
    )
    (item,) = pending_at(draft, "/actions/1", CATEGORY)
    assert [(c["value"], c["confidence"]) for c in item["candidates"]] == [("operator", 0.5), ("device", 0.5)]
    assert item["chosen"] is None
    # 最高候选是干员：进干员表，写职业 role；朝向没有界面，同名的只有没方向的装置，候选里有“无”，交给人选
    action = draft["copilot"]["actions"][1]
    assert action["role"] == "medic"
    assert draft["generated_opers"] == ["凯尔希", "Mon3tr"]
    (direction,) = pending_at(draft, "/actions/1/direction")
    assert [c["value"] for c in direction["candidates"]] == ["None"]


def test_unresolved_name_with_a_unit_on_top_still_offers_the_operator_entry():
    # 分不开、最高候选是关卡装置：动作按装置写（不写 role），干员表里仍有选干员时要用的条目
    tie = (Candidate(DEVICE, 0.5), Candidate(OPERATOR, 0.5))
    draft = compile_(observe(event(30.0, "Mon3tr", direction=UP, kind=tie), units=(MON3TR_DEVICE,)))
    assert "role" not in draft["copilot"]["actions"][0]
    assert draft["unit_kinds"][0] == "device"
    assert draft["generated_opers"] == ["Mon3tr"]
    (item,) = pending_at(draft, "/actions/0", CATEGORY)
    assert [c["value"] for c in item["candidates"]] == ["device", "operator"]


def test_operator_sharing_a_name_with_a_summon_writes_its_role_and_others_do_not():
    draft = compile_(
        observe(
            event(20.0, "凯尔希", direction=UP),
            event(25.0, identify("Mon3tr", signals=DeploySignals(summon_panel=False)), direction=UP),
            event(30.0, "冻河", direction=UP),
        )
    )
    actions = draft["copilot"]["actions"]
    assert actions[1]["role"] == "medic"
    assert "role" not in actions[0] and "role" not in actions[2]
    assert not pending_at(draft, "/actions/1/role")


def summon_event(t, waiting=None):
    identity = identify("Mon3tr", signals=DeploySignals(summon_panel=True))
    return event(t, identity, direction=UP, signals=DeploySignals(summon_panel=True, operator_card_waiting=waiting))


def operator_mon3tr(t):
    return event(t, identify("Mon3tr", signals=DeploySignals(summon_panel=False)), direction=UP)


@pytest.mark.parametrize(
    ("deploys", "roster", "hinted"),
    [
        # 画面读数为准
        ((lambda: [event(20.0, "凯尔希", direction=UP), summon_event(30.0, True)]), (), [1]),
        ((lambda: [event(20.0, "凯尔希", direction=UP), summon_event(30.0, False)]), ("Mon3tr",), []),
        # 没读到时按编队名单和部署顺序推断：同名干员还没部署，卡在待部署区
        ((lambda: [event(20.0, "凯尔希", direction=UP), summon_event(30.0), operator_mon3tr(40.0)]), (), [1]),
        ((lambda: [event(20.0, "凯尔希", direction=UP), summon_event(30.0)]), ("凯尔希", "Mon3tr"), [1]),
        ((lambda: [event(20.0, "凯尔希", direction=UP), operator_mon3tr(25.0), summon_event(30.0)]), (), []),
        # 没有同名干员：不是同名冲突
        ((lambda: [event(20.0, "凯尔希", direction=UP), summon_event(30.0)]), ("凯尔希",), []),
    ],
)
def test_hint_when_the_same_named_operator_card_is_still_waiting(deploys, roster, hinted):
    draft = compile_(observe(*deploys(), roster=roster))
    assert [h["pointer"] for h in draft["hints"]] == [f"/actions/{i}" for i in hinted]
    for hint in draft["hints"]:
        assert hint["id"].startswith("h")
        assert "MAA 可能拖错卡（MAA 协议的限制）" in hint["message"]
    # 提示不是待确认项
    assert not [p for p in draft["pending"] if p["pointer"] in {h["pointer"] for h in draft["hints"]}]


def test_hint_for_an_unresolved_category_when_the_operator_card_is_waiting():
    def draft_with(waiting):
        unsure = identify("Mon3tr", signals=DeploySignals(cost_drop=12))
        signals = DeploySignals(cost_drop=12, operator_card_waiting=waiting)
        return compile_(
            observe(event(20.0, "凯尔希", direction=UP), event(30.0, unsure, direction=UP, signals=signals))
        )

    draft = draft_with(True)
    assert pending_at(draft, "/actions/1", CATEGORY)
    (hint,) = draft["hints"]
    assert hint["pointer"] == "/actions/1"
    assert "选召唤物或关卡装置时这一步 MAA 可能拖错卡" in hint["message"]
    assert draft_with(False)["hints"] == []


def test_screen_readings_outweigh_a_roster_without_the_operator():
    # 编队名单可能漏读：画面读数说是干员时，不因为编队名单里没有就唯一判成召唤物；只记下不在编队名单里，名字把握不够时才问
    operator = identify("Mon3tr", signals=DeploySignals(cost_drop=17, summon_panel=False), roster=("凯尔希",))
    assert kinds(operator) == [OPERATOR]
    assert Flag.NOT_IN_ROSTER in operator.flags(("凯尔希",))
    summon = identify("Mon3tr", signals=DeploySignals(cost_drop=10, summon_panel=True), roster=("凯尔希",))
    assert kinds(summon) == [SUMMON]


TIED_NAMES = """
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import PanelText
from maavideo2copilot.observation import Unit, UnitKind

class NoOperators:
    def operator_names(self):
        return []

    def operators(self, name):
        return []

units = [Unit(n, UnitKind.SUMMON, (3,)) for n in ("棋子甲", "棋子乙", "棋子丙", "棋子丁")]
panel = [PanelText(Text("棋子", 0.99), None, 60, ())]
print(",".join(c.value for c in Identifier(NoOperators()).identify(panel, True, units).name))
"""


def test_tied_name_candidates_keep_the_unit_order_under_any_hash_seed():
    # 读到的文字和几个召唤物名字的相似度完全相同：候选的先后跟着候选单位的先后，不随字符串哈希的种子变
    orders = {
        subprocess.run(
            [sys.executable, "-c", TIED_NAMES],
            # 子进程按 UTF-8 写出中文名字：Windows 上管道的默认编码不是 UTF-8
            env={**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout.strip()
        for seed in range(6)
    }
    assert orders == {"棋子甲,棋子乙,棋子丙,棋子丁"}
