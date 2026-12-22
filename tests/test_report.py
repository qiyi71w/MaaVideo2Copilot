"""报告：用草稿夹具写出 report.html，只看页面上显示的文字、引用的图片和页内链接。"""

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import pytest

from maavideo2copilot.analyze.report import REPORT_FILE, write_report

FIXTURE = Path(__file__).parent / "fixtures" / "draft_report.json"
_VOID = {"img", "meta", "br", "hr", "input", "link"}


class Page(HTMLParser):
    """按元素 id 收集其中的文字、图片、页内链接、表格行和各 class 的文字，另外收集整页的图片和链接。"""

    def __init__(self, text: str):
        super().__init__()
        self.stack: list[tuple[str | None, list[str]]] = []  # 每层元素的 (id, class 列表)
        self.text: dict[str, str] = {}
        self.images: dict[str, list[str]] = {}
        self.anchors: dict[str, list[str]] = {}
        self.rows: dict[str, list[list[str]]] = {}
        self.classes: dict[tuple[str, str], str] = {}  # (id, class) -> 这个 id 里带该 class 的元素的文字
        self.all_images: list[str] = []
        self.links: list[str] = []
        self.row: list[str] | None = None
        self.cell: str | None = None
        self.feed(text)

    def _ids(self) -> list[str]:
        return [element for element, _ in self.stack if element]

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img":
            self.all_images.append(a["src"])
            for element in self._ids():
                self.images[element].append(a["src"])
        if tag == "a":
            self.links.append(a["href"])
            if a["href"].startswith("#"):
                for element in self._ids():
                    self.anchors[element].append(a["href"][1:])
        if tag == "tr":
            self.row = []
        if tag == "td":
            self.cell = ""
        if tag in _VOID:
            return
        if "id" in a:
            for store in (self.images, self.anchors, self.rows):
                store[a["id"]] = []
            self.text[a["id"]] = ""
        self.stack.append((a.get("id"), (a.get("class") or "").split()))

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if tag == "td" and self.row is not None and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        if tag == "tr" and self.row is not None:
            for element in self._ids():
                self.rows[element].append(self.row)
            self.row = None
        self.stack.pop()

    def handle_data(self, data):
        ids = self._ids()
        for element in ids:
            self.text[element] += data
            for _, classes in self.stack:
                for c in classes:
                    self.classes[element, c] = self.classes.get((element, c), "") + data
        if self.cell is not None:
            self.cell += data


@pytest.fixture
def draft():
    return json.loads(FIXTURE.read_text("utf-8"))


@pytest.fixture
def page(tmp_path, draft):
    """像 analyze 的输出目录一样：证据图和报告放在同一层。"""
    for items in [*draft["evidence"], draft["difficulty_basis"]["evidence"]]:
        for item in items:
            (tmp_path / item["image"]).write_bytes(b"jpeg")
    assert write_report(tmp_path, draft) == REPORT_FILE
    return Page((tmp_path / REPORT_FILE).read_text("utf-8"))


def test_every_pending_item_shows_its_candidates_and_evidence(page, draft):
    for item in draft["pending"]:
        pid = item["id"]
        assert page.classes.get((pid, "pid")) == pid  # 页面上看得到 id，不只是锚点
        assert item["reason"] in page.text[pid]
        rows = page.rows[pid][1:] if item["candidates"] else page.rows[pid]  # 去掉表头
        expected = [
            (
                json.dumps(c["value"], ensure_ascii=False),
                f"{c['confidence']:.2f}" if c["confidence"] is not None else "未给出",
            )
            for c in item["candidates"]
        ]
        assert len(rows) == len(expected)
        for (shown, confidence), (literal, wanted) in zip(rows, expected, strict=True):
            assert shown.startswith(literal)
            assert confidence == wanted
        assert ("没有候选" in page.classes.get((pid, "none"), "")) == (not item["candidates"])
        assert [unquote(src) for src in page.images[pid]] == [e["image"] for e in item["evidence"]]
        for e in item["evidence"]:
            assert e["note"] in page.text[pid]


def test_pending_items_name_the_field_they_point_to(page):
    assert "第 3 个动作（部署 德克萨斯，格子 [5, 5]）的干员" in page.text["p2"]
    assert "第 4 个动作（部署 冻河，格子 [4, 4]）的朝向" in page.text["p3"]
    assert "干员表第 2 项（德克萨斯）的几技能" in page.text["p4"]
    assert "第 5 个动作（部署 德克萨斯，格子 [6, 5]）：保留还是删除" in page.text["p5"]


def test_new_kind_of_evidence_is_shown_without_special_handling(page):
    assert "新的证据说明：部署后干员的剪影" in page.text["p3"]
    assert "deploy-03-silhouette.jpg" in page.images["p3"]
    assert "deploy-03-silhouette.jpg" in page.images["a4"]


def test_timeline_lists_every_action_with_its_evidence_and_pending_links(page, draft):
    for i, items in enumerate(draft["evidence"]):
        assert [unquote(src) for src in page.images[f"a{i + 1}"]] == [e["image"] for e in items]
    assert "[5, 5]" in page.text["a3"]
    linked = {
        f"a{int(item['pointer'].split('/')[2]) + 1}": item["id"]
        for item in draft["pending"]
        if item["pointer"].startswith("/actions/")
    }
    assert linked == {"a1": "p1", "a3": "p2", "a4": "p3", "a5": "p5"}
    for i in range(len(draft["copilot"]["actions"])):
        action = f"a{i + 1}"
        assert [p for p in page.anchors[action] if p.startswith("p")] == ([linked[action]] if action in linked else [])


def test_referenced_images_exist_and_links_resolve(tmp_path, page):
    assert page.all_images
    for src in page.all_images:
        assert (tmp_path / unquote(src)).is_file()
    for href in page.links:
        if href.startswith("#"):
            assert href[1:] in page.text
        else:
            assert (tmp_path / unquote(href)).is_file()


def test_text_from_the_video_is_escaped(page):
    # 面板上读到的文字原样显示，不会变成页面里的标签
    assert "「<b>德克萨斯</b>」" in page.text["p2"]


def difficulty_gloss(page: Page) -> str:
    """对局信息里难度取值的中文含义。干员表也在这一节里，它的几技能、技能用法也带含义，排在难度后面，去掉。"""
    return page.classes["battle", "gloss"].removesuffix(page.classes.get(("opers", "gloss"), ""))


def test_battle_information_and_resource_versions(page, draft):
    info = page.text["battle"]
    for value in (draft["resources"]["maa"], draft["resources"]["gamedata"], "sample.mp4", "BV1xx411c7mD", "示例作者"):
        assert value in info
    assert "0:11.4–1:47.8" in info
    assert difficulty_gloss(page) == "突袭"
    assert "依据：拍到了“开始突袭”的画面" in info
    assert page.images["battle"] == ["pre-battle.jpg"]


def render(tmp_path, draft) -> Page:
    write_report(tmp_path, draft)
    return Page((tmp_path / REPORT_FILE).read_text("utf-8"))


def test_timeline_shows_game_clock_and_video_time(tmp_path, draft):
    count = len(draft["copilot"]["actions"])
    draft["action_times"] = [{"video_time": 20.0 + i, "game_time": 2.0 * i} for i in range(count)]
    draft["action_times"][-1]["game_time"] = None  # 没有游戏时钟读数的只写视频时间
    draft["unit_events"] = [
        {
            "id": "e1",
            "kind": "select",
            "pointer": "/actions/1",
            "unit": "/actions/0",
            "video_time": 20.5,
            "game_time": 1.0,
            "ready": None,
            "released": None,
            "trigger": None,
            "gives_cost": None,
            "message": "点开了这名场上单位，没有放技能",
            "evidence": [],
        }
    ]
    draft["departures"] = [
        {
            "id": "l1",
            "unit": "/actions/0",
            "pointer": "/actions/2",
            "video_time": 21.5,
            "game_time": 3.0,
            "reason": "defeated",
            "message": "离场（被击倒）",
            "evidence": [],
        }
    ]
    draft["game_clock"] = {"scale": 1.0, "ratio": 1.01, "increments": 80, "seconds": 75.0}
    page = render(tmp_path, draft)
    assert page.classes["a2", "when"] == "游戏时钟 0:02.0视频时间 0:21.0"
    assert page.classes[f"a{count}", "when"] == f"视频时间 0:{19 + count:02d}.0"
    assert page.classes["e1", "when"] == "游戏时钟 0:01.0视频时间 0:20.5"
    assert page.classes["l1", "when"] == "游戏时钟 0:03.0视频时间 0:21.5"
    info = page.text["battle"]
    assert "游戏时钟" in info and "80 次回费" in info and "1.01 倍" in info and "没有后期变速" in info
    draft["game_clock"] = {"scale": 1.52, "ratio": 1.52, "increments": 80, "seconds": 75.0}
    assert "已按 1.52 倍换算" in render(tmp_path, draft).text["battle"]
    draft["game_clock"] = {"scale": 1.0, "ratio": None, "increments": 6, "seconds": 5.0}
    assert "没有用费用回复核对" in render(tmp_path, draft).text["battle"]


def test_segmented_game_clock_shows_segments_and_unsure_times(tmp_path, draft):
    count = len(draft["copilot"]["actions"])
    draft["action_times"] = [
        {"video_time": 20.0 + i, "game_time": 2.0 * i, "game_time_error": 1.2 if i == 1 else None} for i in range(count)
    ]
    draft["game_clock"] = {
        "scale": None,
        "ratio": 1.3,
        "increments": 130,
        "seconds": 100.0,
        "segments": [
            {"start": 10.0, "end": 59.5, "scale": 1.0, "ratio": 1.01, "increments": 60, "seconds": 60.0},
            {"start": 59.5, "end": 100.0, "scale": 1.75, "ratio": 1.75, "increments": 70, "seconds": 40.0},
        ],
        "unsure": [{"start": 58.0, "end": 61.0, "error": 1.2}],
    }
    page = render(tmp_path, draft)
    assert page.classes["a2", "when"] == "游戏时钟 0:02.0±1.2 秒，变速分界附近说不准视频时间 0:21.0"
    assert page.classes["a1", "when"] == "游戏时钟 0:00.0视频时间 0:20.0"
    info = page.text["battle"]
    assert "0:10.0–0:59.5：60 次回费，1.01 倍，看作没有变速" in info
    assert "0:59.5–1:40.0：70 次回费，1.75 倍，按 1.75 倍换算" in info
    assert "0:58.0–1:01.0（可能差 1.2 秒）" in info


def test_pending_difficulty_is_named_and_linked_from_the_battle_information(tmp_path, draft):
    draft["copilot"]["difficulty"] = 2
    draft["difficulty_basis"] = {"note": "没有拍到本关的开战前画面，难度列为待确认项", "evidence": []}
    draft["pending"].append(
        {
            "id": "p9",
            "pointer": "/difficulty",
            "kind": "field",
            "reason": "没有拍到本关的开战前画面；待部署区的卡片费用更像突袭，突袭排在前面：塔露拉的卡 46 费",
            "candidates": [{"value": 2, "confidence": None}, {"value": 1, "confidence": None}],
            "evidence": [{"image": "deploy-02-cards.jpg", "note": "待部署区卡片", "video_time": 38.2}],
            "chosen": None,
        }
    )
    page = render(tmp_path, draft)
    assert difficulty_gloss(page) == "突袭"
    assert "依据：没有拍到本关的开战前画面，难度列为待确认项" in page.text["battle"]
    assert page.images["battle"] == []
    assert "p9" in page.anchors["battle"]
    assert "难度：普通还是突袭" in page.text["p9"]
    assert "草稿里现在填的是 2 突袭" in page.text["p9"]
    assert [row[0] for row in page.rows["p9"][1:]] == ["2 突袭", "1 普通"]
    assert "#battle" in page.links  # 待确认项链回对局信息


def test_compatible_difficulty_is_glossed(tmp_path, draft):
    draft["copilot"]["difficulty"] = 3
    draft["difficulty_basis"] = {"note": "用 --difficulty 指定", "evidence": []}
    write_report(tmp_path, draft)
    assert difficulty_gloss(Page((tmp_path / REPORT_FILE).read_text("utf-8"))) == "兼容"


@pytest.mark.parametrize("pending", [True, False], ids=["with-pending", "without-pending"])
def test_guide_gives_a_finalize_command_that_runs_where_the_report_is(tmp_path, draft, pending):
    # 草稿和报告在同一个输出目录里；命令只写文件名，所以要说明在这个目录里运行。
    if not pending:
        draft["pending"] = []
    write_report(tmp_path, draft)
    guide = Page((tmp_path / REPORT_FILE).read_text("utf-8")).text["guide"]
    assert "在这份报告所在的目录里运行 mv2c finalize draft.json --out 作业.json" in guide


def summon_draft(waiting: bool) -> dict:
    """凯尔希、召唤物 Mon3tr、障碍物（没有朝向选择界面）和一个分不开类别的 Mon3tr。"""
    from test_summon_identity import CRATE, MON3TR, UP, compile_, event, identify, observe, summon_event

    from maavideo2copilot.observation import DeploySignals

    unsure = identify("Mon3tr", signals=DeploySignals(cost_drop=12))
    return compile_(
        observe(
            event(20.0, "凯尔希", direction=UP),
            summon_event(30.0, waiting),
            event(40.0, identify("障碍物", units=(CRATE,)), direction_ui=False),
            event(50.0, unsure, direction=UP),
            units=(MON3TR, CRATE),
        )
    )


def test_summon_deploys_category_items_and_hints_are_shown(tmp_path):
    draft = summon_draft(waiting=True)
    write_report(tmp_path, draft)
    page = Page((tmp_path / REPORT_FILE).read_text("utf-8"))
    assert "部署召唤物 Mon3tr" in page.text["a2"]
    assert "部署关卡装置 障碍物" in page.text["a3"] and "朝向None 无" in page.text["a3"]
    assert "职业（role）medic" in page.text["a4"]
    (category,) = [p for p in draft["pending"] if p["kind"] == "category"]
    pid = category["id"]
    assert "第 4 个动作（部署 Mon3tr，格子 [1, 1]）：部署的是干员还是召唤物" in page.text[pid]
    assert [row[0] for row in page.rows[pid][1:]] == ['"operator" 干员', '"summon" 召唤物']
    assert '草稿里现在按 "operator" 干员 写' in page.text[pid]
    assert pid in page.anchors["a4"]
    assert '"summon"（召唤物）' in page.text["guide"]
    # 提示区：每条提示链接到它涉及的动作，动作也链接回提示
    (hint,) = draft["hints"]
    assert "第 2 个动作（部署召唤物 Mon3tr，格子 [1, 1]）" in page.text[hint["id"]]
    assert hint["message"] in page.text["hints"]
    assert "a2" in page.anchors[hint["id"]] and hint["id"] in page.anchors["a2"]


def test_hints_section_without_hints(tmp_path):
    write_report(tmp_path, summon_draft(waiting=False))
    page = Page((tmp_path / REPORT_FILE).read_text("utf-8"))
    assert "没有提示。" in page.text["hints"]


def test_name_items_say_name_for_summons_and_devices_and_operator_for_operators(tmp_path):
    from test_summon_identity import CRATE, DEVICE, MON3TR, OPERATOR, SUMMON, UP, compile_, event, observe

    from maavideo2copilot.observation import Candidate

    def unsure(*names):
        return tuple(Candidate(n, 0.5 - 0.05 * k) for k, n in enumerate(names))

    draft = compile_(
        observe(
            event(20.0, "凯尔希", direction=UP),
            event(30.0, "Mon3tr", direction=UP, kind=(Candidate(SUMMON, 1.0),)),
            event(40.0, "冻河", direction=UP),
            event(50.0, "障碍物", location=(2, 2), direction_ui=False, kind=(Candidate(DEVICE, 1.0),)),
            units=(MON3TR, CRATE),
        )
    )
    actions = draft["copilot"]["actions"]
    for i, names in ((1, ("Mon3tr", "障碍物")), (2, ("冻河", "凯尔希")), (3, ("障碍物", "Mon3tr"))):
        actions[i]["name"] = None
        draft["pending"].append(
            {
                "id": f"n{i}",
                "kind": "field",
                "pointer": f"/actions/{i}/name",
                "reason": "名字读得不清楚",
                "candidates": [{"value": c.value, "confidence": c.confidence} for c in unsure(*names)],
                "evidence": [],
            }
        )
    assert draft["unit_kinds"][1:4] == [SUMMON, OPERATOR, DEVICE]
    write_report(tmp_path, draft)
    page = Page((tmp_path / REPORT_FILE).read_text("utf-8"))
    # 待确认区和时间线的链接用同一个说法：召唤物和关卡装置写“名字”，干员仍写“干员”
    assert "第 2 个动作（部署召唤物 （名字未定），格子 [1, 1]）的名字" in page.text["n1"]
    assert "n1 名字" in page.classes["a2", "flags"]
    assert "第 3 个动作（部署 （干员未定），格子 [1, 1]）的干员" in page.text["n2"]
    assert "n2 干员" in page.classes["a3", "flags"]
    assert "第 4 个动作（部署关卡装置 （名字未定），格子 [2, 2]）的名字" in page.text["n3"]
    assert "n3 名字" in page.classes["a4", "flags"]


def test_review_item_shows_its_position_frames_and_choices(tmp_path):
    from test_draft_compiler import compile_, deploy, observe, possible_cut

    draft = compile_(
        observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯"), deploy(45.0, "冻河")], cuts=(possible_cut(30.0),))
    )
    write_report(tmp_path, draft)
    html = (tmp_path / REPORT_FILE).read_text("utf-8")
    page = Page(html)
    (review,) = [p for p in draft["pending"] if p["kind"] == "review"]
    pid = review["id"]
    # 待确认项：指向两个动作之间，附前后画面，候选是没有漏掉和已补上
    assert "第 2 个动作和第 3 个动作之间：可能剪掉了一段，有没有少了动作" in page.text[pid]
    assert [row[0] for row in page.rows[pid][1:]] == [
        '"none_missing" 没有漏掉动作',
        '"inserted" 已在这里补上漏掉的动作',
    ]
    assert [unquote(src) for src in page.images[pid]] == ["cut-030.0-before.jpg", "cut-030.0-after.jpg"]
    assert "0:30.0 突变前最后一张画面" in page.text[pid] and "0:30.2 突变后第一张画面" in page.text[pid]
    assert "草稿里现在" not in page.text[pid]
    # 时间线：这个位置在第 2、3 个动作之间，和待确认项互相链接；不算在第 3 个动作的待确认项里
    cut = f"cut-{pid}"
    assert html.index('id="a2"') < html.index(f'id="{cut}"') < html.index('id="a3"')
    assert "0:30.0–0:30.2" in page.text[cut]
    assert pid in page.anchors[cut] and cut in page.anchors[pid]
    assert pid not in page.anchors["a3"]
    assert '"inserted"（已补上）' in page.text["guide"] and "actions" in page.text["guide"]


def test_missed_deploy_item_says_how_many_deploys_are_missing(tmp_path):
    from dataclasses import replace

    from test_draft_compiler import compile_, deploy, missed_deploy, observe

    obs = observe([deploy(18.0, "塔露拉"), deploy(45.0, "冻河")])
    draft = compile_(replace(obs, missed_deploys=(missed_deploy(30.0, 7, 5, 2),)))
    write_report(tmp_path, draft)
    page = Page((tmp_path / REPORT_FILE).read_text("utf-8"))
    (review,) = [p for p in draft["pending"] if p["kind"] == "review"]
    pid = review["id"]
    assert "第 1 个动作和第 2 个动作之间：可能漏认了 2 次部署" in page.text[pid]
    assert [unquote(src) for src in page.images[pid]] == ["missed-030.0-before.jpg", "missed-030.0-after.jpg"]
    row = page.text[f"cut-{pid}"]
    assert "可能漏认了 2 次部署" in row and "0:30.0–0:30.4" in row
    # 不套用跳剪的说法
    assert "剪" not in page.text[pid] and "剪" not in row


def test_missed_deploy_item_lists_every_position_it_may_belong_to(tmp_path):
    from dataclasses import replace

    from test_draft_compiler import compile_, deploy, missed_deploy, observe

    obs = observe([deploy(18.0, "塔露拉"), deploy(30.2, "德克萨斯"), deploy(45.0, "冻河")])
    draft = compile_(replace(obs, missed_deploys=(missed_deploy(30.0),)))
    write_report(tmp_path, draft)
    page = Page((tmp_path / REPORT_FILE).read_text("utf-8"))
    (review,) = [p for p in draft["pending"] if p["kind"] == "review"]
    where = "第 1 个动作和第 2 个动作之间，或者第 2 个动作和第 3 个动作之间"
    assert f"{where}：可能漏认了 1 次部署" in page.text[review["id"]]
    assert where in page.text[f"cut-{review['id']}"]


def test_camera_move_hint_shows_its_position_and_frames(tmp_path):
    from test_draft_compiler import camera_move, compile_, deploy, observe

    draft = compile_(
        observe([deploy(18.0, "塔露拉"), deploy(30.0, "德克萨斯"), deploy(45.0, "冻河")], moves=(camera_move(25.0),))
    )
    write_report(tmp_path, draft)
    html = (tmp_path / REPORT_FILE).read_text("utf-8")
    page = Page(html)
    (hint,) = draft["hints"]
    hid = hint["id"]
    # 提示区：写明位置和说明，附移动前后的画面
    assert "第 1 个动作和第 2 个动作之间：镜头移动" in page.text[hid]
    assert hint["message"] in page.text[hid]
    assert [unquote(src) for src in page.images[hid]] == ["camera-025.0-before.jpg", "camera-025.0-after.jpg"]
    # 时间线：这个位置在第 1、2 个动作之间，和提示互相链接；不算在第 2 个动作的提示里
    row = f"camera-{hid}"
    assert html.index('id="a1"') < html.index(f'id="{row}"') < html.index('id="a2"')
    assert "0:25.0–0:27.0" in page.text[row] and "补移动镜头动作" in page.text[row]
    assert hid in page.anchors[row] and row in page.anchors[hid]
    assert hid not in page.anchors["a2"]
    # 提示区的导语不再说提示不用处理：镜头移动的提示要在作业里补动作
    assert "提示不用处理" not in html and "要在定稿后的作业里补上移动镜头动作" in html


@pytest.mark.parametrize("last", [False, True], ids=["between-actions", "after-the-last-action"])
@pytest.mark.parametrize(
    ("left", "order"),
    [
        (20.0, ["离场", "镜头移动", "技能释放"]),
        (25.0, ["离场", "镜头移动", "技能释放"]),  # 和镜头移动开始同一时刻：离场在前
        (26.0, ["镜头移动", "离场", "技能释放"]),
        (30.0, ["镜头移动", "技能释放", "离场"]),
    ],
    ids=["leave-before-move", "leave-at-move", "leave-while-moving", "leave-after-move"],
)
def test_camera_moves_leaves_and_events_between_two_actions_are_in_time_order(tmp_path, left, order, last):
    from dataclasses import replace

    from test_draft_compiler import camera_move, compile_, deploy, evidence, observe, released, with_skills

    from maavideo2copilot.observation import Departure, LeaveReason

    # 同一个间隔里：25 秒开始镜头移动，28 秒放技能，left 秒离场
    obs = observe(
        [deploy(10.0, "塔露拉"), deploy(12.0, "冻河", location=(2, 2)), deploy(40.0, "德克萨斯")],
        moves=(camera_move(25.0),),
    )
    obs = replace(obs, departures=(Departure(1, left, LeaveReason.DEFEATED, evidence(left)),))
    draft = compile_(with_skills(obs, released(0, 28.0)))
    (hint,), (leave,), (event,) = draft["hints"], draft["departures"], draft["unit_events"]
    assert hint["pointer"] == leave["pointer"] == event["pointer"] == "/actions/2"
    if last:
        for item in (hint, leave, event):
            item["pointer"] = f"/actions/{len(draft['copilot']['actions'])}"
    write_report(tmp_path, draft)
    html = (tmp_path / REPORT_FILE).read_text("utf-8")
    places = {
        "镜头移动": html.index(f'id="camera-{hint["id"]}"'),
        "离场": html.index(f'id="{leave["id"]}"'),
        "技能释放": html.index(f'id="{event["id"]}"'),
    }
    assert sorted(places, key=places.__getitem__) == order
    following = html.index('id="a3"')
    assert all((place > following) == last for place in places.values())


@pytest.mark.parametrize(
    ("unsure", "released", "label"),
    [
        (True, 30.0, "可能释放"),
        (True, None, "可能释放"),  # 标记消失、看不出单位还在不在：没有释放时刻，也拿不准
        (False, 30.0, "技能释放"),
        (False, None, "技能就绪"),
    ],
    ids=["unsure-released", "unsure-unknown", "released", "ready"],
)
def test_unsure_releases_are_labelled_as_possible(tmp_path, draft, unsure, released, label):
    draft["unit_events"] = [
        {
            "id": "e1",
            "kind": "skill",
            "pointer": "/actions/1",
            "unit": "/actions/0",
            "video_time": 30.0,
            "game_time": None,
            "ready": [27.0, 30.0],
            "released": released,
            "trigger": "manual",
            "gives_cost": False,
            "unsure": unsure,
            "message": "说明",
            "evidence": [],
        }
    ]
    assert render(tmp_path, draft).classes["e1", "n"] == f"{label}视频时间 0:30.0"


def test_timed_action_shows_its_wait_condition_and_both_frames(tmp_path):
    from dataclasses import replace

    from test_draft_compiler import compile_, evidence, observe
    from test_instant_timed import select, timed_deploy

    from maavideo2copilot.observation import SkillStop

    deploy = timed_deploy(30.0, "塔露拉", drag=29.5, available=20.0)
    deploy = replace(deploy, evidence=(*evidence(20.0, "卡片可部署"), *evidence(29.5, "开始拖卡"), *evidence(30.0)))
    later = timed_deploy(40.0, "冻河", drag=39.8, available=39.5, location=(2, 2))
    obs = replace(
        observe([deploy, later]),
        kills=((12.0, 0), (28.8, 4)),
        selects=(select(50.0, 50.4),),
        skill_stops=(SkillStop(0, 0, evidence(50.0, "技能按钮显示 STOP")),),
    )
    page = render(tmp_path, compile_(obs))
    timed = page.text["a1"]
    assert "择时" in timed and "卡片可部署以后等了 9.5 游戏秒" in timed
    assert "击杀数达到 4" in timed and "pre_delay 700 毫秒" in timed
    # 条件满足和执行两个时刻的画面放在择时说明里，动作的证据图不再重复
    assert [unquote(src) for src in page.images["a1"]] == [
        "evidence/0020.0.png",
        "evidence/0029.5.png",
        "evidence/0030.0.png",
    ]
    assert "即时：卡片可部署后 0.3 游戏秒执行，写击杀数下限 kills 4" in page.text["a2"]
    assert "提前结束技能 塔露拉" in page.text["a3"]


def test_deploy_without_a_known_available_time_reads_as_instant_with_its_kills_floor(tmp_path):
    from dataclasses import replace

    from test_draft_compiler import compile_, observe
    from test_instant_timed import timed_deploy

    obs = replace(observe([timed_deploy(30.0, "自爆榴弹", drag=29.5, available=None)]), kills=((12.0, 0), (25.0, 7)))
    page = render(tmp_path, compile_(obs))
    assert "即时：看不出卡片什么时候可部署，按即时处理，只写击杀数下限 kills 7" in page.text["a1"]


@pytest.mark.parametrize(
    ("available", "line"),
    [
        # 卡片 29 秒可部署、29.5 秒拿起：作业带 pre_delay，说明和作业一致
        (
            29.0,
            (
                "即时：卡片可部署后 0.5 游戏秒执行，写击杀数下限 kills 7（执行那一刻的击杀数），"
                "再等 pre_delay 500 毫秒（从卡片可部署和击杀数达到中较晚的那一刻算起）"
            ),
        ),
        # 拿起卡的那一刻卡片才可部署：没有要补的时间，照旧只写下限
        (29.5, "即时：卡片可部署后 0.0 游戏秒执行，只写击杀数下限 kills 7（执行那一刻的击杀数），不写 pre_delay"),
    ],
    ids=["with-pre-delay", "without-pre-delay"],
)
def test_instant_deploy_with_a_kills_floor_reads_the_same_as_its_action(tmp_path, available, line):
    from dataclasses import replace

    from test_draft_compiler import compile_, observe
    from test_instant_timed import timed_deploy

    deploys = [timed_deploy(30.0, "塔露拉", drag=29.5, available=available)]
    draft = compile_(replace(observe(deploys), kills=((12.0, 0), (25.0, 7))))
    assert ("pre_delay" in draft["copilot"]["actions"][0]) == ("再等" in line)
    assert line in render(tmp_path, draft).text["a1"]


def test_bullet_time_with_a_kills_floor_reads_its_pre_delay_from_the_kills(tmp_path):
    from dataclasses import replace

    from test_bullet_time import opened, two_deploys
    from test_draft_compiler import compile_

    # 击杀数 25 秒到 6，德克萨斯的卡 29 秒可部署，作者 30 秒点开塔露拉：子弹时间的 pre_delay 从击杀数达到算起
    obs = two_deploys(opened(30.0, 31.0), 31.1)
    texas = replace(obs.deployments[1], available=29.0)
    draft = compile_(replace(obs, deployments=(obs.deployments[0], texas), kills=((12.0, 0), (25.0, 6), (26.0, 6))))
    assert draft["copilot"]["actions"][1]["pre_delay"] == 5000
    assert (
        "写击杀数下限 kills 6（执行那一刻的击杀数），再等 pre_delay 5000 毫秒"
        "（从击杀数达到下限算起，早于上一个动作结束时从上一个动作结束算起）"
    ) in render(tmp_path, draft).text["a2"]


def test_timed_action_decided_by_kills_within_the_clock_error_does_not_claim_the_delay_passed_the_boundary(tmp_path):
    from dataclasses import replace

    from test_draft_compiler import compile_, observe
    from test_instant_timed import near_boundary_deploy, timed_deploy

    # 延迟 4.2 游戏秒、时钟可能差 ±0.5 秒：择时是画面上的击杀数决定的，不能说延迟超过了界线
    page = render(tmp_path, compile_(near_boundary_deploy(((12.0, 3), (22.0, 4), (23.0, 4)))))
    timed = page.text["a1"]
    assert "卡片可部署以后等了 4.2 游戏秒才执行，离即时的界线不超过时钟误差，按画面上的击杀数写成择时" in timed
    assert "超过即时的界线" not in timed
    # 延迟明显超过界线的照旧
    far = replace(observe([timed_deploy(30.0, "塔露拉", drag=29.5, available=20.0)]), kills=((12.0, 0), (28.8, 4)))
    (tmp_path / "far").mkdir()
    assert "等了 9.5 游戏秒才执行，超过即时的界线" in render(tmp_path / "far", compile_(far)).text["a1"]
