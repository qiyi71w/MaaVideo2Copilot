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
    """按元素 id 收集其中的文字和图片，另外收集整页的图片、链接和 id。"""

    def __init__(self, text: str):
        super().__init__()
        self.depth = 0
        self.open: list[tuple[str, int]] = []
        self.text: dict[str, str] = {}
        self.images: dict[str, list[str]] = {}
        self.all_images: list[str] = []
        self.links: list[str] = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img":
            self.all_images.append(a["src"])
            for element, _ in self.open:
                self.images[element].append(a["src"])
        if tag == "a":
            self.links.append(a["href"])
        if tag in _VOID:
            return
        self.depth += 1
        if "id" in a:
            self.open.append((a["id"], self.depth))
            self.text[a["id"]] = ""
            self.images[a["id"]] = []

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if self.open and self.open[-1][1] == self.depth:
            self.open.pop()
        self.depth -= 1

    def handle_data(self, data):
        for element, _ in self.open:
            self.text[element] += data


@pytest.fixture
def draft():
    return json.loads(FIXTURE.read_text("utf-8"))


@pytest.fixture
def page(tmp_path, draft):
    """像 analyze 的输出目录一样：证据图和报告放在同一层。"""
    for items in draft["evidence"]:
        for item in items:
            (tmp_path / item["image"]).write_bytes(b"jpeg")
    assert write_report(tmp_path, draft) == REPORT_FILE
    return Page((tmp_path / REPORT_FILE).read_text("utf-8"))


def test_every_pending_item_shows_its_candidates_and_evidence(page, draft):
    for item in draft["pending"]:
        text = page.text[item["id"]]
        assert item["reason"] in text
        if item["candidates"]:
            for c in item["candidates"]:
                assert json.dumps(c["value"], ensure_ascii=False) in text
                assert (f"{c['confidence']:.2f}" if c["confidence"] is not None else "未给出") in text
        else:
            assert "没有候选" in text
        assert [unquote(src) for src in page.images[item["id"]]] == [e["image"] for e in item["evidence"]]
        for e in item["evidence"]:
            assert e["note"] in text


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
    assert "p2" in page.text["a3"]
    assert {"#p1", "#p2", "#p3", "#p5"} <= set(page.links)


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


def test_battle_information_and_resource_versions(page, draft):
    info = page.text["battle"]
    for value in (draft["resources"]["maa"], draft["resources"]["gamedata"], "sample.mp4", "BV1xx411c7mD", "示例作者"):
        assert value in info
    assert "0:11.4–1:47.8" in info
    assert "突袭" in info
