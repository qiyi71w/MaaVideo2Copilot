"""漏认部署的检查：用合成的“剩余可放置角色”读数和部署事件测试配对和拒收（analyze/missed.py），并用合成画面跑完整的
analyze，看拒收、待确认项和证据图。"""

from dataclasses import replace

import pytest
from test_draft_compiler import deploy
from test_summon_flow import AnalyzedReader, AnalyzedVideo, deploy_event, fake_models

from maavideo2copilot import cli
from maavideo2copilot.analyze import pipeline
from maavideo2copilot.analyze.deploy import DeployFinder
from maavideo2copilot.analyze.missed import check_deploys
from maavideo2copilot.analyze.screen import Card
from maavideo2copilot.observation import Candidate, Flag, Source, UnitKind
from maavideo2copilot.resources import open_resources


def reads(*segments, step=0.2):
    """扫描读数：segments 是（到哪一秒为止, 读数），从 10 秒开始，每 step 秒一帧。"""
    result, k = [], 0
    for until, value in segments:
        while (t := round(10.0 + k * step, 3)) < until:
            result.append((t, value))
            k += 1
    return result


# 20、30、40、50 秒各有一个单位上场
FOUR = reads((20.0, 8), (30.0, 7), (40.0, 6), (50.0, 5), (60.0, 4))


def gaps(check):
    return [(d.before, d.after, count) for d, count in check.gaps]


@pytest.mark.parametrize(
    ("times", "matched", "missing", "rejected"),
    [
        ((20.0, 30.0, 40.0, 50.0), 4, [], False),
        ((20.0, 30.0, 50.0), 3, [(6, 5, 1)], False),
        ((20.0, 50.0), 2, [(7, 6, 1), (6, 5, 1)], True),
        ((), 0, [(8, 7, 1), (7, 6, 1), (6, 5, 1), (5, 4, 1)], True),
    ],
    ids=["none-missed", "fewer-missed-than-found", "as-many-missed-as-found", "nothing-found"],
)
def test_battle_is_rejected_only_when_as_many_deploys_are_missed_as_found(times, matched, missing, rejected):
    check = check_deploys(FOUR, [deploy(t, "塔露拉") for t in times])
    assert (check.matched, gaps(check)) == (matched, missing)
    assert (check.problem is not None) == rejected
    if rejected:
        assert f"漏认了 {len(missing)} 次部署" in check.problem
        assert "代理指挥回放" in check.problem and "拖卡过程被剪掉" in check.problem


@pytest.mark.parametrize("misread", [1, 2], ids=["one-frame", "two-scanned-frames"])
def test_brief_misread_is_not_a_decrease(misread):
    # 误读占一两张扫描帧（不到 0.5 秒），之后又读回 8；在哪一帧开始误读都一样
    for start in range(10, 15):
        values = reads((20.0, 8))
        values[start : start + misread] = [(t, 3) for t, _ in values[start : start + misread]]
        assert check_deploys(values, []).missed == 0


def test_brief_misread_at_the_very_end_is_not_a_decrease_but_a_lasting_one_is():
    # 对局长短不同，最后一帧离上一次取值的远近也不同
    for frames in range(20, 26):
        steady = [(round(10.0 + 0.2 * k, 3), 8) for k in range(frames)]
        end = steady[-1][0]
        tail = [(round(end + 0.2 * k, 3), 7) for k in range(1, 6)]
        assert check_deploys(steady + tail[:2], []).missed == 0, frames
        assert check_deploys(steady + tail, []).missed == 1, frames


def test_unreadable_stretch_is_bridged_by_the_readings_around_it():
    values = reads((20.0, 8), (26.0, None), (40.0, 7))
    assert gaps(check_deploys(values, [])) == [(8, 7, 1)]
    assert check_deploys(values, [deploy(23.0, "塔露拉")]).missed == 0
    # 前后读数相同：中间没有减少
    assert check_deploys(reads((20.0, 8), (26.0, None), (40.0, 8)), []).missed == 0


def test_units_leaving_are_not_decreases_and_do_not_hide_a_later_one():
    values = reads((20.0, 7), (30.0, 8), (40.0, 7))
    assert gaps(check_deploys(values, [])) == [(8, 7, 1)]


def test_drop_by_two_is_one_gap_that_counts_what_is_still_missing():
    values = reads((20.0, 8), (40.0, 6))
    assert gaps(check_deploys(values, [])) == [(8, 6, 2)]
    check = check_deploys(values, [deploy(20.0, "塔露拉")])
    assert (check.matched, gaps(check)) == (1, [(8, 6, 1)])


def test_one_deploy_explains_only_one_decrease_and_only_nearby():
    # 两次减少相隔 1 秒，一次部署只抵掉前一次
    close = reads((20.0, 8), (21.0, 7), (30.0, 6))
    assert gaps(check_deploys(close, [deploy(20.0, "塔露拉")])) == [(7, 6, 1)]
    # 读数停在 8 的最后一刻约 19.8 秒，第一次读到 7 约 20.2 秒
    values = reads((20.0, 8), (40.0, 7))
    for t, missed in ((16.5, 1), (18.0, 0), (20.6, 0), (21.6, 1)):
        assert check_deploys(values, [deploy(t, "塔露拉")]).missed == missed, t


@pytest.mark.parametrize("a", [2.4, 10.4, 33.2, 40.0, 64.4, 101.2])
def test_deploy_exactly_on_the_edge_of_the_window_explains_the_decrease(a):
    # 最后一次读到 8 在 a 秒，第一次读到 7 在 a + 0.4 秒；窗口是 a − 2.5 到 a + 1.2 秒，两端都算
    values = [(round(a + 0.4 * k, 3), 8 if k <= 0 else 7) for k in range(-3, 4)]
    for offset, missed in ((-2.501, 1), (-2.5, 0), (1.2, 0), (1.201, 1)):
        assert check_deploys(values, [deploy(round(a + offset, 3), "塔露拉")]).missed == missed, offset


UNSURE = (Candidate(UnitKind.DEVICE, 0.6), Candidate(UnitKind.OPERATOR, 0.4))


@pytest.mark.parametrize(
    ("event", "missed"),
    [
        (deploy(20.0, "塔露拉", flags={Flag.UNCONFIRMED}), 0),
        (deploy_event("Mon3tr", (2, 0), UnitKind.SUMMON), 0),
        (replace(deploy_event("障碍物", (2, 0)), kind=UNSURE), 0),
        (deploy_event("障碍物", (2, 0), UnitKind.DEVICE, direction=None), 1),
    ],
    ids=["unconfirmed", "summon", "unsure-kind", "device"],
)
def test_a_device_never_stands_in_for_a_missed_operator(event, missed):
    assert check_deploys(reads((20.0, 8), (40.0, 7)), [event]).missed == missed


# ---- 完整的 analyze 路径（合成画面见 test_summon_flow）：第 20–119 帧是战斗，10 帧/秒，第 66 帧放下障碍物 ----


@pytest.fixture
def res(fake):
    return open_resources(*fake.publish_both("v1"))


class Video(AnalyzedVideo):
    def close(self):
        pass


class CountingReader(AnalyzedReader):
    """drops 里的每一帧起，“剩余可放置角色”少 1。"""

    def __init__(self, *drops):
        super().__init__(Card("drone", 5, 2, False))
        self.drops = drops

    def read(self, img, want_title=False):
        reading = super().read(img, want_title)
        left = 8 - sum(self.index(img) >= d for d in self.drops)
        return replace(reading, remaining=left) if reading.kills is not None else reading


@pytest.mark.parametrize("missed", [True, False])
def test_missed_deploys_exit_with_unsupported_and_publish_nothing(res, tmp_path, monkeypatch, capsys, missed):
    # 障碍物放下的同时有一名干员上场，工具只认出了障碍物
    fake_models(res, monkeypatch, CountingReader(66) if missed else CountingReader())
    monkeypatch.setattr(cli, "Video", lambda path: Video())
    monkeypatch.setattr(cli, "open_resources", lambda: res)
    clip, out = tmp_path / "clip.mp4", tmp_path / "out"
    clip.write_bytes(b"video")
    code = cli.main(["analyze", str(clip), "--out", str(out)])
    stdout = capsys.readouterr().out
    if missed:
        assert code == 3 and not out.exists()
        assert "漏认了 1 次部署" in stdout and "没有写出草稿" in stdout
    else:
        assert code == 0 and (out / "draft.json").is_file()


def test_few_missed_deploys_become_a_review_item_with_the_frames_around_the_decrease(res, tmp_path, monkeypatch):
    found = [deploy_event("凯尔希", (2, 0), t=3.0), deploy_event("能天使", (2, 1), t=9.0)]
    monkeypatch.setattr(DeployFinder, "find", lambda self, samples: list(found))
    fake_models(res, monkeypatch, CountingReader(30, 60, 90))
    draft = pipeline.analyze(Video(), tmp_path, Source("clip.mp4"), res)
    assert [a.get("name") for a in draft["copilot"]["actions"]] == ["凯尔希", "能天使", None]
    (item,) = [p for p in draft["pending"] if p["kind"] == "review"]
    assert (item["pointer"], item["missed_deploys"]) == ("/actions/1", 1)
    before, after = item["evidence"]
    assert before["video_time"] < 6.0 <= after["video_time"] < 6.5
    assert "7" in before["note"] and "6" in after["note"]
    assert all((tmp_path / e["image"]).is_file() for e in item["evidence"])
