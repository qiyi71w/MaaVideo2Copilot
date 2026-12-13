"""mv2c analyze 写输出目录的安全性：分析本身用假的实现代替，只看发布结果。"""

import errno
import io
import os
from pathlib import Path

import pytest

from maavideo2copilot import cli
from maavideo2copilot.analyze import BattleChoiceNeeded
from maavideo2copilot.analyze.admission import BattleSummary

IMAGE = "deploy-01-grid.jpg"
NEW_IMAGE = b"new evidence"


class FakeVideo:
    def __init__(self, path):
        pass

    def close(self):
        pass


def fake_analyze(video, staging, source, resources, battle=None, difficulty=None):
    (staging / IMAGE).write_bytes(NEW_IMAGE)
    (staging / "draft.json").write_text('{"format": 1}', "utf-8")
    return {"copilot": {"actions": [{"type": "Deploy"}], "stage_name": "act56side_ex04"}, "pending": []}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Video", FakeVideo)
    monkeypatch.setattr(cli, "analyze", fake_analyze)
    monkeypatch.setattr(cli, "open_resources", lambda: None)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")

    def run(out, *flags):
        code = cli.main(["analyze", str(video), "--out", str(out), *flags])
        return code, capsys.readouterr().out

    return run


def test_writes_draft_and_evidence_into_new_directory(tmp_path, run):
    out = tmp_path / "a" / "out"
    code, stdout = run(out)
    assert code == 0
    assert (out / "draft.json").read_text("utf-8") == '{"format": 1}'
    assert (out / IMAGE).read_bytes() == NEW_IMAGE
    assert "部署动作 1 个" in stdout


def test_force_overwrites_same_name_files_and_keeps_others(tmp_path, run):
    out = tmp_path / "out"
    out.mkdir()
    (out / IMAGE).write_bytes(b"old")
    (out / "notes.txt").write_text("用户的笔记")
    code, _ = run(out, "--force")
    assert code == 0
    assert (out / IMAGE).read_bytes() == NEW_IMAGE
    assert (out / "notes.txt").read_text() == "用户的笔记"


def test_force_replaces_file_symlink_itself_not_its_target(tmp_path, run):
    outside = tmp_path / "outside.json"
    outside.write_text("用户的文件")
    out = tmp_path / "out"
    out.mkdir()
    (out / "draft.json").symlink_to(outside)
    code, _ = run(out, "--force")
    assert code == 0
    assert outside.read_text() == "用户的文件"
    assert not (out / "draft.json").is_symlink()
    assert (out / "draft.json").read_text("utf-8") == '{"format": 1}'


def test_link_planted_after_the_checks_is_replaced_not_followed(tmp_path, run, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / IMAGE).write_bytes(b"user")
    out = tmp_path / "out"
    out.mkdir()
    original = cli._write_new

    def racing(path, data, force):
        if path.name == IMAGE and not path.is_symlink():  # 检查之后、写入之前，有人放了一个指向外部的链接
            path.symlink_to(outside / IMAGE)
        return original(path, data, force)

    monkeypatch.setattr(cli, "_write_new", racing)
    code, _ = run(out, "--force")
    assert code == 0
    assert (outside / IMAGE).read_bytes() == b"user"
    assert (out / IMAGE).read_bytes() == NEW_IMAGE


def test_without_force_a_file_appearing_after_the_checks_is_not_overwritten(tmp_path, run, monkeypatch):
    out = tmp_path / "out"
    original = cli._write_new

    def racing(path, data, force):
        if path.name == IMAGE:
            path.write_bytes(b"user")
        return original(path, data, force)

    monkeypatch.setattr(cli, "_write_new", racing)
    code, stdout = run(out)
    assert code == 1
    assert IMAGE in stdout
    assert (out / IMAGE).read_bytes() == b"user"
    assert not (out / "draft.json").exists()


def test_force_refuses_directory_where_an_output_file_goes(tmp_path, run):
    out = tmp_path / "out"
    (out / "draft.json").mkdir(parents=True)
    (out / "draft.json" / "draft.json").write_text("用户的文件")
    code, stdout = run(out, "--force")
    assert code == 1
    assert "draft.json" in stdout
    assert (out / "draft.json" / "draft.json").read_text() == "用户的文件"
    assert not (out / IMAGE).exists()


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="需要 POSIX 权限且不是 root")
def test_unreadable_output_dir_is_reported_on_stdout(tmp_path, run):
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0)
    try:
        code, stdout = run(out)
    finally:
        out.chmod(0o755)
    assert code == 1
    assert "输出目录" in stdout


def test_temporary_write_failure_is_reported_on_stdout(tmp_path, run, monkeypatch):
    def failing(video, staging, source, resources, battle=None, difficulty=None):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "analyze", failing)
    out = tmp_path / "out"
    code, stdout = run(out)
    assert code == 1
    assert "No space left on device" in stdout
    assert not out.exists()


def no_hard_links(monkeypatch, before=None):
    """像 FAT/exFAT 一样不支持硬链接：os.link 抛 EPERM。before(dst) 在抛出前执行。"""

    def link(src, dst, *args, **kwargs):
        if before:
            before(dst)
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", link)


posix_only = pytest.mark.skipif(os.name == "nt", reason="Windows 上不支持硬链接时改用 rename")


@posix_only
def test_without_hard_links_files_are_still_written(tmp_path, run, monkeypatch):
    no_hard_links(monkeypatch)
    out = tmp_path / "out"
    code, _ = run(out)
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == [IMAGE, "draft.json"]  # 没有留下临时文件
    assert (out / IMAGE).read_bytes() == NEW_IMAGE
    assert (out / "draft.json").read_text("utf-8") == '{"format": 1}'


@posix_only
def test_without_hard_links_a_file_appearing_after_the_checks_is_not_overwritten(tmp_path, run, monkeypatch):
    no_hard_links(monkeypatch, before=lambda dst: Path(dst).write_bytes(b"user") if Path(dst).name == IMAGE else None)
    out = tmp_path / "out"
    code, stdout = run(out)
    assert code == 1
    assert IMAGE in stdout
    assert (out / IMAGE).read_bytes() == b"user"
    assert not (out / "draft.json").exists()


@posix_only
def test_without_hard_links_a_failed_write_names_the_partial_file_for_the_user_to_delete(tmp_path, run, monkeypatch):
    no_hard_links(monkeypatch)
    out = tmp_path / "out"

    class Failing(io.FileIO):
        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cli, "open", lambda fd, mode: Failing(fd, "w"), raising=False)
    code, stdout = run(out)
    assert code == 1
    assert "No space left on device" in stdout
    assert f"{out / IMAGE} 只写了一部分，请删掉它" in stdout
    assert [p.name for p in out.iterdir()] == [IMAGE]  # 临时文件都清理掉了，写了一半的文件留给用户处理


def test_multiple_battles_without_choice_list_them_with_exit_4_and_write_nothing(tmp_path, run, monkeypatch):
    def several(video, staging, source, resources, battle=None, difficulty=None):
        (staging / IMAGE).write_bytes(NEW_IMAGE)  # 判定之前已经写出的证据图也不能发布
        summaries = [BattleSummary(1, 12.4, 108.0, None), BattleSummary(2, 130.2, 226.0, "有跳剪：……")]
        raise BattleChoiceNeeded(summaries, battle)

    monkeypatch.setattr(cli, "analyze", several)
    out = tmp_path / "out"
    code, stdout = run(out)
    assert code == 4
    assert "0:12.4–1:48.0  受支持" in stdout
    assert "2:10.2–3:46.0  不受支持，有跳剪" in stdout
    assert "--battle" in stdout
    assert not out.exists()


@pytest.mark.parametrize("number", ["0", "-1", "第二个"])
def test_battle_number_must_be_positive(tmp_path, run, capsys, number):
    with pytest.raises(SystemExit) as e:
        run(tmp_path / "out", "--battle", number)
    assert e.value.code == 2
    assert "对局编号" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("name", "value"), [(None, None), ("普通", 1), ("突袭", 2), ("兼容", 3)])
def test_difficulty_option_overrides_the_screen(tmp_path, run, monkeypatch, name, value):
    chosen = []

    def analyze(video, staging, source, resources, battle=None, difficulty=None):
        chosen.append(difficulty)
        return fake_analyze(video, staging, source, resources)

    monkeypatch.setattr(cli, "analyze", analyze)
    code, _ = run(tmp_path / "out", *(("--difficulty", name) if name else ()))
    assert (code, chosen) == (0, [value])


@pytest.mark.parametrize("name", ["困难", "2", "raid", ""])
def test_unknown_difficulty_is_a_usage_error(tmp_path, run, capsys, name):
    with pytest.raises(SystemExit) as e:
        run(tmp_path / "out", "--difficulty", name)
    assert e.value.code == 2
    assert "难度只能是 普通、突袭、兼容 之一" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
