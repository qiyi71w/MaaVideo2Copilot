"""mv2c analyze 写输出目录的安全性：分析本身用假的实现代替，只看发布结果。"""

import os

import pytest

from maavideo2copilot import cli

NEW_IMAGE = b"new evidence"


class FakeVideo:
    def __init__(self, path):
        pass

    def close(self):
        pass


def fake_analyze(video, staging, source, resources):
    (staging / "evidence").mkdir()
    (staging / "evidence" / "deploy-01-grid.jpg").write_bytes(NEW_IMAGE)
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
    assert (out / "evidence" / "deploy-01-grid.jpg").read_bytes() == NEW_IMAGE
    assert "部署动作 1 个" in stdout


def test_force_overwrites_same_name_files_and_keeps_others(tmp_path, run):
    out = tmp_path / "out"
    (out / "evidence").mkdir(parents=True)
    (out / "evidence" / "deploy-01-grid.jpg").write_bytes(b"old")
    (out / "notes.txt").write_text("用户的笔记")
    code, _ = run(out, "--force")
    assert code == 0
    assert (out / "evidence" / "deploy-01-grid.jpg").read_bytes() == NEW_IMAGE
    assert (out / "notes.txt").read_text() == "用户的笔记"


def test_force_does_not_follow_directory_symlink_out_of_output(tmp_path, run):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "deploy-01-grid.jpg").write_bytes(b"user")
    out = tmp_path / "out"
    out.mkdir()
    (out / "evidence").symlink_to(outside, target_is_directory=True)
    code, stdout = run(out, "--force")
    assert code == 1
    assert "符号链接" in stdout
    assert (outside / "deploy-01-grid.jpg").read_bytes() == b"user"
    assert not (out / "draft.json").exists()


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


def test_force_refuses_directory_where_draft_file_goes(tmp_path, run):
    out = tmp_path / "out"
    (out / "draft.json").mkdir(parents=True)
    (out / "draft.json" / "draft.json").write_text("用户的文件")
    code, stdout = run(out, "--force")
    assert code == 1
    assert "draft.json" in stdout
    assert (out / "draft.json" / "draft.json").read_text() == "用户的文件"
    assert not (out / "evidence").exists()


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
    def failing(video, staging, source, resources):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "analyze", failing)
    out = tmp_path / "out"
    code, stdout = run(out)
    assert code == 1
    assert "No space left on device" in stdout
    assert not out.exists()
