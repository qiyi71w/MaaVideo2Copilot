import cv2
import numpy as np
import pytest

from maavideo2copilot.analyze.video import Rect, Video, aspect_problem, content_rect
from maavideo2copilot.cli import main


def content(width: int, height: int, low: int = 40, high: int = 255) -> np.ndarray:
    """固定种子的随机画面：同样的参数每次得到同样的画面，和测试的运行顺序无关。"""
    return np.random.default_rng(width * 10007 + height).integers(low, high, (height, width, 3), dtype=np.uint8)


def framed(inner: np.ndarray, left: int, top: int, right: int, bottom: int, noise: int = 0) -> np.ndarray:
    """inner 四周加黑边；noise 是黑边里压缩噪声的最大值。"""
    h, w = inner.shape[:2]
    rng = np.random.default_rng(noise)
    frame = rng.integers(0, noise + 1, (top + h + bottom, left + w + right, 3), dtype=np.uint8)
    frame[top : top + h, left : left + w] = inner
    return frame


def test_black_border_is_cropped_and_16_9_content_passes():
    frames = [framed(content(320, 180), 24, 30, 24, 30, noise=20) for _ in range(3)]
    rect = content_rect(frames)
    assert rect == Rect(24, 30, 320, 180)
    assert aspect_problem(rect) is None


def test_dark_frames_do_not_shrink_the_content_area():
    # 转场这类暗场景只有中间有字；合起来看时，亮的战斗画面决定有效画面的范围。
    dark = framed(np.zeros((180, 320, 3), np.uint8), 24, 30, 24, 30)
    dark[100:120, 150:200] = 255
    rect = content_rect([dark, framed(content(320, 180), 24, 30, 24, 30)])
    assert rect == Rect(24, 30, 320, 180)


def test_all_black_video_has_no_content():
    assert content_rect([np.zeros((180, 320, 3), np.uint8)] * 2) is None


@pytest.mark.parametrize(
    "inner, borders",
    [
        ((240, 180), (0, 0, 0, 0)),  # 裁成 4:3，没有黑边
        ((240, 180), (40, 0, 40, 0)),  # 4:3 画面左右加黑边，凑成 16:9 的文件
        ((400, 180), (0, 0, 0, 0)),  # 手机宽屏
    ],
)
def test_non_16_9_content_is_reported(inner, borders):
    rect = content_rect([framed(content(*inner), *borders)])
    problem = aspect_problem(rect)
    assert problem is not None
    assert "16:9" in problem


def test_small_aspect_error_is_tolerated():
    assert aspect_problem(Rect(0, 0, 1920, 1088)) is None


def write_video(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for f in frames:
        writer.write(f)
    writer.release()


def test_analyze_rejects_4_3_video_with_exit_3_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MV2C_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MV2C_GITHUB_API", "https://127.0.0.1:9/unreachable")
    video = tmp_path / "clip.mp4"
    write_video(video, [content(320, 240) for _ in range(30)])
    out = tmp_path / "out"

    assert main(["analyze", str(video), "--out", str(out)]) == 3

    stdout = capsys.readouterr().out
    assert "16:9" in stdout
    assert not out.exists()
    assert not (tmp_path / "cache").exists()


def test_analyze_refuses_non_empty_output_dir(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("用户的文件")
    video = tmp_path / "clip.mp4"
    write_video(video, [content(320, 180) for _ in range(5)])

    assert main(["analyze", str(video), "--out", str(out)]) == 1

    assert "--force" in capsys.readouterr().out
    assert [p.name for p in out.iterdir()] == ["keep.txt"]
    assert (out / "keep.txt").read_text() == "用户的文件"


def test_scan_reports_a_change_that_falls_between_two_scanned_frames(tmp_path):
    # 每 3 帧取一帧（0、3、6、9）。只有第 4 帧不一样，取到的第 3、6 帧一模一样：只比较取到的帧会看不出变化，
    # 逐帧比较才能把它算在第 6 帧上。
    a, b = np.full((180, 320, 3), 60, np.uint8), np.full((180, 320, 3), 180, np.uint8)
    path = tmp_path / "flash.mp4"
    write_video(path, [a] * 4 + [b] + [a] * 7)
    video = Video(path)
    try:
        changes = [change for _, _, change in video.scan(3)]
    finally:
        video.close()
    assert changes[0] == 0
    assert changes[2] > 50
    assert max(changes[1], changes[3]) < 10
