"""视频输入：裁掉四周的纯黑边，检查画幅，统一缩放到 1280×720 的内部画面。"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FRAME_WIDTH, FRAME_HEIGHT = 1280, 720

# 像素三个通道都不超过它就算纯黑；留出压缩噪声的余量。
BLACK_LEVEL = 24
# 一行（列）里超过这个比例的像素不是纯黑，就算有效画面。
_CONTENT_FRACTION = 0.01
# 有效画面的宽高比与 16:9 相差不超过这个比例时视为 16:9。
ASPECT_TOLERANCE = 0.02
_SAMPLES = 24


class UnsupportedVideo(Exception):
    """视频不受支持；消息是给用户看的原因。"""


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int


def content_rect(frames: Iterable[np.ndarray]) -> Rect | None:
    """多帧画面合起来，去掉四周在每一帧里都是纯黑的行和列。所有帧都是纯黑时返回 None。"""
    rows = cols = None
    for frame in frames:
        lit = frame.max(axis=2) > BLACK_LEVEL
        r = lit.mean(axis=1) > _CONTENT_FRACTION
        c = lit.mean(axis=0) > _CONTENT_FRACTION
        rows = r if rows is None else rows | r
        cols = c if cols is None else cols | c
    if rows is None or not rows.any() or not cols.any():
        return None
    top, bottom = np.flatnonzero(rows)[[0, -1]]
    left, right = np.flatnonzero(cols)[[0, -1]]
    return Rect(int(left), int(top), int(right - left + 1), int(bottom - top + 1))


def aspect_problem(rect: Rect) -> str | None:
    """有效画面不是 16:9 时返回原因。"""
    ratio = rect.width / rect.height
    if abs(ratio / (16 / 9) - 1) <= ASPECT_TOLERANCE:
        return None
    return f"裁掉黑边后的有效画面是 {rect.width}×{rect.height}（宽高比 {ratio:.3f}），不是 16:9（1.778）"


class Video:
    """一个通关视频文件。读出的画面都已裁边并缩放到 1280×720。"""

    def __init__(self, path: Path):
        self.path = path
        self._cap = cv2.VideoCapture(str(path))
        try:
            self.rect = self._check()
        except UnsupportedVideo:
            self._cap.release()
            raise

    def _check(self) -> Rect:
        if not self._cap.isOpened():
            raise UnsupportedVideo(f"无法解码视频文件：{self.path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.fps or self.fps <= 0 or self.frame_count <= 0:
            raise UnsupportedVideo(f"读不出视频的帧率或帧数：{self.path}")
        samples = [f for f in (self._raw(i * self.frame_count // _SAMPLES) for i in range(_SAMPLES)) if f is not None]
        rect = content_rect(samples)
        if rect is None:
            raise UnsupportedVideo("视频里没有读到非纯黑的画面")
        problem = aspect_problem(rect)
        if problem is not None:
            raise UnsupportedVideo(problem)
        return rect

    def _raw(self, index: int) -> np.ndarray | None:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self._cap.read()
        return frame if ok else None

    def _normalize(self, frame: np.ndarray) -> np.ndarray:
        r = self.rect
        frame = frame[r.y : r.y + r.height, r.x : r.x + r.width]
        return cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

    def time(self, index: int) -> float:
        """帧号对应的视频时间（秒）。"""
        return round(index / self.fps, 3)

    def scan(self, step: int) -> Iterator[tuple[int, np.ndarray]]:
        """从头按顺序每隔 step 帧取一帧。"""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        index = 0
        while True:
            if index % step:
                if not self._cap.grab():
                    return
            else:
                ok, frame = self._cap.read()
                if not ok:
                    return
                yield index, self._normalize(frame)
            index += 1

    def frames(self, start: int, stop: int) -> Iterator[tuple[int, np.ndarray]]:
        """逐帧读取 [start, stop) 内的画面。"""
        start = max(0, start)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for index in range(start, min(stop, self.frame_count)):
            ok, frame = self._cap.read()
            if not ok:
                return
            yield index, self._normalize(frame)

    def frame(self, index: int) -> np.ndarray:
        for _, frame in self.frames(index, index + 1):
            return frame
        raise UnsupportedVideo(f"读不出视频的第 {index} 帧")

    def close(self) -> None:
        self._cap.release()
