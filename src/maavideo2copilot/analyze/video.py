"""视频输入：裁掉四周的纯黑边，检查画幅，统一缩放到 1280×720 的内部画面；扫描时逐帧比较相邻两帧的整体差异。"""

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
_CHANGE_SIZE = (320, 180)  # 比较相邻帧时先缩到这么大的灰度图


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


def change_thumbnail(frame: np.ndarray) -> np.ndarray:
    """比较整体差异用的小灰度图。"""
    small = cv2.resize(frame, _CHANGE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)


def frame_change(a: np.ndarray, b: np.ndarray) -> float:
    """两张小灰度图的整体差异：逐像素灰度差（0–255）的平均值。"""
    return float(np.abs(a - b).mean())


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

    def scan(self, step: int) -> Iterator[tuple[int, np.ndarray, float]]:
        """从头按顺序每隔 step 帧取一帧，同时给出整体差异分数：从上一个取出的帧到这一帧之间，
        相邻两帧整体差异的最大值（第一帧为 0）。跳剪可能落在任意两帧之间，所以逐帧解码比较。"""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        r = self.rect
        index = 0
        previous = None
        change = 0.0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                return
            thumbnail = change_thumbnail(frame[r.y : r.y + r.height, r.x : r.x + r.width])
            if previous is not None:
                change = max(change, frame_change(previous, thumbnail))
            previous = thumbnail
            if index % step == 0:
                yield index, self._normalize(frame), round(change, 3)
                change = 0.0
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

    def pick(self, indices: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """按帧号从小到大读取给定的几帧。从第一帧起顺序解码，中间不要的帧只解码、不裁边缩放。"""
        wanted = sorted({i for i in indices if 0 <= i < self.frame_count})
        if not wanted:
            return
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
        index = wanted[0]
        for target in wanted:
            while index < target:
                if not self._cap.grab():
                    return
                index += 1
            ok, frame = self._cap.read()
            if not ok:
                return
            index += 1
            yield target, self._normalize(frame)

    def frame(self, index: int) -> np.ndarray:
        for _, frame in self.frames(index, index + 1):
            return frame
        raise UnsupportedVideo(f"读不出视频的第 {index} 帧")

    def close(self) -> None:
        self._cap.release()
