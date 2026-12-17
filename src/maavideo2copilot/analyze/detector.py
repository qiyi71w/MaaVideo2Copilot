"""干员检测：MAA 的 operators_det.onnx，在常规机位的画面上找场上的干员。"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from maavideo2copilot.analyze.ocr import session_options
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH

_SIZE = 640
_CONFIDENCE = 0.3
_NMS_IOU = 0.5
# 检测框换算成格心区域的偏移（720p）：MAA 的 Rect::move({0, -50, 60, 60})。
_CENTER_OFFSET = (0, -50, 60, 60)
# 按框的中心找最近的格子时，框的中心和格心最多差这么远（720p 像素，约半格）
_NEAREST_REACH = 40.0


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int
    confidence: float

    def center_region(self) -> tuple[int, int, int, int]:
        """干员所在格的格心应当落在的区域 (x, y, 宽, 高)。"""
        dx, dy, w, h = _CENTER_OFFSET
        return self.x + dx, self.y + dy, w, h


class OperatorDetector:
    def __init__(self, model: Path):
        self._session = ort.InferenceSession(str(model), session_options(), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def __call__(self, frame: np.ndarray) -> list[Box]:
        """frame 是 1280×720 的 BGR 内部画面。"""
        x = cv2.cvtColor(cv2.resize(frame, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (x.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        out = self._session.run(None, {self._input: x})[0][0]  # [5, 8400]：cx, cy, w, h, conf
        cx, cy, w, h, conf = out[:, out[4] >= _CONFIDENCE]
        sx, sy = FRAME_WIDTH / _SIZE, FRAME_HEIGHT / _SIZE
        boxes = [
            [int((a - c / 2) * sx), int((b - d / 2) * sy), int(c * sx), int(d * sy)]
            for a, b, c, d in zip(cx, cy, w, h, strict=True)
        ]
        keep = np.array(cv2.dnn.NMSBoxes(boxes, conf.tolist(), _CONFIDENCE, _NMS_IOU)).reshape(-1)
        return [Box(*boxes[i], float(conf[i])) for i in keep]


def nearest_tile(box: Box, centers: dict[tuple[int, int], tuple[float, float]]) -> tuple[int, int] | None:
    """离检测框中心最近、又在 _NEAREST_REACH 以内的格子；没有时为 None。只用来补 occupied_tiles 对不上格子的框。"""
    cx, cy = box.x + box.width / 2, box.y + box.height / 2
    if not centers:
        return None
    dist, tile = min((float(np.hypot(px - cx, py - cy)), t) for t, (px, py) in centers.items())
    return tile if dist <= _NEAREST_REACH else None


def occupied_tiles(boxes: list[Box], centers: dict[tuple[int, int], tuple[float, float]]) -> set[tuple[int, int]]:
    """检测框对应的格子：格心落在检测框的格心区域内，多个时取离区域中心最近的。"""
    result = set()
    for box in boxes:
        rx, ry, rw, rh = box.center_region()
        inside = [
            (np.hypot(px - (rx + rw / 2), py - (ry + rh / 2)), tile)
            for tile, (px, py) in centers.items()
            if rx <= px <= rx + rw and ry <= py <= ry + rh
        ]
        if inside:
            result.add(min(inside)[1])
    return result
