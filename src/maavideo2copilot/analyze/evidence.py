"""证据图：在画面上叠加格子网格、所选格子、检测框和读数区域，写成图片。"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from maavideo2copilot.analyze.detector import Box
from maavideo2copilot.analyze.direction_ui import DirectionUi

EVIDENCE_DIR = "evidence"

# BGR。不可部署灰色，近战位绿色，远程位橙色，其他品红。
_BUILDABLE_COLORS = {0: (140, 140, 140), 1: (60, 200, 60), 2: (0, 150, 255)}
_OTHER_COLOR = (255, 0, 255)
_SELECTED = (0, 255, 255)
_CANDIDATE = (255, 255, 0)
_BOX = (0, 0, 255)


def draw_grid(
    frame: np.ndarray,
    centers: dict[tuple[int, int], tuple[float, float]],
    tiles: list[list[dict[str, Any]]],
    selected: tuple[int, int] | None,
    candidates: Iterable[tuple[int, int]] = (),
    boxes: Iterable[Box] = (),
    ui: DirectionUi | None = None,
) -> np.ndarray:
    """叠加格心网格（按格子类型着色，标出 列,行），突出所选格子，并画出候选格、检测框和朝向选择 UI。"""
    img = frame.copy()
    for (col, row), (x, y) in centers.items():
        color = _BUILDABLE_COLORS.get(tiles[row][col].get("buildableType"), _OTHER_COLOR)
        p = (round(x), round(y))
        cv2.circle(img, p, 4, (0, 0, 0), -1)
        cv2.circle(img, p, 3, color, -1)
        _label(img, f"{col},{row}", (p[0] - 12, p[1] - 7), color, 0.4, 1)
    for box in boxes:
        cv2.rectangle(img, (box.x, box.y), (box.x + box.width, box.y + box.height), _BOX, 2)
        rx, ry, rw, rh = box.center_region()
        cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), _BOX, 1)
    if ui is not None:
        pts = np.array(_ordered(ui.vertices), dtype=np.int32)
        cv2.polylines(img, [pts], True, _CANDIDATE, 1, cv2.LINE_AA)
        c = (round(ui.center[0]), round(ui.center[1]))
        cv2.drawMarker(img, c, _CANDIDATE, cv2.MARKER_CROSS, 22, 2)
    for tile in candidates:
        if tile != selected and tile in centers:
            x, y = centers[tile]
            cv2.circle(img, (round(x), round(y)), 16, _CANDIDATE, 2, cv2.LINE_AA)
    if selected is not None and selected in centers:
        x, y = centers[selected]
        p = (round(x), round(y))
        cv2.circle(img, p, 22, _SELECTED, 3, cv2.LINE_AA)
        _label(img, f"[{selected[0]},{selected[1]}]", (p[0] + 25, p[1] + 7), _SELECTED, 0.7, 2)
    return img


def _label(
    img: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int], scale: float, thick: int
) -> None:
    """带黑色描边的文字，在亮色地块上也看得清。"""
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _ordered(vertices: tuple[tuple[float, float], ...]) -> list[tuple[float, float]]:
    cx = sum(v[0] for v in vertices) / len(vertices)
    cy = sum(v[1] for v in vertices) / len(vertices)
    return sorted(vertices, key=lambda v: np.arctan2(v[1] - cy, v[0] - cx))


def mark_region(frame: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    """框出画面上读数所在的区域 (x0, y0, x1, y1)。"""
    img = frame.copy()
    x0, y0, x1, y1 = region
    cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), _SELECTED, 2)
    return img


def save(out_dir: Path, name: str, image: np.ndarray) -> str:
    """写到 out_dir/evidence/name，返回相对 out_dir 的路径。用 imencode 写，路径可以含非 ASCII 字符。"""
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError(f"证据图编码失败：{name}")
    path = out_dir / EVIDENCE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())
    return f"{EVIDENCE_DIR}/{name}"
