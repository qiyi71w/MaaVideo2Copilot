"""朝向选择 UI：部署前在侧视机位下围绕目标格出现的白色菱形。

菱形的四条边是细的纯白直线，两两大致平行。先找出这些线段，按方向分成“/”和“\\”两族，
每族再按位置分成两条边，拟合四条边求出四个顶点，顶点的平均值就是菱形中心。
某个顶点被遮住（例如选定方向后发亮的箭头、“点击取消”按钮）时，靠边的延长线仍能求出它。
"""

from dataclasses import dataclass

import cv2
import numpy as np

# 1280×720 下菱形的大致尺寸，用来排除别的白色线条。原型视频上约 340×280，离镜头远的格子上扁一些，宽高比到过 1.5。
# 离镜头近的格子上菱形更大、也更方，选定方向后箭头伸出菱形，量出来还会再大一些：108962 Mon3tr 放在画面下方的 [8,5]
# 时约 434×386，99560 蓝毒放在 [7,7] 时选定后约 434×432，校准集里最大的约 500×460（宽高比 1.08–1.12）。
# 宽超过 _WIDE 或高超过 _TALL 的大菱形还要形状对得上（见 _large_shape）。校准集上误认成菱形的线条里，竖直线条拟合出的
# 宽高比在 0.9 以下，横向的特效和格子边线在 1.4 以上；真菱形左右对称，上下两个顶点几乎在同一列、左右两个顶点几乎在
# 同一行（校准集里错开最多约宽度的 0.20、高度的 0.09），格子边线拼出来的四边形歪得多。尺寸上限比校准集里最大的
# 真菱形大两成左右，错开的限度比校准集里的真菱形宽出约一半。
_WIDTH_RANGE = (250, 600)
_HEIGHT_RANGE = (200, 550)
_WIDE, _TALL = 480, 420
_LARGE_ASPECT = (0.95, 1.25)
_LARGE_SKEW = (0.3, 0.15)  # 上下两个顶点横向错开占宽度、左右两个顶点纵向错开占高度的上限
_MIN_EDGE_GAP = 80  # 同一族两条边之间至少相隔的像素


@dataclass(frozen=True)
class DirectionUi:
    center: tuple[float, float]
    vertices: tuple[tuple[float, float], ...]  # 四个顶点，像素坐标


def _white(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > 215) & (hsv[..., 1] < 50)).astype(np.uint8) * 255


def _fit(segments: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """用线段上的采样点拟合一条直线，返回 (线上一点, 单位方向)。"""
    points = []
    for x1, y1, x2, y2 in segments:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1)))
        s = np.linspace(0, 1, n)[:, None]
        points.append(np.hstack([x1 + s * (x2 - x1), y1 + s * (y2 - y1)]))
    vx, vy, x0, y0 = cv2.fitLine(np.vstack(points).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    return np.array([x0, y0]), np.array([vx, vy])


def _intersect(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    (p, d), (q, e) = a, b
    m = np.array([d, -e]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    s, _ = np.linalg.solve(m, q - p)
    return p + s * d


def _edges(segments: list[np.ndarray]) -> tuple[tuple[np.ndarray, np.ndarray], ...] | None:
    """把同一族的线段按垂直方向上的位置分成两条边。"""
    if len(segments) < 2:
        return None
    angle = np.median([np.arctan2(s[3] - s[1], s[2] - s[0]) % np.pi for s in segments])
    normal = np.array([-np.sin(angle), np.cos(angle)])
    offsets = np.array([normal @ ((s[:2] + s[2:]) / 2) for s in segments])
    order = np.argsort(offsets)
    gaps = np.diff(offsets[order])
    k = int(np.argmax(gaps))
    if gaps[k] < _MIN_EDGE_GAP:
        return None
    return _fit([segments[i] for i in order[: k + 1]]), _fit([segments[i] for i in order[k + 1 :]])


def find_direction_ui(frame: np.ndarray) -> DirectionUi | None:
    """在 1280×720 的侧视机位画面里找朝向选择 UI；没有时返回 None。"""
    lines = cv2.HoughLinesP(_white(frame), 1, np.pi / 180, threshold=40, minLineLength=60, maxLineGap=6)
    if lines is None:
        return None
    slash, backslash = [], []
    for segment in lines.reshape(-1, 4).astype(float):
        x1, y1, x2, y2 = segment
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        if 25 <= angle <= 60:
            backslash.append(segment)  # 画面坐标 y 向下，这一族是“\”
        elif 120 <= angle <= 155:
            slash.append(segment)
    a, b = _edges(slash), _edges(backslash)
    if a is None or b is None:
        return None
    vertices = [_intersect(p, q) for p in a for q in b]
    if any(v is None for v in vertices):
        return None
    vs = np.array(vertices)
    width, height = np.ptp(vs[:, 0]), np.ptp(vs[:, 1])
    if not (_WIDTH_RANGE[0] <= width <= _WIDTH_RANGE[1] and _HEIGHT_RANGE[0] <= height <= _HEIGHT_RANGE[1]):
        return None
    if (width > _WIDE or height > _TALL) and not _large_shape(vs, width, height):
        return None
    cx, cy = vs.mean(axis=0)
    return DirectionUi((float(cx), float(cy)), tuple((float(x), float(y)) for x, y in vs))


def _large_shape(vs: np.ndarray, width: float, height: float) -> bool:
    """大菱形的形状：宽高比在 _LARGE_ASPECT 里，上下、左右两对顶点的错开不超过 _LARGE_SKEW。"""
    top, bottom = vs[vs[:, 1].argmin()], vs[vs[:, 1].argmax()]
    left, right = vs[vs[:, 0].argmin()], vs[vs[:, 0].argmax()]
    return (
        _LARGE_ASPECT[0] <= width / height <= _LARGE_ASPECT[1]
        and abs(top[0] - bottom[0]) <= _LARGE_SKEW[0] * width
        and abs(left[1] - right[1]) <= _LARGE_SKEW[1] * height
    )
