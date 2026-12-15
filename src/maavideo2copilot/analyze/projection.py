"""格子投影：把关卡地图的格子投影到画面上。

相机模型移植自 Arknights-Tile-Pos（yuanyan3060/Arknights-Tile-Pos，MIT）的 TileCalc2：
- 世界坐标 = (x - (w-1)/2, (h-1)/2 - y, heightType × -0.4)，x 是列，y 是行，行号自上而下；
- ratio = 画面高/宽，t = (ratio - 9/16) / (3/4 - 9/16)，比 16:9 更宽时 t = 0；
- 相机位置 = view[机位] + (0, -1.4t, -2.8t)，view[0] 是常规机位，view[1] 是侧视机位；
- 俯仰 30°，侧视机位另有 10° 偏航；纵向半视场角 20°，near 0.3，far 1000。
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

_FROM_RATIO = 9 / 16
_TO_RATIO = 3 / 4
_TAN_FOV = math.tan(math.radians(20))
_NEAR, _FAR = 0.3, 1000.0


def camera_matrix(
    view: Sequence[Sequence[float]], side: bool, width: int, height: int, shift: Sequence[float] = (0.0, 0.0)
) -> np.ndarray:
    """世界坐标到裁剪空间的 4×4 矩阵。shift 是移镜后相机在地图平面上的平移（世界坐标的 x、y，单位是格）。"""
    ratio = height / width
    t = 0.0 if ratio < _FROM_RATIO - 1e-5 else (ratio - _FROM_RATIO) / (_TO_RATIO - _FROM_RATIO)
    x, y, z = view[1 if side else 0]
    x += shift[0]
    y += shift[1] - 1.4 * t
    z -= 2.8 * t
    translate = np.array([[1, 0, 0, -x], [0, 1, 0, -y], [0, 0, 1, -z], [0, 0, 0, 1]], dtype=np.float64)
    cos_p, sin_p = math.cos(math.radians(30)), math.sin(math.radians(30))
    pitch = np.array([[1, 0, 0, 0], [0, cos_p, -sin_p, 0], [0, -sin_p, -cos_p, 0], [0, 0, 0, 1]])
    proj = np.array(
        [
            [ratio / _TAN_FOV, 0, 0, 0],
            [0, 1 / _TAN_FOV, 0, 0],
            [0, 0, -(_FAR + _NEAR) / (_FAR - _NEAR), -(_FAR * _NEAR * 2) / (_FAR - _NEAR)],
            [0, 0, -1, 0],
        ]
    )
    if side:
        cos_y, sin_y = math.cos(math.radians(10)), math.sin(math.radians(10))
        yaw = np.array([[cos_y, 0, sin_y, 0], [0, 1, 0, 0], [-sin_y, 0, cos_y, 0], [0, 0, 0, 1]])
        return proj @ pitch @ yaw @ translate
    return proj @ pitch @ translate


def tile_world(tiles: Sequence[Sequence[dict[str, Any]]], col: int, row: int) -> tuple[float, float, float]:
    """格子 (列, 行) 格心的世界坐标。"""
    rows, cols = len(tiles), len(tiles[0])
    return col - (cols - 1) / 2, (rows - 1) / 2 - row, tiles[row][col]["heightType"] * -0.4


def tile_centers(
    tiles: Sequence[Sequence[dict[str, Any]]],
    view: Sequence[Sequence[float]],
    side: bool,
    width: int,
    height: int,
    shift: Sequence[float] = (0.0, 0.0),
) -> dict[tuple[int, int], tuple[float, float]]:
    """每个格子 (列, 行) 的格心在画面上的像素坐标。tiles[行][列] 需要 heightType 字段；shift 见 camera_matrix。"""
    m = camera_matrix(view, side, width, height, shift)
    return {
        (col, row): _screen(m, tile_world(tiles, col, row), width, height)
        for row, line in enumerate(tiles)
        for col in range(len(line))
    }


def screen_point(
    view: Sequence[Sequence[float]],
    side: bool,
    width: int,
    height: int,
    world: Sequence[float],
    shift: Sequence[float] = (0.0, 0.0),
) -> tuple[float, float]:
    """世界坐标 (x, y, z) 的一点在画面上的像素坐标。"""
    return _screen(camera_matrix(view, side, width, height, shift), world, width, height)


def _screen(m: np.ndarray, world: Sequence[float], width: int, height: int) -> tuple[float, float]:
    x, y, _, w = m @ np.array([*world, 1.0])
    return float((1 + x / w) / 2 * width), float((1 - (1 + y / w) / 2) * height)


def ground_point(
    view: Sequence[Sequence[float]],
    side: bool,
    width: int,
    height: int,
    pixel: tuple[float, float],
    z: float = 0.0,
    shift: Sequence[float] = (0.0, 0.0),
) -> tuple[float, float]:
    """画面上的一点在高度 z 的平面上对应的世界坐标 (x, y)，即 tile_centers 的逆运算。"""
    m = camera_matrix(view, side, width, height, shift)
    xn, yn = 2 * pixel[0] / width - 1, 1 - 2 * pixel[1] / height
    a = np.array([m[0] - xn * m[3], m[1] - yn * m[3]])
    x, y = np.linalg.solve(a[:, :2], -(a[:, 2] * z + a[:, 3]))
    return float(x), float(y)
