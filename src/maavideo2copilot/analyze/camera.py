"""移动镜头（移镜）：有些关卡打到一定击杀数后整体平移视角，人写作业里对应移动镜头动作 MoveCamera。移镜以后，
格子要按移动后的视角换算（见 deploy.StageGeometry.at）。

- 识别（find_moves）：只看常规机位的扫描帧，比较战场中央（VIEW_REGION）的缩略图（相位相关求整体位移）。每张画面
  都和当前视角的参照帧比，不和上一张画面比：位移不到 _DRIFT 像素就是同一个视角。参照帧只在画面和它几乎重合（位移
  不到 _SAME 像素）、又已经隔了 _REFRESH 秒时才换成当前画面，所以缓慢平移的位移会累计起来，平移速度不到每秒
  _SAME / _REFRESH 像素（约每 90 秒一格）才会被当成同一个视角；参照帧也不会太旧，画面内容的变化（单位、特效、
  地图上的变化）不会让它对不上。和参照帧对不上的画面先记下来：之后又对上了，是暂停、技能特效、单位走动一类的局部
  或暂时的变化；这些画面彼此对得上（都和其中第一张比）、稳定了 _STABLE 秒以上，而且一直没有回到原来的视角，才是
  移镜。新视角在对局开始 _OPENING 秒以内就出现的，是开场的镜头动画，只换参照帧，不算移镜。侧视机位（拖卡、点开场上单位）
  不是常规机位，不参与比较；纹理太少的画面（变黑的转场）也不比较。
- 估计（estimate_shift）：移镜前后的画面还对得上（整体平移了一段距离）时，把移镜前战场上的几条横带在移镜后的画面里
  找出来，按相机模型解出相机在地图平面上平移了多少格。有横带找不到、或者几条横带的位移和相机模型对不上时估不出来。
- 推测（shift_hypotheses）：移镜前后的画面对不上（例如画面先变黑、再显示地图的另一处）时，按移镜后各次部署的朝向
  选择 UI 的位置推出几种可能的平移：朝向选择 UI 的中心落在所选格子的格心上，每次部署、每个能放的格子各对应一种
  平移，各次部署都对得上的平移才留下。
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from maavideo2copilot.analyze.projection import ground_point, screen_point, tile_world
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH

Shift = tuple[float, float]  # 相机在地图平面上的平移（世界坐标 x 向右、y 向上，单位是格）
Tile = tuple[int, int]

# 比较视角用的战场中央 (x0, y0, x1, y1)：避开四周的 HUD，下沿也避开 UP 主常加在画面下方的字幕
VIEW_REGION = (160, 120, 1120, 540)
_SCALE = 4  # 缩略图缩小的倍数
_MIN_TEXTURE = 12.0  # 缩略图灰度的标准差低于它（变黑的转场、淡入淡出），不拿来比较视角
_SAME = 1.0  # 两张缩略图整体位移不到这么多像素（缩略图的像素），算几乎重合
# 和参照帧比时，位移不到 _DRIFT 像素算同一个视角；参照帧至少隔 _REFRESH 秒才换（1 格约 18 个缩略图像素）。评估视频
# 的 56 段对局里，除了真有移镜的一个对局，都没有检出移镜，也没有末尾视角对不上的一段；参照帧换得更慢（10 秒）时，开始有
# 对局被误当成移镜
_DRIFT = 2.0
_REFRESH = 5.0
_OPENING = 6.0  # 对局开始以后这么多秒以内出现的新视角，算开场镜头动画的结果（评估视频里最晚 5 秒）
# 新视角至少稳定这么久（秒）、这么多个扫描帧，才算移镜
_STABLE = 2.0
_STABLE_FRAMES = 5
# 估计平移的横带 (y0, y1)，x 范围是 VIEW_REGION 左右各收进 _BAND_MARGIN；几条横带的深度不同，平移量不同，能解出两个
# 方向的平移
_BANDS = ((140, 260), (260, 380), (380, 500))
_BAND_MARGIN = 150
_MIN_BAND_SCORE = 0.6  # 每条横带在移镜后画面里的匹配度（归一化相关系数）至少这么大
_MAX_RESIDUAL = 4.0  # 相机模型和各横带位移的最大偏差（像素）
_SNAP = 0.25  # 几次部署推出的平移相差在这以内（格），算同一种平移
_VIEW_MARGIN = 1.0  # 移镜后画面中心对着的地面点最多超出地图这么多格


def thumbnail(frame: np.ndarray) -> np.ndarray:
    """比较视角用的缩略图：VIEW_REGION 的灰度图缩小 _SCALE 倍。"""
    x0, y0, x1, y1 = VIEW_REGION
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, ((x1 - x0) // _SCALE, (y1 - y0) // _SCALE), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class ViewFrame:
    """一张常规机位的扫描帧：帧号、视频时间、缩略图（见 thumbnail）。"""

    index: int
    time: float
    thumb: np.ndarray


@dataclass(frozen=True)
class Move:
    """一次移镜：before 是移镜前视角的最后一帧（和参照帧对得上的最后一张），after 是新视角稳定下来的第一帧
    （ViewFrame）。两帧之间（不含）的画面里视角说不准：可能还是移镜前的，也可能已经是移镜后的。returns_to 是新视角
    和之前第几段视角（从 0 开始，0 是开局的视角）相同，都不同时为 None。"""

    before: ViewFrame
    after: ViewFrame
    returns_to: int | None


@dataclass(frozen=True)
class Moves:
    """find_moves 的结果。unsettled 是对局末尾画面和当前视角对不上、又一直没有稳定成新视角时，当前视角的最后一帧：
    这一帧以后判断不了镜头有没有移动；没有这样一段时为 None。"""

    moves: tuple[Move, ...]
    unsettled: ViewFrame | None = None


def _phase(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """b 相对 a 的整体位移 (dx, dy) 和相位相关的响应。"""
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    window = cv2.createHanningWindow(a32.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a32, b32, window)
    return dx, dy, response


def _same(a: np.ndarray, b: np.ndarray, limit: float = _SAME) -> bool:
    """两张缩略图是同一个视角：整体位移不到 limit 像素。画面变化大时响应会很低，但对不上的两张画面，相关峰随机落在
    别处，恰好落在原点附近的机会极小，所以只看位移。"""
    dx, dy, _ = _phase(a, b)
    return math.hypot(dx, dy) < limit


def _textured(thumb: np.ndarray) -> bool:
    return float(thumb.std()) >= _MIN_TEXTURE


def find_moves(frames: Sequence[ViewFrame]) -> Moves:
    """一个对局里的移镜。frames 是对局内常规机位的扫描帧，按时间排列。"""
    frames = [f for f in frames if _textured(f.thumb)]
    if not frames:
        return Moves(())
    views = [frames[0]]  # 各段视角的参照帧
    current = 0
    last = frames[0]  # 和当前参照帧对得上的最后一张画面
    lost = False  # 最近的画面和当前参照帧对不上
    run: list[ViewFrame] = []  # 最近一段彼此对得上（都和第一张比）、又和当前参照帧对不上的画面
    moves = []
    for f in frames[1:]:
        ref = views[current]
        if _same(ref.thumb, f.thumb, _DRIFT):
            last, lost, run = f, False, []
            if f.time - ref.time >= _REFRESH and _same(ref.thumb, f.thumb):
                views[current] = f
            continue
        lost = True
        if run and not _same(run[0].thumb, f.thumb):
            run = []
        run.append(f)
        if len(run) < _STABLE_FRAMES or run[-1].time - run[0].time < _STABLE:
            continue
        if run[0].time - frames[0].time < _OPENING:
            views[current] = run[0]
        else:
            back = next((k for k, v in enumerate(views) if k != current and _same(v.thumb, run[0].thumb, _DRIFT)), None)
            moves.append(Move(last, run[0], back))
            if back is None:
                views.append(run[0])
                current = len(views) - 1
            else:
                views[back] = run[0]
                current = back
        last, lost, run = run[-1], False, []
    return Moves(tuple(moves), last if lost else None)


def _band_offset(before: np.ndarray, after: np.ndarray, y0: int, y1: int) -> tuple[float, float] | None:
    """移镜前画面 before 的一条横带在移镜后画面 after（都是灰度图）里的位移；匹配度不到 _MIN_BAND_SCORE 时为 None。"""
    x0, x1 = VIEW_REGION[0] + _BAND_MARGIN, VIEW_REGION[2] - _BAND_MARGIN
    scores = cv2.matchTemplate(after, before[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, best, _, (px, py) = cv2.minMaxLoc(scores)
    if best < _MIN_BAND_SCORE:
        return None

    def refine(lo: float, mid: float, hi: float) -> float:  # 抛物线插值到亚像素
        curve = lo - 2 * mid + hi
        return 0.0 if curve >= 0 else (lo - hi) / (2 * curve)

    dx = refine(*scores[py, px - 1 : px + 2]) if 0 < px < scores.shape[1] - 1 else 0.0
    dy = refine(*scores[py - 1 : py + 2, px]) if 0 < py < scores.shape[0] - 1 else 0.0
    return px + dx - x0, py + dy - y0


def estimate_shift(
    before: np.ndarray, after: np.ndarray, view: Sequence[Sequence[float]], base: Shift = (0.0, 0.0)
) -> Shift | None:
    """移镜前后两张常规机位画面（原图）之间相机平移后的位置：base 是移镜前的平移，返回移镜后的平移。
    几条横带的位移按相机模型解出平移；有横带找不到、或者解出的平移和各横带的位移对不上时返回 None。"""
    gray_before, gray_after = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, after))
    points, observed = [], []
    for y0, y1 in _BANDS:
        offset = _band_offset(gray_before, gray_after, y0, y1)
        if offset is None:
            return None
        pixel = ((VIEW_REGION[0] + VIEW_REGION[2]) / 2, (y0 + y1) / 2)
        points.append((*ground_point(view, False, FRAME_WIDTH, FRAME_HEIGHT, pixel, 0.0, base), 0.0))
        observed.append((pixel[0] + offset[0], pixel[1] + offset[1]))
    target = np.array(observed)

    def predicted(shift: np.ndarray) -> np.ndarray:
        return np.array([screen_point(view, False, FRAME_WIDTH, FRAME_HEIGHT, p, tuple(shift)) for p in points])

    shift = np.array(base, dtype=np.float64)
    for _ in range(8):  # 高斯-牛顿，两个未知数
        error = (predicted(shift) - target).ravel()
        jac = np.stack(
            [((predicted(shift + step) - target).ravel() - error) / 1e-3 for step in np.eye(2) * 1e-3], axis=1
        )
        shift = shift - np.linalg.lstsq(jac, error, rcond=None)[0]
    residual = np.linalg.norm(predicted(shift) - target, axis=1).max()
    return (float(shift[0]), float(shift[1])) if residual <= _MAX_RESIDUAL else None


@dataclass(frozen=True)
class Placement:
    """移镜后的一次部署：朝向选择 UI 的中心（侧视机位画面上的像素）和这次部署能放的格子。"""

    center: tuple[float, float]
    allowed: frozenset[Tile]


def shift_hypotheses(
    tiles: Sequence[Sequence[dict]], view: Sequence[Sequence[float]], placements: Sequence[Placement]
) -> list[Shift]:
    """移镜后视角估不出来时，按移镜后各次部署的朝向选择 UI 推出可能的平移（见模块说明）。每次部署的每个能放的格子
    都对应一种平移：格子的格心正好落在 UI 中心上。只留下各次部署都对得上（相差不到 _SNAP 格）、画面中心仍对着
    地图的平移，同一种平移取各次部署的平均。没有部署时为空。"""
    rows, cols = len(tiles), len(tiles[0])
    cx, cy = ground_point(view, False, FRAME_WIDTH, FRAME_HEIGHT, (FRAME_WIDTH / 2, FRAME_HEIGHT / 2))
    # 画面中心对着的地面点可以落在的范围：地图（开局视角的中心不在地图里时，放宽到包住它），再放宽 _VIEW_MARGIN
    x_lo = min(-cols / 2, cx) - _VIEW_MARGIN
    x_hi = max(cols / 2, cx) + _VIEW_MARGIN
    y_lo = min(-rows / 2, cy) - _VIEW_MARGIN
    y_hi = max(rows / 2, cy) + _VIEW_MARGIN

    def options(p: Placement) -> list[Shift]:
        result = []
        for col, row in sorted(p.allowed):
            x, y, z = tile_world(tiles, col, row)
            gx, gy = ground_point(view, True, FRAME_WIDTH, FRAME_HEIGHT, p.center, z)
            shift = (x - gx, y - gy)
            if x_lo <= cx + shift[0] <= x_hi and y_lo <= cy + shift[1] <= y_hi:
                result.append(shift)
        return result

    groups: list[list[Shift]] | None = None
    for shifts in sorted((options(p) for p in placements), key=len):
        if groups is None:
            groups = [[s] for s in shifts]
            continue
        kept = []
        for group in groups:
            mean = _mean(group)
            near = min(shifts, key=lambda s: math.dist(s, mean), default=None)
            if near is not None and math.dist(near, mean) <= _SNAP:
                kept.append([*group, near])
        groups = kept
    return [_mean(g) for g in groups or []]


def _mean(shifts: Sequence[Shift]) -> Shift:
    return (sum(s[0] for s in shifts) / len(shifts), sum(s[1] for s in shifts) / len(shifts))
