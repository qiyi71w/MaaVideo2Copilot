"""朝向：看朝向选择 UI 上方向选定以后的变化。

两种信号都和参考帧做差。参考帧是菱形刚出现、还没选方向的那一帧（朝向选择 UI 最后一段出现的第一帧）。

- 主判据是菱形箭头：方向选定后，菱形在那个方向的角上出现发亮的箭头。以格心为圆心，在环形区域里分出
  上、右、下、左四个扇区，统计各扇区新增的亮白像素。某个扇区新增得足够多，这一帧才算已经选定方向；
  只用这些帧，各帧的扇区占比取平均（多数表决），占比最高的就是箭头的方向。
- 交叉验证用攻击范围高亮：干员已知时，把攻击范围按四个方向旋转，投影到侧视机位，统计范围格上新增的
  橙色斜纹。精英化不确定时，可能的各阶段都试，每个方向取得分最高的范围。

拖卡阶段、菱形出现之前，画面上已经有一个默认朝向的范围预览；那时还没有箭头，这些帧不会被当作选定帧。

结论写成朝向的候选，由草稿编译器按把握程度决定是否列为待确认项：
- 箭头和范围高亮一致，或者没有范围高亮可比：各方向的把握程度就是它的箭头占比，箭头分不开时自然列为待确认项；
- 两者不一致：每个候选的把握程度最多 conflict_cap，范围高亮的方向至少 conflict_range；
- 箭头一直没有检出选定：没有候选。
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from maavideo2copilot.observation import Candidate, Direction

Tile = tuple[int, int]
Offset = tuple[int, int]

# 扇区和范围格的统计顺序；画面上逆时针排列（角度 0 朝右、90 朝上）。
DIRECTIONS = (Direction.RIGHT, Direction.UP, Direction.LEFT, Direction.DOWN)


@dataclass(frozen=True)
class DirectionThresholds:
    """朝向判断的阈值，数值按 1280×720 的内部画面。起点是原型视频上的分数分布：
    选定方向后箭头所在扇区新增约 750–1500 个亮白像素，其他扇区和未选定时约 0–45。"""

    ring: tuple[float, float] = (90.0, 210.0)  # 箭头所在环形区域的内、外半径（像素）
    chosen: float = 300.0  # 某个扇区新增的亮白像素至少这么多，这一帧才算已经选定方向
    noise: float = 60.0  # 比较扇区之前，各扇区的新增像素先减去这么多（未选定的扇区约 0–45）
    patch: int = 9  # 范围格格心周围取边长 2×patch 的方块统计新增的橙色
    range_signal: float = 0.05  # 范围高亮的最高分（方块里新增橙色的比例）至少这么高才算有信号
    range_margin: float = 0.1  # 范围高亮最高分比次高分高出的比例（相对最高分）至少这么多，才给出方向
    conflict_cap: float = 0.5  # 箭头和范围高亮不一致时，各候选的把握最多这么高
    conflict_range: float = 0.4  # 不一致时，范围高亮的方向至少给这么高的把握（低于箭头的方向，箭头为主）


DEFAULT_DIRECTION_THRESHOLDS = DirectionThresholds()
_MIN_CONFIDENCE = 0.01


def bright_mask(frame: np.ndarray) -> np.ndarray:
    """亮白像素（箭头）。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > 225) & (hsv[..., 1] < 90)).astype(np.float32)


def orange_mask(frame: np.ndarray) -> np.ndarray:
    """攻击范围高亮的橙色斜纹。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= 5) & (h <= 22) & (s > 120) & (v > 150)).astype(np.float32)


def _sectors(
    shape: tuple[int, ...], center: tuple[float, float], ring: tuple[float, float]
) -> dict[Direction, np.ndarray]:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    dx, dy = xx - center[0], yy - center[1]
    radius = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(-dy, dx)) % 360  # 画面 y 向下，取反后 0 朝右、90 朝上
    inside = (radius >= ring[0]) & (radius <= ring[1])
    return {d: inside & (((angle - 90 * k + 45) % 360) < 90) for k, d in enumerate(DIRECTIONS)}


def arrow_scores(
    frame: np.ndarray,
    reference: np.ndarray,
    center: tuple[float, float],
    thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS,
) -> dict[Direction, float]:
    """各扇区相对参考帧新增的亮白像素数。"""
    delta = np.clip(bright_mask(frame) - bright_mask(reference), 0, 1)
    return {d: float(delta[m].sum()) for d, m in _sectors(frame.shape, center, thresholds.ring).items()}


def rotate(offset: Offset, direction: Direction) -> Offset:
    """攻击范围表里的偏移（按干员朝右给出：前方、侧方）换算成朝向 direction 时的格子偏移 (列, 行)，行号自上而下。"""
    forward, side = offset
    return {
        Direction.RIGHT: (forward, side),
        Direction.DOWN: (-side, forward),
        Direction.LEFT: (-forward, -side),
        Direction.UP: (side, -forward),
    }[direction]


def range_tiles(tile: Tile, offsets: Sequence[Offset], direction: Direction) -> list[Tile]:
    """朝向 direction 时攻击范围覆盖的格子，不含干员自己的格子。"""
    result = []
    for offset in offsets:
        if tuple(offset) == (0, 0):
            continue
        dx, dy = rotate(offset, direction)
        result.append((tile[0] + dx, tile[1] + dy))
    return result


def range_scores(
    frame: np.ndarray,
    reference: np.ndarray,
    tile: Tile,
    side: Mapping[Tile, tuple[float, float]],
    ranges: Sequence[Sequence[Offset]],
    thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS,
) -> dict[Direction, float]:
    """每个方向：攻击范围覆盖的格子（在地图内的）格心附近新增橙色比例的平均值；给了几个范围时取最高的。"""
    delta = np.clip(orange_mask(frame) - orange_mask(reference), 0, 1)
    r = thresholds.patch
    result = {}
    for d in DIRECTIONS:
        best = 0.0
        for offsets in ranges:
            values = []
            for t in range_tiles(tile, offsets, d):
                if t not in side:
                    continue
                x, y = (round(v) for v in side[t])
                values.append(float(delta[max(0, y - r) : y + r, max(0, x - r) : x + r].mean()))
            if values:
                best = max(best, float(np.mean(values)))
        result[d] = best
    return result


def _range_direction(scores: Mapping[Direction, float], thresholds: DirectionThresholds) -> Direction | None:
    """范围高亮给出的方向；信号太弱，或者最高与次高分不开（例如对称的范围）时为 None。"""
    ranked = sorted(DIRECTIONS, key=lambda d: -scores[d])
    best, second = scores[ranked[0]], scores[ranked[1]]
    if best < thresholds.range_signal or (best - second) / best < thresholds.range_margin:
        return None
    return ranked[0]


@dataclass(frozen=True)
class DirectionJudgement:
    candidates: tuple[Candidate[Direction], ...]
    chosen: tuple[int, ...]  # 算作已选定方向的帧在 frames 里的下标
    arrow_pixels: dict[Direction, float]  # 选定帧上各扇区新增亮白像素的平均；没有选定帧时为空
    range_direction: Direction | None  # 范围高亮给出的方向；没有范围可比或分不出时为 None


def judge_direction(
    reference: np.ndarray,
    frames: Sequence[np.ndarray],
    center: tuple[float, float],
    tile: Tile | None,
    side: Mapping[Tile, tuple[float, float]],
    ranges: Sequence[Sequence[Offset]],
    thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS,
) -> DirectionJudgement:
    """reference 是参考帧，frames 是之后朝向选择 UI 仍在的各帧；center 是格心在侧视机位下的位置。
    ranges 是干员可能的攻击范围（各精英阶段），干员不确定或没有格子（tile 为 None）时为空，只看箭头。"""
    chosen, shares, pixels = [], [], []
    for k, frame in enumerate(frames):
        scores = arrow_scores(frame, reference, center, thresholds)
        if max(scores.values()) < thresholds.chosen:
            continue
        clean = {d: max(0.0, s - thresholds.noise) for d, s in scores.items()}
        total = sum(clean.values())
        chosen.append(k)
        shares.append({d: s / total for d, s in clean.items()})
        pixels.append(scores)
    if not chosen:
        return DirectionJudgement((), (), {}, None)

    confidence = {d: float(np.mean([s[d] for s in shares])) for d in DIRECTIONS}
    range_dir = None
    if ranges and tile is not None:
        per_frame = [range_scores(frames[k], reference, tile, side, ranges, thresholds) for k in chosen]
        range_dir = _range_direction({d: float(np.mean([s[d] for s in per_frame])) for d in DIRECTIONS}, thresholds)

    top = max(DIRECTIONS, key=lambda d: confidence[d])
    if range_dir is not None and range_dir != top:
        confidence = {d: min(c, thresholds.conflict_cap) for d, c in confidence.items()}
        confidence[range_dir] = max(confidence[range_dir], thresholds.conflict_range)
    candidates = tuple(
        Candidate(d, round(min(c, 1.0), 3))
        for d, c in sorted(confidence.items(), key=lambda item: -item[1])
        if c >= _MIN_CONFIDENCE
    )
    average = {d: float(np.mean([s[d] for s in pixels])) for d in DIRECTIONS}
    return DirectionJudgement(candidates, tuple(chosen), average, range_dir)
