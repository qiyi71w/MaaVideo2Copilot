"""朝向：看朝向选择 UI 上方向选定以后的变化。

两种信号都和参考帧做差。参考帧是菱形刚出现、还没选方向的那一帧（朝向选择 UI 最后一段出现的第一帧）。

- 主判据是菱形箭头：方向选定后，菱形在那个方向的角上出现发亮的箭头。以格心为圆心，在环形区域里分出
  上、右、下、左四个扇区，统计各扇区新增的亮白像素。某个扇区新增得足够多，这一帧才算已经选定方向；
  只用这些帧做多数表决，每帧投给新增最多的扇区（见 _vote）。
- 交叉验证用攻击范围高亮：干员已知时，把攻击范围按四个方向旋转，投影到侧视机位，统计范围格上新增的
  橙色斜纹。精英化不确定时，可能的各阶段都试，每个方向取得分最高的范围。

拖卡阶段、菱形出现之前，画面上已经有一个默认朝向的范围预览；那时还没有箭头，这些帧不会被当作选定帧。

结论写成朝向的候选，由草稿编译器按把握程度决定是否列为待确认项：
- 箭头和范围高亮一致，或者没有范围高亮可比：把握程度就是箭头多数表决的结果，箭头分不开时自然列为待确认项；
- 两者不一致：每个候选的把握程度最多 conflict_cap，范围高亮的方向至少 conflict_range（不超过箭头的方向）；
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
    # 亮白像素（箭头）：OpenCV HSV 的亮度高于 bright_value、饱和度低于 bright_saturation
    bright_value: int = 225
    bright_saturation: int = 90
    # 橙色像素（攻击范围高亮的斜纹）：色相在 orange_hue 范围内（含两端），饱和度、亮度高于下限
    orange_hue: tuple[int, int] = (5, 22)
    orange_saturation: int = 120
    orange_value: int = 150
    chosen: float = 300.0  # 某个扇区新增的亮白像素至少这么多，这一帧才算已经选定方向
    noise: float = 60.0  # 比较扇区之前，各扇区的新增像素先减去这么多（未选定的扇区约 0–45）
    patch: int = 9  # 范围格格心周围取边长 2×patch 的方块统计新增的橙色
    range_signal: float = 0.05  # 范围高亮的最高分（方块里新增橙色的比例）至少这么高才算有信号
    range_margin: float = 0.1  # 范围高亮最高分比次高分高出的比例（相对最高分）至少这么多，才给出方向
    conflict_cap: float = 0.5  # 箭头和范围高亮不一致时，各候选的把握最多这么高
    conflict_range: float = 0.4  # 不一致时，范围高亮的方向至少给这么高的把握（低于箭头的方向，箭头为主）
    min_confidence: float = 0.01  # 把握低于它的方向不列为候选


DEFAULT_DIRECTION_THRESHOLDS = DirectionThresholds()


def bright_mask(frame: np.ndarray, thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS) -> np.ndarray:
    """亮白像素（箭头）。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > thresholds.bright_value) & (hsv[..., 1] < thresholds.bright_saturation)).astype(np.float32)


def orange_mask(frame: np.ndarray, thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS) -> np.ndarray:
    """攻击范围高亮的橙色斜纹。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    low, high = thresholds.orange_hue
    return ((h >= low) & (h <= high) & (s > thresholds.orange_saturation) & (v > thresholds.orange_value)).astype(
        np.float32
    )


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
    delta = np.clip(bright_mask(frame, thresholds) - bright_mask(reference, thresholds), 0, 1)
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
    """每个方向的得分：攻击范围朝这个方向时覆盖的格子（在地图内的）格心附近新增橙色比例的平均，减去只有朝别的方向
    才覆盖的格子上的平均。后一项让范围格被地图边界截成另一个朝向的子集时，多出来的高亮仍能把两个朝向分开。
    给了几个范围时，每个方向取得分最高的范围。"""
    delta = np.clip(orange_mask(frame, thresholds) - orange_mask(reference, thresholds), 0, 1)
    r = thresholds.patch
    lit: dict[Tile, float] = {}

    def lit_at(t: Tile) -> float:
        if t not in lit:
            x, y = (round(v) for v in side[t])
            lit[t] = float(delta[max(0, y - r) : y + r, max(0, x - r) : x + r].mean())
        return lit[t]

    result = dict.fromkeys(DIRECTIONS, 0.0)
    for offsets in ranges:
        covered = {d: {t for t in range_tiles(tile, offsets, d) if t in side} for d in DIRECTIONS}
        union = set().union(*covered.values())
        for d in DIRECTIONS:
            if not covered[d]:
                continue
            others = [lit_at(t) for t in union - covered[d]]
            score = float(np.mean([lit_at(t) for t in covered[d]])) - (float(np.mean(others)) if others else 0.0)
            result[d] = max(result[d], score)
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

    confidence = _vote(shares)
    top = next(iter(confidence))
    range_dir = None
    if ranges and tile is not None:
        per_frame = [range_scores(frames[k], reference, tile, side, ranges, thresholds) for k in chosen]
        range_dir = _range_direction({d: float(np.mean([s[d] for s in per_frame])) for d in DIRECTIONS}, thresholds)

    if range_dir is not None and range_dir != top:
        confidence = {d: min(c, thresholds.conflict_cap) for d, c in confidence.items()}
        confidence[range_dir] = max(confidence[range_dir], min(thresholds.conflict_range, confidence[top]))
    candidates = tuple(
        Candidate(d, round(min(c, 1.0), 3))
        for d, c in sorted(confidence.items(), key=lambda item: (-item[1], item[0] != top))
        if c >= thresholds.min_confidence
    )
    average = {d: float(np.mean([s[d] for s in pixels])) for d in DIRECTIONS}
    return DirectionJudgement(candidates, tuple(chosen), average, range_dir)


def _vote(shares: Sequence[Mapping[Direction, float]]) -> dict[Direction, float]:
    """选定帧的多数表决，返回各方向的把握程度，得票最多的方向排在第一个。

    每帧投给占比最高的扇区。得票最多的方向（同票时看平均占比）的把握 = 得票比例 × 它在所投各帧里的平均占比。
    其他方向的把握取“同样算法”和“它在全部选定帧里的平均占比”中较大的一个，但不超过得票最多的方向：
    这样每帧都两个扇区分不开时，次要的扇区也会列为候选。"""
    n = len(shares)
    winners = [max(DIRECTIONS, key=s.__getitem__) for s in shares]
    overall = {d: float(np.mean([s[d] for s in shares])) for d in DIRECTIONS}
    voted = {}
    for d in DIRECTIONS:
        won = [s[d] for s, w in zip(shares, winners, strict=True) if w == d]
        voted[d] = len(won) / n * float(np.mean(won)) if won else 0.0
    top = max(DIRECTIONS, key=lambda d: (winners.count(d), overall[d]))
    result = {top: voted[top]}
    for d in DIRECTIONS:
        if d != top:
            result[d] = min(voted[top], max(voted[d], overall[d]))
    return result
