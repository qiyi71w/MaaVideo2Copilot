"""朝向：看朝向选择 UI 上方向选定以后的变化。

两种信号都和参考帧做差。参考帧是菱形刚出现、还没选方向的那一帧（朝向选择 UI 最后一段出现的第一帧）。

- 主判据是菱形箭头：方向选定后，菱形在那个方向的角上出现发亮的箭头。以格心为圆心，在环形区域里分出
  上、右、下、左四个扇区，统计各扇区新增的亮白像素。某个扇区新增得足够多，这一帧才算已经选定方向；
  只用这些帧做多数表决，每帧投给新增最多的扇区（见 _vote）。
- 方向选定的同时，菱形左角的左上方会出现“拖回中心区域取消”的黑底白字提示，参考帧上没有，一直留到松手
  （见 prompt_mask）：提示里的像素不计；提示没排除干净、最高的方向主要靠提示旁边的亮白像素时，这个方向的把握
  最多 prompt_cap。检出了持续出现的提示时，只用提示出现那一帧及以后的帧：之前手指还在菱形中心，没有选方向，
  这时干员的特效、鼠标指针也会新增亮白像素，不能当作箭头。只闪一下的、或者没检出提示时（例如提示在画面外）
  照常用全部帧。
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
    # 取消提示：相对参考帧，亮度降到 prompt_value 以下、降幅超过 prompt_drop 的像素是新出现的近黑底色；边长 prompt_window
    # 的方块里这样的像素占比超过 prompt_density 的位置连成块。块的外接框落在格心周围 prompt_box（左、上、右、下，相对
    # 格心的像素）里、宽至少 prompt_width、面积至少 prompt_area 的才算提示，再向外扩 prompt_margin 像素盖住文字边缘。
    # 评估视频上提示在菱形左角的左上方：外接框相对格心约 x -300…-55、y -185…-5。
    prompt_value: int = 70
    prompt_drop: int = 40
    prompt_window: int = 15
    prompt_density: float = 0.3
    prompt_box: tuple[int, int, int, int] = (-360, -230, -40, 20)
    prompt_width: int = 60
    prompt_area: int = 1500
    prompt_margin: int = 4
    # 提示出现以后一直留到松手：从某一帧起，之后至少 prompt_persist 的帧上都有提示，才算方向在这一帧已经选定
    prompt_persist: float = 0.75
    # 最高方向扇区里新增的亮白像素，有 prompt_overlap 以上落在提示外 prompt_near 像素之内时，把握最多 prompt_cap
    prompt_near: int = 20
    prompt_overlap: float = 0.5
    prompt_cap: float = 0.5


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


def prompt_mask(
    frame: np.ndarray,
    reference: np.ndarray,
    center: tuple[float, float],
    thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS,
) -> np.ndarray:
    """取消提示（“拖回中心区域取消”，黑底白字）所在的区域：参考帧上没有、这一帧上新出现的大片近黑底色，只认菱形
    左角左上方的那一块（prompt_box），向外扩一点。画面别处变暗（特效、遮挡）不算。"""
    value = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2].astype(np.int16)
    before = cv2.cvtColor(reference, cv2.COLOR_BGR2HSV)[..., 2].astype(np.int16)
    dark = ((value < thresholds.prompt_value) & (before - value > thresholds.prompt_drop)).astype(np.float32)
    k = thresholds.prompt_window
    region = (cv2.boxFilter(dark, -1, (k, k)) > thresholds.prompt_density).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region)
    left, top, right, bottom = thresholds.prompt_box
    keep = np.zeros(count, bool)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        dx0, dy0, dx1, dy1 = x - center[0], y - center[1], x + w - center[0], y + h - center[1]
        inside = left <= dx0 and top <= dy0 and dx1 <= right and dy1 <= bottom
        keep[i] = inside and w >= thresholds.prompt_width and area >= thresholds.prompt_area
    m = 2 * thresholds.prompt_margin + 1
    return cv2.dilate(keep[labels].astype(np.uint8), np.ones((m, m), np.uint8)) > 0


def _arrow_pixels(
    frame: np.ndarray, reference: np.ndarray, center: tuple[float, float], thresholds: DirectionThresholds
) -> tuple[dict[Direction, float], dict[Direction, float], int]:
    """各扇区相对参考帧新增的亮白像素数（不含取消提示里的）、其中落在提示旁边 prompt_near 像素之内的数量，
    以及取消提示的面积。"""
    delta = np.clip(bright_mask(frame, thresholds) - bright_mask(reference, thresholds), 0, 1)
    prompt = prompt_mask(frame, reference, center, thresholds)
    delta[prompt] = 0
    m = 2 * thresholds.prompt_near + 1
    near = cv2.dilate(prompt.astype(np.uint8), np.ones((m, m), np.uint8)) > 0
    sectors = _sectors(frame.shape, center, thresholds.ring)
    return (
        {d: float(delta[s].sum()) for d, s in sectors.items()},
        {d: float(delta[s & near].sum()) for d, s in sectors.items()},
        int(prompt.sum()),
    )


def arrow_scores(
    frame: np.ndarray,
    reference: np.ndarray,
    center: tuple[float, float],
    thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS,
) -> dict[Direction, float]:
    """各扇区相对参考帧新增的亮白像素数，取消提示里的不计。"""
    return _arrow_pixels(frame, reference, center, thresholds)[0]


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


def highlight_scores(
    frame: np.ndarray,
    tile: Tile,
    side: Mapping[Tile, tuple[float, float]],
    ranges: Sequence[Sequence[Offset]],
    thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS,
) -> dict[Direction, float]:
    """点开场上干员时一帧画面上攻击范围高亮（橙色斜纹）给四个方向的打分。点选时没有干净的参考帧，直接统计橙色（参考帧
    取全黑），按 range_scores 的办法打分：只有朝别的方向才覆盖的格子上的橙色要减掉，背景里大片的橙色因此大体抵消。
    逐帧算完只留分数，不用留画面。"""
    return range_scores(frame, np.zeros_like(frame), tile, side, ranges, thresholds)


def highlight_direction(
    scores: Sequence[Mapping[Direction, float]], thresholds: DirectionThresholds = DEFAULT_DIRECTION_THRESHOLDS
) -> Direction | None:
    """各帧的高亮打分（见 highlight_scores）一起给出的朝向：至少两帧各自给出了方向、多数帧给的方向和各帧平均分给的
    方向一致，才给出这个方向；否则为 None。"""
    if len(scores) < 2:
        return None
    each = [d for s in scores if (d := _range_direction(s, thresholds)) is not None]
    overall = _range_direction({d: float(np.mean([s[d] for s in scores])) for d in DIRECTIONS}, thresholds)
    if overall is None or len(each) < 2 or each.count(overall) * 2 <= len(scores):
        return None
    return overall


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
    readings = [_arrow_pixels(frame, reference, center, thresholds) for frame in frames]
    present = [area > 0 for _, _, area in readings]
    start = next(
        (k for k in range(len(present)) if present[k] and np.mean(present[k:]) >= thresholds.prompt_persist), 0
    )
    chosen, shares, pixels, near = [], [], [], []
    for k, (scores, close, _) in enumerate(readings[start:], start):
        if max(scores.values()) < thresholds.chosen:
            continue
        clean = {d: max(0.0, s - thresholds.noise) for d, s in scores.items()}
        total = sum(clean.values())
        chosen.append(k)
        shares.append({d: s / total for d, s in clean.items()})
        pixels.append(scores)
        near.append(close)
    if not chosen:
        return DirectionJudgement((), (), {}, None)

    confidence = _vote(shares)
    top = next(iter(confidence))
    # 最高方向的证据主要贴着取消提示（提示没排除干净）：不让它直接写定
    beside = sum(c[top] for c in near) / max(1.0, sum(p[top] for p in pixels))
    if beside >= thresholds.prompt_overlap:
        confidence[top] = min(confidence[top], thresholds.prompt_cap)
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
