"""即时与择时：动作序列里每个部署、技能和撤退动作从“条件满足”到“执行”的延迟（游戏秒），不超过界线的是即时动作，
超过的写成择时动作。规则见 docs/draft.md 的“即时与择时”。

- 条件满足的时刻以画面为准（由调用方给出）：部署是待部署区那张卡变为可部署，技能是头顶的技能就绪标记出现，撤退和
  提前结束技能是上一个动作结束。MAA 一个动作执行完才看下一个，所以条件满足早于上一个动作结束时按上一个动作结束算。
- 择时动作的时机条件只用现有协议字段（ADR-0002）：击杀数（kills）和费用变化（cost_changes）能写的都写（MAA 先等费用
  变化、再等击杀数，两个都满足才继续），再用前置延时（pre_delay，现实毫秒）从两者中较晚达成的那一刻补到执行。锚点
  只取上一个动作结束以后才达成的：之前就达成的条件 MAA 一看就满足。cost_changes 以上一个动作结束时的费用为基准。
  一个锚点都没有时，从上一个动作结束算起全部用 pre_delay。
- pre_delay 按 MAA 执行到这一步时游戏时钟相对现实时间的比例换算：1 倍速 1、2 倍速 2，前一个动作是子弹时间时按慢放
  （约 1/5 速）。
- 游戏时钟在变速分界附近说不准（GameClock.unsure）时，量出的延迟离界线不到误差秒数的，不拿延迟判断：有锚点就按择时
  写（锚点是画面上的读数，不受时钟误差影响），没有锚点就按即时处理。
- 即时部署的击杀数下限：部署（以及后面接部署的子弹时间）判即时、或看不出条件满足时刻按即时处理时，也写执行那一刻
  的击杀数（为 0 时不写），不写费用变化和 pre_delay。判即时时“条件满足”是卡片在视频里能部署的那一刻，使用者的卡片
  费用不同，这一刻就会前后移动；击杀数让 MAA 不早于作者部署。
"""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from maavideo2copilot.observation import GameClock

# 即时和择时的界线（游戏秒）：延迟不超过它的是即时动作。在校准集上定（见 docs/draft.md）：初值 1 游戏秒时，人写作业
# 按即时写、工具判成择时的动作很多（作者常常不是卡着时机操作，只是慢了几秒）；4 游戏秒时两边不一致的最少。
BOUNDARY = 4.0
SLOW_RATE = 0.2  # 子弹时间（点开场上单位以后的慢放）里游戏时钟相对现实时间的比例：MAA 写的约 1/5 速
# 点开同一名干员后马上按她自己的技能、撤退的界线（现实秒）：点开到按下不超过它，算这个动作本身的操作，不写子弹时间。
# 在校准集上定（见 docs/draft.md）
QUICK_PRESS = 1.5
MAX_ANCHOR_COST = 99  # MAA 只在费用是两位数时读得准，更高的费用不拿来当锚点

KILLS = "kills"
COST_CHANGES = "cost_changes"
PRE_DELAY = "pre_delay"


@dataclass(frozen=True)
class Step:
    """动作序列里的一步。start、end 是执行（作者开始操作）和结束的视频时间；condition 是条件满足的视频时间，撤退这类
    “上一个动作结束”的条件给 PREVIOUS。condition 为 None 时不量延迟，按即时处理：倍速、设置单位坐标这类动作，以及
    看不出条件满足时刻的部署、技能。每一步的结束都是下一步的“上一个动作结束”。slow 为真：前一步是子弹时间，这一步
    只带慢放中的 pre_delay（从子弹时间到执行），不量延迟、不加条件；等待写在子弹时间那一步上。floor 为真：这一步是
    部署（或后面接部署的子弹时间），即时时写击杀数下限。"""

    start: float
    end: float
    condition: float | None
    slow: bool = False
    floor: bool = False


PREVIOUS = float("-inf")  # Step.condition 的取值：条件就是上一个动作结束


@dataclass(frozen=True)
class Anchor:
    """时机条件：field 是 KILLS 或 COST_CHANGES，value 是写进作业的值，time 是画面上达成的视频时间。"""

    field: str
    value: int
    time: float


@dataclass(frozen=True)
class Timing:
    """一步的即时与择时判断。previous 是上一个动作结束的视频时间，condition 是条件满足（不早于 previous）的视频时间，
    delay 是 condition 到执行的游戏秒数；看不出条件满足时刻、按即时处理的部署两者都是 None。timed 为真时 anchors 是
    击杀数和费用变化里能写的（按达成先后），pre_delay 是毫秒，从最晚达成的锚点、没有锚点时从上一个动作结束算起；没有
    补足的时间时为 None。即时部署的 anchors 只有击杀数下限（执行那一刻的击杀数，为 0 时为空），其余即时动作为空。
    error 是这段时间里游戏时钟可能差的秒数（变速分界附近），其余为 None。"""

    previous: float
    condition: float | None
    delay: float | None
    timed: bool
    anchors: tuple[Anchor, ...]
    pre_delay: int | None
    error: float | None

    def fields(self) -> dict[str, int]:
        """写进动作的时机条件字段：择时动作的锚点和 pre_delay，即时部署的击杀数下限；其余即时动作为空。"""
        result = {a.field: a.value for a in self.anchors}
        if self.pre_delay:
            result[PRE_DELAY] = self.pre_delay
        return result


def _game(clock: GameClock | None, t: float) -> float:
    return clock.at(t) if clock is not None else t


def _error(clock: GameClock | None, start: float, end: float) -> float | None:
    if clock is None:
        return None
    errors = [s.error for s in clock.unsure if s.start <= end and s.end >= start]
    return max(errors) if errors else None


def _stable(readings: Sequence[tuple[float, int]], k: int, rising: bool) -> bool:
    """第 k 次读数之后的一次读数没有回落（往上的锚点）或回升（往下的锚点）：不是一次误读。最后一次读数算稳定。"""
    if k + 1 >= len(readings):
        return True
    return readings[k + 1][1] >= readings[k][1] if rising else readings[k + 1][1] <= readings[k][1]


def kills_at(kills: Sequence[tuple[float, int]], start: float, after: float = float("-inf")) -> Anchor | None:
    """执行（start）那一刻的击杀数：after 以后、start 以前（含）的最高读数，并且从这次读数到 start 的读数都不比它低、
    紧接着的下一次读数（可以在 start 以后）也不比它低；time 是最早达到这个值的那一次。一两帧的误读（例如把 5 读成
    155、165，随后又读回 5）因此不会被当成击杀数。没有这样的读数时为 None。"""
    anchor = None
    low = float("inf")  # 这次读数之后到 start 为止的最低读数
    for n in range(bisect_right(kills, start, key=lambda r: r[0]) - 1, -1, -1):
        t, k = kills[n]
        if t <= after:
            break
        if k <= low and _stable(kills, n, True) and (anchor is None or k >= anchor.value):
            anchor = Anchor(KILLS, k, t)
        low = min(low, k)
    return anchor


def kills_anchor(kills: Sequence[tuple[float, int]], previous: float, start: float) -> Anchor | None:
    """择时动作的击杀数锚点：执行那一刻的击杀数（kills_at），前提是上一个动作结束（previous）以后击杀数涨过，即比
    previous 那一刻的击杀数（同样取法）高。MAA 等到击杀数不少于它。"""
    reached = kills_at(kills, start, previous)
    base = kills_at(kills, previous)
    return reached if reached is not None and reached.value > (base.value if base is not None else 0) else None


def kills_floor(kills: Sequence[tuple[float, int]], start: float) -> Anchor | None:
    """即时部署的击杀数下限：执行那一刻的击杀数（kills_at）；为 0 或没有读数时为 None。"""
    anchor = kills_at(kills, start)
    return anchor if anchor is not None and anchor.value > 0 else None


def cost_anchor(costs: Sequence[tuple[float, int]], previous: float, start: float) -> Anchor | None:
    """上一个动作结束以后、执行以前，费用相对 previous 时的费用（基准：previous 以后第一次读数，没有时取之前最后一次）
    最后一次涨到新高或跌到新低的时刻：cost_changes 写这个变化量（可以是负数）。读数要稳定；两位数以上的费用不用。
    MAA 按目标值（基准 + cost_changes）的正负定方向：目标值小于 0 时等费用不高于它，否则等费用不低于它（7fa69f1
    BattleProcessTask::wait_condition）。所以只写方向对得上的：往上涨且目标值至少 1，或往下跌且目标值至多 -2（基准差 1
    时方向也不变）；其他的一看就满足，不用。"""
    after = [(t, c) for t, c in costs if t >= previous]
    before = [c for t, c in costs if t < previous]
    if after:
        base = after[0][1]
        window = [(t, c) for t, c in after[1:] if t <= start]
    elif before:
        base, window = before[-1], []
    else:
        return None
    high = low = 0
    anchor = None
    for n, (t, c) in enumerate(window):
        change = c - base
        if c > MAX_ANCHOR_COST:
            continue
        if change > high and _stable(window, n, True):
            high = change
            if c >= 1:
                anchor = Anchor(COST_CHANGES, change, t)
        elif change < low and _stable(window, n, False):
            low = change
            if c <= -2:
                anchor = Anchor(COST_CHANGES, change, t)
    return anchor


def plan(
    steps: Sequence[Step],
    battle_start: float,
    clock: GameClock | None,
    kills: Sequence[tuple[float, int]],
    costs: Sequence[tuple[float, int]],
    rates: Sequence[float],
    boundary: float = BOUNDARY,
) -> list[Timing | None]:
    """动作序列各步的即时与择时判断（不量延迟的步为 None，部署除外：要写击杀数下限）。battle_start 是对局开始的视频
    时间（第一个动作的“上一个动作结束”）；clock 是游戏时钟（None 时按视频时间）；kills、costs 是 (视频时间, 读数)；
    rates 是 MAA 执行到各步时游戏时钟相对现实时间的比例（见 step_rates），boundary 是界线（游戏秒）。"""
    result: list[Timing | None] = []
    previous = battle_start
    for step, rate in zip(steps, rates, strict=True):
        if step.slow:
            # 子弹时间后面的动作：慢放（或暂停）里等的游戏秒数按 MAA 慢放的比例折成现实毫秒
            waited = round(_game(clock, step.start) - _game(clock, previous), 3)
            pre_delay = round(waited / rate * 1000) if waited > 0 else None
            error = _error(clock, previous, step.start)
            result.append(Timing(previous, previous, waited, bool(pre_delay), (), pre_delay or None, error))
            previous = max(previous, step.end)
            continue
        if step.condition is None:
            # 看不出条件满足时刻：按即时处理；部署照样写击杀数下限
            if step.floor:
                floor = kills_floor(kills, step.start)
                result.append(Timing(previous, None, None, False, (floor,) if floor else (), None, None))
            else:
                result.append(None)
            previous = max(previous, step.end)
            continue
        condition = max(step.condition, previous)
        delay = round(_game(clock, step.start) - _game(clock, condition), 3)
        error = _error(clock, condition, step.start)
        anchors = tuple(
            sorted(
                (a for a in (kills_anchor(kills, previous, step.start), cost_anchor(costs, previous, step.start)) if a),
                key=lambda a: a.time,
            )
        )
        if error is not None and abs(delay - boundary) <= error:
            timed = bool(anchors)  # 时钟说不准：只用画面上的锚点
        else:
            timed = delay > boundary
        pre_delay = None
        if timed:
            since = anchors[-1].time if anchors else previous  # 两个都要满足：从较晚达成的那一刻补
            rest = _game(clock, step.start) - _game(clock, since)
            pre_delay = round(rest / rate * 1000) if rest > 0 else None
        else:
            floor = kills_floor(kills, step.start) if step.floor else None
            anchors = (floor,) if floor else ()
        result.append(Timing(previous, condition, delay, timed, anchors, pre_delay, error))
        previous = max(previous, step.end)
    return result


def step_rates(types: Sequence[str | None], initial: int = 1) -> list[float]:
    """MAA 执行到各步时游戏时钟相对现实时间的比例。types 是各步的动作类型（英文名）：MAA 开局是 1 倍速，每个二倍速动作
    切换一次；前一个动作是子弹时间时是慢放（SLOW_RATE）。"""
    rates, speed = [], initial
    for k, kind in enumerate(types):
        rates.append(SLOW_RATE if k > 0 and types[k - 1] == "BulletTime" else float(speed))
        if kind == "SpeedUp":
            speed = 3 - speed
    return rates
