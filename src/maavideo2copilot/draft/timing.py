"""即时与择时：动作序列里每个部署、技能和撤退动作从“条件满足”到“执行”的延迟（游戏秒），不超过界线的是即时动作，
超过的写成择时动作。规则见 docs/draft.md 的“即时与择时”。

- 条件满足的时刻以画面为准（由调用方给出）：部署是待部署区那张卡变为可部署，技能是头顶的技能就绪标记出现，撤退和
  提前结束技能是上一个动作结束。写进动作序列的动作按这个口径计时：MAA 一个动作执行完才看下一个，所以条件满足早于上一个
  动作结束时按上一个动作结束算（delay、kills、pre_delay 都按夹过的条件满足算）。
- 一次技能释放能不能交给技能用法另看 Timing.held：从就绪到点开的游戏秒，不夹到上一个动作结束。MAA 按技能用法自动
  释放时技能一就绪就放，不跟着动作序列走，所以就绪以后留过界线才放的释放即使紧跟在上一个动作后面，也要写成技能动作。
- 择时动作的时机条件只用现有协议字段（ADR-0002）：击杀数（kills），再用前置延时（pre_delay，现实毫秒）从击杀数达到的
  那一刻补到执行。击杀数只取上一个动作结束以后涨过的：之前就达到的 MAA 一看就满足。击杀数没涨过时，从上一个动作结束
  算起全部用 pre_delay。不写费用条件（cost_changes、costs）：费用曲线跟着作者的环境走（卡片费用、撤退返还、技能回费、
  费用上限），换到使用者那边会提前、推迟，甚至永远达不到。
- pre_delay 按 MAA 执行到这一步时游戏时钟相对现实时间的比例换算：1 倍速 1、2 倍速 2，前一个动作是子弹时间时按慢放
  （约 1/5 速）。
- 游戏时钟在变速分界附近说不准（GameClock.unsure）时，量出的延迟离界线不超过误差秒数的，不拿延迟判断：有击杀数锚点就按
  择时写（锚点是画面上的读数，不受时钟误差影响），没有就按即时处理。
- 即时部署的击杀数下限：部署（以及后面接部署的子弹时间）判即时、或看不出条件满足时刻按即时处理时，也写执行那一刻
  的击杀数（为 0 时不写）。判即时时“条件满足”是卡片在视频里能部署的那一刻，使用者的卡片费用不同，这一刻就会前后
  移动；击杀数让 MAA 不早于作者部署。量到了条件满足时刻的，再写 pre_delay，补到执行：部署从击杀数达到和条件满足中
  较晚的那一刻算起，MAA 先等击杀数到了、卡片能部署了，才开始等 pre_delay，所以这样补的只是作者在两者都满足以后多等
  的时间；子弹时间从击杀数达到（早于上一个动作结束时按上一个动作结束）算起，MAA 打开子弹时间只等击杀数，不等后面
  那次部署的卡片（Step.waits）。看不出条件满足时刻的不写 pre_delay。
- 技能用法动作的位置（usage_slot）：离同一名干员的技能动作至少 USAGE_GAP 现实毫秒，又不推迟任何别的动作。
"""

from bisect import bisect_right
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from maavideo2copilot.observation import GameClock

# 即时和择时的界线（游戏秒）：延迟不超过它的是即时动作。在校准集上定（见 docs/draft.md）：初值 1 游戏秒时，人写作业
# 按即时写、工具判成择时的动作很多（作者常常不是卡着时机操作，只是慢了几秒）；4 游戏秒时两边不一致的最少。
BOUNDARY = 4.0
SLOW_RATE = 0.2  # 子弹时间（点开场上单位以后的慢放）里游戏时钟相对现实时间的比例：MAA 写的约 1/5 速
# 点开同一名干员后马上按她自己的技能、撤退的界线（现实秒）：点开到按下不超过它，算这个动作本身的操作，不写子弹时间。
# 在校准集上定（见 docs/draft.md）
QUICK_PRESS = 1.5
# 同一名干员两次自动释放之间至少隔的现实毫秒：MAA v6.23.4 BattleHelper::use_all_ready_skill 的 min_frame_interval。
# 显式技能动作的点击不算在里面，所以技能用法动作要自己和前面的技能动作隔开这么久
USAGE_GAP = 1500

KILLS = "kills"
PRE_DELAY = "pre_delay"


@dataclass(frozen=True)
class Step:
    """动作序列里的一步。start、end 是执行（作者开始操作）和结束的视频时间；condition 是条件满足的视频时间，撤退这类
    “上一个动作结束”的条件给 PREVIOUS。condition 为 None 时不量延迟，按即时处理：倍速、设置单位坐标这类动作，以及
    看不出条件满足时刻的部署、技能。每一步的结束都是下一步的“上一个动作结束”。slow 为真：前一步是子弹时间，这一步
    只带慢放中的 pre_delay（从子弹时间到执行），不量延迟、不加条件；等待写在子弹时间那一步上。floor 为真：这一步是
    部署（或后面接部署的子弹时间），即时时写击杀数下限。waits 为假：MAA 执行这一步前不等 condition（后面接部署的
    子弹时间：condition 是后面那次部署的卡片可部署，MAA 只对部署动作等卡片），只用它量延迟。"""

    start: float
    end: float
    condition: float | None
    slow: bool = False
    floor: bool = False
    waits: bool = True


PREVIOUS = float("-inf")  # Step.condition 的取值：条件就是上一个动作结束


@dataclass(frozen=True)
class Anchor:
    """击杀数条件：value 是写进作业的击杀数，time 是画面上达到它的视频时间。"""

    value: int
    time: float


@dataclass(frozen=True)
class Timing:
    """一步的即时与择时判断。previous 是上一个动作结束的视频时间，condition 是条件满足（不早于 previous）的视频时间，
    delay 是 condition 到执行的游戏秒数；看不出条件满足时刻、按即时处理的部署两者都是 None。timed 为真时 kills 是
    击杀数锚点（上一个动作结束以后击杀数没涨过时为 None），pre_delay 是毫秒，从击杀数达到、没有锚点时从上一个动作
    结束算起；没有补足的时间时为 None。即时部署的 kills 是击杀数下限（执行那一刻的击杀数，为 0 时为 None），其余即时
    动作为 None；有下限、condition 不是 None 时 pre_delay 从下限达到和 condition 中较晚的那一刻算起，其余即时动作为
    None。error 是这段时间里游戏时钟可能差的秒数（变速分界附近），其余为 None。held 是从这一步自己的条件满足
    （不夹到上一个动作结束，例如技能就绪）到执行的游戏秒数；条件是上一个动作结束或看不出时为 None。"""

    previous: float
    condition: float | None
    delay: float | None
    timed: bool
    kills: Anchor | None
    pre_delay: int | None
    error: float | None
    held: float | None = None

    def fields(self) -> dict[str, int]:
        """写进动作的时机条件字段：择时动作的击杀数和 pre_delay，即时部署的击杀数下限和 pre_delay；其余即时动作为空。"""
        result = {KILLS: self.kills.value} if self.kills else {}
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


def _stable(readings: Sequence[tuple[float, int]], k: int) -> bool:
    """第 k 次读数之后的一次读数没有回落：不是一次误读。最后一次读数算稳定。"""
    if k + 1 >= len(readings):
        return True
    return readings[k + 1][1] >= readings[k][1]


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
        if k <= low and _stable(kills, n) and (anchor is None or k >= anchor.value):
            anchor = Anchor(k, t)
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


def _pre_delay(clock: GameClock | None, since: float, start: float, rate: float) -> int | None:
    """从 since 到执行（start）的游戏秒数按比例 rate 换成的现实毫秒；没有补足的时间时为 None。"""
    rest = _game(clock, start) - _game(clock, since)
    return round(rest / rate * 1000) if rest > 0 else None


def plan(
    steps: Sequence[Step],
    battle_start: float,
    clock: GameClock | None,
    kills: Sequence[tuple[float, int]],
    rates: Sequence[float],
    boundary: float = BOUNDARY,
) -> list[Timing | None]:
    """动作序列各步的即时与择时判断（不量延迟的步为 None，部署除外：要写击杀数下限）。battle_start 是对局开始的视频
    时间（第一个动作的“上一个动作结束”）；clock 是游戏时钟（None 时按视频时间）；kills 是 (视频时间, 读数)；rates 是
    MAA 执行到各步时游戏时钟相对现实时间的比例（见 step_rates），boundary 是界线（游戏秒）。"""
    result: list[Timing | None] = []
    previous = battle_start
    for step, rate in zip(steps, rates, strict=True):
        if step.slow:
            # 子弹时间后面的动作：慢放（或暂停）里等的游戏秒数按 MAA 慢放的比例折成现实毫秒
            waited = round(_game(clock, step.start) - _game(clock, previous), 3)
            pre_delay = round(waited / rate * 1000) if waited > 0 else None
            error = _error(clock, previous, step.start)
            result.append(Timing(previous, previous, waited, bool(pre_delay), None, pre_delay or None, error))
            previous = max(previous, step.end)
            continue
        if step.condition is None:
            # 看不出条件满足时刻：按即时处理；部署照样写击杀数下限
            if step.floor:
                result.append(Timing(previous, None, None, False, kills_floor(kills, step.start), None, None))
            else:
                result.append(None)
            previous = max(previous, step.end)
            continue
        condition = max(step.condition, previous)
        delay = round(_game(clock, step.start) - _game(clock, condition), 3)
        error = _error(clock, condition, step.start)
        anchor = kills_anchor(kills, previous, step.start)
        if error is not None and abs(delay - boundary) <= error:
            timed = anchor is not None  # 时钟说不准：只用画面上的击杀数
        else:
            timed = delay > boundary
        if timed:
            since = anchor.time if anchor else previous
        else:
            anchor = kills_floor(kills, step.start) if step.floor else None
            # MAA 先等击杀数（部署还等卡片可部署），再等 pre_delay：从这些都满足的那一刻补到执行
            since = max(anchor.time, condition if step.waits else previous) if anchor else None
        pre_delay = _pre_delay(clock, since, step.start, rate) if since is not None else None
        held = round(_game(clock, step.start) - _game(clock, step.condition), 3) if step.condition > PREVIOUS else None
        result.append(Timing(previous, condition, delay, timed, anchor, pre_delay, error, held))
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


def _gate(step: Step, timing: Timing | None) -> float | None:
    """MAA 等这一步的条件时，不看上一个动作什么时候结束也要等到的视频时刻：择时动作的击杀数锚点，即时动作的条件满足
    （MAA 不等它的步不算，见 Step.waits）和即时部署的击杀数下限中较晚的那一刻。条件就是上一个动作结束（或者从它算
    pre_delay）的步为 None。这一步的 pre_delay 从这一刻（夹到上一个动作结束以后）才开始算，所以在它之前结束的技能
    用法动作不会推迟这一步。"""
    if timing is None:
        return None
    if timing.timed:
        return timing.kills.time if timing.kills else None
    condition = timing.condition if step.waits else None
    moments = [t for t in (condition, timing.kills.time if timing.kills else None) if t is not None]
    return max(moments) if moments else None


def usage_slot(
    steps: Sequence[Step],
    timings: Sequence[Timing | None],
    rates: Sequence[float],
    battle_start: float,
    clock: GameClock | None,
    after: int,
    closed: Collection[int],
    waits: Mapping[int, int],
) -> tuple[int, int | None]:
    """技能用法动作排在第几步后面、带多少 pre_delay（现实毫秒，None 是不带）。after 是同一名干员的技能动作那一步；
    steps、timings 是不含技能用法动作的动作序列（技能用法随上一个动作立即执行，不改别的步的计时）；rates 比 steps
    多一项，是最后一步之后的比例。closed 是后面不能插入的步（子弹时间、紧接着按名字动作的设置单位坐标）；waits 是
    已经排在某一步后面的技能用法动作的 pre_delay 合计。

    从技能动作那一步往后找最早的位置：离技能动作结束（MAA 点下技能键）不到 USAGE_GAP 的，用 pre_delay 补足，前提是
    下一步不会因此推迟，即它的条件不依赖上一个动作结束（_gate），并且补完时还没满足；已经过了 USAGE_GAP 的位置不补。"""
    ends, previous = [], battle_start
    for step in steps:
        previous = max(previous, step.end)
        ends.append(previous)
    elapsed = 0.0  # 技能动作结束到第 j 步结束的现实毫秒
    for j in range(after, len(steps)):
        if j > after:
            elapsed += (_game(clock, ends[j]) - _game(clock, ends[j - 1])) / rates[j] * 1000
        if j in closed:
            continue
        queued = waits.get(j, 0)
        pre_delay = max(0, USAGE_GAP - round(elapsed) - queued)
        if pre_delay == 0 or j + 1 == len(steps):
            return j, pre_delay or None
        gate = _gate(steps[j + 1], timings[j + 1])
        if (
            gate is not None
            and _game(clock, gate) - _game(clock, ends[j]) >= (queued + pre_delay) / 1000 * rates[j + 1]
        ):
            return j, pre_delay
    return len(steps) - 1, None
