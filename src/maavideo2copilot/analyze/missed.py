"""漏认部署的检查：干员上场时“剩余可放置角色”会减少，减少的次数和认出来的部署对不上，就是漏认了部署（docs/analyze.md
的“不受支持的视频”）。代理指挥回放、剪掉拖卡过程的视频里没有拖卡界面，部署识别找不到这些部署，只有这项读数看得出来。"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from maavideo2copilot.analyze.admission import clock
from maavideo2copilot.draft import DEFAULT_THRESHOLDS
from maavideo2copilot.draft.compiler import uncertainty
from maavideo2copilot.observation import DeployEvent, UnitKind

# 相邻两次取值最多隔这么久（视频秒）。连续两次读到同一个数才算稳定，取得太密时一次误读会占满连续两次
_STEP = 0.5
_BEFORE, _AFTER = 2.5, 0.8  # 部署时刻最多比减少前最后一次读数早、比减少后第一次读数晚这么久（视频秒）
_ROUNDING = 1e-6  # 视频时间取到毫秒，相加减的浮点误差远小于它：比较时放宽这么多，恰好在界线上的算在内


@dataclass(frozen=True)
class Decrease:
    """“剩余可放置角色”两个稳定读数之间的一次减少。"""

    start: float  # 减少前最后一次稳定读数的视频时间
    end: float  # 减少后第一次读数的视频时间
    before: int
    after: int


@dataclass(frozen=True)
class DeployCheck:
    """减少和部署配对的结果。一次减少几个按几次算。"""

    matched: int  # 配上部署的减少次数
    gaps: tuple[tuple[Decrease, int], ...]  # 没配上的减少，以及各缺几次部署

    @property
    def missed(self) -> int:
        return sum(count for _, count in self.gaps)

    @property
    def problem(self) -> str | None:
        """漏认得太多、对局不受支持的原因；没有漏认、或者漏认的比认出来的少时为 None。"""
        if not self.missed or self.missed < self.matched:
            return None
        found = f"只有 {self.matched} 次对得上认出来的部署" if self.matched else "没有一次对得上认出来的部署"
        where = "、".join(clock(d.end) for d, _ in self.gaps)
        return (
            f"漏认了 {self.missed} 次部署：“剩余可放置角色”减少了 {self.matched + self.missed} 次，{found}"
            f"（对不上的在 {where}）。视频可能是代理指挥回放，或者拖卡过程被剪掉了，认不出部署的是谁、放在哪里"
        )


def check_deploys(reads: Iterable[tuple[float, int | None]], deployments: Sequence[DeployEvent]) -> DeployCheck:
    """reads 是对局里各扫描帧的（视频时间，“剩余可放置角色”），按时间排列，读不出时为 None。每次减少从早到晚各配一次
    部署，一次部署只用一次。关卡装置不参与，免得顶替真正漏认的干员；类别没定的、没有确认的部署都参与。"""
    free = sorted(e.video_time for e in deployments if not _device(e))
    matched, gaps = 0, []
    for d in _decreases(_spaced(reads)):
        count = d.before - d.after
        low, high = d.start - _BEFORE - _ROUNDING, d.end + _AFTER + _ROUNDING
        used = [t for t in free if low <= t <= high][:count]
        for t in used:
            free.remove(t)
        matched += len(used)
        if len(used) < count:
            gaps.append((d, count - len(used)))
    return DeployCheck(matched, tuple(gaps))


def _device(event: DeployEvent) -> bool:
    """确定是关卡装置的部署。"""
    if not event.kind or uncertainty(event.kind, DEFAULT_THRESHOLDS.other):
        return False
    return max(event.kind, key=lambda c: c.confidence).value == UnitKind.DEVICE


def _spaced(reads: Iterable[tuple[float, int | None]]) -> Iterable[tuple[float, int | None]]:
    """从扫描读数里取值：每次取离上一次取的不超过 _STEP 秒的最后一个；扫描帧之间隔得更久时取下一个。片尾剩下的一帧按
    同样的疏密取：再隔一帧仍不超过 _STEP 秒的，离上一次取的太近，不取。"""
    taken: float | None = None
    waiting: tuple[float, int | None] | None = None
    interval = 0.0  # 最近两张扫描帧的间隔

    def due(following: float) -> bool:
        """下一帧在 following 时，手上这一帧该不该取。"""
        return taken is None or following > taken + _STEP + _ROUNDING

    for read in reads:
        if waiting is not None:
            interval = read[0] - waiting[0]
            if due(read[0]):
                yield waiting
                taken = waiting[0]
        waiting = read
    if waiting is not None and due(waiting[0] + interval):
        yield waiting


def _decreases(reads: Iterable[tuple[float, int | None]]) -> Iterable[Decrease]:
    """连续两次读到同一个数才算稳定，单独一次误读不算；读不出的跳过，前后的读数接着比。"""
    stable: int | None = None
    previous: int | None = None
    last = first = 0.0  # 最后一次读到稳定值、第一次读到现在这个数的时刻
    for t, value in reads:
        if value is None:
            continue
        if value != previous:
            first = t
        elif value != stable:
            if stable is not None and value < stable:
                yield Decrease(last, first, stable, value)
            stable = value
        if value == stable:
            last = t
        previous = value
