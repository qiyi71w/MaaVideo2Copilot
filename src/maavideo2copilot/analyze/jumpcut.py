"""跳剪的弱依据：准入（admission.py）找出的连杀突变里，去掉能用技能释放或者召唤物、关卡装置被触发后消耗解释的；再从费用
读数里找技能、撤退返还、关卡机制都解释不了的费用跳涨。两种都不拒收，草稿在那个位置列核对型待确认项。判定只看已经识别出的
事件、费用步（gameclock.cost_steps）和突变前后画面上逐格的变化，可以用合成的序列和图像测试。

- 连杀的解释要有能定位的证据（见 explain_kill_jump）：
  - 技能释放：一次手动技能的释放（skills.py 的 SkillEvent.released，含只凭标记推断、要核对的释放）在突变前
    _RELEASE_BEFORE 游戏秒以内，最晚在突变后第一张画面之后 _RELEASE_LAG 秒（释放时刻取面板消失或读数变化，可能略晚）。
    自动触发的技能读不出释放时刻，不算。
  - 召唤物或关卡装置被触发后消耗：离场列表（leave.py）里有一个单位在突变后 _LEFT_WITHIN 秒内看出不在了，数据表明它
    离场时会造成伤害（Unit.leave_damage，例如棋子、自爆榴弹、Mon3tr），而且突变前后画面变化最大的格子就是它所在的格子
    或者紧挨着它（见 at_change）。离场原因（被触发后消耗、被击倒）是推断出来的，不算证据；附近只有不相干的离场时照样
    列出。不在离场列表里的单位（例如望的跟子：没有部署动作）和离场没看出来的单位都不算。
- 费用跳涨（见 cost_jumps）：相邻两次费用读数之间费用一次涨了至少 _COST_JUMP 点，比按游戏时钟应有的自然回费多出 1 点
  以上（回费的时刻可能落在两次读数之间），这一步里又没有自然回费以外的来源（gameclock.source_spans：部署、技能、给费
  技能状态不明、撤退返还、关卡机制）。费用到了上限时自然回费停住，读数也不再涨，这条依据不起作用。对局开头的淡入里
  费用可能读错（校准集 111996 第一个战斗帧把 10 读成 1），和准入一样，第一个战斗帧以后 _OPENING 秒以内开始的一步不看。
  后期变速分界附近说不准的一段时间（GameClock.unsure）里游戏时钟不可靠，应有的自然回费也算不准，这里的一步也不看。
  画面整体突变、费用又一次涨了 2 点以上的地方已经是强依据，准入时就拒收了，到不了这里。
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from maavideo2copilot.analyze.admission import clock, seconds
from maavideo2copilot.analyze.deploy import blurred, tile_boxes
from maavideo2copilot.analyze.gameclock import CostSource, CostStep
from maavideo2copilot.observation import Departure, GameClock, SkillEvent, SkillTrigger

Tile = tuple[int, int]

_RELEASE_BEFORE = 5.0  # 技能释放最早在突变前这么多游戏秒：大范围技能的伤害在释放后几秒内打出
_RELEASE_LAG = 0.5  # 技能释放最晚在突变后第一张画面之后这么久（视频秒）
# 离场最晚在突变后第一张画面之后这么久看出来（视频秒）：看离场大约每秒看一次格子（leave._PROBE_STEP）
_LEFT_WITHIN = 1.5
_NEAR = 1  # 变化最大的格子离单位所在的格子最多这么多格（横竖斜都算）
_OPENING = 0.5  # 对局开头的淡入（同 admission._MARGIN）
_COST_JUMP = 2  # 费用一次至少涨这么多点才算跳涨（同 admission._HUD_JUMP）


def explain_kill_jump(
    start: float,
    end: float,
    game: GameClock,
    skill_events: Sequence[SkillEvent],
    departures: Sequence[Departure],
    leave_damage: Callable[[int], bool],
    at_change: Callable[[int], bool],
) -> str | None:
    """视频时间 start、end 两张画面之间的连杀能用什么解释（给用户看的说明），解释不了时为 None。game 是游戏时钟，
    leave_damage(d)：第 d 次部署的单位离场时会造成伤害；at_change(d)：突变前后画面变化最大的地方在第 d 次部署的单位
    那里（见 at_change）。"""
    for e in skill_events:
        if e.trigger != SkillTrigger.MANUAL or e.released is None:
            continue
        if e.released <= end + _RELEASE_LAG and game.at(start) - game.at(e.released) <= _RELEASE_BEFORE:
            return f"第 {e.deploy + 1} 次部署的单位 {clock(e.released)} 释放了技能"
    for x in departures:
        if end <= x.video_time <= end + _LEFT_WITHIN and leave_damage(x.deploy) and at_change(x.deploy):
            return f"第 {x.deploy + 1} 次部署的单位在画面变化最大的地方离场，它离场时会造成伤害"
    return None


def tile_changes(
    before: np.ndarray, after: np.ndarray, normal: Mapping[Tile, tuple[float, float]]
) -> dict[Tile, float]:
    """两张常规机位画面（同一视角，normal 是投影格心）上各格的平均灰度变化，比较区域同部署识别（deploy.tile_boxes）。"""
    diff = np.abs(blurred(before) - blurred(after))
    return {t: float(diff[box].mean()) for t, box in tile_boxes(normal, before.shape).items()}


def at_change(changes: Mapping[Tile, float], tile: Tile) -> bool:
    """各格的变化 changes（见 tile_changes）里变化最大的格子就是 tile，或者紧挨着它（_NEAR）。"""
    if not changes:
        return False
    peak = max(changes, key=lambda t: changes[t])
    return max(abs(peak[0] - tile[0]), abs(peak[1] - tile[1])) <= _NEAR


def cost_jumps(steps: Sequence[CostStep], game: GameClock) -> list[CostStep]:
    """解释不了的费用跳涨（见模块说明）。steps 是 gameclock.cost_steps 按游戏时钟 game（已按后期变速换算，从对局第一个
    战斗帧开始）算出的结果。"""
    return [
        s
        for s in steps
        if seconds(s.start - game.times[0]) > _OPENING
        and game.error(s.start) is None
        and game.error(s.end) is None
        and s.after - s.before >= _COST_JUMP
        and s.after - s.before > s.regen + 1
        and not s.sources - {CostSource.REGEN}
    ]
