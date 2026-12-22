"""技能用法的释放效果：MAA 按一次技能用法设定（skill_usage、skill_times）会怎样释放技能。草稿编译用 same_release 判断几种
可能的写法要不要问；评估按释放效果比较技能用法，只有列为待确认项的候选才用 same_release。"""

from typing import Any

from maavideo2copilot.draft.protocol import is_int

EVERY = "every"  # 好了就用：每次就绪都放
JUDGE = "judge"  # 自动判断使用时机（skill_usage 3）


def release_effect(usage: Any, times: Any) -> Any:
    """一次技能用法设定的释放：不自动是 0 次，好了就用是 EVERY，使用 X 次是 X（skill_times 默认 1），自动判断是 JUDGE。"""
    if not is_int(usage):
        return 0
    if usage == 1:
        return EVERY
    if usage == 3:
        return JUDGE
    if usage == 2:
        return times if is_int(times) and times >= 1 else 1
    return 0


def same_release(a: Any, b: Any) -> bool:
    """列候选时不区分的两种释放效果：取值相同，或者一边是好了就用、另一边释放至少两次（每次都即时的两次以上释放就写成
    好了就用）。不表示两种写法执行等效：打得慢一些时，好了就用可能多放一次。"""
    count = b if a == EVERY else a if b == EVERY else None
    return a == b or (is_int(count) and count >= 2)


def usage_for(releases: int) -> tuple[int, int | None]:
    """看到释放 releases 次时写的技能用法（skill_usage, skill_times）：每次释放都按即时处理，放过多次写好了就用，
    只放过一次写好了就用仅一次，没放过写不自动。"""
    return (1, None) if releases >= 2 else (2, 1) if releases == 1 else (0, None)
