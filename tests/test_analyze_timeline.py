from maavideo2copilot.analyze.deploy import Sample, find_cost_drops
from maavideo2copilot.analyze.pipeline import Scanned, speed_timeline
from maavideo2copilot.analyze.screen import Reading, Screen, SpeedIcon


def costs(*values, side=()) -> list[Sample]:
    return [Sample(i * 6, i * 0.2, Screen.BATTLE_SIDE if i in side else Screen.BATTLE, v) for i, v in enumerate(values)]


def drop_points(samples):
    return [(d.before.cost, d.after.cost) for d in find_cost_drops(samples)]


def test_deploy_cost_drop_is_found():
    assert drop_points(costs(16, 17, 18, 24, 24, 2, 2, 3, side=(3, 4))) == [(24, 2)]


def test_single_misread_low_or_high_is_not_a_drop():
    assert drop_points(costs(10, 11, 1, 11, 12)) == []
    assert drop_points(costs(10, 61, 11, 12)) == []


def test_unreadable_cost_is_skipped_and_back_to_back_drops_are_kept():
    assert drop_points(costs(20, None, 10, 3, 4)) == [(20, 10), (10, 3)]


def speeds(*items) -> list[Scanned]:
    """items：(倍速, 按钮是否可点)；None 表示没读到。"""
    return [
        Scanned(i * 6, i * 0.2, Reading(Screen.BATTLE, cost=10, speed=None if s is None else SpeedIcon(*s)))
        for i, s in enumerate(items)
    ]


def test_speed_toggle_ignores_dim_button_and_cursor_flicker():
    samples = speeds(
        (1, False),
        (1, False),
        None,  # 开局：按钮还是暗的，1 倍速
        (2, True),
        (1, True),
        (1, True),  # 点击时鼠标盖住箭头
        (2, True),
        (2, True),
        (2, True),
        (1, False),
        (1, False),  # 对局结束，按钮变暗
    )
    timeline = speed_timeline(samples)
    assert timeline.initial == 1
    assert [t.time for t in timeline.toggles] == [samples[6].time]


def test_speed_toggled_back_and_forth():
    timeline = speed_timeline(speeds((2, True), (2, True), (1, True), (1, True), (2, True), (2, True)))
    assert timeline.initial == 2
    assert [t.reading.speed.speed for t in timeline.toggles] == [1, 2]


def test_no_speed_reading():
    assert speed_timeline(speeds(None, None)) is None
