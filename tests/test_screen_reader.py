"""画面状态与 HUD 读数：用按裁图尺寸作答的假文字识别，测试击杀数读不成“数字/数字”时的补读、费用的读取位置（扫描
合成的画面序列，按对局选位置）、开战前画面的按钮、拖卡界面的页签、剩余可放置角色；用合成的职业图标模板测试待部署区
卡片和信息面板上的召唤物图标；用合成的识别概率测试只认数字的解码。"""

import cv2
import numpy as np
import pytest

from maavideo2copilot.analyze import ocr, screen
from maavideo2copilot.analyze.admission import admit, split_battles
from maavideo2copilot.analyze.deploy import Sample, card_change, find_cost_drops
from maavideo2copilot.analyze.ocr import Text, decode, decode_number
from maavideo2copilot.analyze.pipeline import admission_frames, scan
from maavideo2copilot.analyze.screen import (
    BATTLE_SCREENS,
    DRONE,
    Card,
    RoleIcons,
    Screen,
    ScreenReader,
    without_lost_signs,
)
from maavideo2copilot.analyze.video import UnsupportedVideo


class NoIcons:
    """画面上没有待部署区卡片，信息面板上的图标也认不出。"""

    def cards(self, frame):
        return []

    def panel(self, frame):
        return None


NO_ICONS = NoIcons()


def size(region, pad=0):
    x0, y0, x1, y1 = region
    return (y1 - y0 + 2 * pad, x1 - x0 + 2 * pad)


class FakeOcr:
    """费用读成 10；击杀数原样识别读成 plain，补边后读成 padded；其他区域什么都读不出。"""

    def __init__(self, plain, padded):
        self.answers = {
            size(screen.COST_REGION): "10",
            size(screen.KILLS_REGION): plain,
            size(screen.KILLS_REGION, screen._KILLS_PAD): padded,
        }
        self.kills_reads = 0

    def __call__(self, image, digits=False):
        text = self.answers.get(image.shape[:2], "")
        self.kills_reads += image.shape[:2] in (size(screen.KILLS_REGION), size(screen.KILLS_REGION, screen._KILLS_PAD))
        return Text(text, 0.95)


FRAME = np.zeros((720, 1280, 3), np.uint8)


def test_kills_with_the_slash_misread_as_one_are_read_again_with_a_border():
    reading = ScreenReader(FakeOcr("017", "0/7"), elite_icons=None, role_icons=NO_ICONS).read(FRAME)
    assert (reading.screen, reading.kills) == (Screen.BATTLE, 0)


def test_kills_read_on_the_first_try_are_not_read_again():
    ocr = FakeOcr("3/7", "8/7")
    reading = ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS).read(FRAME)
    assert (reading.screen, reading.kills, ocr.kills_reads) == (Screen.BATTLE, 3, 1)


# ---- 目标生命 ----


def life_frame(digit, colour=(90, 90, 230), icon=True):
    """顶栏：白色的塔图标，右侧 colour（BGR）颜色的数字；下面有一条红色横幅（“演习中”），不该当成数字。"""
    frame = np.full((720, 1280, 3), 50, np.uint8)
    if icon:
        frame[8:42, 680:706] = 255
    cv2.putText(frame, digit, (742, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    frame[44:58, 480:800] = (10, 10, 130)
    return frame


@pytest.mark.parametrize(
    ("frame", "text", "life"),
    [
        (life_frame("3"), "3", 3),
        (life_frame("l"), "", 1),  # 一竖：文字识别常读不出单独一个“1”，按窄长的形状认
        (life_frame("3"), "", None),
        (life_frame("3", colour=(230, 230, 230)), "3", None),  # 不是红色
        (life_frame("3", icon=False), "3", None),
    ],
    ids=["digit", "lone-one", "unread", "not-red", "no-icon"],
)
def test_life_is_the_red_number_right_of_the_tower_icon(frame, text, life):
    reader = ScreenReader(lambda image, digits=False: Text(text, 0.9), elite_icons=None, role_icons=NO_ICONS)
    assert reader.life(frame) == life


# ---- 费用 ----


def rows_frame():
    """右下角费用一带每一行的灰度是行号减 400，假文字识别按裁图左上角的灰度认出裁的是哪个位置。"""
    frame = FRAME.copy()
    frame[480:570, 1180:1280] = np.arange(80, 170, dtype=np.uint8)[:, None, None]
    return frame


UPPER, LOWER = (screen.COST_REGIONS[k][1] - 400 for k in (0, 1))


class CostOcr:
    """击杀数读成 0/7；费用只在只认数字时作答。answers 依次是每一帧的 {裁图位置: (文字, 把握)}，读完低的位置换下一帧。"""

    def __init__(self, *answers):
        self.answers = list(answers)

    def __call__(self, image, digits=False):
        if image.shape[:2] == size(screen.KILLS_REGION):
            return Text("0/7", 0.95)
        if not digits or image.shape[:2] != size(screen.COST_REGION):
            return Text("", 0.0)
        where = int(image[0, 0, 0])
        text, score = self.answers[0][where]
        if where == LOWER:
            self.answers.pop(0)
        return Text(text, score)


def test_a_single_zero_on_a_lower_cost_counter_is_read_as_a_battle_screen():
    # 96961 开局：费用一带比常见位置低，常见位置上“0”只露出上半截，读不出；低一些的位置读得出
    ocr = CostOcr({UPPER: ("0", 0.34), LOWER: ("0", 0.94)})
    reading = ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS).read(rows_frame())
    assert (reading.screen, reading.cost) == (Screen.BATTLE, 0)


def test_cost_is_read_where_this_video_shows_it_so_eleven_is_not_taken_for_one():
    # 86339：常见位置把“11”读成“1”，会被当成一次费用骤降；这个视频里低一些的位置一直更有把握
    ocr = CostOcr(
        {UPPER: ("12", 0.97), LOWER: ("12", 0.99)},
        {UPPER: ("1", 0.92), LOWER: ("11", 0.99)},
        {UPPER: ("12", 0.97), LOWER: ("12", 0.99)},
    )
    reader = ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS)
    assert [reader.cost(rows_frame()) for _ in range(3)] == [12, 11, 12]


def test_the_usual_cost_position_wins_on_videos_that_show_it_there():
    # 常见位置的视频：低一些的位置裁掉数字上半截，偶尔读成别的数，也不用它；常见位置这一帧读不出时宁可读不出
    ocr = CostOcr(
        {UPPER: ("11", 0.95), LOWER: ("1", 0.90)},
        {UPPER: ("8", 0.99), LOWER: ("89", 0.88)},
        {UPPER: ("8", 0.40), LOWER: ("87", 0.94)},
    )
    reader = ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS)
    assert [reader.cost(rows_frame()) for _ in range(3)] == [11, 8, None]


class ScriptOcr:
    """按 now（这一帧的剧本）作答：标题区读成 now["title"]，标题上方的“OPERATION”一行读成 now["operation"]，击杀数读成
    now["kills"]，只认数字时两个费用位置读成 now[UPPER]、now[LOWER]（文字, 把握）；剧本里没有的读不出。"""

    def __init__(self):
        self.now = {}

    def __call__(self, image, digits=False):
        shape = image.shape[:2]
        if shape == size(screen.TITLE_REGION):
            return Text(self.now.get("title", ""), 0.95)
        if shape == size(screen.OPERATION_REGION):
            return Text(self.now.get("operation", ""), 0.95)
        if shape == size(screen.KILLS_REGION):
            return Text(self.now.get("kills", ""), 0.95)
        if digits and shape == size(screen.COST_REGION):
            return Text(*self.now.get(int(image[0, 0, 0]), ("", 0.0)))
        return Text("", 0.0)


class ScriptVideo:
    """5 帧/秒的扫描帧，每一帧先把剧本交给假识别，再交出画面。"""

    fps = 5.0

    def __init__(self, ocr, script):
        self.ocr, self.script = ocr, script
        self.frame_count = len(script)

    def time(self, index):
        return round(index / self.fps, 3)

    def scan(self, step):
        for i, now in enumerate(self.script):
            self.ocr.now = now
            yield i, rows_frame(), 1.0


def scanned(script):
    """扫描剧本：(扫描结果, 切出的对局)。"""
    ocr = ScriptOcr()
    samples = scan(ScriptVideo(ocr, script), ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS))
    return samples, split_battles(admission_frames(samples))


def battle_costs(samples, battle):
    return [s.reading.cost for s in samples[battle.first : battle.end + 1]]


def cost_drops(samples, battle):
    part = [
        Sample(s.index, s.time, s.reading.screen, s.reading.cost)
        for s in samples[battle.first : battle.end + 1]
        if s.reading.screen in BATTLE_SCREENS
    ]
    return [(d.before.cost, d.after.cost) for d in find_cost_drops(part)]


OPENING = [{"title": "1-7"}] * 2  # 开场转场上的关卡标题
# 前一个对局：费用在低一些的位置，常见位置把“11”读成“1”；20 帧（4 秒），超过开场标题叠在战斗画面上的时长
LOW = {UPPER: ("1", 0.90), LOWER: ("11", 0.99)}
FIRST = [{**LOW, "kills": "0/7"}] + [{**LOW, "kills": "3/7"}] * 19
# 后一个对局：费用在常见位置，开头真实的费用是 11 → 8（一次部署）；低一些的位置裁掉数字上半截，读成 8、87
SECOND = [
    {UPPER: ("11", 0.97), LOWER: ("8", 0.95), "kills": "0/7"},
    {UPPER: ("8", 0.99), LOWER: ("8", 0.96), "kills": "0/7"},
    {UPPER: ("8", 0.99), LOWER: ("8", 0.96), "kills": "0/7"},
    {"title": "1-7", UPPER: ("8", 0.99), LOWER: ("87", 0.94), "kills": "0/7"},
] + [{UPPER: ("8", 0.98), LOWER: ("87", 0.93), "kills": "0/7"}] * 6


@pytest.mark.parametrize("between", [OPENING, []], ids=["after-a-transition", "title-after-the-first-battle-frames"])
def test_each_battle_reads_cost_where_it_shows_it(between):
    # 一个文件里拼着两种录屏布局的对局，后一个对局的读数和单独分析后一个对局一样。两个对局之间可能隔着开场转场，也可能
    # 直接剪在一起、后一个对局的战斗画面比标题早几帧（准入把后一个对局的起点回溯到这些帧），开头的费用骤降不能读丢
    alone, (only,) = scanned(SECOND)
    assert battle_costs(alone, only)[:3] == [11, 8, 8]
    assert cost_drops(alone, only) == [(11, 8)]
    samples, (_, second) = scanned(OPENING + FIRST + between + SECOND)
    assert samples[second.first].index == len(OPENING + FIRST + between)
    assert battle_costs(samples, second) == battle_costs(alone, only)
    assert cost_drops(samples, second) == [(11, 8)]


def test_frames_that_become_battle_after_the_cost_revote_have_view_thumbs():
    # 前一个对局费用只在低一些的位置读得出、票数多；后一个对局只在常见位置读得出。扫描时后一个对局按前一个对局的位置读
    # 不出费用，分局重算后才是战斗画面：这些帧也要有比较视角用的缩略图，其他画面没有
    first = [{LOWER: ("11", 0.99), "kills": "0/7"}] + [{LOWER: ("11", 0.99), "kills": "3/7"}] * 19
    second = [{UPPER: ("8", 0.99), "kills": "0/7"}] * 10
    samples, (_, battle) = scanned(OPENING + first + OPENING + second)
    part = samples[battle.first : battle.end + 1]
    assert [s.reading.screen for s in part] == [Screen.BATTLE] * len(second)
    assert all(s.thumb is not None for s in part)
    assert all(s.thumb is None for s in samples if s.reading.screen != Screen.BATTLE)


@pytest.mark.parametrize("kills", ["0/7", ""], ids=["kills-zero", "kills-unread"])
def test_a_title_read_in_mid_battle_keeps_the_cost_position(kills):
    # 对局中途在画面中央误读出一个关卡代号，那一帧击杀数是 0（还没打倒敌人）或读不出；之后两帧常见位置的把握略高。
    # 仍是同一个对局，费用仍按这个对局一直更有把握的位置读
    battle_kills = "0/7" if kills else "3/7"
    battle = [{**LOW, "kills": "0/7"}] + [{**LOW, "kills": battle_kills}] * 19
    stray = {"title": "1-7", UPPER: ("1", 0.90), LOWER: ("11", 0.94), "kills": kills}
    after = [{UPPER: ("1", 0.95), LOWER: ("11", 0.94), "kills": battle_kills}] * 2
    samples, battles = scanned(OPENING + battle + [stray] + after)
    assert len(battles) == 1
    assert [s.reading.cost for s in samples[-2:]] == [11, 11]


PARADOX = {"title": "悖论模拟", "operation": "OPERATION"}  # 悖论模拟的开场标题
BATTLE = {UPPER: ("10", 0.97), LOWER: ("10", 0.95)}


@pytest.mark.parametrize(
    "title", [PARADOX, {"title": "悖论模拟丶", "operation": "0PERATIONT"}], ids=["clean", "with-clutter"]
)
def test_paradox_simulation_title_is_an_opening_title(title):
    # 悖论模拟的开场标题“悖论模拟”还叠在战场上时就部署了：击杀数是 0，第一个战斗帧上检测到 1 名干员，照样受支持
    battle = {**BATTLE, "kills": "0/31"}
    samples, (battle_span,) = scanned([title] * 5 + [{**battle, **title}] * 5 + [battle] * 20)
    assert {s.title for s in samples[:10]} == {screen.PARADOX_TITLE}
    assert admit(admission_frames(samples), lambda k: 1) == battle_span


SUBTITLE = {"title": "悖论模拟攻略"}  # 后期加在画面中央的字幕，上面没有“OPERATION”一行


def test_paradox_subtitle_without_the_opening_layout_does_not_prove_the_opening():
    # 从战斗中途剪起：第一个战斗帧击杀数读成 0、检测到 1 个框，画面中央只有字幕
    samples, _ = scanned([{**BATTLE, **SUBTITLE, "kills": "0/31"}] * 3 + [{**BATTLE, "kills": "5/31"}] * 20)
    assert {s.title for s in samples} == {None}
    with pytest.raises(UnsupportedVideo, match="场上检测到 1 名干员"):
        admit(admission_frames(samples), lambda k: 1)


def test_paradox_subtitle_in_mid_battle_does_not_split_the_battle():
    # 击杀数依次读成 10、0、10，只有读成 0 的那一帧出现字幕
    battle = [{**BATTLE, "kills": "0/31"}] + [{**BATTLE, "kills": "10/31"}] * 20
    stray = {**BATTLE, **SUBTITLE, "kills": "0/31"}
    _, battles = scanned(OPENING + battle + [stray] + [{**BATTLE, "kills": "10/31"}] * 3)
    assert len(battles) == 1


def test_digit_only_decoding_reads_a_lone_zero_but_not_noise():
    chars = ["", "0", "O", "。", "1"]
    lone_zero = np.array([[0.9, 0.05, 0.05, 0, 0], [0.05, 0.4, 0.5, 0.05, 0], [0.9, 0.05, 0.05, 0, 0]])
    assert decode(lone_zero, chars).text == "O"
    zero = decode(lone_zero, chars, [1, 4])
    assert zero.text == "0" and zero.score > 0.85
    # 被遮住的费用：把握分散在各种字符上，只认数字也读不出有把握的数
    noise = np.array([[0.9, 0.05, 0.05, 0, 0], [0.05, 0.3, 0.1, 0.25, 0.3], [0.9, 0.05, 0.05, 0, 0]])
    assert decode(noise, chars, [1, 4]).score < 0.5


# ---- 负数费用 ----

NUMBER_CHARS = ["", "-", "5", "1"]  # 空白、负号和两个数字
BLANK = [0.97, 0.01, 0.01, 0.01]
FIVE = [0.01, 0.0, 0.99, 0.0]


def number(minus_step):
    return decode_number(np.array([BLANK, minus_step, BLANK, FIVE, BLANK]), NUMBER_CHARS, [2, 3], 1)


def test_a_minus_sign_right_before_the_digits_is_read():
    assert number([0.02, 0.97, 0.0, 0.01]).text == "-5"
    assert number(BLANK).text == "5"


def test_a_faint_dash_before_the_digits_is_not_a_minus_sign():
    # 背景纹理、UI 线条读成负号时把握不高：只认负号很有把握的
    faint = number([0.4, 0.6, 0.0, 0.0])
    assert (faint.text, faint.score) == ("5", 0.99)


def test_a_minus_sign_that_the_digits_disagree_with_is_unreadable():
    # 只认数字时这一步读成“1”（“15”），允许负号时读成“-5”：读不出符号，按读不出处理
    disagree = number([0.02, 0.93, 0.0, 0.05])
    assert decode(np.array([BLANK, [0.02, 0.93, 0.0, 0.05], BLANK, FIVE, BLANK]), NUMBER_CHARS, [2, 3]).text == "15"
    assert disagree.score == 0.0


def test_a_negative_cost_is_read_as_a_negative_number():
    # 110189：伊内丝放下后费用栏显示“−5”
    ocr = CostOcr({UPPER: ("-5", 0.99), LOWER: ("", 0.0)})
    reading = ScreenReader(ocr, elite_icons=None, role_icons=NO_ICONS).read(rows_frame())
    assert (reading.screen, reading.cost) == (Screen.BATTLE, -5)


def costs_script(*values):
    """开场转场之后的战斗画面：常见位置的费用依次读成 values，低一些的位置读不出，击杀数一直是 0/7。"""
    return OPENING + [{UPPER: (v, 0.99), "kills": "0/7"} for v in values]


def battle_drops(samples, battle):
    return find_cost_drops(
        [
            Sample(s.index, s.time, s.reading.screen, s.reading.cost)
            for s in samples[battle.first : battle.end + 1]
            if s.reading.screen in BATTLE_SCREENS
        ]
    )


# 110189：费用 4 时放下伊内丝，费用降到 −5；撤下她返还 4 点，回到 −1；之后自然回费到 −1、0、1、2
INES = ["4"] * 5 + ["-5"] * 5 + ["-1"] * 3 + ["0"] * 3 + ["1"] * 3 + ["2"] * 3


def test_negative_to_negative_and_negative_to_positive_changes_are_not_cost_drops():
    samples, (battle,) = scanned(costs_script(*INES))
    assert [(d.before.cost, d.after.cost) for d in battle_drops(samples, battle)] == [(4, -5)]


def test_the_refund_on_a_negative_cost_matches_half_of_the_signed_drop():
    samples, (battle,) = scanned(costs_script(*INES))
    (drop,) = battle_drops(samples, battle)
    assert drop.amount == 9
    refund = next(s.reading.cost for s in samples if s.index > drop.after.index and s.reading.cost != -5) - (-5)
    assert refund == drop.amount // 2


def test_a_reading_that_lost_its_minus_sign_is_unreadable():
    # 伊内丝放下后有一帧没读出负号：“5”夹在 −5 之间，不能让骤降当成没有持续的误读
    samples, (battle,) = scanned(costs_script(*(["4"] * 5 + ["-5", "5", "-5", "-5", "-5"] + ["-1"] * 5)))
    lost = samples[len(OPENING) + 6]
    assert (lost.reading.screen, lost.reading.cost) == (Screen.BATTLE, None)
    assert [(d.before.cost, d.after.cost) for d in battle_drops(samples, battle)] == [(4, -5)]


@pytest.mark.parametrize(
    ("costs", "kept"),
    [
        ([-5, 5, -1], [-5, None, -1]),
        ([-5, 3, 3, -1], [-5, 3, 3, -1]),  # 连续两次正数：费用真的回到了正数
        ([-1, 0, 1, -8], [-1, 0, 1, -8]),  # 读到了 0：费用真的回到过正数，之后又部署了一次
        ([-5, 7, -5], [-5, 7, -5]),  # 添上负号也接不上前后，是别的误读，交给骤降的误读规则
        ([4, 5, -5], [4, 5, -5]),  # 一边不是负数，不算夹在中间
        ([-5, None, 5, None, -5], [-5, None, 5, None, -5]),  # 隔着读不出的帧，不算紧挨
    ],
)
def test_only_an_isolated_positive_reading_between_negative_ones_loses_its_value(costs, kept):
    assert without_lost_signs(costs) == kept


def test_a_real_jump_from_negative_to_positive_keeps_the_positive_readings():
    # 费用从 −5 真的涨到 3（例如关卡机制给费），两帧以后部署降到 −1：保留 3，降幅 4
    samples, (battle,) = scanned(costs_script(*(["-5"] * 5 + ["3"] * 2 + ["-1"] * 5)))
    assert [(d.before.cost, d.after.cost, d.amount) for d in battle_drops(samples, battle)] == [(3, -1, 4)]


def test_a_battle_after_one_that_ended_with_a_negative_cost_is_read_as_if_alone():
    second = [{"title": "1-7"}] * 2 + [{UPPER: (v, 0.99), "kills": "0/7"} for v in ["4"] * 5 + ["-5"] * 5]
    samples, (_, battle) = scanned(costs_script(*(["3"] * 10 + ["-1"] * 10)) + [{}] * 10 + second)
    assert [(d.before.cost, d.after.cost, d.amount) for d in battle_drops(samples, battle)] == [(4, -5, 9)]


class ChangeVideo(ScriptVideo):
    """剧本里可以写这一帧的整体差异分数（"change"），没写的是正常画面的 2.0。"""

    def scan(self, step):
        for i, now in enumerate(self.script):
            self.ocr.now = now
            yield i, rows_frame(), now.get("change", 2.0)


def test_a_jump_cut_from_a_negative_to_a_positive_cost_is_rejected():
    # 画面整体突变的同时费用从 −5 变成 3，击杀数不变，附近没有暂停和拖卡：费用这条强依据仍然起作用
    script = costs_script(*(["-5"] * 25 + ["3"] * 16 + ["-1"] * 10))
    script[len(OPENING) + 25] = {**script[len(OPENING) + 25], "change": 12.0}
    fake = ScriptOcr()
    samples = scan(ChangeVideo(fake, script), ScreenReader(fake, elite_icons=None, role_icons=NO_ICONS))
    with pytest.raises(UnsupportedVideo, match="费用从 -5 变成 3"):
        admit(admission_frames(samples), lambda k: 0)


LINE_CHARS = ["", "-", "5", "1", "一"]  # 空白、负号、两个数字和别的横线
LINE_BLANK = [0.97, 0.01, 0.01, 0.005, 0.005]
LINE_FIVE = [0.005, 0.0, 0.99, 0.005, 0.0]


def test_a_background_line_far_from_the_digits_is_not_a_minus_sign():
    # 模型在那一步读成别的横线，离数字又隔着好几个空白步：只在负号和数字之间比较时负号的把握再高也不算
    line = [0.001, 0.09, 0.0005, 0.0005, 0.908]
    probs = np.array([LINE_BLANK, line, *[LINE_BLANK] * 4, LINE_FIVE, LINE_BLANK])
    assert decode_number(probs, LINE_CHARS, [2, 3], 1).text == "5"


def test_a_faint_leading_digit_read_as_a_line_keeps_the_positive_reading():
    # 两位数 15 的首位读得淡，模型在那一步读成“一”：不是负号，仍读成 15，不按读不出处理
    probs = np.array([LINE_BLANK, [0.001, 0.09, 0.0, 0.004, 0.905], LINE_BLANK, LINE_FIVE, LINE_BLANK])
    text = decode_number(probs, LINE_CHARS, [2, 3], 1)
    assert text.text == "15" and text.score >= screen._MIN_SCORE


def test_a_minus_sign_too_far_from_the_digits_is_not_read():
    probs = np.array([BLANK, [0.02, 0.97, 0.0, 0.01], *[BLANK] * (ocr._MINUS_GAP + 1), FIVE, BLANK])
    assert decode_number(probs, NUMBER_CHARS, [2, 3], 1).text == "5"


def name_strip(*blocks, dot=None):
    """合成的干员名裁图（32×240，黑底）：blocks 是白字所占的列范围 (x0, x1)，含两端；dot 是暗淡的小点的起始列。"""
    image = np.zeros((32, 240, 3), np.uint8)
    for x0, x1 in blocks:
        image[8:25, x0 : x1 + 1] = 255
    if dot is not None:
        image[15:18, dot : dot + 3] = 120  # 点又小又暗，算不上文字列
    return image


def test_a_name_split_by_a_dot_is_read_whole():
    """“凯尔希·思衡托”：点两边的两段字相差 20 列，要连成一个名字。"""
    text = screen.leading_text(name_strip((7, 58), (78, 125), dot=66))
    assert text.shape[1] == (125 + 1 + screen._TEXT_PAD) - (7 - screen._TEXT_PAD)


def test_another_element_right_of_the_name_is_left_out():
    """名字右边没有点、相差 24 列的另一块亮色（评估视频里“煌”右边的亮色就隔这么远）不算名字。"""
    text = screen.leading_text(name_strip((7, 30), (54, 140)))
    assert text.shape[1] == (30 + 1 + screen._TEXT_PAD) - (7 - screen._TEXT_PAD)


# 合成的信息面板（常见布局的位置，整体下移 dy 像素）：白色块依次是职业图标、名字、等级、技能页签、技能名、技能标签。
# 名字和技能名涂成约定的灰度，假文字识别按裁图里这两块露出了几行作答：露全了读出整个名字，只露出一部分读出半个。
NAME_SHADE, SKILL_SHADE = 240, 230
NAME_ROWS, SKILL_ROWS = (188, 206), (418, 432)


def panel_frame(dy, skill=True):
    img = np.zeros((720, 1280, 3), np.uint8)
    blocks = [
        ((100, 165), (20, 80), 255),  # 职业图标
        (NAME_ROWS, (15, 60), NAME_SHADE),
        ((217, 242), (60, 110), 255),  # 等级
        ((385, 399), (100, 140), 255),  # 技能页签
        *([(SKILL_ROWS, (100, 200), SKILL_SHADE)] if skill else []),
        ((446, 459), (100, 220), 255),  # 技能标签
    ]
    for (y0, y1), (x0, x1), shade in blocks:
        img[y0 + dy : y1 + dy + 1, x0 : x1 + 1] = shade
    return img


class PanelOcr:
    def __call__(self, image):
        for shade, (y0, y1), whole, part in (
            (NAME_SHADE, NAME_ROWS, "冻河", "冻"),
            (SKILL_SHADE, SKILL_ROWS, "寒潮", "寒"),
        ):
            shown = int((image[..., 0] == shade).any(axis=1).sum())
            if shown:
                return Text(whole if shown == y1 - y0 + 1 else part, 0.99)
        return Text("", 0.0)


@pytest.mark.parametrize("dy", range(16))
def test_name_and_skill_are_read_where_the_panel_actually_is(dy):
    """有些视频的面板整体偏低：读取区域跟着名字行和技能名行走，名字和技能名都读全。"""
    reader = ScreenReader(PanelOcr(), elite_icons=lambda frame: (), role_icons=NO_ICONS)
    panel = reader.panel(panel_frame(dy))
    assert (panel.name.text, panel.skill.text) == ("冻河", "寒潮")
    x0, y0, x1, y1 = screen.PANEL_NAME_REGION
    assert panel.name_region == (x0, y0 + dy, x1, y1 + dy)
    x0, y0, x1, y1 = screen.PANEL_SKILL_REGION
    assert panel.skill_region == (x0, y0 + dy, x1, y1 + dy)


def test_a_bright_portrait_right_of_the_name_does_not_hide_the_name_line():
    """点开场上干员时面板右边是不变暗的立绘：亮色占满名字那几行的右半边，名字行仍按名字本身找，名字读全。"""
    dy = 15  # 面板偏低的布局：固定区域只裁到名字的上半截
    img = panel_frame(dy)
    img[176:229, 150:251] = 255  # 立绘上的白色头发
    panel = ScreenReader(PanelOcr(), elite_icons=lambda frame: (), role_icons=NO_ICONS).panel(img)
    assert panel.name.text == "冻河"


def test_fixed_regions_are_used_when_no_text_line_is_found():
    reader = ScreenReader(PanelOcr(), elite_icons=lambda frame: (), role_icons=NO_ICONS)
    panel = reader.panel(FRAME)
    assert (panel.name, panel.skill) == (None, None)
    assert (panel.name_region, panel.skill_region) == (screen.PANEL_NAME_REGION, screen.PANEL_SKILL_REGION)


def test_skill_tags_are_not_taken_for_the_skill_name():
    # 读不出技能名、只有下面的技能标签：技能名退回固定区域，不跟着标签走
    reader = ScreenReader(PanelOcr(), elite_icons=lambda frame: (), role_icons=NO_ICONS)
    panel = reader.panel(panel_frame(0, skill=False))
    assert panel.skill_region == screen.PANEL_SKILL_REGION


class ButtonOcr:
    """开战前画面右下角的按钮读成 button，关卡详情的代号一行读成 code、关卡名读成 name，其他区域什么都读不出。"""

    def __init__(self, button, code="", name=""):
        self.answers = {
            size(screen.START_BUTTON_REGION): button,
            size(screen.PRE_BATTLE_CODE_REGION): code,
            size(screen.PRE_BATTLE_NAME_REGION): name,
        }

    def __call__(self, image, digits=False):
        return Text(self.answers.get(image.shape[:2], ""), 0.95)


@pytest.mark.parametrize("button", ["开始突袭", "开始行动"])
def test_pre_battle_screen_reads_its_start_button(button):
    reading = ScreenReader(ButtonOcr(button), elite_icons=None, role_icons=NO_ICONS).read(FRAME)
    assert (reading.screen, reading.start_button) == (Screen.PRE_BATTLE, button)


def test_pre_battle_screen_reads_the_stage_it_shows():
    reading = ScreenReader(
        ButtonOcr("开始突袭", "容peration ds—ex-4", " 硬纸箱 "), elite_icons=None, role_icons=NO_ICONS
    ).read(FRAME)
    assert (reading.pre_battle_code, reading.pre_battle_name) == ("容PERATIONDS-EX-4", "硬纸箱")


def test_pre_battle_screen_without_readable_stage_has_none():
    reading = ScreenReader(ButtonOcr("开始突袭"), elite_icons=None, role_icons=NO_ICONS).read(FRAME)
    assert (reading.pre_battle_code, reading.pre_battle_name) == (None, None)


def test_other_text_in_the_button_corner_is_not_a_pre_battle_screen():
    reading = ScreenReader(ButtonOcr("我", "OPERATIONDS-EX-4", "硬纸箱"), elite_icons=None, role_icons=NO_ICONS).read(
        FRAME
    )
    assert (reading.screen, reading.start_button, reading.pre_battle_code) == (Screen.TRANSITION, None, None)


# ---- 拖卡界面和剩余可放置角色 ----


class BattleOcr:
    """战斗画面：费用 10、击杀数 0/7，信息面板的页签读成 tabs，“剩余可放置角色”一行读成 remaining。"""

    def __init__(self, tabs="", remaining=""):
        self.answers = {
            size(screen.COST_REGION): "10",
            size(screen.KILLS_REGION): "0/7",
            size(screen.PANEL_TABS_REGION): tabs,
            size(screen.REMAINING_REGIONS[0]): remaining,
        }

    def __call__(self, image, digits=False):
        return Text(self.answers.get(image.shape[:2], ""), 0.95)


@pytest.mark.parametrize(("tabs", "side"), [("特性", True), ("特性 天赋", True), ("技能", True), ("", False)])
def test_a_panel_with_only_the_trait_tab_is_a_drag_screen(tabs, side):
    reading = ScreenReader(BattleOcr(tabs), elite_icons=None, role_icons=NO_ICONS).read(FRAME)
    assert reading.screen == (Screen.BATTLE_SIDE if side else Screen.BATTLE)


@pytest.mark.parametrize(
    ("text", "remaining"), [("剩余可放置角色：7", 7), ("剩杀可放置角色.8", 8), ("剩余可放置角色：", None), ("17", None)]
)
def test_remaining_deployable_count_is_read_on_battle_screens(text, remaining):
    for tabs in ("", "特性"):
        reading = ScreenReader(BattleOcr(tabs, text), elite_icons=None, role_icons=NO_ICONS).read(FRAME)
        assert reading.remaining == remaining


class RemainingOcr:
    """“剩余可放置角色”按裁图的上沿作答：画面右下角每一行的灰度是行号减 400，裁图左上角的灰度就是上沿减 400。"""

    def __init__(self, answers):
        self.answers = {top - 400: answer for top, answer in answers.items()}

    def __call__(self, image, digits=False):
        return Text(*self.answers.get(int(image[0, 0, 0]), ("", 0.0)))


def remaining_frame():
    frame = FRAME.copy()
    frame[500:620, 1040:1280] = np.arange(100, 220, dtype=np.uint8)[:, None, None]
    return frame


# “剩余可放置角色”一行字的下沿在不同视频里分别在 570、581、585，各裁一行（下沿往上 25 行起）：三个位置的上沿
TOPS = (545, 556, 560)


def row(n):
    """读出数字 n 的一行“剩余可放置角色”。"""
    return f"剩余可放置角色：{n}"


@pytest.mark.parametrize(
    ("answers", "remaining"),
    [
        # 字的下沿在 570：最下面的位置只裁到字的下半截，“6”读成“8”，把握低一些（111915 的 4K 版本）
        ({TOPS[0]: ("剩余可放置角色：6", 0.97), TOPS[2]: ("剩余可放置角色.8", 0.86)}, 6),
        # 字的下沿在 585（费用低 16 像素的布局）：上面的位置裁到别的东西，读不出数字
        ({TOPS[0]: ("剩余可放置角", 0.90), TOPS[2]: ("剩余可放置角色：4", 0.95)}, 4),
        # 只有一个位置读得出：三个位置每个都要读到
        ({TOPS[0]: (row(7), 0.90)}, 7),
        ({TOPS[1]: (row(5), 0.90)}, 5),
        ({TOPS[2]: (row(2), 0.90)}, 2),
        # 先读到的位置把握低、后读到的把握高：取后面的
        ({TOPS[0]: (row(9), 0.70), TOPS[1]: (row(3), 0.95)}, 3),
        ({TOPS[1]: (row(9), 0.70), TOPS[2]: (row(1), 0.95)}, 1),
        # 中间的位置把握最高：上下两个位置都要比过它
        ({TOPS[0]: (row(9), 0.80), TOPS[1]: (row(5), 0.97), TOPS[2]: (row(8), 0.85)}, 5),
        # 把握太低，不算读出
        ({TOPS[1]: ("剩余可放置角色：3", 0.55)}, None),
    ],
)
def test_remaining_count_is_read_where_the_line_actually_is(answers, remaining):
    reader = ScreenReader(RemainingOcr(answers), elite_icons=None, role_icons=NO_ICONS)
    assert reader.remaining(remaining_frame()) == remaining


# ---- 职业图标：待部署区卡片和信息面板 ----

ROLES = ("caster", "drone", "medic", "sniper")


@pytest.fixture
def icons(tmp_path):
    """合成的职业图标模板：29×24，浅底上的随机黑色方块图案，各职业互不相像。"""
    rng = np.random.default_rng(7)
    paths = {}
    for role in ROLES:
        blocks = rng.integers(0, 2, (6, 5), dtype=np.uint8)
        template = np.where(cv2.resize(blocks, (29, 24), interpolation=cv2.INTER_NEAREST) > 0, 30, 210).astype(np.uint8)
        paths[role] = tmp_path / f"{role}.png"
        cv2.imwrite(str(paths[role]), template)
    return paths


def template(icons, role):
    return cv2.imread(str(icons[role]), cv2.IMREAD_GRAYSCALE)


COST_SHADE, COUNT_SHADE = 123, 77  # 卡片上费用和数量角标所在位置的灰度，假文字识别按它作答


def strip(icons, cards):
    """合成的待部署区：cards 是 (职业, 图标左上角 x, y, 冷却)；费用和数量角标的位置涂上约定的灰度。"""
    img = np.full((720, 1280, 3), 40, np.uint8)
    for role, x, y, cooldown in cards:
        if cooldown:
            img[y + 30 : y + 80, x - 20 : x + 76] = (0, 0, 200)
        img[y - 2 : y + 26, x + 29 : x + 69] = COST_SHADE
        img[y + 95 : y + 122, x + 45 : x + 90] = COUNT_SHADE
        img[y : y + 24, x : x + 29] = cv2.cvtColor(template(icons, role), cv2.COLOR_GRAY2BGR)
    return img


class CardOcr:
    """费用位置读成 5，数量角标读成 X9，其他读不出。"""

    def __call__(self, image, digits=False):
        shade = float(image.mean())
        return Text("5" if abs(shade - COST_SHADE) < 2 else "X9" if abs(shade - COUNT_SHADE) < 2 else "", 0.95)


def test_cards_are_found_by_their_role_icons_from_left_to_right(icons):
    # 中间那张卡被选中、抬高了 12 像素，仍在同一排
    frame = strip(icons, [("medic", 990, 590, False), ("drone", 1097, 578, False), ("caster", 1204, 590, True)])
    found = RoleIcons(icons).cards(frame)
    assert [(i.role, i.x, i.y) for i in found] == [("medic", 990, 590), ("drone", 1097, 578), ("caster", 1204, 590)]


def test_card_readings_take_cost_count_and_cooldown_from_around_the_icon(icons):
    frame = strip(icons, [("medic", 1097, 590, False), (DRONE, 1204, 590, True)])
    cards = ScreenReader(CardOcr(), elite_icons=None, role_icons=RoleIcons(icons)).cards(frame)
    assert [(c.role, c.cost, c.count, c.cooldown) for c in cards] == [("medic", 5, 9, False), (DRONE, 5, 9, True)]
    assert all(isinstance(c, Card) and c.box[0] < 1280 for c in cards)


ZERO_SHADE = 150  # 费用是“0”、上面压着费用图标的卡（110189 的指挥中心）


class ZeroCardOcr:
    """卡片费用：整块裁图（28 像素高）上，“0”压着费用图标，普通识别读成“ǒ”、只认数字也没有把握；往下挪开图标的裁图
    只认数字读得出“0”。正常的卡普通识别读成 13，挪开图标的裁图上只剩下半截，读成 3。"""

    def __call__(self, image, digits=False):
        shade, full = float(image.mean()), image.shape[0] == 28
        if abs(shade - ZERO_SHADE) < 2:
            return Text("0", 0.67 if full else 0.96) if digits else Text("ǒ", 0.27)
        if abs(shade - COST_SHADE) < 2:
            return Text("13" if full else "3", 0.98)
        return Text("", 0.0)


def test_a_zero_cost_under_the_cost_icon_is_read_with_the_icon_moved_out_of_the_crop(icons):
    frame = strip(icons, [(DRONE, 1097, 590, False), (DRONE, 1204, 590, False)])
    frame[588:616, 1126:1166] = ZERO_SHADE
    cards = ScreenReader(ZeroCardOcr(), elite_icons=None, role_icons=RoleIcons(icons)).cards(frame)
    assert [c.cost for c in cards] == [0, 13]


THIRTEEN_SHADE, COUNT_BEFORE, COUNT_AFTER, OTHER_COUNT = 160, 77, 90, 60


class ShortReadOcr:
    """13 费卡（灰度 THIRTEEN_SHADE）原样读不出，补读的第 step 步（2：只认数字读原裁图；3：挪开图标的裁图）只读出
    后一位“3”；旁边真的 3 费卡原样读成 3。数量角标按灰度作答：13 费卡拖卡前 ×2、拖卡后 ×1，3 费卡一直 ×2。"""

    def __init__(self, step):
        self.step = step

    def __call__(self, image, digits=False):
        shade, full = float(image.mean()), image.shape[0] == 28
        if abs(shade - THIRTEEN_SHADE) < 2:
            return Text("3", 0.98) if digits and full == (self.step == 2) else Text("", 0.0)
        if abs(shade - COST_SHADE) < 2:
            return Text("3", 0.98)
        counts = {COUNT_BEFORE: "X2", COUNT_AFTER: "X1", OTHER_COUNT: "X2"}
        return next((Text(t, 0.95) for s, t in counts.items() if abs(shade - s) < 2), Text("", 0.0))


def short_read_frame(icons, count):
    frame = strip(icons, [("medic", 1097, 590, False), ("caster", 1204, 590, False)])
    frame[588:616, 1126:1166] = THIRTEEN_SHADE
    frame[685:712, 1142:1187] = count
    frame[685:712, 1249:1280] = OTHER_COUNT
    return frame


@pytest.mark.parametrize("step", [2, 3])
def test_a_two_digit_card_cost_read_as_one_digit_does_not_confirm_a_deploy(icons, step):
    reader = ScreenReader(ShortReadOcr(step), elite_icons=None, role_icons=RoleIcons(icons))
    before = reader.cards(short_read_frame(icons, COUNT_BEFORE))
    after = reader.cards(short_read_frame(icons, COUNT_AFTER))
    assert [(c.cost, c.count) for c in before] == [(None, 2), (3, 2)]
    assert card_change(before, after, 3) is None


def test_no_cards_without_a_role_icon_in_the_bottom_right(icons):
    assert RoleIcons(icons).cards(FRAME) == []


class EdgeIcons(NoIcons):
    """职业图标认在画面右边缘和下边缘（误检）：费用、数量角标的裁图有一部分或全部在画面外。"""

    def cards(self, frame):
        return [screen.CardIcon("tank", 1257, 597, 0.8), screen.CardIcon("medic", 1100, 700, 1.0)]


def test_card_icons_at_the_frame_edge_leave_cut_off_readings_unread(icons):
    cards = ScreenReader(CardOcr(), elite_icons=None, role_icons=EdgeIcons()).cards(strip(icons, []))
    assert [(c.role, c.cost, c.count, c.cooldown) for c in cards] == [
        ("tank", None, None, None),
        ("medic", None, None, None),
    ]


def panel_with(icons, role):
    """信息面板左上角放大 2 倍的白色图标（模板反色、去掉四周的边）。"""
    img = FRAME.copy()
    icon = cv2.resize(255 - template(icons, role)[3:-3, 4:-4], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
    x0, y0 = screen.PANEL_ICON_REGION[:2]
    img[y0 + 10 : y0 + 10 + icon.shape[0], x0 + 10 : x0 + 10 + icon.shape[1]] = icon[..., None]
    return img


@pytest.mark.parametrize(("role", "summon"), [(DRONE, True), ("medic", False)])
def test_summon_icon_on_the_panel_marks_a_summon_panel(icons, role, summon):
    assert RoleIcons(icons).panel(panel_with(icons, role)) is summon


def test_unrecognised_panel_icon_gives_no_reading(icons):
    assert RoleIcons(icons).panel(FRAME) is None


# ---- 结算画面的关卡标志 ----

RED, GREY = (30, 30, 220), (90, 90, 90)  # BGR：磨难关卡的红色标志，别的模式同样亮度的灰色


def emblem(colour):
    """54×48 的标志：灰度随机花纹，中间 20×20 的一块涂成 colour。"""
    pattern = np.random.default_rng(3).integers(0, 256, (48, 54), dtype=np.uint8)
    image = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
    image[14:34, 17:37] = colour
    return image


@pytest.fixture
def tough_emblem(tmp_path):
    path = tmp_path / "tough.png"
    cv2.imwrite(str(path), emblem(RED))
    return screen.ToughEmblem(path)


def settlement_with(image):
    frame = FRAME.copy()
    frame[64 : 64 + image.shape[0], 74 : 74 + image.shape[1]] = image
    return frame


@pytest.mark.parametrize(("colour", "tough"), [(RED, True), (GREY, False)], ids=["red", "grey"])
def test_settlement_emblem_tells_whether_the_stage_is_adverse(tough_emblem, colour, tough):
    assert tough_emblem(settlement_with(emblem(colour))) is tough


def test_fading_red_emblem_is_not_read_as_another_colour(tough_emblem):
    # 结算画面淡入时标志的红色还不够亮（亮度不到 100）：既不是磨难也不能算“不是红色”
    assert tough_emblem(settlement_with((emblem(RED) * 0.4).astype(np.uint8))) is None


def test_settlement_without_the_emblem_gives_no_reading(tough_emblem):
    assert tough_emblem(FRAME) is None
    assert tough_emblem(settlement_with(np.random.default_rng(9).integers(0, 256, (48, 54, 3), np.uint8))) is None
