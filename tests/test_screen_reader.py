"""画面状态与 HUD 读数：用按裁图尺寸作答的假文字识别，测试击杀数读不成“数字/数字”时的补读和开战前画面的按钮。"""

import numpy as np
import pytest

from maavideo2copilot.analyze import screen
from maavideo2copilot.analyze.ocr import Text
from maavideo2copilot.analyze.screen import Screen, ScreenReader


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

    def __call__(self, image):
        text = self.answers.get(image.shape[:2], "")
        self.kills_reads += image.shape[:2] in (size(screen.KILLS_REGION), size(screen.KILLS_REGION, screen._KILLS_PAD))
        return Text(text, 0.95)


FRAME = np.zeros((720, 1280, 3), np.uint8)


def test_kills_with_the_slash_misread_as_one_are_read_again_with_a_border():
    reading = ScreenReader(FakeOcr("017", "0/7"), elite_icons=None).read(FRAME)
    assert (reading.screen, reading.kills) == (Screen.BATTLE, 0)


def test_kills_read_on_the_first_try_are_not_read_again():
    ocr = FakeOcr("3/7", "8/7")
    reading = ScreenReader(ocr, elite_icons=None).read(FRAME)
    assert (reading.screen, reading.kills, ocr.kills_reads) == (Screen.BATTLE, 3, 1)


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


class ButtonOcr:
    """开战前画面右下角的按钮读成 button，关卡详情的代号一行读成 code、关卡名读成 name，其他区域什么都读不出。"""

    def __init__(self, button, code="", name=""):
        self.answers = {
            size(screen.START_BUTTON_REGION): button,
            size(screen.PRE_BATTLE_CODE_REGION): code,
            size(screen.PRE_BATTLE_NAME_REGION): name,
        }

    def __call__(self, image):
        return Text(self.answers.get(image.shape[:2], ""), 0.95)


@pytest.mark.parametrize("button", ["开始突袭", "开始行动"])
def test_pre_battle_screen_reads_its_start_button(button):
    reading = ScreenReader(ButtonOcr(button), elite_icons=None).read(FRAME)
    assert (reading.screen, reading.start_button) == (Screen.PRE_BATTLE, button)


def test_pre_battle_screen_reads_the_stage_it_shows():
    reading = ScreenReader(ButtonOcr("开始突袭", "容peration ds—ex-4", " 硬纸箱 "), elite_icons=None).read(FRAME)
    assert (reading.pre_battle_code, reading.pre_battle_name) == ("容PERATIONDS-EX-4", "硬纸箱")


def test_pre_battle_screen_without_readable_stage_has_none():
    reading = ScreenReader(ButtonOcr("开始突袭"), elite_icons=None).read(FRAME)
    assert (reading.pre_battle_code, reading.pre_battle_name) == (None, None)


def test_other_text_in_the_button_corner_is_not_a_pre_battle_screen():
    reading = ScreenReader(ButtonOcr("我", "OPERATIONDS-EX-4", "硬纸箱"), elite_icons=None).read(FRAME)
    assert (reading.screen, reading.start_button, reading.pre_battle_code) == (Screen.TRANSITION, None, None)
