"""画面状态与 HUD 读数：用按裁图尺寸作答的假文字识别，测试击杀数读不成“数字/数字”时的补读。"""

import numpy as np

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
