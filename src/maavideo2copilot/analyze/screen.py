"""画面状态与 HUD 读数。坐标都按 1280×720 的内部画面给出。"""

import re
from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from maavideo2copilot.analyze.ocr import TextRecognizer


class Screen(StrEnum):
    FORMATION = "编队界面"
    TRANSITION = "转场"
    BATTLE = "战斗·常规机位"
    BATTLE_SIDE = "战斗·侧视机位"
    SETTLEMENT = "结算"
    OTHER = "其他"


BATTLE_SCREENS = (Screen.BATTLE, Screen.BATTLE_SIDE)

# (x0, y0, x1, y1)
COST_REGION = (1195, 490, 1275, 545)  # 右下角费用数字
KILLS_REGION = (530, 12, 630, 48)  # 顶部击杀数“0/36”
PANEL_TABS_REGION = (0, 378, 430, 406)  # 侧视机位左侧信息面板的“技能 特性 天赋”
SPEED_ICON_REGION = (1070, 62, 1135, 78)  # 倍速按钮上的箭头：1 倍速一个，2 倍速两个
SPEED_BUTTON_REGION = (1060, 18, 1140, 82)  # 整个倍速按钮，用于证据图
TITLE_REGION = (300, 330, 980, 440)  # 开场转场画面中央的关卡代号
SETTLEMENT_REGION = (50, 170, 360, 260)  # 结算画面左侧的“行动结束”
FORMATION_REGION = (1050, 450, 1170, 505)  # 编队界面右下角的“开始行动”

_MIN_SCORE = 0.8
_KILLS = re.compile(r"\d{1,3}/\d{1,3}")
_STAGE_CODE = re.compile(r"[0-9A-Z]+(?:-[0-9A-Z]+)+")
_DASHES = str.maketrans({"—": "-", "–": "-", "－": "-", "_": "-", "一": "-"})
_DARK_LEVEL = 40  # 整帧平均灰度低于它算暗场
_ACTIVE_LEVEL = 200  # 倍速箭头最亮处达到它，按钮才是可点的状态


@dataclass(frozen=True)
class SpeedIcon:
    speed: int  # 1 或 2
    active: bool  # 按钮可以点；开局 HUD 刚出现时和对局结束后按钮是暗的


@dataclass(frozen=True)
class Reading:
    """一帧的画面状态和读数；读不出的项为 None。"""

    screen: Screen
    cost: int | None = None
    speed: SpeedIcon | None = None  # 只在常规机位读
    title: str | None = None  # 关卡代号，只在要求时读


def _crop(frame: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = region
    return frame[y0:y1, x0:x1]


def normalize_stage_code(text: str) -> str | None:
    """把 OCR 读到的文字整理成关卡代号的写法（如 DS-EX-4）；不像关卡代号时返回 None。"""
    code = text.upper().translate(_DASHES).replace(" ", "")
    return code if _STAGE_CODE.fullmatch(code) else None


def speed_from_icon(gray: np.ndarray) -> SpeedIcon | None:
    """数倍速按钮上的箭头。每个箭头的左边是一条竖直的亮边：逐行从左往右找由暗变亮的位置，
    按列统计，每条左边在统计里形成一个峰。"""
    background = float(np.median(gray))
    peak = float(gray.max())
    if peak - background < 50:
        return None
    lit = gray > background + (peak - background) / 2
    rising = (lit[:, 1:] & ~lit[:, :-1]).sum(axis=0)
    counts = np.convolve(rising, np.ones(3), mode="same")
    need = max(4.0, counts.max() / 2)
    edges: list[int] = []
    for x in np.argsort(-counts, kind="stable"):
        if counts[x] < need:
            break
        if all(abs(int(x) - e) >= 6 for e in edges):
            edges.append(int(x))
    if len(edges) not in (1, 2):
        return None
    return SpeedIcon(len(edges), active=peak >= _ACTIVE_LEVEL)


class ScreenReader:
    def __init__(self, recognizer: TextRecognizer):
        self._ocr = recognizer

    def _text(self, frame: np.ndarray, region: tuple[int, int, int, int]) -> str | None:
        text = self._ocr(_crop(frame, region))
        return text.text if text.score >= _MIN_SCORE else None

    def cost(self, frame: np.ndarray) -> int | None:
        text = self._text(frame, COST_REGION)
        return int(text) if text is not None and text.isdigit() and len(text) <= 2 else None

    def title(self, frame: np.ndarray) -> str | None:
        text = self._text(frame, TITLE_REGION)
        return normalize_stage_code(text) if text else None

    def side_panel(self, frame: np.ndarray) -> bool:
        """左侧有干员信息面板（侧视机位）。"""
        tabs = self._text(frame, PANEL_TABS_REGION) or ""
        return "技能" in tabs or "天赋" in tabs

    def read(self, frame: np.ndarray, want_title: bool = False) -> Reading:
        title = self.title(frame) if want_title else None
        cost = self.cost(frame)
        kills = self._text(frame, KILLS_REGION)
        if cost is not None and kills is not None and _KILLS.fullmatch(kills):
            if self.side_panel(frame):
                return Reading(Screen.BATTLE_SIDE, cost=cost, title=title)
            gray = cv2.cvtColor(_crop(frame, SPEED_ICON_REGION), cv2.COLOR_BGR2GRAY)
            return Reading(Screen.BATTLE, cost=cost, speed=speed_from_icon(gray), title=title)
        if "结束" in (self._text(frame, SETTLEMENT_REGION) or ""):
            return Reading(Screen.SETTLEMENT)
        if "开始" in (self._text(frame, FORMATION_REGION) or ""):
            return Reading(Screen.FORMATION)
        if title is not None or cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() < _DARK_LEVEL:
            return Reading(Screen.TRANSITION, title=title)
        return Reading(Screen.OTHER)
