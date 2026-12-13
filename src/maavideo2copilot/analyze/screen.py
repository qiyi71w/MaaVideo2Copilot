"""画面状态与 HUD 读数。坐标都按 1280×720 的内部画面给出。"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from maavideo2copilot.analyze.ocr import Text, TextRecognizer


class Screen(StrEnum):
    FORMATION = "编队界面"
    TRANSITION = "转场"
    BATTLE = "战斗·常规机位"
    BATTLE_SIDE = "战斗·侧视机位"
    SETTLEMENT = "结算"
    PRE_BATTLE = "开战前"  # 关卡详情右下角有“开始行动”“开始突袭”等按钮的画面
    # 暂停时整个画面变暗。单看一帧分不出暂停还是本来就暗的关卡，所以画面读数不会给出暂停，
    # 视频准入在同一个对局里比较常规机位画面的亮度后才标出（见 admission.py）。
    PAUSE = "暂停"
    OTHER = "其他"


BATTLE_SCREENS = (Screen.BATTLE, Screen.BATTLE_SIDE, Screen.PAUSE)

# (x0, y0, x1, y1)
COST_REGION = (1195, 490, 1275, 545)  # 右下角费用数字
KILLS_REGION = (530, 12, 630, 48)  # 顶部击杀数“0/36”
PANEL_TABS_REGION = (0, 378, 430, 406)  # 侧视机位左侧信息面板的“技能 特性 天赋”
SPEED_ICON_REGION = (1070, 62, 1135, 78)  # 倍速按钮上的箭头：1 倍速一个，2 倍速两个
SPEED_BUTTON_REGION = (1060, 18, 1140, 82)  # 整个倍速按钮，用于证据图
TITLE_REGION = (300, 330, 980, 440)  # 开场转场画面中央的关卡代号
STAGE_NAME_REGION = (440, 440, 840, 510)  # 关卡代号下方的关卡名
SETTLEMENT_REGION = (50, 170, 360, 260)  # 结算画面左侧的“行动结束”
FORMATION_REGION = (1050, 450, 1170, 505)  # 编队界面右下角的“开始行动”
START_BUTTON_REGION = (1090, 632, 1270, 676)  # 开战前画面右下角按钮上的字，如“开始行动”“开始突袭”
# 开战前画面右侧关卡详情顶部的“OPERATION DS-EX-4”和下面的关卡名。突袭时左边多一个“突袭”标签，整行右移一些。
PRE_BATTLE_CODE_REGION = (760, 78, 1060, 112)
PRE_BATTLE_NAME_REGION = (760, 110, 1060, 150)
FIELD_REGION = (160, 120, 1120, 600)  # 战场中央，避开四周的 HUD，用它的亮度判断暂停
# 拖卡时左侧的信息面板
PANEL_NAME_REGION = (10, 180, 250, 212)  # 干员名
PANEL_LEVEL_REGION = (58, 212, 125, 250)  # 干员名下方“LV”后面的等级
PANEL_ELITE_REGION = (5, 205, 60, 255)  # 等级左边的精英化图标
PANEL_SKILL_REGION = (88, 410, 440, 440)  # “技能”页签下的技能名
# 编队界面每张干员卡底部的干员名：上排 7 张（最后一张是助战），下排 6 张（右边是“开始行动”）。
_CARD_LEFTS = (108, 262, 417, 572, 727, 881, 1031)
ROSTER_REGIONS = tuple((x + 5, 325, x + 125, 352) for x in _CARD_LEFTS) + tuple(
    (x + 5, 615, x + 125, 642) for x in _CARD_LEFTS[:6]
)

_MIN_SCORE = 0.8
# 开战前画面按钮上的字，同 MAA 开战前任务（BattleStartPre）识别的文字。
START_BUTTONS = ("开始行动", "开始作战", "开始推演", "开始突袭", "开始试炼", "开始测试")
RAID_BUTTON = "开始突袭"
_KILLS = re.compile(r"(\d{1,3})/\d{1,3}")
# 击杀数第一次没读成“数字/数字”时，裁图四周补边（复制边缘像素）的宽度，补边后再识别一次。不补边时，文字识别常把
# “0/7”这类读数里的斜杠读成 1（“017”）；补边后这类读数大多能读对，但补边也会让少数原本读对的帧读不出，所以只用来补读。
_KILLS_PAD = 8
_STAGE_CODE = re.compile(r"[0-9A-Z]+(?:-[0-9A-Z]+)+")
_DASHES = str.maketrans({"—": "-", "–": "-", "－": "-", "_": "-", "一": "-"})
_DARK_LEVEL = 40  # 整帧平均灰度低于它算暗场
_ACTIVE_LEVEL = 200  # 倍速箭头最亮处达到它，按钮才是可点的状态
# 面板文字是白色的；右边透出的战场画面也可能有亮色，只取从左边开始的第一段文字。
_TEXT_SATURATION = 60  # 文字像素的饱和度上限
_TEXT_RELATIVE = 0.75  # 文字像素至少有区域内最亮的不饱和像素这么亮（拖卡结束前面板会变暗）
_TEXT_MIN_LEVEL = 100
# 相邻两列亮列的列号相差超过 _TEXT_GAP，就算这段文字结束了。名字里的“·”（凯尔希·思衡托）很小，常常算不上亮列，
# 两边的字相差约 20 列；字形里的空隙（娜仁图亚的“仁”）也可能接近这么宽。再宽就会把右边的其他亮色连进来：
# 评估视频里离文字最近的相差 22 列。
_TEXT_GAP = 21
_TEXT_MIN_WIDTH = 10  # 窄于它的一段亮列是杂点，不是文字
_TEXT_PAD = 4
# 只有一个字的干员名（如“芬”）裁出来很窄，文字识别常读成别的字；左右补边（复制边缘像素）后再识别就能读对。
# 一个字宽约 25 像素，两个字约 45 像素。
_NARROW_TEXT = 36
_NARROW_PAD = 8


@dataclass(frozen=True)
class SpeedIcon:
    speed: int  # 1 或 2
    active: bool  # 按钮可以点；开局 HUD 刚出现时和对局结束后按钮是暗的


@dataclass(frozen=True)
class Reading:
    """一帧的画面状态和读数；读不出的项为 None。"""

    screen: Screen
    cost: int | None = None
    kills: int | None = None  # 击杀数，只在战斗画面读
    level: float | None = None  # 战场中央的平均灰度，只在常规机位读
    speed: SpeedIcon | None = None  # 只在常规机位读
    title: str | None = None  # 关卡代号，只在要求时读
    stage_name: str | None = None  # 关卡代号下方的关卡名，读到关卡代号时才读；可能带着背景里读出的杂字
    roster: tuple[Text, ...] = ()  # 编队界面上各干员卡的干员名，只在编队界面读
    start_button: str | None = None  # 开战前画面按钮上的字（START_BUTTONS 之一），只在开战前画面读
    # 开战前画面关卡详情顶部读到的文字，只在开战前画面读。代号一行连着“OPERATION”和突袭标签读出，按关卡代号的写法
    # 整理过（大写、统一连字符、去掉空格）；两项都可能带着杂字，用“包含”比对。
    pre_battle_code: str | None = None
    pre_battle_name: str | None = None


@dataclass(frozen=True)
class PanelText:
    """拖卡时左侧信息面板上读到的内容；读不出的项为 None。"""

    name: Text | None
    skill: Text | None
    level: int | None
    elite: tuple[float, ...]  # 精英化图标与精英 0、1、2 各模板的匹配分（-1–1）


def _crop(frame: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = region
    return frame[y0:y1, x0:x1]


def leading_text(image: np.ndarray) -> np.ndarray | None:
    """一块画面里从左边开始的第一段白色文字；找不到时返回 None。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grey = hsv[..., 1] <= _TEXT_SATURATION
    if not grey.any():
        return None
    level = max(_TEXT_MIN_LEVEL, _TEXT_RELATIVE * float(hsv[..., 2][grey].max()))
    cols = np.flatnonzero((grey & (hsv[..., 2] >= level)).sum(axis=0) >= 2)
    if cols.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(cols) > _TEXT_GAP)
    for start, end in zip((cols[0], *cols[breaks + 1]), (*cols[breaks], cols[-1]), strict=True):
        if end - start + 1 >= _TEXT_MIN_WIDTH:
            return image[:, max(0, start - _TEXT_PAD) : end + 1 + _TEXT_PAD]
    return None


def normalize_stage_code(text: str) -> str | None:
    """把 OCR 读到的文字整理成关卡代号的写法（如 DS-EX-4）；不像关卡代号时返回 None。"""
    code = text.upper().translate(_DASHES).replace(" ", "")
    return code if _STAGE_CODE.fullmatch(code) else None


def _widen_narrow(image: np.ndarray | None) -> np.ndarray | None:
    """只有一个字宽的文字左右补边，其他原样返回。"""
    if image is None or image.shape[1] >= _NARROW_TEXT:
        return image
    return cv2.copyMakeBorder(image, 0, 0, _NARROW_PAD, _NARROW_PAD, cv2.BORDER_REPLICATE)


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


_ICON_SCALES = tuple(0.6 + 0.05 * k for k in range(13))  # 面板上的图标比模板小，按 0.6–1.2 倍缩放后比对


class EliteIcons:
    """拿 MAA 的精英化图标模板比对信息面板上的图标。"""

    def __init__(self, templates: Sequence[Path]):
        """templates 按精英 0、1、2 排列。"""
        self._scaled = []
        for path in templates:
            gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            self._scaled.append(
                [cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for s in _ICON_SCALES]
            )

    def __call__(self, frame: np.ndarray) -> tuple[float, ...]:
        """各模板在面板图标区域里的最高匹配分（归一化相关系数）。"""
        region = cv2.cvtColor(_crop(frame, PANEL_ELITE_REGION), cv2.COLOR_BGR2GRAY)
        return tuple(
            round(
                max(float(np.nan_to_num(cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED).max())) for t in scaled), 3
            )
            for scaled in self._scaled
        )


class ScreenReader:
    def __init__(self, recognizer: TextRecognizer, elite_icons: EliteIcons):
        self._ocr = recognizer
        self._elite = elite_icons

    def _text(self, frame: np.ndarray, region: tuple[int, int, int, int], pad: int = 0) -> str | None:
        image = _crop(frame, region)
        if pad:
            image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        text = self._ocr(image)
        return text.text if text.score >= _MIN_SCORE else None

    def cost(self, frame: np.ndarray) -> int | None:
        text = self._text(frame, COST_REGION)
        return int(text) if text is not None and text.isdigit() and len(text) <= 2 else None

    def kills(self, frame: np.ndarray) -> int | None:
        """顶部的击杀数。先按原样识别，读不成“数字/数字”时补边再识别一次。"""
        for pad in (0, _KILLS_PAD):
            text = self._text(frame, KILLS_REGION, pad)
            if text is not None and (killed := _KILLS.fullmatch(text)):
                return int(killed[1])
        return None

    def title(self, frame: np.ndarray) -> str | None:
        text = self._text(frame, TITLE_REGION)
        return normalize_stage_code(text) if text else None

    def stage_name(self, frame: np.ndarray) -> str | None:
        text = self._ocr(_crop(frame, STAGE_NAME_REGION)).text.strip()
        return text or None

    def side_panel(self, frame: np.ndarray) -> bool:
        """左侧有干员信息面板（侧视机位）。"""
        tabs = self._text(frame, PANEL_TABS_REGION) or ""
        return "技能" in tabs or "天赋" in tabs

    def _line(self, image: np.ndarray | None) -> Text | None:
        """一行文字的读数，带 OCR 置信度；什么都没读出时返回 None。"""
        if image is None:
            return None
        text = self._ocr(image)
        return text if text.text.strip() else None

    def panel(self, frame: np.ndarray) -> PanelText:
        """拖卡时左侧信息面板上的干员名、技能名、等级和精英化图标。"""
        level = self._text(frame, PANEL_LEVEL_REGION)
        return PanelText(
            name=self._line(_widen_narrow(leading_text(_crop(frame, PANEL_NAME_REGION)))),
            skill=self._line(leading_text(_crop(frame, PANEL_SKILL_REGION))),
            level=int(level) if level is not None and level.isdigit() and len(level) <= 2 else None,
            elite=self._elite(frame),
        )

    def roster(self, frame: np.ndarray) -> tuple[Text, ...]:
        """编队界面上各干员卡的干员名；空位和读不出的卡不返回。"""
        return tuple(t for region in ROSTER_REGIONS if (t := self._line(_crop(frame, region))) is not None)

    def start_button(self, frame: np.ndarray) -> str | None:
        """开战前画面右下角按钮上的字；不是这类按钮时返回 None。"""
        text = self._text(frame, START_BUTTON_REGION) or ""
        return next((b for b in START_BUTTONS if b in text), None)

    def pre_battle_stage(self, frame: np.ndarray) -> tuple[str | None, str | None]:
        """开战前画面关卡详情顶部的关卡代号一行和关卡名；什么都没读出时为 None。"""
        code = self._ocr(_crop(frame, PRE_BATTLE_CODE_REGION)).text.upper().translate(_DASHES).replace(" ", "")
        name = self._ocr(_crop(frame, PRE_BATTLE_NAME_REGION)).text.strip()
        return code or None, name or None

    def read(self, frame: np.ndarray, want_title: bool = False) -> Reading:
        title = self.title(frame) if want_title else None
        stage_name = self.stage_name(frame) if title else None
        cost = self.cost(frame)
        kills = self.kills(frame) if cost is not None else None
        if cost is not None and kills is not None:
            if self.side_panel(frame):
                return Reading(Screen.BATTLE_SIDE, cost=cost, kills=kills, title=title, stage_name=stage_name)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return Reading(
                Screen.BATTLE,
                cost=cost,
                kills=kills,
                level=round(float(_crop(gray, FIELD_REGION).mean()), 1),
                speed=speed_from_icon(_crop(gray, SPEED_ICON_REGION)),
                title=title,
                stage_name=stage_name,
            )
        if "结束" in (self._text(frame, SETTLEMENT_REGION) or ""):
            return Reading(Screen.SETTLEMENT)
        if "开始" in (self._text(frame, FORMATION_REGION) or ""):
            return Reading(Screen.FORMATION, roster=self.roster(frame))
        if (button := self.start_button(frame)) is not None:
            code, name = self.pre_battle_stage(frame)
            return Reading(
                Screen.PRE_BATTLE,
                title=title,
                stage_name=stage_name,
                start_button=button,
                pre_battle_code=code,
                pre_battle_name=name,
            )
        if title is not None or cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() < _DARK_LEVEL:
            return Reading(Screen.TRANSITION, title=title, stage_name=stage_name)
        return Reading(Screen.OTHER)
