"""画面状态与 HUD 读数。坐标都按 1280×720 的内部画面给出。

除了费用、击杀数这些 HUD 读数，战斗画面上还读：
- 拖卡界面：侧视机位左侧的信息面板。页签是「技能」「天赋」或「特性」都算，召唤物和关卡装置的面板常常只有「特性」
  （桑特拉、自爆榴弹）或只有「特性」「天赋」（Mon3tr）。面板左上角的图标：召唤物和关卡装置是召唤物图标（召唤物面板），
  干员是职业图标。
- 剩余可放置角色：费用下方“剩余可放置角色：N”。干员和占位的召唤物（Mon3tr、桑特拉）放下时减 1，棋子和关卡装置不变。
- 待部署区卡片（只在常规机位读）：右下角一排卡，每张卡左上角是职业图标、右上角是部署费用，右下角可能有数量角标
  “×N”，再部署冷却时整张卡变红并显示倒计时。卡片用 MAA 的职业图标模板定位，图标的大小随游戏的界面缩放设置变化。
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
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
# 有的视频右下角的费用和“剩余可放置角色”整体比常见的位置低 16 像素左右（同一对局里位置不变），费用数字的下半截落在
# COST_REGION 外面，“11”会读成“1”，单个“0”读不出。费用在两个位置各读一次，用这个对局里一直读得更有把握的那个位置。
# 一个文件里可能拼着录屏布局不同的几个对局，所以按准入切出的对局分别计票（见 pipeline.scan）。
COST_REGIONS = (COST_REGION, (1195, 506, 1275, 561))
KILLS_REGION = (530, 12, 630, 48)  # 顶部击杀数“0/36”
LIFE_REGION = (670, 8, 805, 44)  # 顶部击杀数右边的目标生命：白色的塔图标和它右侧偏红的数字，用于证据图
_LIFE_ICON_BAND = (660, 0, 740, 44)  # 找塔图标的范围；图标和数字的左右位置随录屏布局略有不同，数字按图标定位
_LIFE_ICON_AREA = 120  # 塔图标的白色像素至少这么多
_LIFE_OFFSET = (18, 92)  # 数字在塔图标右边缘右侧的这段范围里
PANEL_TABS_REGION = (0, 378, 430, 406)  # 侧视机位左侧信息面板的“技能 特性 天赋”
SPEED_ICON_REGION = (1070, 62, 1135, 78)  # 倍速按钮上的箭头：1 倍速一个，2 倍速两个
SPEED_BUTTON_REGION = (1060, 18, 1140, 82)  # 整个倍速按钮，用于证据图
TITLE_REGION = (300, 330, 980, 440)  # 开场转场画面中央的关卡代号
STAGE_NAME_REGION = (440, 440, 840, 510)  # 关卡代号下方的关卡名
OPERATION_REGION = (480, 278, 800, 322)  # 关卡代号上方的“OPERATION”一行
# 结算画面左上角“OPERATION”后面的关卡代号（DS-EX-4 这样较长的代号也在里面）
SETTLEMENT_CODE_REGION = (140, 68, 360, 112)
SETTLEMENT_REGION = (50, 170, 360, 260)  # 结算画面左侧的“行动结束”
FORMATION_REGION = (1050, 450, 1170, 505)  # 编队界面右下角的“开始行动”
START_BUTTON_REGION = (1090, 632, 1270, 676)  # 开战前画面右下角按钮上的字，如“开始行动”“开始突袭”
# 开战前画面右侧关卡详情顶部的“OPERATION DS-EX-4”和下面的关卡名。突袭时左边多一个“突袭”标签，整行右移一些。
PRE_BATTLE_CODE_REGION = (760, 78, 1060, 112)
PRE_BATTLE_NAME_REGION = (760, 110, 1060, 150)
FIELD_REGION = (160, 120, 1120, 600)  # 战场中央，避开四周的 HUD，用它的亮度判断暂停
# 暂停时画面中央的大字“PAUSE”和下面一行“----暂停中----”。侧视机位本身（拖卡、选方向时）就会把战场压暗，暂停与否从亮度
# 分不出，只能认这两行字
PAUSE_REGIONS = ((540, 365, 740, 400), (480, 285, 800, 370))
_PAUSE_TEXT = re.compile(r"暂停|停中|P.?US|AUS")
# 点开场上单位时技能按钮在菱形（点选范围）右下方：按钮上的字（技能持续中显示“STOP”，技力满了显示“READY”）相对菱形
# 中心的横向范围，以及从上往下依次试的几行（菱形大小随关卡的镜头远近变，按钮的高度跟着变）。找不到菱形时按常见位置的
# 菱形中心找
STOP_X = (30, 190)
STOP_ROWS = tuple(range(40, 125, 14))
STOP_HEIGHT = 44
SELECT_CENTER = (705.0, 340.0)
_STOP_TEXT = re.compile(r"ST[O0Q][PR]|S[O0]P")
_READY_TEXT = re.compile(r"RE[A4]D|E[A4]DY")
_STOP_SCORE = 0.6
# 拖卡时左侧的信息面板。名字行和技能名行按面板实际的位置读取（见 panel_regions）：PANEL_NAME_REGION、PANEL_SKILL_REGION
# 是常见布局下的读取区域，也是找不到文字行时的退路。
PANEL_NAME_REGION = (10, 180, 250, 212)  # 干员名
PANEL_LEVEL_REGION = (58, 212, 125, 250)  # 干员名下方“LV”后面的等级
PANEL_ELITE_REGION = (5, 205, 60, 255)  # 等级左边的精英化图标
PANEL_SKILL_REGION = (88, 410, 440, 440)  # “技能”页签下的技能名
# 有些视频的面板整体偏低、也略小：名字行的下沿在 y≈206（常见）、217 或 221，技能名行的下沿在 y≈432 或 424–426，
# 固定区域只裁到名字的上半截。在下面的搜索范围里找文字行：上面是职业图标，下面是等级（名字）或技能标签（技能名），
# 被搜索范围的上下边截断的行不算。名字左对齐、第一个字从 x≈17 起；点开场上干员时面板右边是不变暗的立绘，亮色
# 会和名字连成一片、找不出名字行，所以名字行只在左边一两个字宽的范围里找，读名字仍按 PANEL_NAME_REGION 的宽度。
PANEL_NAME_BAND = (10, 176, 60, 228)
PANEL_SKILL_BAND = (88, 404, 440, 445)
# 面板整体再低一些（下移 12–15 行）时，技能名行碰到 PANEL_SKILL_BAND 的下边被截断。这时往下多找一段：技能标签
# （常见布局下约 438–454）比技能名亮、底色也可能是灰的，所以只认下沿不低于 _SKILL_LINE_LOWEST、高度不超过
# _SKILL_LINE_TALLEST 的行（技能名约 13–15 行），其余的是标签，或者技能名和标签连在了一起。
PANEL_SKILL_LOWER_BAND = (88, 404, 440, 465)
_SKILL_LINE_LOWEST = 450
_SKILL_LINE_TALLEST = 18
# 技能名下面的技能标签（彩色底上的白字）比技能名亮：搜索范围碰到标签时，技能名的像素常常不到最亮处的 0.75，
# 找技能名行时按 0.6 算文字像素。名字行按 0.6 算会把背景里的亮色连进来，仍按 _TEXT_RELATIVE。
_SKILL_LINE_RELATIVE = 0.6
# 读取区域相对文字行下沿向上、向下各取多少行；常见布局下正好是 PANEL_NAME_REGION、PANEL_SKILL_REGION
_NAME_SPAN = (26, 6)
_SKILL_SPAN = (22, 8)
_LINE_GAP = 2  # 一行文字里最多隔着这么多行没有文字像素（例如“二”“三”的笔画之间）
_LINE_HEIGHT = (10, 26)  # 一行文字的高度范围；名字约 17–20 行，技能名约 13–15 行
PANEL_ICON_REGION = (0, 90, 110, 220)  # 信息面板左上角的图标：干员是职业图标，召唤物和关卡装置是召唤物图标
# 费用下方的“剩余可放置角色：N”。这一行在不同视频里上下差十几个像素：评估视频里，字的下沿多数在 y≈570，也有在 581
# 和 585 的（后者就是费用低 16 像素的那种布局）。只裁一个位置时，下沿在 570 的行只裁到字的下半截，数字常读不出，
# 也会把“6”读成“8”。所以三个位置各裁一行（字的下沿往上 25、往下 9 行）读一次，取读出数字、把握最高的那个。
REMAINING_REGIONS = tuple((1060, bottom - 25, 1280, bottom + 9) for bottom in (570, 581, 585))
REMAINING_REGION = (1060, 545, 1280, 594)  # 上面几个位置合起来，证据图上框出它
# 编队界面每张干员卡底部的干员名：上排 7 张（最后一张是助战），下排 6 张（右边是“开始行动”）。
_CARD_LEFTS = (108, 262, 417, 572, 727, 881, 1031)
ROSTER_REGIONS = tuple((x + 5, 325, x + 125, 352) for x in _CARD_LEFTS) + tuple(
    (x + 5, 615, x + 125, 642) for x in _CARD_LEFTS[:6]
)

_MIN_SCORE = 0.8
_COST = re.compile(r"-?\d{1,2}")  # 右下角的费用；费用为负时数字前面有负号
_COUNT_SCORE = 0.7  # 卡片数量角标“×N”的文字识别把握下限；角标的字小，把握普遍比其他读数低
_REMAINING_SCORE = 0.6  # “剩余可放置角色”整行的把握下限：前面的汉字常读错一两个（“剩杀可放置角色”），数字仍读得对
_REMAINING = re.compile(r"置.*?(\d{1,2})\s*$")
_COUNT = re.compile(r"[Xx×]\s*(\d{1,2})")
_CARD_COST = re.compile(r"\d{1,2}")
# 开战前画面按钮上的字，同 MAA 开战前任务（BattleStartPre）识别的文字。
START_BUTTONS = ("开始行动", "开始作战", "开始推演", "开始突袭", "开始试炼", "开始测试")
RAID_BUTTON = "开始突袭"
_KILLS = re.compile(r"(\d{1,3})/\d{1,3}")
# 击杀数第一次没读成“数字/数字”时，裁图四周补边（复制边缘像素）的宽度，补边后再识别一次。不补边时，文字识别常把
# “0/7”这类读数里的斜杠读成 1（“017”）；补边后这类读数大多能读对，但补边也会让少数原本读对的帧读不出，所以只用来补读。
_KILLS_PAD = 8
_STAGE_CODE = re.compile(r"[0-9A-Z]+(?:-[0-9A-Z]+)+")
# 悖论模拟的开场标题：“OPERATION”一行下面、关卡代号的位置上写的是“悖论模拟”，再下面一行是关卡名。读到它时
# Reading.title 记为这个值。只认开场标题的版式（上面有“OPERATION”一行），后期加的“悖论模拟攻略”这类字幕不算。
PARADOX_TITLE = "悖论模拟"
_OPERATION = "PERATIO"  # “OPERATION”一行读出这几个字母就算（首尾的字母叠在战斗画面上时可能读丢或多读）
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
class Card:
    """待部署区的一张卡；读不出的项为 None。"""

    role: str  # 左上角的职业图标：MAA 的职业名小写（"medic" 等），召唤物和关卡装置的卡是 DRONE
    cost: int | None  # 右上角的部署费用
    count: int | None  # 右下角的数量角标“×N”；没有角标时为 None
    cooldown: bool | None  # 再部署冷却：整张卡变红，显示倒计时；卡片主体大半在画面外时读不出
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # 卡片在画面上的大致范围，画证据图用


@dataclass(frozen=True)
class Reading:
    """一帧的画面状态和读数；读不出的项为 None。"""

    screen: Screen
    cost: int | None = None
    kills: int | None = None  # 击杀数，只在战斗画面读
    level: float | None = None  # 战场中央的平均灰度，只在常规机位读
    # 画面中央有“PAUSE / 暂停中”字样：点开场上单位或拖卡以后又暂停了。只在侧视机位读（常规机位的暂停按 level 变暗认）
    paused: bool | None = None
    speed: SpeedIcon | None = None  # 只在常规机位读
    title: str | None = None  # 关卡代号（悖论模拟是 PARADOX_TITLE），只在要求时读
    stage_name: str | None = None  # 关卡代号下方的关卡名，读到关卡代号时才读；可能带着背景里读出的杂字
    roster: tuple[Text, ...] = ()  # 编队界面上各干员卡的干员名，只在编队界面读
    start_button: str | None = None  # 开战前画面按钮上的字（START_BUTTONS 之一），只在开战前画面读
    # 开战前画面关卡详情顶部读到的文字，只在开战前画面读。代号一行连着“OPERATION”和突袭标签读出，按关卡代号的写法
    # 整理过（大写、统一连字符、去掉空格）；两项都可能带着杂字，用“包含”比对。
    pre_battle_code: str | None = None
    pre_battle_name: str | None = None
    remaining: int | None = None  # “剩余可放置角色”，只在战斗画面读
    cards: tuple[Card, ...] | None = None  # 待部署区的卡片，从左到右；只在常规机位读，没找到卡片时是空的
    # 费用在 COST_REGIONS 各位置的读数（读不出为 None）和把握（读不出为 0），每一帧都读
    cost_reads: tuple[tuple[int | None, float], ...] = ()
    hud: "Hud | None" = None  # 击杀数和至少一个位置的费用读得出时，按费用位置选这一帧读数的依据（见 at）

    def at(self, position: int) -> "Reading":
        """按 COST_REGIONS 的第 position 个位置读费用时，这一帧的画面状态和读数。那个位置读不出费用时不是战斗画面，
        按画面上别的内容判断。"""
        if self.hud is None:
            return self
        value = self.cost_reads[position][0]
        reading = replace(self.hud.battle, cost=value) if value is not None else self.hud.other
        return replace(reading, cost_reads=self.cost_reads, hud=self.hud)


@dataclass(frozen=True)
class Hud:
    """一帧画面在不同的费用读取位置下的两种结果。"""

    battle: Reading  # 选定的位置读得出费用：战斗画面的读数，费用另填
    other: Reading | None  # 选定的位置读不出费用时这一帧的读数；各位置都读得出时为 None


def vote(votes: list[int], reads: Sequence[tuple[int | None, float]]) -> None:
    """这一帧读出费用、把握最高的位置记一票。"""
    scores = [score for _, score in reads]
    if any(scores):
        votes[scores.index(max(scores))] += 1


def leading(votes: Sequence[int]) -> int:
    """票数最多的位置；同样多时取前一个。"""
    return votes.index(max(votes))


def without_lost_signs(costs: Sequence[int | None]) -> list[int | None]:
    """费用读数里没读出负号的读数改成读不出（None）。费用为负时，个别帧可能只读出数字、没读出负号，例如 −5 中间
    夹着一次 5，会把部署的骤降当成没有持续的误读。只认孤立的一次：一次正数读数，前后紧挨着的两次读数都是负数（中间
    没有读不出的帧），添上负号后又落在这两次负数读数之间（含两端）。连续两次以上的正数读数是费用真的回到了正数，保留；
    隔着读不出的帧（转场、结算、其他画面）不算紧挨，不跨对局。costs 是按时间排列的扫描读数，读不出为 None。"""
    result = list(costs)
    for k in range(1, len(costs) - 1):
        before, cost, after = costs[k - 1], costs[k], costs[k + 1]
        if cost is None or cost <= 0 or before is None or after is None or before >= 0 or after >= 0:
            continue
        if min(before, after) <= -cost <= max(before, after):
            result[k] = None
    return result


Region = tuple[int, int, int, int]  # (x0, y0, x1, y1)


@dataclass(frozen=True)
class PanelText:
    """拖卡时左侧信息面板上读到的内容；读不出的项为 None。"""

    name: Text | None
    skill: Text | None
    level: int | None
    elite: tuple[float, ...]  # 精英化图标与精英 0、1、2 各模板的匹配分（-1–1）
    name_region: Region = PANEL_NAME_REGION  # 实际读名字的区域
    skill_region: Region = PANEL_SKILL_REGION  # 实际读技能名的区域


def _crop(frame: np.ndarray, region: Region) -> np.ndarray:
    x0, y0, x1, y1 = region
    return frame[y0:y1, x0:x1]


def _text_pixels(image: np.ndarray, relative: float = _TEXT_RELATIVE) -> np.ndarray | None:
    """一块画面里白色文字的像素：不饱和、至少有其中最亮的不饱和像素的 relative 倍亮；没有不饱和的像素时返回 None。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grey = hsv[..., 1] <= _TEXT_SATURATION
    if not grey.any():
        return None
    level = max(_TEXT_MIN_LEVEL, relative * float(hsv[..., 2][grey].max()))
    return grey & (hsv[..., 2] >= level)


def leading_text(image: np.ndarray) -> np.ndarray | None:
    """一块画面里从左边开始的第一段白色文字；找不到时返回 None。"""
    pixels = _text_pixels(image)
    if pixels is None:
        return None
    cols = np.flatnonzero(pixels.sum(axis=0) >= 2)
    if cols.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(cols) > _TEXT_GAP)
    for start, end in zip((cols[0], *cols[breaks + 1]), (*cols[breaks], cols[-1]), strict=True):
        if end - start + 1 >= _TEXT_MIN_WIDTH:
            return image[:, max(0, start - _TEXT_PAD) : end + 1 + _TEXT_PAD]
    return None


def text_lines(frame: np.ndarray, band: Region, relative: float = _TEXT_RELATIVE) -> list[tuple[int, int]]:
    """搜索范围 band 里完整的白色文字行，从上到下，每行是画面上的（上沿, 下沿）行号，含两端。
    有文字像素的行（至少两个像素）相隔不超过 _LINE_GAP 行就连成一行；碰到搜索范围上下边的行可能被截断，
    高度不在 _LINE_HEIGHT 范围里的不是一行字，都不算。"""
    x0, y0, x1, y1 = band
    pixels = _text_pixels(frame[y0:y1, x0:x1], relative)
    if pixels is None:
        return []
    rows = np.flatnonzero(pixels.sum(axis=1) >= 2)
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) > _LINE_GAP + 1)
    low, high = _LINE_HEIGHT
    return [
        (y0 + int(top), y0 + int(bottom))
        for top, bottom in zip((rows[0], *rows[breaks + 1]), (*rows[breaks], rows[-1]), strict=True)
        if top > 0 and bottom < y1 - y0 - 1 and low <= bottom - top + 1 <= high
    ]


def panel_regions(frame: np.ndarray) -> tuple[Region, Region]:
    """信息面板上读名字和技能名的区域。名字取名字搜索范围里最下面的一行（紧挨着等级），技能名取技能名搜索范围里
    最上面的一行（紧挨着页签），按行的下沿定区域；找不到时用常见布局下的固定区域。"""
    names = text_lines(frame, PANEL_NAME_BAND)
    skills = text_lines(frame, PANEL_SKILL_BAND, _SKILL_LINE_RELATIVE) or [
        (top, bottom)
        for top, bottom in text_lines(frame, PANEL_SKILL_LOWER_BAND, _SKILL_LINE_RELATIVE)
        if bottom <= _SKILL_LINE_LOWEST and bottom - top + 1 <= _SKILL_LINE_TALLEST
    ]
    name, skill = PANEL_NAME_REGION, PANEL_SKILL_REGION
    if names:
        bottom = names[-1][1]
        name = (name[0], bottom - _NAME_SPAN[0], name[2], bottom + _NAME_SPAN[1])
    if skills:
        bottom = skills[0][1]
        skill = (skill[0], bottom - _SKILL_SPAN[0], skill[2], bottom + _SKILL_SPAN[1])
    return name, skill


def normalize_stage_code(text: str) -> str | None:
    """把 OCR 读到的文字整理成关卡代号的写法（如 DS-EX-4）；不像关卡代号时返回 None。叠在战斗画面上的标题背后
    花纹多，首尾常多读出一个连字符（如把 DS-EX-7 读成 -DS-EX-7AL），去掉首尾的连字符。"""
    code = text.upper().translate(_DASHES).replace(" ", "").strip("-")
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


# 结算画面左上角“OPERATION”后面的关卡标志，做法和阈值同 MAA 掉落识别判断磨难关卡（StageDrops-Difficulty-Tough）：
# 在左上角找标志模板，找到后数标志里饱和的红色像素，超过 _TOUGH_RED 个是磨难关卡。结算画面淡入时标志的红色还不够亮
# （亮度低于 MAA 的下限 100），这时饱和的红色像素在 _DIM_RED_LEVEL 以上就有很多，不能算“不是红色”。
TOUGH_EMBLEM_REGION = (0, 0, 220, 220)
_EMBLEM_MIN_SCORE = 0.6
_TOUGH_RED = 100
_RED_HUES = ((0, 2), (177, 179))
_RED_SATURATION = 150
_RED_LEVEL = 100
_DIM_RED_LEVEL = 30


class ToughEmblem:
    """拿 MAA 的关卡标志模板看结算画面：是不是磨难关卡。"""

    def __init__(self, template: Path):
        self._template = cv2.imdecode(np.fromfile(template, np.uint8), cv2.IMREAD_COLOR)

    def __call__(self, frame: np.ndarray) -> bool | None:
        """标志是红色的（磨难关卡）时为 True，是别的颜色时为 False；找不到标志、或者标志的红色还没亮起来时为 None。"""
        region = _crop(frame, TOUGH_EMBLEM_REGION)
        scores = np.nan_to_num(cv2.matchTemplate(region, self._template, cv2.TM_CCOEFF_NORMED))
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < _EMBLEM_MIN_SCORE:
            return None
        h, w = self._template.shape[:2]
        hsv = cv2.cvtColor(region[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)

        def red(level: int) -> int:
            return sum(
                cv2.countNonZero(cv2.inRange(hsv, np.array((lo, _RED_SATURATION, level)), np.array((hi, 255, 255))))
                for lo, hi in _RED_HUES
            )

        if red(_RED_LEVEL) > _TOUGH_RED:
            return True
        return None if red(_DIM_RED_LEVEL) > _TOUGH_RED else False


DRONE = "drone"  # 召唤物和关卡装置的职业图标（召唤物图标）
_CARD_BAND = (540, 700)  # 待部署区卡片的职业图标所在的横条，包括拖卡时被选中、抬起来的那张卡
_CARD_RIGHT = 1120  # 最右边一张卡的职业图标在这条竖线右边
_CARD_SCALES = tuple(round(0.8 + 0.05 * k, 2) for k in range(11))  # 卡片上的图标相对模板的大小
_CARD_MIN_SCORE = 0.8
_CARD_ROW = 16  # 同一排卡片的图标上下相差不超过这么多像素（被选中的卡抬起约 12 像素）
_CARD_GAP = 60  # 相邻两张卡的图标至少相隔这么多像素（卡宽约 107 像素）
_PANEL_SCALES = tuple(round(1.4 + 0.1 * k, 2) for k in range(22))  # 面板上的图标比卡片上的大
_PANEL_MIN_SCORE = 0.6
_SCALE_NEAR = 0.2  # 找到过一次以后只在这么大的缩放范围里找：同一个视频里界面大小不变


@dataclass(frozen=True)
class CardIcon:
    """待部署区一张卡上的职业图标：模板左上角在画面上的位置和缩放。"""

    role: str
    x: int
    y: int
    scale: float


def _scores(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        return np.full((1, 1), -1.0, np.float32)
    return np.nan_to_num(cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED), nan=-1.0, posinf=-1.0, neginf=-1.0)


class RoleIcons:
    """拿 MAA 待部署区卡片的职业图标模板定位卡片，以及认信息面板左上角的图标。卡片上的图标是浅底黑图案，
    面板上的是黑底白图案，比卡片上的大，所以认面板时模板反色、去掉四周的边再放大。"""

    def __init__(self, templates: Mapping[str, Path]):
        """templates 是 职业名小写 -> 模板路径（resources.role_icons），各模板一样大。"""
        self._roles = list(templates)
        gray = [cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE) for path in templates.values()]
        self._card = {
            s: [cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for g in gray] for s in _CARD_SCALES
        }
        inverted = [255 - g[3:-3, 4:-4] for g in gray]
        self._panel = {
            s: [cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR) for g in inverted]
            for s in _PANEL_SCALES
        }
        self._card_scale: float | None = None
        self._panel_scale: float | None = None

    def panel(self, frame: np.ndarray) -> bool | None:
        """信息面板左上角是召唤物图标时为 True，是干员的职业图标时为 False，认不出时为 None。
        先在上一次认出召唤物图标时的缩放附近找，找不到再试全部缩放。"""
        region = cv2.cvtColor(_crop(frame, PANEL_ICON_REGION), cv2.COLOR_BGR2GRAY)
        near = self._panel_scale
        best, role, scale = -1.0, "", 0.0
        for scales in ([s for s in _PANEL_SCALES if abs(s - near) <= _SCALE_NEAR] if near else [], _PANEL_SCALES):
            for s in scales:
                for r, template in zip(self._roles, self._panel[s], strict=True):
                    score = float(_scores(region, template).max())
                    if score > best:
                        best, role, scale = score, r, s
            if best >= _PANEL_MIN_SCORE:
                break
        if best < _PANEL_MIN_SCORE:
            return None
        if role == DRONE:
            self._panel_scale = scale
        return role == DRONE

    def cards(self, frame: np.ndarray) -> list[CardIcon]:
        """待部署区各张卡上的职业图标，从左到右。先在最右边一张卡上定出图标的大小和高度，再在同一排里找其他卡。"""
        top = _CARD_BAND[0]
        gray = cv2.cvtColor(frame[top : _CARD_BAND[1]], cv2.COLOR_BGR2GRAY)
        found = self._rightmost(gray[:, _CARD_RIGHT:])
        if found is None:
            return []
        scale, y = found
        templates = self._card[scale]
        row0 = max(0, y - _CARD_ROW)
        band = gray[row0 : y + _CARD_ROW + templates[0].shape[0]]
        scores = np.stack([_scores(band, t) for t in templates])
        best = scores.max(axis=(0, 1))
        icons: list[CardIcon] = []
        for x in np.argsort(-best, kind="stable"):
            if best[x] < _CARD_MIN_SCORE:
                break
            if all(abs(int(x) - i.x) >= _CARD_GAP for i in icons):
                r, row = np.unravel_index(int(scores[:, :, x].argmax()), scores[:, :, x].shape)
                icons.append(CardIcon(self._roles[r], int(x), top + row0 + int(row), scale))
        return sorted(icons, key=lambda i: i.x)

    def _rightmost(self, gray: np.ndarray) -> tuple[float, int] | None:
        """最右边一张卡的图标大小和高度（在 gray 里的行号）；找不到时返回 None。先试上一次定出的大小，
        不行再在全部大小里取最像的。"""

        def best(s: float) -> tuple[float, int]:
            scores = np.max([_scores(gray, t) for t in self._card[s]], axis=0)
            y, _ = np.unravel_index(int(scores.argmax()), scores.shape)
            return float(scores[y].max()), int(y)

        if self._card_scale is not None and (found := best(self._card_scale))[0] >= _CARD_MIN_SCORE:
            return self._card_scale, found[1]
        score, y, s = max((*best(s), s) for s in _CARD_SCALES)
        if score < _CARD_MIN_SCORE:
            return None
        self._card_scale = s
        return s, y


def _inside(frame: np.ndarray, box: tuple[int, int, int, int], min_width: int, min_height: int) -> np.ndarray | None:
    """box（x0, y0, x1, y1）在画面内的部分；截到画面内以后比 min_width × min_height 小时为 None。"""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])
    if x1 - x0 < min_width or y1 - y0 < min_height:
        return None
    return frame[y0:y1, x0:x1]


def _red_share(image: np.ndarray) -> float:
    """一块画面里红色像素的比例。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float((((hue <= 8) | (hue >= 170)) & (sat >= 100) & (val >= 60)).mean())


# 拿起待部署区的卡时，地图上能放的格子涂成绿色高亮（点开场上单位时没有）。只看地图中间、避开左侧面板和右下角的
# 费用、待部署区。calibration 上点开场上单位的侧视画面里，这样的绿色最多约占 2%；拿起卡、还没放到格子上的画面
# 四分之三在 1% 以上，中位数约 4%。DEPLOY_HIGHLIGHT 取点选最大值的两倍。
_HIGHLIGHT_MAP = (440, 80, 1280, 600)
_HIGHLIGHT_HUD = (1040, 470)  # 右下角从这一点往右、往下是费用和待部署区
_HIGHLIGHT_HUE = (40, 80)
_HIGHLIGHT_SAT = 120
_HIGHLIGHT_VAL = 100
DEPLOY_HIGHLIGHT = 0.04


def deploy_highlight(frame: np.ndarray) -> float:
    """侧视机位画面上拿卡时可部署格的绿色高亮占地图中间部分的比例（见 DEPLOY_HIGHLIGHT）。"""
    x0, y0, x1, y1 = _HIGHLIGHT_MAP
    hx, hy = _HIGHLIGHT_HUD
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (hue >= _HIGHLIGHT_HUE[0]) & (hue <= _HIGHLIGHT_HUE[1]) & (sat >= _HIGHLIGHT_SAT) & (val >= _HIGHLIGHT_VAL)
    green[hy - y0 :, hx - x0 :] = False
    return float(green.sum()) / (green.size - (y1 - hy) * (x1 - hx))


_COOLDOWN_RED = 0.6  # 卡片中部的红色像素至少占这么多，算再部署冷却（立绘本身偏红的干员卡约 0.3–0.5）
_CARD_SAME = 6.0  # 卡片上的费用或角标裁图和上一次识别时的平均灰度差小于它，沿用上一次的读数
# 卡片费用原样读不出、只认数字读成把握不够的“0”时，裁图往下挪这么多像素（按图标的缩放换算）再读，避开压在数字上方的
# 费用图标。
_CARD_COST_LOWER = 8


class ScreenReader:
    def __init__(self, recognizer: TextRecognizer, elite_icons: EliteIcons, role_icons: RoleIcons):
        self._ocr = recognizer
        self._elite = elite_icons
        self._roles = role_icons
        # 卡片上的费用和角标很少变：裁图和上一次识别时差不多就沿用读数。键是 (哪一项, 职业, 位置)
        self._card_texts: dict[tuple[str, str, int], tuple[np.ndarray, int | None]] = {}
        # COST_REGIONS 各位置到目前为止“这一帧读出费用、把握最高”的次数。扫描时按整个文件累计，pipeline.scan 再按对局
        # 重新计票；选定对局以后，analyze 换成这个对局结束时的票数，再逐帧读部署前后的画面。
        self.cost_votes = [0] * len(COST_REGIONS)

    def _text(self, frame: np.ndarray, region: tuple[int, int, int, int], pad: int = 0) -> str | None:
        image = _crop(frame, region)
        if pad:
            image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        text = self._ocr(image)
        return text.text if text.score >= _MIN_SCORE else None

    def _cost_reads(self, frame: np.ndarray) -> tuple[tuple[int | None, float], ...]:
        """COST_REGIONS 的每个位置都只认数字（和数字前面的负号）地读一次：(读数, 把握)，读不出时是 (None, 0)。
        费用可以是负数（有的关卡和干员会让费用降到 0 以下），负号读得出时读数是负数。"""
        reads = []
        for region in COST_REGIONS:
            text = self._ocr(_crop(frame, region), digits=True)
            readable = text.score >= _MIN_SCORE and _COST.fullmatch(text.text)
            reads.append((int(text.text), text.score) if readable else (None, 0.0))
        return tuple(reads)

    def cost(self, frame: np.ndarray) -> int | None:
        """右下角的费用。每个位置各读一次，读出费用而且把握最高的位置记一票；返回到目前为止票数最多的位置上的读数。
        那个位置这一帧读不出时为 None，不改用别的位置，免得读到别处的数字。"""
        reads = self._cost_reads(frame)
        vote(self.cost_votes, reads)
        return reads[leading(self.cost_votes)][0]

    def kills(self, frame: np.ndarray) -> int | None:
        """顶部的击杀数。先按原样识别，读不成“数字/数字”时补边再识别一次。"""
        for pad in (0, _KILLS_PAD):
            text = self._text(frame, KILLS_REGION, pad)
            if text is not None and (killed := _KILLS.fullmatch(text)):
                return int(killed[1])
        return None

    def life(self, frame: np.ndarray) -> int | None:
        """顶部的目标生命：先找白色的塔图标，再读它右侧偏红的数字。读不出时为 None。"""
        band = cv2.cvtColor(_crop(frame, _LIFE_ICON_BAND), cv2.COLOR_BGR2HSV)
        white = ((band[..., 1] < 50) & (band[..., 2] > 120)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        if count < 2:
            return None
        x, y, width, height, area = (int(v) for v in stats[1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())])
        if area < _LIFE_ICON_AREA:
            return None
        right = _LIFE_ICON_BAND[0] + x + width
        box = (right + _LIFE_OFFSET[0], y - 2, right + _LIFE_OFFSET[1], min(_LIFE_ICON_BAND[3], y + height + 4))
        image = _inside(frame, box, 10, 10)
        if image is None:
            return None
        # 只留偏红的像素：红色分量比另外两个高出多少。背景透过半透明的顶栏，所以按这一块里最红处的比例取阈值
        pixels = image.astype(np.int32)
        red = pixels[..., 2] - np.maximum(pixels[..., 0], pixels[..., 1])
        mask = (red > max(18, 0.45 * np.percentile(red, 99))).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        digits = [s for s in stats[1:count].tolist() if s[2] <= 20 and 11 <= s[3] <= 26 and s[4] >= 14]
        if not digits:
            return None
        x0, x1 = min(s[0] for s in digits), max(s[0] + s[2] for s in digits)
        y0, y1 = min(s[1] for s in digits), max(s[1] + s[3] for s in digits)
        # 换成白底黑字、四周留边再识别
        level = max(1, np.percentile(red[y0:y1, x0:x1], 98))
        gray = np.clip(red * (255 / level), 0, 255).astype(np.uint8)
        gray = gray[max(0, y0 - 3) : y1 + 3, max(0, x0 - 5) : x1 + 5]
        gray = 255 - cv2.copyMakeBorder(gray, 6, 6, 10, 10, cv2.BORDER_CONSTANT, value=0)
        big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        text = re.sub(r"\D", "", self._ocr(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR), digits=True).text)
        if not text and (x1 - x0) / (y1 - y0) < 0.55:
            return 1  # 单独一个“1”太窄，文字识别常读不出
        return int(text) if text else None

    def title(self, frame: np.ndarray) -> str | None:
        """开场标题里的关卡代号；悖论模拟的开场标题读成 PARADOX_TITLE（叠在战斗画面上时可能带着背景里读出的杂字），
        要求上面有“OPERATION”一行。"""
        text = self._text(frame, TITLE_REGION)
        if not text:
            return None
        if PARADOX_TITLE in text:
            return PARADOX_TITLE if _OPERATION in (self._text(frame, OPERATION_REGION) or "").upper() else None
        return normalize_stage_code(text)

    def settlement_code(self, frame: np.ndarray) -> str | None:
        """结算画面左上角读到的关卡代号一行（大写、统一连字符、去掉空格，可能带着杂字）；读不出时为 None。"""
        text = self._text(frame, SETTLEMENT_CODE_REGION)
        return text.upper().translate(_DASHES).replace(" ", "") if text else None

    def stage_name(self, frame: np.ndarray) -> str | None:
        text = self._ocr(_crop(frame, STAGE_NAME_REGION)).text.strip()
        return text or None

    def side_panel(self, frame: np.ndarray) -> bool:
        """左侧有信息面板（侧视机位）：页签里有「技能」「天赋」或「特性」。召唤物和关卡装置的面板可能只有「特性」。"""
        tabs = self._text(frame, PANEL_TABS_REGION) or ""
        return any(tab in tabs for tab in ("技能", "天赋", "特性"))

    def pause_text(self, frame: np.ndarray) -> bool:
        """画面中央有暂停时的“暂停中”或“PAUSE”字样。字是半透明的，识别把握不高，不设把握下限，只认字形（calibration
        的侧视机位帧上，有这两行字的帧两行至少读出一行，没有的帧都读不出这样的字）。"""
        return any(_PAUSE_TEXT.search(self._ocr(_crop(frame, region)).text.upper()) for region in PAUSE_REGIONS)

    def skill_stop(self, frame: np.ndarray, center: tuple[float, float] | None) -> bool:
        """点选面板上技能按钮显示 STOP（技能正在持续，按下就提前结束）。center 是点选菱形的中心（找不到时用
        SELECT_CENTER）：按钮在它右下方，按 STOP_ROWS 从上往下逐行识别，有一行读成“STOP”就算。"""
        return self._skill_button(frame, center, _STOP_TEXT)

    def skill_ready(self, frame: np.ndarray, center: tuple[float, float] | None) -> bool:
        """点选面板上技能按钮显示 READY（技力满了，按下就放技能）。按钮位置同 skill_stop。"""
        return self._skill_button(frame, center, _READY_TEXT)

    def _skill_button(self, frame: np.ndarray, center: tuple[float, float] | None, pattern: re.Pattern[str]) -> bool:
        cx, cy = center if center is not None else SELECT_CENTER
        height, width = frame.shape[:2]
        x0, x1 = max(0, round(cx + STOP_X[0])), min(width, round(cx + STOP_X[1]))
        for dy in STOP_ROWS:
            y0 = round(cy + dy)
            y1 = min(height, y0 + STOP_HEIGHT)
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            text = self._ocr(frame[y0:y1, x0:x1])
            if text.score >= _STOP_SCORE and pattern.search(text.text.upper()):
                return True
        return False

    def summon_panel(self, frame: np.ndarray) -> bool | None:
        """信息面板左上角是召唤物图标（召唤物和关卡装置）时为 True，是职业图标（干员）时为 False，认不出时为 None。"""
        return self._roles.panel(frame)

    def remaining(self, frame: np.ndarray) -> int | None:
        """费用下方的“剩余可放置角色：N”。REMAINING_REGIONS 的每个位置都读一次，取读出数字、把握最高的那个。"""
        best: tuple[float, int] | None = None
        for region in REMAINING_REGIONS:
            text = self._ocr(_crop(frame, region))
            found = _REMAINING.search(text.text)
            if found and text.score >= _REMAINING_SCORE and (best is None or text.score > best[0]):
                best = (text.score, int(found[1]))
        return best[1] if best else None

    def cards(self, frame: np.ndarray) -> tuple[Card, ...]:
        """待部署区的卡片，从左到右。各项相对卡片左上角职业图标的位置按图标的缩放换算。费用的裁图被画面边缘截掉
        一部分、数量角标的裁图太小、卡片主体的裁图有三分之一以上在画面外（图标贴着画面右边或下边，多半是误检）时，
        这一项读不出（None）。"""
        height, width = frame.shape[:2]
        cards = []
        for icon in self._roles.cards(frame):
            s, x, y = icon.scale, icon.x, icon.y
            cost_box = (x + round(29 * s), max(0, y - 2), x + round(69 * s), y + round(26 * s))
            cost = _inside(frame, cost_box, cost_box[2] - cost_box[0], cost_box[3] - cost_box[1])
            count = _inside(frame, (x + round(45 * s), y + round(95 * s), x + round(90 * s), y + round(122 * s)), 8, 8)
            body_box = (x - round(20 * s), y + round(30 * s), x + round(76 * s), y + round(80 * s))
            body = _inside(frame, body_box, (body_box[2] - body_box[0]) * 2 // 3, (body_box[3] - body_box[1]) * 2 // 3)
            key = (icon.role, x // 10)
            cards.append(
                Card(
                    role=icon.role,
                    cost=None if cost is None else self._card_text(("cost", *key), cost, self._card_cost_reader(s)),
                    count=None if count is None else self._card_text(("count", *key), count, self._card_count),
                    cooldown=None if body is None else _red_share(body) >= _COOLDOWN_RED,
                    box=(
                        max(0, x - round(26 * s)),
                        max(0, y - 4),
                        min(width, x + round(80 * s)),
                        min(height, y + round(110 * s)),
                    ),
                )
            )
        return tuple(cards)

    def _card_text(
        self, key: tuple[str, str, int], image: np.ndarray, read: Callable[[np.ndarray], int | None]
    ) -> int | None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        seen = self._card_texts.get(key)
        if seen is not None and seen[0].shape == gray.shape and float(np.abs(seen[0] - gray).mean()) < _CARD_SAME:
            return seen[1]
        value = read(image)
        self._card_texts[key] = (gray, value)
        return value

    def _card_cost_reader(self, scale: float) -> Callable[[np.ndarray], int | None]:
        """卡片右上角费用的读法。先按原样识别；读不出时只补读一种情况：单独一个“0”和上方的费用图标连在一起，原样识别
        常读成“ǒ”这类字符。补读只认数字地读原裁图，读成“0”时才算：把握够了就是 0，不够再读往下挪开 _CARD_COST_LOWER
        像素（按图标的缩放换算）、避开费用图标的裁图，也读成有把握的“0”才算。补读不接受别的数字：两位数的费用只读出
        一位时（13 读成 3）会被当成另一个费用的卡。"""

        def read(image: np.ndarray) -> int | None:
            text = self._ocr(image)
            if text.score >= _MIN_SCORE and _CARD_COST.fullmatch(text.text):
                return int(text.text)
            zero = self._ocr(image, digits=True)
            if zero.text != "0":
                return None
            if zero.score < _MIN_SCORE:
                zero = self._ocr(image[round(_CARD_COST_LOWER * scale) :], digits=True)
            return 0 if zero.text == "0" and zero.score >= _MIN_SCORE else None

        return read

    def _card_count(self, image: np.ndarray) -> int | None:
        text = self._ocr(image)
        found = _COUNT.fullmatch(text.text.strip())
        return int(found[1]) if found and text.score >= _COUNT_SCORE else None

    def _line(self, image: np.ndarray | None) -> Text | None:
        """一行文字的读数，带 OCR 置信度；什么都没读出时返回 None。"""
        if image is None:
            return None
        text = self._ocr(image)
        return text if text.text.strip() else None

    def panel(self, frame: np.ndarray) -> PanelText:
        """拖卡时左侧信息面板上的干员名、技能名、等级和精英化图标。名字和技能名按面板实际的位置读（见 panel_regions）。"""
        level = self._text(frame, PANEL_LEVEL_REGION)
        name_region, skill_region = panel_regions(frame)
        return PanelText(
            name=self._line(_widen_narrow(leading_text(_crop(frame, name_region)))),
            skill=self._line(leading_text(_crop(frame, skill_region))),
            level=int(level) if level is not None and level.isdigit() and len(level) <= 2 else None,
            elite=self._elite(frame),
            name_region=name_region,
            skill_region=skill_region,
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
        """一帧的画面状态和读数，费用按到目前为止票数最多的位置读（见 cost）。want_title 为真时也读开场标题。
        至少一个位置读得出费用时也读击杀数；两样都读得出时，读数里带着按别的位置读费用时的结果（见 Reading.at）。"""
        title = self.title(frame) if want_title else None
        stage_name = self.stage_name(frame) if title else None
        reads = self._cost_reads(frame)
        vote(self.cost_votes, reads)
        kills = self.kills(frame) if any(value is not None for value, _ in reads) else None
        if kills is None:
            return replace(self._other(frame, title, stage_name), cost_reads=reads)
        battle = self._battle(frame, kills, title, stage_name)
        other = self._other(frame, title, stage_name) if any(value is None for value, _ in reads) else None
        return replace(battle, cost_reads=reads, hud=Hud(battle, other)).at(leading(self.cost_votes))

    def _battle(self, frame: np.ndarray, kills: int, title: str | None, stage_name: str | None) -> Reading:
        """战斗画面的读数，费用另填。"""
        remaining = self.remaining(frame)
        if self.side_panel(frame):
            return Reading(
                Screen.BATTLE_SIDE,
                kills=kills,
                title=title,
                stage_name=stage_name,
                remaining=remaining,
                paused=self.pause_text(frame),
            )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return Reading(
            Screen.BATTLE,
            kills=kills,
            level=round(float(_crop(gray, FIELD_REGION).mean()), 1),
            speed=speed_from_icon(_crop(gray, SPEED_ICON_REGION)),
            title=title,
            stage_name=stage_name,
            remaining=remaining,
            cards=self.cards(frame),
        )

    def _other(self, frame: np.ndarray, title: str | None, stage_name: str | None) -> Reading:
        """不是战斗画面时的画面状态和读数。"""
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
