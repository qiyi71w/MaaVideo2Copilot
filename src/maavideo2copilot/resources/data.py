"""在一组固定 SHA 上查询关卡地图、干员、技能和模型。"""

import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from maavideo2copilot.observation import SkillTrigger
from maavideo2copilot.resources import upstream as up
from maavideo2copilot.resources import validate
from maavideo2copilot.resources.cache import ResourceCache
from maavideo2copilot.resources.errors import ResourceError, UnknownOperator

# 地图格子的 buildableType 允许的干员 position：1 近战位，2 远程位，3 两种都可以；其他值不可部署。
BUILDABLE_POSITIONS: dict[int, frozenset[str]] = {
    1: frozenset({"MELEE"}),
    2: frozenset({"RANGED"}),
    3: frozenset({"MELEE", "RANGED"}),
}
# 职业特性里写明可以额外放置的位置，例如钩索师、推击手是近战干员，特性写着“可以放置于远程位”。
_TRAIT_POSITIONS = {"可以放置于远程位": "RANGED", "可以放置于近战位": "MELEE"}
_LEVEL_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.#-]*")  # levelId 里的一段路径；不允许 .. 和空段
_PARADOX_PREFIX = "mem_"  # 悖论模拟关卡的关卡 id 前缀；MAA 关卡总表里这类关卡的代号就是关卡 id


@dataclass(frozen=True)
class StageInfo:
    stage_id: str  # 如 act56side_ex04#f#（突袭）
    level_id: str
    code: str  # 关卡代号，如 DS-EX-4；普通和突袭共用
    name: str
    width: int
    height: int
    filename: str


@dataclass(frozen=True)
class StageMap:
    info: StageInfo
    width: int
    height: int
    # tiles[行][列]，行号自上而下；每格含 buildableType、heightType、tileKey 等字段。
    tiles: list[list[dict[str, Any]]]
    # view[0] 常规机位，view[1] 侧视机位。
    view: list[list[float]]


@dataclass(frozen=True)
class Operator:
    char_id: str
    name: str
    position: str  # MELEE / RANGED
    profession: str
    range_ids: tuple[str, ...]  # 按精英阶段排列
    trait_positions: frozenset[str] = frozenset()  # 职业特性额外允许放置的位置

    @property
    def tile_positions(self) -> frozenset[str]:
        """能放置的格子对应的 position：自己的 position，加上职业特性额外允许的。和 BUILDABLE_POSITIONS 比对。"""
        return frozenset({self.position} - {""}) | self.trait_positions


@dataclass(frozen=True)
class Skill:
    skill_id: str
    name: str
    trigger: SkillTrigger = SkillTrigger.MANUAL  # 技能表的 skillType：手动、自动或被动
    gives_cost: bool = False  # 技能会直接给部署费用（说明里写着获得、回复费用），见 gives_cost
    charges: int = 1  # 最多充能几次（spData.maxChargeTime）
    # 不开技能也一直生效、随所带技能不同的效果：说明里有“被动：”一段，或者带这个技能时召唤物换成别的（干员表技能条目的
    # overrideTokenKey），例如令的三个技能决定召唤物能放近战位还是远程位。见 passive_effect
    passive_effect: bool = False
    # 技能机制（技能表各等级的 duration、spData；技能等级不知道，只给区间）：
    # duration 是持续的游戏秒数（最短、最长）；瞬发、按弹药或可随时关闭的持续时间不定时为 None
    duration: tuple[float, float] | None = None
    # recharge 是技力从放完到再次回满要的游戏秒数（最短、最长）：技力随时间回复时按技力消耗计，最快按 SP_BOOST 倍回复
    # （别的干员、天赋的外部回复）；靠攻击或受击回复时说不准，为 None
    recharge: tuple[float, float] | None = None
    # 放过以后技能会自己再次生效、头顶再出现一段生效标记：说明里有“过载”（技能期间技力回满进入过载），或者特性
    # 让干员受到致命伤时自己切换状态（结城理这样的替身干员）
    reactivates: bool = False
    # 放出来以后待部署区立即多出这名干员的召唤物卡（说明里写着立即获得召唤物，例如望的“立即获得{cnt}枚棋子”），见
    # gives_token
    gives_token: bool = False


@dataclass(frozen=True)
class Token:
    """召唤物或关卡装置的数据条目。名字取自 MAA 的单位数据，费用取自游戏数据。"""

    token_id: str  # 如 token_10002_kalts_mon3tr、trap_341_dsjtzd
    name: str
    costs: tuple[int, ...]  # 各阶段的部署费用
    # 攻击范围随朝向变化（按四个方向旋转后不完全相同）。这样的单位部署时会出现朝向选择界面；范围旋转后不变或没有攻击
    # 范围的单位（棋子、障碍物、自爆榴弹）没有朝向选择界面。
    directional: bool = False
    # 离场时会造成伤害（被触发、爆炸或被击倒以后伤害周围的敌人，例如棋子、自爆榴弹、Mon3tr）：说明文字里有这样的写法
    # （见 leave_damage）。这样的单位离场的那一刻可能一下子打倒好几个敌人。
    leave_damage: bool = False


@dataclass(frozen=True)
class TokenCard:
    """单关文件 predefines.tokenCards 的一项：本关待部署区里的关卡装置卡。"""

    token: Token
    count: int  # 初始数量
    hidden: bool  # 编队时才选的卡（游戏数据里 hidden 为 true）


@dataclass(frozen=True)
class TokenInst:
    """单关文件 predefines.tokenInsts 的一项：预先摆在地图上的关卡装置。"""

    token: Token
    location: tuple[int, int]  # 格子 (列, 行)，与作业和关卡地图一样行号自上而下
    hidden: bool


@dataclass(frozen=True)
class CostOptions:
    """关卡的部署费用参数：单关文件 options 的 initialCost、maxCost、costIncreaseTime，加上 runes 里对本关（普通或突袭）
    生效的修改。runes 的难度对不上普通和突袭（例如只对剧情模式生效）、说不准生效没有时，对应的一项为 None。"""

    initial: int | None  # 初始费用
    max: int | None  # 费用上限
    interval: float | None  # 自然回复 1 点费用的游戏秒数


# professionMask 写成整数时的职业位，和职业名对应
_PROFESSION_BITS = {
    "WARRIOR": 1,
    "SNIPER": 2,
    "TANK": 4,
    "MEDIC": 8,
    "SUPPORT": 16,
    "CASTER": 32,
    "SPECIAL": 64,
    "TOKEN": 128,
    "TRAP": 256,
    "PIONEER": 512,
}


@dataclass(frozen=True)
class CharCostRune:
    """单关文件 runes 里改单位部署费用的一项：char_cost_mul、cbuff_char_cost 把费用乘以 scale，char_cost_add 加上
    value（例如 OS-S-5 突袭下近卫和重装的费用 ×2）。"""

    scale: float  # 乘数；加法的一项为 1
    add: float  # 加数；乘法的一项为 0
    professions: int | None  # professionMask 的职业位（见 _PROFESSION_BITS）；读不懂时为 None
    buildable: str  # buildableMask：ALL、MELEE、RANGED 等
    char_id: str | None  # blackboard 里写了 char 或 char_id 时只对这个单位生效
    normal: bool | None  # 对普通生效没有，同 _rune_applies；数值读不懂时生效的一种也算说不准
    raid: bool | None

    def reaches(self, op: Operator) -> bool | None:
        """作用到这名干员没有；说不准时为 None。"""
        if self.char_id is not None:
            return self.char_id == op.char_id
        bit = _PROFESSION_BITS.get(op.profession)
        if self.professions is None or bit is None:
            return None
        if not self.professions & bit:
            return False
        if self.buildable == "ALL":
            return True
        if self.buildable in ("MELEE", "RANGED") and op.position in ("MELEE", "RANGED"):
            return self.buildable == op.position
        return None


@dataclass(frozen=True)
class StageLevel:
    """单关文件里的关卡装置、部署费用参数和目标生命。普通和突袭两条关卡记录共用一个单关文件，费用参数和目标生命按难度
    各算一份（runes 可能只对其中一种生效），用哪份要看对局实际打的难度，见 cost。"""

    token_cards: tuple[TokenCard, ...]
    token_insts: tuple[TokenInst, ...]
    normal_cost: CostOptions
    raid_cost: CostOptions
    # 本关的关卡装置（tokenCards 和 tokenInsts）里，技能或天赋的说明提到部署费用的装置名字，例如指挥终端的技能消耗费用：
    # 点开这样的装置时费用可能因关卡机制变化
    cost_devices: frozenset[str]
    char_runes: tuple[CharCostRune, ...] = ()  # 改单位部署费用的 runes，见 char_costs
    # 普通、突袭下的目标生命，见 life_points；说不准时为 None
    normal_life: int | None = None
    raid_life: int | None = None

    def cost(self, raid: bool | None) -> CostOptions:
        """对局打的难度下的部署费用参数：raid 为真是突袭、为假是普通；为 None 时说不准打的是哪种（兼容），两种难度下
        不一样的那一项为 None。"""
        if raid is not None:
            return self.raid_cost if raid else self.normal_cost
        a, b = self.normal_cost, self.raid_cost
        return CostOptions(
            a.initial if a.initial == b.initial else None,
            a.max if a.max == b.max else None,
            a.interval if a.interval == b.interval else None,
        )

    def char_costs(self, op: Operator, cost: int, raid: bool) -> frozenset[int] | None:
        """数据里的费用 cost（已减潜能）在本关普通（raid 为假）或突袭下卡上显示的费用：对这种难度生效、作用到这名干员的
        runes 先乘后加，乘出小数时向下、向上取整都算。有说不准生效没有、作用到没有的 rune 时为 None。"""
        scale, add = 1.0, 0.0
        for rune in self.char_runes:
            applies, reaches = (rune.raid if raid else rune.normal), rune.reaches(op)
            if applies is False or reaches is False:
                continue
            if applies is None or reaches is None:
                return None
            scale *= rune.scale
            add += rune.add
        value = max(0.0, cost * scale + add)
        return frozenset({math.floor(value), math.ceil(value)})


@dataclass(frozen=True)
class OcrModels:
    det: Path
    rec: Path
    keys: Path


def _load_json(path: Path) -> Any:
    with path.open("rb") as f:
        return json.load(f)


def _phase_costs(entry: dict[str, Any]) -> tuple[int, ...]:
    """游戏数据条目各阶段的部署费用；某阶段没写费用时跳过。"""
    costs = []
    for phase in entry.get("phases") or []:
        frames = phase.get("attributesKeyFrames") or []
        cost = frames[0].get("data", {}).get("cost") if frames else None
        if isinstance(cost, int):
            costs.append(cost)
    return tuple(costs)


def potential_cost_cut(entry: dict[str, Any]) -> int:
    """游戏数据条目的潜能一共能减几点部署费用：potentialRanks 里加在 COST 上的负数之和（满潜能时的减费）。"""
    total = 0.0
    for rank in entry.get("potentialRanks") or []:
        buff = rank.get("buff") if isinstance(rank, dict) else None
        attributes = buff.get("attributes") if isinstance(buff, dict) else None
        modifiers = attributes.get("attributeModifiers") if isinstance(attributes, dict) else None
        for m in modifiers or []:
            if (
                isinstance(m, dict)
                and m.get("attributeType") == "COST"
                and m.get("formulaItem") == "ADDITION"
                and _number(m.get("value"))
                and m["value"] < 0
            ):
                total -= m["value"]
    return round(total)


def range_turns(cells: Iterable[Iterable[int]]) -> bool:
    """攻击范围（格子偏移）转 90 度以后和原来不同：朝向会改变它覆盖的格子。"""
    shape = {(dx, dy) for dx, dy in cells}
    return {(-dy, dx) for dx, dy in shape} != shape


# 技能和天赋说明里和方向有关的词（宁可多算：多算只会多问一次朝向）。从游戏数据里攻击范围旋转对称的干员的说明中整理，
# 再补上同义的说法。单独的“后”“前”太常见（“部署后”“之前”），不算。
FACING_WORDS = (
    "方向",
    "朝向",
    "前方",
    "向前",
    "正前",
    "前面",
    "面前",
    "前排",
    "身前",
    "身后",
    "背后",
    "后方",
    "后面",
    "向后",
    "后排",
    "两侧",
    "侧面",
    "侧方",
    "左右",
    "直线",
)
_FACING_WORDS = re.compile("|".join(FACING_WORDS))
_TAG = re.compile(r"<[^>]*>")
_TRIGGERS = {"MANUAL": SkillTrigger.MANUAL, "AUTO": SkillTrigger.AUTO, "PASSIVE": SkillTrigger.PASSIVE}
# 技能说明里“获得、回复、返还部署费用”的写法：“立即获得{cost}点部署费用”“逐渐回复总共{value}点部署费用”
# “击败敌人后部署费用回复+{cost}”。只消耗费用（“消耗10点部署费用”）、只改待部署区费用的技能不算。
_GIVES_COST = re.compile(r"(获得|回复|返还|恢复)[^。；，\n]*?费用|费用回复")


_PASSIVE = re.compile(r"(^|\\n|\n)被动[：:]")


def passive_effect(entry: dict[str, Any], levels: Iterable[dict[str, Any]]) -> bool:
    """技能带不开也生效的效果：干员表的技能条目换了召唤物（overrideTokenKey），或者说明里有“被动：”一段。"""
    return bool(entry.get("overrideTokenKey")) or any(
        _PASSIVE.search(_TAG.sub("", level.get("description") or "")) for level in levels
    )


def gives_cost(levels: Iterable[dict[str, Any]]) -> bool:
    """技能会不会直接给部署费用：各等级的说明里有获得、回复费用的写法（技能数值里的费用项在说明里写成这样）。"""
    return any(_GIVES_COST.search(_TAG.sub("", level.get("description") or "")) for level in levels)


def gives_token(levels: Iterable[dict[str, Any]], summons: Iterable[str]) -> bool:
    """技能放出来以后待部署区会不会立即多出召唤物卡：各等级的说明里，同一句（到句号、分号、逗号或换行为止）先写
    “立即获得”或“立刻获得”，后写这名干员的一种召唤物（summons 是召唤物的名字），例如“立即获得{cnt}枚棋子”
    “立刻获得战术锚点”。技能结束时才获得的（“技能结束后获得一个可靠电池”）、只是让召唤物可以部署的不算。"""
    names = [re.escape(n) for n in dict.fromkeys(summons) if n]
    if not names:
        return False
    pattern = re.compile(r"(立即|立刻)获得(?:(?!\\n)[^。；，\n])*?(" + "|".join(names) + ")")
    return any(pattern.search(_TAG.sub("", level.get("description") or "")) for level in levels)


# 外部技力回复最多让技力回复快到自然回复的几倍：区间的下限按它算（例如有回复技力的辅助干员在场）
SP_BOOST = 2.0
_TIME_SP = "INCREASE_WITH_TIME"  # 技力随时间回复（spData.spType）
# 放过以后会自己再次生效：技能说明里的“过载”，特性里受到致命伤时不撤退、切换状态的替身干员
_REACTIVATES = re.compile(r"过载|受到致命伤时不撤退")
# 自己会移动到别的格子：技能、天赋或特性的说明里写着“移动至”“移动到”（予愿安洁莉娜、凯尔希·思衡托等）
_MOVES = re.compile(r"移动(至|到)")


def skill_duration(levels: Sequence[dict[str, Any]]) -> tuple[float, float] | None:
    """技能持续的游戏秒数（各等级的最短、最长）；有一个等级不是正数（瞬发、按弹药、持续时间不定）时为 None。"""
    values = [lv.get("duration") for lv in levels]
    if not values or not all(isinstance(v, int | float) and v > 0 for v in values):
        return None
    return float(min(values)), float(max(values))


def skill_recharge(levels: Sequence[dict[str, Any]]) -> tuple[float, float] | None:
    """技力从 0 回满要的游戏秒数：随时间回复的技能按各等级的技力消耗，最快 SP_BOOST 倍、最慢自然回复；靠攻击或受击
    回复（回复速度由战况决定）时为 None。"""
    sp = [lv.get("spData") for lv in levels]
    if not sp or not all(isinstance(s, dict) and s.get("spType") == _TIME_SP for s in sp):
        return None
    costs = [s.get("spCost") for s in sp]
    if not all(isinstance(c, int | float) and c > 0 for c in costs):
        return None
    return min(costs) / SP_BOOST, float(max(costs))


def reactivates(levels: Iterable[dict[str, Any]], trait: str) -> bool:
    """放过以后技能会自己再次生效：各等级的说明或干员的特性说明对得上 _REACTIVATES。"""
    texts = [_TAG.sub("", lv.get("description") or "") for lv in levels] + [trait]
    return any(_REACTIVATES.search(t) for t in texts)


# 单位离场时会造成伤害的写法：同一句里先说怎样离场（被触发、爆炸、被击倒、自毁），后说伤害或摧毁。“棋子触发时……
# 法术伤害”“爆炸后摧毁周围所有翻板”“Mon3tr在被击倒后……造成1200点真实伤害”。
_LEAVE_DAMAGE = re.compile(r"(触发|爆炸|被击倒|被击破|被摧毁|自毁)[^。；\n]*?(伤害|摧毁)")
_SENTENCE = re.compile(r"[。；\n]|\\n")


def leave_damage(texts: Iterable[str], name: str | None = None) -> bool:
    """说明文字 texts 表明单位离场时会造成伤害（见 _LEAVE_DAMAGE）。name 不为 None 时 texts 是主人（召唤它的干员）的说明，
    只看提到 name 的句子。"""
    return any(
        _LEAVE_DAMAGE.search(sentence)
        for text in texts
        for sentence in _SENTENCE.split(_TAG.sub("", text))
        if name is None or name in sentence
    )


# 单关文件 runes 里改部署费用参数的几种：键 -> (改哪一项, blackboard 里数值的键)。回费速度乘以 scale（回 1 点费用的时间
# 除以它）；费用上限改成 max_cost；初始费用加上数值。其余和费用有关的 runes（例如 char_cost_mul 改干员的部署费用）不改
# 这三项。
_COST_RUNES = {
    "global_cost_recovery_mul": ("interval", "scale"),
    "cbuff_cost_recovery": ("interval", "scale"),
    "cbuff_max_cost": ("max", "max_cost"),
    "global_initial_cost_add": ("initial", "value"),
    "cbuff_initial_cost": ("initial", "cost"),
}
_RAID_SUFFIX = "#f#"


def _rune_applies(mask: Any, stage_id: str) -> bool | None:
    """runes 的 difficultyMask 对这一关生效没有：ALL（或没写）都生效，FOUR_STAR 只对突袭生效，NORMAL 只对普通生效，EASY
    只对剧情模式的关卡（关卡 id 以 easy_ 开头）生效；剧情模式的关卡上 NORMAL 说不准，其他取值（例如 SIX_STAR）也说不准，
    返回 None。"""
    raid, easy = stage_id.endswith(_RAID_SUFFIX), stage_id.startswith("easy_")
    if mask in (None, "ALL"):
        return True
    if mask == "FOUR_STAR":
        return raid
    if mask == "EASY":
        return easy
    if mask == "NORMAL" and not easy:
        return not raid
    return None


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def cost_options(data: dict[str, Any], stage_id: str) -> CostOptions:
    """单关文件里这一关（stage_id 区分普通和突袭）的部署费用参数，见 CostOptions。"""
    options = data.get("options") or {}
    values: dict[str, float | None] = {
        item: value if _number(value := options.get(key)) else None
        for item, key in (("initial", "initialCost"), ("max", "maxCost"), ("interval", "costIncreaseTime"))
    }
    for rune in data.get("runes") or []:
        what = _COST_RUNES.get(rune.get("key"))
        if what is None:
            continue
        item, key = what
        applies = _rune_applies(rune.get("difficultyMask"), stage_id)
        current = values[item]
        if applies is False or current is None:
            continue
        number = next(
            (b.get("value") for b in rune.get("blackboard") or [] if isinstance(b, dict) and b.get("key") == key), None
        )
        if applies is None or not _number(number) or (number <= 0 and item != "initial"):
            values[item] = None  # 说不准对这一关生效没有，或者数值不合理：这一项说不准
        elif item == "interval":
            values[item] = current / number
        elif item == "max":
            values[item] = number
        else:
            values[item] = current + number
    initial, top, interval = values["initial"], values["max"], values["interval"]
    return CostOptions(
        round(initial) if initial is not None else None,
        round(top) if top is not None else None,
        interval if interval is not None and interval > 0 else None,
    )


_LIFE_RUNES = ("global_lifepoint", "gbuff_lifepoint")  # 单关文件 runes 里改目标生命的几种，把它改成 value


def life_points(data: dict[str, Any], stage_id: str) -> int | None:
    """单关文件里这一关（stage_id 区分普通和突袭）的目标生命：options 的 maxLifePoint，被对这一关生效的 runes 覆盖。
    没写、数值不合理或说不准 runes 生效没有时为 None。"""
    life = (data.get("options") or {}).get("maxLifePoint")
    for rune in data.get("runes") or []:
        if rune.get("key") not in _LIFE_RUNES:
            continue
        applies = _rune_applies(rune.get("difficultyMask"), stage_id)
        if applies is None:
            return None
        if applies:
            board = rune.get("blackboard") or []
            life = next((b.get("value") for b in board if isinstance(b, dict) and b.get("key") == "value"), None)
    return round(life) if _number(life) and life > 0 else None


# 单关文件 runes 里改单位部署费用的几种：键 -> blackboard 里数值的键。scale 乘到费用上，value 加到费用上
_CHAR_COST_RUNES = {"char_cost_mul": "scale", "cbuff_char_cost": "scale", "char_cost_add": "value"}


def _profession_mask(mask: Any) -> int | None:
    """professionMask 的职业位：整数原样取；写成职业名（例如 "TRAP"，几个时用分隔符连起来）时按名字换算。读不懂时
    返回 None。"""
    if isinstance(mask, int) and not isinstance(mask, bool):
        return mask
    names = re.split(r"[^A-Z]+", mask) if isinstance(mask, str) else []
    names = [n for n in names if n]
    if not names or any(n not in _PROFESSION_BITS for n in names):
        return None
    return sum(_PROFESSION_BITS[n] for n in set(names))


def char_cost_runes(data: dict[str, Any], stage_id: str) -> tuple[CharCostRune, ...]:
    """单关文件里改单位部署费用的 runes，见 CharCostRune。stage_id 是普通那一关的 id。"""
    result = []
    for rune in data.get("runes") or []:
        key = _CHAR_COST_RUNES.get(rune.get("key")) if isinstance(rune, dict) else None
        if key is None:
            continue
        board = {b.get("key"): b for b in rune.get("blackboard") or [] if isinstance(b, dict)}
        number = (board.get(key) or {}).get("value")
        char = next(
            (v for k in ("char", "char_id") if isinstance(v := (board.get(k) or {}).get("valueStr"), str) and v), None
        )
        mask = rune.get("difficultyMask")
        normal, raid = _rune_applies(mask, stage_id), _rune_applies(mask, stage_id + _RAID_SUFFIX)
        if not _number(number):  # 数值读不懂：生效的那种难度下说不准
            normal, raid, number = normal and None, raid and None, 1 if key == "scale" else 0
        scale, add = (float(number), 0.0) if key == "scale" else (1.0, float(number))
        buildable = rune.get("buildableMask")
        result.append(
            CharCostRune(
                scale,
                add,
                _profession_mask(rune.get("professionMask")),
                buildable if isinstance(buildable, str) else "ALL",
                char,
                normal,
                raid,
            )
        )
    return tuple(result)


class Resources:
    """一组固定 SHA 上的资源。文件按需从缓存取，缺失时下载。"""

    def __init__(self, cache: ResourceCache, maa_sha: str, gamedata_sha: str):
        self._cache = cache
        self.maa_sha = maa_sha
        self.gamedata_sha = gamedata_sha

    @property
    def versions(self) -> dict[str, str]:
        return {up.MAA.key: self.maa_sha, up.GAMEDATA.key: self.gamedata_sha}

    def _maa(self, rel: str, check: validate.Validator) -> Path:
        return self._cache.fetch(up.MAA, self.maa_sha, rel, check)

    def _gamedata(self, rel: str, check: validate.Validator) -> Path:
        return self._cache.fetch(up.GAMEDATA, self.gamedata_sha, rel, check)

    @cached_property
    def _stages(self) -> list[StageInfo]:
        return [
            StageInfo(
                stage_id=e["stageId"],
                level_id=e["levelId"],
                code=e["code"],
                name=e["name"],
                width=e["width"],
                height=e["height"],
                filename=e["filename"],
            )
            for e in _load_json(self._maa(up.STAGE_INDEX, validate.stage_index)).values()
        ]

    def find_stages(self, query: str) -> list[StageInfo]:
        """按关卡 id（stageId）或关卡代号查关卡。同一代号通常对应普通和突袭两关；第十章起的主线一个代号还对应剧情、
        标准、磨难三关（关卡 id 前缀 easy_、main_、tough_）。"""
        return [s for s in self._stages if query in (s.stage_id, s.code)]

    def stages(self) -> list[StageInfo]:
        """关卡总表里的全部关卡。"""
        return list(self._stages)

    def paradox_stages(self) -> list[StageInfo]:
        """悖论模拟的关卡。开场标题上没有代号，按关卡名找。"""
        return [s for s in self._stages if s.stage_id.startswith(_PARADOX_PREFIX)]

    def stage_map(self, stage: StageInfo) -> StageMap:
        data = _load_json(self._maa(up.TILE_DIR + stage.filename, validate.stage_map))
        return StageMap(info=stage, width=data["width"], height=data["height"], tiles=data["tiles"], view=data["view"])

    @cached_property
    def _battle_data(self) -> dict[str, Any]:
        return _load_json(self._maa(up.BATTLE_DATA, validate.battle_data))

    def operator_names(self) -> list[str]:
        """干员数据里全部干员的名字，不重复。"""
        chars = self._battle_data["chars"]
        return list(dict.fromkeys(c["name"] for char_id, c in chars.items() if char_id.startswith("char_")))

    def operators(self, name: str) -> list[Operator]:
        """按名字查干员；同名的不同形态（如阿米娅的几种职业）都会返回。职业特性额外允许的位置取自游戏数据的
        职业描述，游戏数据里没有这名干员时不算。"""
        return [
            Operator(
                char_id=char_id,
                name=c["name"],
                position=c.get("position", ""),
                profession=c.get("profession", ""),
                range_ids=tuple(c["rangeId"]),
                trait_positions=self._trait_positions(char_id),
            )
            for char_id, c in self._battle_data["chars"].items()
            if c["name"] == name and char_id.startswith("char_")
        ]

    def _trait_positions(self, char_id: str) -> frozenset[str]:
        description = self._characters.get(char_id, {}).get("description")
        if not isinstance(description, str):
            return frozenset()
        return frozenset(p for text, p in _TRAIT_POSITIONS.items() if text in description)

    def attack_range(self, range_id: str) -> tuple[tuple[int, int], ...]:
        """攻击范围表中的一项：相对干员所在格的格子偏移，按干员朝右时给出。"""
        try:
            cells = self._battle_data["ranges"][range_id]
        except KeyError:
            raise ResourceError(f"攻击范围表里没有 {range_id}") from None
        return tuple((dx, dy) for dx, dy in cells)

    @cached_property
    def _characters(self) -> dict[str, Any]:
        chars = dict(_load_json(self._gamedata(up.CHARACTER_TABLE, validate.character_table)))
        chars.update(_load_json(self._gamedata(up.CHAR_PATCH_TABLE, validate.char_patch_table))["patchChars"])
        return chars

    @cached_property
    def _skill_table(self) -> dict[str, Any]:
        return _load_json(self._gamedata(up.SKILL_TABLE, validate.skill_table))

    def _character(self, char_id: str) -> dict[str, Any]:
        try:
            return self._characters[char_id]
        except KeyError:
            raise UnknownOperator(f"游戏数据里没有干员 {char_id}") from None

    def _trait_text(self, char_id: str) -> str:
        """干员的特性说明：职业特性（description），加上各候选改写的说明（overrideDescripton）。"""
        character = self._character(char_id)
        candidates = (character.get("trait") or {}).get("candidates") or []
        texts = [character.get("description"), *(c.get("overrideDescripton") for c in candidates)]
        return "\n".join(_TAG.sub("", t) for t in texts if isinstance(t, str))

    def skills(self, char_id: str) -> list[Skill]:
        """干员的技能列表，按一技能、二技能……排列，带触发方式、会不会直接给费用、充能次数、技能机制（持续时间、技力
        回满的时间、会不会自己再次生效），以及放出来以后会不会立即多出召唤物卡。"""
        result = []
        trait = self._trait_text(char_id)
        summons = [t.name for t in self.summons(char_id)]
        for entry in self._character(char_id)["skills"]:
            skill_id = entry.get("skillId")
            if skill_id is None:
                continue
            levels = self._skill_table.get(skill_id, {}).get("levels") or []
            if not levels:
                raise ResourceError(f"技能表里没有 {char_id} 的技能 {skill_id}")
            trigger = _TRIGGERS.get(levels[0].get("skillType"))
            if trigger is None:
                raise ResourceError(
                    f"技能表里 {skill_id} 的触发方式（skillType）不认识：{levels[0].get('skillType')!r}"
                )
            charges = max(
                (sp.get("maxChargeTime") or 1 for lv in levels if isinstance(sp := lv.get("spData"), dict)), default=1
            )
            result.append(
                Skill(
                    skill_id,
                    levels[0]["name"],
                    trigger,
                    gives_cost(levels),
                    charges,
                    passive_effect(entry, levels),
                    skill_duration(levels),
                    skill_recharge(levels),
                    reactivates(levels, trait),
                    gives_token(levels, summons),
                )
            )
        return result

    def moves(self, char_id: str) -> bool:
        """干员会自己移动到别的格子（部署后、或者放技能以后）：技能各等级、天赋或特性的说明里写着移动至某处。"""
        character = self._character(char_id)
        texts = [
            level.get("description")
            for entry in character["skills"]
            for level in self._skill_table.get(entry.get("skillId"), {}).get("levels") or []
        ]
        texts += [
            c.get("description") for talent in character.get("talents") or [] for c in talent.get("candidates") or []
        ]
        texts.append(self._trait_text(char_id))
        return any(_MOVES.search(_TAG.sub("", t)) for t in texts if isinstance(t, str))

    def max_levels(self, char_id: str) -> tuple[int, ...]:
        """干员各精英阶段的等级上限，按精英 0、精英 1……排列。"""
        return tuple(phase["maxLevel"] for phase in self._character(char_id)["phases"])

    def skills_use_facing(self, char_id: str) -> bool:
        """技能（各等级）或天赋（各候选）和朝向有关：改用的攻击范围转 90 度后不同，或者说明文字里有和方向有关的词
        （FACING_WORDS；有的效果没有单独的攻击范围，例如“朝部署方向推动”“向前方喷洒”“身后一格”）。"""
        character = self._character(char_id)
        entries = [
            level
            for entry in character["skills"]
            for level in self._skill_table.get(entry.get("skillId"), {}).get("levels") or []
        ]
        entries += [c for talent in character.get("talents") or [] for c in talent.get("candidates") or []]
        for entry in entries:
            range_id = entry.get("rangeId")
            if range_id and range_turns(self.attack_range(range_id)):
                return True
            text = entry.get("description")
            if isinstance(text, str) and _FACING_WORDS.search(_TAG.sub("", text)):
                return True
        return False

    def costs(self, char_id: str) -> tuple[int, ...]:
        """干员、召唤物或关卡装置各阶段的部署费用（游戏数据里的基础值）。"""
        return _phase_costs(self._character(char_id))

    def potential_cost_cut(self, char_id: str) -> int:
        """干员的潜能一共能减几点部署费用，见 potential_cost_cut。"""
        return potential_cost_cut(self._character(char_id))

    def _token(self, token_id: str, owner: str | None = None) -> Token | None:
        """召唤物或关卡装置的条目；两份数据都没有这个 id 时返回 None。攻击范围先取 MAA 单位数据的 rangeId，
        没有时取游戏数据各阶段的 rangeId；攻击范围表里查不到的范围不算。离场时会不会造成伤害看它自己的说明，召唤物
        （owner 是主人的 char_id）还看主人的技能、天赋说明里提到它的句子（棋子的效果写在望的天赋和技能里）。"""
        entry = self._battle_data["chars"].get(token_id) or self._characters.get(token_id)
        if entry is None:
            return None
        character = self._characters.get(token_id, {})
        range_ids = entry.get("rangeId") or [p.get("rangeId") for p in character.get("phases") or []]
        ranges = self._battle_data["ranges"]
        directional = any(range_turns(ranges[r]) for r in dict.fromkeys(range_ids) if r in ranges)
        own = [*self._texts(token_id), *([character["description"]] if character.get("description") else [])]
        damage = leave_damage(own) or (
            owner is not None and leave_damage(self._texts(owner), character.get("name") or entry["name"])
        )
        return Token(token_id, entry["name"], _phase_costs(character), directional, damage)

    def summons(self, char_id: str) -> list[Token]:
        """干员的召唤物（游戏数据的 displayTokenDict）。数据里查不到条目的召唤物不列出。"""
        tokens = (self._token(t, char_id) for t in self._character(char_id).get("displayTokenDict") or {})
        return [t for t in tokens if t is not None]

    def stage_level(self, stage: StageInfo) -> StageLevel:
        """关卡的单关文件里的关卡装置（待部署区的装置卡 tokenCards、预先摆在地图上的装置 tokenInsts）、部署费用参数和
        目标生命。"""
        if not all(_LEVEL_SEGMENT.fullmatch(part) for part in stage.level_id.split("/")):
            raise ResourceError(f"关卡 {stage.stage_id} 的 levelId 不是合法的路径：{stage.level_id!r}")
        data = _load_json(self._gamedata(up.LEVEL_DIR + stage.level_id + ".json", validate.level))
        predefines = data.get("predefines") or {}
        height = len(data["mapData"]["map"])
        cards, insts = [], []
        for entry in predefines.get("tokenCards") or []:
            token = self._token(entry["inst"]["characterKey"])
            if token is not None:
                cards.append(TokenCard(token, entry.get("initialCnt") or 0, bool(entry.get("hidden"))))
        for entry in predefines.get("tokenInsts") or []:
            token = self._token(entry["inst"]["characterKey"])
            if token is not None:
                # 单关文件的行号自下而上，地图数组和作业的行号自上而下。
                cell = (entry["position"]["col"], height - 1 - entry["position"]["row"])
                insts.append(TokenInst(token, cell, bool(entry.get("hidden"))))
        devices = {t.token for t in (*cards, *insts)}
        cost_devices = frozenset(t.name for t in devices if self._mentions_cost(t.token_id))
        base = stage.stage_id.removesuffix(_RAID_SUFFIX)
        normal, raid = cost_options(data, base), cost_options(data, base + _RAID_SUFFIX)
        runes = char_cost_runes(data, base)
        lives = life_points(data, base), life_points(data, base + _RAID_SUFFIX)
        return StageLevel(tuple(cards), tuple(insts), normal, raid, cost_devices, runes, *lives)

    def _texts(self, char_id: str) -> list[str]:
        """干员、召唤物或关卡装置的天赋（各候选）和技能（各等级）说明。"""
        entry = self._characters.get(char_id) or {}
        texts = [c.get("description") for t in entry.get("talents") or [] for c in t.get("candidates") or []]
        texts += [
            level.get("description")
            for skill in entry.get("skills") or []
            for level in self._skill_table.get(skill.get("skillId"), {}).get("levels") or []
        ]
        return [text for text in texts if isinstance(text, str)]

    def _mentions_cost(self, token_id: str) -> bool:
        """召唤物或关卡装置的技能、天赋说明里提到部署费用（获得、消耗或返还都算）。"""
        return any("费用" in _TAG.sub("", text) for text in self._texts(token_id))

    def detector_model(self) -> Path:
        """干员检测器 operators_det.onnx。"""
        return self._maa(up.DETECTOR_MODEL, validate.onnx_model)

    def skill_ready_model(self) -> Path:
        """技能就绪分类器 skill_ready_cls.onnx。"""
        return self._maa(up.SKILL_READY_MODEL, validate.onnx_model)

    def ocr_models(self) -> OcrModels:
        """PaddleOCR 的检测模型、识别模型和识别字典。"""
        return OcrModels(
            det=self._maa(up.OCR_DET_MODEL, validate.onnx_model),
            rec=self._maa(up.OCR_REC_MODEL, validate.onnx_model),
            keys=self._maa(up.OCR_KEYS, validate.ocr_keys),
        )

    def elite_icons(self) -> tuple[Path, ...]:
        """MAA 的精英化图标模板（PNG），按精英 0、1、2 排列。"""
        return tuple(self._maa(rel, validate.icon) for rel in up.ELITE_ICONS)

    def role_icons(self) -> dict[str, Path]:
        """MAA 的待部署区卡片职业图标模板（PNG）：职业名小写（"medic" 等，召唤物和关卡装置是 "drone"）-> 路径。"""
        return {role: self._maa(rel, validate.icon) for role, rel in up.ROLE_ICONS.items()}

    def tough_emblem(self) -> Path:
        """MAA 的结算画面关卡标志模板（PNG），磨难关卡的标志是红色的。"""
        return self._maa(up.TOUGH_EMBLEM, validate.icon)

    def copilot_protocol(self) -> str:
        """MAA 作业协议文档（Markdown）。"""
        return self._maa(up.COPILOT_PROTOCOL, validate.text).read_text("utf-8")


def open_resources(
    maa_sha: str | None = None,
    gamedata_sha: str | None = None,
    cache: ResourceCache | None = None,
) -> Resources:
    """按给定的完整 SHA 取资源；不给时用清单里固定的版本，还没有清单就先固定到上游最新提交。"""
    cache = cache or ResourceCache()
    for sha in (maa_sha, gamedata_sha):
        if sha is not None and not up.FULL_SHA.fullmatch(sha):
            raise ResourceError(f"不是完整的提交 SHA：{sha}")
    if maa_sha is None or gamedata_sha is None:
        pinned = cache.pinned().shas
        maa_sha = maa_sha or pinned[up.MAA.key]
        gamedata_sha = gamedata_sha or pinned[up.GAMEDATA.key]
    return Resources(cache, maa_sha, gamedata_sha)
