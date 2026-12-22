"""analyze 的流水线：视频输入 → 画面状态与 HUD → 视频准入（对局切分、开局、跳剪）→ 关卡 → 难度 → 倍速 → 编队名单
→ 移镜 → 部署 → 后续证据、技能、撤退与离场 → 漏认部署的检查 → 游戏时钟 → 跳剪的弱依据 → 部署观测 → 草稿。"""

import functools
import itertools
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from maavideo2copilot.analyze import camera, evidence
from maavideo2copilot.analyze.admission import (
    NO_TITLE,
    AdmissionFrame,
    SuspectedCut,
    admit,
    clock,
    dim_frames,
    mark_pauses,
    opening_titles,
    seconds,
    split_battles,
)
from maavideo2copilot.analyze.deploy import CameraSegment, DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.detector import OperatorDetector
from maavideo2copilot.analyze.difficulty import card_costs, life_difficulty, life_times, rank_difficulties
from maavideo2copilot.analyze.gameclock import (
    CostStep,
    check_clock,
    clock_frames,
    cost_steps,
    game_clock,
    source_spans,
)
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.jumpcut import at_change, cost_jumps, explain_kill_jump, tile_changes
from maavideo2copilot.analyze.leave import LeaveFinder
from maavideo2copilot.analyze.missed import Decrease, check_deploys
from maavideo2copilot.analyze.ocr import TextRecognizer
from maavideo2copilot.analyze.projection import tile_centers
from maavideo2copilot.analyze.report import write_report
from maavideo2copilot.analyze.screen import (
    BATTLE_SCREENS,
    COST_REGIONS,
    KILLS_REGION,
    LIFE_REGION,
    PARADOX_TITLE,
    RAID_BUTTON,
    REMAINING_REGION,
    SPEED_BUTTON_REGION,
    START_BUTTON_REGION,
    TITLE_REGION,
    TOUGH_EMBLEM_REGION,
    EliteIcons,
    Reading,
    RoleIcons,
    Screen,
    ScreenReader,
    ToughEmblem,
    leading,
    vote,
    without_lost_signs,
)
from maavideo2copilot.analyze.skills import (
    SkillReadyClassifier,
    Span,
    TokenRead,
    corroborates,
    lookback_windows,
    operator_deploy,
    readable,
    ready_groups,
    revise,
    skill_events,
    skill_stops,
    token_read,
)
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH, UnsupportedVideo, Video
from maavideo2copilot.draft import DEFAULT_THRESHOLDS, compile_draft, load_protocol
from maavideo2copilot.draft.compiler import JOIN, uncertainty
from maavideo2copilot.observation import (
    CameraMove,
    Candidate,
    Departure,
    DeployEvent,
    DeploymentObservation,
    DeviceSkill,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Estimate,
    Evidence,
    GameClock,
    MissedDeploy,
    PossibleCut,
    Retreat,
    SkillEvent,
    SkillStop,
    SkillTrigger,
    Source,
    SpeedState,
    SpeedToggle,
    TimeSpan,
    Unit,
    UnitKind,
    UnitMove,
    UnitSelect,
)
from maavideo2copilot.resources import MissingResource, Resources, StageInfo, StageLevel, Token, UnknownOperator

SCAN_FPS = 5  # 平时的扫描帧率
_FORMATION_GAP = 1.0  # 同一段编队界面相邻两个扫描帧之间最长的空档（秒）
_RAID_SUFFIX = "#f#"
_MODES = ("easy_", "main_", "tough_")  # 第十章起的主线同一代号的剧情、标准、磨难三关的关卡 id 前缀
_TOUGH = "tough_"
_MODE_ORDER = {"main": 0, "tough": 1, "easy": 2}  # 同一代号的几关把握相同时的先后：标准、磨难、剧情
_SETTLEMENT_FRAMES = 10  # 看结算画面上的关卡标志时最多看的扫描帧数（约 2 秒）
DRAFT_FILE = "draft.json"


class AnalysisError(Exception):
    """分析无法完成；消息是给用户看的原因。"""


@dataclass(frozen=True)
class Scanned:
    index: int
    time: float
    reading: Reading
    change: float = 0.0  # 整体差异分数（见 Video.scan）
    # 常规机位画面比较视角用的缩略图（见 camera.thumbnail），其他画面为 None
    thumb: np.ndarray | None = field(default=None, compare=False, repr=False)
    cost_votes: tuple[int, ...] = ()  # 读完这一帧时各费用位置在这个对局里的票数（见 by_battle_cost_position）

    @property
    def title(self) -> str | None:
        return self.reading.title


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def scan(video: Video, reader: ScreenReader) -> list[Scanned]:
    """低帧率扫描全片，判定每帧的画面状态并读出 HUD 和关卡标题，费用的读取位置按对局选（见 by_battle_cost_position），
    没读出负号的费用读数按读不出处理（见 without_lost_signs，画面状态不变）。
    战斗画面上也读标题：连续几关剪在一起时，下一关的开场标题会直接叠在战斗画面上（见 admission.split_battles）。"""
    step = max(1, round(video.fps / SCAN_FPS))
    result = []
    total = video.frame_count // step
    for n, (index, frame, change) in enumerate(video.scan(step)):
        reading = reader.read(frame, want_title=True)
        # 按某个费用位置读得出的帧（hud）分局重算位置以后可能成为战斗画面，也先留下缩略图，重算后不是的再去掉
        battle = reading.screen == Screen.BATTLE or reading.hud is not None
        thumb = camera.thumbnail(frame) if battle else None
        result.append(Scanned(index, video.time(index), reading, change, thumb))
        if n % 100 == 0:
            _progress(f"扫描画面 {n}/{total}")
    samples = by_battle_cost_position(result)
    costs = without_lost_signs([s.reading.cost for s in samples])
    return [
        s if cost == s.reading.cost else replace(s, reading=replace(s.reading, cost=cost))
        for s, cost in zip(samples, costs, strict=True)
    ]


def by_battle_cost_position(samples: Sequence[Scanned]) -> list[Scanned]:
    """按准入切出的对局分别选费用的读取位置。扫描时的读数按整个文件计票，后一个对局开头会沿用前一个对局的位置；这里先按
    “至少一个位置读得出费用、击杀数也读得出”切出对局（切分不依赖选了哪个位置），第二个及以后的对局从自己的第一帧
    （包括开场标题出现之前、准入回溯进来的战斗帧）重新计票，每一帧按到这一帧为止票数最多的位置读费用（见 Reading.at），
    票数记进 cost_votes。第一个对局沿用从文件开头起的票数，单个对局的视频读数和扫描时相同。对局中途读到像关卡代号的
    文字不影响票数。重算以后不是战斗画面的帧去掉缩略图。"""
    hud = [replace(s, reading=s.reading.hud.battle) if s.reading.hud else s for s in samples]
    starts = {b.first for b in split_battles(admission_frames(hud))[1:]}
    votes = [0] * len(COST_REGIONS)
    result = []
    for k, s in enumerate(samples):
        if k in starts:
            votes = [0] * len(COST_REGIONS)
        vote(votes, s.reading.cost_reads)
        reading = s.reading.at(leading(votes))
        thumb = s.thumb if reading.screen == Screen.BATTLE else None
        result.append(replace(s, reading=reading, cost_votes=tuple(votes), thumb=thumb))
    return result


def admission_frames(samples: Sequence[Scanned]) -> list[AdmissionFrame]:
    return [
        AdmissionFrame(
            s.index,
            s.time,
            s.reading.screen,
            s.reading.kills,
            s.reading.cost,
            s.change,
            level=s.reading.level,
            paused=s.reading.paused,
            title=s.title,
            speed_active=s.reading.speed.active if s.reading.speed else None,
            remaining=s.reading.remaining,
            cards=s.reading.cards,
        )
        for s in samples
    ]


@dataclass(frozen=True)
class SpeedTimeline:
    initial: int
    initial_sample: Scanned
    toggles: tuple[Scanned, ...]


def speed_timeline(samples: Sequence[Scanned]) -> SpeedTimeline | None:
    """从常规机位的倍速指示读出开局倍速和每次切换。

    开局倍速取第一次读数（按钮刚出现时是暗的，也算）。切换只看按钮可点时的读数，
    连续两次读到同一个新值才算切换，切换时刻取第一次读到新值的那一帧。
    """
    readings = [s for s in samples if s.reading.screen == Screen.BATTLE and s.reading.speed is not None]
    if not readings:
        return None
    initial = readings[0]
    state = initial.reading.speed.speed
    active = [s for s in readings if s.reading.speed.active]
    toggles = []
    for k in range(len(active) - 1):
        value = active[k].reading.speed.speed
        if value != state and active[k + 1].reading.speed.speed == value:
            toggles.append(active[k])
            state = value
    return SpeedTimeline(initial.reading.speed.speed, initial, tuple(toggles))


@dataclass(frozen=True)
class StageGuess:
    infos: dict[str, StageInfo]  # 关卡 id（不含突袭后缀）-> 关卡信息
    stage: tuple[Candidate[str], ...]
    title: Scanned  # 用作证据的标题帧


def guess_stage(samples: Sequence[Scanned], start: Scanned, resources: Resources) -> StageGuess:
    """按开场标题里读到的关卡代号和关卡名查关卡总表。start 是对局的第一个战斗帧。"""
    titled = opening_titles(samples, start)
    if not titled:
        raise UnsupportedVideo(NO_TITLE)
    matched = [(s, stages) for s in titled if (stages := _title_stages(s.reading, resources))]
    if not matched:
        codes = "、".join(sorted({s.title for s in titled}))
        raise AnalysisError(
            f"开场标题里读到的关卡代号（{codes}）在关卡总表里都找不到；"
            "如果是新关卡，先运行 mv2c resources update 更新资源"
        )
    infos: dict[str, StageInfo] = {}
    weights: Counter[str] = Counter()
    for _, stages in matched:
        bases: dict[str, StageInfo] = {}
        for info in stages:
            bases.setdefault(info.stage_id.removesuffix(_RAID_SUFFIX), info)
        for base, info in bases.items():
            infos.setdefault(base, info)
            weights[base] += 1 / len(matched) / len(bases)
    # 把握相同的候选按 _MODE_ORDER 排：同一代号的三关分不开时，预填标准关（剧情关没有单关文件）
    ranked = sorted(weights.items(), key=lambda item: (-item[1], _MODE_ORDER.get(item[0].split("_")[0], 0)))
    stage = tuple(Candidate(base, round(w, 3)) for base, w in ranked)
    top = stage[0].value
    best = next(s for s, stages in matched if top in _bases(stages))
    return StageGuess(infos, stage, best)


def _title_stages(reading: Reading, resources: Resources) -> list[StageInfo]:
    """一帧开场标题对应的关卡。读到了关卡名时，找代号包含在读到的代号里、关卡名也包含在读到的关卡名里的关卡：同一个
    代号可能对应不同活动的几关（如 DS-2），读到的代号也可能多出背景里的杂字（如把 DS-3 读成 A-DS-3AX，甚至多出的
    字恰好凑成另一关的代号，如把 1-1 读成 1-11）。几关的名字都对得上时（如“饥渴”和“饥渴祭坛”）取名字最长的。
    关卡名对不上任何一关时，只按代号查。悖论模拟的开场标题没有代号，只按关卡名在悖论模拟的关卡里找。"""
    if reading.title == PARADOX_TITLE:
        return _paradox_names(resources.paradox_stages(), reading.stage_name or "")
    exact = resources.find_stages(reading.title)
    if not reading.stage_name:
        return exact
    named = _longest_names([s for s in resources.stages() if s.code and s.code in reading.title], reading.stage_name)
    return named or exact


def _longest_names(stages: list[StageInfo], read: str) -> list[StageInfo]:
    """名字包含在读到的关卡名里的关卡，几关都对得上时只留名字最长的。"""
    named = [s for s in stages if s.name and s.name in read]
    longest = max((len(s.name) for s in named), default=0)
    return [s for s in named if len(s.name) == longest]


def _paradox_names(stages: list[StageInfo], read: str) -> list[StageInfo]:
    """悖论模拟开场标题下方读到的关卡名对应的关卡。读数（去掉空白）和某一关的名字完全相同时只取这一关；否则取名字包含在
    读数里、名字最长的那几关，再加上名字比它长、又包含它的关卡：读数可能读残了（把“直面心灵”读成“直面心”），
    这时“直面”和“直面心灵”都是候选，由权重和待确认项决定，不猜。"""
    read = "".join(read.split())
    exact = [s for s in stages if s.name == read]
    if exact:
        return exact
    named = _longest_names(stages, read)
    if not named:
        return []
    return named + [s for s in stages if s not in named and any(n.name in s.name for n in named)]


def _bases(stages: list[StageInfo]) -> set[str]:
    return {info.stage_id.removesuffix(_RAID_SUFFIX) for info in stages}


def mode_variants(guess: StageGuess) -> bool:
    """候选都是同一代号的几种模式：第十章起的主线一个代号对应剧情、标准、磨难三关，开场标题上看不出是哪一关。
    候选里有别的代号的关卡（开场标题有的帧读成了别的代号）时不算。"""
    codes = {guess.infos[c.value].code for c in guess.stage}
    return len(guess.stage) > 1 and len(codes) == 1 and all(c.value.startswith(_MODES) for c in guess.stage)


def judge_tough(readings: Sequence[tuple[Scanned, bool | None]]) -> tuple[bool | None, Scanned | None]:
    """结算画面上的关卡标志（见 screen.ToughEmblem）说明是不是磨难关卡，以及用作证据的帧。看到标志的帧说法都一致才算；
    说法不一（例如结算画面还在淡入）或者都没看到标志时为 None。按标志分不出剧情和标准模式（MAA 也只分磨难和其他）。"""
    seen = [(s, tough) for s, tough in readings if tough is not None]
    if not seen or any(tough != seen[0][1] for _, tough in seen):
        return None, None
    return seen[0][1], seen[0][0]


def pick_variant(guess: StageGuess, tough: bool) -> StageGuess:
    """按是不是磨难关卡筛掉同一代号的其他模式，留下的候选按原来的权重重新归一。全部筛掉时不变。"""
    kept = [c for c in guess.stage if c.value.startswith(_TOUGH) == tough]
    if not kept:
        return guess
    total = sum(c.confidence for c in kept)
    return replace(guess, stage=tuple(Candidate(c.value, round(c.confidence / total, 3)) for c in kept))


@dataclass(frozen=True)
class StageData:
    """格子换算和关卡装置所用的关卡。"""

    info: StageInfo
    level: StageLevel
    note: str | None  # 关卡有几个候选时的说明：格子按哪一关的地图换算，各候选的地图是否相同


def stage_data(resources: Resources, guess: StageGuess) -> StageData:
    """按候选的先后，取第一个单关文件取得到的关卡，地图、待部署区的关卡装置和预置装置都用这一关的。游戏数据里没有
    剧情模式关卡（easy_）的单关文件，剧情关排在前面时改用后面的候选。候选的单关文件都取不到时报错。"""
    infos = {c.value: guess.infos[c.value] for c in guess.stage}
    missing: list[MissingResource] = []
    for base, info in infos.items():
        try:
            level = resources.stage_level(info)
        except MissingResource as e:
            missing.append(e)
            continue
        skipped = list(infos)[: len(missing)]
        if len(infos) == 1:
            return StageData(info, level, None)
        note = f"格子按 {base} 的地图换算"
        if skipped:
            note += f"（游戏数据里没有 {'、'.join(skipped)} 的单关文件）"
        maps = {b: resources.stage_map(i) for b, i in infos.items()}
        differ = [b for b, m in maps.items() if (m.tiles, m.view) != (maps[base].tiles, maps[base].view)]
        note += f"；{'、'.join(differ)} 的地图不同，选它时要核对格子" if differ else "；各候选的地图相同"
        return StageData(info, level, note)
    raise missing[0]


def stage_geometry(resources: Resources, info: StageInfo, segments: Sequence[CameraSegment] = ()) -> StageGeometry:
    """本关的格子换算；segments 是移镜以后的各段视角（见 camera_segments）。"""
    stage_map = resources.stage_map(info)
    return StageGeometry(
        tiles=stage_map.tiles,
        normal=tile_centers(stage_map.tiles, stage_map.view, False, FRAME_WIDTH, FRAME_HEIGHT),
        side=tile_centers(stage_map.tiles, stage_map.view, True, FRAME_WIDTH, FRAME_HEIGHT),
        view=stage_map.view,
        segments=tuple(segments),
    )


def camera_segments(video: Video, moves: Sequence[camera.Move], view: Sequence[Sequence[float]]) -> list[CameraSegment]:
    """各次移镜以后的视角：回到之前的某段视角时沿用那段的平移；不然按移镜前后的画面估出平移
    （camera.estimate_shift）；估不出来时平移为 None，由 DeployFinder 按部署推测。"""
    shifts: list[camera.Shift | None] = [(0.0, 0.0)]  # 各段视角的平移，编号同 camera.Move.returns_to
    current = 0
    segments = []
    for move in moves:
        if move.returns_to is not None:
            current = move.returns_to
        else:
            base, shift = shifts[current], None
            if base is not None:
                before, after = video.frame(move.before.index), video.frame(move.after.index)
                shift = camera.estimate_shift(before, after, view, base)
            shifts.append(shift)
            current = len(shifts) - 1
        segments.append(
            CameraSegment(move.before.index + 1, move.before.time, shifts[current], settled=move.after.index)
        )
    return segments


def cuts_outside_moves(
    cuts: Sequence[SuspectedCut], samples: Sequence[Scanned], moves: Sequence[camera.Move]
) -> list[SuspectedCut]:
    """准入找到的可能剪辑里，去掉移镜那一刻造成的：突变前一帧还是移镜前的视角（不晚于移镜前最后一张画面），突变后
    已经离开了它。移镜时画面整体变了，击杀数也可能接着涨，那是移镜，不是跳剪。突变前镜头已经离开了原来的视角（例如
    平移途中）的突变和移镜无关，照样列出来。"""
    return [
        cut
        for cut in cuts
        if not any(samples[cut.before].time <= m.before.time < samples[cut.after].time for m in moves)
    ]


def last_formation(samples: Sequence[Scanned], start: Scanned) -> list[Scanned]:
    """对局开始前最后一段编队界面的扫描帧；相邻两帧相隔超过 _FORMATION_GAP 秒就算另一段，中间隔着战斗画面的
    属于前一个对局。没拍到编队界面时为空。"""
    run: list[Scanned] = []
    for s in samples:
        if s.index >= start.index:
            break
        if s.reading.screen in BATTLE_SCREENS:
            run = []
        elif s.reading.screen == Screen.FORMATION:
            if run and seconds(s.time - run[-1].time) > _FORMATION_GAP:
                run = []
            run.append(s)
    return run


def shows_stage(reading: Reading, stage: StageInfo) -> bool:
    """开战前画面上的关卡详情是不是这一关：读到的代号一行里有这一关的代号（后面不紧跟数字或连字符，免得把 1-11 当成
    1-1），关卡名一行里有这一关的名字。详情页只显示基础代号，普通和突袭共用。"""
    code = re.search(re.escape(stage.code) + r"(?![0-9-])", reading.pre_battle_code or "")
    return code is not None and stage.name in (reading.pre_battle_name or "")


def _has_code(text: str | None, code: str) -> bool:
    """读到的一行文字里有这个关卡代号，前后不紧挨数字或连字符（免得把 1-11、11-1 当成 1-1）。"""
    return re.search(r"(?<![0-9-])" + re.escape(code) + r"(?![0-9-])", text or "") is not None


def _has_raid(resources: Resources, stage_id: str) -> bool:
    """本关有没有突袭版本：关卡总表里有没有 stage_id#f#。"""
    return bool(resources.find_stages(stage_id.removesuffix(_RAID_SUFFIX) + _RAID_SUFFIX))


def read_life(
    video: Video, reader: ScreenReader, out_dir: Path, level: StageLevel, start: float, end: float
) -> tuple[Difficulty | None, tuple[Evidence, ...]]:
    """按对局（视频时间 start–end）里顶栏的目标生命判断难度（见 difficulty.life_difficulty），证据是第一张读到这个值的
    画面。判断不了时难度为 None、没有证据；两种难度的目标生命相同或说不准时不读画面。"""
    normal, raid = level.normal_life, level.raid_life
    if normal is None or raid is None or normal == raid:
        return None, ()
    frames = [(i, video.frame(i)) for i in sorted({round(t * video.fps) for t in life_times(start, end)})]
    reads = [reader.life(frame) for _, frame in frames]
    difficulty = life_difficulty(reads, normal, raid)
    if difficulty is None:
        return None, ()
    life, played = (raid, "突袭") if difficulty == Difficulty.RAID else (normal, "普通")
    index, frame = frames[reads.index(life)]
    image = evidence.save(out_dir, "life-points.jpg", evidence.mark_region(frame, LIFE_REGION))
    note = f"对局里的目标生命是 {life}，按{played}（本关普通是 {normal}，突袭是 {raid}）"
    return difficulty, (Evidence(image, note, video.time(index)),)


def judge_difficulty(
    samples: Sequence[Scanned],
    start: Scanned,
    stage: StageInfo,
    chosen: Difficulty | None = None,
    life: Difficulty | None = None,
) -> tuple[Difficulty | None, DifficultyBasis, Scanned | None]:
    """作业的难度、依据和用作证据的开战前画面帧。stage 是本对局的关卡。依次采用 chosen（--difficulty 指定的难度）、life
    （按目标生命判断的难度，见 read_life）和开战前画面。

    开战前画面看对局开始前、显示的正是本关的最后一帧（中间隔着战斗画面的属于前一个对局）：按钮是“开始突袭”时是突袭，
    否则是普通。别的关卡的、读不出是哪一关的开战前画面都不算。都没有时难度为 None，见 unseen_difficulty。
    按钮是“开始突袭”、目标生命却是普通时，依据是 LIFE_CONFLICT，难度暂按突袭，由用户确认。视频里只看得到打的那一种
    难度，所以不会判成兼容。
    """
    if chosen is not None:
        return chosen, DifficultyBasis.ARGUMENT, None
    last = None
    for s in samples:
        if s.index >= start.index:
            break
        if s.reading.screen in BATTLE_SCREENS:
            last = None
        elif s.reading.screen == Screen.PRE_BATTLE and shows_stage(s.reading, stage):
            last = s
    raid_button = last is not None and last.reading.start_button == RAID_BUTTON
    if life is not None:
        if raid_button and life == Difficulty.NORMAL:
            return Difficulty.RAID, DifficultyBasis.LIFE_CONFLICT, last
        if last is not None and not raid_button and life == Difficulty.RAID:
            return life, DifficultyBasis.LIFE_OVER_PRE_BATTLE, last
        return life, DifficultyBasis.LIFE_POINTS, last
    if last is None:
        return None, DifficultyBasis.NO_PRE_BATTLE, None
    if raid_button:
        return Difficulty.RAID, DifficultyBasis.RAID_BUTTON, last
    return Difficulty.NORMAL, DifficultyBasis.NORMAL_PRE_BATTLE, last


def unseen_difficulty(
    resources: Resources, stage_id: str, level: StageLevel, deployments: Sequence[DeployEvent]
) -> DifficultyDecision:
    """没有参数、目标生命判断不了、也没拍到本关开战前画面时的难度。stage_id 是草稿写的关卡。本关没有突袭版本时按数据
    约束写普通，不列待确认项：定稿不接受没有突袭版本的关卡选突袭。有突袭版本时列为待确认项，候选是普通和突袭，按待
    部署区卡片费用和数据的比较排先后（见 analyze.difficulty），草稿先填排在前面的。"""
    if not _has_raid(resources, stage_id):
        return DifficultyDecision(Difficulty.NORMAL, DifficultyBasis.NO_RAID_VERSION)
    cards = card_costs(resources, level, deployments)
    order = rank_difficulties(cards)
    return DifficultyDecision(order[0], DifficultyBasis.NO_PRE_BATTLE, (), order, tuple(cards))


def analyze(
    video: Video,
    out_dir: Path,
    source: Source,
    resources: Resources,
    battle: int | None = None,
    difficulty: Difficulty | None = None,
) -> dict:
    """分析一个通关视频，把草稿、报告和证据图写进 out_dir，返回草稿。battle 是 --battle 指定的对局编号（从 1 开始），
    difficulty 是 --difficulty 指定的难度（不指定时先按对局里的目标生命、再按开战前画面判断）。

    视频或选中的对局不受支持时抛出 UnsupportedVideo；有多个对局又没有指定、或指定的编号不存在时抛出 BattleChoiceNeeded。
    """
    ocr = resources.ocr_models()
    reader = ScreenReader(
        TextRecognizer(ocr.rec, ocr.keys), EliteIcons(resources.elite_icons()), RoleIcons(resources.role_icons())
    )
    samples = scan(video, reader)
    detector = OperatorDetector(resources.detector_model())

    def hidden_side(a: int, b: int) -> bool:
        return any(reader.side_panel(frame) for _, frame in video.frames(a, b + 1))

    chosen = admit(
        admission_frames(samples), lambda k: len(detector(video.frame(samples[k].index))), battle, hidden_side
    )
    start, end = samples[chosen.first], samples[chosen.end]
    # 对局的画面和准入的口径一样：Battle.end 是结算画面时不算进对局，没有结算画面时它是最后一个战斗帧，算进对局
    stop = chosen.end if end.reading.screen == Screen.SETTLEMENT else chosen.end + 1
    battle_samples = samples[chosen.first : stop]
    # 部署前后逐帧读费用时，按选中的对局读费用的位置，不用扫描到文件末尾时（可能是后面别的对局）的票数
    reader.cost_votes = list(battle_samples[-1].cost_votes)

    guess = guess_stage(samples, start, resources)
    title_image = evidence.mark_region(video.frame(guess.title.index), TITLE_REGION)
    stage_evidence = (
        Evidence(evidence.save(out_dir, "stage-title.jpg", title_image), "开场标题：关卡代号", guess.title.time),
    )
    if mode_variants(guess) and end.reading.screen == Screen.SETTLEMENT:
        settlement = list(
            itertools.takewhile(
                lambda s: s.reading.screen == Screen.SETTLEMENT, samples[chosen.end : chosen.end + _SETTLEMENT_FRAMES]
            )
        )
        frames = dict(video.pick(s.index for s in settlement))
        # 只看左上角读得出本关代号的结算画面：没拍到这个对局结算、紧接着剪进来别的对局的结算画面不算
        code = guess.infos[guess.stage[0].value].code
        ours = [s for s in settlement if _has_code(reader.settlement_code(frames[s.index]), code)]
        emblem = ToughEmblem(resources.tough_emblem())
        tough, shown = judge_tough([(s, emblem(frames[s.index])) for s in ours])
        if tough is not None and shown is not None:
            guess = pick_variant(guess, tough)
            note = f"结算画面左上角的关卡标志{'是红色：磨难' if tough else '不是红色：不是磨难'}关卡"
            image = _save_frame(video, out_dir, "stage-settlement.jpg", shown, TOUGH_EMBLEM_REGION)
            stage_evidence += (Evidence(image, note, shown.time),)

    speeds = speed_timeline(battle_samples)
    if speeds is None:
        note = "没有读到倍速指示，按 1 倍速处理"
        initial_speed = SpeedState(
            1, (Evidence(_save_frame(video, out_dir, "speed-initial.jpg", start), note, start.time),)
        )
        toggles: tuple[SpeedToggle, ...] = ()
    else:
        s = speeds.initial_sample
        image = _save_frame(video, out_dir, "speed-initial.jpg", s, SPEED_BUTTON_REGION)
        initial_speed = SpeedState(
            speeds.initial, (Evidence(image, f"开局时的倍速指示：{speeds.initial} 倍速", s.time),)
        )
        toggles = tuple(
            SpeedToggle(
                t.time,
                (
                    Evidence(
                        _save_frame(video, out_dir, f"speed-{n:02d}.jpg", t, SPEED_BUTTON_REGION),
                        f"倍速指示切换为 {t.reading.speed.speed} 倍速",
                        t.time,
                    ),
                ),
            )
            for n, t in enumerate(speeds.toggles, 1)
        )

    identifier = Identifier(resources)
    roster = identifier.roster([s.reading.roster for s in last_formation(samples, start)])
    _progress(f"编队名单：{'、'.join(roster)}" if roster else "没有读到编队名单，不核对干员是否在编队内")
    stage = stage_data(resources, guess)
    if stage.note:
        _progress(f"关卡候选：{'、'.join(c.value for c in guess.stage)}；{stage.note}")
    top = guess.stage[0].value
    # 草稿写的关卡和格子换算用的关卡不是同一关时，一定列为待确认项
    stage_doubts = (f"草稿写的 {top} 不是格子换算用的关卡",) if guess.infos[top] != stage.info else ()
    # 目标生命的数值取自格子换算用的关卡的单关文件，草稿写的不是这一关时不能比较
    life, life_evidence = None, ()
    if difficulty is None and guess.infos[top] == stage.info and _has_raid(resources, top):
        life, life_evidence = read_life(video, reader, out_dir, stage.level, start.time, end.time)
    level, basis, pre_battle = judge_difficulty(samples, start, guess.infos[top], difficulty, life)
    difficulty_evidence: tuple[Evidence, ...] = ()
    if pre_battle is not None:
        image = _save_frame(video, out_dir, "pre-battle.jpg", pre_battle, START_BUTTON_REGION)
        note = f"开战前画面：按钮是“{pre_battle.reading.start_button}”"
        difficulty_evidence = (Evidence(image, note, pre_battle.time),)
    difficulty_evidence += life_evidence
    stage_map = resources.stage_map(stage.info)
    moves = camera.find_moves(
        [camera.ViewFrame(s.index, s.time, s.thumb) for s in battle_samples if s.thumb is not None]
    )
    segments = camera_segments(video, moves.moves, stage_map.view)
    for move, segment in zip(moves.moves, segments, strict=True):
        how = "估出了移动后的视角" if segment.shift is not None else "移动后的视角估不出来"
        _progress(f"{move.before.time:.1f}–{move.after.time:.1f} 秒镜头移动了，{how}")
    finder = DeployFinder(
        video,
        reader,
        detector,
        stage_geometry(resources, stage.info, segments),
        out_dir,
        identifier,
        roster,
        stage_devices(stage.level),
        functools.cache(summons_of(resources)),
        stage_preplaced(stage.level),
    )
    scanned = [
        Sample(s.index, s.time, s.reading.screen, s.reading.cost, s.reading.remaining, s.reading.cards)
        for s in battle_samples
    ]
    deployments = finder.find(scanned)
    kills = [(s.time, s.reading.kills) for s in battle_samples if s.reading.kills is not None]
    # 游戏时钟：按画面状态重建，再在只有自然回费的区间里核对；比例中途变了时分段换算，有一段测不出比例的不受支持
    # （见 gameclock.py）。技能机制按游戏秒比较，先用没核对过的时钟，核对出后期变速以后再按校正后的时钟判定一次
    # 常规机位变暗的帧再看画面中央有没有暂停字样：暗色地图上的正常画面也会比中位数暗得多，不能只按亮度算暂停
    observed = admission_frames(samples)
    for k in dim_frames(observed, chosen):
        observed[k] = replace(observed[k], paused=reader.pause_text(video.frame(observed[k].index)))
    marked = mark_pauses(observed, chosen)[chosen.first : stop]
    states = [
        (s.time, f.screen, s.reading.speed.active if s.reading.speed else None)
        for s, f in zip(battle_samples, marked, strict=True)
    ]
    frames = clock_frames(states, initial_speed.speed, [t.video_time for t in toggles])
    base = game_clock(frames)
    found = follow_up(
        finder,
        scanned,
        deployments,
        SkillReadyClassifier(resources.skill_ready_model()),
        kills,
        end.time,
        base.at,
        stage.level.cost_devices,
    )
    # 点开以后又暂停、面板关上时还在暂停的点选，记下恢复运行的时刻（子弹时间按它判断）。暂停按画面中央的“PAUSE / 暂停中”
    # 字样认，不按常规机位变暗：暗色地图上变暗会误判成暂停
    paused = functools.cache(lambda i: reader.pause_text(video.frame(i)))
    found = replace(found, selects=pause_holds(found.selects, [(s.index, s.time) for s in battle_samples], paused))
    deployments, selects, skill_events = found.deployments, found.selects, found.skill_events
    unread, retreats, departures = found.unread, found.retreats, found.departures
    audit = check_deploys([(s.time, s.reading.remaining) for s in battle_samples], deployments)
    if audit.problem is not None:
        raise UnsupportedVideo(audit.problem)
    missed = tuple(
        _missed_deploy(video, out_dir, battle_samples, n, decrease, count)
        for n, (decrease, count) in enumerate(audit.gaps, 1)
    )
    if level is None:
        decision = unseen_difficulty(resources, top, stage.level, deployments)
        if decision.candidates:
            shown = "、".join(f"{c.name} {c.seen} 费" for c in decision.cards) or "没有"
            _progress(f"难度：没拍到本关的开战前画面，列为待确认项；比较过的卡片费用：{shown}")
        else:
            _progress("难度：没拍到本关的开战前画面，本关没有突袭版本，写普通")
    else:
        candidates = (Difficulty.RAID, Difficulty.NORMAL) if basis == DifficultyBasis.LIFE_CONFLICT else ()
        decision = DifficultyDecision(level, basis, difficulty_evidence, candidates)
        _progress(f"难度：{basis.value}")
    unsettled = moves.unsettled
    if unsettled is not None and any(e.video_time > unsettled.time for e in deployments):
        raise UnsupportedVideo(
            f"{clock(unsettled.time)} 以后常规机位的画面和之前的视角对不上，又一直没有稳定成新的视角，判断不了镜头有没有"
            "移动，这以后部署的格子无从换算"
        )
    spans = source_spans(
        deployments, selects, skill_events, retreats, departures, unread, stage.level.cost_devices, end.time, base
    )
    costs = [(s.time, s.cost) for s in scanned if s.cost is not None]
    # 费用参数按对局打的难度取（突袭和普通可能差一条 rune）；列为待确认项时按排在前面的候选，--difficulty 兼容时
    # 说不准打的是哪种
    options = stage.level.cost({Difficulty.RAID: True, Difficulty.NORMAL: False}.get(decision.value))
    steps = cost_steps(costs, base, options, spans)
    check = check_clock(steps, base, options, start.time, end.time)
    if check.problem is not None:
        raise UnsupportedVideo(check.problem)
    clock_result = game_clock(frames, check)
    if check.ratio is None:
        _progress(f"游戏时钟：只有自然回费的区间不够（{check.increments} 次回费），没有核对")
    elif clock_result.segments:
        shown = "；".join(
            f"{clock(s.start)}–{clock(s.end)} {s.increments} 次回费，比例 {s.ratio:.3f}" for s in clock_result.segments
        )
        _progress(f"游戏时钟：比例在对局中途变了，分段换算：{shown}")
    else:
        scale = clock_result.scale
        how = f"按 {scale:.2f} 倍换算" if scale != 1 else "看作没有后期变速"
        _progress(f"游戏时钟：只有自然回费的区间里 {check.increments} 次回费，比例 {check.ratio:.3f}，{how}")
    if clock_result.scale != 1 and found.judge is not None:
        # 核对只拿第一遍技能事件里的给费来源排除费用跳升。按校正后的时钟重新判定，第二遍留下的给费释放可能和第一遍
        # 不同，但只判这一次、不回头再核对时钟：核对只数只有自然回费的区间里的回费，多排除或少排除一段只改变参与
        # 计数的回费次数，来回迭代反而可能在两个比例之间摆动、不收敛
        found = replace(found, skill_events=found.judge(clock_result.at))
        skill_events = found.skill_events
        _progress("技能：按校正后的游戏时钟重新判定")
        report_skill_events(skill_events)
    by_index = {s.index: s for s in samples}
    camera_moves = tuple(
        _camera_move(video, out_dir, by_index, n, move, segment.shift is not None)
        for n, (move, segment) in enumerate(zip(moves.moves, segments, strict=True), 1)
    )
    # 跳剪的弱依据（见 jumpcut.py）：费用跳涨按换算后的游戏时钟算自然回费；关卡的回费速度说不准时不看费用跳涨
    weak_steps = cost_steps(costs, clock_result, options, spans) if options.interval is not None else []
    kill_jumps = cuts_outside_moves(chosen.cuts, samples, moves.moves)
    cuts = weak_cuts(
        video, samples, kill_jumps, finder, deployments, skill_events, departures, clock_result, weak_steps
    )
    cost_region = COST_REGIONS[leading(reader.cost_votes)]
    unit_moves = unit_positions(finder, scanned, found, moving_deploys(resources, deployments))

    end_note = (
        "第一张结算画面" if end.reading.screen == Screen.SETTLEMENT else "视频里没有结算画面，用最后一个战斗帧代替"
    )
    observation = DeploymentObservation(
        source=source,
        battle=TimeSpan(start.time, end.time),
        stage=Estimate(guess.stage, stage_evidence, (stage.note,) if stage.note else (), stage_doubts),
        difficulty=decision,
        roster=roster,
        initial_speed=initial_speed,
        speed_toggles=toggles,
        deployments=tuple(deployments),
        battle_end=Evidence(_save_frame(video, out_dir, "battle-end.jpg", end), end_note, end.time),
        units=tuple(finder.units),
        possible_cuts=tuple(
            _possible_cut(video, out_dir, samples, n, cut, cost_region) for n, cut in enumerate(cuts, 1)
        ),
        camera_moves=camera_moves,
        selects=tuple(selects),
        skill_events=tuple(skill_events),
        skill_unread=tuple(unread),
        retreats=tuple(retreats),
        departures=tuple(departures),
        game_clock=clock_result,
        skill_stops=tuple(found.skill_stops),
        unit_moves=tuple(unit_moves),
        device_skills=tuple(found.device_skills),
        kills=tuple(kills),
        costs=tuple(costs),
        missed_deploys=missed,
    )
    draft = compile_draft(observation, resources.versions, load_protocol(resources).minimum_required)
    (out_dir / DRAFT_FILE).write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", "utf-8")
    write_report(out_dir, draft)
    return draft


@dataclass(frozen=True)
class FollowUp:
    """follow_up 的结果：修正后的部署、点选（按时间排列）、技能事件、就绪标记大半时间读不到的部署下标、撤退、离场列表、
    提前结束技能和点开预置装置放的技能。judge(game) 用同一批读数按另一个游戏时钟重新判定技能事件（就绪的证据图沿用）。"""

    deployments: list[DeployEvent]
    selects: list[UnitSelect]
    skill_events: list[SkillEvent]
    unread: list[int]
    retreats: list[Retreat]
    departures: list[Departure]
    skill_stops: list[SkillStop]
    device_skills: list[DeviceSkill]
    judge: Callable[[Callable[[float], float]], list[SkillEvent]] | None = field(
        default=None, compare=False, repr=False
    )


def follow_up(
    finder: DeployFinder,
    samples: Sequence[Sample],
    deployments: Sequence[DeployEvent],
    classify: Callable[[np.ndarray, Sequence[tuple[int, int, int, int]]], list[str | None]],
    kills: Sequence[tuple[float, int]] = (),
    end: float | None = None,
    game: Callable[[float], float] = lambda t: t,
    cost_devices: frozenset[str] = frozenset(),
) -> FollowUp:
    """部署识别之后的后续证据、撤退与离场和技能（见 skills.py、leave.py）：
    1. 扫描帧里的点选场上单位，对到场上的部署；
    2. 用点选面板、点选时的攻击范围高亮、部署后的检测框修正部署时拿不准的读数；
    3. 在修正后的格子上读头顶的技能就绪标记；标记状态变化处（就绪变成消失或深色、深色开始）附近又没有扫描到点选时，
       逐帧补看没扫描到的点选（见 skills.lookback_windows；点开就放技能的面板常常整段落在两张扫描帧之间）；
    4. 撤退和离场列表（kills 是 (视频时间, 击杀数) 读数，end 是对局结束的视频时间，默认最后一张扫描帧），以及点开预置
       装置放的技能（cost_devices 是技能或天赋说明提到费用的关卡装置，点开以后费用降了也算按了技能）；
    5. 出现过就绪标记的干员去掉自动触发和被动的几技能候选，再给出技能就绪和释放的事件（撤退的那次点选不算释放，
       技能机制按 game 换算的游戏秒比较）和提前结束技能。"""
    events = list(deployments)
    reads = finder.selects(samples, events)
    for d, event in enumerate(events):
        mine = [r for r in reads if r.select.deploy == d]
        seen = finder.seen_tiles(samples, events, d) if uncertainty(event.location, DEFAULT_THRESHOLDS.location) else {}
        events[d] = revise(event, mine, seen, finder.identifier.skill_infos, finder.roster)

    readings = finder.ready_readings(samples, events, classify)
    fps = finder.video.fps
    for d, rs in readings.items():
        for a, b in lookback_windows(rs, [r.select for r in reads if r.select.deploy == d]):
            start, stop = round(a * fps), round(b * fps)
            # 一段补看里可能有不止一次点开：找到一次就从它后面接着找
            while start <= stop and (read := finder.hidden_select(start, stop, events, len(reads) + 1, d)) is not None:
                reads.append(read)
                start = round(read.select.end * fps) + 1
    reads.sort(key=lambda r: r.select.start)
    selects = [r.select for r in reads]
    for d, rs in readings.items():
        # 再修正一次：逐帧补找到的点选也算后续证据；出现过就绪标记（读到两次以上，或者只读到一次、但有这名单位的
        # 点选佐证）的干员带的是手动技能，去掉自动触发和被动的候选
        mine = [r for r in reads if r.select.deploy == d]
        manual = any(g.certain or any(corroborates(r.select, g) for r in mine) for g in ready_groups(rs))
        events[d] = revise(events[d], mine, {}, finder.identifier.skill_infos, finder.roster, manual_seen=manual)

    tiles = {d: e.location[0].value for d, e in enumerate(events) if e.location}
    stop = end if end is not None else samples[-1].time
    leaves = LeaveFinder(finder, samples, events, selects, kills, stop, classify, cost_devices)
    retreats, departures = leaves.find()
    withdrawn = {r.select for r in retreats if r.select is not None}

    def left(k: int) -> bool:
        return k in withdrawn

    count = itertools.count(1)

    @functools.cache
    def ready_evidence(d: int, span: Span) -> tuple[Evidence, ...]:
        return finder.ready_evidence(tiles[d], span.start, f"skill-{next(count):02d}-ready.jpg") if d in tiles else ()

    def present(d: int, t: float) -> bool | None:
        return finder.stays(samples, tiles[d], t) if d in tiles else None

    costs = [(s.time, s.cost) for s in samples if s.cost is not None]
    tokens = [token_read(s.time, s.cards) for s in samples if s.cards is not None]
    carded = {s.time: s for s in samples if s.cards is not None}
    token_count = itertools.count(1)

    @functools.cache
    def token_evidence(before: TokenRead, after: TokenRead) -> tuple[Evidence, ...]:
        return finder.token_evidence(carded[before[0]], carded[after[0]], next(token_count))

    def judge(clock_at: Callable[[float], float]) -> list[SkillEvent]:
        return skill_events(
            events, selects, readings, left, ready_evidence, present, costs, clock_at, tokens, token_evidence
        )

    events_out = judge(game)
    report_skill_events(events_out)
    stops = skill_stops(events, selects, readings, left)
    for s in stops:
        _progress(f"技能：第 {s.deploy + 1} 次部署的单位 {selects[s.select].start:.1f} 秒提前结束技能（STOP）")
    unread = [d for d, rs in readings.items() if not readable(rs)]
    return FollowUp(events, selects, events_out, unread, retreats, departures, stops, leaves.device_skills, judge)


def report_skill_events(events: Sequence[SkillEvent]) -> None:
    for e in events:
        if e.trigger == SkillTrigger.MANUAL:
            what = f"{e.released:.1f} 秒释放" if e.released is not None else "没有释放"
            if e.unsure:
                what += "（看不出放没放，要核对）"
            ready = f"{e.ready_start:.1f} 秒就绪" if e.ready_start is not None else "没读到就绪标记"
            _progress(f"技能：第 {e.deploy + 1} 次部署的单位 {ready}，{what}")


def moving_deploys(resources: Resources, deployments: Sequence[DeployEvent]) -> set[int]:
    """部署的是会自己移动到别的格子的干员（技能、天赋说明里写着移动至别处，见 Resources.moves）的部署下标。"""
    result = set()
    for d, e in enumerate(deployments):
        if not operator_deploy(e):
            continue
        for form in resources.operators(e.name[0].value):
            try:
                if resources.moves(form.char_id):
                    result.add(d)
                    break
            except UnknownOperator:  # MAA 有、游戏数据里还没有的干员
                continue
    return result


# 单位不在部署格以后，每隔这么多秒（视频时间）看一次它回没回到部署格：和 DeployFinder.position 往前看的时长相同，
# 前后两次看的画面不重叠
_RETURN_STEP = 4.0


def unit_positions(
    finder: DeployFinder, samples: Sequence[Sample], found: FollowUp, moving: set[int]
) -> list[UnitMove]:
    """自己移动的干员在每个按名字写的动作（点开放技能、提前结束技能、撤退）开始以前所在的格子（见
    DeployFinder.position），看不出时不记。草稿按 MAA 登记的格子决定要不要写设置单位坐标。
    那时不在部署格的（例如予愿安洁莉娜飞起时按 STOP），之后每隔 _RETURN_STEP 秒看一次，第一次看到它回到部署格时
    再记一次：草稿在能确定它回去的最早位置把登记改回部署格，之后靠技能用法自动释放时 MAA 才找得到它。看到这几个里
    最早的为止：这名单位的下一个按名字的动作（那个动作之前照常看）、它撤退或离场、部署格上的下一次部署（之后格子上
    框到的是别的单位）。那个按名字的动作本身就是撤退时不往后看。"""
    starts: list[tuple[int, float]] = []
    for e in found.skill_events:
        if e.deploy in moving and e.select is not None and e.released is not None and not e.unsure:
            starts.append((e.deploy, found.selects[e.select].start))
    starts += [(s.deploy, found.selects[s.select].start) for s in found.skill_stops if s.deploy in moving]
    retreats = [
        (r.deploy, found.selects[r.select].start if r.select is not None else r.video_time)
        for r in found.retreats
        if r.deploy in moving
    ]
    starts += retreats
    # 点开以后没按她自己的按钮、接着部署的点选（在慢放里紧接着拿起卡，或者在暂停里部署，条件同 draft 的子弹时间）：
    # 子弹时间按名字写在那次部署前面，也要按当前格子
    used = {e.select for e in found.skill_events} | {s.select for s in found.skill_stops}
    used |= {r.select for r in found.retreats}
    drags = [e.drag_start if e.drag_start is not None else e.video_time for e in found.deployments]
    starts += [
        (s.deploy, s.start)
        for k, s in enumerate(found.selects)
        if s.deploy in moving
        and k not in used
        and (s.hold is not None or any(s.start <= t < s.end + JOIN for t in drags))
    ]
    starts.sort(key=lambda item: item[1])
    end = samples[-1].time if samples else 0.0
    result = []
    for n, (d, when) in enumerate(starts, 1):
        seen = finder.position(samples, found.deployments, d, when, f"position-{n:02d}.jpg")
        if seen is None:
            continue
        result.append(UnitMove(d, when, *seen))
        home = found.deployments[d].location[0].value
        if seen[0][0].value == home or (d, when) in retreats:
            continue
        until = min(
            [
                end,
                *(t for k, t in starts if k == d and t > when),
                *(x.video_time for x in found.departures if x.deploy == d and x.video_time > when),
                *(
                    min(e.video_time, e.drag_start if e.drag_start is not None else e.video_time)
                    for e in found.deployments
                    if e.video_time > when and e.location and e.location[0].value == home
                ),
            ]
        )
        t = when + _RETURN_STEP
        while t <= until:
            # 轮询时不存证据图，确定回到部署格以后再看一次同样的画面存图
            back = finder.position(samples, found.deployments, d, t, None)
            if back is not None and len(back[0]) == 1 and back[0][0].value == home:
                seen = finder.position(samples, found.deployments, d, t, f"position-{n:02d}-back.jpg")
                if seen is not None:
                    result.append(UnitMove(d, t, *seen))
                break
            t += _RETURN_STEP
    return sorted(result, key=lambda m: m.before)


def _unit(token: Token, kind: UnitKind) -> Unit:
    return Unit(token.name, kind, token.costs, token.directional, token.leave_damage)


_HOLD_LIMIT = 300  # 一段暂停最多往后看几张扫描帧（5 fps 下 60 秒）；还没恢复时按看到的最后一帧算


def pause_holds(
    selects: Sequence[UnitSelect], frames: Sequence[tuple[int, float]], paused: Callable[[int], bool]
) -> list[UnitSelect]:
    """给点开以后又暂停、面板关上时还在暂停的点选记下恢复运行的时刻（UnitSelect.hold）。frames 是对局内各扫描帧的
    (帧号, 视频时间)，paused 看这一帧画面中央有没有“PAUSE / 暂停中”字样（暂停中的拖卡、点选也有）。面板最后一张
    扫描画面或紧接着的下一张有这行字，就算面板关上时还在暂停；恢复运行是这以后第一张没有这行字的画面。"""
    result = []
    for s in selects:
        inside = [i for i, t in frames if s.start <= t <= s.end]
        after = [(i, t) for i, t in frames if t > s.end][:_HOLD_LIMIT]
        hold = None
        if after and ((inside and paused(inside[-1])) or paused(after[0][0])):
            hold = next((t for i, t in after if not paused(i)), after[-1][1])
        result.append(replace(s, hold=hold))
    return result


def stage_devices(level: StageLevel) -> tuple[Unit, ...]:
    """本关待部署区里的关卡装置（单关文件的 tokenCards，含编队时才选的卡）。"""
    return tuple(_unit(c.token, UnitKind.DEVICE) for c in level.token_cards)


def stage_preplaced(level: StageLevel) -> dict[tuple[int, int], Unit]:
    """本关预先摆在地图上的关卡装置（单关文件的 tokenInsts）：格子 -> 装置。"""
    return {i.location: _unit(i.token, UnitKind.DEVICE) for i in level.token_insts}


def summons_of(resources: Resources) -> Callable[[str], tuple[Unit, ...]]:
    """按干员名查这名干员（各形态）的召唤物。"""

    def summons(name: str) -> tuple[Unit, ...]:
        units: list[Unit] = []
        for form in resources.operators(name):
            try:
                tokens = resources.summons(form.char_id)
            except UnknownOperator:  # MAA 有、游戏数据里还没有的干员
                continue
            units += [_unit(t, UnitKind.SUMMON) for t in tokens]
        return tuple(dict.fromkeys(units))

    return summons


def weak_cuts(
    video: Video,
    samples: Sequence[Scanned],
    kill_jumps: Sequence[SuspectedCut],
    finder: DeployFinder,
    deployments: Sequence[DeployEvent],
    skill_events: Sequence[SkillEvent],
    departures: Sequence[Departure],
    game: GameClock,
    steps: Sequence[CostStep],
) -> list[SuspectedCut]:
    """跳剪的弱依据（见 jumpcut.py）：kill_jumps 是准入找到的连杀突变，去掉能用技能释放或单位被触发后消耗解释的；再加上
    steps（按换算后的游戏时钟算的费用步）里解释不了的费用跳涨，和留下的连杀挨在一起的不重复列。按时间排列。"""
    damaging = {u.name for u in finder.units if u.leave_damage}

    def leave_damage(d: int) -> bool:
        e = deployments[d]
        return bool(e.name and e.kind) and e.name[0].value in damaging and e.kind[0].value != UnitKind.OPERATOR

    def view(index: int) -> dict[tuple[int, int], tuple[float, float]] | None:
        views = finder.geo.at(index)
        return views[0].normal if len(views) == 1 and views[0].known else None

    kept = []
    for cut in kill_jumps:
        a, b = samples[cut.before], samples[cut.after]

        def near(d: int, a: Scanned = a, b: Scanned = b) -> bool:
            location, normal = deployments[d].location, view(a.index)
            if not location or normal is None or view(b.index) != normal:
                return False
            return at_change(tile_changes(video.frame(a.index), video.frame(b.index), normal), location[0].value)

        why = explain_kill_jump(a.time, b.time, game, skill_events, departures, leave_damage, near)
        if why is None:
            kept.append(cut)
        else:
            _progress(f"{clock(a.time)}–{clock(b.time)} 击杀数一下子多了好几个：{why}，不列待确认项")
    position = {s.time: k for k, s in enumerate(samples)}
    jumps = []
    for step in cost_jumps(steps, game):
        if any(samples[c.before].time <= step.end and step.start <= samples[c.after].time for c in kept):
            continue
        span = f"{clock(step.start)}–{clock(step.end)} 之间"
        note = f"{span}费用从 {step.before} 变成 {step.after}，技能、撤退返还和关卡机制都解释不了"
        _progress(f"可能剪掉了一段：{note}")
        jumps.append(SuspectedCut(position[step.start], position[step.end], note, cost=True))
    return sorted([*kept, *jumps], key=lambda c: c.before)


def _possible_cut(
    video: Video,
    out_dir: Path,
    samples: Sequence[Scanned],
    n: int,
    cut: SuspectedCut,
    cost_region: tuple[int, int, int, int],
) -> PossibleCut:
    """可能剪掉了一段的位置，附上前后的画面：连杀框出击杀数，费用跳涨框出费用。"""
    before, after = samples[cut.before], samples[cut.after]
    region, what = (cost_region, "费用") if cut.cost else (KILLS_REGION, "击杀数")
    change = "费用跳涨" if cut.cost else "突变"
    evidence = (
        Evidence(
            _save_frame(video, out_dir, f"cut-{n:02d}-before.jpg", before, region),
            f"{change}前最后一张画面，框出{what}",
            before.time,
        ),
        Evidence(
            _save_frame(video, out_dir, f"cut-{n:02d}-after.jpg", after, region),
            f"{change}后第一张画面，框出{what}",
            after.time,
        ),
    )
    return PossibleCut(before.time, after.time, cut.note, evidence)


def _missed_deploy(
    video: Video, out_dir: Path, samples: Sequence[Scanned], n: int, decrease: Decrease, count: int
) -> MissedDeploy:
    """漏认了 count 次部署的位置，附上“剩余可放置角色”减少前后的画面，框出读数。"""
    before = next(s for s in samples if s.time == decrease.start)
    after = next(s for s in samples if s.time == decrease.end)
    evidence = (
        Evidence(
            _save_frame(video, out_dir, f"missed-{n:02d}-before.jpg", before, REMAINING_REGION),
            f"减少前最后一次读到 {decrease.before}，框出“剩余可放置角色”",
            before.time,
        ),
        Evidence(
            _save_frame(video, out_dir, f"missed-{n:02d}-after.jpg", after, REMAINING_REGION),
            f"减少后第一次读到 {decrease.after}，框出“剩余可放置角色”",
            after.time,
        ),
    )
    _progress(
        f"漏认部署：{clock(before.time)}–{clock(after.time)} “剩余可放置角色”从 {decrease.before} 减到 {decrease.after}，"
        f"缺 {count} 次部署，列为待确认项"
    )
    return MissedDeploy(before.time, after.time, decrease.before, decrease.after, count, evidence)


def _camera_move(
    video: Video, out_dir: Path, by_index: dict[int, Scanned], n: int, move: camera.Move, estimated: bool
) -> CameraMove:
    """一次移镜的观测，附上移动前后的画面，框出击杀数。"""
    before, after = by_index[move.before.index], by_index[move.after.index]
    evidence = (
        Evidence(
            _save_frame(video, out_dir, f"camera-{n:02d}-before.jpg", before, KILLS_REGION),
            "镜头移动前最后一张常规机位画面，框出击杀数",
            before.time,
        ),
        Evidence(
            _save_frame(video, out_dir, f"camera-{n:02d}-after.jpg", after, KILLS_REGION),
            "镜头移动后新视角稳定下来的第一张画面",
            after.time,
        ),
    )
    return CameraMove(before.time, after.time, before.reading.kills, estimated, evidence)


def _save_frame(
    video: Video, out_dir: Path, name: str, sample: Scanned, region: tuple[int, int, int, int] | None = None
) -> str:
    frame = video.frame(sample.index)
    return evidence.save(out_dir, name, evidence.mark_region(frame, region) if region else frame)
