"""analyze 的流水线：视频输入 → 画面状态与 HUD → 视频准入（对局切分、开局、跳剪）→ 关卡 → 难度 → 倍速 → 编队名单
→ 移镜 → 部署 → 部署观测 → 草稿。"""

import functools
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from maavideo2copilot.analyze import camera, evidence
from maavideo2copilot.analyze.admission import (
    NO_TITLE,
    AdmissionFrame,
    SuspectedCut,
    admit,
    clock,
    opening_titles,
    seconds,
)
from maavideo2copilot.analyze.deploy import CameraSegment, DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.detector import OperatorDetector
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import TextRecognizer
from maavideo2copilot.analyze.projection import tile_centers
from maavideo2copilot.analyze.report import write_report
from maavideo2copilot.analyze.screen import (
    BATTLE_SCREENS,
    KILLS_REGION,
    RAID_BUTTON,
    SPEED_BUTTON_REGION,
    START_BUTTON_REGION,
    TITLE_REGION,
    EliteIcons,
    Reading,
    RoleIcons,
    Screen,
    ScreenReader,
)
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH, UnsupportedVideo, Video
from maavideo2copilot.draft import compile_draft, load_protocol
from maavideo2copilot.observation import (
    CameraMove,
    Candidate,
    DeploymentObservation,
    Difficulty,
    DifficultyBasis,
    DifficultyDecision,
    Estimate,
    Evidence,
    PossibleCut,
    Source,
    SpeedState,
    SpeedToggle,
    TimeSpan,
    Unit,
    UnitKind,
)
from maavideo2copilot.resources import Resources, StageInfo, UnknownOperator

SCAN_FPS = 5  # 平时的扫描帧率
_FORMATION_GAP = 1.0  # 同一段编队界面相邻两个扫描帧之间最长的空档（秒）
_RAID_SUFFIX = "#f#"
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

    @property
    def title(self) -> str | None:
        return self.reading.title


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def scan(video: Video, reader: ScreenReader) -> list[Scanned]:
    """低帧率扫描全片，判定每帧的画面状态并读出 HUD 和关卡标题。战斗画面上也读标题：连续几关剪在一起时，
    下一关的开场标题会直接叠在战斗画面上（见 admission.split_battles）。"""
    step = max(1, round(video.fps / SCAN_FPS))
    result = []
    total = video.frame_count // step
    for n, (index, frame, change) in enumerate(video.scan(step)):
        reading = reader.read(frame, want_title=True)
        thumb = camera.thumbnail(frame) if reading.screen == Screen.BATTLE else None
        result.append(Scanned(index, video.time(index), reading, change, thumb))
        if n % 100 == 0:
            _progress(f"扫描画面 {n}/{total}")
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
    stage = tuple(Candidate(base, round(w, 3)) for base, w in weights.most_common())
    top = stage[0].value
    best = next(s for s, stages in matched if top in _bases(stages))
    return StageGuess(infos, stage, best)


def _title_stages(reading: Reading, resources: Resources) -> list[StageInfo]:
    """一帧开场标题对应的关卡。读到了关卡名时，找代号包含在读到的代号里、关卡名也包含在读到的关卡名里的关卡：同一个
    代号可能对应不同活动的几关（如 DS-2），读到的代号也可能多出背景里的杂字（如把 DS-3 读成 A-DS-3AX，甚至多出的
    字恰好凑成另一关的代号，如把 1-1 读成 1-11）。几关的名字都对得上时（如“饥渴”和“饥渴祭坛”）取名字最长的。
    关卡名对不上任何一关时，只按代号查。"""
    exact = resources.find_stages(reading.title)
    if not reading.stage_name:
        return exact
    named = [
        s for s in resources.stages() if s.code and s.code in reading.title and s.name and s.name in reading.stage_name
    ]
    if not named:
        return exact
    longest = max(len(s.name) for s in named)
    return [s for s in named if len(s.name) == longest]


def _bases(stages: list[StageInfo]) -> set[str]:
    return {info.stage_id.removesuffix(_RAID_SUFFIX) for info in stages}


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


def judge_difficulty(
    samples: Sequence[Scanned], start: Scanned, stage: StageInfo, chosen: Difficulty | None = None
) -> tuple[Difficulty, DifficultyBasis, Scanned | None]:
    """作业的难度、依据和用作证据的开战前画面帧。stage 是本对局的关卡，chosen 是 --difficulty 指定的难度，优先于画面。

    看对局开始前、显示的正是本关的最后一帧开战前画面（中间隔着战斗画面的属于前一个对局）：按钮是“开始突袭”时是突袭，
    否则是普通。别的关卡的、读不出是哪一关的开战前画面都不算。没拍到本关的开战前画面时按普通。
    视频里只看得到打的那一种难度，所以不会判成兼容。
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
    if last is None:
        return Difficulty.NORMAL, DifficultyBasis.NO_PRE_BATTLE, None
    if last.reading.start_button == RAID_BUTTON:
        return Difficulty.RAID, DifficultyBasis.RAID_BUTTON, last
    return Difficulty.NORMAL, DifficultyBasis.NORMAL_PRE_BATTLE, last


def analyze(
    video: Video,
    out_dir: Path,
    source: Source,
    resources: Resources,
    battle: int | None = None,
    difficulty: Difficulty | None = None,
) -> dict:
    """分析一个通关视频，把草稿、报告和证据图写进 out_dir，返回草稿。battle 是 --battle 指定的对局编号（从 1 开始），
    difficulty 是 --difficulty 指定的难度（不指定时按开战前画面判断）。

    视频或选中的对局不受支持时抛出 UnsupportedVideo；有多个对局又没有指定、或指定的编号不存在时抛出 BattleChoiceNeeded。
    """
    ocr = resources.ocr_models()
    reader = ScreenReader(
        TextRecognizer(ocr.rec, ocr.keys), EliteIcons(resources.elite_icons()), RoleIcons(resources.role_icons())
    )
    samples = scan(video, reader)
    detector = OperatorDetector(resources.detector_model())
    chosen = admit(admission_frames(samples), lambda k: len(detector(video.frame(samples[k].index))), battle)
    start, end = samples[chosen.first], samples[chosen.end]
    # 对局的画面和准入的口径一样：Battle.end 是结算画面时不算进对局，没有结算画面时它是最后一个战斗帧，算进对局
    stop = chosen.end if end.reading.screen == Screen.SETTLEMENT else chosen.end + 1
    battle_samples = samples[chosen.first : stop]

    guess = guess_stage(samples, start, resources)
    title_image = evidence.mark_region(video.frame(guess.title.index), TITLE_REGION)
    title_evidence = (
        Evidence(evidence.save(out_dir, "stage-title.jpg", title_image), "开场标题：关卡代号", guess.title.time),
    )
    stage_info = guess.infos[guess.stage[0].value]
    level, basis, pre_battle = judge_difficulty(samples, start, stage_info, difficulty)
    difficulty_evidence: tuple[Evidence, ...] = ()
    if pre_battle is not None:
        image = _save_frame(video, out_dir, "pre-battle.jpg", pre_battle, START_BUTTON_REGION)
        note = f"开战前画面：按钮是“{pre_battle.reading.start_button}”"
        difficulty_evidence = (Evidence(image, note, pre_battle.time),)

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
    stage_map = resources.stage_map(stage_info)
    moves = camera.find_moves(
        [camera.ViewFrame(s.index, s.time, s.thumb) for s in battle_samples if s.thumb is not None]
    )
    segments = camera_segments(video, moves.moves, stage_map.view)
    for move, segment in zip(moves.moves, segments, strict=True):
        how = "估出了移动后的视角" if segment.shift is not None else "移动后的视角估不出来"
        _progress(f"{move.before.time:.1f}–{move.after.time:.1f} 秒镜头移动了，{how}")
    geometry = stage_geometry(resources, stage_info, segments)
    devices = stage_devices(resources, stage_info)
    finder = DeployFinder(
        video,
        reader,
        detector,
        geometry,
        out_dir,
        identifier,
        roster,
        devices,
        functools.cache(summons_of(resources)),
        stage_preplaced(resources, stage_info),
    )
    deployments = finder.find(
        [
            Sample(s.index, s.time, s.reading.screen, s.reading.cost, s.reading.remaining, s.reading.cards)
            for s in battle_samples
        ]
    )
    unsettled = moves.unsettled
    if unsettled is not None and any(e.video_time > unsettled.time for e in deployments):
        raise UnsupportedVideo(
            f"{clock(unsettled.time)} 以后常规机位的画面和之前的视角对不上，又一直没有稳定成新的视角，判断不了镜头有没有"
            "移动，这以后部署的格子无从换算"
        )
    by_index = {s.index: s for s in samples}
    camera_moves = tuple(
        _camera_move(video, out_dir, by_index, n, move, segment.shift is not None)
        for n, (move, segment) in enumerate(zip(moves.moves, segments, strict=True), 1)
    )
    cuts = cuts_outside_moves(chosen.cuts, samples, moves.moves)

    end_note = (
        "第一张结算画面" if end.reading.screen == Screen.SETTLEMENT else "视频里没有结算画面，用最后一个战斗帧代替"
    )
    observation = DeploymentObservation(
        source=source,
        battle=TimeSpan(start.time, end.time),
        stage=Estimate(guess.stage, title_evidence),
        difficulty=DifficultyDecision(level, basis, difficulty_evidence),
        roster=roster,
        initial_speed=initial_speed,
        speed_toggles=toggles,
        deployments=tuple(deployments),
        battle_end=Evidence(_save_frame(video, out_dir, "battle-end.jpg", end), end_note, end.time),
        units=tuple(finder.units),
        possible_cuts=tuple(_possible_cut(video, out_dir, samples, n, cut) for n, cut in enumerate(cuts, 1)),
        camera_moves=camera_moves,
    )
    draft = compile_draft(observation, resources.versions, load_protocol(resources).minimum_required)
    (out_dir / DRAFT_FILE).write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", "utf-8")
    write_report(out_dir, draft)
    return draft


def stage_devices(resources: Resources, info: StageInfo) -> tuple[Unit, ...]:
    """本关待部署区里的关卡装置（单关文件的 tokenCards，含编队时才选的卡）。"""
    return tuple(
        Unit(c.token.name, UnitKind.DEVICE, c.token.costs, c.token.directional)
        for c in resources.stage_level(info).token_cards
    )


def stage_preplaced(resources: Resources, info: StageInfo) -> dict[tuple[int, int], Unit]:
    """本关预先摆在地图上的关卡装置（单关文件的 tokenInsts）：格子 -> 装置。"""
    return {
        i.location: Unit(i.token.name, UnitKind.DEVICE, i.token.costs, i.token.directional)
        for i in resources.stage_level(info).token_insts
    }


def summons_of(resources: Resources) -> Callable[[str], tuple[Unit, ...]]:
    """按干员名查这名干员（各形态）的召唤物。"""

    def summons(name: str) -> tuple[Unit, ...]:
        units: list[Unit] = []
        for form in resources.operators(name):
            try:
                tokens = resources.summons(form.char_id)
            except UnknownOperator:  # MAA 有、游戏数据里还没有的干员
                continue
            units += [Unit(t.name, UnitKind.SUMMON, t.costs, t.directional) for t in tokens]
        return tuple(dict.fromkeys(units))

    return summons


def _possible_cut(video: Video, out_dir: Path, samples: Sequence[Scanned], n: int, cut: SuspectedCut) -> PossibleCut:
    """准入找到的可能剪掉了一段的位置，附上突变前后的画面，框出击杀数。"""
    before, after = samples[cut.before], samples[cut.after]
    evidence = (
        Evidence(
            _save_frame(video, out_dir, f"cut-{n:02d}-before.jpg", before, KILLS_REGION),
            "突变前最后一张画面，框出击杀数",
            before.time,
        ),
        Evidence(
            _save_frame(video, out_dir, f"cut-{n:02d}-after.jpg", after, KILLS_REGION),
            "突变后第一张画面，框出击杀数",
            after.time,
        ),
    )
    return PossibleCut(before.time, after.time, cut.note, evidence)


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
