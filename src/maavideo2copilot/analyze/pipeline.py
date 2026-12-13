"""analyze 的流水线：视频输入 → 画面状态与 HUD → 视频准入（对局切分、开局、跳剪）→ 关卡 → 倍速 → 编队名单 → 部署
→ 部署观测 → 草稿。"""

import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from maavideo2copilot.analyze import evidence
from maavideo2copilot.analyze.admission import AdmissionFrame, admit
from maavideo2copilot.analyze.deploy import DeployFinder, Sample, StageGeometry
from maavideo2copilot.analyze.detector import OperatorDetector
from maavideo2copilot.analyze.identity import Identifier
from maavideo2copilot.analyze.ocr import TextRecognizer
from maavideo2copilot.analyze.projection import tile_centers
from maavideo2copilot.analyze.screen import (
    BATTLE_SCREENS,
    SPEED_BUTTON_REGION,
    TITLE_REGION,
    EliteIcons,
    Reading,
    Screen,
    ScreenReader,
)
from maavideo2copilot.analyze.video import FRAME_HEIGHT, FRAME_WIDTH, UnsupportedVideo, Video
from maavideo2copilot.draft import compile_draft, load_protocol
from maavideo2copilot.observation import (
    Candidate,
    DeploymentObservation,
    Difficulty,
    Estimate,
    Evidence,
    Source,
    SpeedState,
    SpeedToggle,
    TimeSpan,
)
from maavideo2copilot.resources import Resources, StageInfo

SCAN_FPS = 5  # 平时的扫描帧率
_TITLE_AFTER_START = 3.0  # 对局开始后还在读关卡标题的时长（秒），标题会叠在战斗画面上淡出
# 同一段开场标题相邻两次读数之间最长的空档（秒）。开场标题每个扫描帧都能读出（误读也算读数），
# 选关画面和开场之间隔着编队界面和黑场，空档远大于这个值。
_TITLE_GAP = 1.0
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


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def scan(video: Video, reader: ScreenReader) -> list[Scanned]:
    """低帧率扫描全片，判定每帧的画面状态并读出 HUD；每个对局开局前后读关卡标题。"""
    step = max(1, round(video.fps / SCAN_FPS))
    result = []
    battle_start = None  # 当前这一段连续战斗画面的开始时间
    total = video.frame_count // step
    for n, (index, frame, change) in enumerate(video.scan(step)):
        t = video.time(index)
        want_title = battle_start is None or t - battle_start <= _TITLE_AFTER_START
        reading = reader.read(frame, want_title=want_title)
        if reading.screen not in BATTLE_SCREENS:
            battle_start = None
        elif battle_start is None:
            battle_start = t
        result.append(Scanned(index, t, reading, change))
        if n % 100 == 0:
            _progress(f"扫描画面 {n}/{total}")
    return result


def admission_frames(samples: Sequence[Scanned]) -> list[AdmissionFrame]:
    return [
        AdmissionFrame(
            s.index, s.time, s.reading.screen, s.reading.kills, s.reading.cost, s.change, level=s.reading.level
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
    difficulty: tuple[Candidate[Difficulty], ...]
    title: Scanned  # 用作证据的标题帧


def opening_titles(samples: Sequence[Scanned], start: Scanned) -> list[Scanned]:
    """开场标题的读数。到战斗开始后 _TITLE_AFTER_START 秒为止（标题会叠在战斗画面上淡出），读到标题的帧
    按时间分段，相邻两次读数相隔超过 _TITLE_GAP 秒就断开；只取离第一个战斗帧最近、且相距不超过
    _TITLE_GAP 秒的那一段，同样近时取靠后的一段。选关画面上读到的代号和开场之间隔着编队界面和黑场，
    连不进这一段。"""
    segments: list[list[Scanned]] = []
    for s in samples:
        if s.reading.title is None or s.time - start.time > _TITLE_AFTER_START:
            continue
        if segments and _seconds(s.time - segments[-1][-1].time) <= _TITLE_GAP:
            segments[-1].append(s)
        else:
            segments.append([s])

    def distance(segment: list[Scanned]) -> float:
        return _seconds(max(segment[0].time - start.time, start.time - segment[-1].time, 0.0))

    nearest = min(reversed(segments), key=distance, default=None)
    if nearest is None or distance(nearest) > _TITLE_GAP:
        return []
    return nearest


def _seconds(span: float) -> float:
    """两个视频时间之差。视频时间取到毫秒（Video.time），差值也取到毫秒，免得浮点误差越过阈值。"""
    return round(span, 3)


def guess_stage(samples: Sequence[Scanned], start: Scanned, resources: Resources) -> StageGuess:
    """按开场标题里读到的关卡代号查关卡总表。start 是对局的第一个战斗帧。"""
    titled = opening_titles(samples, start)
    if not titled:
        raise UnsupportedVideo("没有在开场转场画面里读到关卡代号，无法确定关卡")
    found: dict[str, list[StageInfo]] = {}
    for code in Counter(s.reading.title for s in titled):
        stages = resources.find_stages(code)
        if stages:
            found[code] = stages
    if not found:
        codes = "、".join(sorted({s.reading.title for s in titled}))
        raise AnalysisError(
            f"开场标题里读到的关卡代号（{codes}）在关卡总表里都找不到；"
            "如果是新关卡，先运行 mv2c resources update 更新资源"
        )
    votes = Counter(s.reading.title for s in titled if s.reading.title in found)
    total = sum(votes.values())
    infos: dict[str, StageInfo] = {}
    weights: Counter[str] = Counter()
    raid: set[str] = set()
    for code, count in votes.items():
        bases: dict[str, StageInfo] = {}
        for info in found[code]:
            base = info.stage_id.removesuffix(_RAID_SUFFIX)
            bases.setdefault(base, info)
            if info.stage_id.endswith(_RAID_SUFFIX):
                raid.add(base)
        for base, info in bases.items():
            infos.setdefault(base, info)
            weights[base] += count / total / len(bases)
    stage = tuple(Candidate(base, round(w, 3)) for base, w in weights.most_common())
    top = stage[0].value
    if top in raid:
        difficulty = (Candidate(Difficulty.NORMAL, 0.5), Candidate(Difficulty.RAID, 0.5))
    else:
        difficulty = (Candidate(Difficulty.NORMAL, 1.0),)
    best = next(s for s in titled if s.reading.title in found and top in _bases(found[s.reading.title]))
    return StageGuess(infos, stage, difficulty, best)


def _bases(stages: list[StageInfo]) -> set[str]:
    return {info.stage_id.removesuffix(_RAID_SUFFIX) for info in stages}


def stage_geometry(resources: Resources, info: StageInfo) -> StageGeometry:
    stage_map = resources.stage_map(info)
    return StageGeometry(
        tiles=stage_map.tiles,
        normal=tile_centers(stage_map.tiles, stage_map.view, False, FRAME_WIDTH, FRAME_HEIGHT),
        side=tile_centers(stage_map.tiles, stage_map.view, True, FRAME_WIDTH, FRAME_HEIGHT),
    )


def last_formation(samples: Sequence[Scanned], start: Scanned) -> list[Scanned]:
    """对局开始前最后一段编队界面的扫描帧；相邻两帧相隔超过 _FORMATION_GAP 秒就算另一段。没拍到编队界面时为空。"""
    run: list[Scanned] = []
    for s in samples:
        if s.index >= start.index:
            break
        if s.reading.screen == Screen.FORMATION:
            if run and _seconds(s.time - run[-1].time) > _FORMATION_GAP:
                run = []
            run.append(s)
    return run


def analyze(video: Video, out_dir: Path, source: Source, resources: Resources, battle: int | None = None) -> dict:
    """分析一个通关视频，把草稿和证据图写进 out_dir，返回草稿。battle 是 --battle 指定的对局编号（从 1 开始）。

    视频或选中的对局不受支持时抛出 UnsupportedVideo；有多个对局又没有指定、或指定的编号不存在时抛出 BattleChoiceNeeded。
    """
    ocr = resources.ocr_models()
    reader = ScreenReader(TextRecognizer(ocr.rec, ocr.keys), EliteIcons(resources.elite_icons()))
    samples = scan(video, reader)
    detector = OperatorDetector(resources.detector_model())
    chosen = admit(admission_frames(samples), lambda k: len(detector(video.frame(samples[k].index))), battle)
    start, end = samples[chosen.first], samples[chosen.end]
    battle_samples = [s for s in samples if start.index <= s.index < end.index]

    guess = guess_stage(samples, start, resources)
    title_image = evidence.mark_region(video.frame(guess.title.index), TITLE_REGION)
    title_evidence = (
        Evidence(evidence.save(out_dir, "stage-title.jpg", title_image), "开场标题：关卡代号", guess.title.time),
    )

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
    geometry = stage_geometry(resources, guess.infos[guess.stage[0].value])
    finder = DeployFinder(video, reader, detector, geometry, out_dir, identifier, roster)
    deployments = finder.find([Sample(s.index, s.time, s.reading.screen, s.reading.cost) for s in battle_samples])

    end_note = (
        "第一张结算画面" if end.reading.screen == Screen.SETTLEMENT else "视频里没有结算画面，用最后一个战斗帧代替"
    )
    observation = DeploymentObservation(
        source=source,
        battle=TimeSpan(start.time, end.time),
        stage=Estimate(guess.stage, title_evidence),
        difficulty=Estimate(guess.difficulty, title_evidence),
        roster=roster,
        initial_speed=initial_speed,
        speed_toggles=toggles,
        deployments=tuple(deployments),
        battle_end=Evidence(_save_frame(video, out_dir, "battle-end.jpg", end), end_note, end.time),
    )
    draft = compile_draft(observation, resources.versions, load_protocol(resources).minimum_required)
    (out_dir / DRAFT_FILE).write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return draft


def _save_frame(
    video: Video, out_dir: Path, name: str, sample: Scanned, region: tuple[int, int, int, int] | None = None
) -> str:
    frame = video.frame(sample.index)
    return evidence.save(out_dir, name, evidence.mark_region(frame, region) if region else frame)
