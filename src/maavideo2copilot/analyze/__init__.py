"""analyze：从通关视频识别部署，生成草稿和证据图。"""

from maavideo2copilot.analyze.admission import BattleChoiceNeeded, battle_list
from maavideo2copilot.analyze.pipeline import DRAFT_FILE, AnalysisError, analyze
from maavideo2copilot.analyze.report import REPORT_FILE
from maavideo2copilot.analyze.video import UnsupportedVideo, Video

__all__ = [
    "DRAFT_FILE",
    "REPORT_FILE",
    "AnalysisError",
    "BattleChoiceNeeded",
    "UnsupportedVideo",
    "Video",
    "analyze",
    "battle_list",
]
