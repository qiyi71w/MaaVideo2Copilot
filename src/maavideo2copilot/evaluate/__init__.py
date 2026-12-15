"""evaluate：用配对样本评估草稿，按字段统计正确、待确认和静默错误。"""

from maavideo2copilot.evaluate.compare import CATEGORIES, FIELDS, compare
from maavideo2copilot.evaluate.manifest import Case, ManifestError, Sample, prepare, self_triggered_skills
from maavideo2copilot.evaluate.run import RESULT_FILE, OutputConflict, evaluate, run_analyze, summary_lines

__all__ = [
    "CATEGORIES",
    "FIELDS",
    "RESULT_FILE",
    "Case",
    "ManifestError",
    "OutputConflict",
    "Sample",
    "compare",
    "evaluate",
    "prepare",
    "run_analyze",
    "self_triggered_skills",
    "summary_lines",
]
