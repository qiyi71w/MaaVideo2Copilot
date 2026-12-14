"""草稿：从部署观测编译草稿，以及把草稿定稿为作业。"""

from maavideo2copilot.draft.compiler import DEFAULT_THRESHOLDS, Threshold, Thresholds, compile_draft
from maavideo2copilot.draft.finalize import DraftRejected, finalize_draft
from maavideo2copilot.draft.format import DraftJSON
from maavideo2copilot.draft.protocol import CopilotProtocol, load_protocol, parse_protocol

__all__ = [
    "DEFAULT_THRESHOLDS",
    "CopilotProtocol",
    "DraftJSON",
    "DraftRejected",
    "Threshold",
    "Thresholds",
    "compile_draft",
    "finalize_draft",
    "load_protocol",
    "parse_protocol",
]
