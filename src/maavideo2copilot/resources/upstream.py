"""两个上游仓库、各自的索引文件，以及按提交 SHA 从 GitHub 取文件。"""

import http.client
import ipaddress
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from maavideo2copilot.resources import validate
from maavideo2copilot.resources.errors import MissingResource, ResourceError
from maavideo2copilot.resources.validate import Validator

FULL_SHA = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Upstream:
    key: str
    label: str
    repo: str
    latest_ref: str
    # 更新时整体下载并校验的文件；其他文件用到时再取。
    index_files: tuple[tuple[str, Validator], ...]


TILE_DIR = "resource/Arknights-Tile-Pos/"
STAGE_INDEX = TILE_DIR + "overview.json"
BATTLE_DATA = "resource/battle_data.json"
DETECTOR_MODEL = "resource/onnx/operators_det.onnx"
# 技能就绪分类器：MAA 判断场上单位头顶有没有技能就绪标记用的模型（BattlefieldClassifier 的 skill_ready）。
SKILL_READY_MODEL = "resource/onnx/skill_ready_cls.onnx"
OCR_DET_MODEL = "resource/PaddleOCR/det/inference.onnx"
OCR_REC_MODEL = "resource/PaddleOCR/rec/inference.onnx"
OCR_KEYS = "resource/PaddleOCR/rec/keys.txt"
COPILOT_PROTOCOL = "docs/zh-cn/protocol/copilot-schema.md"
# 精英化图标模板（1280×720 画面上的大小），按精英 0、1、2 排列。
ELITE_ICONS = tuple(f"resource/template/Roguelike/base/RoguelikeRecruitElite{e}.png" for e in range(3))
# 待部署区卡片左上角的职业图标模板（1280×720 画面上的大小）。召唤物和关卡装置的卡是 Drone 图标。
ROLE_ICONS = {
    role.lower(): f"resource/template/Battle/OperRole/BattleOperRole{role}.png"
    for role in ("Caster", "Drone", "Medic", "Pioneer", "Sniper", "Special", "Support", "Tank", "Warrior")
}
# 结算画面左上角“OPERATION”后面的关卡标志模板（1280×720 画面上的大小），MAA 用它判断是不是磨难关卡。
TOUGH_EMBLEM = "resource/template/Battle/StageDrops/StageDrops-Difficulty-Tough.png"

_EXCEL = "zh_CN/gamedata/excel/"
CHARACTER_TABLE = _EXCEL + "character_table.json"
CHAR_PATCH_TABLE = _EXCEL + "char_patch_table.json"
SKILL_TABLE = _EXCEL + "skill_table.json"
# 单关文件：路径是关卡总表里的 levelId 加 .json，用到时才下载。
LEVEL_DIR = "zh_CN/gamedata/levels/"

MAA = Upstream(
    key="maa",
    label="MAA",
    repo="MaaAssistantArknights/MaaAssistantArknights",
    latest_ref="dev-v2",
    index_files=(
        (STAGE_INDEX, validate.stage_index),
        (BATTLE_DATA, validate.battle_data),
        (DETECTOR_MODEL, validate.onnx_model),
        (SKILL_READY_MODEL, validate.onnx_model),
        (OCR_DET_MODEL, validate.onnx_model),
        (OCR_REC_MODEL, validate.onnx_model),
        (OCR_KEYS, validate.ocr_keys),
    ),
)

GAMEDATA = Upstream(
    key="gamedata",
    label="游戏数据",
    repo="Kengxxiao/ArknightsGameData",
    latest_ref="HEAD",  # GitHub 把 HEAD 解析为默认分支
    index_files=(
        (CHARACTER_TABLE, validate.character_table),
        (CHAR_PATCH_TABLE, validate.char_patch_table),
        (SKILL_TABLE, validate.skill_table),
    ),
)

UPSTREAMS = (MAA, GAMEDATA)

DEFAULT_API = "https://api.github.com"
DEFAULT_RAW = "https://raw.githubusercontent.com"
TIMEOUT_SECONDS = 60


def _require_https(url: str, what: str) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and _is_loopback(parts.hostname)):
        return
    raise ResourceError(f"{what}必须使用 HTTPS：{url}")


def _base_url(url: str) -> str:
    _require_https(url, "上游地址")
    return url.rstrip("/")


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _require_https(newurl, f"{req.full_url} 的重定向目标")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_HttpsOnlyRedirects)


class GitHub:
    """按提交 SHA 取文件。API 用于把分支解析成提交，raw 用于下载文件。"""

    def __init__(self, api_base: str = DEFAULT_API, raw_base: str = DEFAULT_RAW):
        self.api_base = _base_url(api_base)
        self.raw_base = _base_url(raw_base)

    @classmethod
    def from_env(cls) -> "GitHub":
        return cls(
            os.environ.get("MV2C_GITHUB_API") or DEFAULT_API,
            os.environ.get("MV2C_GITHUB_RAW") or DEFAULT_RAW,
        )

    def resolve(self, upstream: Upstream, ref: str) -> str:
        """把分支、标签或简写提交解析成完整 SHA；完整 SHA 原样返回。"""
        if FULL_SHA.fullmatch(ref):
            return ref
        url = f"{self.api_base}/repos/{upstream.repo}/commits/{urllib.parse.quote(ref, safe='')}"
        with self._open(url, accept="application/vnd.github.sha") as response:
            sha = response.read(200).decode("ascii", "replace").strip()
        if not FULL_SHA.fullmatch(sha):
            raise ResourceError(f"无法把 {upstream.label} 的 {ref} 解析为提交：{url} 返回了 {sha[:60]!r}")
        return sha

    def download(self, upstream: Upstream, sha: str, path: str, dest: Path) -> None:
        url = f"{self.raw_base}/{upstream.repo}/{sha}/{urllib.parse.quote(path)}"
        with self._open(url) as response, dest.open("wb") as out:
            try:
                shutil.copyfileobj(response, out, 1 << 20)
            except (OSError, http.client.HTTPException) as e:
                raise ResourceError(f"下载中断：{url}：{e}") from e
            # 按 Content-Length 发送时，连接提前断开不会报错，只会少收字节。
            expected = response.headers.get("Content-Length", "")
            if expected.isdigit() and out.tell() != int(expected):
                raise ResourceError(f"下载中断：{url}：收到 {out.tell()} 字节，应为 {expected} 字节")

    @staticmethod
    def _open(url: str, accept: str | None = None):
        headers = {"User-Agent": "maavideo2copilot"}
        if accept:
            headers["Accept"] = accept
        try:
            return _opener.open(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_SECONDS)
        except urllib.error.HTTPError as e:
            error = MissingResource if e.code == 404 else ResourceError
            raise error(f"请求失败：{url}（HTTP {e.code}）") from e
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            reason = getattr(e, "reason", e)
            raise ResourceError(f"无法访问 {url}：{reason}") from e
