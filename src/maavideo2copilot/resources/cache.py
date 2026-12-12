"""资源缓存：清单记录固定的版本，文件按上游和提交 SHA 分目录存放。

布局：
    <缓存目录>/manifest.json
    <缓存目录>/files/<上游>/<sha>/<上游仓库里的路径>
    <缓存目录>/tmp/                下载暂存，与 files 同一文件系统

进入 files 的文件都已通过校验。清单只在新版本的索引文件全部就位后才替换，
所以更新中途失败时，旧清单指向的旧文件不受影响。
"""

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import platformdirs

from maavideo2copilot.resources.errors import ResourceError
from maavideo2copilot.resources.upstream import FULL_SHA, UPSTREAMS, GitHub, Upstream
from maavideo2copilot.resources.validate import Validator

MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1


def default_cache_dir() -> Path:
    configured = os.environ.get("MV2C_CACHE_DIR")
    if configured:
        return Path(configured)
    return Path(platformdirs.user_cache_dir("maavideo2copilot", appauthor=False))


@dataclass(frozen=True)
class Manifest:
    shas: dict[str, str]  # 上游 key -> 固定的完整 SHA
    updated_at: str


@dataclass(frozen=True)
class UpstreamStatus:
    upstream: Upstream
    sha: str
    missing_index_files: list[str]
    on_demand_files: int


class ResourceCache:
    def __init__(
        self,
        root: Path | None = None,
        source: GitHub | None = None,
        on_download: Callable[[str], None] | None = None,
    ):
        self.root = root if root is not None else default_cache_dir()
        self._source = source
        self._on_download = on_download

    @property
    def source(self) -> GitHub:
        # 只在需要联网时才读取上游地址配置。
        if self._source is None:
            self._source = GitHub.from_env()
        return self._source

    def manifest(self) -> Manifest | None:
        path = self.root / MANIFEST_NAME
        try:
            data = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return None
        except ValueError as e:
            raise ResourceError(f"清单 {path} 已损坏（{e}），运行 mv2c resources update 重新固定版本") from e
        try:
            if data["format"] != MANIFEST_FORMAT:
                raise ValueError(f"不支持的清单格式 {data['format']}")
            shas = {up.key: data["upstreams"][up.key]["sha"] for up in UPSTREAMS}
            if not all(isinstance(sha, str) and FULL_SHA.fullmatch(sha) for sha in shas.values()):
                raise ValueError("SHA 不完整")
            return Manifest(shas=shas, updated_at=data["updated_at"])
        except (KeyError, TypeError, ValueError) as e:
            raise ResourceError(f"清单 {path} 内容无效（{e}），运行 mv2c resources update 重新固定版本") from e

    def update(self, refs: Mapping[str, str | None] | None = None) -> Manifest:
        """把每个上游固定到 refs 指定的提交，未指定的固定到上游最新提交。"""
        refs = refs or {}
        shas = {up.key: self.source.resolve(up, refs.get(up.key) or up.latest_ref) for up in UPSTREAMS}
        with tempfile.TemporaryDirectory(dir=self._tmp_dir()) as stage:
            staged: list[tuple[Path, Path]] = []
            for up in UPSTREAMS:
                for rel, check in up.index_files:
                    dest = self.file_path(up, shas[up.key], rel)
                    if dest.is_file():
                        continue
                    tmp = Path(stage) / str(len(staged))
                    self._download(up, shas[up.key], rel, check, tmp)
                    staged.append((tmp, dest))
            for tmp, dest in staged:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp, dest)
        manifest = Manifest(shas=shas, updated_at=datetime.now(UTC).isoformat(timespec="seconds"))
        self._write_manifest(manifest)
        return manifest

    def pinned(self) -> Manifest:
        """固定的版本；还没有清单时固定到上游最新提交。"""
        return self.manifest() or self.update()

    def fetch(self, upstream: Upstream, sha: str, rel: str, check: Validator) -> Path:
        """返回缓存里的文件，缺失时按该 SHA 下载并校验。"""
        dest = self.file_path(upstream, sha, rel)
        if dest.is_file():
            return dest
        with tempfile.TemporaryDirectory(dir=self._tmp_dir()) as stage:
            tmp = Path(stage) / "download"
            self._download(upstream, sha, rel, check, tmp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dest)
        return dest

    def file_path(self, upstream: Upstream, sha: str, rel: str) -> Path:
        if not FULL_SHA.fullmatch(sha):
            raise ResourceError(f"不是完整的提交 SHA：{sha}")
        return self.root / "files" / upstream.key / sha / rel

    def status(self, manifest: Manifest) -> list[UpstreamStatus]:
        """清单固定的各版本在缓存里的文件情况。只读本地文件。"""
        result = []
        for up in UPSTREAMS:
            sha = manifest.shas[up.key]
            index = {rel for rel, _ in up.index_files}
            sha_dir = self.file_path(up, sha, "")
            cached = {p.relative_to(sha_dir).as_posix() for p in sha_dir.rglob("*") if p.is_file()}
            result.append(
                UpstreamStatus(
                    upstream=up,
                    sha=sha,
                    missing_index_files=[rel for rel, _ in up.index_files if rel not in cached],
                    on_demand_files=len(cached - index),
                )
            )
        return result

    def _download(self, upstream: Upstream, sha: str, rel: str, check: Validator, dest: Path) -> None:
        if self._on_download:
            self._on_download(f"{upstream.label} {rel}")
        self.source.download(upstream, sha, rel, dest)
        try:
            check(dest)
        except ValueError as e:
            raise ResourceError(f"{upstream.label} {rel}（{sha[:12]}）校验失败：{e}") from e

    def _tmp_dir(self) -> Path:
        path = self.root / "tmp"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_manifest(self, manifest: Manifest) -> None:
        data = {
            "format": MANIFEST_FORMAT,
            "updated_at": manifest.updated_at,
            "upstreams": {up.key: {"repo": up.repo, "sha": manifest.shas[up.key]} for up in UPSTREAMS},
        }
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self._tmp_dir(), suffix=".json", delete=False
        ) as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(f.name, self.root / MANIFEST_NAME)
