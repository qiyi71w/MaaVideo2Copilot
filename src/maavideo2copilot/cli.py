"""命令行入口 mv2c。

退出码：0 成功；1 其他错误；2 命令行用法错误；5 定稿检查不通过。原因说明输出到标准输出。
"""

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from maavideo2copilot.draft import DraftRejected, finalize_draft
from maavideo2copilot.resources import UPSTREAMS, ResourceCache, ResourceError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_REJECTED = 5


class _Parser(argparse.ArgumentParser):
    """用法错误的原因和用法说明输出到标准输出，退出码 2。子命令的解析器沿用这个类。"""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stdout)
        print(f"{self.prog}：错误：{message}")
        sys.exit(EXIT_USAGE)


def _resources_status(args: argparse.Namespace) -> int:
    cache = ResourceCache()
    print(f"缓存目录：{cache.root}")
    manifest = cache.manifest()
    if manifest is None:
        for up in UPSTREAMS:
            print(f"{up.label}（{up.repo}）：尚未固定")
        print("运行 mv2c resources update 固定到上游最新版本；首次使用资源时也会自动固定。")
        return EXIT_OK
    print(f"固定时间：{manifest.updated_at}")
    for s in cache.status(manifest):
        print(f"{s.upstream.label}（{s.upstream.repo}）：{s.sha}")
        total = len(s.upstream.index_files)
        line = f"  更新时下载的文件：{total - len(s.missing_index_files)}/{total} 已缓存"
        if s.missing_index_files:
            line += "，缺少 " + "、".join(s.missing_index_files) + "（用到时自动补下载）"
        print(line)
        print(f"  用到时下载的文件：已缓存 {s.on_demand_files} 个")
    return EXIT_OK


def _resources_update(args: argparse.Namespace) -> int:
    cache = ResourceCache(on_download=lambda what: print(f"下载 {what}", file=sys.stderr, flush=True))
    try:
        manifest = cache.update({"maa": args.maa, "gamedata": args.gamedata})
    except ResourceError as e:
        print(f"错误：{e}")
        print("更新未完成，固定的版本保持不变。")
        return EXIT_ERROR
    print("已固定：")
    for up in UPSTREAMS:
        print(f"{up.label}（{up.repo}）：{manifest.shas[up.key]}")
    return EXIT_OK


def _write_new(path: Path, data: bytes, force: bool) -> None:
    """先写同目录的临时文件，写完整后再放到 path，任何情况下都不删除 path。

    不加 force 时用硬链接发布，path 已存在就失败；文件系统不支持硬链接时，Windows 上改用不覆盖的 rename。
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if force:
            os.replace(tmp, path)
            return
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise
        except OSError:
            if os.name != "nt":
                raise
            os.rename(tmp, path)  # Windows 的 rename 在目标已存在时失败
    finally:
        Path(tmp).unlink(missing_ok=True)


def _serialize(copilot: dict) -> bytes:
    try:
        text = json.dumps(copilot, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        return text.encode("utf-8")
    except UnicodeEncodeError:
        raise DraftRejected(["作业里有无法用 UTF-8 保存的字符（例如单独的 \\ud800 这类代理码位）"]) from None
    except ValueError:
        raise DraftRejected(["作业里有 JSON 不允许的数值（Infinity 或 NaN，例如写成 1e309 的数）"]) from None
    except RecursionError:
        raise DraftRejected(["作业的 JSON 嵌套层数太多"]) from None


def _finalize(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"错误：输出文件已存在：{out}。加 --force 才会覆盖。")
        return EXIT_ERROR
    try:
        text = Path(args.draft).read_text("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        print(f"错误：读不到草稿 {args.draft}：{e}")
        return EXIT_ERROR
    try:
        data = _serialize(finalize_draft(text))
    except DraftRejected as e:
        print(f"定稿未通过，共 {len(e.issues)} 个问题：")
        for issue in e.issues:
            print(f"- {issue}")
        print("没有写出作业文件。")
        return EXIT_REJECTED
    try:
        _write_new(out, data, args.force)
    except FileExistsError:
        print(f"错误：输出文件已存在：{out}。加 --force 才会覆盖。")
        return EXIT_ERROR
    except OSError as e:
        print(f"错误：写不了作业文件 {out}：{e}")
        return EXIT_ERROR
    print(f"定稿通过，已写出作业：{out}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="mv2c", description="把明日方舟通关视频转换为 MAA 作业（非 MAA 官方项目）")
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")

    resources = commands.add_parser("resources", help="管理关卡、干员和模型等资源的固定版本与缓存")
    actions = resources.add_subparsers(dest="action", required=True, metavar="操作")

    status = actions.add_parser("status", help="显示固定的版本和缓存状态，不访问网络")
    status.set_defaults(handler=_resources_status)

    update = actions.add_parser("update", help="把固定版本更新到上游最新提交或指定的提交")
    update.add_argument("--maa", metavar="提交", help="MAA 仓库的提交 SHA、分支或标签；默认 dev-v2 分支的最新提交")
    update.add_argument("--gamedata", metavar="提交", help="游戏数据仓库的提交 SHA、分支或标签；默认默认分支的最新提交")
    update.set_defaults(handler=_resources_update)

    finalize = commands.add_parser("finalize", help="检查处理完待确认项的草稿，通过后写出作业")
    finalize.add_argument("draft", metavar="草稿", help="草稿文件（JSON）")
    finalize.add_argument("--out", required=True, metavar="作业文件", help="作业的输出路径；文件必须不存在")
    finalize.add_argument("--force", action="store_true", help="输出文件已存在时覆盖")
    finalize.set_defaults(handler=_finalize)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ResourceError as e:
        print(f"错误：{e}")
        return EXIT_ERROR
