"""命令行入口 mv2c。

退出码：0 成功；1 其他错误；2 命令行用法错误。原因说明输出到标准输出。
"""

import argparse
import sys
from collections.abc import Sequence

from maavideo2copilot.resources import UPSTREAMS, ResourceCache, ResourceError

EXIT_OK = 0
EXIT_ERROR = 1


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mv2c", description="把明日方舟通关视频转换为 MAA 作业（非 MAA 官方项目）")
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")

    resources = commands.add_parser("resources", help="管理关卡、干员和模型等资源的固定版本与缓存")
    actions = resources.add_subparsers(dest="action", required=True, metavar="操作")

    status = actions.add_parser("status", help="显示固定的版本和缓存状态，不访问网络")
    status.set_defaults(handler=_resources_status)

    update = actions.add_parser("update", help="把固定版本更新到上游最新提交或指定的提交")
    update.add_argument("--maa", metavar="提交", help="MAA 仓库的提交 SHA、分支或标签；默认 dev-v2 分支的最新提交")
    update.add_argument("--gamedata", metavar="提交", help="游戏数据仓库的提交 SHA、分支或标签；默认默认分支的最新提交")
    update.set_defaults(handler=_resources_update)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ResourceError as e:
        print(f"错误：{e}")
        return EXIT_ERROR
