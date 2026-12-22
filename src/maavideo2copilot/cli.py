"""命令行入口 mv2c。

退出码：0 成功；1 其他错误；2 命令行用法错误；3 视频不受支持；4 需要指定对局；5 定稿检查不通过。原因说明输出到标准输出。
"""

import argparse
import errno
import functools
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from maavideo2copilot.analyze import (
    DRAFT_FILE,
    REPORT_FILE,
    AnalysisError,
    BattleChoiceNeeded,
    UnsupportedVideo,
    Video,
    analyze,
    battle_list,
)
from maavideo2copilot.analyze.identity import symmetric_operators
from maavideo2copilot.draft import DraftRejected, finalize_draft, load_protocol
from maavideo2copilot.draft.finalize import copilot_units, skill_less_operators
from maavideo2copilot.evaluate import (
    RESULT_FILE,
    ManifestError,
    OutputConflict,
    evaluate,
    prepare,
    run_analyze,
    self_triggered_skills,
    summary_lines,
)
from maavideo2copilot.observation import Difficulty, Source
from maavideo2copilot.resources import UPSTREAMS, ResourceCache, ResourceError, open_resources

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_UNSUPPORTED = 3
EXIT_CHOOSE_BATTLE = 4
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
    """不覆盖地写出 path，任何情况下都不删除别人的文件。

    先写同目录的临时文件，写完整后再放到 path：加 force 时用 rename 替换；不加时用硬链接发布，path 已存在就失败。
    文件系统不支持硬链接（如 FAT/exFAT）时，Windows 上改用不覆盖的 rename，其他系统上改为独占创建 path 直接写，
    见 _create_new。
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
            if os.name == "nt":
                os.rename(tmp, path)  # Windows 的 rename 在目标已存在时失败
            else:
                _create_new(path, data)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _create_new(path: Path, data: bytes) -> None:
    """独占创建 path 并直接写入 data，path 已存在时抛出 FileExistsError。

    写到一半出错时不删 path：这时 path 上的文件可能已经被别的程序换掉，而 FAT 上文件的编号在写入数据后会变，
    认不准它是不是这次创建的。报错里写明 path，由用户删掉后重新运行。
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with open(fd, "wb") as f:
            f.write(data)
    except OSError as e:
        raise OSError(e.errno or errno.EIO, f"{e.strerror or e}；{path} 只写了一部分，请删掉它再重新运行") from e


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


class _OutputProblem(Exception):
    """输出目录不能写；消息是给用户看的原因。"""


def _check_output_dir(out: Path, force: bool) -> None:
    try:
        if out.exists() and not out.is_dir():
            raise _OutputProblem(f"输出位置已存在，而且不是目录：{out}")
        if out.is_dir() and not force and any(out.iterdir()):
            raise _OutputProblem(f"输出目录不是空的：{out}。加 --force 才会写入（同名文件会被覆盖）。")
    except OSError as e:
        raise _OutputProblem(f"无法检查输出目录 {out}：{e}") from None


def _publish(staging: Path, out: Path, force: bool) -> None:
    """把暂存目录里的草稿和证据图写进输出目录。

    暂存目录里只有文件，全部写在输出目录这一层，不经过输出目录里已有的任何子目录。
    先核对冲突：同名位置是目录时什么都不写。文件用 _write_new 逐个写入，目标是符号链接时
    只替换链接本身；不加 force 时不覆盖已有文件。草稿最后写。
    """
    _check_output_dir(out, force)
    files = sorted(staging.iterdir(), key=lambda p: (p.name == DRAFT_FILE, p.name))
    try:
        for src in files:
            dest = out / src.name
            if dest.is_dir() and not dest.is_symlink():
                raise _OutputProblem(f"输出目录里已有同名的目录：{dest}，没有覆盖")
        out.mkdir(parents=True, exist_ok=True)
        for src in files:
            dest = out / src.name
            try:
                _write_new(dest, src.read_bytes(), force)
            except FileExistsError:
                raise _OutputProblem(f"输出目录里已经有 {dest}，没有覆盖。加 --force 才会覆盖。") from None
    except OSError as e:
        raise _OutputProblem(f"写不了输出目录 {out}：{e}") from None


def _analyze(args: argparse.Namespace) -> int:
    path, out = Path(args.video), Path(args.out)
    try:
        _check_output_dir(out, args.force)
    except _OutputProblem as e:
        print(f"错误：{e}")
        return EXIT_ERROR
    if not path.is_file():
        print(f"错误：找不到视频文件：{path}")
        return EXIT_ERROR
    print(f"读取视频 {path}", file=sys.stderr, flush=True)
    try:
        video = Video(path)
    except UnsupportedVideo as e:
        print(f"视频不受支持：{e}")
        print("没有写出草稿。")
        return EXIT_UNSUPPORTED
    source = Source(video=path.name, bv=args.bv, part=args.part, up=args.up)
    try:
        with tempfile.TemporaryDirectory(prefix="mv2c-analyze-") as staging:
            try:
                res = open_resources(*args.resource_versions or ())
                draft = analyze(video, Path(staging), source, res, args.battle, args.difficulty)
            except UnsupportedVideo as e:
                print(f"视频不受支持：{e}")
                print("没有写出草稿。")
                return EXIT_UNSUPPORTED
            except BattleChoiceNeeded as e:
                print("\n".join(battle_list(e)))
                print("没有写出草稿。")
                return EXIT_CHOOSE_BATTLE
            except AnalysisError as e:
                print(f"错误：{e}")
                print("没有写出草稿。")
                return EXIT_ERROR
            _publish(Path(staging), out, args.force)
    except _OutputProblem as e:
        print(f"错误：{e}")
        return EXIT_ERROR
    except OSError as e:
        print(f"错误：分析时读写临时文件失败：{e}")
        print("没有写出草稿。")
        return EXIT_ERROR
    finally:
        video.close()
    deploys = sum(1 for a in draft["copilot"]["actions"] if a.get("type") == "Deploy")
    print(f"已写出草稿：{out / DRAFT_FILE}")
    print(f"关卡 {draft['copilot']['stage_name']}，部署动作 {deploys} 个，待确认项 {len(draft['pending'])} 个。")
    print(f"用浏览器打开报告 {out / REPORT_FILE}，对照证据图处理待确认项，再用 mv2c finalize 定稿。")
    return EXIT_OK


def _evaluate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    try:
        _check_output_dir(out, args.force)
    except _OutputProblem as e:
        print(f"错误：{e}")
        return EXIT_ERROR
    root = args.video_root or os.environ.get("MV2C_VIDEO_ROOT") or None
    res = open_resources()
    protocol = load_protocol(res)
    try:
        cases = prepare(
            Path(args.manifest),
            Path(root) if root else None,
            protocol,
            units=functools.partial(copilot_units, res, protocol),
            skill_less=functools.partial(skill_less_operators, res),
            symmetric=functools.partial(symmetric_operators, res),
            self_triggered=functools.partial(self_triggered_skills, res),
        )
    except ManifestError as e:
        print(f"错误：{e}")
        print("没有运行评估。")
        return EXIT_ERROR
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"错误：写不了输出目录 {out}：{e}")
        return EXIT_ERROR
    try:
        result = evaluate(
            cases,
            protocol,
            out,
            functools.partial(run_analyze, resources=res.versions, force=args.force),
            res.versions,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
        )
    except OutputConflict as e:
        print(f"错误：{e}")
        print("没有运行评估。")
        return EXIT_ERROR
    data = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path = out / RESULT_FILE
    try:
        _write_new(path, data, args.force)
    except FileExistsError:
        print(f"错误：输出目录里已经有 {path}，没有覆盖。加 --force 才会覆盖。")
        return EXIT_ERROR
    except OSError as e:
        print(f"错误：写不了评估结果 {path}：{e}")
        return EXIT_ERROR
    print("\n".join(summary_lines(result)))
    print(f"评估结果：{path}")
    return EXIT_OK


def _battle_number(text: str) -> int:
    try:
        number = int(text)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"对局编号要是从 1 开始的整数：{text}")
    return number


_DIFFICULTIES = {"普通": Difficulty.NORMAL, "突袭": Difficulty.RAID, "兼容": Difficulty.BOTH}


def _difficulty(text: str) -> Difficulty:
    if text not in _DIFFICULTIES:
        raise argparse.ArgumentTypeError(f"难度只能是 {'、'.join(_DIFFICULTIES)} 之一：{text}")
    return _DIFFICULTIES[text]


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

    analyze_cmd = commands.add_parser("analyze", help="分析通关视频，生成草稿和证据图")
    analyze_cmd.add_argument("video", metavar="视频", help="通关视频文件")
    analyze_cmd.add_argument("--out", required=True, metavar="目录", help="草稿和证据图的输出目录；必须不存在或为空")
    analyze_cmd.add_argument("--force", action="store_true", help="输出目录不是空的时也写入，覆盖同名文件")
    analyze_cmd.add_argument("--bv", metavar="BV号", help="视频的 BV 号，写进作业说明")
    analyze_cmd.add_argument("--part", type=int, metavar="分P", help="视频的分 P 序号，写进作业说明")
    analyze_cmd.add_argument("--up", metavar="UP主", help="视频作者，写进作业说明")
    analyze_cmd.add_argument(
        "--battle",
        type=_battle_number,
        metavar="编号",
        help="文件里有多个对局时，只处理第几个（从 1 开始）；不指定时会列出各个对局",
    )
    analyze_cmd.add_argument(
        "--difficulty",
        type=_difficulty,
        metavar="普通|突袭|兼容",
        help="作业的难度，覆盖按开战前画面的判断；兼容表示普通和突袭都能用",
    )
    # 只给 mv2c evaluate 的分析子进程用（evaluate.run_analyze）：和评估用同样的两个提交，不读资源清单
    analyze_cmd.add_argument("--resource-versions", nargs=2, help=argparse.SUPPRESS)
    analyze_cmd.set_defaults(handler=_analyze)

    finalize = commands.add_parser("finalize", help="检查处理完待确认项的草稿，通过后写出作业")
    finalize.add_argument("draft", metavar="草稿", help="草稿文件（JSON）")
    finalize.add_argument("--out", required=True, metavar="作业文件", help="作业的输出路径；文件必须不存在")
    finalize.add_argument("--force", action="store_true", help="输出文件已存在时覆盖")
    finalize.set_defaults(handler=_finalize)

    evaluate_cmd = commands.add_parser("evaluate", help="用配对样本评估草稿：逐个样本运行 analyze，与人写作业比较")
    evaluate_cmd.add_argument("manifest", metavar="样本清单", help="样本清单文件（JSON）")
    evaluate_cmd.add_argument(
        "--out", required=True, metavar="目录", help="评估结果和各样本 analyze 输出的目录；必须不存在或为空"
    )
    evaluate_cmd.add_argument(
        "--video-root", metavar="目录", help="视频根目录，清单里的相对视频路径相对它；默认取环境变量 MV2C_VIDEO_ROOT"
    )
    evaluate_cmd.add_argument("--force", action="store_true", help="输出目录不是空的时也写入，覆盖同名文件")
    evaluate_cmd.set_defaults(handler=_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ResourceError as e:
        print(f"错误：{e}")
        return EXIT_ERROR
