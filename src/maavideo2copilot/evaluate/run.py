"""对每个样本运行 analyze，与人写作业比较，汇总成评估结果。"""

import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from maavideo2copilot.analyze import DRAFT_FILE
from maavideo2copilot.draft.protocol import CopilotProtocol
from maavideo2copilot.evaluate.compare import (
    CATEGORIES,
    FIELDS,
    ORDER_PARTS,
    SILENT_ERROR,
    UNDETERMINED,
    UNVERIFIABLE_FIELDS,
    compare,
)
from maavideo2copilot.evaluate.manifest import Case, Sample

RESULT_FILE = "evaluation.json"
SAMPLES_DIR = "samples"

# 运行 analyze：(样本, 视频, 输出目录) -> (退出码, 标准输出)
Analyze = Callable[[Sample, Path, Path], tuple[int, str]]

FIELD_LABELS = {
    "operator": "干员",
    "skill": "几技能",
    "location": "格子",
    "direction": "朝向",
    "order": "部署顺序",
    "skill_action": "技能动作",
    "retreat": "撤退",
    "bullet_time": "子弹时间",
    "set_unit_location": "设置单位坐标",
    "skill_usage": "技能用法",
    "difficulty": "难度",
}
ORDER_PART_LABELS = {"missing": "漏掉的部署", "extra": "多出的部署", "reordered": "先后"}
CATEGORY_LABELS = {
    "correct": "正确",
    "pending_hit": "待确认·候选有正确值",
    "pending_miss": "待确认·候选无正确值",
    "silent_error": "静默错误",
}


class OutputConflict(Exception):
    """输出目录里的样本目录不能写；消息是给用户看的原因。"""


def run_analyze(
    sample: Sample, video: Path, out: Path, resources: dict[str, str], force: bool = False
) -> tuple[int, str]:
    """在子进程里运行 mv2c analyze，进度照常输出到标准错误。resources 是评估固定的资源版本，子进程用同样的两个提交，
    不重新读资源清单：评估运行得久，中途可能有人更新了清单。"""
    argv = [sys.executable, "-m", "maavideo2copilot", "analyze", str(video), "--out", str(out)]
    argv += ["--battle", str(sample.battle), "--bv", sample.bv, "--part", str(sample.part)]
    argv += ["--resource-versions", resources["maa"], resources["gamedata"]]
    if force:
        argv.append("--force")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        argv, check=False, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env
    )
    return proc.returncode, proc.stdout


def evaluate(
    cases: list[Case],
    protocol: CopilotProtocol,
    out: Path,
    analyze: Analyze,
    resources: dict[str, str],
    progress: Callable[[str], None] = lambda line: None,
) -> dict[str, Any]:
    """逐个样本运行 analyze 并比较；analyze 返回非零，或者草稿记录的资源版本和 resources（评估固定的版本）不同的样本计为
    失败，不参与计数。

    样本的输出目录在 out/samples/<id>；这两层里有符号链接时，在运行任何 analyze 之前抛 OutputConflict，
    免得 analyze 经链接写到输出目录以外。
    """
    for path in (out / SAMPLES_DIR, *(out / SAMPLES_DIR / case.sample.id for case in cases)):
        if path.is_symlink():
            raise OutputConflict(f"输出目录里的 {path} 是符号链接；评估只写在输出目录里，不经过链接写入")
    totals = {f: dict.fromkeys(CATEGORIES, 0) for f in FIELDS}
    breakdown = {part: dict.fromkeys(CATEGORIES, 0) for part in ORDER_PARTS}
    no_direction_ui = 0
    direction_symmetric = 0
    undetermined = 0
    unverifiable = dict.fromkeys(UNVERIFIABLE_FIELDS, 0)
    unchecked: Counter[str] = Counter()
    unchecked_actions: dict[str, Counter[str]] = {"tool": Counter(), "reference": Counter()}
    others: dict[str, Counter[str]] = {"tool": Counter(), "reference": Counter()}
    timing: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for n, case in enumerate(cases, 1):
        sample = case.sample
        rel = Path(SAMPLES_DIR, sample.id)
        progress(f"[{n}/{len(cases)}] 样本 {sample.id}：{case.video}")
        code, output = analyze(sample, case.video, out / rel)
        entry: dict[str, Any] = {
            "id": sample.id,
            "copilot": sample.copilot,
            "bv": sample.bv,
            "part": sample.part,
            "battle": sample.battle,
            "corrections": [{"pointer": c.pointer, "value": c.value, "reason": c.reason} for c in sample.corrections],
            "skill_stops": [{"action": s.action, "reason": s.reason} for s in sample.stops],
            "skill_releases": [
                {"operator": r.operator, "releases": r.releases, "unused": r.unused, "reason": r.reason}
                for r in sample.releases
            ],
            "output": rel.as_posix(),
            "analyze_exit_code": code,
        }
        if code != 0:
            entry["analyze_output"] = output
            failed.append({"id": sample.id, "exit_code": code, "output": output})
            progress(f"  analyze 失败，退出码 {code}")
        elif (draft := json.loads((out / rel / DRAFT_FILE).read_text("utf-8")))["resources"] != resources:
            used = draft["resources"]
            reason = f"草稿用的资源版本（MAA {used['maa']}，游戏数据 {used['gamedata']}）和评估固定的版本不同，没有比较"
            entry["resources"] = used
            failed.append({"id": sample.id, "exit_code": code, "output": reason})
            progress(f"  {reason}")
        else:
            result = compare(
                draft,
                case.reference,
                protocol,
                case.units,
                case.skill_less,
                case.sample.unverifiable,
                case.symmetric,
                case.self_triggered,
                case.sample.skill_stops,
                case.sample.skill_releases,
                case.sample.difficulty,
            )
            for summed, part in ((totals, result["fields"]), (breakdown, result["order_breakdown"])):
                for field, counts in part.items():
                    for category, count in counts.items():
                        summed[field][category] += count
            no_direction_ui += result["direction_not_compared"]
            direction_symmetric += result["direction_symmetric"]
            undetermined += result["undetermined"]
            for field, count in result["reference_unverifiable"].items():
                unverifiable[field] += count
            left = result["unchecked"]
            unchecked.update(
                battles=int(bool(left["battle"])), units=len(left["units"]), skill_usage=left["skill_usage"]
            )
            for side, counts in left["actions"].items():
                unchecked_actions[side].update(counts)
            for side, counts in result["other_actions"].items():
                others[side].update(counts)
            timing.update(result["timing"])
            entry["pending"] = len(draft["pending"])
            # 待确认项占动作数的比例：动作数是草稿里的全部动作。
            entry["action_count"] = len(draft["copilot"]["actions"])
            entry["pending_ratio"] = entry["pending"] / entry["action_count"] if entry["action_count"] else None
            entry["resources"] = draft["resources"]
            entry.update(result)
        samples.append(entry)
    silent = sum(counts[SILENT_ERROR] for counts in totals.values())
    return {
        "resources": resources,
        "samples": samples,
        "failed": failed,
        "totals": totals,
        "order_breakdown": breakdown,
        "direction_not_compared": no_direction_ui,
        "direction_symmetric": direction_symmetric,
        "undetermined": undetermined,
        "reference_unverifiable": unverifiable,
        "unchecked": {
            **{key: unchecked[key] for key in ("battles", "units", "skill_usage")},
            "actions": {side: dict(sorted(counts.items())) for side, counts in unchecked_actions.items()},
        },
        "other_actions": {side: dict(sorted(counts.items())) for side, counts in others.items()},
        "timing": dict(timing),
        "silent_errors": silent,
        "zero_silent_errors": not failed and silent == 0,
    }


def summary_lines(result: dict[str, Any]) -> list[str]:
    """标准输出里打印的汇总。"""
    samples, failed = result["samples"], result["failed"]
    lines = [f"评估了 {len(samples)} 个样本，失败 {len(failed)} 个。"]
    lines.append("字段：" + " / ".join(CATEGORY_LABELS[c] for c in CATEGORIES))
    for field in FIELDS:
        counts = result["totals"][field]
        lines.append(f"  {FIELD_LABELS[field]}：" + " / ".join(str(counts[c]) for c in CATEGORIES))
    lines.append("部署顺序按成因拆开（已经计在部署顺序里，不另外计入静默错误）：")
    for part in ORDER_PARTS:
        counts = result["order_breakdown"][part]
        lines.append(f"  {ORDER_PART_LABELS[part]}：" + " / ".join(str(counts[c]) for c in CATEGORIES))
    if result["undetermined"]:
        lines.append(f"技能用法未定（只能证明本局表现相同，不算正确，也不算静默错误）：{result['undetermined']} 个")
        for s in samples:
            lines += [
                f"  {s['id']} {u['subject']}：{u['note']}"
                for u in s.get("skill_usage", [])
                if u["result"] == UNDETERMINED
            ]
    if result["direction_not_compared"]:
        lines.append(f"没有朝向选择界面、朝向不比较的召唤物和关卡装置部署：{result['direction_not_compared']} 个")
    if result["direction_symmetric"]:
        lines.append(
            f"攻击范围旋转对称、技能和天赋和朝向无关、工具没有问朝向的干员部署（朝向不比较）：{result['direction_symmetric']} 个"
        )
        for s in samples:
            if s.get("direction_symmetric"):
                lines.append(f"  {s['id']}：{s['direction_symmetric']} 个")
    if any(result["reference_unverifiable"].values()):
        lines.append("参照无法核对、未比较的字段：" + _unverifiable(result["reference_unverifiable"]))
        for s in samples:
            if any(s.get("reference_unverifiable", {}).values()):
                lines.append(f"  {s['id']}：" + _unverifiable(s["reference_unverifiable"]))
    unchecked = _unchecked(result["unchecked"], result["unchecked"]["battles"], result["unchecked"]["units"])
    if unchecked:
        lines.append(f"没有核对、不在上面各项里的部分：{unchecked}")
        for s in samples:
            left = s.get("unchecked")
            if left and (listed := _unchecked(left, bool(left["battle"]), len(left["units"]))):
                names = "、".join(_unit(u) for u in left["units"])
                lines.append(f"  {s['id']}：{listed}" + (f"（{names}）" if names else ""))
    not_compared = [s["id"] for s in samples if "compared" in s and not s["compared"]]
    if not_compared:
        lines.append(f"部署对应不上、其他字段未比较的样本：{'、'.join(not_compared)}")
    pending = [s["pending"] for s in samples if "pending" in s]
    if pending:
        lines.append(
            f"每个对局的待确认项：最少 {min(pending)}，中位数 {statistics.median(pending):g}，"
            f"最多 {max(pending)}，共 {sum(pending)}"
        )
    ratios = [s["pending_ratio"] for s in samples if s.get("pending_ratio") is not None]
    if ratios:
        lines.append(
            f"每个对局待确认项占动作数的比例：最少 {min(ratios):.0%}，中位数 {statistics.median(ratios):.0%}，"
            f"最多 {max(ratios):.0%}"
        )
        for s in samples:
            if s.get("pending_ratio") is not None:
                lines.append(f"  {s['id']}：{s['pending']}/{s['action_count']}（{s['pending_ratio']:.0%}）")
    for side, label in (("tool", "草稿"), ("reference", "人写作业")):
        if result["other_actions"][side]:
            listed = "，".join(f"{kind} {n} 个" for kind, n in result["other_actions"][side].items())
            lines.append(f"不参与对应的其他动作（{label}）：{listed}")
    if result["timing"].get("matched"):
        t = result["timing"]
        lines.append(
            f"对应上的动作 {t['matched']} 个，其中即时和择时写法不同的 {t['immediate_vs_timed']} 个，"
            f"技能和撤退与部署之间的先后不同的 {t['reordered']} 个（只记录，不计分）"
        )
    lines.append(f"资源版本：MAA {result['resources']['maa']}，游戏数据 {result['resources']['gamedata']}")
    for f in failed:
        reason = f["output"].strip().splitlines()
        code = f"退出码 {f['exit_code']}" if f["exit_code"] else ""
        lines.append(f"失败样本 {f['id']}：" + "，".join(filter(None, (code, *reason[:1]))))
    blind = sum(result["reference_unverifiable"].values())
    left_out = "；".join(filter(None, (f"参照无法核对的字段 {blind} 个" if blind else "", unchecked)))
    if result["zero_silent_errors"]:
        lines.append("零静默错误：成立" + (f"，只指核对过的部分；没有核对的还有：{left_out}" if left_out else ""))
    else:
        line = f"零静默错误：不成立（静默错误 {result['silent_errors']} 个，失败的样本 {len(failed)} 个）"
        lines.append(line + (f"；另有没有核对的：{left_out}" if left_out else ""))
    return lines


def _unverifiable(counts: dict[str, int]) -> str:
    return "，".join(f"{FIELD_LABELS[field]} {n} 个" for field, n in counts.items() if n)


def _unit(row: dict[str, Any]) -> str:
    """没有核对的单位的称呼；只有同名单位里的一次部署没有核对时写明是哪个部署动作。"""
    return str(row["unit"]) if row["deploy"] is None else f"{row['unit']}（动作 {row['deploy']} 的部署）"


def _unchecked(left: dict[str, Any], battles: int, units: int) -> str:
    """没有核对的单位、动作和技能用法的数量；都核对过时是空字符串。left 是一个样本或全部样本的 unchecked。"""
    tool, reference = (sum(left["actions"][side].values()) for side in ("tool", "reference"))
    parts = [(battles, f"整局单位的对局 {battles:d} 个"), (units, f"单位 {units} 个")]
    parts += [(tool, f"草稿动作 {tool} 个"), (reference, f"人写作业动作 {reference} 个")]
    parts.append((left["skill_usage"], f"技能用法 {left['skill_usage']} 个"))
    return "，".join(text for count, text in parts if count)
