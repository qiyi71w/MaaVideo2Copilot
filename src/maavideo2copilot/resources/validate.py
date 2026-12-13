"""下载文件的校验：能否解析、结构和大小是否合理。

每个校验函数接收已下载的文件，不合格时抛出 ValueError 说明原因。
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

Validator = Callable[[Path], None]

# 真实上游的各张表都有上千条；少于这个数说明拿到的不是完整的表。
MIN_TABLE_ENTRIES = 10
MIN_ONNX_BYTES = 1024
MIN_OCR_KEYS = 100
ICON_SIZE = (8, 128)  # 图标模板的边长范围（像素）


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _json(path: Path) -> Any:
    with path.open("rb") as f:
        return json.load(f)


def _table(path: Path, what: str) -> dict[str, Any]:
    data = _json(path)
    _check(isinstance(data, dict), f"{what}不是 JSON 对象")
    _check(len(data) >= MIN_TABLE_ENTRIES, f"{what}只有 {len(data)} 条")
    return data


def _is_plain_filename(name: Any) -> bool:
    return (
        isinstance(name, str)
        and name not in ("", ".", "..")
        and "/" not in name
        and "\\" not in name
    )


def stage_index(path: Path) -> None:
    data = _table(path, "关卡总表")
    for entry in data.values():
        _check(
            isinstance(entry, dict)
            and all(isinstance(entry.get(k), str) for k in ("stageId", "levelId", "code", "name"))
            and _is_plain_filename(entry.get("filename"))
            and all(isinstance(entry.get(k), int) for k in ("width", "height")),
            "关卡总表的条目缺少字段",
        )


def stage_map(path: Path) -> None:
    data = _json(path)
    _check(isinstance(data, dict), "关卡地图不是 JSON 对象")
    width, height, tiles = data.get("width"), data.get("height"), data.get("tiles")
    _check(isinstance(width, int) and isinstance(height, int), "关卡地图缺少宽高")
    _check(
        isinstance(tiles, list)
        and len(tiles) == height
        and all(isinstance(row, list) and len(row) == width for row in tiles),
        "关卡地图的格子与宽高不符",
    )
    view = data.get("view")
    _check(isinstance(view, list) and len(view) == 2, "关卡地图缺少两个机位")


def battle_data(path: Path) -> None:
    data = _json(path)
    _check(isinstance(data, dict), "干员数据不是 JSON 对象")
    chars, ranges = data.get("chars"), data.get("ranges")
    _check(isinstance(chars, dict) and len(chars) >= MIN_TABLE_ENTRIES, "干员数据缺少干员")
    _check(isinstance(ranges, dict) and len(ranges) > 0, "干员数据缺少攻击范围表")
    for char in chars.values():
        _check(
            isinstance(char, dict)
            and isinstance(char.get("name"), str)
            and isinstance(char.get("rangeId"), list),
            "干员数据的条目缺少字段",
        )


def _check_characters(chars: dict[str, Any], what: str) -> None:
    for char in chars.values():
        _check(
            isinstance(char, dict)
            and isinstance(char.get("name"), str)
            and isinstance(char.get("skills"), list)
            and isinstance(char.get("phases"), list)
            and all(isinstance(p, dict) and isinstance(p.get("maxLevel"), int) for p in char["phases"]),
            f"{what}的条目缺少字段",
        )


def character_table(path: Path) -> None:
    _check_characters(_table(path, "干员表"), "干员表")


def char_patch_table(path: Path) -> None:
    data = _json(path)
    _check(isinstance(data, dict), "干员表（char_patch_table）不是 JSON 对象")
    patch_chars = data.get("patchChars")
    _check(isinstance(patch_chars, dict), "干员表（char_patch_table）缺少 patchChars")
    _check_characters(patch_chars, "干员表（char_patch_table）")


def skill_table(path: Path) -> None:
    for skill in _table(path, "技能表").values():
        _check(isinstance(skill, dict) and isinstance(skill.get("levels"), list), "技能表的条目缺少字段")


def _is_token_entry(entry: Any, positioned: bool) -> bool:
    if not (isinstance(entry, dict) and isinstance(entry.get("inst"), dict)):
        return False
    if not isinstance(entry["inst"].get("characterKey"), str):
        return False
    position = entry.get("position")
    return not positioned or (
        isinstance(position, dict) and all(isinstance(position.get(k), int) for k in ("row", "col"))
    )


def level(path: Path) -> None:
    data = _json(path)
    _check(isinstance(data, dict), "单关文件不是 JSON 对象")
    map_data = data.get("mapData")
    _check(
        isinstance(map_data, dict) and isinstance(map_data.get("map"), list) and len(map_data["map"]) > 0,
        "单关文件缺少地图",
    )
    predefines = data.get("predefines")
    _check(predefines is None or isinstance(predefines, dict), "单关文件的 predefines 不是对象")
    for key, positioned in (("tokenCards", False), ("tokenInsts", True)):
        entries = (predefines or {}).get(key) or []
        _check(
            isinstance(entries, list) and all(_is_token_entry(e, positioned) for e in entries),
            f"单关文件的 {key} 条目缺少字段",
        )


def onnx_model(path: Path) -> None:
    data = path.read_bytes()
    _check(len(data) >= MIN_ONNX_BYTES, f"文件只有 {len(data)} 字节")
    fields = _protobuf_fields(memoryview(data))
    # ModelProto：字段 1 是 ir_version，字段 7 是计算图。
    _check((1, 0) in fields and (7, 2) in fields, "缺少 ONNX 模型的版本号或计算图")


def ocr_keys(path: Path) -> None:
    keys = [line for line in path.read_text("utf-8").splitlines() if line]
    _check(len(keys) >= MIN_OCR_KEYS, f"字典只有 {len(keys)} 个字符")


def text(path: Path) -> None:
    _check(bool(path.read_text("utf-8").strip()), "文件为空")


def icon(path: Path) -> None:
    data = path.read_bytes()
    _check(data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR", "不是 PNG 图片")
    # 解码前先按文件头里的宽高检查大小。
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    low, high = ICON_SIZE
    _check(low <= width <= high and low <= height <= high, f"图标大小 {width}×{height} 不合理")
    _check(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) is not None, "PNG 图片无法解码")


def _protobuf_fields(buf: memoryview) -> set[tuple[int, int]]:
    """遍历 protobuf 消息的顶层字段，返回出现过的（字段号，线型）。"""
    seen: set[tuple[int, int]] = set()
    i, end = 0, len(buf)
    while i < end:
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        _check(field > 0, "protobuf 字段号无效")
        if wire == 0:
            _, i = _varint(buf, i)
        elif wire == 1:
            i += 8
        elif wire == 2:
            length, i = _varint(buf, i)
            i += length
        elif wire == 5:
            i += 4
        else:
            raise ValueError(f"protobuf 线型 {wire} 无效")
        _check(i <= end, "文件被截断")
        seen.add((field, wire))
    return seen


def _varint(buf: memoryview, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        _check(i < len(buf), "文件被截断")
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, i
        shift += 7
        _check(shift < 64, "protobuf varint 过长")
