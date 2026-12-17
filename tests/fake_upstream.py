"""本地 HTTP 假上游：模拟 GitHub 的 commits API 和 raw 文件，只放合成的小文件。"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import cv2
import numpy as np

from maavideo2copilot.resources import GAMEDATA, MAA
from maavideo2copilot.resources import upstream as up

RAID_STAGE_FILE = "act56side_ex04#f#-activities-act56side-level_act56side_ex04.json"
NORMAL_STAGE_FILE = "act56side_ex04-activities-act56side-level_act56side_ex04.json"

# 定稿测试用到的其他干员：(char_id, 名字, position, profession, 技能数量)。德克萨斯是 MELEE，有 2 个技能。
# 阿米娅有两种形态：近战 2 个技能，远程 3 个技能。Lancet-2 没有技能。
OTHER_OPERATORS = [
    ("char_9101_talulah", "塔露拉", "MELEE", "WARRIOR", 3),
    ("char_9102_tocka", "冻河", "RANGED", "SUPPORT", 2),
    ("char_9103_skadi", "斯卡蒂", "MELEE", "WARRIOR", 3),
    ("char_9104_exusiai", "能天使", "RANGED", "SNIPER", 3),
    ("char_9105_amiya_guard", "阿米娅", "MELEE", "WARRIOR", 2),
    ("char_9106_amiya_caster", "阿米娅", "RANGED", "CASTER", 3),
    ("char_9107_gladiia", "歌蕾蒂娅", "MELEE", "SPECIAL", 3),
    ("char_9108_kalts", "凯尔希", "RANGED", "MEDIC", 3),
    ("char_9109_monstr", "Mon3tr", "RANGED", "MEDIC", 3),
    ("char_9110_lancet", "Lancet-2", "RANGED", "MEDIC", 0),
]
# 游戏数据里的职业描述：钩索师是近战干员，特性写着可以放置于远程位。
DESCRIPTIONS = {"char_9107_gladiia": "技能可以使敌人产生<@ba.kw>位移</>\n可以放置于远程位"}
# 召唤物和关卡装置：(id, 名字, position, profession, 各阶段费用, 攻击范围)。凯尔希的召唤物 Mon3tr 和干员 Mon3tr 同名。
# Mon3tr 的攻击范围只有正前方一格，随朝向变化；障碍物的范围只有自己一格，转过来不变。
TOKENS = [
    ("token_9201_kalts_mon3tr", "Mon3tr", "MELEE", "TOKEN", [10, 10, 10], "1-1"),
    ("trap_9301_crate", "障碍物", "NONE", "TRAP", [5], "0-1"),
]
# 各阶段的部署费用（游戏数据 phases[].attributesKeyFrames[0].data.cost）；没列的干员不写费用。
COSTS = {"char_9108_kalts": [16, 18, 18], "char_9109_monstr": [16, 18, 18]}
SUMMONS = {"char_9108_kalts": ["token_9201_kalts_mon3tr"]}
# 单关文件（普通和突袭共用）：待部署区有 10 个障碍物，地图上预先摆着一个障碍物，在单关文件的第 0 行（最下面一行）第 2 列。
LEVEL_FILE = up.LEVEL_DIR + "activities/act56side/level_act56side_ex04.json"

# 工单规定的“最新”：MAA 是 dev-v2 分支，游戏数据是默认分支（GitHub 的 HEAD）。
# 这里写死，不引用生产代码的常量，改错分支时测试才会失败。
LATEST_REFS = {
    "MaaAssistantArknights/MaaAssistantArknights": "dev-v2",
    "Kengxxiao/ArknightsGameData": "HEAD",
}


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def onnx_bytes(tag: str) -> bytes:
    """最小的 ONNX ModelProto：ir_version 加一个填充过的 graph 字段。"""
    graph = tag.encode().ljust(1100, b"\0")
    return b"\x08\x07" + b"\x3a" + _varint(len(graph)) + graph


def _json(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode()


def _stage_entry(stage_id: str, code: str, filename: str) -> dict:
    return {
        "stageId": stage_id,
        "levelId": "activities/act56side/level_act56side_ex04",
        "code": code,
        "name": "硬纸箱",
        "width": 3,
        "height": 2,
        "filename": filename,
    }


def protocol_doc(tag: str) -> str:
    """协议文档里定稿要读的部分：动作类型、朝向的取值列表，以及 minimum_required 的示例。"""
    return f"""# 战斗流程协议 {tag}

```json
{{
    "actions": [
        {{
            "type": "部署", // 操作类型，可选，默认为 "Deploy"
            // "Deploy" | "Skill" | "Retreat" | "SpeedUp" | "BulletTime" | "SkillUsage" | "Output" | "SkillDaemon" | "MoveCamera" | "ResetStopwatch" | "Click" | "Swipe" | "SetUnitLocation"
            // "部署"   |  "技能"  |  "撤退"   | "二倍速"   |  "子弹时间"  |  "技能用法"   | "打印"  |  "摆完挂机" | "移动镜头" | "重置全局计时器" | "点击" | "滑动" | "设置单位坐标"
            "direction": "左", // 部署干员的干员朝向
            // "Left" | "Right" | "Up" | "Down" | "None"
            // "左"   |  "右"   | "上"  | "下"   |  "无"
        }}
    ],
    "minimum_required": "v6.7.0", // 最低要求 maa 版本号
}}
```
"""


def maa_files(tag: str) -> dict[str, bytes]:
    """一个合成的 MAA 提交。tag 写进关卡地图和协议文档，用来区分版本。

    地图 3×2，tiles[行][列]：突袭第 0 行是 不可部署、近战位、远程位，第 1 行是 近战位、近战位、远程位；
    普通关只有 [0, 0] 不同，是近战位。
    """
    stages = {f"main_{i:02d}": _stage_entry(f"main_{i:02d}", f"0-{i}", f"main_{i:02d}.json") for i in range(10)}
    stages["act56side_ex04#f#"] = _stage_entry("act56side_ex04#f#", "DS-EX-4", RAID_STAGE_FILE)
    stages["act56side_ex04"] = _stage_entry("act56side_ex04", "DS-EX-4", NORMAL_STAGE_FILE)

    def tile(buildable: int) -> dict:
        return {"buildableType": buildable, "heightType": 0, "tileKey": "tile_road"}

    def stage_map(stage_id: str, corner: int) -> dict:
        return {
            "code": "DS-EX-4",
            "name": f"硬纸箱 {tag}",
            "stageId": stage_id,
            "levelId": "activities/act56side/level_act56side_ex04",
            "width": 3,
            "height": 2,
            "tiles": [[tile(corner), tile(1), tile(2)], [tile(1), tile(1), tile(2)]],
            "view": [[0.0, -7.1, -11.5], [1.2, -7.6, -12.3]],
        }

    chars = {
        f"char_9{i:02d}_filler": {"name": f"填充{i}", "position": "RANGED", "profession": "SNIPER", "rangeId": ["3-1"]}
        for i in range(10)
    }
    chars["char_102_texas"] = {
        "name": "德克萨斯",
        "position": "MELEE",
        "profession": "PIONEER",
        "rangeId": ["1-1", "1-1", "1-1"],
    }
    for char_id, name, position, profession, _ in OTHER_OPERATORS:
        chars[char_id] = {"name": name, "position": position, "profession": profession, "rangeId": ["1-1"]}
    for token_id, name, position, profession, _, range_id in TOKENS:
        chars[token_id] = {"name": name, "position": position, "profession": profession, "rangeId": [range_id]}
    return {
        up.STAGE_INDEX: _json(stages),
        up.TILE_DIR + RAID_STAGE_FILE: _json(stage_map("act56side_ex04#f#", 0)),
        up.TILE_DIR + NORMAL_STAGE_FILE: _json(stage_map("act56side_ex04", 1)),
        up.BATTLE_DATA: _json({"chars": chars, "ranges": {"0-1": [[0, 0]], "1-1": [[0, 0], [1, 0]], "3-1": [[0, 0]]}}),
        up.DETECTOR_MODEL: onnx_bytes(f"det {tag}"),
        up.SKILL_READY_MODEL: onnx_bytes(f"skill-ready {tag}"),
        up.OCR_DET_MODEL: onnx_bytes(f"ocr-det {tag}"),
        up.OCR_REC_MODEL: onnx_bytes(f"ocr-rec {tag}"),
        up.OCR_KEYS: "\n".join(chr(0x4E00 + i) for i in range(120)).encode(),
        up.COPILOT_PROTOCOL: protocol_doc(tag).encode(),
        **{rel: icon_png(f"{tag} {e}") for e, rel in enumerate(up.ELITE_ICONS)},
        **{rel: icon_png(f"{tag} {role}") for role, rel in up.ROLE_ICONS.items()},
    }


def icon_png(tag: str) -> bytes:
    """一张 24×24 的灰度 PNG，像素值由 tag 决定，用来区分版本。"""
    level = int(hashlib.sha1(tag.encode()).hexdigest(), 16) % 256
    return cv2.imencode(".png", np.full((24, 24), level, np.uint8))[1].tobytes()


def _phases(costs: list[int] | None = None) -> list[dict]:
    levels = [50, 70, 80]
    if costs is None:
        return [{"maxLevel": top} for top in levels]
    return [
        {"maxLevel": top, "attributesKeyFrames": [{"level": 1, "data": {"cost": cost}}]}
        for top, cost in zip(levels, costs, strict=False)
    ]


def level_file() -> dict:
    """单关文件：mapData.map 和关卡地图一样 2 行 3 列；tokenInsts 的行号自下而上。"""

    def token(key: str) -> dict:
        return {"characterKey": key, "level": 1, "phase": "PHASE_0"}

    return {
        "options": {"initialCost": 10, "maxCost": 99, "costIncreaseTime": 1.0},
        "mapData": {"map": [[0, 1, 2], [3, 4, 5]], "tiles": []},
        "predefines": {
            "tokenCards": [{"initialCnt": 10, "hidden": False, "inst": token("trap_9301_crate")}],
            "tokenInsts": [{"position": {"row": 0, "col": 2}, "hidden": False, "inst": token("trap_9301_crate")}],
        },
    }


def gamedata_files(tag: str) -> dict[str, bytes]:
    """一个合成的游戏数据提交。tag 写进德克萨斯二技能的名字。"""
    phases = _phases()
    chars = {f"char_9{i:02d}_filler": {"name": f"填充{i}", "skills": [], "phases": phases} for i in range(10)}
    chars["char_102_texas"] = {
        "name": "德克萨斯",
        "skills": [{"skillId": "skcom_charge_cost[3]"}, {"skillId": "skchr_texas_2"}],
        "phases": phases,
    }
    manual = {"skillType": "MANUAL", "spData": {"maxChargeTime": 1}}
    skills = {f"sk_filler_{i}": {"levels": [{"name": f"填充技能{i}", **manual}]} for i in range(10)}
    for char_id, name, _, _, count in OTHER_OPERATORS:
        ids = [f"sk_{char_id}_{n}" for n in range(1, count + 1)]
        chars[char_id] = {"name": name, "skills": [{"skillId": s} for s in ids], "phases": _phases(COSTS.get(char_id))}
        if char_id in DESCRIPTIONS:
            chars[char_id]["description"] = DESCRIPTIONS[char_id]
        if char_id in SUMMONS:
            chars[char_id]["displayTokenDict"] = dict.fromkeys(SUMMONS[char_id], True)
        skills.update({s: {"levels": [{"name": s, **manual}]} for s in ids})
    for token_id, name, _, _, costs, _ in TOKENS:
        chars[token_id] = {"name": name, "skills": [], "phases": _phases(costs)}
    # 凯尔希的天赋：Mon3tr 被击倒后伤害周围的敌人（召唤物离场时会造成伤害，写在主人的说明里）
    chars["char_9108_kalts"]["talents"] = [
        {
            "candidates": [
                {"description": "<@ba.kw>Mon3tr</>在被击倒后使周围8格内所有敌人晕眩3秒并对其造成1200点真实伤害"}
            ]
        }
    ]
    # 德克萨斯：一技能自动触发、立即给费用；二技能手动、也给费用
    skills["skcom_charge_cost[3]"] = {
        "levels": [{"name": "冲锋号令·γ型", "skillType": "AUTO", "description": "立即获得<@ba.vup>{cost}</>点部署费用"}]
    }
    skills["skchr_texas_2"] = {
        "levels": [{"name": f"剑雨 {tag}", "description": "立即获得<@ba.vup>{cost}</>点费用", **manual}]
    }
    skills["skchr_amiya2_1"] = {"levels": [{"name": "影霄", **manual}]}
    amiya2 = {"name": "阿米娅", "skills": [{"skillId": "skchr_amiya2_1"}], "phases": phases}
    patch = {"patchChars": {"char_1001_amiya2": amiya2}}
    return {
        up.CHARACTER_TABLE: _json(chars),
        up.CHAR_PATCH_TABLE: _json(patch),
        up.SKILL_TABLE: _json(skills),
        LEVEL_FILE: _json(level_file()),
    }


class FakeUpstream:
    def __init__(self):
        self.commits: dict[tuple[str, str], dict[str, bytes]] = {}
        self.refs: dict[tuple[str, str], str] = {}
        self.requests: list[str] = []
        # 文件路径 -> （实际发出的字节数，"content-length" 或 "chunked"）：发到一半断开连接。
        self.cut_off: dict[str, tuple[int, str]] = {}
        # 文件路径 -> 重定向目标。
        self.redirects: dict[str, str] = {}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        port = self._server.server_address[1]
        self.api_url = f"http://127.0.0.1:{port}/api"
        self.raw_url = f"http://127.0.0.1:{port}/raw"

    def publish(self, upstream: up.Upstream, files: dict[str, bytes], ref: str | None = None) -> str:
        """把 files 作为一个新提交放到 ref（默认是上游的“最新”分支）上，返回其 SHA。"""
        digest = hashlib.sha1(upstream.repo.encode())
        for path in sorted(files):
            digest.update(path.encode() + b"\0" + files[path])
        sha = digest.hexdigest()
        self.commits[(upstream.repo, sha)] = dict(files)
        self.refs[(upstream.repo, ref or LATEST_REFS[upstream.repo])] = sha
        return sha

    def publish_both(self, tag: str) -> tuple[str, str]:
        return self.publish(MAA, maa_files(tag)), self.publish(GAMEDATA, gamedata_files(tag))

    def stop(self) -> None:
        """停止服务，之后的请求都会被拒绝连接。"""
        if self._thread.is_alive():
            self._server.shutdown()
            self._server.server_close()
            self._thread.join()

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake.requests.append(self.path)
                path = unquote(self.path)
                body = None
                file_path = None
                if path.startswith("/api/repos/"):
                    owner, repo, _commits, ref = path.removeprefix("/api/repos/").split("/", 3)
                    if self.headers.get("Accept") == "application/vnd.github.sha":
                        sha = fake.refs.get((f"{owner}/{repo}", ref))
                        body = sha.encode() if sha else None
                elif path.startswith("/raw/"):
                    owner, repo, sha, file_path = path.removeprefix("/raw/").split("/", 3)
                    if file_path in fake.redirects:
                        self.send_response(302)
                        self.send_header("Location", fake.redirects[file_path])
                        self.end_headers()
                        return
                    body = fake.commits.get((f"{owner}/{repo}", sha), {}).get(file_path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                sent, framing = fake.cut_off.get(file_path, (len(body), "content-length"))
                if framing == "chunked":
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(f"{len(body):x}\r\n".encode() + body[:sent])
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:sent])

            def log_message(self, *args):
                pass

        return Handler
