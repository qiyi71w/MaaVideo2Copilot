# 安装与更新

## 安装

需要 Python 3.11 或更新版本，以及 [uv](https://docs.astral.sh/uv/)。

```bash
uv tool install git+https://github.com/qiyi71w/MaaVideo2Copilot
mv2c --help
```

## 资源

识别用到的数据和模型不随工具分发，而是从两个上游仓库按需下载：

| 上游 | 仓库 | “最新”指 | 提供 |
|---|---|---|---|
| MAA | `MaaAssistantArknights/MaaAssistantArknights` | `dev-v2` 分支的最新提交 | 关卡地图、干员数据和攻击范围表、干员检测模型 `operators_det.onnx`、技能就绪分类器 `skill_ready_cls.onnx`（判断场上单位头顶有没有技能就绪标记）、PaddleOCR 文字识别模型和字典、精英化图标模板和待部署区卡片的职业图标模板（PNG）、MAA 作业协议文档 |
| 游戏数据 | `Kengxxiao/ArknightsGameData`（zh_CN） | 默认分支的最新提交 | 干员的技能列表和技能名、各精英阶段的等级上限和部署费用、职业描述（写明“可以放置于远程位/近战位”的干员，部署格子按它放宽）、干员的召唤物（`displayTokenDict`）、单关文件里的关卡装置（`tokenCards`、`tokenInsts`） |

文件都通过 HTTPS 按完整的提交 SHA 下载。工具只加载 JSON、文本、ONNX 文件和 PNG 图标；PNG 先按文件头检查尺寸，再解码。

### 固定版本

两个上游各固定在一个提交上，记录在缓存目录的 `manifest.json` 里。固定版本不变，用到的数据就不变，结果可以复现。

- 第一次使用资源时，如果还没有固定过版本，工具会把两个上游固定到当时的最新提交。
- 之后上游再有新提交，固定的版本也不会自动变化，需要手动运行 `mv2c resources update`。

### 查看状态

```bash
mv2c resources status
```

显示缓存目录、固定时间和两个上游固定的提交 SHA；每个上游再显示更新时下载的文件已缓存几个（缺了哪些会列出文件名）、用到时才下载的文件（如关卡地图）已缓存几个。这个命令不访问网络；还没有固定过版本时显示“尚未固定”。

### 更新

```bash
mv2c resources update                       # 两个上游都更新到最新提交
mv2c resources update --maa <提交>          # MAA 固定到指定提交，游戏数据更新到最新提交
mv2c resources update --gamedata <提交>     # 游戏数据固定到指定提交，MAA 更新到最新提交
```

`<提交>` 可以是完整的提交 SHA，也可以是分支名、标签或简写 SHA，工具会先把它解析成完整 SHA。没有指定的上游更新到最新提交。

更新时先下载关卡总表、干员数据、检测模型、技能就绪分类器、OCR 模型和字典，以及游戏数据的干员表和技能表，逐个检查能否解析、大小是否合理，全部通过后才切换固定版本。单个关卡的地图、单关文件和作业协议文档在用到时才下载。

下载或检查失败时，命令返回 1 并说明原因，固定的版本和已缓存的文件保持不变，可以照常使用。

### 缓存与离线使用

缓存默认放在系统的用户缓存目录：

| 系统 | 位置 |
|---|---|
| Linux | `~/.cache/maavideo2copilot`（或 `$XDG_CACHE_HOME/maavideo2copilot`） |
| macOS | `~/Library/Caches/maavideo2copilot` |
| Windows | `%LOCALAPPDATA%\maavideo2copilot\Cache` |

设置环境变量 `MV2C_CACHE_DIR` 可以换到别的位置。

缓存里缺少文件时，工具按固定的版本重新下载。旧版本的工具建的缓存里没有新版本要用的文件（例如技能就绪分类器）时也一样，会联网按固定的版本补齐，固定的版本不变。用到的文件都已缓存后，不需要联网。不同版本的文件分开存放，更新后旧版本的文件仍保留在缓存里；不需要时可以删除整个缓存目录，工具会在下次使用时重新下载。
