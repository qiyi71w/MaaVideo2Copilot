# MaaVideo2Copilot

把明日方舟的通关视频转换为 [MAA](https://github.com/MaaAssistantArknights/MaaAssistantArknights) 自动战斗作业的离线命令行工具，命令名 `mv2c`。

**非 MAA 官方项目。**

## 状态

里程碑 1 已完成：从一个本地通关视频生成部署类作业的草稿，人工处理完草稿里的待确认项后，定稿为可以导入 MAA 的作业。

里程碑 2 进行中，目标是在草稿里补上召唤物和关卡装置的部署、择时动作、技能、撤退和子弹时间，并减少待确认项。

目前可用的命令：

- `mv2c resources`：获取并缓存关卡地图、干员数据和识别模型，版本固定，可以手动更新。
- `mv2c analyze`：分析通关视频，生成草稿、报告和证据图。目前识别关卡、部署的干员和几技能、部署顺序、格子和朝向、倍速切换；没拍到对局开局、或检测到跳剪的视频会被拒绝（跳剪检测的范围见[限制](docs/analyze.md#限制)）。报告是一个本地网页，列出每个待确认项的证据图、候选值和把握程度。
- `mv2c finalize`：检查处理完待确认项的草稿，通过后写出作业。
- `mv2c evaluate`：用配对样本（通关视频加人写作业）评估草稿，按字段统计正确、待确认和静默错误的数量。

## 快速上手

需要 Python 3.11 或更新版本，以及 [uv](https://docs.astral.sh/uv/)。

```bash
uv tool install git+https://github.com/qiyi71w/MaaVideo2Copilot
mv2c resources update   # 下载资源，并固定到上游的最新版本
mv2c analyze 通关视频.mp4 --out 输出目录 --bv BV号 --part 1   # 生成草稿 输出目录/draft.json、报告 report.html 和证据图
# 在浏览器里打开 report.html 对照证据图，在 draft.json 里逐个处理待确认项，然后定稿
mv2c finalize 输出目录/draft.json --out 作业.json
```

通关视频需要是 16:9 的连续画面，并且拍到对局开场的关卡标题。文件里有多个对局时，`mv2c analyze` 会列出各个对局的视频时间段，用 `--battle 编号` 指定处理哪一个（从 1 开始数）：

```bash
mv2c analyze 通关视频.mp4 --out 输出目录 --battle 2
```

## 退出码

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 其他错误，例如输出位置已有文件、找不到输入文件、资源下载失败 |
| 2 | 命令行用法错误 |
| 3 | 视频不受支持：画幅不是 16:9、没拍到对局开局、有跳剪等，原因见标准输出 |
| 4 | 需要指定对局：文件里有多个对局而没有加 `--battle`，或者 `--battle` 给的编号超出了对局数；标准输出列出各个对局 |
| 5 | 定稿检查不通过，问题列在标准输出 |

出错时的原因都输出到标准输出。

## 文档

- [分析通关视频](docs/analyze.md)：`mv2c analyze` 的参数、输出、识别内容和限制
- [草稿与定稿](docs/draft.md)：草稿格式、待确认项的处理方法，以及定稿时做的检查
- [评估](docs/evaluation.md)：`mv2c evaluate` 的样本清单格式、比较规则和输出
- [安装与更新](docs/install.md)：安装方法，以及资源的获取、缓存和更新
- [开发](docs/development.md)：用 uv 搭环境，用 pytest 运行测试
- [术语表](GLOSSARY.md)：通关视频、对局、作业、草稿、待确认项等用语
- [决策记录](docs/adr/)

## 许可

[AGPL-3.0](LICENSE)
