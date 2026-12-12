# MaaVideo2Copilot

把明日方舟的通关视频转换为 [MAA](https://github.com/MaaAssistantArknights/MaaAssistantArknights) 自动战斗作业的离线命令行工具，命令名 `mv2c`。

**非 MAA 官方项目。**

## 状态

里程碑 1 开发中。目标是从一个本地通关视频生成部署类作业的草稿，人工处理完草稿里的待确认项后，定稿为可以导入 MAA 的作业。

目前可用的命令：

- `mv2c resources`：获取并缓存关卡地图、干员数据和识别模型，版本固定，可以手动更新。
- `mv2c finalize`：检查处理完待确认项的草稿，通过后写出作业。从视频生成草稿的命令还在开发中。

## 快速上手

需要 Python 3.11 或更新版本，以及 [uv](https://docs.astral.sh/uv/)。

```bash
uv tool install git+https://github.com/qiyi71w/MaaVideo2Copilot
mv2c resources update   # 下载资源，并固定到上游的最新版本
mv2c resources status   # 查看固定的版本和缓存状态
```

## 文档

- [草稿与定稿](docs/draft.md)：草稿格式、待确认项的处理方法，以及定稿时做的检查
- [安装与更新](docs/install.md)：安装方法，以及资源的获取、缓存和更新
- [开发](docs/development.md)：用 uv 搭环境，用 pytest 运行测试
- [术语表](GLOSSARY.md)：通关视频、对局、作业、草稿、待确认项等用语
- [决策记录](docs/adr/)

## 许可

[AGPL-3.0](LICENSE)
