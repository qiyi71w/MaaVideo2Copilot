# 开发

## 环境

依赖用 [uv](https://docs.astral.sh/uv/) 管理。在仓库根目录：

```bash
uv sync                      # 按 uv.lock 建立 .venv，包含开发依赖
uv run mv2c --help           # 从源码运行命令行
```

增减依赖用 `uv add <包>`（开发依赖加 `--dev`），并提交更新后的 `uv.lock`。

## 测试

测试用 pytest：

```bash
uv run pytest                          # 全部测试
uv run pytest tests/test_resources.py  # 单个文件
uv run pytest -k unreachable           # 按名字筛选
```

测试不访问网络，也不依赖游戏数据、模型或视频。资源相关的测试在本机启动一个假上游 HTTP 服务（`tests/fake_upstream.py`），里面只放合成的小文件，并通过下面的环境变量把工具指向它。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `MV2C_CACHE_DIR` | 系统的用户缓存目录 | 资源缓存的位置 |
| `MV2C_GITHUB_API` | `https://api.github.com` | 把分支解析成提交 SHA 的接口地址 |
| `MV2C_GITHUB_RAW` | `https://raw.githubusercontent.com` | 按提交 SHA 下载文件的地址 |

上游地址必须是 HTTPS；只有本机回环地址（`localhost`、`127.0.0.1` 等）允许用 HTTP，供测试使用。

## 对照真实上游检查

假上游证明不了真实仓库的路径和文件格式没有变化。改动资源相关代码后，用一个临时缓存目录对照真实上游跑一遍：

```bash
export MV2C_CACHE_DIR="$(mktemp -d)"
uv run mv2c resources update
uv run mv2c resources status
```

然后在 Python 里用 `maavideo2copilot.resources.open_resources()` 逐项取一遍关卡地图、干员数据、技能、模型和协议文档。

## 代码布局

- `src/maavideo2copilot/cli.py`：命令行入口 `mv2c`
- `src/maavideo2copilot/resources/`：资源缓存。`upstream.py` 定义两个上游和下载方式，`cache.py` 管理固定版本和缓存目录，`data.py` 提供关卡、干员、技能和模型的查询，`validate.py` 检查下载的文件
- `tests/`：pytest 测试
