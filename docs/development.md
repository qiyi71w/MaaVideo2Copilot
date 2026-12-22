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

测试不访问网络，也不依赖游戏数据、模型或真实视频。资源相关的测试在本机启动一个假上游 HTTP 服务（`tests/fake_upstream.py`），里面只放合成的小文件，并通过下面的环境变量把工具指向它。视频输入的测试用合成画面，或者用 OpenCV 现场写出的小视频。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `MV2C_CACHE_DIR` | 系统的用户缓存目录 | 资源缓存的位置 |
| `MV2C_GITHUB_API` | `https://api.github.com` | 把分支解析成提交 SHA 的接口地址 |
| `MV2C_GITHUB_RAW` | `https://raw.githubusercontent.com` | 按提交 SHA 下载文件的地址 |

上游地址必须是 HTTPS；只有本机回环地址（`localhost`、`127.0.0.1` 等）允许用 HTTP，供测试使用。

## 代码检查

用 [ruff](https://docs.astral.sh/ruff/) 检查代码和格式，行宽 120：

```bash
uvx ruff check --line-length 120 .
uvx ruff format --check --line-length 120 .
```

仓库里没有固定 ruff 的版本和规则，新版本的默认规则变了，检查结果也可能变；目前全仓在 ruff 0.17.7 下通过。

## 对照真实上游检查

假上游证明不了真实仓库的路径和文件格式没有变化。改动资源相关代码后，用一个临时缓存目录对照真实上游跑一遍：

```bash
export MV2C_CACHE_DIR="$(mktemp -d)"
uv run mv2c resources update
uv run mv2c resources status
```

然后在 Python 里用 `maavideo2copilot.resources.open_resources()` 逐项取一遍关卡地图、干员数据、技能、模型和协议文档。

第二段加上的识别和编译也用合成的扫描帧、读数序列和事件测试：镜头移动（`test_camera.py`）、点开场上单位和技能就绪、释放（`test_skills.py`）、撤退与离场（`test_retreat.py`）、游戏时钟和费用来源（`test_game_clock.py`）、跳剪的弱依据（`test_jump_cut.py`）、两种难度的目标生命和难度候选的先后（`test_difficulty.py`）、难度各种依据的采用和矛盾（`test_stage_variants.py`）、漏认部署的检查（`test_missed_deploy.py`）、即时与择时（`test_instant_timed.py`）、子弹时间（`test_bullet_time.py`）。这些测试证明规则在合成输入上的行为；阈值仍要按下面的办法在真实视频上核对。

## 用真实视频检查识别

识别部分（画面状态、HUD 读数、信息面板和编队界面的文字、朝向选择 UI、格子投影和检测器）的仓库内测试只覆盖投影公式、黑边裁剪、读数序列的处理、把读到的文字对到合成的干员数据上，以及在合成的朝向选择 UI 画面上判断朝向。视频准入（对局切分、开局检查、跳剪）的测试用合成的准入观测序列；`analyze/admission.py` 开头的跳剪阈值按原型视频上实测的正常画面差异定下，HUD 读数断开的门槛按评估视频上技能特效的误判和原型视频上人为剪辑前后的读数定下，击杀数误读的 1 秒窗口按评估视频上伤害数字误读到读回原值的最长间隔定下（短于 1 秒会漏掉一部分误读），暂停的亮度阈值还没有在带暂停的真实视频上核对过。`analyze/deploy.py` 把相邻读数间隔不超过 0.5 秒、一路变小的费用读数算作同一次骤降，依据是评估视频上一次部署期间扫描读到了递减动画的中间值（20 → 11 → 2）；`analyze/screen.py` 给只有一个字宽的干员名左右补边，依据是评估视频上“芬”不补边会读成“共”。改动识别代码后，用本地的通关视频跑一遍，并打开输出目录里的证据图，核对格子网格是否与地块对齐、所选格子是否与干员位置一致、信息面板上框出的文字和草稿里的干员、几技能是否一致、朝向证据图上标出的方向和画面上的箭头是否一致。改动准入判定后，至少再确认完整的通关视频仍然返回 0，并用从中途开始、两段拼接的剪辑分别确认返回 3、4。剪掉一段的剪辑按依据的强弱检查：有强依据的（画面突变时费用对不上，或者击杀数变少）返回 3；只有弱依据的（画面突变时击杀数一下子多了 2 个以上，费用接得上）返回 0，并在草稿里剪辑的位置生成一个核对型待确认项（`kind` 为 `review`，`pointer` 指向剪辑之后的第一个动作之前）：

```bash
uv run mv2c analyze 通关视频.mp4 --out "$(mktemp -d)/out"
```

视频和截图都不放进仓库。

## 代码布局

- `src/maavideo2copilot/cli.py`：命令行入口 `mv2c`
- `src/maavideo2copilot/observation.py`：部署观测，识别流水线交给草稿编译器的内部数据结构
- `src/maavideo2copilot/resources/`：资源缓存。`upstream.py` 定义两个上游和下载方式，`cache.py` 管理固定版本和缓存目录，`data.py` 提供关卡、干员、技能和模型的查询，`validate.py` 检查下载的文件
- `src/maavideo2copilot/analyze/`：`mv2c analyze` 的识别流水线。`video.py` 裁黑边、检查画幅并缩放到 1280×720，扫描时逐帧计算相邻两帧的整体差异，`screen.py` 判定画面状态并读取费用、击杀数、倍速、关卡标题、信息面板和编队界面的文字，`admission.py` 是视频准入：切分对局、标出暂停、检查开局和跳剪、按 `--battle` 选定对局，`ocr.py`、`detector.py` 封装文字识别和干员检测模型，`identity.py` 把读到的干员名、技能名和等级对到干员数据上，`projection.py` 把格子投影到画面上，`camera.py` 识别对局中途的镜头移动，`direction_ui.py` 找朝向选择 UI，`direction.py` 按菱形箭头和攻击范围高亮判断朝向（阈值都集中在 `DirectionThresholds`：亮白和橙色像素的颜色范围、选定方向和降噪的像素数、范围高亮的判定、把握的上限和候选下限），`deploy.py` 识别部署、格子和朝向，`skills.py` 识别点开场上单位、技能就绪和释放，并用这些后续证据修正部署的读数，`leave.py` 识别撤退和其他离场，`gameclock.py` 重建游戏时钟、找费用来源和后期变速，`jumpcut.py` 判断跳剪的弱依据，`difficulty.py` 按对局里读到的目标生命判断难度，定不下来时给候选排先后，`missed.py` 拿“剩余可放置角色”的减少核对部署，找出漏认的次数和位置，`evidence.py` 画证据图，`pipeline.py` 把这些串起来生成部署观测和草稿，`report.py` 只读草稿，把它写成离线的 HTML 报告
- `src/maavideo2copilot/draft/`：草稿和定稿。`format.py` 定义草稿的 JSON 格式和待确认项的类型，`compiler.py` 把部署观测编译成草稿（含判定待确认项的阈值），`timing.py` 判断即时与择时、写时机条件，`usage.py` 归一技能用法的释放效果（草稿编译和评估共用），`finalize.py` 是 `mv2c finalize`：写回待确认项的选定值、插入补上的动作、整理干员表，检查后写出作业，`protocol.py` 从固定提交的协议文档读出取值范围并检查作业是否符合协议
- `src/maavideo2copilot/evaluate/`：`mv2c evaluate`。`manifest.py` 读样本清单、取人写作业并应用标签更正，`compare.py` 按[比较规则](evaluation.md#比较规则)比较一份草稿和人写作业，`run.py` 逐个样本运行 analyze 并汇总
- `eval/`：五份样本清单，用法见[评估](evaluation.md)：`samples.json` 是回归集，`summon-device.json` 是召唤物和关卡装置的验收样本，`timing-actions.json` 是择时、技能、撤退和子弹时间的验收样本，`calibration.json` 是只用来定阈值的校准集，`mobile.json` 用来确认手机上录制的视频被拒收
- `tests/`：pytest 测试
