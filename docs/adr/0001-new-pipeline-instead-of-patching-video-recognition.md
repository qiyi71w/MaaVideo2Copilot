# 新写识别流水线，不在 MAA 的 VideoRecognition 上修补

MAA 内有一个实验性的“录像 → 作业”实现（`CombatRecordRecognitionTask`，任务名 `VideoRecognition`），GUI 入口已经撤下，近期只有重构提交。它的切段方式、作业条件的生成和缩放处理都需要从根本上改，而且没有人在维护。因此本项目新写流水线：感知模型和关卡数据沿用 MAA，MAA 本体只用来执行生成的作业。

## Considered Options

- 在 VideoRecognition 上修补：切段、条件、缩放几个环节都要重做，改动量接近重写，还要由上游接受一个入口已撤下的实验功能。
- 从零开始：自己训练全部模型、自建关卡数据，重复 MAA 里已经可用的部分。
