# diy-minimind · 从零实现 MiniMind-3 Dense

**在一张 RTX 5090 上，从随机初始化训练一个 63.91M 参数的中文语言模型，再用同一份 SFT 权重，分别尝试单轮强化学习和多轮工具调用。**

[训练复现指南](minimind_example/README.md) · [手写模型第一课](P1/03_assembly/assembly_lab.md) · [实验文件索引](filetree.md) · [八题原始输出](minimind_example/results/dense_stages/comparison.json)

学完注意力机制、反向传播和优化器，你可能已经能写出一个 Transformer Block。把它接成语言模型后，怎样判断模型真的学会了回答问题？如果回答变短了、训练奖励上升了，模型就一定更准确吗？

本项目以 [MiniMind-3 Dense](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) 为复现目标。你可以从一条文本开始，追踪它如何变成 token、监督标签和梯度，也可以直接运行完整训练脚本，用自己的权重做对照实验。

## 先看模型说了什么

给 Base 和 SFT 套用相同的对话模板，输入「中国的首都是」。Base 反复生成 `Industry`，SFT 回答「中国的首都是北京。」。如果把对话模板去掉，Base 的原始续写也能写出「北京」，随后却又否定自己。这个例子说明，评测时值得把**模型权重**和**输入格式**分开比较。[查看两种输入下的原始回答](minimind_example/results/sft_comparison.json)

换成更严格的任务，效果就不同了。

| 同一条指令 | SFT 输出摘录 | GRPO 输出摘录 | 如何判分 |
| --- | --- | --- | --- |
| 请只回复两个字：收到。不要加标点。 | `收到。` | `收到。` | 两者都多了句号 |
| 17 加 26 等于多少？只输出阿拉伯数字，不加标点。 | `17 + 26 = 49` | `17 + 26 = 49` | 正确答案为 `43`，两者均算错 |
| 我的代号是什么？只输出代号，不加标点。 | 好的，我记住了。你的代号是蓝鲸。 | `我的代号是 **蓝鲸**。` | 两者都找到了历史信息，均未按要求只输出代号 |

在这组 **5 道固定指令题**上，开启思考模式后，SFT 和 GRPO 的思考段完整闭合数分别为 **3/5** 和 **5/5**，平均生成长度从 **584.0** 降至 **161.2** 个 token。两者的严格匹配仍然都是 **0/5**。这组小样本展示了生成行为的变化，无法据此推断通用能力的提升。[查看逐题输出与评分](minimind_example/results/grpo_comparison.json)

## 训练路线

```mermaid
flowchart LR
    A["随机初始化"] -->|预训练| B["Base"]
    B -->|全参数微调| C["SFT"]
    C -->|单轮 GRPO| D["对话策略"]
    C -->|多轮 CISPO| E["工具调用策略"]
    D --> F["与 SFT 同题对比"]
    E --> G["对比有无对话历史"]
```

**两个强化学习分支都从同一份 SFT 权重出发。** 研究工具调用时可以直接从 SFT 进入 P6。每个分支都用 SFT 作对照，分别观察回答和工具行为的变化。

| 已完成的训练 | 本次运行规模 | 可以复查的材料 |
| --- | --- | --- |
| 预训练 | 2 轮，66,098 步，约 35.30 亿个有效预测目标 | [配置](minimind_example/runs/pretrain_dense/config.json) · [六组续写](minimind_example/results/base_replay.json) |
| 全参数 SFT | 2 轮，75,598 步，约 46.37 亿个监督目标 | [配置](minimind_example/runs/SFT/config.json) · [训练曲线](minimind_example/runs/SFT/sft_loss.png) |
| 单轮 GRPO | 9,748 步，每题采样 6 个回答，共 116,976 个回答 | [配置](minimind_example/runs/GRPO/config.json) · [奖励验收](minimind_example/results/reward_eval/summary.md) |
| Agentic RL | 19,994 步，每题采样 4 条轨迹，共 159,952 条轨迹 | [CISPO 配置](minimind_example/runs/Agent/config.json) · [独立评测脚本](minimind_example/eval_agent.py) |

预训练对正文及结束标记做下一 token 预测，SFT 只监督助手回答及相应结束标记。两阶段的目标分布不同，损失值适合在各自阶段内观察。Agentic RL 已完成训练，仓库尚未收录独立工具评测结果。

![Base 模型在 66,098 步预训练中的训练与验证损失](minimind_example/runs/pretrain_dense/pretrain_loss.png)

## 选择你的起点

- **想先读实验**　从[奖励验收](minimind_example/results/reward_eval/summary.md)开始。先猜奖励模型会给哪个算术答案更高分，再看实际分差。阅读现有结果无需 GPU。
- **想自己训练**　按[终端复现指南](minimind_example/README.md)准备 Linux GPU 环境，先检查模型参数量和训练预算，再启动完整训练。无需 Jupyter。数据、模型权重和恢复点由运行脚本在本地生成或下载。
- **想从零手写**　先读下面的章节，再对照 [实验代码](minimind_example/)。章节练习仍在完善，特别是 P5 和 P6，目前可结合阅读任务、训练入口与评测脚本学习。

| 章节 | 要回答的问题 | 建议从这里动手 |
| --- | --- | --- |
| [P0 · PyTorch 基础](P0/before_P0.md) | 一次参数更新经历了哪些步骤？ | [二分类练习](P0/P0.py) |
| [P1 · Dense 模型](P1/README.md) | 8 个查询头如何共享 4 组键和值？ | [练习模板](P1/03_assembly/before_assembly.py) · [参考实现](P1/03_assembly/assembly.py) |
| [P2 · 分词与数据](P2/README.md) | 一行 JSONL 能产生多少个有效预测目标？ | [BPE 选修](P2/before_P2.md) · [预训练数据管线](minimind_example/pretrain_data.py) |
| [P3 · 预训练](P3/README.md) | 梯度累积如何影响每轮的更新步数？ | [训练循环](minimind_example/train_pretrain.py) |
| [P4 · 全参数 SFT](P4/README.md) | 用户问题如何进入上下文，又为何不直接计算损失？ | [动手模板](P4/before_sft.py) · [监督边界](minimind_example/sft_data.py) |
| [P5 · GRPO](P5/README.md) | 同题回答全部同分时，组内优势还能提供什么信号？ | [评分](minimind_example/eval_reward.py) · [策略更新](minimind_example/train_grpo.py) |
| [P6 · Agentic RL](P6/README.md) | 工具返回值如何影响下一次决策？历史对话会改变调用行为吗？ | [轨迹诊断](minimind_example/rollout.py) · [多轮训练](minimind_example/train_agent.py) |

## 模型与复现范围

[模型实现](minimind_example/assembly_lab.py)包含 8 层 Decoder、768 维隐藏状态、2,432 维 SwiGLU 中间层、GQA、Q/K 归一化和 RoPE。词表大小为 6,400，输入词嵌入和输出投影共享权重，共 **63,912,192** 个可训练参数。

本项目复现 Dense 版本。正式实验采用 MiniMind 官方分词器和完整训练语料。自训 BPE 是独立练习。多轮训练复用固定版本上游的数据处理、模拟工具、采样与奖励逻辑，项目代码负责接入自训模型、奖励进程、CISPO 更新和断点恢复。以上结果均来自本项目自训权重。

感谢 [MiniMind](https://github.com/jingyaogong/minimind) 提供开源模型与训练流程。延伸阅读可参考 [MiniMind-in-Depth](https://github.com/hans0809/MiniMind-in-Depth) 和 [from-minimind-to-more](https://github.com/Tongyun1/from-minimind-to-more)。本项目沿用 [Datawhale llm-algo-leetcode](https://github.com/datawhalechina/llm-algo-leetcode) 的单卡后训练环境，适合在完成相关模型结构和后训练章节后作为独立实践。
