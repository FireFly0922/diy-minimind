# P4 · 基于自训 Base 做全参数 SFT

在 `minimind_example/train_sft.py` 实现 supervised fine-tuning（SFT）。从 [P3 的自训 Base](../P3/README.md)加载模型，在完整版 `sft_t2t.jsonl` 上按官方 chat template 处理对话，沿用同一分词器。

## 阅读与练习

1. **模板与角色。** 阅读真实 `conversations`，追踪 `system`、`user`、`assistant` 和工具相关字段。区分训练时已有的 assistant 回复与生成时需要的 assistant 起始提示。检查训练和推理采用一致的模板约定。
2. **Assistant-only loss。** 保留上下文在 `input_ids` 中，按照角色边界标记哪些 assistant token 直接参与监督。解释 assistant 正文、工具调用和回复末尾 EOS 的策略。将 prompt、工具返回、padding 等未监督位置标为 `-100`，右移关系沿用 P1 模型接口。
3. **截断与 checkpoint。** 检查截断后是否还存在可监督目标、工具消息结构是否完整。复用 P3 的优化和 checkpoint 逻辑，记录 Base 权重来源，导出 P5 和 P6 共同使用的同一份 SFT 权重。

## 数据管线练习 · 截断改变了什么

先用 `python -u sft_data.py explain` 标出一轮回答的第一个预测目标。再读训练集元数据，说明为什么 `truncated_targets` 不能代表整条丢弃的工具对话。为“延长序列能否改善工具使用”写出一个可测的假设。

把结论写入实验报告，参照[后训练实战讲义](../post_training_practice.md)核对统计口径。

## 大章节验收

提交完整 SFT 训练记录、保留集记录、权重和一条真实多轮对话的角色与标签对照。用提前固定的独立题集、模板和解码参数比较 Base 与 SFT，记录指令遵循、多轮上下文和失败案例。

随后分别进入 [P5 · GRPO](../P5/README.md)与 [P6 · Agentic RL](../P6/README.md)。[官方 SFT 参考](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_full_sft.py)
