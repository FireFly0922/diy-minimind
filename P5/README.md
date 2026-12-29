# P5 · 单轮 GRPO

在 `minimind_example/train_grpo.py` 实现 Group Relative Policy Optimization（GRPO）。策略从 [P4 的自训 SFT](../P4/README.md)初始化，使用 `rlaif.jsonl` 和固定的 InternLM2 1.8B 奖励模型，明确正式采样与更新预算。

## 阅读与练习

1. **生成与打分。** 用策略和官方 chat template 对同一个 prompt 采样多条 completion（续写），记录生成长度、EOS 和 completion mask。奖励模型接收按其自身接口组织的文本，使用奖励模型自己的 tokenizer。
2. **组内比较。** 对同一 prompt 的奖励构造相对优势，明确同组奖励相同或方差很小时的数值处理。追踪 prompt 索引，避免把不同 prompt 的回答混到同一个组。
3. **概率与参数更新。** 区分用于采样的旧策略、更新中的当前策略和用于 KL 约束的冻结参考策略。说明 token log-prob、比率、裁剪及 KL 如何使用 completion mask，以及哪些前向需要保留梯度。记录能对应到真实样本的概率、奖励与更新日志。

## 数据管线练习 · 从重复输入到同题采样

在 `minimind_example/` 运行 `python -u audit_rl_data.py`。原始文件中出现相同 prompt，与 GRPO 主动为同一题采样多次，有什么区别？给出划分评测集、构造采样组和处理同分组的规则。

把结论写入实验报告，参照[后训练实战讲义](../post_training_practice.md)核对统计口径。

## 大章节验收

交付按正式预算训练得到的权重与 checkpoint，以及一个真实 prompt 的整组回答、奖励、优势和 KL 记录。使用固定的独立单轮评测对照同一份 SFT，检查奖励、任务质量、输出长度和失败样本。

[P6 工具任务](../P6/README.md)从同一份 SFT 权重单独启动。[官方 GRPO 参考](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_grpo.py)
