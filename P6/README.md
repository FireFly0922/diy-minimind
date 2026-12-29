# P6 · Agentic RL

在 `minimind_example/` 实现工具交互模块 `rollout.py` 与训练入口 `train_agent.py`。从 [P4 的同一份自训 SFT](../P4/README.md)单独启动，使用 `agent_rl.jsonl`，沿用分词器与记录清楚版本的奖励模型。

## 阅读与练习

1. **交互协议。** 从真实数据读出 prompt、工具定义及任务字段。约定 assistant 工具调用的解析、参数与返回格式、允许调用的工具、最大轮次及各类终止原因。使用本地可控工具，记录失败调用的观察和处理方式。
2. **多轮 rollout。** 把每次工具观察放回下一轮上下文。保存消息顺序、模型生成 token 与工具输出的边界，以及每条轨迹的停止原因。划出纳入策略更新的模型输出位置，工具观察作为上下文。
3. **轨迹打分与策略更新。** 先写明奖励与任务目标如何对应。区分格式合法、正确调用和最终任务成功，解释轨迹得分怎样用于策略更新。记录同一输入下的采样、奖励、优势和 loss。

## 数据管线练习 · 给成功率选分母

检查 [RL 数据汇总](../minimind_example/results/rl_data_audit.json)。为什么不能用全部 39,988 条记录作为工具任务成功率的分母？分别写出带工具、无工具和有工具却无需调用三类测试的评分规则。

把结论写入实验报告，参照[后训练实战讲义](../post_training_practice.md)核对统计口径。

## 大章节验收

交付正式训练权重、可恢复 checkpoint、至少一条真实的完整轨迹与独立工具评测。对照同一份 SFT，报告任务成功、格式错误、调用失败、提前终止和无效重复。最终汇总两条 RL 分支与各自基线的结果，记录训练版本、预算和评测边界，统一回到[完整训练入口](../minimind_example/README.md)。

[官方 Agentic RL 参考](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_agent.py)
