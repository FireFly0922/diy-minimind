# P3 · 从随机初始化训练 Base

在 `minimind_example/train_pretrain.py` 独立实现单卡预训练入口，用 [P1 的 MiniMind-3 Dense](../P1/README.md)与 [P2 的真实数据管线](../P2/README.md)消费完整的 `pretrain_t2t.jsonl`。运行前确定训练 token 预算、有效 batch、序列长度和验证间隔。

## 阅读与练习

1. **模型与梯度。** 用官方 tokenizer 对应的配置随机初始化 Dense 模型，将真实 batch 搬到 GPU。明确 `model.train()`、`backward()`、梯度裁剪、`optimizer.step()` 与清梯度的职责。使用 AdamW 时记录超参数与调度方式。启用 BF16 时记录运行精度与优化器状态精度。
2. **累积与计数。** 约定 micro-batch 和 optimizer step，记录模型实际消费的非 padding token 和参与 loss 的有效目标数。micro-batch 有效目标数不同时，解释如何按有效目标数合并 loss 或梯度。说明末尾不足一个累积窗口时的处理。
3. **验证与导出。** 在隔离的验证集上执行无梯度评估，按有效标签汇总 loss。保存供 SFT 加载的 Base 权重与可恢复 checkpoint。checkpoint 记录模型、优化器、调度器、全局步数、随机状态与数据进度，并约定希望恢复时保持一致的行为。

## 大章节验收

交付正式训练命令与配置、数据版本、完整预算内的日志、验证曲线、吞吐与显存记录、可恢复 checkpoint 和最终 Base。记录一次恢复后的数据位置与学习率，以及固定提示下的 Base 生成供后续比较。正式训练的第一段日志可用于调整预算或定位故障，训练结果以完整预算和保留集记录为准。

下一章用该 Base 做 [SFT](../P4/README.md)。[官方预训练参考](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_pretrain.py)
