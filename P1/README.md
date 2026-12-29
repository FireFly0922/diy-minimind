# P1 · 手写 MiniMind-3 Dense

从零逐个手写 MiniMind-3 Dense 的模块。先读[拼装指南](03_assembly/assembly_lab.md)，在 [before_assembly.py](03_assembly/before_assembly.py) 实现配置、RMSNorm、RoPE、注意力、SwiGLU、Decoder Block 和语言模型，最后用 [assembly.py](03_assembly/assembly.py) 对照。完成独立实现后再接入正式训练项目。

## 阅读

正式规格为 8 层、隐藏宽度 768、词表 6400、SwiGLU 中间宽度 2432。模型输出的词表维度与官方 tokenizer 对应，输入 embedding 与输出投影共享权重。

| 环节 | 要追踪的张量或行为 |
| --- | --- |
| Embedding 与层堆叠 | 整数 token ID 为 `[B,T]`，每层残差流为 `[B,T,768]`，各层有独立参数。 |
| Grouped-query attention（GQA） | 8 个 Q 头、4 个 KV 头、头宽 96。转成注意力布局后 Q 为 `[B,8,T,96]`，K/V 为 `[B,4,T,96]`。相邻两个 Q 头共享一组 K/V。 |
| RoPE 与 KV cache | 对 Q/K 使用前后半维配对的旋转，基频参数为 1000000。缓存保留 4 个 KV 头，增量生成时从已有位置接着旋转。 |
| Transformer block | 两个 Pre-RMSNorm 残差子层分别负责 token 之间的信息交换和逐 token 的 SwiGLU 变换。 |
| LM head 与 loss | logits 为 `[B,T,6400]`。`labels` 和输入同长，模型内部对齐下一 token；`-100` 表示忽略的标签。 |

按[拼装指南](03_assembly/assembly_lab.md)核对各模块职责。有布局疑问时回看 [原 Transformer 笔记](before_P1.md)和 [MHA 示例](01_components/MHA.py)。

## 章节练习与验收

1. 写出 GQA 的投影、头布局和掩码接口。解释当键序列含缓存和 padding 时，每个 query 能读哪些 key，沿哪个维度计算注意力。说明 `transpose` 后的 stride 和合并头时是否需要复制。
2. 手写 RMSNorm、RoPE、Decoder Block 和 LM head，再串联整套模型。说明残差维度、模块参数是否独立、embedding 权重是否共享。沿一个真实 batch 追踪前向和 loss，指出最后一个 logit 没有下一 token 标签的原因。
3. 实现逐层 KV cache。生成循环可以在接入生成前补齐。追踪真实提示词的 prefill 与一次增量 decode，记录位置偏移、缓存增长和预测位置。评估时可用相同提示和前缀比较有无缓存时的下一 token logits。

交付独立的模型实现和一份 shape/数据流说明。通过审阅后按[最终工程的模块划分](03_assembly/assembly_lab.md#接入最终项目)整合。当前章先完成代码审阅，训练梯度与缓存行为可随真实批次和后续正式评测回查。下一章[准备真实训练数据](../P2/README.md)。
