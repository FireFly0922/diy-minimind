# 手写 MiniMind-3 Dense

先照 [before_assembly.py](before_assembly.py) 的 TODO 独立实现，再读 [assembly.py](assembly.py) 对照。两份文件都在本地定义模型各层，只依赖 PyTorch 和 Transformers。Transformer 的组合逻辑、权重和状态由你负责，Transformers 提供配置、预训练模型基类和输出类型。

## 谁创建谁

```text
MiniMindForCausalLM
├── model · MiniMindModel
│   ├── embed_tokens
│   ├── layers · 8 个独立的 TransformerBlock
│   │   ├── CausalSelfAttention · GQA 与 Q/K RMSNorm
│   │   ├── SwiGLU
│   │   └── 两个 Pre-RMSNorm
│   ├── norm · 最后的 RMSNorm
│   └── rope · 所有层共用的 RotaryEmbedding
└── lm_head · 默认与 embed_tokens 共享权重
```

## TODO 顺序

| TODO | 手写模块 | 写完能解释 |
| --- | --- | --- |
| A | `MiniMindConfig` | 从默认配置得到 8 层、768 隐藏宽度、8 个 Q 头、4 个 KV 头、96 头宽、2432 FFN 宽度与 6400 词表。 |
| B | `RMSNorm` | 参数 `weight` 如何沿末维广播；计算为何先转 FP32，返回时为何恢复输入 dtype。 |
| C | `RotaryEmbedding` | 半维配对时哪两维一起旋转；`register_buffer(..., persistent=False)` 如何让表随模型移动设备，以及缓存长度如何决定本轮的位置。 |
| D | `SwiGLU` | 哪条分支经过 SiLU，两条支路为何必须同宽，以及输出为何回到 768。 |
| E | `CausalSelfAttention` | Q 为 `[B,8,T,96]`、K/V 为 `[B,4,T,96]`；何时共享 KV，何时应用 causal 和 padding mask。 |
| F | `TransformerBlock` 与 `build_block` | FFN 如何读取 attention 残差之后的张量；每一层如何拥有独立参数。 |
| G | `MiniMindModel` | `[B,T]` 如何变为 `[B,T,768]`；每层如何取得自己的历史 KV。 |
| H | `MiniMindForCausalLM` | 如何创建词表投影、绑定两个权重、输出 logits 并计算下一 token loss。 |
| I | `generate` | prefill 和 decode 分别输入哪些 token，何时停止；可在接入生成与 rollout 前完成。 |

## 接口与排查

- Attention 内部缓存布局为 `[B,T_key,4,96]`。带历史缓存时，当前 query 的绝对位置从历史长度开始，`attention_mask` 覆盖全部 key。扩头只发生在注意力计算中。拆头时转置得到共享存储的视图，合并时检查 stride 是否要求 `reshape` 复制。
- 输入与 `labels` 都为 `int64 [B,T]`。模型内只对齐一次下一 token，`-100` 不计入 loss。保留整数标签与浮点 logits 的 dtype 区别。解释最后一个位置的 logit 与下一 token 标签是什么关系。
- 默认词表对应官方 tokenizer。`lm_head.weight` 和 `model.embed_tokens.weight` 绑定到同一参数，`post_init()` 在两个模块都注册后调用。区分两处张量值相同与两处共享一个参数。

完成 A–H 后，提交自己的代码和 token 到 logits 的 shape 记录。用 [P2 的真实数据](../../P2/README.md)核对 batch 字段，用后续正式生成记录检查位置与缓存增长。交付前检查 `state_dict` 的层名和投影名能否和目标项目对上。

## 接入最终项目

独立实现完成后，再进入 [minimind_example](../../minimind_example/README.md)。项目按职责拆分为 `RotaryEmbedding.py`（位置编码）、`Tiny_transformer.py`（RMSNorm 与 Block）和 `assembly_lab.py`（配置、注意力、SwiGLU、主干与语言模型）。整合时核对模型名称、权重键、`labels` 和缓存接口，再供正式数据与训练入口调用。
