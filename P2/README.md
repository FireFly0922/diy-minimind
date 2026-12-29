# P2 · 分词器与真实预训练数据

读懂词表如何影响 token ID，再把完整版 `pretrain_t2t.jsonl` 接到 P1 的语言模型。正式项目固定使用 MiniMind 官方 tokenizer，保留其词表、特殊 token 和 chat template。预训练、SFT、RL rollout 与独立评测共享这套约定。

## 选做练习 · 自训小型 BPE

使用 [BPE.py](BPE.py) 和[自训入口练习](before_train.py)，挑一份自己能读完的短文本，训练一个小词表。若使用 [train_bpe.py](../minimind_example/train_bpe.py) 运行自训，给词表指定独立的输出目录。观察最高频字节对如何变化，比较同一段文本在合并前后的 token 数，并检查 `decode(encode(text))` 的结果。保存或重载词表后，解释为什么自己训练得到的 token ID 与官方 ID 无法互换。[原理笔记](before_P2.md)

## 正式数据管线

- 用 Transformers 的 `AutoTokenizer.from_pretrained` 从[官方 tokenizer 文件目录](../minimind_example/README.md#正式运行资产)加载，记录实际 BOS、EOS、PAD ID，核对词表大小与模型配置。预训练调用 tokenizer 时明确是否自动添加特殊 token。
- 从真实 JSONL 逐行读取 `text`，记录坏行和空文本的处理方式。以文档为单位先划分训练和验证，再分词、截断或切块，避免同一篇文档的切块进入两个集合。为设置的 BOS/EOS 预留位置，并记录丢弃或截断统计。
- 设计能处理完整文件的数据读取方式。约定采样顺序、随机种子、重启时的数据位置，以及 `DataLoader` 如何批量组装样本。记录实际使用的 padding 规则。

| 批字段 | 接口约定 |
| --- | --- |
| `input_ids` | `int64 [B,T]`，都是词表内的非负 ID，padding 位置填官方 PAD ID。 |
| `attention_mask` | `int64 [B,T]`，真实位置为 1，padding 位置为 0。 |
| `labels` | `int64 [B,T]`，真实位置保留原序列 ID，padding 位置为 `-100`。模型内部执行一次 next-token shift。 |

练习交付为 `minimind_example/pretrain_data.py`。用真实语料记录一条样本如何从 `text` 变成批字段，指出 EOS、padding、首个预测目标的位置。保留校验和、样本划分规则及有效 token 统计，供 [P3 预训练](../P3/README.md)复用。[官方语料](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5) · [官方数据处理参考](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/dataset/lm_dataset.py)
