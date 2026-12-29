# 全参数 SFT

Almost all knowledge in large language models is learned during pretraining, and only limited instruction tuning data is necessary to teach models to produce high quality output.\
— Zhou et al., LIMA: Less Is More for Alignment (NeurIPS 2023)

## 从概率论推导 SFT

我们在预训练阶段推导了$$L_{\text{PT}} = -\sum_{t=1}^{T-1} \log P_\theta(x_{t+1} \mid x_{\le t})$$
在SFT阶段，数学上完全一致：
$$\mathcal{L}_{\text{SFT}} = -\sum_{t=1}^{m} \log P_\theta(y_t \mid x_{1:k}, y_{<t})$$
但是SFT只处理Assistant的答案\
可以理解为预训练阶段对一条数据进行多步的训练，目标是预测下一个token\
而SFT阶段，目标为**由Assistant得到的答案**最小化KL散度，计算梯度并更新模型参数

在SFT中，每个正确token都试图将模型预测的概率分布“掰”向正确答案，但是很少有一次只输出一个token的情况，每个“正确-预测”的token对，都希望对模型的梯度产生影响\
比如$D_1=D_{\mathrm{KL}}(Q_1\|P_{\theta,1})\ ; D_2=D_{\mathrm{KL}}(Q_2\|P_{\theta,2})$，我们希望模型在所有监督位置上尽可能接近正确分布$L_{SFT} = \frac{1}{M} \sum\limits^M_{t=1} D_{KL}(Q_t||P_{\theta, t})$(M为有效监督的token数)

## 一条数据如何变成SFT的监督信号

这里展示一条真实的数据，我们可以看看数据是如何被处理的

```json
{
    "conversations": [
        {
            "role": "user",
            "content": "一辆公共汽车上原来有25位乘客，到人民公园后，下去9人，又上了17人，现在公共汽车上有多少位乘客？"
        },
        {
            "role": "assistant",
            "content": "公共汽车原来有25位乘客。到人民公园后，下去9人，剩下 \\(25 - 9 = 16\\) 人。然后又上了17人，所以现在有 \\(16 + 17 = 33\\) 人。\n\n答案：33位乘客。",
            "reasoning_content": "我们一步一步来思考这个问题：\n\n原来有25位乘客。\n到人民公园后，下去9人，所以剩下 25 - 9 = 16人。\n然后又上了17人，所以现在有 16 + 17 = 33人。\n\n因此，现在公共汽车上有33位乘客。"
        }
    ]
}
```

在被真正送入模型前，该数据还需要被对话模板(Chat Template)处理，模板负责让模型分清问题、答案等信息，给样本增加标记位

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "tokenizers/minimind"
)

messages = data["conversations"]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)

print(text)
```

经过模板处理，这条样本变成了

```text
<|im_start|>user
一辆公共汽车上原来有25位乘客，到人民公园后，下去9人，又上了17人，现在公共汽车上有多少位乘客？<|im_end|>
<|im_start|>assistant
<think>
我们一步一步来思考这个问题：

原来有25位乘客。
到人民公园后，下去9人，所以剩下 25 - 9 = 16人。
然后又上了17人，所以现在有 16 + 17 = 33人。

因此，现在公共汽车上有33位乘客。
</think>

公共汽车原来有25位乘客。到人民公园后，下去9人，剩下 \(25 - 9 = 16\) 人。然后又上了17人，所以现在有 \(16 + 17 = 33\) 人。

答案：33位乘客。<|im_end|>
```

下面还需要将文字tokenizer为数字

```python
# 推理时已经提供的前缀
prefix = tokenizer.apply_chat_template(
    messages[:1],
    tokenize=False,
    add_generation_prompt=True,
    open_thinking=True
)

# 完整训练文本
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)

assert text.startswith(prefix)

# 剩余部分为回答及结尾
response = text[len(prefix):]

prefix_ids = tokenizer.encode(
    prefix,
    add_special_tokens=False
)

response_ids = tokenizer.encode(
    response,
    add_special_tokens=False
)

input_ids = prefix_ids + response_ids

print(len(prefix_ids))
print(len(response_ids))
print(len(input_ids))
```

### Loss Mask与Labels

已经明确了哪些token需要被监督，这时使用mask，让用户和Assistant前缀对应Loss Mask = 0，需要生成的Assistant内容对应1

```python
import torch

MAX_LENGTH = 768
IGNORE = -100

# 初始化输入，右侧使用 PAD 填充
x = torch.zeros(MAX_LENGTH, dtype=torch.long)

x[:191] = torch.tensor(input_ids)

# 构造监督掩码
loss_mask = torch.zeros(
    MAX_LENGTH,
    dtype=torch.bool
)

loss_mask[52:190] = True

# 构造标签
labels = x.clone()

labels[~loss_mask] = IGNORE

print(x.shape)
print(labels.shape)
print(loss_mask.sum())
```

## SFT简洁版示例

```python
import torch

# 1. 加载已有模型
model = load_base_model()

# 2. 所有模型参数参与训练
model.requires_grad_(True)
model.train()

# 3. 初始化优化器
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-5
)

# 4. 开始监督微调
for batch in dataloader:

    input_ids = batch["input_ids"]
    labels = batch["labels"]

    optimizer.zero_grad()

    # 前向传播
    outputs = model(
        input_ids=input_ids,
        labels=labels
    )

    loss = outputs.loss

    # 反向传播
    loss.backward()

    # 更新模型参数
    optimizer.step()
```

## 一些有趣的问题

### 什么时候判定可以进入下一阶段RL?

以我实际训练结果为例：![alt text](image.png)

- 验证损失是否收敛:$\mathcal L_{\mathrm{val}} = -\frac1{M_{\mathrm{val}}} \sum_t\log P_\theta(y_t\mid x,y_{<t})$ 曲线趋于平稳
- 模型是否具备基本能力：\
需要对模型能力进行评测：通过实际测试观察基本问答/指令遵循的正确率、多轮对话中上下文的记忆、回答完整的EOS率……\
测试实现在`.\minimind_example\eval_sft.py`
- 模型是否具备有效探索能力：由于后续RL过程会放大相对优势，如果SFT已有对某个问题偶尔正确，将是一个好的开始
