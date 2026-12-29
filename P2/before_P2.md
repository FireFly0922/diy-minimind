# 分词器

How machines acquire language.\
— Inspired by 吴明益《苦雨之地·人如何学会语言》

## 基本原理

分词器的目标：需要将原始文本切分成基本单元，之后按照一些规则合并token，得到token后查表获得tokenID序列

BPE如何进行训练？\
其实是"发现相邻片段如何合并"，开始时，统计相邻一对token哪些出现频率高，频率高的合并进入词表，直至没有符合条件的相邻对时停止\
字节型BPE由"所有单字节值"开始，只要输入能被编码成UTF-8，就能先拆成基础字节再合并。所以，字节型BPE可以覆盖没见过的字，另外，token可能是一个字符、多个字符、一个字符的一部分

"空行、换行"也需要在分词器设计之内：\
有的分词器会进行"预分词"(pre-tokenization)，将文本切成片段让BPE在片段内合并

特殊token表示控制信息：

| 特殊 token | 典型含义 |
| --- | --- |
| BOS | 序列开始 |
| EOS | 序列或文档结束 |
| PAD | 为对齐长度而补的位置 |
| UNK | 无法表示的内容 |

其中，EOS 很重要，模型需要学习到"在合适的位置下一个token是EOS"

### 读取文件

我们需要先加载一个jsonl文件，jsonl文件中每一行都是一个json对象\
我们需要提取的是`text`字段中的正文，而不是将{"text": ...}整段json语句当作训练文本

| API | 用途 |
| --- | --- |
| `json.dump(obj, file)` | 写入 JSON 文件 |
| `json.load(file)` | 从 JSON 文件读取 |
| `piece.hex()` | 将字节片段转成可保存的十六进制字符串 |
| `bytes.fromhex(text)` | 恢复字节片段 |

`raw = text.encode("utf-8")`可以将文字解码成utf-8格式

### 用类保存配置与运行状态

```python
class Shelf:
    items: list[str]  # 类型标注说明这里应该存什么

    def __init__(self, capacity: int = 4):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.items = []

    @property
    def size(self) -> int:
        return len(self.items)

a = Shelf()
b = Shelf(capacity=8)
a.items.append("book")

print(a.capacity, a.size)  # 4 1
print(b.capacity, b.size)  # 8 0
```

## 前置语法与api

我认为BPE分词器最好的学习方式是看实现，并尝试解释每一行内容，这里推荐[卡帕西的实现](https://github.com/karpathy/minbpe)
