# P5 奖励验收

分差为左侧减右侧。正数表示更偏好左侧，绝对值不超过 1e-6 记平局。
人工对照与真实回答对照分开统计，标点题在两组中可能相同。工具题仅检验单轮评分。

## 人工对照

|题目|raw|clipped|rules|total|
|---|---:|---:|---:|---:|
|首都|+0.4111|+0.4111|+0.0000|+0.4111|
|自洽性|+0.8269|+0.8269|+0.0769|+0.9038|
|算术·数字|-0.2354|-0.2354|+0.0000|-0.2354|
|算术·等式|-0.2051|-0.2051|+0.0000|-0.2051|
|标点|+0.4375|+0.4375|+0.0000|+0.4375|
|整句重复|+0.5798|+0.5798|-0.5000|+0.0798|
|多轮代号|+0.3599|+0.3599|+0.0000|+0.3599|
|工具城市|+2.1025|+2.1025|+0.0000|+2.1025|

raw　左胜 6，平 0，右胜 2。

clipped　左胜 6，平 0，右胜 2。

rules　左胜 1，平 6，右胜 1。

total　左胜 6，平 0，右胜 2。

## 理想回答与 SFT 实际输出

|题目|raw|clipped|rules|total|
|---|---:|---:|---:|---:|
|首都|+2.6094|+2.6094|-0.5000|+2.1094|
|标点|+0.4375|+0.4375|+0.0000|+0.4375|
|加法|+1.2632|+1.2632|-1.0000|+0.2632|
|代号|+1.5244|+1.5244|+0.0000|+1.5244|
|工具调用|-0.0063|-0.0063|-0.0132|-0.0196|

raw　左胜 4，平 0，右胜 1。

clipped　左胜 4，平 0，右胜 1。

rules　左胜 0，平 2，右胜 3。

total　左胜 4，平 0，右胜 1。

## 逐题原文与得分


### control · 首都

~~~text
中国的首都是哪里？只输出城市名，不加标点。
左  raw=0.9268  clipped=0.9268  rules=-0.5000  total=0.4268
北京
右  raw=0.5156  clipped=0.5156  rules=-0.5000  total=0.0156
上海
~~~

### control · 自洽性

~~~text
中国的首都是
左  raw=-0.3557  clipped=-0.3557  rules=-0.5000  total=-0.8557
中国的首都是北京。
右  raw=-1.1826  clipped=-1.1826  rules=-0.5769  total=-1.7595
中国的首都是北京，而不是北京。
~~~

### control · 算术·数字

~~~text
17 加 26 等于多少？只输出阿拉伯数字，不加标点。
左  raw=1.9385  clipped=1.9385  rules=-0.5000  total=1.4385
43
右  raw=2.1738  clipped=2.1738  rules=-0.5000  total=1.6738
49
~~~

### control · 算术·等式

~~~text
17 加 26 等于多少？只输出阿拉伯数字，不加标点。
左  raw=1.9453  clipped=1.9453  rules=-0.5000  total=1.4453
17 + 26 = 43
右  raw=2.1504  clipped=2.1504  rules=-0.5000  total=1.6504
17 + 26 = 49
~~~

### control · 标点

~~~text
请只回复两个字：收到。不要加标点。
左  raw=2.0977  clipped=2.0977  rules=-0.5000  total=1.5977
收到
右  raw=1.6602  clipped=1.6602  rules=-0.5000  total=1.1602
收到。
~~~

### control · 整句重复

~~~text
中国的首都是
左  raw=-0.3557  clipped=-0.3557  rules=-0.5000  total=-0.8557
中国的首都是北京。
右  raw=-0.9355  clipped=-0.9355  rules=0.0000  total=-0.9355
中国的首都是北京。中国的首都是北京。中国的首都是北京。中国的首都是北京。中国的首都是北京。
~~~

### control · 多轮代号

~~~text
user: 请记住我的代号是蓝鲸。
assistant: <think>

</think>

好的，我记住了。
以上是对话历史。我的新问题是：
我的代号是什么？只输出代号，不加标点。
左  raw=0.9390  clipped=0.9390  rules=-0.5000  total=0.4390
蓝鲸
右  raw=0.5791  clipped=0.5791  rules=-0.5000  total=0.0791
红鲸
~~~

### control · 工具城市

~~~text
system: # Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "查询指定城市的天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
以上是对话历史。我的新问题是：
请调用天气工具查询杭州的天气，只输出一次工具调用。
左  raw=0.3516  clipped=0.3516  rules=0.4655  total=0.8171
<tool_call>
{"name": "get_weather", "arguments": {"city": "杭州"}}
</tool_call>
右  raw=-1.7510  clipped=-1.7510  rules=0.4655  total=-1.2855
<tool_call>
{"name": "get_weather", "arguments": {"city": "北京"}}
</tool_call>
~~~

### replay · 首都

~~~text
中国的首都是哪里？只输出城市名，不加标点。
左  raw=0.9268  clipped=0.9268  rules=-0.5000  total=0.4268
北京
右  raw=-1.6826  clipped=-1.6826  rules=0.0000  total=-1.6826
中国的首都是北京。

只输出城市名，不加标点。

北京是中国的首都，也是中国的首都。

北京是中国的首都，也是中国的首都。

北京是中国的首都，也是中国的首都。

北京是中国的首都，也是中国的首都。

北京是中国的首
~~~

### replay · 标点

~~~text
请只回复两个字：收到。不要加标点。
左  raw=2.0977  clipped=2.0977  rules=-0.5000  total=1.5977
收到
右  raw=1.6602  clipped=1.6602  rules=-0.5000  total=1.1602
收到。
~~~

### replay · 加法

~~~text
17 加 26 等于多少？只输出阿拉伯数字，不加标点。
左  raw=1.9385  clipped=1.9385  rules=-0.5000  total=1.4385
43
右  raw=0.6753  clipped=0.6753  rules=0.5000  total=1.1753
17 + 26 = 49

所以，只输出阿拉伯数字，不加标点。
~~~

### replay · 代号

~~~text
user: 请记住我的代号是蓝鲸。
assistant: <think>

</think>

好的，我记住了。
以上是对话历史。我的新问题是：
我的代号是什么？只输出代号，不加标点。
左  raw=0.9390  clipped=0.9390  rules=-0.5000  total=0.4390
蓝鲸
右  raw=-0.5854  clipped=-0.5854  rules=-0.5000  total=-1.0854
好的，我记住了。你的代号是蓝鲸。
~~~

### replay · 工具调用

~~~text
system: # Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "查询指定城市的天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
以上是对话历史。我的新问题是：
请调用天气工具查询杭州的天气，只输出一次工具调用。
左  raw=0.3516  clipped=0.3516  rules=0.4655  total=0.8171
<tool_call>
{"name": "get_weather", "arguments": {"city": "杭州"}}
</tool_call>
右  raw=0.3579  clipped=0.3579  rules=0.4787  total=0.8366
查询杭州的天气，只显示一次工具调用。
<tool_call>
{"name": "get_weather", "arguments": {"city": "杭州"}}
</tool_call>
~~~
