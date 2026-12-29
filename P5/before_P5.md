# RL

The world doesn’t tell you what you should do; you learn that from experience, trial and error.\
— Richard Sutton

## 强化学习基础概念

### 基本定义

$$\pi_\theta (a_t|s_t)$$
表示：在参数 $\theta$ 确定的策略下，给定时刻 $t$ 的状态 $s_t$，模型选择动作 $a_t$ 的条件概率分布\
语言模型中，将一次完整回答视作一条轨迹，举一个具体的例子：

| 时间步t | 状态 $s_t$ | 动作 $a_t$ |
| --- | --- | --- |
| 1 | 中国的首都是哪里？ | 北京 |
| 2 | 中国的首都是哪里？北京 | 。 |
| 3 | 中国的首都是哪里？北京。 | EOS |

我们在P3中推导了LLM模型的概率公式，现在将整个回答的概率写做强化学习表示的形式：
$$\pi_\theta(y|x) = \prod_{t=1}^{T} \pi_\theta(y_t|x,y_{<t}) = \prod_{t=1}^{T} \pi_\theta(a_t | s_t)$$
这里引入最重要的**期望奖励$R(x, y)$**，模型的期望奖励可以写做：
$$J(\theta) = \sum_y\pi_\theta(y|x)R(x,y)$$
强化学习的目标就是优化$\theta$，达到：
$$\theta^* = \argmax \limits_{\theta} J_x(\theta)$$
下面需要将这种优化方法推广到整个数据集，由于我们希望每个问题有相同的重要程度(假设一共有N条数据)，所以使用平均期望奖励进行估计：
$$J(\theta) = \frac{1}{N}\sum_{i=1}^N \sum_{y \in Y} \pi_\theta(y | x_i)R(x_i, y)$$
可以理解为：先对同一个问题，生成不同问题时的平均表现，之后对不同问题求平均表现\
不同于之前的梯度下降，强化学习要求最大化奖励"梯度上升"
$\theta_{\text{new}} = \theta_{\text{old}} + \eta\nabla_\theta J(\theta)$\
但是怎么计算及"奖励"的梯度($\eta\nabla_\theta J(\theta)$)?
$$\nabla_\theta J(\theta) = \nabla_\theta \left[ \frac1N \sum_{i=1}^{N} \sum_y \pi_\theta(y\mid x_i)R(x_i,y) \right]$$
由于这里计算过于复杂，引入$\log$方便求导：\
由$\nabla_\theta \log f(\theta) = f(\theta)\nabla_\theta \log f(\theta)$，可以得到:
$$\nabla_\theta\pi_\theta(y\mid x) = \pi_\theta(y\mid x) \nabla_\theta\log\pi_\theta(y\mid x)$$
代入$\nabla_\theta J(\theta)$，可以得到：
$$\nabla_\theta J(\theta) = \frac{1}{N} \sum_i \sum_j \pi_\theta(y | x_i) R(x_i, y) \nabla_\theta \log \pi_\theta(y | x_i)$$
这被称作**策略梯度公式**，这个公式的重要之处，不仅将大量连乘拆解成了token求和，而且之前需要对所有可能的回答进行求解，现在可以通过模型采样估计，这也是RL中的model free算法

那么，还有一个重要的问题，这个$R$从哪里得到？\
如果奖励信号出错，模型的优化方向就会出错，即使算法、梯度计算、训练框架都正确，仍然大概率得到一个较差的模型，所以强化学习中Reward Design(奖励设计)是至关重要的\
下面展示常见的奖励获取方式：

| 方法 | 奖励来源 | 适用场景 | 主要局限 |
| --- | --- | --- | --- |
| Rule-based Reward | 人工编写规则 | 数学、格式 | 需要明确的判断标准 |
| Verifiable Reward | 可验证的执行结果 | 代码、数学、工具调用 | 依赖可靠的验证环境 |
| Human Feedback | 人类评价与偏好 | 写作、对话 | 标注成本较高 |
| Reward Model | 专门训练的评分模型 | 大规模通用对话 | 可能存在偏差 |
| LLM-as-a-Judge | 更强的语言模型 | 开放式问答、复杂评价 | 存在误判和偏好偏差 |

我们后面会详细讲解奖励函数的获取

## GRPO

### 实际Batch中怎么做

1. 对问题进行采样:\
比如对整个数据集$ D $采样 B 个问题 $\{x_1, x_2, ..., x_B\}$
2. 对回答采样：\
对一个问题$x_i$，模型生成$G$条回答$\{y_{i1}, y_{i2}, ..., y_{iG}\}$\
定义$t$为回答问题中第几个token，可以将状态写做$s_{ijt} = (x_i, y_{ij,<t})$\
对应奖励$R_{ij} = R(x_i, y_{ij})$\
可以将采样过程写作$$\widehat{\nabla_\theta J} = \frac1{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} R_{ij} \sum_{t=1}^{T_{ij}} \nabla_\theta \log\pi_\theta(y_{ijt}\mid s_{ijt})$$

### 引入 Baseline 和 Advantage

假设我们为每个问题定义一个基准$b(x)$，表示模型在该问题上的平均表现\
定义 Advantage(优势)，有$$A(x, y) = R(x, y) - b(x)$$

- 为什么可以引入这个Advantage？\
$$b(x) \sum\limits_y \pi_\theta(y|x) \nabla_\theta \log \pi_\theta(y | x) = b(x) \sum_y \pi_\theta(y\mid x) \nabla_\theta\log\pi_\theta(y\mid x) = b(x) \nabla_\theta \sum_y\pi_\theta(y\mid x)$$
注意到：所有回答的概率和为1，有$\mathbb E_y \left[ b(x)\nabla_\theta\log\pi_\theta(y\mid x) \right]=0$，也就是说引入$b(x)$不会影响理论期望的梯度

GRPO(分组相对策略优化)计算Advantage时，使用一个问题下多个采样回答的奖励，计算相对优势:\
先计算第i个问题组内平均奖励$\mu_i = \frac{1}{G} \sum\limits_{j=1}^G R_{ij}$ ; 之后计算组内标准差$\sigma_i= \sqrt{ \frac1G \sum_{j=1}^{G} (R_{ij}-\mu_i)^2}$ ; 最后得到优势$A_{ij} = \frac{R_{ij}-\mu_i}{\sigma_i+\epsilon}$\
GRPO(Group Relative Policy Optimization)关注**面对同一道问题时，不同回答之间的相对表现**，这也是"Group Relative"的含义

### Advantage如何更新token概率



## 对比 SFT 与 GRPO

| 对比项 | SFT | GRPO |
| --- | --- | --- |
| 回答来源 | 数据集中的标准回答 | 模型自己采样生成 |
| 监督信号 | 正确 token | 回答获得的相对奖励 |
| 优化目标 | 提高标准回答的概率 | 提高策略的期望奖励 |
| 是否需要完整标准回答 | 通常需要 | 可以只使用评分规则 |
| 错误回答 | 通常不作为正向示范 | 可以提供负向学习信号 |
| 核心数学工具 | 最大似然估计 | 策略梯度 |
| 训练数据 | 通常预先准备 | 可以在线生成 |

假如不进行SFT，直接进行RL，会发生什么？\
很容易想到，假如预训练不完全，模型没有足够的"接龙"能力，RL采样的效率会极低，而且RL的有效探索空间是由底座决定的
