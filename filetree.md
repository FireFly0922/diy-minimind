# MiniMind 复现实验文件清单

所有路径相对于实验工作目录 [`minimind_example/`](minimind_example/)。

## 实验入口

| 相对路径 | 用途 |
| --- | --- |
| [`README.md`](minimind_example/README.md) | 实验说明与启动步骤 |
| [`requirements-reward-linux-py312.txt`](minimind_example/requirements-reward-linux-py312.txt) | Linux Python 3.12 奖励模型评分环境的依赖清单 |

## 模型与数据

| 相对路径 | 用途 |
| --- | --- |
| [`assembly_lab.py`](minimind_example/assembly_lab.py) | MiniMind-3 Dense 配置、模型组装与语言模型输出 |
| [`Tiny_transformer.py`](minimind_example/Tiny_transformer.py) | Transformer 解码器块 |
| [`RotaryEmbedding.py`](minimind_example/RotaryEmbedding.py) | 旋转位置编码 |
| [`BPE.py`](minimind_example/BPE.py) | 选修实验的 BPE 算法实现 |
| [`train_bpe.py`](minimind_example/train_bpe.py) | 选修实验的分词器训练入口 |
| [`prepare_assets.py`](minimind_example/prepare_assets.py) | 下载并校验正式分词器、训练数据和奖励模型 |
| [`pretrain_data.py`](minimind_example/pretrain_data.py) | 预训练语料切分、分词与缓存 |
| [`sft_data.py`](minimind_example/sft_data.py) | 对话模板、监督掩码与 SFT 数据缓存 |
| [`audit_rl_data.py`](minimind_example/audit_rl_data.py) | 检查两份 RL 数据的字段、重复输入和交集 |

## 训练与采样

| 相对路径 | 用途 |
| --- | --- |
| [`train_pretrain.py`](minimind_example/train_pretrain.py) | 从随机初始化训练 Base 模型 |
| [`train_sft.py`](minimind_example/train_sft.py) | 基于 Base 模型进行全参数 SFT |
| [`train_grpo.py`](minimind_example/train_grpo.py) | 基于 SFT 模型进行单轮 GRPO 训练 |
| [`rollout.py`](minimind_example/rollout.py) | 对比 SFT 模型直接回答和使用计算器时的轨迹 |
| [`train_agent.py`](minimind_example/train_agent.py) | 基于同一份 SFT 权重进行多轮 Agentic RL 训练 |

## 评测、对话与绘图

| 相对路径 | 用途 |
| --- | --- |
| [`eval_continuations.py`](minimind_example/eval_continuations.py) | 复测 Base 模型的文本续写 |
| [`eval_sft.py`](minimind_example/eval_sft.py) | 对比 Base 与 SFT 的续写及对话结果 |
| [`eval_reward.py`](minimind_example/eval_reward.py) | 奖励模型评分与规则奖励验收 |
| [`eval_grpo.py`](minimind_example/eval_grpo.py) | 对比 SFT 与 GRPO 的固定题回答 |
| [`eval_stages.py`](minimind_example/eval_stages.py) | 使用官方八题对比自训 Dense 模型的三个阶段 |
| [`eval_agent.py`](minimind_example/eval_agent.py) | 对比 SFT 与 Agent 在有无对话历史时的工具调用表现 |
| [`chat_dense.py`](minimind_example/chat_dense.py) | Dense 模型终端对话 |
| [`chat_agent.py`](minimind_example/chat_agent.py) | 带工具调用的 Agent 终端对话 |
| [`plot_pretrain.py`](minimind_example/plot_pretrain.py) | 绘制预训练与验证损失曲线 |
| [`plot_sft.py`](minimind_example/plot_sft.py) | 绘制 SFT 训练与验证损失曲线 |

## 实验配置与插图

| 相对路径 | 用途 |
| --- | --- |
| [`runs/pretrain_dense/config.json`](minimind_example/runs/pretrain_dense/config.json) | 预训练配置 |
| [`runs/pretrain_dense/pretrain_loss.png`](minimind_example/runs/pretrain_dense/pretrain_loss.png) | 预训练与验证损失曲线 |
| [`runs/SFT/config.json`](minimind_example/runs/SFT/config.json) | 全参数 SFT 配置 |
| [`runs/SFT/image.png`](minimind_example/runs/SFT/image.png) | 多轮对话中的上下文与监督区间示意图 |
| [`runs/SFT/sft_loss.png`](minimind_example/runs/SFT/sft_loss.png) | SFT 训练与验证损失曲线 |
| [`runs/GRPO/config.json`](minimind_example/runs/GRPO/config.json) | 单轮 GRPO 配置 |
| [`runs/Agent/config.json`](minimind_example/runs/Agent/config.json) | Agentic RL 配置 |

## 评测记录

| 相对路径 | 用途 |
| --- | --- |
| [`results/base_terminal.png`](minimind_example/results/base_terminal.png) | Base 续写的原始终端截图 |
| [`results/base_continuations.json`](minimind_example/results/base_continuations.json) | Base 续写的人工转录记录 |
| [`results/base_replay.json`](minimind_example/results/base_replay.json) | Base 续写复测记录 |
| [`results/sft_continuations.json`](minimind_example/results/sft_continuations.json) | SFT 模型的原始前缀续写记录 |
| [`results/sft_comparison.json`](minimind_example/results/sft_comparison.json) | Base 与 SFT 的对照评测记录 |
| [`results/rl_data_audit.json`](minimind_example/results/rl_data_audit.json) | RL 数据检查汇总 |
| [`results/reward_eval/reward_eval.json`](minimind_example/results/reward_eval/reward_eval.json) | 奖励分项、评分环境与输入校验信息 |
| [`results/reward_eval/summary.md`](minimind_example/results/reward_eval/summary.md) | 奖励验收的逐题对比 |
| [`results/grpo_comparison.json`](minimind_example/results/grpo_comparison.json) | SFT 与 GRPO 的对照评测记录 |
| [`results/dense_stages/comparison.json`](minimind_example/results/dense_stages/comparison.json) | 八题多阶段评测原始记录 |
