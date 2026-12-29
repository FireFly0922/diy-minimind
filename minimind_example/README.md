# MiniMind-3 Dense 单卡复现指南

[项目首页](../README.md) · [脚本与结果索引](../filetree.md) · [训练配置](runs/) · [评测记录](results/)

在 Linux 终端执行下面的命令，从随机初始化训练 Base，再用 Base 做全参数 SFT。之后可以任选一个强化学习分支，也可以分别运行两者。训练脚本通过文件交接权重、配置和日志，无需 Jupyter 内核。

| 目标 | 起点 | 完成标志 |
| --- | --- | --- |
| 了解训练效果 | [Base 与 SFT 对照](results/sft_comparison.json)、[奖励验收](results/reward_eval/summary.md)、[八题对照](results/dense_stages/comparison.json) | 能区分原始续写、对话模板与权重变化 |
| 训练自己的模型 | 第 1–4 节 | 获得 Base 和 SFT 权重，可在终端对话 |
| 复现单轮 GRPO | 第 5 节准备评分环境，再执行第 6 节 | 获得 GRPO 权重及同题评测 |
| 复现 Agentic RL | 第 5 节准备评分环境，再执行第 7 节 | 获得 Agent 权重并评测历史对话的影响 |

## 1. 创建独立的实验目录

本次使用 Linux x86_64、单张 RTX 5090、Python 3.12、PyTorch 2.11.0+cu128、Transformers 5.26.0 和原生 BF16。评分依赖清单要求 glibc 2.28 或更高版本。请准备可持久保存数据的磁盘。预训练与 SFT 原始语料合计约 22.4 GB，另需分词缓存、奖励模型、训练权重、恢复点和环境空间。

> [!IMPORTANT]
> 仓库中的 [runs/pretrain_dense/](runs/pretrain_dense/) 已包含历史配置和曲线。首次训练会检查目录是否存在，直接在这里启动会触发 `FileExistsError`。下面把脚本复制到空目录，保留原始报告，也让各阶段沿用默认路径。

首次克隆时，在准备存放项目的目录执行。已有仓库可直接进入仓库根目录，跳过这一段。

```sh
git clone --depth 1 https://github.com/FireFly0922/Mini-LM.git
cd Mini-LM
```

从仓库根目录执行一次，并记录输出的提交号。最后复制的 JSON 提供六道固定续写题，[eval_continuations.py](eval_continuations.py) 会读取它。

```sh
git rev-parse HEAD
mkdir ../minimind-run &&
cp minimind_example/*.py minimind_example/requirements-reward-linux-py312.txt ../minimind-run/ &&
mkdir ../minimind-run/results &&
cp minimind_example/results/base_continuations.json ../minimind-run/results/ &&
cd ../minimind-run
```

下文的工作目录均为 **`minimind-run/`**。重新登录时直接进入这个目录并激活环境。已有同名实验时，为新实验另取目录名，避免覆盖正在使用的脚本。后续各代码块请逐步运行，遇到报错先停止，确认当前阶段成功后再继续。

## 2. 配置环境并检查模型

已有 Datawhale 的 `llm_pt_sft_cu128` 环境可跳过安装。首次安装需准备 Git、Conda、Python 和可用的 GPU 驱动。以下命令采用 [Datawhale 的环境安装入口](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/tools/install_environment_profile.py)。环境配置可能随上游更新，请记录实际提交号和包版本。

```sh
(
  set -e
  if [ ! -d ../llm-algo-leetcode ]; then
    git clone --depth 1 https://github.com/datawhalechina/llm-algo-leetcode.git ../llm-algo-leetcode
  fi
  cd ../llm-algo-leetcode
  git rev-parse HEAD
  python tools/install_environment_profile.py --profile PT-SFT-CUDA --env-name llm_pt_sft_cu128
  conda run -n llm_pt_sft_cu128 python tools/environment_preflight.py --profile PT-SFT-CUDA
)
```

预检应显示 `ready: true`。进入 GPU 节点后执行以下检查。此时还没有下载数据，也不会更新模型参数。

```sh
conda activate llm_pt_sft_cu128
nvidia-smi
df -h .
python -m pip check
python - <<'PY'
import sys
import torch, transformers, tokenizers, datasets, huggingface_hub, numpy, tqdm
from assembly_lab import MiniMindForCausalLM

print(sys.version, torch.__version__, torch.version.cuda, transformers.__version__)
assert sys.version_info[:2] == (3, 12), "请核对 Python 版本和评分依赖"
assert torch.cuda.is_available(), "当前进程看不到 CUDA GPU"
assert torch.cuda.is_bf16_supported(including_emulation=False), "需要原生 BF16"
model = MiniMindForCausalLM().to("cuda:0")
assert len(model.model.layers) == 8
assert model.lm_head.weight is model.model.embed_tokens.weight
n = sum(p.numel() for p in model.parameters())
assert n == 63_912_192, n
print("PASS", torch.cuda.get_device_name(0), n)
PY
```

## 3. 从随机初始化开始预训练

[prepare_assets.py](prepare_assets.py) 固定了[官方分词器](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model)、[完整语料](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5)和[奖励模型](https://huggingface.co/internlm/internlm2-1_8b-reward/tree/25f3593492ab4625ce00fce8c5e67802d6e702ca)的版本与文件哈希。正式实验统一使用词表大小为 6,400 的官方分词器。[自训 BPE](train_bpe.py) 是选修练习。

```sh
python -u prepare_assets.py --stage pretrain
python -u pretrain_data.py prepare
python -u train_pretrain.py --plan
```

这里只下载分词器和完整的 `pretrain_t2t.jsonl`。预处理将文档编成最大长度 340 的序列，填充位置的标签设为 `-100`，模型内部完成下一 token 对齐。默认配置下有 8,460,345 条训练文档，单卡每次更新累积 8 个大小为 32 的微批次。每轮向上取整得到 33,049 步，2 轮共 **66,098 步**。[查看原始预算](runs/pretrain_dense/config.json)

核对预算后启动正式训练。等训练结束再执行续写评测。

```sh
python -u train_pretrain.py > pretrain.log 2>&1
```

```sh
python -u eval_continuations.py --stage Base --weights runs/pretrain_dense/out/pretrain_768.pth --output results/base_replay.json
```

对照[本次续写记录](results/base_replay.json)，观察模型能否接续前缀、是否重复，以及能否自然结束。Base 在这里接收普通文本。

## 4. 全参数 SFT 与首次对话

```sh
python -u prepare_assets.py --stage sft
python -u sft_data.py explain
python -u sft_data.py prepare
python -u train_sft.py --plan
```

先读 `explain` 展示的监督边界。用户消息参与上下文计算，助手回答及对应结束标记提供监督。默认最大长度为 768，训练集保留 4,838,181 条对话，每次更新使用 16 × 8 条样本，2 轮共 **75,598 步**。[查看 SFT 配置](runs/SFT/config.json)

```sh
python -u train_sft.py > sft.log 2>&1
```

训练完成后执行。评测同时保留原始续写和套用对话模板的结果，后续奖励验收会读取 `results/sft_eval/sft_comparison.json`。

```sh
python -u eval_sft.py
python -u chat_dense.py --stage sft --ask "为什么天空是蓝色的？"
```

去掉 `--ask` 和问题即可进入交互模式。直接输入自然语言，脚本会构造对话模板。输入 `/exit` 退出。

## 5. 为两个 RL 分支准备奖励模型

P5 和 P6 共享固定的 InternLM2 1.8B 奖励模型及其评分环境。基础环境运行训练，评分子进程单独加载 Transformers 4.41.2。首次安装在工作目录执行一次，沿用[带文件哈希的评分依赖清单](requirements-reward-linux-py312.txt)。

```sh
mkdir p5_reward &&
cp eval_reward.py prepare_assets.py p5_reward/ &&
python -m pip install --only-binary=:all: --no-deps --require-hashes \
  --target p5_reward/_deps -r requirements-reward-linux-py312.txt
```

同时准备两个分支时执行以下命令。只做一个分支时，保留对应的下载命令及 `--reward`，跳过需要两份语料的 `audit_rl_data.py`。同一份奖励模型通过校验后会直接复用。

```sh
python -u prepare_assets.py --stage grpo --reward
python -u prepare_assets.py --stage agent --reward
python -u audit_rl_data.py --output results/rl_data_audit.json
```

检查奖励信号时，使用第 4 节评测生成的文件。

```sh
python -u p5_reward/eval_reward.py --input results/sft_eval/sft_comparison.json
```

打开 `results/reward_eval/summary.md`。先比较正确与错误的算术答案，再看奖励模型分、规则分与总分如何变化。本次[奖励验收](results/reward_eval/summary.md)中，两道算术人工对照都出现了错误答案得分更高的情况。训练奖励和独立任务正确率需要分别报告。

## 6. 单轮 GRPO

```sh
python -u train_grpo.py --loss-type grpo --plan
```

训练器从 `rlaif.jsonl` 筛出 19,496 条有效输入，每步取 2 条，每条采样 6 个回答并计算组内优势。预期 **9,748 步**。确认计划后运行。

```sh
python -u train_grpo.py --loss-type grpo > grpo.log 2>&1
```

等日志出现 `complete` 事件后执行下列命令。第一项复用 SFT 固定题，第二项用上游八题比较自训 Base、SFT 和 GRPO。

```sh
python -u eval_grpo.py
python -u eval_stages.py
python -u chat_dense.py --stage grpo
```

在 `results/grpo_eval/grpo_comparison.json` 中分别检查严格匹配、EOS 和思考段闭合情况。在 `results/dense_stages/comparison.json` 中查看同题输出。[本次 GRPO 对照](results/grpo_comparison.json) · [本次八题对照](results/dense_stages/comparison.json)

## 7. 从 SFT 独立启动 Agentic RL

完成第 5 节后即可开始。保留 `train_grpo.py`，多轮脚本需要导入其中的公共函数。初始化使用 `runs/sft_dense/out/sft_768.pth`，无需 GRPO 权重。

本阶段直接使用[指定版本的 MiniMind](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) 提供的模拟工具、采样和奖励逻辑。首次准备源码时执行以下命令。已有对应版本的 `../minimind/` 可跳过克隆。

```sh
git clone --no-checkout https://github.com/jingyaogong/minimind.git ../minimind &&
git -C ../minimind checkout --detach 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
```

```sh
python -u train_agent.py --plan
```

预检会校验上游五个源文件、SFT 权重和数据。默认读取 39,988 条输入，每步 2 条，每条采样 4 条轨迹，最多交互 3 轮。使用 CISPO 更新，共 **19,994 步**。工具观察会进入后续上下文，策略损失只作用于模型生成的 token。

```sh
python -u train_agent.py > agent.log 2>&1
```

训练完成后保留完整的 `runs/agent_dense/` 和 SFT 权重。独立评测和对话入口都会检查配置、完成记录及权重哈希。

```sh
python -u eval_agent.py --plan
python -u eval_agent.py
python -u chat_agent.py
```

在交互终端输入 `/case 01 none`，再输入 `/case 01 long3`，观察历史上下文如何改变同一题的调用行为。批量评测结果保存在 `results/agent_eval/comparison.json`。先在同一模型内比较有无历史，再在相同历史条件下比较 SFT 和 Agent。

## 8. 查看进度与断点恢复

训练命令把终端输出重定向到工作目录下的日志文件。另开终端进入同一个工作目录查看进度。以下以 SFT 为例。

```sh
tail -n 20 sft.log
tail -n 5 runs/sft_dense/metrics.jsonl
```

| 阶段 | 运行目录 | 最终权重 | 恢复点 |
| --- | --- | --- | --- |
| Base | `runs/pretrain_dense/` | `out/pretrain_768.pth` | `checkpoints/pretrain_768_resume.pth` |
| SFT | `runs/sft_dense/` | `out/sft_768.pth` | `checkpoints/sft_768_resume.pth` |
| GRPO | `runs/grpo_dense/` | `out/grpo_768.pth` | `checkpoints/resume.pth` |
| Agent | `runs/agent_dense/` | `out/agent_768.pth` | `checkpoints/resume.pth` |

- **完成检查**　确认对应目录的 `metrics.jsonl` 末尾有 `complete`，步数与计划一致，最终权重存在。只有 `saved` 或 `paused` 时，仍需检查剩余步数。
- **中断恢复**　先确认原进程退出、恢复点存在，再按原参数追加 `--resume`。例如 `python -u train_sft.py --resume >> sft.log 2>&1`。RL 任务有作业时限时可加 `--stop-after-hours 23.5`，到时会在更新边界保存退出，需要另行续训。
- **缓存与结果**　已完成预处理时可运行 `python -u pretrain_data.py inspect` 或 `python -u sft_data.py inspect`。重复评测请另选输出目录，避免覆盖以前的记录。
- **重画曲线**　安装 Matplotlib 后运行 `python plot_pretrain.py` 和 `python plot_sft.py --run-dir runs/sft_dense`。需保留本次运行的 `config.json` 与 `metrics.jsonl`。

<details>
<summary>GPU 节点无法联网时怎样准备数据？</summary>

在联网机器的实验目录执行 `python -u prepare_assets.py --stage all --reward`，将 `dataset/repro/full/`、`dataset/repro/reward/` 和 `tokenizers/minimind/` 按原相对路径传到训练机。随后执行 `python -u prepare_assets.py --stage all --reward --verify`。这一步只校验数据、分词器和奖励模型，Python 环境及 P6 上游源码还需提前准备。

</details>
