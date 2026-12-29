"""P4 · 从一行对话到一份 SFT 权重（单卡全参数，整套手写模板）。

和 before_P4.md 配套。把下方 TODO 处的 raise 替换成自己的实现，保留现有调用关系。
可以整份写完再验收。答案对照 minimind_example/ 中同名函数，练习不导入其 SFT 答案。
直接复用 P1 的模型和损失、P3 的分词器加载、数据划分、预算、学习率与断点工具。

在装好项目依赖的 minimind_example/ 目录执行。第一条只读归档，无需原始数据或 GPU。
    python -u ../P4/before_sft.py budget
填完后，准备官方分词器、完整 SFT JSONL 和自训 Base。按需运行以下命令。
    python -u ../P4/before_sft.py explain
    python -u ../P4/before_sft.py prepare
    python -u ../P4/before_sft.py inspect
    python -u ../P4/before_sft.py train --plan
    python -u ../P4/before_sft.py train
中断后才使用 train --resume，保持原参数。正式训练和生成仅在 Linux GPU 节点进行。
    python -u eval_sft.py --sft-dir runs/p4_sft --output-dir results/p4_sft_eval
    python -u plot_sft.py --run-dir runs/p4_sft --output runs/p4_sft/sft_loss.png

默认写入 dataset/repro/processed/p4_sft 和 runs/p4_sft，和参考实验分开。
已有正式缓存时，可跳过 prepare，在 inspect、train 追加 --cache dataset/repro/processed/sft。
复用旧缓存只能验证读取和训练，不能证明自己的预处理正确。续训也要传相同的 --cache。
若分词器不在默认位置，在 explain、prepare、train 和 eval_sft.py 中指定相同的 --tokenizer-dir。
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import signal
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

# 允许从仓库 P4/ 启动，也可将本文件与基础模块放在同一实验目录。
HERE = Path(__file__).resolve().parent
MODULES = HERE if (HERE / "pretrain_data.py").is_file() else HERE.parent / "minimind_example"
sys.path.insert(0, str(MODULES))
from pretrain_data import BOS, EOS, IGNORE, PAD, TOKENIZER, VOCAB, is_validation, load_tokenizer
from train_pretrain import EpochOrder, checkpoint, learning_rate, log, plan, restore, save_atomic

# ── 1. JSONL → 训练文本 → token 与监督区间。答案见 sft_data.py ───────────

DATA = Path("dataset/repro/full/sft_t2t.jsonl")
CACHE = Path("dataset/repro/processed/p4_sft")
BASE_TOKENIZER = "71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668"
LENGTH = 768
# 对应 open_thinking=True / False 两种推理前缀，优先匹配完整的空思考块。
ASSISTANT_PREFIX = re.compile(r"<\|im_start\|>assistant\n<think>\n(?:\n</think>\n\n)?")


def read_messages(line):
    """1. 完整版中 tools 和 tool_calls 可能是 JSON 字符串。"""
    # TODO A · 解析 line，返回 (messages, tools)。校验 conversations 是非空列表和四种合法角色。
    # tools、tool_calls 可能是 JSON 字符串或已解码对象。提取 system 的工具定义，缺省为 None。
    raise NotImplementedError("TODO A")


class ChatEncoder:
    def __init__(self, folder):
        folder = Path(folder)
        # Windows 签出文件时可能把换行改为 CRLF，统一为 LF 再和 Base 核对。
        raw = (folder / "tokenizer.json").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != BASE_TOKENIZER:
            raise ValueError("tokenizer.json 与本次自训 Base 不一致")
        self.tok = load_tokenizer(folder)
        self.chat = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
        self.template_hash = hashlib.sha256(self.chat.chat_template.encode()).hexdigest()
        self.header = self.ids("<|im_start|>assistant\n")
        self.think = self.ids("<think>\n")
        self.empty = self.ids("<think>\n\n</think>\n\n")
        # 检查这里使用的固定前缀和实际推理模板是否一致。
        for opened, prefix in [(False, self.empty), (True, self.think)]:
            prompt = self.chat.apply_chat_template(
                [{"role": "user", "content": "你好"}], tokenize=False,
                add_generation_prompt=True, open_thinking=opened)
            expected = self.header + prefix
            if self.ids(prompt)[-len(expected):] != expected:
                raise ValueError("推理模板的 assistant 前缀发生变化，请重新检查监督边界")

    def ids(self, text):
        return self.encode_batch([text])[0]

    def encode_batch(self, texts):
        """按生成边界分词，再还原每条对话。不能让 BPE 跨越上下文与监督目标。"""
        # TODO B · 输入 list[str]，输出 list[list[int]]。按 ASSISTANT_PREFIX.finditer 的匹配末端切段，
        # 把各段及原样本编号分别存入 chunks 和 owners，保留末段和全部缩进。
        # self.tok.encode_batch(..., add_special_tokens=False) 只调用一次，按 owners 拼回 enc.ids。
        # 该方法还供 __init__ 编码前缀，不能依赖尚未初始化的 self.header、self.empty 或 self.think。
        raise NotImplementedError("TODO B")

    def render(self, messages, tools):
        """2. 训练数据已有回复，不在末尾追加一个空的 assistant。"""
        # TODO C · 由 self.chat.apply_chat_template 返回字符串。传入 tools，关闭分词与额外生成提示。
        # 与 __init__ 里的推理调用对比，训练文本已包含助手回复。
        raise NotImplementedError("TODO C")

    def loss_mask(self, ids):
        """3. 同一长度的 0/1 掩码。每轮 assistant 正文及 EOS 为 1。"""
        # TODO D · 返回 np.uint8 数组 [L]。逐个 BOS/EOS 消息块扫描，非助手全部跳过。
        # 匹配 self.header 后先试 self.empty，再试 self.think。未知前缀应抛 ValueError。
        # 从实际生成起点覆盖到本轮 EOS（含），块外换行不监督。空回答不单独训练 EOS。
        # 保留真实思考、关闭标记、正文与工具调用。不要给工具返回打分。
        # 笔记中的公交车样本应有 191 个输入，监督区间 [52,190)，共 138 个目标。
        raise NotImplementedError("TODO D")


# ── 2. 完整文件按用户输入划分，分批写入 train.bin、val.bin 与 meta.json ──
def row_dtype(length):
    # 一行保存有效长度、token ID 和监督掩码。labels 在读取时再生成。
    return np.dtype([("length", "<u2"), ("ids", "<u2", length), ("loss", "u1", length)])


def make_row(encoder, ids, has_tools, limit, row, stats):
    """4. 对输入和监督掩码一起右截断，绝不为被截断的回答补 EOS。"""
    mask = encoder.loss_mask(ids)
    # TODO E · 普通样本右截到 limit，同步切 mask，不能凭空补 EOS。超长时更新 over_length。
    # 超长工具链整条跳过，更新 skipped_long_tools。截断后无监督则更新 skipped_no_targets。
    # 跳过时返回 False，不写 row。否则给 n、targets 赋 Python 整数，填写已清零的
    # row['length']、row['ids'][:n] 和 row['loss'][:n]。下方统计仅针对保留样本。
    raise NotImplementedError("TODO E")
    stats["documents"] += 1
    stats["input_tokens"] += n
    stats["targets"] += targets
    stats["truncated_tokens"] += len(ids) - n
    stats["truncated_targets"] += int(mask[n:].sum())
    stats["tool_documents"] += int(has_tools)
    stats["supervised_eos"] += int(np.count_nonzero((row["ids"] == EOS) & (row["loss"] == 1)))
    return True


def prepare(data=DATA, tokenizer_dir=TOKENIZER, cache=CACHE, max_length=LENGTH,
            val_ratio=0.001, seed=42, batch_size=512):
    """5. 单次顺序读完整文件，按用户输入划分，分批编码并原子发布。"""
    data, tokenizer_dir, cache = map(Path, (data, tokenizer_dir, cache))
    if cache.exists():
        raise FileExistsError(f"{cache} 已存在，请用 inspect 查看，或用 --cache 指定新目录")
    if not (16 <= max_length <= 32768 and 0 < val_ratio < 1 and 0 <= seed < 2**32 and batch_size > 0):
        raise ValueError("检查 max_length、val_ratio、seed 和 batch_size")
    encoder = ChatEncoder(tokenizer_dir)
    stats = {s: dict(documents=0, input_tokens=0, targets=0, supervised_eos=0,
                     tool_documents=0, over_length=0, truncated_tokens=0,
                     truncated_targets=0, skipped_long_tools=0, skipped_no_targets=0)
             for s in ("train", "val")}
    sha = hashlib.sha256()
    empty = reserved = 0
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent, prefix=".sft-") as tmp:
        out = Path(tmp) / "ready"
        out.mkdir()
        with (out / "train.bin").open("wb") as train, (out / "val.bin").open("wb") as val:
            files = {"train": train, "val": val}
            pending = {s: [] for s in files}

            def flush(split):
                batch = pending[split]
                if not batch:
                    return
                encodings = encoder.encode_batch([x[0] for x in batch])
                rows = np.zeros(len(batch), dtype=row_dtype(max_length))
                k = 0
                for (_, has_tools, line_no), ids in zip(batch, encodings):
                    try:
                        if make_row(encoder, ids, has_tools, max_length, rows[k], stats[split]):
                            k += 1
                    except ValueError as exc:
                        raise ValueError(f"第 {line_no} 行对话边界异常") from exc
                rows[:k].tofile(files[split])
                batch.clear()

            with data.open("rb") as src, tqdm(total=data.stat().st_size, unit="B",
                                              unit_scale=True, desc="SFT JSONL") as bar:
                for line_no, line in enumerate(src, 1):
                    sha.update(line)
                    bar.update(len(line))
                    if not line.strip():
                        empty += 1
                        continue
                    try:
                        messages, tools = read_messages(line)
                        # 正文内若出现真实角色分隔符，不能把引述的角色头当成回复。
                        text = encoder.render(messages, tools)
                        # 官方模板将连续的工具返回合成一条消息。
                        blocks = len(messages) - sum(
                            a["role"] == b["role"] == "tool" for a, b in zip(messages, messages[1:]))
                        if (text.count("<|im_start|>") != blocks or text.count("<|im_end|>") != blocks
                                or "<|endoftext|>" in text):
                            reserved += 1
                            continue
                        # TODO F · 用全部 user 正文的有序列表构建 key，按 json.dumps(..., ensure_ascii=False) 序列化。
                        # has_tools 为布尔值，覆盖工具定义、tool 角色、助手 tool_calls，供截断策略使用。
                        raise NotImplementedError("TODO F")
                    except NotImplementedError:
                        raise
                    except Exception as exc:
                        raise ValueError(f"{data} 第 {line_no} 行解析或模板渲染失败") from exc
                    split = "val" if is_validation(key, seed, val_ratio) else "train"
                    pending[split].append((text, has_tools, line_no))
                    if len(pending[split]) == batch_size:
                        flush(split)
            for split in files:
                flush(split)
                if not stats[split]["documents"]:
                    raise ValueError(f"{split} 为空，请检查数据、长度和验证比例")

        checksum = data.with_name("SHA256SUMS")
        if checksum.is_file():
            for line in checksum.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split(maxsplit=1)
                if len(parts) == 2 and parts[1].lstrip("*") == data.name and parts[0].lower() != sha.hexdigest():
                    raise ValueError("SFT 数据与 SHA256SUMS 不符，未发布缓存")
        meta = dict(format="sft-v1", source=data.name, sha256=sha.hexdigest(),
                    tokenizer_sha256=BASE_TOKENIZER, chat_template_sha256=encoder.template_hash,
                    max_length=max_length, seed=seed, val_ratio=val_ratio, splits=stats,
                    skipped_empty=empty, skipped_reserved=reserved, split_by="user_messages",
                    policy="assistant_after_generation_prefix_through_eos",
                    tokenization="split_at_assistant_generation_boundary_v1")
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out.rename(cache)


class SFTDataset(Dataset):
    """6. input_ids 给模型读，attention_mask 排除填充，labels 指定预测目标。"""

    def __init__(self, split="train", cache=CACHE):
        self.path = Path(cache) / f"{split}.bin"
        self.meta = json.loads((Path(cache) / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("format") != "sft-v1":
            raise ValueError("请选择 SFT 缓存目录")
        self.size = self.meta["splits"][split]["documents"]
        self.max_length = self.meta["max_length"]
        self.dtype = row_dtype(self.max_length)
        if self.path.stat().st_size != self.size * self.dtype.itemsize:
            raise ValueError(f"缓存大小与 meta.json 不符：{self.path}")
        self.rows = None

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if self.rows is None:
            self.rows = np.memmap(self.path, mode="r", dtype=self.dtype)
        row = self.rows[index]
        # TODO G · 从 row 的 ids、length、loss 构造三个同长 torch.long 张量 [L]。
        # input_ids 由 uint16 转 int64。attention_mask 只在前 length 个位置为 1。
        # labels 独立复制输入，仅保留监督目标，其他位置填 IGNORE。不能原地改 input_ids。
        raise NotImplementedError("TODO G")
        # 不移动 labels，assembly_lab.py 的 forward 会取 labels[:, 1:]。
        return dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


# ── 3. 只读诊断。explain 显示真实多轮样本，inspect 检查已有缓存 ────────
def explain(data, folder):
    """从真实语料找一条多轮对话，逐段显示输入与监督。"""
    encoder = ChatEncoder(folder)
    # 完整文件开头连续数百万条是单轮对话，优先从多轮密集区寻找示例。
    with data.open("rb") as src:
        pivot = data.stat().st_size * 2 // 3
        src.seek(pivot)
        src.readline()
        start_offset = src.tell()
        wrapped = False
        while True:
            offset = src.tell()
            if wrapped and offset >= start_offset:
                break
            line = src.readline()
            if not line:
                src.seek(0)
                wrapped = True
                continue
            if not line.strip() or b"<|" in line:
                continue
            messages, tools = read_messages(line)
            if sum(m["role"] == "assistant" for m in messages) < 2:
                continue
            ids = encoder.ids(encoder.render(messages, tools))
            if len(ids) > LENGTH:
                continue
            mask = encoder.loss_mask(ids)
            if not mask.any():
                continue
            print("byte offset", offset, "tokens", len(ids), "targets", int(mask.sum()))
            start = 0
            for stop in [*np.flatnonzero(mask[1:] != mask[:-1]) + 1, len(ids)]:
                text = encoder.tok.decode(ids[start:stop], skip_special_tokens=False)
                print(f"[{start:3d}, {stop:3d})", "监督" if mask[start] else "上下文", repr(text))
                start = stop
            return
    raise ValueError("找不到适合展示的多轮对话")


def inspect(cache=CACHE):
    print(json.dumps(SFTDataset(cache=cache).meta, indent=2))
    for split in ("train", "val"):
        ds = SFTDataset(split, cache)
        batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
        x, mask, y = (batch[k] for k in ("input_ids", "attention_mask", "labels"))
        keep = y != IGNORE
        assert x.shape == mask.shape == y.shape and x.shape[1] == ds.max_length
        assert x.dtype == mask.dtype == y.dtype == torch.long
        assert (x >= 0).all() and (x < VOCAB).all()
        assert (x[:, 0] == BOS).all() and (y[x == BOS] == IGNORE).all()
        assert (x[mask == 0] == PAD).all() and (y[mask == 0] == IGNORE).all()
        assert torch.equal(y[keep], x[keep]) and keep[:, 1:].any(dim=1).all()
        print(split, "shape", tuple(x.shape), "lengths", mask.sum(1).tolist(),
              "targets", keep[:, 1:].sum(1).tolist())
    print("PASS: SFT data")


# ── 4. 整个更新窗口 → 多个微批 → 一次优化。答案见 train_pretrain.py ────
def train_update(model, optimizer, batch, micro_size, clip):
    """DataLoader 给出整个累积窗口。每次只将其中一小批送入 GPU。"""
    xs, ys = batch["input_ids"], batch["labels"]
    # 右侧补齐 + 严格因果注意力：有效位置看不到后面的 PAD。
    # 只对当前数据格式省略 attention_mask，让模型走 is_causal=True 的 SDPA。
    # TODO H1 · ys 的形状为 [B,L]。在错位后可用的目标上逐行计数，得到 counts [B] 和整数 targets。
    # 零目标窗口要报错。整个窗口只清一次梯度，避免清掉已累积的微批梯度。
    raise NotImplementedError("TODO H1")
    loss_sum = torch.zeros((), device="cuda")
    for start in range(0, len(xs), micro_size):
        part = slice(start, start + micro_size)
        # TODO H2 · n 为本微批监督数。用 part 切出输入与未错位标签放上 GPU，BF16 autocast 前向。
        # 模型已在 assembly_lab.py 内用 logits[:, :-1] 对 labels[:, 1:] 算有效目标均值。
        # 令 L = Σ(n_k / targets) L_k。对本批加权后的损失反传，将未归一化的损失和
        # 累加到 loss_sum，统计量应 detach。每个微批做 backward，整个窗口只更新一次。
        raise NotImplementedError("TODO H2")
    # TODO H3 · 裁剪整窗梯度得到 norm，阈值为 clip，拒绝非有限的梯度范数和 loss_sum。
    # 在检查通过后调用优化器更新一次。返回值的第一项是损失和，不是均值。
    raise NotImplementedError("TODO H3")
    return loss_sum.item(), targets, norm.item()


@torch.no_grad()
def evaluate(model, loader):
    """在完整验证集上按有效目标汇总，不对各批的均值直接取平均。"""
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device="cuda")
    targets = 0
    for batch in loader:
        # TODO I · 模型处于 eval 和 no_grad。按与训练相同的错位规则统计本批有效目标数 n。
        # BF16 前向后将 loss.double() 乘 n 累加至 loss_sum，并增加 targets。
        # 别直接平均各批均值。参考 train_pretrain.py 的 evaluate。
        raise NotImplementedError("TODO I")
    model.train()
    if targets != loader.dataset.meta["splits"]["val"]["targets"] or not targets:
        raise ValueError("验证集目标数与 meta.json 不一致")
    mean = loss_sum.item() / targets
    if not math.isfinite(mean):
        raise FloatingPointError("验证损失非有限值")
    return mean


# ── 5. 初始化、恢复、每轮训练与导出。答案见 train_sft.py ──────────────
def sft_plan(meta, a):
    """SFT 直接统计 assistant 目标，不能再按每篇输入长度减一计算。"""
    if (meta.get("format") != "sft-v1"
            or meta.get("policy") != "assistant_after_generation_prefix_through_eos"
            or meta.get("tokenization") != "split_at_assistant_generation_boundary_v1"):
        raise ValueError("请选择修正 BPE 边界后的 SFT 缓存，请核对 meta.json")
    for split in ("train", "val"):
        counts = meta["splits"][split]
        n = counts["documents"]
        if not (0 < n <= counts["targets"] <= counts["input_tokens"] - n
                and counts["input_tokens"] <= n * meta["max_length"]):
            raise ValueError(f"{split} 的文档、输入或监督目标数异常")
    budget = plan(meta, a)
    return budget


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_sft(a):
    meta = json.loads((a.cache / "meta.json").read_text(encoding="utf-8"))
    budget = sft_plan(meta, a)
    total, per_epoch = budget["total_steps"], budget["steps_per_epoch"]
    batch_size = budget["effective_batch"]
    print(json.dumps(dict(**budget, epochs=a.epochs, lr=a.lr, warmup_ratio=a.warmup_ratio,
                          val_targets=meta["splits"]["val"]["targets"]), indent=2))
    if a.plan:
        return
    require_completed()

    run = a.run_dir
    resume_file = run / "checkpoints/sft_768_resume.pth"
    final_file = run / "out/sft_768.pth"
    best_file = run / "out/best_768.pth"
    if not a.resume and run.exists():
        raise FileExistsError(f"{run} 已存在。续训加 --resume，独立实验请换 --run-dir")
    if a.resume and not resume_file.is_file():
        raise FileNotFoundError(resume_file)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请在支持 BF16 的 GPU 作业内启动")
    from assembly_lab import MiniMindForCausalLM
    import transformers

    # 1. 核对缓存、分词器及聊天模板。训练直接读取 .bin，不再渲染对话。
    train = SFTDataset("train", a.cache)
    val = SFTDataset("val", a.cache)
    encoder = ChatEncoder(a.tokenizer_dir)
    if (encoder.template_hash != meta["chat_template_sha256"]
            or hashlib.sha256((a.tokenizer_dir / "tokenizer.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != meta["tokenizer_sha256"]):
        raise ValueError("当前分词器或模板与 SFT 缓存不匹配")
    del encoder

    # 2. 首次运行只继承 Base 的模型参数，不加载它的优化器和步数。
    torch.manual_seed(a.seed)
    model = MiniMindForCausalLM()
    if a.resume:
        saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
        base = saved["base"]
    else:
        # TODO J · 首次启动时构造 base = dict(file=文件名, sha256=文件摘要)，使用 sha256(a.base)。
        # 只加载 Base 的 state_dict，map_location='cpu'，weights_only=True，strict=True。
        # 释放临时权重。后续重新创建 AdamW，续训分支另从 SFT 检查点恢复。
        raise NotImplementedError("TODO J")
    model = model.cuda().train()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if model.lm_head.weight is not model.model.embed_tokens.weight or params != 63_912_192:
        raise ValueError("共享词嵌入或全量可训练参数不符合 Dense 配置")
    if train.max_length > model.config.max_position_embeddings:
        raise ValueError("缓存长度超过模型支持的长度")
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay, fused=True)
    config = dict(stage="full_sft", base=base, data=meta, budget=budget, epochs=a.epochs,
                  batch_size=a.batch_size, accumulation_steps=a.accumulation_steps,
                  seed=a.seed, lr=a.lr, warmup_ratio=a.warmup_ratio,
                  weight_decay=a.weight_decay, grad_clip=a.grad_clip, eval_every=a.eval_every)

    def loader(ds, size, sampler=None):
        return DataLoader(ds, batch_size=size, sampler=sampler, drop_last=False, pin_memory=True,
                          num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed))

    val_loader = loader(val, a.batch_size)
    step, targets, best = 0, 0, math.inf
    if a.resume:
        # 恢复的是 SFT 自己的参数、优化器、随机数和训练位置。
        # TODO K · 用 restore 恢复 SFT 模型、优化器、随机状态和配置校验，接收 step、targets、best。
        # step 表示已完成的更新次数。检查点只在整窗更新后写入。
        raise NotImplementedError("TODO K")
        if step == total:
            if targets != budget["total_targets"]:
                raise ValueError("最后一步的监督目标计数异常")
            if not final_file.exists():
                save_atomic(model.state_dict(), final_file)
                log(run, "complete", step, final=str(final_file), targets=targets, best=best)
            print(f"SFT 已完成：{final_file}")
            return
    else:
        print(f"Base 权重已严格加载，全部 {params:,} 个参数可训练，正在评估 SFT 验证集。")
        base_loss = evaluate(model, val_loader)
        run.mkdir(parents=True, exist_ok=False)
        resume_file.parent.mkdir()
        final_file.parent.mkdir()
        (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # 本练习合并了数据与训练脚本，记录实际执行文件的摘要。不要把答案文件记进实验日志。
    files = ("train_pretrain.py", "pretrain_data.py", "assembly_lab.py",
             "RotaryEmbedding.py", "Tiny_transformer.py")
    hashes = {name: sha256(MODULES / name) for name in files}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    log(run, "resume" if a.resume else "start", step, targets=targets, argv=sys.argv,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        transformers=transformers.__version__, python=sys.version.split()[0], source_sha256=hashes,
        base=base, trainable_params=params)
    if not a.resume:
        # 第 0 步只作对照。best 文件始终来自训练后的 SFT 模型。
        log(run, "base_val", 0, val_loss=base_loss, val_targets=meta["splits"]["val"]["targets"])
        checkpoint(resume_file, model, optimizer, config, step, targets, best)
        log(run, "saved", 0)

    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.cuda.reset_peak_memory_stats()
    interval_loss, interval_n = 0.0, 0
    started = time.monotonic()
    # 3. 根据已完成的更新数定位下一条数据。最后不足一个窗口时也执行更新。
    for epoch in range(step // per_epoch, a.epochs):
        # TODO L1 · 按 step 在本轮内完成的更新数计算 offset（单位为样本），构造 order = EpochOrder(...)。
        # 种子每轮递增。轮末尾批即使不足 128 条也算一次更新，跨轮后偏移归零。
        raise NotImplementedError("TODO L1")
        for batch in loader(train, batch_size, order):
            # TODO L2 · 用从 1 开始的更新编号调用 learning_rate 并写入所有参数组。
            # 调用本文件的 train_update，传微批大小 a.batch_size 和 a.grad_clip，接收 loss_sum、n、norm。
            # 更新 step、targets、interval_loss、interval_n，保留下方日志要用的 lr 和 norm。
            raise NotImplementedError("TODO L2")
            end_epoch = step % per_epoch == 0
            if end_epoch and targets != (epoch + 1) * meta["splits"]["train"]["targets"]:
                raise ValueError("训练集累计目标数与 meta.json 不一致")
            # 4. 只在完整的参数更新边界验证、保存或响应停止请求。
            do_eval = end_epoch or step % a.eval_every == 0
            do_save = do_eval or step == 1 or step % a.save_every == 0
            if do_save or stopping or step % a.log_every == 0:
                torch.cuda.synchronize()
                speed = interval_n / (time.monotonic() - started)
                log(run, "train", step, epoch=epoch+1, total_steps=total, lr=lr,
                    loss=interval_loss/interval_n, grad_norm=norm, targets=targets,
                    targets_per_s=round(speed, 1), train_eta_h=round((budget["total_targets"]-targets)/speed/3600, 2),
                    peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1))
                interval_loss, interval_n = 0.0, 0
                if do_eval:
                    # TODO M · 计算完整验证集的 val_loss。在严格改善时更新 best，使用 save_atomic 保存
                    # model.state_dict() 至 best_file。恢复点还包括优化器等，和纯权重分开。
                    raise NotImplementedError("TODO M")
                    log(run, "val", step, val_loss=val_loss, best=best)
                if do_save or stopping:
                    checkpoint(resume_file, model, optimizer, config, step, targets, best)
                    log(run, "saved", step)
                if stopping and step < total:
                    print("已在更新边界保存，可用 --resume 继续。")
                    return
                started = time.monotonic()

    # 5. 只导出模型参数。两条 RL 分支后续从同一份选定的 SFT 权重启动。
    if step != total or targets != budget["total_targets"]:
        raise ValueError("实际更新数或监督目标总数不符合 SFT 预算")
    save_atomic(model.state_dict(), final_file)
    log(run, "complete", step, final=str(final_file), targets=targets, best=best, best_file=str(best_file))


# ── 6. 入口和预算核对。防止漏填的分支在长任务中途才第一次触发 ──────────
def require_completed(data_only=False):
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    pending = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
            continue
        if getattr(node.exc.func, "id", None) != "NotImplementedError":
            continue
        label = ast.unparse(node.exc)
        if not data_only or any(f"TODO {key}" in label for key in "ABCDEFG"):
            pending.append((node.lineno, label))
    if pending:
        details = ", ".join(f"L{line} {label}" for line, label in sorted(pending))
        raise SystemExit("还存在未完成的手写部分，未启动任务。\n" + details)


def archived_budget(path):
    """用参考实验的元数据检查预算公式。此处不会读写练习缓存。"""
    config = json.loads(path.read_text(encoding="utf-8"))
    budget = sft_plan(config["data"], SimpleNamespace(**config))
    if budget != config["budget"]:
        raise ValueError("预算和归档不符，请核对用户划分、有效目标、梯度累积与尾批。")
    print(json.dumps(budget, indent=2))
    print("PASS: 归档预算一致。手写数据管线与训练效果需另外验收。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd = parser.add_subparsers(dest="action", required=True)
    show = cmd.add_parser("explain", help="展示真实对话的监督边界")
    build = cmd.add_parser("prepare", help="完整分词并检查缓存")
    check = cmd.add_parser("inspect", help="只读检查已有缓存")
    for sub in (show, build):
        sub.add_argument("--data", type=Path, default=DATA)
        sub.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER)
    for sub in (build, check):
        sub.add_argument("--cache", type=Path, default=CACHE)
    build.add_argument("--max-length", type=int, default=LENGTH)
    build.add_argument("--val-ratio", type=float, default=0.001)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--batch-size", type=int, default=512, help="分词批量，与训练 batch 无关")
    archive = cmd.add_parser("budget", help="用已有 config.json 复算预算，不读取权重或数据集")
    archive.add_argument("--config", type=Path, default=Path("runs/SFT/config.json"))
    p = cmd.add_parser("train", help="训练、检查预算或续训")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--run-dir", type=Path, default=Path("runs/p4_sft"))
    p.add_argument("--base", type=Path, default=Path("runs/pretrain_dense/out/pretrain_768.pth"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16, help="每次 GPU 前向的序列数")
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=20, help="下列间隔均按 optimizer.step 次数计")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=1000)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--resume", action="store_true")
    p.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER)
    a = parser.parse_args()
    if a.action == "budget":
        return archived_budget(a.config)
    if a.action == "explain":
        return explain(a.data, a.tokenizer_dir)
    if a.action in ("prepare", "inspect"):
        if a.action == "prepare":
            require_completed(data_only=True)
            prepare(a.data, a.tokenizer_dir, a.cache, a.max_length, a.val_ratio, a.seed, a.batch_size)
        return inspect(a.cache)
    if min(a.batch_size, a.epochs, a.accumulation_steps, a.log_every, a.save_every, a.eval_every) < 1:
        p.error("批量、轮数、累积次数和日志间隔必须为正整数")
    if a.workers < 0 or not 0 <= a.seed < 2**32 or not 0 <= a.warmup_ratio < 1:
        p.error("请检查 workers、seed 和 warmup-ratio")
    if not (0 < a.lr < math.inf and 0 < a.grad_clip < math.inf and 0 <= a.weight_decay < math.inf):
        p.error("请检查 lr、grad-clip 和 weight-decay")
    run_sft(a)


if __name__ == "__main__":
    main()
