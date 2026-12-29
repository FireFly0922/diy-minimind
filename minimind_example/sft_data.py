"""手写 MiniMind-3 Dense 的对话数据管线。在模型脚本目录执行。

python -u sft_data.py explain    # 查看真实多轮对话的监督边界，不建缓存
python -u sft_data.py prepare    # 处理完整 JSONL，结束后自动检查
python -u sft_data.py inspect    # 只读检查已有缓存
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from pretrain_data import BOS, EOS, IGNORE, PAD, TOKENIZER, VOCAB, is_validation, load_tokenizer

DATA = Path("dataset/repro/full/sft_t2t.jsonl")
CACHE = Path("dataset/repro/processed/sft")
BASE_TOKENIZER = "71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668"
LENGTH = 768
# 对应 open_thinking=True / False 两种推理前缀，优先匹配完整的空思考块。
ASSISTANT_PREFIX = re.compile(r"<\|im_start\|>assistant\n<think>\n(?:\n</think>\n\n)?")


def read_messages(line):
    """1. 完整版中 tools 和 tool_calls 可能是 JSON 字符串。"""
    messages = json.loads(line)["conversations"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("缺少非空 conversations 列表")
    tools = None
    for m in messages:
        if m["role"] not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"未知角色 {m['role']!r}")
        for key in ("tools", "tool_calls"):
            if isinstance(m.get(key), str) and m[key]:
                m[key] = json.loads(m[key])
        if m["role"] == "system" and m.get("tools"):
            tools = m["tools"]
    return messages, tools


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
        chunks, owners = [], []
        for i, text in enumerate(texts):
            start = 0
            for prefix in ASSISTANT_PREFIX.finditer(text):
                # 例如换行加两个空格可能分成「换行+空格」「空格+单词」。
                # 先单独编码到前缀末尾，保留正文的缩进，也保持推理时的 token 序列。
                chunks.append(text[start:prefix.end()])
                owners.append(i)
                start = prefix.end()
            chunks.append(text[start:])
            owners.append(i)
        result = [[] for _ in texts]
        encodings = self.tok.encode_batch(chunks, add_special_tokens=False)
        for owner, enc in zip(owners, encodings):
            result[owner].extend(enc.ids)
        return result

    def render(self, messages, tools):
        """2. 训练数据已有回复，不在末尾追加一个空的 assistant。"""
        return self.chat.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False)

    def loss_mask(self, ids):
        """3. 同一长度的 0/1 掩码。每轮 assistant 正文及 EOS 为 1。"""
        mask = np.zeros(len(ids), dtype=np.uint8)
        pos = 0
        while pos < len(ids):
            # 用特殊 token 划分消息，外侧换行从不参与监督。
            try:
                start = ids.index(BOS, pos)
            except ValueError:
                break
            end = ids.index(EOS, start + 1)
            pos = end + 1
            first = start + len(self.header)
            if ids[start:first] != self.header:
                continue
            # 推理时默认已给出空思考块。开启思考时只给出 <think> 和换行。
            if ids[first:first + len(self.empty)] == self.empty:
                first += len(self.empty)
            elif ids[first:first + len(self.think)] == self.think:
                first += len(self.think)
            else:
                raise ValueError("assistant 起始标记不符合当前模板")
            if first < end:  # 不让空答案只贡献一个 EOS
                mask[first:end + 1] = 1
        return mask


def row_dtype(length):
    # 一行保存有效长度、token ID 和监督掩码。labels 在读取时再生成。
    return np.dtype([("length", "<u2"), ("ids", "<u2", length), ("loss", "u1", length)])


def make_row(encoder, ids, has_tools, limit, row, stats):
    """4. 对输入和监督掩码一起右截断，绝不为被截断的回答补 EOS。"""
    mask = encoder.loss_mask(ids)
    if len(ids) > limit:
        stats["over_length"] += 1
        if has_tools:  # 不把半个工具调用或不完整工具链作为训练样例
            stats["skipped_long_tools"] += 1
            return False
    n = min(len(ids), limit)
    targets = int(mask[:n].sum())
    if not targets:
        stats["skipped_no_targets"] += 1
        return False
    row["length"] = n
    row["ids"][:n] = ids[:n]
    row["loss"][:n] = mask[:n]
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
                        users = [m.get("content") for m in messages if m["role"] == "user"]
                        key = json.dumps(users, ensure_ascii=False)
                        has_tools = bool(tools) or any(m["role"] == "tool" or m.get("tool_calls")
                                                       for m in messages)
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
        input_ids = torch.from_numpy(row["ids"].astype(np.int64))
        attention_mask = torch.zeros_like(input_ids)
        attention_mask[:int(row["length"])] = 1
        labels = input_ids.clone()
        supervised = torch.from_numpy(row["loss"].astype(bool))
        labels[~supervised] = IGNORE
        # 不移动 labels，assembly_lab.py 的 forward 会取 labels[:, 1:]。
        return dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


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


if __name__ == "__main__":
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
    args = parser.parse_args()
    if args.action == "explain":
        explain(args.data, args.tokenizer_dir)
    else:
        if args.action == "prepare":
            prepare(args.data, args.tokenizer_dir, args.cache, args.max_length,
                    args.val_ratio, args.seed, args.batch_size)
        inspect(args.cache)
