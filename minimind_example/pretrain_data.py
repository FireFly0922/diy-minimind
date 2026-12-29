"""MiniMind-3 Dense 预训练数据。在模型文件所在目录执行。

python -u pretrain_data.py prepare    # 扫描完整 JSONL，构建训练集、验证集
python -u pretrain_data.py inspect    # 读取现有缓存，核对 batch，不修改数据
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


DATA = Path("dataset/repro/full/pretrain_t2t.jsonl")
TOKENIZER = Path("tokenizers/minimind")
CACHE = Path("dataset/repro/processed/pretrain")
PAD, BOS, EOS, VOCAB = 0, 1, 2, 6400
IGNORE = -100


def load_tokenizer(folder):
    """直接读取官方本地文件，关闭自动补齐与截断，保留原始长度供统计。"""
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    ids = tuple(tok.token_to_id(cfg[k]) for k in ("pad_token", "bos_token", "eos_token"))
    if ids != (PAD, BOS, EOS) or tok.get_vocab_size() != VOCAB:
        raise ValueError(f"分词器与 Dense 配置不符，PAD/BOS/EOS={ids}, vocab={tok.get_vocab_size()}")
    tok.no_padding()
    tok.no_truncation()
    return tok


def encode_batch(tok, texts, max_length):
    """一篇文档一行。第 0 列存有效长度，后面 T 列才是模型输入。"""
    encoded = tok.encode_batch(texts, add_special_tokens=False)
    rows = np.full((len(texts), max_length + 1), PAD, dtype="<u2")
    truncated = 0
    for row, encoding in zip(rows, encoded):
        ids = encoding.ids
        if not ids:
            raise ValueError("非空正文没有产生 token，请检查分词器")
        body = ids[:max_length - 2]  # 为 BOS 和 EOS 各留一个位置
        truncated += len(ids) - len(body)
        length = len(body) + 2
        row[0] = length
        row[1] = BOS
        row[2:length] = body
        row[length] = EOS
    return rows, truncated


def is_validation(text, seed, val_ratio):
    """按正文稳定划分。相同正文在不同行、不同进程中也会进入同一集合。"""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8, person=str(seed).encode()).digest()
    return int.from_bytes(digest, "big") < val_ratio * (1 << 64)


def prepare(data=DATA, tokenizer_dir=TOKENIZER, cache=CACHE, max_length=340,
            val_ratio=0.001, seed=42, batch_size=1024):
    data, tokenizer_dir, cache = map(Path, (data, tokenizer_dir, cache))
    if not (3 <= max_length <= 32768 and 0 < val_ratio < 1 and batch_size > 0 and 0 <= seed < 2**32):
        raise ValueError("请检查 max_length、val_ratio、batch_size 和 seed")
    if cache.exists():
        raise FileExistsError(f"{cache} 已存在，请用 inspect 查看，或用 --cache 指定新目录")
    tok = load_tokenizer(tokenizer_dir)
    stats = {s: dict(documents=0, input_tokens=0, targets=0, truncated_tokens=0)
             for s in ("train", "val")}
    sha = hashlib.sha256()
    skipped = 0
    cache.parent.mkdir(parents=True, exist_ok=True)
    # 只有全量处理成功才发布目录，避免训练误用中断产生的半成品。
    with TemporaryDirectory(dir=cache.parent, prefix=".pretrain-") as tmp:
        out = Path(tmp) / "ready"
        out.mkdir()
        with (out / "train.bin").open("wb") as train, (out / "val.bin").open("wb") as val:
            files = {"train": train, "val": val}
            pending = {"train": [], "val": []}

            def flush(split):
                texts = pending[split]
                if not texts:
                    return
                rows, lost = encode_batch(tok, texts, max_length)
                rows.tofile(files[split])
                count = int(rows[:, 0].sum())
                stats[split]["documents"] += len(texts)
                stats[split]["input_tokens"] += count
                stats[split]["targets"] += count - len(texts)  # 每条序列不预测 BOS
                stats[split]["truncated_tokens"] += lost
                texts.clear()

            with data.open("rb") as src, tqdm(total=data.stat().st_size, unit="B",
                                               unit_scale=True, desc="JSONL") as bar:
                for line_no, line in enumerate(src, 1):
                    sha.update(line)
                    bar.update(len(line))
                    if not line.strip():
                        skipped += 1
                        continue
                    try:
                        text = json.loads(line)["text"]
                        if not isinstance(text, str):
                            raise TypeError("text 必须是字符串")
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"{data} 第 {line_no} 行无效，请检查原文件") from exc
                    if not text.strip():
                        skipped += 1
                        continue
                    split = "val" if is_validation(text, seed, val_ratio) else "train"
                    pending[split].append(text)
                    if len(pending[split]) == batch_size:
                        flush(split)
            for split in files:
                flush(split)
                if not stats[split]["documents"]:
                    raise ValueError(f"{split} 为空，请检查输入数据与验证集比例")

        checksum = data.with_name("SHA256SUMS")
        if checksum.is_file():
            for line in checksum.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split(maxsplit=1)
                if len(parts) == 2 and parts[1].lstrip("*") == data.name and parts[0].lower() != sha.hexdigest():
                    raise ValueError("原始 JSONL 与 SHA256SUMS 不符，未发布缓存")
        meta = dict(source=data.name, sha256=sha.hexdigest(), max_length=max_length,
                    val_ratio=val_ratio, seed=seed, skipped_empty=skipped, splits=stats,
                    tokenizer_sha256=hashlib.sha256((tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest())
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out.rename(cache)


class PretrainDataset(Dataset):
    """按索引读取一行。内存映射避免一次性把全量数据读入内存。"""

    def __init__(self, split="train", cache=CACHE):
        self.path = Path(cache) / f"{split}.bin"
        self.meta = json.loads((Path(cache) / "meta.json").read_text(encoding="utf-8"))
        self.size = self.meta["splits"][split]["documents"]
        self.max_length = self.meta["max_length"]
        if self.path.stat().st_size != 2 * self.size * (self.max_length + 1):
            raise ValueError(f"缓存大小与 meta.json 不符：{self.path}")
        self.rows = None

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if self.rows is None:
            self.rows = np.memmap(self.path, dtype="<u2", mode="r",
                                  shape=(self.size, self.max_length + 1))
        row = self.rows[index]
        length = int(row[0])
        input_ids = torch.from_numpy(row[1:].astype(np.int64))
        attention_mask = torch.zeros_like(input_ids)
        attention_mask[:length] = 1
        labels = input_ids.clone()  # forward 内部会错位，数据层不提前移动标签
        labels[length:] = IGNORE
        return dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def inspect(cache):
    print(json.dumps(PretrainDataset(cache=cache).meta, indent=2))
    for split in ("train", "val"):
        ds = PretrainDataset(split, cache)
        batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
        x, mask, y = (batch[k] for k in ("input_ids", "attention_mask", "labels"))
        lengths = mask.sum(1)
        assert x.shape == mask.shape == y.shape and x.shape[1] == ds.max_length
        assert x.dtype == mask.dtype == y.dtype == torch.long
        assert (x >= 0).all() and (x < VOCAB).all() and (lengths >= 3).all()
        assert (x[:, 0] == BOS).all() and (x[torch.arange(len(x)), lengths - 1] == EOS).all()
        assert (x[mask == 0] == PAD).all() and torch.equal(y, x.masked_fill(mask == 0, IGNORE))
        assert (y[:, 1:] != IGNORE).sum() == (lengths - 1).sum()
        print(split, "shape", tuple(x.shape), "lengths", lengths.tolist())
        print("prefix", x[0, :8].tolist(), "targets", y[0, 1:9].tolist())
    print("PASS: pretrain data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    build = cmd.add_parser("prepare", help="完整分词并检查数据")
    build.add_argument("--data", type=Path, default=DATA)
    build.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER)
    build.add_argument("--max-length", type=int, default=340)
    build.add_argument("--val-ratio", type=float, default=0.001)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--batch-size", type=int, default=1024, help="分词批量，与训练 batch 无关")
    check = cmd.add_parser("inspect", help="检查已有缓存")
    for sub in (build, check):
        sub.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.tokenizer_dir, args.cache, args.max_length,
                args.val_ratio, args.seed, args.batch_size)
    inspect(args.cache)
