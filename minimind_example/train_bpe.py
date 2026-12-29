import argparse
import json
from pathlib import Path
from time import perf_counter

from BPE import BasicTokenizer

EOS = "<|endoftext|>"


def read_corpus(path, max_bytes, holdout_docs):
    train, holdout = [], []
    seen = set()
    used_bytes = 0

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: 无效 JSON") from exc

            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(text, str):
                raise ValueError(f"{path}:{line_no}: text 必须是字符串")
            if not text.strip() or text in seen:
                continue

            if len(holdout) < holdout_docs:
                holdout.append(text)
                seen.add(text)
                continue

            # 文档之间插入一个换行，换行也计入训练预算。
            cost = len(text.encode("utf-8")) + (1 if train else 0)
            if used_bytes + cost > max_bytes:
                if train:
                    break
                continue

            train.append(text)
            seen.add(text)
            used_bytes += cost
            if used_bytes == max_bytes:
                break

    if not train or len(holdout) != holdout_docs:
        raise ValueError("训练或留出正文不足，请检查数据或调整语料预算")
    return "\n".join(train), holdout, used_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-bytes", type=int, default=262144)
    parser.add_argument("--holdout-docs", type=int, default=8)
    args = parser.parse_args()

    if args.vocab_size < 257 or args.max_bytes < 1 or args.holdout_docs < 1:
        parser.error("词表需容纳 256 个基础字节和 EOS，语料预算与留出篇数需为正")

    prefix = args.output_prefix
    model_path = Path(f"{prefix}.model")
    vocab_path = Path(f"{prefix}.vocab")
    if model_path.exists() or vocab_path.exists():
        parser.error("输出已存在，请换一个 --output-prefix")

    corpus, holdout, used_bytes = read_corpus(
        args.input, args.max_bytes, args.holdout_docs
    )
    print(f"train_bytes={used_bytes:,} target_vocab={args.vocab_size}", flush=True)

    tokenizer = BasicTokenizer()
    start = perf_counter()
    tokenizer.train(corpus, vocab_size=args.vocab_size - 1)
    elapsed = perf_counter() - start

    # BasicTokenizer 的合并 ID 从 256 连续增长。EOS 放在实际词表末尾。
    eos_id = len(tokenizer.vocab)
    tokenizer.special_token[EOS] = eos_id
    tokenizer.vocab[eos_id] = EOS.encode("utf-8")

    prefix.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(prefix))

    loaded = BasicTokenizer()
    loaded.load(str(model_path))
    if loaded.vocab != tokenizer.vocab or loaded.special_token.get(EOS) != eos_id:
        raise RuntimeError("重载后的词表或 EOS ID 不一致")

    holdout_tokens = 0
    for text in holdout:
        ids = loaded.encode(text)
        if ids != tokenizer.encode(text) or loaded.decode(ids) != text:
            raise RuntimeError("留出文本的编码或往返验证失败")
        holdout_tokens += len(ids)

    holdout_bytes = sum(len(text.encode("utf-8")) for text in holdout)
    print(f"model={model_path} vocab={len(loaded.vocab)} eos_id={eos_id}")
    print(f"train_seconds={elapsed:.2f} holdout_docs={len(holdout)}")
    print(f"holdout_tokens={holdout_tokens} holdout_bytes={holdout_bytes}")


if __name__ == "__main__":
    main()