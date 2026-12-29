"""用 MiniMind 官方 CLI 八题对比自训 Dense 的三个阶段。仅在 Linux GPU 推理。"""
import argparse
import json
import random
import sys
from pathlib import Path

from eval_grpo import read, weights
from eval_sft import sha256

# 来源 https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/eval_llm.py
REVISION = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
PROMPTS = [
    "你有什么特长？",
    "为什么天空是蓝色的",
    "请用Python写一个计算斐波那契数列的函数",
    '解释一下"光合作用"的基本过程',
    "如果明天下雨，我应该如何出门",
    "比较一下猫和狗作为宠物的优缺点",
    "解释什么是机器学习",
    "推荐一些中国的美食",
]
GEN = dict(max_new_tokens=8192, do_sample=True, temperature=0.85, top_p=0.95,
           top_k=50, repetition_penalty=1.0, pad_token_id=0, eos_token_id=2)
MODES = {"Base": ("raw", "chat"), "SFT": ("raw", "chat"), "GRPO": ("chat",),
         "ReferenceSFT": ("chat",)}


def build_cases(tok, seed):
    cases = []
    for i, question in enumerate(PROMPTS):
        # 原版每题随机换种子。这里固定题号对应的种子，给各阶段重放。
        chat = tok.apply_chat_template([{"role": "user", "content": question}],
                                       tokenize=False, add_generation_prompt=True,
                                       open_thinking=False)
        case = dict(id=i + 1, prompt=question, seed=seed + i)
        for mode, text in [("raw", tok.bos_token + question), ("chat", chat)]:
            encoded = tok(text, truncation=True, return_attention_mask=True)
            if encoded["input_ids"][0] != 1 or encoded["input_ids"][1] == 1:
                raise ValueError("请检查 BOS 和分词器")
            case[mode] = dict(rendered=text, input_ids=encoded["input_ids"],
                              attention_mask=encoded["attention_mask"], outputs={})
        cases.append(case)
    return cases


def sample(model, tok, data, seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x = torch.tensor([data["input_ids"]], device="cuda")
    mask = torch.tensor([data["attention_mask"]], device="cuda")
    with torch.inference_mode():
        y = model.generate(inputs=x, attention_mask=mask, **GEN)
    ids = y[0, x.shape[1]:].tolist()
    eos = bool(ids and ids[-1] == GEN["eos_token_id"])
    if not eos and len(ids) != GEN["max_new_tokens"]:
        raise RuntimeError("意外停止，请核对模型上下文长度")
    return dict(text=tok.decode(ids, skip_special_tokens=True),
                generated_ids=ids, ended_with_eos=eos)


def summarize(cases, stage, mode):
    # 沿用 Notebook 中的重复率，按每条回答分别统计，去除末尾 EOS 后汇总。
    eos = tokens = repeats = windows = 0
    for case in cases:
        row = case[mode]["outputs"][stage]
        ids = row["generated_ids"]
        tokens += len(ids)
        if row["ended_with_eos"]:
            eos += 1
            ids = ids[:-1]
        grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
        windows += len(grams)
        repeats += len(grams) - len(set(grams))
    return dict(count=len(cases), eos=eos, mean_tokens=tokens / len(cases),
                repeated_4grams=repeats, total_4grams=windows)


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/dense_stages"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="按原参数续跑中断的评测")
    parser.add_argument("--reference-sft", type=Path, help="可选，同结构的外部 Dense SFT state_dict (.pth)")
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - len(PROMPTS):
        parser.error("种子需为非负整数，且加上题号偏移后不超过 uint32")
    out = args.output_dir / "comparison.json"
    if args.resume and not out.is_file():
        parser.error("未找到可续跑的 comparison.json")
    if not args.resume and args.output_dir.exists():
        parser.error("结果目录已存在，中断用 --resume，新实验请另设 --output-dir")
    if sys.platform != "linux":
        parser.error("请在 Linux GPU 节点运行")
    import torch
    import transformers
    from assembly_lab import MiniMindForCausalLM
    from sft_data import ChatEncoder, BASE_TOKENIZER

    if not torch.cuda.is_available():
        parser.error("未分配可用的 CUDA GPU")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sft = Path("runs/sft_dense")
    meta = read(sft / "config.json")
    rl_paths, rl_hashes, _ = weights(sft, Path("runs/grpo_dense"))
    paths = {"Base": Path("runs/pretrain_dense/out/pretrain_768.pth"), **rl_paths}
    hashes = {"Base": sha256(paths["Base"]), **rl_hashes}
    if hashes["Base"] != meta["base"]["sha256"] or len(set(hashes.values())) != 3:
        raise ValueError("请核对三份权重及 SFT 初始化记录")
    if args.reference_sft:
        paths["ReferenceSFT"] = args.reference_sft
        digest = sha256(args.reference_sft)
        if digest in hashes.values():
            raise ValueError("外部权重与已有权重相同")
        hashes["ReferenceSFT"] = digest
    enc = ChatEncoder(Path("tokenizers/minimind"))
    if (enc.template_hash != meta["data"]["chat_template_sha256"]
            or BASE_TOKENIZER != meta["data"]["tokenizer_sha256"]):
        raise ValueError("分词器或对话模板与 SFT 不一致")
    tok = enc.chat
    if (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id) != (0, 1, 2):
        raise ValueError("分词器的特殊 token 与模型不一致")
    cases = build_cases(tok, args.seed)
    config = dict(revision=REVISION, generation=GEN, seed=args.seed, open_thinking=False,
                  weights_sha256=hashes, tokenizer_sha256=BASE_TOKENIZER,
                  chat_template_sha256=enc.template_hash, dtype="float16",
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                  sources={f.name: sha256(f) for f in
                           [Path(__file__), Path("assembly_lab.py"), Path("RotaryEmbedding.py"),
                            Path("Tiny_transformer.py"), Path("eval_grpo.py"), Path("eval_sft.py"),
                            Path("sft_data.py")]})
    if args.resume:
        report = read(out)
        if report["config"] != config:
            raise ValueError("运行条件已改变，请使用新的结果目录")
        if report["complete"]:
            print("已完成，结果保留在", out)
            return
        cases = report["cases"]
    else:
        report = dict(config=config, cases=cases, summary={}, complete=False)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        save(out, report)

    for stage, path in paths.items():
        tasks = [(c, m) for m in MODES[stage] for c in cases if stage not in c[m]["outputs"]]
        if not tasks:
            continue
        print(f"加载 {stage}，剩余 {len(tasks)} 条", flush=True)
        model = MiniMindForCausalLM()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.half().eval().cuda()
        for c, mode in tasks:
            print(f"{stage} {mode} [{c['id']}/8] {c['prompt']}", flush=True)
            row = sample(model, tok, c[mode], c["seed"])
            c[mode]["outputs"][stage] = row
            save(out, report)
            stop = "EOS" if row["ended_with_eos"] else "长度上限"
            print(f"  {stop} {len(row['generated_ids'])} token  {row['text'][:100]!r}", flush=True)
        del model

    for stage in paths:
        for mode in MODES[stage]:
            label = f"{stage}/{mode}"
            stats = summarize(cases, stage, mode)
            report["summary"][label] = stats
            print(f"{label:20} EOS {stats['eos']}/8   平均 {stats['mean_tokens']:.1f} token"
                  f"   重复窗口 {stats['repeated_4grams']}/{stats['total_4grams']}")
    report["complete"] = True
    save(out, report)
    print("完整回答与统计已保存到", out)


if __name__ == "__main__":
    main()
