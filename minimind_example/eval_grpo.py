"""复用 eval_sft.py 的固定题和严格评分，对照自训 SFT 与 GRPO。只做推理。"""
import argparse
import json
from pathlib import Path
import time

import eval_sft as baseline


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def weights(sft_dir, grpo_dir):
    cfg = read(grpo_dir / "config.json")
    with (grpo_dir / "metrics.jsonl").open(encoding="utf-8") as stream:
        last = next((json.loads(line) for line in reversed(stream.readlines()) if line.strip()), {})
    if (cfg["loss_type"] != "grpo" or last.get("event") != "complete"
            or last.get("step") != cfg["total_steps"] or last.get("final") != "grpo_768.pth"):
        raise ValueError("请核对 GRPO 目录与 metrics.jsonl 的最后一条 complete 记录")
    paths = {"SFT": sft_dir / "out/sft_768.pth", "GRPO": grpo_dir / "out/grpo_768.pth"}
    hashes = {name: baseline.sha256(path) for name, path in paths.items()}
    if hashes["SFT"] != cfg["sft_sha256"] or hashes["GRPO"] != last["sha256"]:
        raise ValueError("权重与 GRPO 初始化或完成记录不一致，请核对目录")
    if hashes["SFT"] == hashes["GRPO"]:
        raise ValueError("两份权重相同，请核对实验目录")
    return paths, hashes, cfg["generation"]["max_new_tokens"]


def add_thinking_inputs(cases, enc):
    # 只对原来的五道固定题额外打开思考。保留历史轮次、工具定义和评分标准。
    by_id = {c["id"]: c for c in cases}
    for name, messages, _ in baseline.PROBES:
        text = enc.chat.apply_chat_template(
            messages, tools=[baseline.WEATHER] if name == "tool" else None,
            tokenize=False, add_generation_prompt=True, open_thinking=True)
        ids = enc.ids(text)
        prefix = enc.header + enc.think
        if ids[-len(prefix):] != prefix:
            raise ValueError(f"{name} 的思考前缀不符合训练模板")
        by_id[name]["think"] = dict(rendered=text, input_ids=ids)


def score_thinking(text, expected):
    # 开始标签由模板提供。保留原始生成，不让未闭合的思考或其内部答案通过评分。
    before, sep, after = text.partition("</think>")
    closed = bool(sep) and "</think>" not in after and "<think>" not in text
    answer = after.strip() if closed else None
    return dict(closed=closed, thought_chars=len(before.strip()) if closed else None,
                answer=answer, match=closed and baseline.matches(answer, expected))


def evaluate_thinking(model, enc, case, generation):
    import torch
    ids = case["think"]["input_ids"]
    x = torch.tensor([ids], device="cuda")
    new = model.generate(input_ids=x, **generation)[0, len(ids):].tolist()
    eos = bool(new and new[-1] == generation["eos_token_id"])
    text = enc.tok.decode(new[:-1] if eos else new, skip_special_tokens=False)
    return dict(text=text, generated_ids=new, ended_with_eos=eos,
                **score_thinking(text, case["expected"]))


def summarize(cases, stage):
    summary = {}
    for mode in ("chat", "think"):
        outs = [c[mode][stage] for c in cases if "expected" in c]
        row = dict(count=len(outs), matches=sum(o["match"] for o in outs),
                   eos=sum(o["ended_with_eos"] for o in outs),
                   mean_tokens=round(sum(len(o["generated_ids"]) for o in outs) / len(outs), 1))
        if mode == "think":
            row["closed"] = sum(o["closed"] for o in outs)
        summary[mode] = row
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft-dir", type=Path, default=Path("runs/sft_dense"))
    p.add_argument("--grpo-dir", type=Path, default=Path("runs/grpo_dense"))
    p.add_argument("--tokenizer-dir", type=Path, default=Path("tokenizers/minimind"))
    p.add_argument("--output-dir", type=Path, default=Path("results/grpo_eval"))
    args = p.parse_args()
    if args.output_dir.exists():
        p.error("结果目录已存在，请用 --output-dir 指定新目录")
    paths, hashes, budget = weights(args.sft_dir, args.grpo_dir)
    import torch
    import transformers
    from assembly_lab import MiniMindForCausalLM
    from sft_data import BASE_TOKENIZER, ChatEncoder

    if not torch.cuda.is_available():
        p.error("请在已分配 GPU 的节点运行")
    enc = ChatEncoder(args.tokenizer_dir)
    data = read(args.sft_dir / "config.json")["data"]
    if enc.template_hash != data["chat_template_sha256"] or BASE_TOKENIZER != data["tokenizer_sha256"]:
        raise ValueError("分词器或模板与 SFT 配置不一致")
    cases = baseline.build_cases(enc)
    add_thinking_inputs(cases, enc)
    thinking = dict(baseline.GENERATION, max_new_tokens=budget)
    settings = dict(tokenizer_sha256=BASE_TOKENIZER, input_format="raw_prefix",
                    bos_token_id=1, generation=baseline.GENERATION)
    report = dict(generation=baseline.GENERATION, thinking_generation=thinking,
                  tokenizer_sha256=BASE_TOKENIZER, chat_template_sha256=enc.template_hash,
                  weights_sha256=hashes, script_sha256=baseline.sha256(Path(__file__)),
                  eval_sft_sha256=baseline.sha256(Path(baseline.__file__)),
                  torch=torch.__version__, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(0), seconds={}, summary={}, cases=cases)
    for stage, path in paths.items():
        print(f"加载 {stage}，{path.name}，开始原题对照", flush=True)
        model = MiniMindForCausalLM()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.cuda().eval()
        start = time.perf_counter()
        with torch.inference_mode():
            baseline.evaluate(stage, model, enc, cases, settings, path, hashes[stage])
            for case in cases:
                if "think" in case:
                    print(f"{stage} 开启思考，{case['id']}", flush=True)
                    case["think"][stage] = evaluate_thinking(model, enc, case, thinking)
        report["seconds"][stage] = round(time.perf_counter() - start, 2)
        report["summary"][stage] = summarize(cases, stage)
        del model

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "grpo_comparison.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    for case in cases:
        if "expected" not in case:
            continue
        print(f"\n[{case['id']}] {case['prompt']}")
        for mode in ("chat", "think"):
            for stage in paths:
                out = case[mode][stage]
                answer = out.get("answer", out["text"])
                if answer is None:
                    answer = "思考标签异常，见原始输出"
                status = "匹配" if out["match"] else "未匹配"
                stop = "EOS" if out["ended_with_eos"] else "长度上限"
                print(f"{stage:4} {mode:5} [{status} {stop}] {answer[:180]!r}")
    print("\n固定五题统计", json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("完整结果已保存到", output)


if __name__ == "__main__":
    main()
