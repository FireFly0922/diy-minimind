"""P6 交互诊断。用同一份 SFT 权重比较直接回答和提供计算器后的行为。

参照 MiniMind 96de8920 trainer/train_agent.py 的消息协议和观察掩码。
本入口只做贪心推理，计算器限定为两整数加减。训练数据中的两题仅用于检查协议。
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from datetime import datetime, timezone


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def examples(path):
    with path.open(encoding="utf8") as f:
        rows = {i: json.loads(line) for i, line in zip(range(1, 38), f) if i in (26, 37)}
    for i, expr in [(26, "5827+7475"), (37, "2869-4457")]:
        row = rows[i]
        turns = row["conversations"]
        tools = turns[0]["tools"]
        tools = json.loads(tools) if isinstance(tools, str) else tools
        if ([m["role"] for m in turns] != ["system", "user", "assistant"]
                or turns[-1]["content"] or expr not in turns[1]["content"]
                or [t["function"]["name"] for t in tools] != ["calculate_math"]
                or row["gt"] != [calculate(expr)["result"]]):
            raise ValueError(f"agent_rl.jsonl 第 {i} 行与本次实验版本不一致")
        if i == 26:
            yield "P5", "17 加 26 等于多少？只输出阿拉伯数字，不加标点。", tools, "43"
        yield f"agent_rl:{i}", turns[1]["content"], tools, row["gt"][0]


def calculate(expr):
    # 不执行模型生成的代码。只接受本次三道题需要的运算。
    match = re.fullmatch(r"\s*([0-9]{1,10})\s*([+-])\s*([0-9]{1,10})\s*", str(expr))
    if not match:
        return {"error": "诊断计算器仅支持两个非负整数的加减"}
    a, op, b = match.groups()
    return {"result": str(int(a) + int(b) if op == "+" else int(a) - int(b))}


def mentions_gt(answer, gt):
    # 对应上游 validate_gt_in_text 的数字分支。命中可能只是提及，保留原文供复核。
    text = (answer or "").replace(",", "")
    values = re.findall(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)", text)
    return any(abs(float(v) - float(gt)) < 1e-6 for v in values)


def parse_calls(text):
    calls = []
    for raw in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        try:
            call = json.loads(raw)
            if not isinstance(call, dict):
                continue
            args = call.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
        except (ValueError, RecursionError):
            continue
        calls.append((str(call.get("name", "")), args if isinstance(args, dict) else {}))
    return calls


def rollout(tok, generate, question, tools):
    messages = [{"role": "user", "content": question}]
    if tools:
        messages.insert(0, {"role": "system", "content": "", "tools": json.dumps(tools, ensure_ascii=False)})

    def render(more=True):
        return tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                       add_generation_prompt=more, open_thinking=False)

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    prompt = encode(render())
    ids, mask, events = [], [], []
    answer = None
    for turn in range(3):
        new = generate(prompt + ids)
        eos = bool(new and new[-1] == tok.eos_token_id)
        text = tok.decode(new[:-1] if eos else new, skip_special_tokens=False)
        start = len(ids)
        ids.extend(new)
        mask.extend(int(t != tok.eos_token_id) for t in new)
        calls = parse_calls(text)
        events.append(dict(role="assistant", text=text, span=[start, len(ids)], eos=eos,
                           malformed=text.count("<tool_call>") != len(calls)
                           or text.count("</tool_call>") != len(calls)))
        if not eos:
            stop = "length"
            break
        if not calls:
            stop = "malformed" if events[-1]["malformed"] else "final"
            if stop == "final":
                answer = text.strip()
            break
        marker = f"<|observation_boundary_{turn}|>"
        assistant = {"role": "assistant", "content": text + marker}
        messages.append(assistant)
        observations = []
        for name, args in calls:
            result = (calculate(args.get("expression")) if tools and name == "calculate_math"
                      else {"error": "当前样本未提供此工具"})
            observations.append(dict(name=name, arguments=args, observation=result))
            messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
        # 只补新观察和下一轮的前缀，不能把已生成的 token 重新分词。
        rendered = render(more=turn < 2)
        assistant["content"] = text
        if rendered.count(marker) != 1:
            raise RuntimeError("模板未保留唯一的 assistant 边界")
        delta = encode(rendered.partition(marker)[2])
        if delta[:1] == [tok.eos_token_id]:
            delta = delta[1:]
        events.append(dict(role="tool", calls=observations, span=[len(ids), len(ids)+len(delta)]))
        ids.extend(delta)
        mask.extend([0] * len(delta))
    else:
        stop = "max_turns"
    return dict(question=question, tools=tools, prompt_ids=prompt, response_ids=ids,
                response_mask=mask, events=events, stop=stop, final=answer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("dataset/repro/full/agent_rl.jsonl"))
    p.add_argument("--weights", type=Path, default=Path("runs/sft_dense/out/sft_768.pth"))
    p.add_argument("--tokenizer", type=Path, default=Path("tokenizers/minimind"))
    p.add_argument("--out", type=Path, default=Path("results/agent_rollout"))
    args = p.parse_args()
    if sys.platform != "linux":
        p.error("请在 Linux GPU 节点运行")
    import torch
    import transformers
    from assembly_lab import MiniMindForCausalLM
    from sft_data import ChatEncoder
    if not torch.cuda.is_available():
        p.error("CUDA 不可用")
    cases = list(examples(args.data))
    enc = ChatEncoder(args.tokenizer)
    tok = enc.chat
    model = MiniMindForCausalLM()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval()
    settings = dict(do_sample=False, max_new_tokens=768, eos_token_id=tok.eos_token_id)

    @torch.inference_mode()
    def generate(tokens):
        x = torch.tensor([tokens], device="cuda")
        return model.generate(input_ids=x, **settings)[0, len(tokens):].tolist()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.weights.stem}_{stamp}.jsonl"
    meta = dict(weights=args.weights.name, weights_sha256=sha(args.weights), data_sha256=sha(args.data),
                script_sha256=sha(Path(__file__)), template_sha256=enc.template_hash,
                tokenizer_sha256=sha(args.tokenizer/"tokenizer.json"), generation=settings,
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__)
    print(out, meta)
    with out.open("x", encoding="utf8") as f:
        for label, q, tools, gt in cases:
            for mode, offered in [("direct", None), ("calculator", tools)]:
                print(f"\n[{label} / {mode}] {q}")
                trace = rollout(tok, generate, q, offered)
                for event in trace["events"]:
                    print(event["role"], event.get("text", event.get("calls")))
                exact = trace["final"] == gt
                hit = mentions_gt(trace["final"], gt)
                print(f"停止={trace['stop']} 参考={gt} 提及参考数值={hit} 纯数字严格匹配={exact}")
                record = dict(case=label, mode=mode, gt=gt, exact=exact, mentions_gt=hit, meta=meta, **trace)
                print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
    print(f"已保存 6 条轨迹到 {out}")


if __name__ == "__main__":
    main()
