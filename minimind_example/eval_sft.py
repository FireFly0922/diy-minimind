"""用相同的解码参数，分开观察权重变化和输入格式变化。仅在 Linux GPU 上生成。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

# 与 results/base_continuations.json 保持一致。服务器不必另传旧答案。
PROMPTS = [
    "人工智能是一门", "中国的首都是", "春天来了，",
    "深度学习的基本原理是", "请介绍一下你自己。", "为什么天空是蓝色的？",
]
GENERATION = dict(max_new_tokens=80, do_sample=False, eos_token_id=2)
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "查询指定城市的天气",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}


def user(text):
    return {"role": "user", "content": text}


# 固定小题只用于定位现象。多轮题固定前文，工具题只检查生成的调用，不执行。
PROBES = [
    ("fact", [user("中国的首都是哪里？只输出城市名，不加标点。")], "北京"),
    ("format", [user("请只回复两个字：收到。不要加标点。")], "收到"),
    ("math", [user("17 加 26 等于多少？只输出阿拉伯数字，不加标点。")], "43"),
    ("history", [user("请记住我的代号是蓝鲸。"),
                 {"role": "assistant", "content": "好的，我记住了。"},
                 user("我的代号是什么？只输出代号，不加标点。")], "蓝鲸"),
    ("tool", [user("请调用天气工具查询杭州的天气，只输出一次工具调用。")],
     {"name": "get_weather", "arguments": {"city": "杭州"}}),
]


def matches(text, expected):
    if isinstance(expected, str):
        return text.strip() == expected
    call = re.fullmatch(r"\s*<tool_call>(.*?)</tool_call>\s*", text, flags=re.S)
    if not call:
        return False
    try:
        return json.loads(call[1]) == expected
    except json.JSONDecodeError:
        return False


def chat_input(enc, messages, tools=None):
    text = enc.chat.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = enc.ids(text)  # 模板已包含角色标记，不再手动添加 BOS。
    prefix = enc.header + enc.empty
    if ids[-len(prefix):] != prefix:
        raise ValueError("推理前缀与 SFT 监督起点不一致")
    return {"rendered": text, "input_ids": ids}


def build_cases(enc):
    cases = []
    for i, prompt in enumerate(PROMPTS, 1):
        raw_ids = [1] + enc.tok.encode(prompt, add_special_tokens=False).ids
        cases.append(dict(id=f"{i:02}", prompt=prompt,
                          raw={"input_ids": raw_ids}, chat=chat_input(enc, [user(prompt)])))
    for name, messages, expected in PROBES:
        tools = [WEATHER] if name == "tool" else None
        cases.append(dict(id=name, prompt=messages[-1]["content"], expected=expected,
                          chat=chat_input(enc, messages, tools)))
    return cases


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def generate(model, tok, ids):
    import torch
    x = torch.tensor([ids], device="cuda")  # [1, L]
    y = model.generate(input_ids=x, **GENERATION)
    new = y[0, len(ids):].tolist()  # 手写 generate 返回输入和输出，只取新增部分。
    eos = bool(new and new[-1] == GENERATION["eos_token_id"])
    # 保留意外生成的角色标记，避免清洗后把格式错误误判为正确。
    text = tok.decode(new[:-1] if eos else new, skip_special_tokens=False)
    return dict(text=text, generated_ids=new, ended_with_eos=eos)


def evaluate(stage, model, enc, cases, settings, path, digest):
    replay = dict(stage=stage, source="eval_sft.py", weights=path.name,
                  weights_sha256=digest, settings=settings, samples=[])
    for case in cases:
        for mode in ("raw", "chat"):
            if mode not in case:
                continue
            out = generate(model, enc.tok, case[mode]["input_ids"])
            case[mode][stage] = out
            if mode == "raw":
                ids = out["generated_ids"]
                # 保持旧 Notebook 的显示口径。原样解码另存到完整对照记录。
                replay["samples"].append(dict(id=case["id"], prompt=case["prompt"],
                    completion=enc.tok.decode(ids, skip_special_tokens=True),
                    generated_ids=ids, ended_with_eos=out["ended_with_eos"]))
            elif "expected" in case:
                out["match"] = matches(out["text"], case["expected"])
    return replay


def display(cases):
    for case in cases:
        if case["id"] not in ("02", "06") and "expected" not in case:
            continue
        print(f'\n[{case["id"]}] {case["prompt"]}')
        for mode in ("raw", "chat"):
            if mode not in case:
                continue
            for stage in ("Base", "SFT"):
                out = case[mode][stage]
                stop = "EOS" if out["ended_with_eos"] else "长度上限"
                check = ""
                if "match" in out:
                    check = " 匹配" if out["match"] else " 未匹配"
                print(f'{stage:4} {mode:4} [{stop}{check}] {out["text"]!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/pretrain_dense/out/pretrain_768.pth"))
    p.add_argument("--sft-dir", type=Path, default=Path("runs/sft_dense"))
    p.add_argument("--tokenizer-dir", type=Path, default=Path("tokenizers/minimind"))
    p.add_argument("--output-dir", type=Path, default=Path("results/sft_eval"),
                   help="使用新目录，避免覆盖已有记录")
    a = p.parse_args()
    if a.output_dir.exists():
        p.error("结果目录已存在，请用 --output-dir 指定新目录")
    import torch
    import transformers
    from assembly_lab import MiniMindForCausalLM
    from sft_data import BASE_TOKENIZER, ChatEncoder

    if not torch.cuda.is_available():
        p.error("请在已分配 GPU 的节点运行")
    config = json.loads((a.sft_dir / "config.json").read_text(encoding="utf-8"))
    paths = {"Base": a.base, "SFT": a.sft_dir / "out/sft_768.pth"}
    hashes = {stage: sha256(path) for stage, path in paths.items()}
    if hashes["Base"] != config["base"]["sha256"] or hashes["Base"] == hashes["SFT"]:
        raise ValueError("请检查 Base 是否为 SFT 初始化权重，以及两个文件是否相同")
    enc = ChatEncoder(a.tokenizer_dir)
    if (enc.template_hash != config["data"]["chat_template_sha256"] or
            BASE_TOKENIZER != config["data"]["tokenizer_sha256"]):
        raise ValueError("分词器或聊天模板与 SFT 配置不同")
    settings = dict(tokenizer_sha256=BASE_TOKENIZER, input_format="raw_prefix",
                    bos_token_id=1, generation=GENERATION)
    cases = build_cases(enc)
    report = dict(generation=GENERATION, open_thinking=False, tokenizer_sha256=BASE_TOKENIZER,
                  chat_template_sha256=enc.template_hash, weights_sha256=hashes,
                  script_sha256=sha256(Path(__file__)), torch=torch.__version__,
                  transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                  cases=cases, seconds={})
    files = {"Base": "base_replay.json", "SFT": "sft_continuations.json"}
    outputs = {"sft_comparison.json": report}
    for stage, path in paths.items():
        print(f"评测 {stage}，加载 {path.name}", flush=True)
        model = MiniMindForCausalLM()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.cuda().eval()
        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs[files[stage]] = evaluate(stage, model, enc, cases, settings, path, hashes[stage])
        report["seconds"][stage] = round(time.perf_counter() - t0, 2)
        del model

    a.output_dir.mkdir(parents=True, exist_ok=False)
    for name, record in outputs.items():
        with (a.output_dir / name).open("x", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
            f.write("\n")
    display(cases)
    print("\n完整对照与两份原始续写已保存到", a.output_dir)


if __name__ == "__main__":
    main()
