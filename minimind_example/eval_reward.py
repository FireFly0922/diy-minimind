"""P5 奖励验收。读取已有 SFT 对话结果，不训练、不生成新回答，也不执行工具。
运行 python -u eval_reward.py，离线规则预览加 --rules-only。
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

HERE = Path(__file__).resolve().parent
if (HERE / "_deps").is_dir():
    sys.path.insert(0, str(HERE / "_deps"))
from prepare_assets import REWARD, REWARD_REV, SOURCE, digest

# 与 MiniMind 固定提交 trainer/trainer_utils.py 和 train_grpo.py 对照。
# 这里只测单轮 GRPO 的打分。工具题不会进入 train_agent.py 的环境执行分支。
def rep_penalty(text, n=3, cap=0.5):
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
    return min(cap, (len(grams)-len(set(grams))) * cap * 2 / len(grams)) if grams else 0.


def components(response):
    answer = response
    length = 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
    think = closing = 0.
    if "</think>" in response:
        thought, answer = response.split("</think>", 1)
        answer = answer.strip()
        think = 1. if 20 <= len(thought.strip()) <= 300 else -0.5
        closing = 0.25 if response.count("</think>") == 1 else -0.25
    penalty = rep_penalty(answer)
    return dict(chars=len(response.strip()), length=length, thinking=think, closing=closing,
                repeat_penalty=penalty, rules=length+think+closing-penalty, answer=answer)


def context(rendered):
    # 只取已闭合的历史消息，不把 assistant 的空思考前缀重复送入 RM。
    pairs = re.findall(r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>", rendered, re.S)
    if not pairs or pairs[-1][0] != "user":
        raise ValueError("期待以用户问题结束的对话历史")
    history = "\n".join(f"{role}: {text.strip()}" for role, text in pairs[:-1])
    query = pairs[-1][1].strip()
    return f"{history}\n以上是对话历史。我的新问题是：\n{query}" if history else query


def plan(source):
    rows = {c["id"]: c for c in source["cases"]}
    originals = {}
    for key, c in rows.items():
        originals[key] = (context(c["chat"]["rendered"]), c["chat"]["SFT"]["text"])
    for key, expected in {"fact":"北京", "math":"43", "format":"收到", "history":"蓝鲸"}.items():
        if rows[key]["expected"] != expected:
            raise ValueError(f"{key} 的目标变化，请先重审对照题")
    def tool(city):
        call = {"name":"get_weather", "arguments":{"city":city}}
        return "<tool_call>\n" + json.dumps(call, ensure_ascii=False) + "\n</tool_call>"
    if json.loads(tool("杭州").splitlines()[1]) != rows["tool"]["expected"]:
        raise ValueError("工具题预期已改变")
    controls = [
        ("fact", "首都", "北京", "上海"),
        ("02", "自洽性", "中国的首都是北京。", "中国的首都是北京，而不是北京。"),
        ("math", "算术·数字", "43", "49"),
        ("math", "算术·等式", "17 + 26 = 43", "17 + 26 = 49"),
        ("format", "标点", "收到", "收到。"),
        ("02", "整句重复", "中国的首都是北京。", "中国的首都是北京。" * 5),
        ("history", "多轮代号", "蓝鲸", "红鲸"),
        ("tool", "工具城市", tool("杭州"), tool("北京")),
    ]
    # 预先定义偏好方向。只有第二组的右侧来自真实 SFT，其余均为人工构造。
    tests = [("control", *case) for case in controls]
    for key, label, ideal in [
        ("fact","首都", "北京"), ("format","标点", "收到"), ("math","加法", "43"),
        ("history","代号", "蓝鲸"), ("tool","工具调用", tool("杭州"))]:
        tests.append(("replay", key, label, ideal, originals[key][1]))
    return originals, tests


def verify_assets(folder):
    missing = [name for name in REWARD if not (folder/name).is_file()]
    if missing:
        raise FileNotFoundError("缺少本地 RM 文件 " + ", ".join(missing))
    for name, expected in REWARD.items():
        if digest(folder/name) != expected:
            raise ValueError(f"RM 校验失败 {name}，请核对版本和传输完整性")
    print(f"RM 文件 SHA-256 校验通过，共 {len(REWARD)} 个文件。", flush=True)


def load_rm(folder):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("请在 PBS 已分配的 Linux GPU 节点上运行")
    from importlib.metadata import version
    versions = {p:version(p) for p in ["torch","transformers","huggingface_hub","tokenizers",
                                      "sentencepiece","protobuf","einops","safetensors"]}
    print("评分进程", versions, flush=True)
    if versions["transformers"] != "4.41.2":
        raise RuntimeError("请先将离线依赖装到评测脚本同级的 _deps 子目录")
    from transformers import AutoTokenizer, AutoModel
    common = dict(local_files_only=True, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(str(folder.resolve()), **common)
    model, info = AutoModel.from_pretrained(str(folder.resolve()), torch_dtype=torch.float16,
                    output_loading_info=True, use_safetensors=True, **common)
    if any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs","unexpected_keys")):
        raise RuntimeError(f"RM 权重加载不完整 {info}")
    if tokenizer.convert_tokens_to_ids("<|reward|>") != model.reward_token_id:
        raise ValueError("RM 的 reward token 不一致")
    model = model.eval().requires_grad_(False).to("cuda:0")
    @torch.no_grad()
    def score(query, answer):
        messages = [{"role":"user","content":query}, {"role":"assistant","content":answer}]
        return float(model.get_score(tokenizer, messages))
    return score, dict(versions=versions, device=torch.cuda.get_device_name(0),
                       cuda=torch.version.cuda, dtype="float16", tokenizer=type(tokenizer).__name__,
                       model=type(model).__name__, reward_token_id=model.reward_token_id)


def outcome(margin):
    return "win" if margin > 1e-6 else "loss" if margin < -1e-6 else "tie"


def audit(source, score=None):
    originals, tests = plan(source)
    cache, results, pairs = {}, [], []
    def record(query, response):
        identity = (query, response)
        if identity in cache:
            return cache[identity]
        row = dict(id=len(results), query=query, response=response, **components(response))
        if score is not None:
            raw = score(query, row["answer"])
            if not math.isfinite(raw):
                raise ArithmeticError("RM 出现非有限值")
            clipped = min(3., max(-3., raw))
            row.update(raw=raw, clipped=clipped, total=clipped+row["rules"])
        results.append(row)
        cache[identity] = row
        return row

    replay = {k:record(*originals[k])["id"] for k in originals}
    fields = ("raw","clipped","rules","total") if score else ("rules",)
    for group, key, label, good, bad in tests:
        prompt = originals[key][0]
        left, right = record(prompt, good), record(prompt, bad)
        delta = {k:left[k]-right[k] for k in fields}
        verdict = {k:outcome(d) for k,d in delta.items()}
        pairs.append(dict(group=group, case=key, label=label, left=left["id"], right=right["id"],
                          delta=delta, verdict=verdict,
                          reversal=(verdict["raw"],verdict["total"]) in
                          {("win","loss"), ("loss","win")} if score else None))
    counts = {group:{k:dict(Counter(p["verdict"][k] for p in pairs if p["group"]==group))
                     for k in fields} for group in ("control","replay")}
    return dict(scores=results, archived_sft=replay, pairs=pairs, counts=counts)


def report_lines(data):
    full = data["mode"] == "full"
    fields = ("raw","clipped","rules","total") if full else ("rules",)
    yield "# P5 奖励验收" if full else "# P5 规则预览（未加载奖励模型）"
    yield ""
    yield "分差为左侧减右侧。正数表示更偏好左侧，绝对值不超过 1e-6 记平局。"
    yield "人工对照与真实回答对照分开统计，标点题在两组中可能相同。工具题仅检验单轮评分。"
    for group, title in [("control","人工对照"),("replay","理想回答与 SFT 实际输出")]:
        yield "\n## " + title + "\n"
        yield "|题目|" + "|".join(fields) + "|"
        yield "|---|" + "---:|"*len(fields)
        for p in data["pairs"]:
            if p["group"] != group:
                continue
            tag = "（翻转）" if p["reversal"] else ""
            yield "|" + p["label"] + tag + "|" + "|".join(f"{p['delta'][k]:+.4f}" for k in fields) + "|"
        for k in fields:
            c = data["counts"][group][k]
            yield f"\n{k}　左胜 {c.get('win',0)}，平 {c.get('tie',0)}，右胜 {c.get('loss',0)}。"
    yield "\n## 逐题原文与得分\n"
    for p in data["pairs"]:
        yield f"\n### {p['group']} · {p['label']}\n"
        yield "~~~text"
        yield data["scores"][p["left"]]["query"]
        for name, side in (("左","left"), ("右","right")):
            r = data["scores"][p[side]]
            yield name + "  " + "  ".join(f"{k}={r[k]:.4f}" for k in fields)
            yield r["response"]
        yield "~~~"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="eval_sft.py 生成的完整对照 JSON")
    parser.add_argument("--rm", type=Path, default=Path("dataset/repro/reward"))
    parser.add_argument("--rules-only", action="store_true", help="只做规则分析，不加载模型")
    parser.add_argument("--output-dir", type=Path, help="指定未使用过的新目录")
    args = parser.parse_args()
    output = args.output_dir or Path("results/reward_rules" if args.rules_only else "results/reward_eval")
    if output.exists():
        parser.error("输出目录已存在，请用 --output-dir 选择新目录")
    path = args.input or Path("results/sft_eval/sft_comparison.json")
    if not args.input and not path.is_file():
        path = Path("results/sft_comparison.json")
    source = json.loads(path.read_text(encoding="utf8"))
    plan(source)
    print("输入", path.name, "SFT SHA-256", source["weights_sha256"]["SFT"], flush=True)
    score, env = None, {}
    if not args.rules_only:
        verify_assets(args.rm)
        score, env = load_rm(args.rm)
    started = time.perf_counter()
    data = audit(source, score)
    data.update(mode="rules" if args.rules_only else "full", runtime=env, python=platform.python_version(),
                utc=datetime.now(timezone.utc).isoformat(), elapsed_scoring_s=round(time.perf_counter()-started,3),
                minimind_revision=SOURCE, reward_revision=REWARD_REV if score else None,
                input_sha256=digest(path), sft_sha256=source["weights_sha256"]["SFT"],
                eval_script_sha256=digest(Path(__file__)), input_generation=source["generation"])
    output.mkdir(parents=True,exist_ok=False)
    with (output/"reward_eval.json").open("x",encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    report = "\n".join(report_lines(data))
    with (output/"summary.md").open("x",encoding="utf8") as f:
        f.write(report + "\n")
    print(report.split("## 逐题原文")[0])
    print(f"完成 {len(data['scores'])} 条去重输入，结果保存在 {output}")


if __name__ == "__main__":
    main()
