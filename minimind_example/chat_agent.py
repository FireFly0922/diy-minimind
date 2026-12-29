"""Linux GPU 终端与自训 Agent 对话。依赖同目录的 eval_agent.py，默认只保留内存中的历史。"""

import argparse
import json
import os
from pathlib import Path
import sys

import eval_agent as ev


HELP = """直接输入一句话，回车发送。工具在本地运行，天气、时间、汇率使用固定数据。
/fresh                  单独重问上一题，不带历史，不改原会话
/clear                  清空历史
/tools basic|all|off    计算器、天气、汇率 / 全部六种 / 关闭。切换时清空历史
/sample 或 /greedy       随机采样或贪心解码
/case 01 none           独立重跑评测题，历史可选 none、short1、long1、long3
/help 或 /exit           显示帮助或退出"""
BASIC = ("calculate_math", "get_current_weather", "get_exchange_rate")
PROMPT_CAP = 2500


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["agent", "sft"], default="agent")
    p.add_argument("--tools", choices=["basic", "all", "off"], default="basic")
    p.add_argument("--sample", action="store_true", help="自由对话采用随机采样，默认贪心")
    p.add_argument("--history", type=int, default=4, help="最多保留几轮完整问答，0 表示逐题独立")
    p.add_argument("--ask", help="单次问答，适合 Notebook")
    p.add_argument("--upstream", type=Path, default=Path("../minimind"))
    p.add_argument("--run", type=Path, default=Path("runs/agent_dense"))
    a = p.parse_args()
    if a.history < 0 or (a.ask is not None and not a.ask.strip()):
        p.error("历史轮数不能为负，问题不能为空")
    return a


def show_call(name, args, result):
    print(f"  调用 {name} {json.dumps(args,ensure_ascii=False)}")
    print(f"  返回 {json.dumps(result,ensure_ascii=False)}", flush=True)


def free_turn(api, tok, generate, tools, history, question, sample):
    """一轮用户问答包含全部工具调用与观察。超长时只按完整问答丢弃最旧历史。"""
    first = [{"role": "system", "content": ""}] if tools else []
    kept = history.copy()
    current = [dict(role="user", content=question)]
    names = {t["function"]["name"] for t in tools}

    def encode(text):
        return tok(text, add_special_tokens=False, truncation=False)["input_ids"]

    while True:
        prefix = first + [m for exchange in kept for m in exchange]
        ids = encode(ev.render(tok, prefix + current, tools))
        if len(ids) <= PROMPT_CAP:
            break
        if not kept:
            raise ValueError(f"问题加工具模板超过 {PROMPT_CAP} token，请缩短问题。")
        kept.pop(0)
    print(
        f"[带入 {len(kept)} 轮历史 · 输入 {len(ids)} token · {'采样' if sample else '贪心'} · 工具 {len(names)} 个]",
        flush=True,
    )
    if len(kept) < len(history):
        print(f"[已略去最早的 {len(history)-len(kept)} 轮]")
    for turn in range(ev.TURN_LIMIT):
        new = generate(ids, sample)
        text = tok.decode(new, skip_special_tokens=True)
        if not new or new[-1] != tok.eos_token_id:
            print("模型（截断）>", text)
            print("[达到生成上限，未执行本段调用，本轮不加入历史]")
            return None
        calls = api.parse_tool_calls(text)
        if (
            text.count("<tool_call>") != len(calls)
            or text.count("</tool_call>") != len(calls)
            or any(not c["name"] for c in calls)
        ):
            print("模型>", text)
            print("[调用格式异常，本轮不执行、不加入历史]")
            return None
        if not calls:
            if not text.strip():
                print("[没有最终回答，本轮不加入历史]")
                return None
            print("模型>", text.strip())
            current.append(dict(role="assistant", content=text))
            return kept + [current]
        if not tools:
            print("模型>", text)
            print("[工具已关闭，未执行调用，本轮不加入历史]")
            return None
        # 只有上游白名单内且本轮提供过的工具可以执行，保留所有观察供追问。
        assistant = dict(role="assistant", content=text)
        current.append(assistant)
        for c in calls:
            result = api.execute_tool(c["name"], c["arguments"], names)
            try:
                obs = json.dumps(result, ensure_ascii=False, allow_nan=False)
                if len(obs) > 2048:
                    raise ValueError
            except (ValueError, OverflowError, RecursionError):
                result = {"error": "结果无效或过长"}
                obs = json.dumps(result, ensure_ascii=False)
            show_call(c["name"], c["arguments"], result)
            current.append(dict(role="tool", content=obs))
        if turn + 1 == ev.TURN_LIMIT:
            print("[已达三轮生成上限，仍在调用工具，本轮不加入历史]")
            return None
        # 与评测共用对话模板，追加工具观察，不重新切分模型已生成的 token。
        marker = f"<|chat_boundary_{turn}|>"
        assistant["content"] = text + marker
        marked = ev.render(tok, prefix + current, tools)
        assistant["content"] = text
        if marked.count(marker) != 1:
            raise ValueError("无法定位工具观察的边界，本轮未保留。")
        extra = encode(marked.partition(marker)[2])
        if extra[:1] == [tok.eos_token_id]:
            extra = extra[1:]
        ids = ids + new + extra


def replay(cmd, plan, api, tok, generate):
    parts = cmd.split()
    if len(parts) != 3 or parts[-1] not in ev.MODES or not parts[1].isascii() or not parts[1].isdigit():
        raise ValueError("示例 /case 01 none 或 /case 01 long3")
    case = next((c for c in plan["cases"] if c["id"] == parts[1].zfill(2)), None)
    if case is None:
        raise ValueError("题号范围为 01 到 48")
    tools = [plan["schema"][n] for n in case["tools"]]
    print(f"[独立评测 · 贪心 · {parts[2]} · {', '.join(case['tools'])}] {case['question']}", flush=True)
    result = ev.run_one(api, tok, lambda ids: generate(ids, False), case, parts[2], tools)
    for event in result["turns"]:
        if event["text"].strip():
            print("模型>", event["text"])
        for c in event["calls"]:
            show_call(c["name"], c["arguments"], c["result"])
    print(
        "输入 token",
        result["prompt_tokens"],
        "结束原因",
        result["stop"],
        "联合通过",
        result["scores"]["success"],
    )


def chat(args, plan, api, tok, generate):
    history = []
    last = None
    if args.ask is None:
        print(HELP)
    while True:
        try:
            q = (args.ask if args.ask is not None else input("你> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        try:
            fresh = False
            if args.ask is None and q.startswith("/"):
                if q == "/exit":
                    return
                if q == "/clear":
                    history, last = [], None
                    print("已清空。")
                    continue
                if q in ("/sample", "/greedy"):
                    args.sample = q == "/sample"
                    print("解码设为", q[1:])
                    continue
                if q in ("/tools basic", "/tools all", "/tools off"):
                    mode = q.split()[1]
                    if mode != args.tools:
                        history, last = [], None
                        args.tools = mode
                        print("已清空原有历史。")
                    print("工具模式", mode)
                    continue
                if q.startswith("/case"):
                    replay(q, plan, api, tok, generate)
                    continue
                if q != "/fresh":
                    print(HELP)
                    continue
                if last is None:
                    print("请先输入一个问题。")
                    continue
                fresh = True
                q = last
                print("独立提问>", q)
            names = {"basic": BASIC, "all": ev.NAMES, "off": ()}[args.tools]
            tools = [plan["schema"][n] for n in names]
            if not fresh:
                last = q
            updated = free_turn(api, tok, generate, tools, [] if fresh else history, q, args.sample)
            if updated and not fresh:
                history = updated[-args.history :] if args.history else []
        except KeyboardInterrupt:
            print("\n[本轮已停止]")
        except ValueError as exc:
            if args.ask is not None:
                raise SystemExit(str(exc))
            print(exc)
        if args.ask is not None:
            return


def main():
    a = parse()
    if sys.platform != "linux":
        raise SystemExit("请在 Linux GPU 节点启动。")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    plan, api, tok, weights = ev.prepare(a.upstream, a.run)
    import torch
    from assembly_lab import MiniMindForCausalLM

    if not torch.cuda.is_available():
        raise SystemExit("需要已分配的 CUDA GPU。")
    stage = "Agent" if a.stage == "agent" else "SFT"
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MiniMindForCausalLM()
    model.load_state_dict(torch.load(weights[stage], map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def generate(ids, sample=False):
        if len(ids) + ev.LIMIT > model.config.max_position_embeddings:
            raise ValueError("上下文超过模型容量，本轮未保留。")
        x = torch.tensor([ids], device="cuda")
        opt = dict(temperature=0.85, top_p=0.95, top_k=50) if sample else {}
        y = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            do_sample=sample,
            max_new_tokens=ev.LIMIT,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            **opt,
        )
        return y[0, len(ids) :].tolist()

    print(f"MiniMind-3 Dense · {stage} · {weights[stage].name} · SHA-256 {plan['weights'][stage][:12]}")
    chat(a, plan, api, tok, generate)


if __name__ == "__main__":
    main()
