"""在 Linux GPU 的实验目录与自训 Dense 对话。直接输入一行文字，/exit 退出。"""
import argparse
import sys
from pathlib import Path

WEIGHTS = {
    "sft": Path("runs/sft_dense/out/sft_768.pth"),
    "grpo": Path("runs/grpo_dense/out/grpo_768.pth"),
}
PROMPT_LIMIT = 768


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=WEIGHTS, default="grpo", help="默认使用 GRPO")
    p.add_argument("--history", type=int, default=2, help="保留的完整问答轮数，0 为单轮")
    p.add_argument("--max-new-tokens", type=int, help="普通模式默认 512，思考模式默认 1024")
    p.add_argument("--think", action="store_true", help="开启思考模式")
    p.add_argument("--ask", help="单次提问后退出，适合 Notebook")
    a = p.parse_args()
    if a.max_new_tokens is None:
        a.max_new_tokens = 1024 if a.think else 512
    if a.history < 0 or not 1 <= a.max_new_tokens <= 8192:
        p.error("历史轮数不能为负，生成上限请设为 1 至 8192")
    if a.ask is not None and not a.ask.strip():
        p.error("问题不能为空")
    return a


def prepare(tok, history, question, think):
    """按整轮删除最早的历史，不在角色标记中间截断。"""
    current = {"role": "user", "content": question}
    for start in range(0, len(history) + 1, 2):
        messages = history[start:] + [current]
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, open_thinking=think)
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) <= PROMPT_LIMIT:
            return messages, text, ids
    raise ValueError("当前问题加模板超过 768 token，请缩短问题。")


def respond(model, tok, ids, limit, think):
    import torch
    from transformers import TextStreamer

    x = torch.tensor([ids], device="cuda")
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    print("模型> ", end="", flush=True)
    if think:
        print("<think>")
    with torch.inference_mode():
        y = model.generate(inputs=x, attention_mask=torch.ones_like(x), streamer=streamer,
                           max_new_tokens=limit, do_sample=True, temperature=0.85,
                           top_p=0.95, top_k=50, repetition_penalty=1.0,
                           eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    new = y[0, len(ids):].tolist()
    if not new or new[-1] != tok.eos_token_id:
        print("[达到生成上限，本轮不加入历史]")
        return None
    text = tok.decode(new, skip_special_tokens=True)
    if think:
        if text.count("</think>") != 1:
            print("[思考未正常结束，本轮不加入历史]")
            return None
        text = text.split("</think>", 1)[1]
    if not text.strip():
        print("[没有最终回答，本轮不加入历史]")
        return None
    return text.strip()


def chat(model, tok, args):
    history = []
    show_template = False
    if args.ask is None:
        print("直接输入问题，每行一轮。/clear 清空历史，/template 查看下一次输入，/exit 退出。")
    while True:
        try:
            question = (args.ask if args.ask is not None else input("你> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if args.ask is None:
            if question == "/exit":
                return
            if question == "/clear":
                history.clear()
                show_template = False
                print("已清空历史。")
                continue
            if question == "/template":
                show_template = True
                print("下一轮将显示实际送入模型的提示文本。")
                continue
            if not question:
                continue
        try:
            messages, text, ids = prepare(tok, history, question, args.think)
        except ValueError as exc:
            if args.ask is not None:
                raise SystemExit(str(exc)) from exc
            print(exc)
            continue
        if len(messages) < len(history) + 1:
            print(f"[输入长度限制，本轮仅带入最近 {len(messages)//2} 轮历史]")
        if show_template:
            print(f"--- 输入模板，{len(ids)} token ---\n{text}--- 模板结束 ---")
            show_template = False
        try:
            answer = respond(model, tok, ids, args.max_new_tokens, args.think)
        except KeyboardInterrupt:
            print("\n[已停止生成，本轮不加入历史]")
            answer = None
        if args.ask is not None:
            return
        if answer and args.history:
            history = (messages + [{"role": "assistant", "content": answer}])[-2*args.history:]


def main():
    args = parse()
    if sys.platform != "linux":
        raise SystemExit("请在 Linux GPU 节点运行。")
    path = WEIGHTS[args.stage]
    if not path.is_file():
        raise SystemExit(f"缺少 {path}，请确认当前工作目录和权重。")
    import torch
    from assembly_lab import MiniMindForCausalLM
    from sft_data import ChatEncoder

    if not torch.cuda.is_available():
        raise SystemExit("当前环境无法使用 CUDA，请检查 GPU 分配与 PyTorch 环境。")
    tok = ChatEncoder(Path("tokenizers/minimind")).chat
    model = MiniMindForCausalLM()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.half().eval().cuda()
    print(f"MiniMind-3 Dense · {path.name} · 历史 {args.history} 轮 · 最多生成 {args.max_new_tokens} token")
    chat(model, tok, args)


if __name__ == "__main__":
    main()
