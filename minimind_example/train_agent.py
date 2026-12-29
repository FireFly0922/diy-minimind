"""P6 单卡 MiniMind-3 Dense。python -u train_agent.py --plan / --resume。
固定版 MiniMind 负责数据、工具、逐轮采样、旧策略概率及奖励。这里衔接自训
Dense、独立 RM 进程、CISPO、训练记录与恢复。Linux GPU 才能启动正式训练。
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

from train_grpo import append, receive, save_atomic, sha

REV = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
SOURCES = {
    "trainer/train_agent.py": "e0f26eaff2cb4774b3b97d0ff69315cc803fbdb3ac376f4d242a93d2622b7fc8",
    "trainer/trainer_utils.py": "098690fa8e1fd2925815962376cfb80b7f46aea887a7f466c478ea72884576e2",
    "trainer/rollout_engine.py": "04ccde11243c17e992f1d7b1fc11483e437b20a1404099c3ccd9cff5850a8502",
    "dataset/lm_dataset.py": "7e6eb82f760d2e7db3cfbc60a74bed9a179b7d8667fd8b49e4a3c010391707ab",
    "model/model_minimind.py": "333fd29bf3b25009542fad58a304b00a214fbadc0a379b669e1130e68d1cae53",
}
DATA = Path("dataset/repro/full/agent_rl.jsonl")
DATA_SHA = "cb96bcc8096aecc5eccaab858f75d5ace1dc22da2302c2230457e29744a761ab"
SFT = Path("runs/sft_dense/out/sft_768.pth")
SFT_META = Path("runs/sft_dense/config.json")
RM = Path("dataset/repro/reward")
SCORER = Path("p5_reward")
TOK = Path("tokenizers/minimind")


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=Path("../minimind"))
    p.add_argument("--run-dir", type=Path, default=Path("runs/agent_dense"))
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--stop-after-hours", type=float, help="本次进程的保存退出时限")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="只读校验资产和完整训练预算")
    mode.add_argument("--resume", action="store_true", help="从本实验的 resume.pth 继续")
    a = p.parse_args()
    if a.save_every < 1 or (a.stop_after_hours is not None and not 0 < a.stop_after_hours < math.inf):
        p.error("保存间隔和时限必须为正")
    return a


def verify_upstream(root):
    for name, expected in SOURCES.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"请用 --upstream 指向 MiniMind {REV}，缺失或不匹配的文件为 {path}")


def preflight(a):
    verify_upstream(a.upstream)
    files = [Path(__file__), Path("train_grpo.py"), Path("assembly_lab.py"), Path("Tiny_transformer.py"),
             Path("RotaryEmbedding.py"), Path("sft_data.py"), Path("pretrain_data.py"),
             SFT_META, SCORER/"eval_reward.py", SCORER/"prepare_assets.py",
             TOK/"tokenizer.json", TOK/"tokenizer_config.json"]
    required = files + [SFT, DATA, RM/"config.json", SCORER/"_deps"/"transformers"/"__init__.py"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("请在实验目录检查 " + ", ".join(missing))
    for name in ("model.safetensors.index.json", "model-00001-of-00002.safetensors",
                 "model-00002-of-00002.safetensors"):
        if not (RM/name).is_file():
            raise FileNotFoundError(f"奖励模型缺少 {RM/name}")
    if sha(DATA) != DATA_SHA:
        raise ValueError("agent_rl.jsonl 与已审计的正式数据不同")
    with DATA.open("rb") as stream:
        count = sum(1 for _ in stream)
    if count != 39988:
        raise ValueError(f"样本数异常 {count}")
    digest = sha(SFT)
    previous = Path("runs/grpo_dense/config.json")
    if previous.is_file() and json.loads(previous.read_text(encoding="utf8"))["sft_sha256"] != digest:
        raise ValueError("SFT 权重与 GRPO 初始化权重不同")
    cfg = dict(upstream=REV, sources=SOURCES, data_sha256=DATA_SHA, sft_sha256=digest,
               files={p.name:sha(p) for p in files}, samples=count, epochs=1, seed=42,
               batch_size=2, num_generations=4, max_turns=3, max_gen_len=768, max_total_len=2500,
               thinking_ratio=.1, temperature=.8, top_p=.85, top_k=50, dtype="bfloat16",
               loss_type="cispo", epsilon_high=5., beta=.1, lr=3e-7, grad_clip=1.,
               total_steps=count//2, total_responses=count*4, accumulation_steps=1)
    print(f"CISPO | SFT {digest[:12]} | {count} prompts | G=4 | {cfg['total_steps']} steps | "
          f"{cfg['total_responses']} trajectories | {a.run_dir}", flush=True)
    return cfg


def rm_worker(pipe):
    # spawn 子进程专用 Transformers 4.41.2。只返回原始 RM 分，P5 的规则不进入 P6。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        sys.path.insert(0, str(SCORER.resolve()))
        import eval_reward as rm
        rm.verify_assets(RM)
        score, env = rm.load_rm(RM)
        pipe.send(("ok", dict(**env, revision=rm.REWARD_REV)))
        while True:
            pair = pipe.recv()
            if pair is None:
                break
            value = score(*pair)
            if not math.isfinite(value):
                raise ArithmeticError("RM 返回非有限值")
            pipe.send(("ok", value))
    except EOFError:
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Reward:
    """实现上游 LMForRewardModel.get_score 的消息拼接及裁剪。"""
    def __init__(self, pipe):
        self.pipe = pipe
        self.calls = 0

    def get_score(self, messages, response):
        history = "\n".join(f"{m['role']}: {m['content']}" for m in messages[:-1])
        query = messages[-1]["content"] if messages else ""
        if history:
            query = f"{history}\n以上是对话历史。我的新问题是：\n{query}"
        self.pipe.send((query, response))
        self.calls += 1
        return max(-3., min(3., receive(self.pipe)))


def collect(api, engine, tok, batch, cfg):
    # 与上游 rollout_batch 顺序一致，保留 rollout_single 修改过的消息以复查工具观察。
    traces = []
    for index, row in batch:
        for _ in range(cfg["num_generations"]):
            history = [dict(m) for m in row["messages"]]
            result = api.rollout_single(engine, tok, history, row["tools"], max_turns=cfg["max_turns"],
                                        max_new_tokens=cfg["max_gen_len"], thinking_ratio=cfg["thinking_ratio"])
            answer, _, prompt, response, mask, old, turns, unfinished = result
            if not prompt or not response or not len(response) == len(mask) == len(old):
                raise ValueError(f"第 {index+1} 行的轨迹长度不一致")
            added = history[len(row["messages"]):]
            if not unfinished:
                added.append({"role":"assistant", "content":answer})
            stop = "max_turns" if unfinished else ("eos" if response[-1] == tok.eos_token_id else "length")
            traces.append(dict(line=index+1, prompt=prompt, response=response, mask=mask, old=old,
                               answer=answer, turns=turns, messages=added, stop=stop))
    return traces


def pack(t, limit):
    # old[j] 对应 response[j]。左截断以后，序列首 token 没有可用于预测它的 logits。
    ids = t["prompt"] + t["response"]
    mask = [0] * len(t["prompt"]) + t["mask"]
    old = [0.] * (len(t["prompt"])-1) + t["old"]
    return ids[-limit:], mask[-limit:], old[-(limit-1):]


def batch_tensors(torch, traces, limit, pad):
    rows = [pack(t, limit) for t in traces]
    lengths = torch.tensor([len(r[0]) for r in rows], device="cuda")
    size = max(len(r[0]) for r in rows)
    ids = torch.tensor([x+[pad]*(size-len(x)) for x,_,_ in rows], device="cuda")
    mask = torch.tensor([m[1:]+[0]*(size-len(m)) for _,m,_ in rows], device="cuda", dtype=torch.bool)
    old = torch.tensor([o+[0.]*(size-1-len(o)) for _,_,o in rows], device="cuda", dtype=torch.float32)
    attention = (torch.arange(size, device="cuda")[None, :] < lengths[:, None]).long()
    return ids, attention, mask, old


def objective(lp, old, ref, rewards, mask, cfg):
    # 本节对应上游 train_agent.py 的组内优势、单侧截断 CISPO 与逐轨迹平均。
    sd = rewards.std(1, unbiased=False, keepdim=True)
    adv = ((rewards-rewards.mean(1, keepdim=True))/(sd+1e-4)).reshape(-1, 1).detach()
    ratio = (lp.detach()-old).exp()
    weight = ratio.clamp(max=cfg["epsilon_high"])
    delta = ref - lp
    kl = delta.expm1() - delta
    term = -weight * adv * lp + cfg["beta"] * kl
    count = mask.sum(1)
    valid = count > 0
    loss = ((term*mask).sum(1)/count.clamp(min=1))[valid].sum()/valid.sum().clamp(min=1)
    return loss, adv.flatten(), sd.flatten(), ratio[mask], kl.detach()[mask]


def update(api, torch, engine, tok, batch, rm, actor, ref, optimizer, scheduler, cfg, step):
    # 每步重新设种子，恢复训练时按相同的 step 取样。
    random.seed(cfg["seed"]+step)
    torch.manual_seed(cfg["seed"]+step)
    start = time.monotonic()
    actor.eval()
    with torch.no_grad():
        traces = collect(api, engine, tok, batch, cfg)
    sampled = time.monotonic()
    rows = [r for _,r in batch]
    prompts = [tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False,
                                       add_generation_prompt=True) for r in rows]
    rm.calls = 0
    rewards = api.calculate_rewards(
        prompts, [t["answer"] for t in traces], [r["gt"] for r in rows], [r["tools"] for r in rows],
        cfg["num_generations"], reward_model=rm, turn_outputs_batch=[t["turns"] for t in traces],
        unfinished_batch=[t["stop"] == "max_turns" for t in traces]).view(len(batch), -1)
    ids, attention, mask, old = batch_tensors(torch, traces, cfg["max_total_len"], tok.pad_token_id)
    if not mask.any().item():
        raise RuntimeError(f"step {step} 所有轨迹都没有可优化动作，请检查分词与掩码")
    with torch.no_grad():
        ref_lp = api.compute_per_token_logps(ref, ids, ids.size(1)-1, attention_mask=attention).float()
    scored = time.monotonic()
    actor.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = actor(ids, attention_mask=attention).logits[:, :-1]
        lp = z.float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    loss, adv, sd, ratio, kl = objective(lp, old, ref_lp, rewards, mask, cfg)
    if not torch.isfinite(loss).item() or not torch.isfinite(ratio).all().item():
        raise ArithmeticError(f"step {step} 的损失或概率比非有限")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    lr = optimizer.param_groups[0]["lr"]
    probe = actor.model.layers[0].self_attn.q_proj.weight
    before = probe.detach().clone() if step == 1 else None
    optimizer.step()
    scheduler.step()
    torch.cuda.synchronize()
    for t, value, a in zip(traces, rewards.flatten().tolist(), adv.tolist()):
        t.update(reward=value, advantage=a)
    observations = [m for t in traces for m in t["messages"] if m["role"] == "tool"]
    metrics = dict(lr=lr, loss=loss.item(), grad_norm=norm.item(), reward=rewards.mean().item(),
                   group_std=sd.mean().item(), active=(sd>0).float().mean().item(),
                   kl_penalty=kl.mean().item(), ratio_mean=ratio.mean().item(),
                   clip_fraction=(ratio>cfg["epsilon_high"]).float().mean().item(),
                   tokens=mask.sum().item(), responses=len(traces), rm_scored=rm.calls,
                   tool_prompts=sum(bool(r["tools"]) for r in rows), calls=len(observations),
                   tool_errors=sum(m["content"].startswith('{"error":') for m in observations),
                   max_turns=sum(t["stop"]=="max_turns" for t in traces),
                   length_stops=sum(t["stop"]=="length" for t in traces),
                   left_truncated=sum(len(t["prompt"])+len(t["response"])>cfg["max_total_len"] for t in traces),
                   rollout_s=sampled-start, reward_ref_s=scored-sampled, update_s=time.monotonic()-scored,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    if before is not None:
        metrics["q_update_max"] = (probe.detach()-before).abs().max().item()
    return metrics, traces


def load_api(root):
    sys.path.insert(0, str(root.resolve()))
    from trainer import train_agent as api
    from trainer.rollout_engine import TorchRolloutEngine
    for path in SOURCES:
        module = sys.modules[path[:-3].replace("/", ".")]
        if Path(module.__file__).resolve() != (root/path).resolve():
            raise ImportError(f"上游模块路径冲突 {path}")
    return api, TorchRolloutEngine


def train(a, cfg):
    if sys.platform != "linux":
        raise RuntimeError("正式训练需要 Linux CUDA GPU")
    import fcntl
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    api, Engine = load_api(a.upstream)
    import torch
    import transformers
    from assembly_lab import MiniMindForCausalLM
    from sft_data import ChatEncoder
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA GPU")
    run = a.run_dir
    config, ckpt, final = run/"config.json", run/"checkpoints/resume.pth", run/"out/agent_768.pth"
    total = cfg["total_steps"]
    if a.resume:
        if not ckpt.is_file():
            raise FileNotFoundError(f"无法恢复，缺少 {ckpt}")
        if json.loads(config.read_text(encoding="utf8")) != cfg:
            raise ValueError("代码、输入或配置变化，请核对 config.json")
    elif run.exists():
        raise FileExistsError(f"{run} 已存在。继续训练用 --resume，独立实验请用新 --run-dir")
    enc = ChatEncoder(TOK)
    tok = enc.chat
    if enc.template_hash != json.loads(SFT_META.read_text(encoding="utf8"))["data"]["chat_template_sha256"]:
        raise ValueError("SFT 对话模板不一致")
    data = api.AgentRLDataset(str(DATA), tok, max_length=1024)
    if len(data) != cfg["samples"]:
        raise ValueError("样本计数不一致")
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(cfg["seed"])).tolist()
    torch.manual_seed(cfg["seed"])
    weights = torch.load(SFT, map_location="cpu", weights_only=True)
    actor, ref = MiniMindForCausalLM(), MiniMindForCausalLM()
    for model in (actor, ref):
        model.load_state_dict(weights, strict=True)
        model.cuda()
    del weights
    ref.eval().requires_grad_(False)
    engine = Engine(actor, tok, device="cuda", autocast_ctx=torch.autocast("cuda", dtype=torch.bfloat16))
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=cfg["lr"]/10)
    run.mkdir(parents=True, exist_ok=a.resume)
    lock = (run/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    step = seen = tokens = 0
    tool_saved = False
    if a.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("断点配置不一致")
        actor.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        step, seen, tokens = state["step"], state["responses"], state["tokens"]
        tool_saved = state["tool_saved"]
        del state
        if not 0 <= step <= total or sched.last_epoch != step or seen != step*cfg["batch_size"]*cfg["num_generations"]:
            raise ValueError("断点中的步数、调度器或轨迹计数异常")
    else:
        ckpt.parent.mkdir()
        final.parent.mkdir()
        config.write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf8")
    session = time.time_ns()

    def log(event, **fields):
        record = dict(event=event, session=session, time=time.time(), step=step, total_steps=total, **fields)
        append(run/"metrics.jsonl", record)
        if event != "train" or step == 1 or step%10 == 0:
            print(json.dumps(record, ensure_ascii=False), flush=True)

    def save():
        save_atomic(torch, dict(model=actor.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                    config=cfg, step=step, responses=seen, tokens=tokens, tool_saved=tool_saved), ckpt)
        log("saved", responses_seen=seen, tokens_seen=tokens)

    def finish():
        if step != total or seen != cfg["total_responses"]:
            raise RuntimeError("未完成正式训练预算")
        if not final.exists():
            save_atomic(torch, actor.state_dict(), final)
        log("complete", responses_seen=seen, tokens_seen=tokens, final=final.name, sha256=sha(final))

    if step == total:
        finish()
        return
    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: stopping.append(signum))
    log("resume" if a.resume else "start", gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
        transformers=transformers.__version__, cuda=torch.version.cuda, python=sys.version.split()[0],
        responses_seen=seen, tokens_seen=tokens, save_every=a.save_every, stop_after_hours=a.stop_after_hours)
    if not a.resume:
        save()
    ctx = mp.get_context("spawn")
    pipe, child = ctx.Pipe()
    worker = ctx.Process(target=rm_worker, args=(child,), daemon=True)
    worker.start()
    child.close()
    try:
        log("rm_ready", env=receive(pipe))
        initial, started = step, time.monotonic()
        while step < total:
            offset = step*cfg["batch_size"]
            batch = [(i, data[i]) for i in order[offset:offset+cfg["batch_size"]]]
            metrics, traces = update(api, torch, engine, tok, batch, Reward(pipe), actor, ref, opt, sched, cfg, step+1)
            step += 1
            seen += metrics["responses"]
            tokens += metrics["tokens"]
            metrics["eta_h"] = (time.monotonic()-started)/(step-initial)*(total-step)/3600
            log("train", epoch=1, responses_seen=seen, tokens_seen=tokens, **metrics)
            if step == 1 or step%100 == 0 or step == total or (not tool_saved and metrics["calls"]):
                append(run/"groups.jsonl", dict(step=step, session=session, rows=batch, trajectories=traces))
                tool_saved = tool_saved or bool(metrics["calls"])
            stop = bool(stopping) or time.monotonic() >= a.deadline
            if step == 1 or step%a.save_every == 0 or step == total or stop:
                save()
            if stop and step < total:
                log("paused", signals=stopping[:1])
                return
        finish()
    except Exception as exc:
        log("failed", error=str(exc)[:500])
        raise
    finally:
        try:
            pipe.send(None)
        except OSError:
            pass
        pipe.close()
        worker.join(timeout=8)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        lock.close()


if __name__ == "__main__":
    args = parse()
    args.deadline = time.monotonic() + (args.stop_after_hours or math.inf)*3600
    config = preflight(args)
    if not args.plan:
        train(args, config)
