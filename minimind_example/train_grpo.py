"""单卡正式训练。实验目录内 python -u train_grpo.py [--plan | --resume]。
组内优势、两个损失分支及采样参数参照 MiniMind 96de8920。每批只更新一次。
评分子进程复用已经验收的 p5_reward，不把其 Transformers 导入训练进程。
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

DATA = Path("dataset/repro/full/rlaif.jsonl")
SFT = Path("runs/sft_dense/out/sft_768.pth")
SFT_CONFIG = Path("runs/sft_dense/config.json")
SCORER = Path("p5_reward")
RM = Path("dataset/repro/reward")
DATA_SHA = "8c6634db971fa34b0217f7db4f7c30684f57d20bbb771eb717f1b5aeacb089ba"
SEED, G, P = 42, 6, 768
GEN = dict(do_sample=True, num_return_sequences=G, temperature=.8, top_p=.85, top_k=50,
           eos_token_id=2, pad_token_id=0)
SYSTEM = [
    "你是一个知识丰富的AI，尽力为用户提供准确的信息。", "你是minimind，一个小巧但有用的语言模型。",
    "你是一个专业的AI助手，请提供有价值的回答。", "你是minimind，请尽力帮助用户解决问题。",
    "你是一个可靠的AI，请给出准确的回答。", "You are a helpful AI assistant.",
    "You are minimind, a lightweight intelligent assistant.",
    "You are a friendly chatbot. Please answer the user's questions carefully.",
    "You are a knowledgeable AI. Try your best to provide accurate information.",
    "You are minimind, a small but useful language model.",
]


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loss-type", choices=["grpo", "cispo"], default="grpo")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2, help="每步题数，每题固定采样 6 次")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--stop-after-hours", type=float, help="本次进程运行到指定小时后保存退出，给 PBS 预留时间")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--plan", action="store_true", help="只检查训练文件和预算，不导入模型")
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.max_new_tokens, a.save_every) < 1 or a.max_new_tokens > 1024:
        p.error("轮数、批量和间隔须为正，最大生成长度范围为 1 到 1024")
    if a.stop_after_hours is not None and not 0 < a.stop_after_hours < math.inf:
        p.error("请检查运行时间")
    a.run_dir = a.run_dir or Path("runs") / (a.loss_type + "_dense")
    return a


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_data(path):
    if sha(path) != DATA_SHA:
        raise ValueError("RLAIF 哈希不同，请核对正式数据")
    rows, skipped = [], []
    with path.open(encoding="utf8") as f:
        for line, raw in enumerate(f, 1):
            conv = json.loads(raw)["conversations"]
            if conv[-1]["role"] != "assistant" or conv[-1]["content"]:
                raise ValueError(f"第 {line} 行缺少末尾占位")
            hist = conv[:-1]
            if hist[-1]["role"] != "user" or not hist[-1]["content"].strip():
                skipped.append(line)
            else:
                rows.append((line, hist))
    return rows, skipped


def preflight(a):
    required = [SFT, SFT_CONFIG, DATA, SCORER/"eval_reward.py", SCORER/"prepare_assets.py",
                SCORER/"_deps"/"transformers", RM/"config.json", Path("tokenizers/minimind/tokenizer.json")]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("缺少 " + ", ".join(missing))
    rows, skipped = read_data(DATA)
    digest = sha(SFT)
    for filename, keys in [("results/rollout_probe/rollout.json", ("sft_sha256",)),
                           ("results/sft_eval/sft_comparison.json", ("weights_sha256","SFT"))]:
        if Path(filename).is_file():
            expected = json.loads(Path(filename).read_text(encoding="utf8"))
            for k in keys:
                expected = expected[k]
            if expected != digest:
                raise ValueError("当前 SFT 权重与已验收模型不同，请核对 " + filename)
    steps = math.ceil(len(rows)/a.batch_size)
    files = [Path(__file__), Path("assembly_lab.py"), Path("sft_data.py"), Path("Tiny_transformer.py"),
             Path("RotaryEmbedding.py"), Path("pretrain_data.py"), SCORER/"eval_reward.py",
             SCORER/"prepare_assets.py", SFT_CONFIG]
    config = dict(loss_type=a.loss_type, epochs=a.epochs, batch_size=a.batch_size, seed=SEED,
                  samples_per_epoch=len(rows), skipped_lines=skipped, steps_per_epoch=steps,
                  total_steps=steps*a.epochs, total_responses=G*len(rows)*a.epochs,
                  sft_sha256=digest, rlaif_sha256=DATA_SHA, generation={**GEN,"max_new_tokens":a.max_new_tokens},
                  thinking_ratio=.9, system_ratio=.2, max_prompt=P, lr=3e-7, beta=.1, clip=.2,
                  cispo_cap=5., grad_clip=1., old_policy="one_update_detached_raw_logp",
                  files={p.name:sha(p) for p in files})
    print(f"{a.loss_type} | {len(rows)} prompts/epoch | G={G} | {config['total_steps']} steps | "
          f"{config['total_responses']} responses | skipped={skipped} | {a.run_dir}", flush=True)
    return rows, config


def reward_worker(pipe):
    # spawn 子进程从干净的解释器启动，先插入 p5_reward，再由 eval_reward 插入 _deps。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        sys.path.insert(0, str(SCORER.resolve()))
        import eval_reward as rm
        rm.verify_assets(RM)
        score, env = rm.load_rm(RM)
        pipe.send(("ok", dict(**env, revision=rm.REWARD_REV)))
        while True:
            request = pipe.recv()
            if request is None:
                break
            records = []
            for prompt, responses in request:
                query = rm.context(prompt)
                for text in responses:
                    parts = rm.components(text)
                    raw = score(query, parts.pop("answer"))
                    if not math.isfinite(raw):
                        raise ArithmeticError("RM 返回非有限值")
                    clipped = min(3., max(-3., raw))
                    records.append(dict(raw=raw, clipped=clipped, total=clipped+parts["rules"], **parts))
            pipe.send(("ok", records))
    except EOFError:
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def receive(pipe):
    if not pipe.poll(600):
        raise TimeoutError("奖励进程 600 秒未响应，请检查控制台和 GPU 状态")
    status, value = pipe.recv()
    if status != "ok":
        raise RuntimeError(value)
    return value


def prompts(batch, enc, rng):
    texts, inputs = [], []
    for _, hist in batch:
        if hist[0]["role"] != "system" and rng.random() < .2:
            hist = [{"role":"system", "content":rng.choice(SYSTEM)}] + hist
        text = enc.chat.apply_chat_template(hist, tokenize=False, add_generation_prompt=True,
                                            open_thinking=rng.random()<.9)
        texts.append(text)
        inputs.append(enc.tok.encode(text, add_special_tokens=False).ids)
    length = min(P, max(map(len, inputs)))
    rows = [[0]*max(0,length-len(ids))+ids[-length:] for ids in inputs]
    return texts, rows, sum(len(ids)>P for ids in inputs)


def completion_mask(ids):
    # 每行仅保留第一个 EOS 及之前的 token，未生成 EOS 的行保留到上限。
    eos = ids.eq(2).long()
    return (eos.cumsum(1)-eos).eq(0)


def token_logp(model, tokens, full_mask, n):
    # 只投影回答对应的隐藏状态。最后一个 prompt 位置预测第一个回答 token。
    z = model(tokens, attention_mask=full_mask, logits_to_keep=n+1).logits[:, :-1].float()
    return z.log_softmax(-1).gather(-1, tokens[:, -n:, None]).squeeze(-1)


def objective(lp, old, ref, rewards, mask, cfg):
    # rewards [B,G]；lp、old、ref、mask [B*G,R]。
    sd = rewards.std(1, unbiased=False, keepdim=True)
    adv = ((rewards-rewards.mean(1, keepdim=True))/(sd+1e-4)).reshape(-1,1).detach()
    d = ref.detach() - lp
    kl = d.expm1() - d
    ratio = (lp - old.detach()).exp()
    if cfg["loss_type"] == "cispo":
        gain = ratio.clamp(max=cfg["cispo_cap"]).detach() * adv * lp
    else:
        clip = cfg["clip"]
        gain = (ratio*adv).minimum(ratio.clamp(1-clip,1+clip)*adv)
    policy = ((-gain+cfg["beta"]*kl)*mask).sum(1)/mask.sum(1)
    return policy.mean(), adv.flatten(), sd.flatten(), (kl.detach()*mask).sum()/mask.sum()


def update(torch, actor, ref, optimizer, scheduler, batch, enc, pipe, cfg, step, sample):
    seed = SEED + step
    torch.manual_seed(seed)
    texts, rows, truncated = prompts(batch, enc, random.Random(seed))
    x = torch.tensor(rows, device="cuda")
    attention = x.ne(0).long()
    actor.eval()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        generated = actor.generate(input_ids=x, attention_mask=attention, **cfg["generation"])
    tokens = generated.clone()  # 离开 generate 的 inference_mode 后转成普通张量
    ids = tokens[:, x.size(1):]
    mask = completion_mask(ids)
    lengths = mask.sum(1).tolist()
    seqs = [row[:n] for row,n in zip(ids.tolist(),lengths)]
    answers = enc.tok.decode_batch(seqs, skip_special_tokens=True)
    if len(answers) != len(batch)*G:
        raise ValueError("采样数与组大小不符")
    t1 = time.perf_counter()
    pipe.send([(text, answers[i*G:(i+1)*G]) for i,text in enumerate(texts)])
    full = torch.cat((attention.repeat_interleave(G,dim=0),mask.long()),dim=1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_lp = token_logp(ref, tokens, full, ids.size(1))
    records = receive(pipe)
    rewards = torch.tensor([r["total"] for r in records], device="cuda", dtype=torch.float32).view(-1,G)
    t2 = time.perf_counter()
    actor.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp = token_logp(actor, tokens, full, ids.size(1))
    # 同批恰好一步，无 dropout；与上游 Torch 分支一样按未调温的原始 logits 计算比率。
    # 采样和打分期间权重未变，旧概率可复用当前前向的数值，但必须截断旧分支梯度。
    # 若以后复用同一批做多次更新，必须在首次更新前单独保存 old_lp。
    loss, adv, sd, kl = objective(lp, lp.detach(), ref_lp, rewards, mask, cfg)
    if not torch.isfinite(loss).item():
        raise ArithmeticError(f"step {step} 出现非有限损失")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    lr = optimizer.param_groups[0]["lr"]
    # 首步确认优化器实际改变了参数。仅保留一层投影作诊断。
    probe = actor.model.layers[0].self_attn.q_proj.weight
    before = probe.detach().clone() if step==1 else None
    optimizer.step()
    scheduler.step()
    torch.cuda.synchronize()
    avg = lambda k: sum(r[k] for r in records)/len(records)
    metrics = dict(lr=lr, loss=loss.item(), grad_norm=grad.item(), reward=avg("total"), raw=avg("raw"),
                   rules=avg("rules"), kl=kl.item(), group_std=sd.mean().item(),
                   active=(sd>0).float().mean().item(), rm_clipped=sum(abs(r["raw"])>3 for r in records),
                   tokens=sum(lengths), eos=sum(s[-1]==2 for s in seqs), responses=len(seqs),
                   truncated_prompts=truncated, rollout_s=t1-start, reward_ref_s=t2-t1,
                   update_s=time.perf_counter()-t2, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    if before is not None:
        metrics["q_update_max"] = (probe.detach()-before).abs().max().item()
    example = None
    if sample:
        example = dict(step=step, line=batch[0][0], prompt=texts[0], seed=seed,
                       group=[dict(**records[i], text=answers[i], ids=seqs[i], advantage=adv[i].item(),
                                   old_logp=lp[i,:lengths[i]].detach().tolist(),
                                   ref_logp=ref_lp[i,:lengths[i]].tolist()) for i in range(G)])
    return metrics, example


def save_atomic(torch, obj, path):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def append(path, data):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n")


def train(a, rows, cfg):
    import fcntl
    import torch
    import transformers
    from assembly_lab import MiniMindForCausalLM
    from sft_data import ChatEncoder
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要分配支持 BF16 的 CUDA GPU")
    run = a.run_dir
    config = run/"config.json"
    resume = run/"checkpoints"/"resume.pth"
    final = run/"out"/f"{a.loss_type}_768.pth"
    total, per_epoch = cfg["total_steps"], cfg["steps_per_epoch"]
    if a.resume:
        if not resume.is_file():
            raise FileNotFoundError(f"未找到 {resume}，检查 --loss-type 与 --run-dir")
        if json.loads(config.read_text(encoding="utf8")) != cfg:
            raise ValueError("配置、代码或输入哈希与检查点不一致，请沿用原训练参数和文件")
    elif run.exists():
        raise FileExistsError(f"{run} 已存在，有断点时使用 --resume，独立新实验指定新 --run-dir")
    enc = ChatEncoder(Path("tokenizers/minimind"))
    meta = json.loads(SFT_CONFIG.read_text(encoding="utf8"))
    if meta["data"]["chat_template_sha256"] != enc.template_hash:
        raise ValueError("SFT 模板哈希不匹配")
    run.mkdir(parents=True, exist_ok=a.resume)
    lock = (run/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not a.resume:
        resume.parent.mkdir()
        final.parent.mkdir()
        config.write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf8")
    step, tokens_seen, responses_seen = 0, 0, 0
    def log(event, **fields):
        record = dict(event=event, step=step, time=time.time(), total_steps=total, **fields)
        append(run/"metrics.jsonl",record)
        if event!="train" or step==1 or step%10==0:
            print(json.dumps(record,ensure_ascii=False),flush=True)

    start_process = time.monotonic()
    deadline = start_process + (a.stop_after_hours or math.inf)*3600
    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: stopping.append(signum))
    torch.manual_seed(SEED)
    weights = torch.load(SFT,map_location="cpu",weights_only=True)
    actor, ref = MiniMindForCausalLM(), MiniMindForCausalLM()
    for m in (actor,ref):
        m.load_state_dict(weights,strict=True)
        m.cuda()
    del weights
    ref.eval().requires_grad_(False)
    if actor.config.dropout != 0:
        raise ValueError("本实现的单次前向概率复用要求零 dropout")
    optimizer = torch.optim.AdamW(actor.parameters(),lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total,eta_min=cfg["lr"]/10)
    if a.resume:
        ck = torch.load(resume,map_location="cpu",weights_only=True)
        if ck["config"] != cfg:
            raise ValueError("断点配置不同")
        actor.load_state_dict(ck["model"],strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        step, tokens_seen, responses_seen = ck["step"], ck["tokens"], ck["responses"]
        del ck
        if scheduler.last_epoch != step:
            raise ValueError("学习率进度与恢复步数不同")
    def save():
        save_atomic(torch, dict(model=actor.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),step=step,tokens=tokens_seen,
                    responses=responses_seen,config=cfg), resume)
        log("saved",responses_seen=responses_seen,tokens_seen=tokens_seen)
    def finish():
        if responses_seen != cfg["total_responses"]:
            raise RuntimeError("已生成回答总量与预算不符")
        if not final.exists():
            save_atomic(torch,actor.state_dict(),final)
        log("complete",tokens_seen=tokens_seen,responses_seen=responses_seen,final=final.name,sha256=sha(final))
    if step==total:
        if final.exists():
            print("训练已完成",final)
        else:
            finish()
        return
    log("resume" if a.resume else "start",gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
        cuda=torch.version.cuda,transformers=transformers.__version__,python=sys.version.split()[0],
        loss_type=a.loss_type,responses_seen=responses_seen,tokens_seen=tokens_seen)
    if not a.resume:
        save()  # 初始断点也可恢复，避免奖励服务启动失败后重建整个目录
    ctx = mp.get_context("spawn")
    pipe, child = ctx.Pipe()
    worker = ctx.Process(target=reward_worker,args=(child,),daemon=True)
    worker.start()
    child.close()
    try:
        env = receive(pipe)
        log("rm_ready",env=env)
        initial, started = step, time.monotonic()
        for epoch in range(step//per_epoch, a.epochs):
            perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED+epoch)).tolist()
            for index in range(step%per_epoch, per_epoch):
                offset = index*a.batch_size
                batch = [rows[i] for i in perm[offset:offset+a.batch_size]]
                next_step = step+1
                keep = next_step==1 or next_step%100==0 or next_step==total
                metrics, example = update(torch,actor,ref,optimizer,scheduler,batch,enc,pipe,cfg,next_step,keep)
                step = next_step
                tokens_seen += metrics["tokens"]
                responses_seen += metrics["responses"]
                metrics["eta_h"] = (time.monotonic()-started)/(step-initial)*(total-step)/3600
                log("train",epoch=epoch+1,tokens_seen=tokens_seen,responses_seen=responses_seen,**metrics)
                if example:
                    append(run/"groups.jsonl",example)
                stop = bool(stopping) or time.monotonic()>=deadline
                if step==1 or step%a.save_every==0 or step==total or stop:
                    save()
                if stop and step<total:
                    log("paused",signal=stopping[:1])
                    return
        finish()
    finally:
        try:
            pipe.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
        pipe.close()
        worker.join(timeout=8)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        lock.close()


if __name__=="__main__":
    args = parse()
    data, config = preflight(args)
    if not args.plan:
        train(args, data, config)
