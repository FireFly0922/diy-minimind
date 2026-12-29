"""MiniMind-3 Dense 单卡正式预训练。工作目录与 pretrain_data.py 相同。

python -u train_pretrain.py --plan   # 只用 meta.json 算预算
python -u train_pretrain.py          # 新建一次训练
python -u train_pretrain.py --resume # 从最近一个完整更新点继续
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import torch
from torch.utils.data import DataLoader

from pretrain_data import CACHE, IGNORE, TOKENIZER, PretrainDataset


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--run-dir", type=Path, default=Path("runs/pretrain_dense"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32, help="每次 GPU 前向的序列数")
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=20, help="下列间隔均按 optimizer.step 次数计")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=1000)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.batch_size, a.epochs, a.accumulation_steps, a.log_every, a.save_every, a.eval_every) < 1:
        p.error("批量、轮数、累积次数和日志间隔必须为正整数")
    if a.workers < 0 or not 0 <= a.seed < 2**32 or not 0 <= a.warmup_ratio < 1:
        p.error("请检查 workers、seed 和 warmup-ratio")
    if not (0 < a.lr < math.inf and 0 < a.grad_clip < math.inf and 0 <= a.weight_decay < math.inf):
        p.error("请检查 lr、grad-clip 和 weight-decay")
    return a


def plan(meta, a):
    n = meta["splits"]["train"]
    batch = a.batch_size * a.accumulation_steps
    steps = math.ceil(n["documents"] / batch)
    return dict(effective_batch=batch, micro_batches_per_epoch=math.ceil(n["documents"] / a.batch_size),
                steps_per_epoch=steps, last_batch=n["documents"] % batch or batch,
                total_steps=steps * a.epochs, total_targets=n["targets"] * a.epochs,
                total_input_tokens=n["input_tokens"] * a.epochs, max_length=meta["max_length"])


def learning_rate(step, total, peak, warmup_ratio):
    """step 从 1 起。按更新次数调度，余弦衰减到峰值的 10%。"""
    warmup = min(total - 1, max(1, int(total * warmup_ratio))) if warmup_ratio else 0
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


class EpochOrder:
    """只在主进程排列索引。断点处直接跳过已更新的样本，不重新读取正文。"""
    def __init__(self, size, seed, offset):
        self.size, self.seed, self.offset = size, seed, offset

    def __len__(self):
        return self.size - self.offset

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed))
        for block in order[self.offset:].split(8192):
            yield from block.tolist()


def train_update(model, optimizer, batch, micro_size, clip):
    """DataLoader 给出整个累积窗口。每次只将其中一小批送入 GPU。"""
    xs, ys = batch["input_ids"], batch["labels"]
    # 右侧补齐 + 严格因果注意力：有效位置看不到后面的 PAD。
    # 只对当前数据格式省略 attention_mask，让模型走 is_causal=True 的 SDPA。
    counts = (ys[:, 1:] != IGNORE).sum(dim=1)
    targets = int(counts.sum())
    if not targets:
        raise ValueError("当前窗口没有有效监督目标")
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device="cuda")
    for start in range(0, len(xs), micro_size):
        part = slice(start, start + micro_size)
        n = int(counts[part].sum())
        inputs = xs[part].to("cuda", non_blocking=True)
        labels = ys[part].to("cuda", non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inputs, labels=labels).loss
        # 模型返回本批有效 token 的均值。整个窗口中每个有效目标的权重应相同。
        (loss * (n / targets)).backward()
        loss_sum += loss.detach() * n
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    if not torch.isfinite(loss_sum).item():
        raise FloatingPointError("训练损失非有限值，停止本次更新")
    optimizer.step()
    return loss_sum.item(), targets, norm.item()


@torch.no_grad()
def evaluate(model, loader):
    """在完整验证集上按有效目标汇总，不对各批的均值直接取平均。"""
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device="cuda")
    targets = 0
    for batch in loader:
        n = int((batch["labels"][:, 1:] != IGNORE).sum())
        inputs = batch["input_ids"].to("cuda", non_blocking=True)
        labels = batch["labels"].to("cuda", non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inputs, labels=labels).loss
        loss_sum += loss.double() * n
        targets += n
    model.train()
    if targets != loader.dataset.meta["splits"]["val"]["targets"] or not targets:
        raise ValueError("验证集目标数与 meta.json 不一致")
    mean = loss_sum.item() / targets
    if not math.isfinite(mean):
        raise FloatingPointError("验证损失非有限值")
    return mean


def save_atomic(obj, path):
    """先写同一文件系统的临时文件，成功后替换旧版。"""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def log(run, event, step, **metrics):
    row = dict(event=event, step=step, time=time.time(), **metrics)
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def checkpoint(path, model, optimizer, config, step, targets, best):
    save_atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     config=config, step=step, targets=targets, best=best,
                     cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), path)


def restore(path, model, optimizer, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != config:
        raise ValueError("数据或训练配置改变。续训请使用原配置，新实验请换 --run-dir")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["step"], state["targets"], state["best"]


def main():
    a = parse_args()
    meta = json.loads((a.cache / "meta.json").read_text(encoding="utf-8"))
    budget = plan(meta, a)
    for split in ("train", "val"):
        counts = meta["splits"][split]
        if counts["documents"] <= 0 or counts["input_tokens"] - counts["documents"] != counts["targets"]:
            raise ValueError(f"{split} 的有效目标计数与文档数不匹配")
    print(json.dumps(budget, indent=2))
    if a.plan:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请在已分配支持 BF16 的 GPU 节点上运行")
    from assembly_lab import MiniMindForCausalLM
    import transformers

    # 1. 只读取已经处理过的缓存，不在训练中再次分词。
    train = PretrainDataset("train", a.cache)
    val = PretrainDataset("val", a.cache)
    if hashlib.sha256((TOKENIZER / "tokenizer.json").read_bytes()).hexdigest() != meta["tokenizer_sha256"]:
        raise ValueError("本地 tokenizer.json 与预处理时不同")
    run = a.run_dir
    resume_file = run / "checkpoints/pretrain_768_resume.pth"
    final_file = run / "out/pretrain_768.pth"
    if not a.resume and run.exists():
        raise FileExistsError(f"{run} 已存在。续训加 --resume；新实验请换 --run-dir")
    if a.resume and not resume_file.is_file():
        raise FileNotFoundError(resume_file)

    # 2. 新实验随机初始化。恢复时，模型、优化器和随机状态用检查点覆盖。
    torch.manual_seed(a.seed)
    model = MiniMindForCausalLM().to("cuda")
    if model.lm_head.weight is not model.model.embed_tokens.weight or sum(p.numel() for p in model.parameters()) != 63_912_192:
        raise ValueError("模型参数量或权重共享与 Dense 目标不一致")
    if train.max_length > model.config.max_position_embeddings:
        raise ValueError("缓存序列长度超过模型支持的长度")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay, fused=True)
    # 只锁定影响训练轨迹的设置，允许续训时调整日志间隔和 worker 数。
    config = dict(data=meta, budget=budget, epochs=a.epochs, batch_size=a.batch_size,
                  accumulation_steps=a.accumulation_steps, seed=a.seed, lr=a.lr,
                  warmup_ratio=a.warmup_ratio, weight_decay=a.weight_decay, grad_clip=a.grad_clip)
    total, per_epoch = budget["total_steps"], budget["steps_per_epoch"]
    batch_size = budget["effective_batch"]
    step, targets, best = 0, 0, math.inf
    if a.resume:
        step, targets, best = restore(resume_file, model, optimizer, config)
    else:
        run.mkdir(parents=True, exist_ok=False)
        resume_file.parent.mkdir()
        final_file.parent.mkdir()
        (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    files = ("train_pretrain.py", "pretrain_data.py", "assembly_lab.py", "RotaryEmbedding.py", "Tiny_transformer.py")
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    log(run, "resume" if a.resume else "start", step, targets=targets, argv=sys.argv,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        transformers=transformers.__version__, python=sys.version.split()[0], source_sha256=hashes)
    if step == total:
        if not final_file.exists():
            save_atomic(model.state_dict(), final_file)
        print(f"训练已经完成：{final_file}")
        return

    # worker 和采样器使用独立随机数。训练日志中的 step 始终表示已完成的更新数。
    def loader(ds, size, sampler=None):
        return DataLoader(ds, batch_size=size, sampler=sampler, drop_last=False, pin_memory=True,
                          num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed))

    val_loader = loader(val, a.batch_size)
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.cuda.reset_peak_memory_stats()
    interval_loss, interval_n = 0.0, 0
    started = time.monotonic()
    # 3. 根据已完成的更新数定位下一条数据。最后不足一个窗口时也执行更新。
    for epoch in range(step // per_epoch, a.epochs):
        offset = (step % per_epoch) * batch_size
        order = EpochOrder(len(train), a.seed + epoch, offset)
        for batch in loader(train, batch_size, order):
            lr = learning_rate(step + 1, total, a.lr, a.warmup_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss_sum, n, norm = train_update(model, optimizer, batch, a.batch_size, a.grad_clip)
            step += 1
            targets += n
            interval_loss += loss_sum
            interval_n += n
            end_epoch = step % per_epoch == 0
            if end_epoch and targets != (epoch + 1) * meta["splits"]["train"]["targets"]:
                raise ValueError("训练集累计目标数与 meta.json 不一致")
            # 4. 只在完整的参数更新边界验证、保存或响应停止请求。
            do_eval = end_epoch or step % a.eval_every == 0
            do_save = do_eval or step == 1 or step % a.save_every == 0
            if do_save or stopping or step % a.log_every == 0:
                torch.cuda.synchronize()
                speed = interval_n / (time.monotonic() - started)
                log(run, "train", step, epoch=epoch+1, total_steps=total, lr=lr,
                    loss=interval_loss/interval_n, grad_norm=norm, targets=targets,
                    targets_per_s=round(speed, 1), train_eta_h=round((budget["total_targets"]-targets)/speed/3600, 2),
                    peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1))
                interval_loss, interval_n = 0.0, 0
                if do_eval:
                    val_loss = evaluate(model, val_loader)
                    if val_loss < best:
                        best = val_loss
                        save_atomic(model.state_dict(), run / "out/best_768.pth")
                    log(run, "val", step, val_loss=val_loss, best=best)
                if do_save or stopping:
                    checkpoint(resume_file, model, optimizer, config, step, targets, best)
                    log(run, "saved", step)
                if stopping and step < total:
                    print("已在更新边界保存，可用 --resume 继续。")
                    return
                started = time.monotonic()

    # 5. 导出只含模型参数的 FP32 权重，供后续 SFT 使用。
    save_atomic(model.state_dict(), final_file)
    log(run, "complete", step, final=str(final_file), targets=targets, best=best)


if __name__ == "__main__":
    main()
