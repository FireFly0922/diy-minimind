"""单卡全参数 SFT。与 train_pretrain.py、sft_data.py 放在同一目录。

python -u train_sft.py --plan   # 只读取 SFT 元数据，计算预算
python -u train_sft.py          # 用自训 Base 初始化，先验证，再训练
python -u train_sft.py --resume # 从本次 SFT 的检查点恢复
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import torch
from torch.utils.data import DataLoader

from sft_data import CACHE, TOKENIZER, ChatEncoder, SFTDataset
from train_pretrain import (EpochOrder, checkpoint, evaluate, learning_rate, log,
                            plan, restore, save_atomic, train_update)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--run-dir", type=Path, default=Path("runs/sft_dense"))
    p.add_argument("--base", type=Path, default=Path("runs/pretrain_dense/out/pretrain_768.pth"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16, help="每次 GPU 前向的序列数")
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.01)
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


def sft_plan(meta, a):
    """SFT 直接统计 assistant 目标，不能再按每篇输入长度减一计算。"""
    if (meta.get("format") != "sft-v1"
            or meta.get("policy") != "assistant_after_generation_prefix_through_eos"
            or meta.get("tokenization") != "split_at_assistant_generation_boundary_v1"):
        raise ValueError("请选择修正 BPE 边界后的 SFT 缓存，请核对 meta.json")
    for split in ("train", "val"):
        counts = meta["splits"][split]
        n = counts["documents"]
        if not (0 < n <= counts["targets"] <= counts["input_tokens"] - n
                and counts["input_tokens"] <= n * meta["max_length"]):
            raise ValueError(f"{split} 的文档、输入或监督目标数异常")
    budget = plan(meta, a)
    return budget


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    a = parse_args()
    meta = json.loads((a.cache / "meta.json").read_text(encoding="utf-8"))
    budget = sft_plan(meta, a)
    total, per_epoch = budget["total_steps"], budget["steps_per_epoch"]
    batch_size = budget["effective_batch"]
    print(json.dumps(dict(**budget, epochs=a.epochs, lr=a.lr, warmup_ratio=a.warmup_ratio,
                          val_targets=meta["splits"]["val"]["targets"]), indent=2))
    if a.plan:
        return

    run = a.run_dir
    resume_file = run / "checkpoints/sft_768_resume.pth"
    final_file = run / "out/sft_768.pth"
    best_file = run / "out/best_768.pth"
    if not a.resume and run.exists():
        raise FileExistsError(f"{run} 已存在。续训加 --resume，独立实验请换 --run-dir")
    if a.resume and not resume_file.is_file():
        raise FileNotFoundError(resume_file)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请在支持 BF16 的 GPU 作业内启动")
    from assembly_lab import MiniMindForCausalLM
    import transformers

    # 1. 核对缓存、分词器及聊天模板。训练直接读取 .bin，不再渲染对话。
    train = SFTDataset("train", a.cache)
    val = SFTDataset("val", a.cache)
    encoder = ChatEncoder(TOKENIZER)
    if (encoder.template_hash != meta["chat_template_sha256"]
            or hashlib.sha256((TOKENIZER / "tokenizer.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != meta["tokenizer_sha256"]):
        raise ValueError("当前分词器或模板与 SFT 缓存不匹配")
    del encoder

    # 2. 首次运行只继承 Base 的模型参数，不加载它的优化器和步数。
    torch.manual_seed(a.seed)
    model = MiniMindForCausalLM()
    if a.resume:
        saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
        base = saved["base"]
    else:
        base = dict(file=a.base.name, sha256=sha256(a.base))
        state = torch.load(a.base, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
    model = model.cuda().train()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if model.lm_head.weight is not model.model.embed_tokens.weight or params != 63_912_192:
        raise ValueError("共享词嵌入或全量可训练参数不符合 Dense 配置")
    if train.max_length > model.config.max_position_embeddings:
        raise ValueError("缓存长度超过模型支持的长度")
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay, fused=True)
    config = dict(stage="full_sft", base=base, data=meta, budget=budget, epochs=a.epochs,
                  batch_size=a.batch_size, accumulation_steps=a.accumulation_steps,
                  seed=a.seed, lr=a.lr, warmup_ratio=a.warmup_ratio,
                  weight_decay=a.weight_decay, grad_clip=a.grad_clip, eval_every=a.eval_every)

    def loader(ds, size, sampler=None):
        return DataLoader(ds, batch_size=size, sampler=sampler, drop_last=False, pin_memory=True,
                          num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed))

    val_loader = loader(val, a.batch_size)
    step, targets, best = 0, 0, math.inf
    if a.resume:
        # 恢复的是 SFT 自己的参数、优化器、随机数和训练位置。
        step, targets, best = restore(resume_file, model, optimizer, config)
        if step == total:
            if targets != budget["total_targets"]:
                raise ValueError("最后一步的监督目标计数异常")
            if not final_file.exists():
                save_atomic(model.state_dict(), final_file)
                log(run, "complete", step, final=str(final_file), targets=targets, best=best)
            print(f"SFT 已完成：{final_file}")
            return
    else:
        print(f"Base 权重已严格加载，全部 {params:,} 个参数可训练，正在评估 SFT 验证集。")
        base_loss = evaluate(model, val_loader)
        run.mkdir(parents=True, exist_ok=False)
        resume_file.parent.mkdir()
        final_file.parent.mkdir()
        (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    files = ("train_sft.py", "train_pretrain.py", "sft_data.py", "pretrain_data.py",
             "assembly_lab.py", "RotaryEmbedding.py", "Tiny_transformer.py")
    hashes = {name: sha256(Path(__file__).with_name(name)) for name in files}
    log(run, "resume" if a.resume else "start", step, targets=targets, argv=sys.argv,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        transformers=transformers.__version__, python=sys.version.split()[0], source_sha256=hashes,
        base=base, trainable_params=params)
    if not a.resume:
        # 第 0 步只作对照。best 文件始终来自训练后的 SFT 模型。
        log(run, "base_val", 0, val_loss=base_loss, val_targets=meta["splits"]["val"]["targets"])
        checkpoint(resume_file, model, optimizer, config, step, targets, best)
        log(run, "saved", 0)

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
                        save_atomic(model.state_dict(), best_file)
                    log(run, "val", step, val_loss=val_loss, best=best)
                if do_save or stopping:
                    checkpoint(resume_file, model, optimizer, config, step, targets, best)
                    log(run, "saved", step)
                if stopping and step < total:
                    print("已在更新边界保存，可用 --resume 继续。")
                    return
                started = time.monotonic()

    # 5. 只导出模型参数。两条 RL 分支后续从同一份选定的 SFT 权重启动。
    if step != total or targets != budget["total_targets"]:
        raise ValueError("实际更新数或监督目标总数不符合 SFT 预算")
    save_atomic(model.state_dict(), final_file)
    log(run, "complete", step, final=str(final_file), targets=targets, best=best, best_file=str(best_file))


if __name__ == "__main__":
    main()
