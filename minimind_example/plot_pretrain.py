"""读取本项目的 config.json 和 metrics.jsonl，离线绘制预训练曲线。只需 Matplotlib。"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

ROOT = Path(__file__).resolve().parent
INK, MUTED, BLUE, ORANGE = "#152D43", "#506779", "#177A98", "#C55026"


def read_history(run):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    train, val, resumes = {}, {}, []
    start = last = complete = None
    idle = 0
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    print(f"Skipping incomplete final line {line_no}")
                    continue
                raise
            kind, step = event["event"], event["step"]
            if kind == "start":
                if start is not None:
                    raise ValueError("Multiple runs in one log")
                start = event["time"]
            elif kind == "resume":
                # 仅保留恢复点及其之前的有效历史，不能只按 step 去重。
                resumes.append(step)
                if last is not None:
                    idle += event["time"] - last
                train = {k: v for k, v in train.items() if k <= step}
                val = {k: v for k, v in val.items() if k <= step}
                if complete and complete["step"] > step:
                    complete = None
            elif kind == "train":
                train[step] = event
            elif kind == "val":
                val[step] = event
            elif kind == "complete":
                complete = event
            last = event["time"]
    if not train:
        raise ValueError("No train records")
    train = [train[i] for i in sorted(train)]
    val = [val[i] for i in sorted(val)]
    if complete:
        for key, field in (("step", "total_steps"), ("targets", "total_targets")):
            if train[-1][key] != complete[key] or complete[key] != cfg["budget"][field]:
                raise ValueError(f"Budget mismatch: {key}")
    print("Train points:", len(train), "| Validation points:", len(val), "| Resume:", resumes)
    print("Finished:", bool(complete), "| Last step:", train[-1]["step"], "| Targets:", train[-1]["targets"])
    print("Median targets/s:", median(r["targets_per_s"] for r in train),
          "| Peak MiB:", max(r["peak_MiB"] for r in train))
    if complete and start is not None:
        wall = complete["time"] - start
        print(f"Elapsed: {wall/3600:.3f} h | Logged sessions (estimated): {(wall-idle)/3600:.3f} h")
    if val:
        best = min(val, key=lambda r: r["val_loss"])
        print(f"Best step: {best['step']} | Validation loss: {best['val_loss']:.6f} | PPL: {math.exp(best['val_loss']):.4f}")
    return cfg, train, val


def plot(cfg, train, val, out):
    available = {font.name for font in font_manager.fontManager.ttflist}
    name = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
                 if f in available), None)
    def label(cn, en):
        return cn if name else en
    plt.rcParams.update({"font.family": name or "DejaVu Sans", "font.size": 11,
                         "text.color": INK, "axes.unicode_minus": False,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    end = train[-1]["step"]
    pivot = val[0]["step"] if val else 0
    split = 1 < pivot < end / 2
    fig = plt.figure(figsize=(14, 6.6), facecolor="white")
    title = label("MiniMind-3 Dense   /   预训练损失", "MiniMind-3 Dense   /   Pretraining loss")
    fig.text(.063,.899,title,fontsize=21,weight="bold")
    fig.text(.063,.833,label("横轴为参数更新次数，纵轴为每个有效目标的平均交叉熵",
                               "Optimizer updates vs. mean cross-entropy per supervised token"), color=MUTED)
    for x, color, text in [(.728,BLUE,label("训练","Train")),(.832,ORANGE,label("验证","Validation"))]:
        fig.add_artist(plt.Line2D([x,x+.027],[.909,.909],transform=fig.transFigure,color=color,lw=3))
        fig.text(x+.034,.909,text,va="center",fontsize=12)
    if split:
        regions = [(.064, .219, 0, pivot), (.364, .589, pivot, end)]
    else:
        regions = [(.064, .889, 0, end)]
    for left, width, lo, hi in regions:
        ax = fig.add_axes([left,.195,width,.51])
        tr = [r for r in train if lo <= r["step"] <= hi]
        va = [r for r in val if lo <= r["step"] <= hi]
        x = [r["step"] for r in tr]
        y = [r["loss"] for r in tr]
        ax.plot(x,y,color=BLUE,alpha=.83 if lo==0 else .54,lw=2.1 if lo==0 else 1,marker="." if len(x)==1 else None)
        ax.plot([r["step"] for r in va],[r["val_loss"] for r in va],color=ORANGE,
                lw=2.1,marker="o",ms=3.1,zorder=3)
        ax.grid(axis="y",color="#DCE5EB",lw=.8)
        ax.set_axisbelow(True)
        for side in ("top","left","right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#BBCCD5")
        ax.tick_params(length=0, pad=8)
        ax.set_xlim(lo-.018*(hi-lo),hi+.018*(hi-lo))
        ax.margins(y=.13)
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4 if width<.3 else 7,integer=True))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
        ax.set_title(label(f"第 {max(1,lo):,} 至 {hi:,} 步",f"Steps {max(1,lo):,} to {hi:,}"),
                     fontsize=13,loc="left",weight="bold",pad=14)
        ep = cfg["budget"]["steps_per_epoch"]
        for i in range(ep,hi,ep):
            if lo < i < hi:
                ax.axvline(i,ls=(0,(3,4)),lw=1,color="#718696")
                ax.text(i,.94,label(f"  第 {i//ep} 轮结束",f"  Epoch {i//ep} end"),
                        transform=ax.get_xaxis_transform(),va="top",color=MUTED,fontsize=10)
        if lo==0:
            ax.annotate(f"{y[0]:.3f}", (x[0],y[0]), xytext=(9,0),textcoords="offset points",
                        color=BLUE,weight="bold")
        if va:
            p=va[-1]
            ax.annotate(f"{p['val_loss']:.4f}",(p["step"],p["val_loss"]),xytext=(-6,20),
                        textcoords="offset points",ha="right",color=ORANGE,fontsize=12,
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.94,pad=2),weight="bold")
    note = label("训练曲线使用各日志区间的实际损失，验证点覆盖完整验证集。续训时已剔除回退记录。",
                 "Training loss per logged interval; validation on the full holdout. Rolled-back records excluded.")
    if split:
        note += label(" 两图的横纵轴刻度各自独立。", " Panels use different scales.")
    fig.text(.063,.055,note,color=MUTED,fontsize=10)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=160,facecolor="white")
    plt.close(fig)
    print("Saved:",out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=ROOT/"runs/pretrain_dense")
    p.add_argument("--output",type=Path,help="默认在实验目录输出 pretrain_loss.png")
    args = p.parse_args()
    plot(*read_history(args.run_dir),args.output or args.run_dir/"pretrain_loss.png")
