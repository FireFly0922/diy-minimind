"""读取本地 SFT 实验，按实际记录范围绘图，不需要 GPU 和模型权重。"""
import argparse
import json
import math
from pathlib import Path

from plot_pretrain import BLUE, INK, MUTED, ORANGE, font_manager, plt, read_history, ticker


def draw(run, out):
    cfg, train, val = read_history(run)
    if cfg.get("stage") != "full_sft" or not val:
        raise ValueError("需要全参数 SFT 的 config.json 和至少一次微调后的验证")
    with (run / "metrics.jsonl").open(encoding="utf-8") as f:
        base = next(row for line in f if line.strip() and (row := json.loads(line))["event"] == "base_val")
    if base["val_targets"] != cfg["data"]["splits"]["val"]["targets"]:
        raise ValueError("Base 验证目标数与配置不一致")
    budget = cfg["budget"]
    end, total = train[-1]["step"], budget["total_steps"]
    ep, pivot = budget["steps_per_epoch"], val[0]["step"]
    last, best = val[-1], min(val, key=lambda r: r["val_loss"])
    print(f"Base: {base['val_loss']:.5f} | Last val step: {last['step']} | "
          f"Loss: {last['val_loss']:.5f} | PPL: {math.exp(last['val_loss']):.4f}")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    name = next((x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
                 if x in fonts), None)

    def tr(zh, en):
        return zh if name else en

    plt.rcParams.update({"font.family": name or "DejaVu Sans", "font.size": 11,
                         "text.color": INK, "axes.unicode_minus": False,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(14, 6.5), facecolor="white")
    fig.text(.065, .9, tr("MiniMind-3 Dense   /   全参数 SFT", "MiniMind-3 Dense   /   Full SFT"),
             fontsize=21, weight="bold")
    progress = f"{end:,} / {total:,}   ({end / total:.2%})"
    fig.text(.95, .9, progress, ha="right", fontsize=16, color=BLUE, weight="bold")
    fig.text(.065, .829, tr("纵轴为每个有效监督 token 的平均交叉熵，横轴为参数更新次数。",
                              "Cross-entropy per supervised token vs. optimizer steps."), color=MUTED)
    for left, c, label in [(.704, BLUE, tr("训练", "Train")), (.825, ORANGE, tr("验证", "Validation"))]:
        fig.add_artist(plt.Line2D([left, left+.026], [.84,.84], transform=fig.transFigure, color=c, lw=3))
        fig.text(left+.034, .84, label, va="center")
    split = end > pivot * 2
    parts = [(.065,.247,0,pivot), (.397,.553,pivot,end)] if split else [(.065,.885,0,end)]
    for x, width, lo, hi in parts:
        ax = fig.add_axes([x, .202, width, .498])
        points = [r for r in train if lo <= r["step"] <= hi]
        checks = [r for r in val if lo <= r["step"] <= hi]
        ax.plot([r["step"] for r in points], [r["loss"] for r in points],
                color=BLUE, lw=1.85 if lo == 0 else 1.05, alpha=.9 if lo == 0 else .55)
        ax.plot([r["step"] for r in checks], [r["val_loss"] for r in checks],
                color=ORANGE, lw=2, marker="o", ms=4, zorder=4)
        if lo == 0:
            ax.scatter([0], [base["val_loss"]], s=54, marker="D", color=ORANGE, zorder=5)
            ax.annotate(f"Base  {base['val_loss']:.4f}", (0,base["val_loss"]),
                        xytext=(14,3), textcoords="offset points", weight="bold", color=ORANGE)
        p = checks[-1]
        ax.annotate(f"{p['val_loss']:.4f}", (p["step"],p["val_loss"]),
                    xytext=(-4,23),textcoords="offset points", ha="right", weight="bold",
                    color=ORANGE, bbox=dict(fc="white",ec="none",alpha=.92,pad=2))
        if lo < ep < hi:
            ax.axvline(ep, color=MUTED, lw=.9, ls="--")
            ax.text(ep, .95, tr("  第一轮结束","  Epoch 1 end"), transform=ax.get_xaxis_transform(),
                    color=MUTED, va="top", fontsize=10)
        ax.set_title(tr(f"第 {lo:,} 至 {hi:,} 步", f"Steps {lo:,} to {hi:,}"),
                     weight="bold", loc="left", fontsize=13, pad=16)
        ax.grid(axis="y", color="#DEE6ED", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#AABFCD")
        ax.tick_params(length=0, pad=8)
        ax.margins(x=.028, y=.13)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4 if width < .3 else 6,integer=True))
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    note = tr("菱形表示微调前的 Base。所有验证点使用同一份 SFT 验证集。",
              "Diamond: Base before SFT. Same SFT holdout throughout.")
    if split:
        note += tr("两图的横纵轴刻度不同。", " Panels have different scales.")
    note += tr(f"本份日志最低验证损失出现在第 {best['step']:,} 步。",
               f" Best recorded validation at step {best['step']:,}.")
    fig.text(.065, .053, note, color=MUTED, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent/"runs/SFT")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    draw(args.run_dir, args.output or args.run_dir/"sft_loss.png")
