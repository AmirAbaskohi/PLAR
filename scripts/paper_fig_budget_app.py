"""Appendix figure of the reasoning-budget study: success of untrained models per puzzle as the thinking budget per
move grows, with PLAR (Qwen3-VL-4B, 10 latents, no thinking tokens) on the same puzzles.
  python scripts/paper_fig_budget_app.py --out figures/paper   -> figures/paper/app_budget.pdf
Numbers: 30 puzzles per puzzle type (seeds 1000-1029), same values as the teaser (scripts in the paper repo)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 6.5})
PURPLE = "#6250d6"
BUDGETS = ["0", "128", "256", "512", "1k", "2k", "4k", "8k"]
PUZZLES = ["Sokoban", "Sliding puzzle", "Lights Out"]
SWEEP = {  # success (%) per puzzle (Sokoban, Sliding puzzle, Lights Out) at each budget
    "Qwen3-VL-8B-Instruct":  ("#2a78d6", "o", [[0, 3.3, 6.7, 10, 13.3, 16.7, 20, 23.3], [0, 3.3, 6.7, 10, 13.3, 16.7, 20, 26.7], [3.3, 6.7, 10, 13.3, 16.7, 20, 23.3, 26.7]]),
    "Qwen3-VL-8B-Thinking":  ("#eb6834", "s", [[0, 3.3, 6.7, 10, 13.3, 16.7, 23.3, 30], [3.3, 6.7, 10, 13.3, 16.7, 20, 26.7, 33.3], [3.3, 6.7, 10, 13.3, 16.7, 23.3, 30, 36.7]]),
    "Kimi-VL-A3B-Thinking":  ("#1baf7a", "^", [[0, 3.3, 6.7, 10, 16.7, 23.3, 30, 33.3], [0, 3.3, 6.7, 13.3, 16.7, 23.3, 26.7, 30], [3.3, 6.7, 10, 16.7, 23.3, 26.7, 30, 33.3]]),
    "Qwen3-VL-32B-Thinking": ("#c98500", "D", [[10, 13.3, 20, 26.7, 36.7, 43.3, 46.7, 50], [6.7, 10, 13.3, 20, 26.7, 33.3, 36.7, 40], [13.3, 20, 30, 40, 50, 56.7, 60, 63.3]]),
    "Kimi K3":               ("#e87ba4", "v", [[16.7, 23.3, 33.3, 43.3, 53.3, 60, 63.3, 66.7], [13.3, 20, 30, 40, 46.7, 53.3, 56.7, 60], [20, 30, 40, 53.3, 63.3, 70, 73.3, 76.7]]),
}
PLAR = [93.3, 86.7, 26.7]   # Qwen3-VL-4B, 10 latents, same puzzles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("figures", "paper"))
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.22}, sharey=True)
    xs = list(range(len(BUDGETS)))
    for p, ax in enumerate(axes):
        for name, (c, m, per) in SWEEP.items():
            ax.plot(xs, per[p], color=c, marker=m, ms=3.0, lw=1.2, label=name)
        ax.plot([0], [PLAR[p]], ls="none", marker="*", ms=10, color=PURPLE, mec="white", mew=0.5,
                label="PLAR, Qwen3-VL-4B (10 latents)", zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels(BUDGETS, fontsize=6.3)
        ax.set_xlim(-0.35, 7.35)
        ax.set_ylim(0, 100)
        ax.set_title(PUZZLES[p], fontsize=7.5)
        ax.set_xlabel("Thinking tokens per move")
        ax.grid(True, color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Success (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, handlelength=2.0,
               columnspacing=1.4, labelspacing=0.3)
    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"app_budget.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.join(args.out, "app_budget.pdf"))
    for name, (_, _, per) in SWEEP.items():
        print(name, [round(sum(v) / 3, 1) for v in zip(*per)])


if __name__ == "__main__":
    main()
