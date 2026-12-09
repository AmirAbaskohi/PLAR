"""Test-time depth figure of the paper (one column): Qwen3-VL-4B trained with four lookahead steps, run with
0-8 steps at test time, vs. Coconut and visual-feature latents.
  python scripts/paper_fig_lookahead.py --out figures        -> figures/depth.pdf
Numbers: success (%), mean of hanoi_long, maze_big, sliding4_long, sokoban_long, three seeds (depth-sweep runs)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 6.3})
X = [0, 1, 2, 4, 8]
SERIES = [("PLAR (ours)", [32.0, 37.8, 43.8, 50.5, 53.3], "#6250d6", "o"),
          ("Visual-feature latents", [33.5, 36.8, 40.5, 44.0, 45.0], "#e87ba4", "s"),
          ("Coconut", [42.0, 42.8, 42.5, 43.0, 42.3], "#c98500", "^")]
ACTION_ONLY = 38.3
TRAINED = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for name, v, c, m in SERIES:
        ax.plot(X, v, color=c, marker=m, ms=3.6, lw=1.3, label=name)
    ax.axhline(ACTION_ONLY, color="0.45", lw=1.0, ls="--", label="Action-only")
    ax.axvline(TRAINED, color="0.6", lw=0.8, ls=":")
    ax.text(TRAINED + 0.12, 30.0, "trained depth", fontsize=6.5, color="0.4", va="bottom")
    ax.set_xticks(X)
    ax.set_xlim(-0.3, 8.3)
    ax.set_ylim(29, 56)
    ax.set_xlabel("Lookahead steps at test time")
    ax.set_ylabel("Success on harder puzzles (%)")
    ax.grid(True, color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=2.0,
              columnspacing=1.2, labelspacing=0.25, fontsize=6.5)
    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"depth.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.join(args.out, "depth.pdf"))


if __name__ == "__main__":
    main()
