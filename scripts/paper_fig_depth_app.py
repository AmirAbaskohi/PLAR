"""Appendix version of the test-time depth figure (Fig. 4 of the paper) for Gemma 4 E4B and GLM-4.1V-9B.
  python scripts/paper_fig_depth_app.py --out figures/paper   -> figures/paper/app_depth.pdf
Numbers: success (%), mean of hanoi_long, maze_big, sliding4_long, sokoban_long, three seeds (depth-sweep runs)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 6.5})
X = [0, 1, 2, 4, 8]
TRAINED = 4
STYLE = {"PLAR (ours)": ("#6250d6", "o"), "Visual-feature latents": ("#e87ba4", "s"), "Coconut": ("#c98500", "^")}
MODELS = {
    "Gemma 4 E4B": ({"PLAR (ours)": [27.8, 33.0, 39.3, 45.8, 48.5],
                     "Visual-feature latents": [28.5, 31.0, 34.8, 38.3, 39.0],
                     "Coconut": [36.8, 37.5, 37.0, 37.8, 36.5]}, 34.0),
    "GLM-4.1V-9B": ({"PLAR (ours)": [48.8, 53.3, 57.3, 60.8, 62.0],
                     "Visual-feature latents": [49.8, 51.5, 53.3, 55.0, 55.5],
                     "Coconut": [55.5, 56.0, 55.8, 56.5, 55.3]}, 54.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("figures", "paper"))
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw={"wspace": 0.25})
    for ax, (model, (series, action_only)) in zip(axes, MODELS.items()):
        for name, v in series.items():
            c, m = STYLE[name]
            ax.plot(X, v, color=c, marker=m, ms=3.6, lw=1.3, label=name)
        ax.axhline(action_only, color="0.45", lw=1.0, ls="--", label="Action-only")
        ax.axvline(TRAINED, color="0.6", lw=0.8, ls=":")
        lo = min(min(v) for v in series.values()) - 3
        ax.text(TRAINED + 0.12, lo + 0.6, "trained depth", fontsize=6.5, color="0.4", va="bottom")
        ax.set_xticks(X)
        ax.set_xlim(-0.3, 8.3)
        ax.set_ylim(lo, max(max(v) for v in series.values()) + 3)
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.set_xlabel("Lookahead steps at test time")
        ax.set_title(model, fontsize=7.5)
        ax.grid(True, color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Success on harder puzzles (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False, handlelength=2.0,
               columnspacing=1.4)
    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"app_depth.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.join(args.out, "app_depth.pdf"))


if __name__ == "__main__":
    main()
