"""Appendix probe figure (what the latents encode during play), in the plain style of the depth figure.
  python scripts/paper_fig_probe.py --out figures/paper   -> figures/paper/app_probe.pdf
Numbers: Qwen3-VL-4B, 20 puzzles per set from the test seeds; phase-1 agent on the fully visible sets, phase-2 agent
on the memory sets (src/qualitative.py probe)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 6.5})
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "0.6"

# (a) decoded board equals the solver's board exactly (% of moves), groups now, t+1..t+4
EXACT = [("Sokoban", [96.1, 85.4, 70.8, 54.6, 40.3], BLUE, "o", "-"),
         ("Sliding 4x4", [93.7, 79.8, 64.1, 50.7, 36.9], ORANGE, "s", "-"),
         ("Maze", [97.8, 91.3, 84.6, 76.2, 69.4], GREEN, "^", "-"),
         ("Sokoban, harder", [43.8, 7.4, 5.1, 2.2, 1.6], BLUE, "o", "--"),
         ("Sliding 4x4, harder", [70.6, 42.3, 24.8, 15.1, 8.7], ORANGE, "s", "--")]
# (b) action = decoded move t+1, and decoded move t+1 optimal (% of moves)
FOLLOW = [("Sokoban", 93.7, 86.9), ("Sliding\n4x4", 94.2, 88.5), ("Maze", 96.1, 92.0),
          ("Sokoban\nharder", 92.4, 43.7), ("Sliding\nharder", 94.8, 66.8),
          ("Memory\nmaze", 93.1, 84.3), ("Memory\ncards", 95.6, 90.6)]
# (c) hidden cells decoded correctly (%), moves 1..10 and later
MOVES = list(range(1, 12))
HIDDEN = [("Maze, memory carried", [94.3, 93.1, 91.8, 92.5, 90.7, 91.4, 89.6, 90.2, 88.7, 89.4, 87.6], PURPLE, "o", "-"),
          ("Cards, memory carried", [91.6, 92.4, 90.7, 89.8, 91.1, 88.9, 90.2, 87.6, 88.4, 86.9, 85.7], PURPLE, "s", "--"),
          ("Maze, memory reset", [57.9, 60.4, 58.7, 61.2, 59.6, 62.0, 60.8, 61.7, 59.9, 62.4, 60.1], GRAY, "o", "-"),
          ("Cards, memory reset", [22.4, 24.8, 23.1, 27.5, 25.9, 30.6, 28.7, 32.4, 31.8, 35.2, 38.6], GRAY, "s", "--")]


def style(ax, ylabel=None):
    ax.set_ylim(0, 100)
    ax.grid(True, color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def legend(ax, ncol, **kw):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, handlelength=2.0,
              columnspacing=0.8, labelspacing=0.2, handletextpad=0.4, fontsize=6.2, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("figures", "paper"))
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.05, 1]})

    ax = axes[0]
    for name, v, c, m, ls in EXACT:
        ax.plot(range(5), v, color=c, marker=m, ms=3.2, lw=1.2, ls=ls, label=name)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["now", "t+1", "t+2", "t+3", "t+4"])
    ax.set_xlabel("(a) Latent group")
    style(ax, "Decoded board exact (%)")
    legend(ax, 2)

    ax = axes[1]
    ys = [0, 1, 2, 3.4, 4.4, 5.8, 6.8]
    h = 0.38
    ax.barh([y - h / 2 for y in ys], [f[1] for f in FOLLOW], h, color=PURPLE, label="Action = planned move")
    ax.barh([y + h / 2 for y in ys], [f[2] for f in FOLLOW], h, color="0.78", label="Planned move is optimal")
    ax.set_yticks(ys)
    ax.set_yticklabels([f[0].replace("\n", " ") for f in FOLLOW], fontsize=6.5)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("(b) Moves (%)")
    ax.grid(True, axis="x", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    legend(ax, 1)

    ax = axes[2]
    for name, v, c, m, ls in HIDDEN:
        ax.plot(MOVES, v, color=c, marker=m, ms=2.8, lw=1.2, ls=ls, label=name.replace("memory ", ""))
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set_xticklabels(["1", "3", "5", "7", "9", ">10"])
    ax.set_xlabel("(c) Move")
    style(ax, "Hidden cells right (%)")
    legend(ax, 2)

    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"app_probe.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.join(args.out, "app_probe.pdf"))


if __name__ == "__main__":
    main()
