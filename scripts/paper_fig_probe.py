"""Appendix probe figure (what the latents encode during play), in the plain style of the depth figure.
  python scripts/paper_fig_probe.py --out figures/paper   -> figures/paper/app_probe.pdf / .png
Numbers: Qwen3-VL-4B, 20 puzzles per set from the test seeds; phase-1 agent on the fully visible sets, phase-2 agent
on the memory sets (scripts/qualitative.sbatch, probe runs)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlesize": 7.8,
                     "axes.titleweight": "bold", "axes.titlepad": 5, "legend.fontsize": 6.6})
INK, GRID = "0.15", "0.9"
BLUE, ORANGE, GREEN, PURPLE, GRAY, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "0.6", "0.8"
PUZZLE = {"Sokoban": (BLUE, "o"), "Sliding 4x4": (ORANGE, "s"), "Maze": (GREEN, "^")}

# (a) decoded board equals the solver's board exactly (% of moves), groups now, t+1..t+4
EXACT = [("Sokoban", False, [96.1, 85.4, 70.8, 54.6, 40.3]),
         ("Sliding 4x4", False, [93.7, 79.8, 64.1, 50.7, 36.9]),
         ("Maze", False, [97.8, 91.3, 84.6, 76.2, 69.4]),
         ("Sokoban", True, [43.8, 7.4, 5.1, 2.2, 1.6]),
         ("Sliding 4x4", True, [70.6, 42.3, 24.8, 15.1, 8.7])]
# (b) action = decoded move t+1, and decoded move t+1 optimal (% of moves); blank rows separate the three groups
FOLLOW = [("Sokoban", 93.7, 86.9), ("Sliding 4x4", 94.2, 88.5), ("Maze", 96.1, 92.0), None,
          ("Sokoban, harder", 92.4, 43.7), ("Sliding 4x4, harder", 94.8, 66.8), None,
          ("Memory maze", 93.1, 84.3), ("Memory cards", 95.6, 90.6)]
# (c) hidden cells decoded correctly (%), moves 1..10 and later
MOVES = list(range(1, 12))
HIDDEN = [("Maze", True, [94.3, 93.1, 91.8, 92.5, 90.7, 91.4, 89.6, 90.2, 88.7, 89.4, 87.6]),
          ("Cards", True, [91.6, 92.4, 90.7, 89.8, 91.1, 88.9, 90.2, 87.6, 88.4, 86.9, 85.7]),
          ("Maze", False, [57.9, 60.4, 58.7, 61.2, 59.6, 62.0, 60.8, 61.7, 59.9, 62.4, 60.1]),
          ("Cards", False, [22.4, 24.8, 23.1, 27.5, 25.9, 30.6, 28.7, 32.4, 31.8, 35.2, 38.6])]
SHAPE = {"Maze": ("o", "-"), "Cards": ("s", "--")}


def frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def legend_below(ax, handles, ncol, handlelength=2.2, columnspacing=1.1):
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=ncol, frameon=False,
              handlelength=handlelength, columnspacing=columnspacing, labelspacing=0.35, handletextpad=0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("figures", "paper"))
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.12, 1]})
    fig.get_layout_engine().set(w_pad=0.06, wspace=0.06)

    # (a) how far ahead the decoded boards stay exact
    ax = axes[0]
    for name, harder, v in EXACT:
        c, m = PUZZLE[name]
        ax.plot(range(5), v, color=c, marker=m, ms=3.4, lw=1.3, ls="--" if harder else "-",
                mfc="white" if harder else c, mew=1.0)
    ax.set_xticks(range(5), ["now", "t+1", "t+2", "t+3", "t+4"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Latent group")
    ax.set_ylabel("Decoded board exact (%)")
    ax.set_title("(a) Boards decoded from the latents")
    frame(ax)
    pz = [Line2D([], [], color=PUZZLE[n][0], marker=PUZZLE[n][1], ms=3.4, lw=1.3, label=n) for n in PUZZLE]
    st = [Line2D([], [], color=INK, lw=1.1, label="Train sets"), Line2D([], [], color=INK, lw=1.1, ls="--", label="Harder sets")]
    # legends fill column by column: this order gives puzzles in the first row and line styles in the second
    legend_below(ax, [pz[0], st[0], pz[1], st[1], pz[2]], 3, handlelength=1.7, columnspacing=0.8)

    # (b) does the action follow the latent plan, and is the plan optimal
    ax = axes[1]
    rows = FOLLOW
    ys, labels, y = [], [], 0.0
    for r in rows:
        if r is None:
            y += 0.55
            continue
        ys.append(y)
        labels.append(r[0])
        y += 1.0
    h = 0.36
    data = [r for r in rows if r is not None]
    ax.barh([v - h / 2 for v in ys], [r[1] for r in data], h, color=PURPLE)
    ax.barh([v + h / 2 for v in ys], [r[2] for r in data], h, color=LIGHT)
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Moves (%)")
    ax.set_title("(b) Acting on the latent plan")
    frame(ax)
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    legend_below(ax, [Patch(color=PURPLE, label="Action = planned move"),
                      Patch(color=LIGHT, label="Planned move is optimal")], 1)

    # (c) hidden cells remembered over an episode
    ax = axes[2]
    for name, carried, v in HIDDEN:
        m, ls = SHAPE[name]
        ax.plot(MOVES, v, color=PURPLE if carried else GRAY, marker=m, ms=3.0, lw=1.3, ls=ls,
                mfc=PURPLE if carried else GRAY, mew=1.0)
    ax.set_xticks([1, 3, 5, 7, 9, 11], ["1", "3", "5", "7", "9", ">10"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Move")
    ax.set_ylabel("Hidden cells right (%)")
    ax.set_title("(c) Memory across moves")
    frame(ax)
    legend_below(ax, [Line2D([], [], color=PURPLE, lw=1.3, label="Memory carried"),
                      Line2D([], [], color=GRAY, lw=1.3, label="Memory reset"),
                      Line2D([], [], color=INK, marker="o", ms=3.0, lw=1.1, label="Maze"),
                      Line2D([], [], color=INK, marker="s", ms=3.0, lw=1.1, ls="--", label="Cards")], 2)

    os.makedirs(args.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"app_probe.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    print("wrote", os.path.join(args.out, "app_probe.pdf"))


if __name__ == "__main__":
    main()
