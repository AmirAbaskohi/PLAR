"""Appendix qualitative example on a maze (maze_train seed 1008, 9x9, optimal 19 moves): the latent plan of the
Qwen3-VL-4B PLAR agent at its first move, and the episodes of PLAR, action-only fine-tuning and the text world model.
Numbers and decoded boards from the qualitative run (src/qualitative.py plan); screens are replayed from the seed.
  python scripts/paper_fig_maze_example.py --out figures/paper   -> app_maze_plan.pdf, app_maze_episodes.pdf"""
import argparse
import os
import sys

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from envs import env_class, optimal_plan  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42})
ENV, SEED = "maze_train", 1008
PURPLE, GRAY, ORANGE, RED = "#6250d6", "0.45", "#eb6834", "#d23a2a"
WALL, FLOOR, GOAL, AGENT = "#464646", "#d7d7d7", "#28aa3c", "#285ae6"

# decoded boards of the PLAR latents at move 0 that differ from the solver's (all other groups are exact)
DECODED_DIFF = {3: [(1, 1)], 4: [(1, 1), (1, 2)]}   # cells (row, col), 0-based: floor decoded as wall
# episodes (actions in order)
EPISODES = {
    "PLAR": "D D R R D D R R U U R R U U L L L L U",
    "Action-only": "U R D D R R U L R U" + " L R U" * 10,
    "Text world model": "D D R R U D D R R U U R R U U U U L L D D L L U",
}
DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
NAMES = {"U": "UP", "D": "DOWN", "L": "LEFT", "R": "RIGHT"}


def load():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"][ENV]
    return env_class(ENV, cfg)(seed=SEED, **cfg)


def draw(ax, env, player, wrong=(), title=None, bold=False, color="black"):
    n = env.n
    for r in range(n):
        for c in range(n):
            wall = (r, c) in env.walls or (r, c) in wrong
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=WALL if wall else FLOOR, edgecolor="#b4b4b4", lw=0.3))
            if (r, c) == env.goal:
                ax.add_patch(Rectangle((c + .15, r + .15), .7, .7, facecolor=GOAL, lw=0))
            if (r, c) in wrong:
                ax.add_patch(Rectangle((c + .04, r + .04), .92, .92, fill=False, edgecolor=RED, lw=1.3))
    ax.add_patch(Circle((player[1] + .5, player[0] + .5), .28, facecolor=AGENT, edgecolor="black", lw=0.6))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7, fontweight="bold" if bold else "normal", color=color, pad=3)


def path(env, acts):
    pos, cells, bumps = env.player, [env.player], []
    for a in acts.split():
        dr, dc = DIRS[a]
        nxt = (pos[0] + dr, pos[1] + dc)
        if nxt in env.walls:
            bumps.append((pos, nxt))
        else:
            pos = nxt
        cells.append(pos)
    return cells, bumps


def fig_plan(out):
    env = load()
    plan = optimal_plan(env, 4)
    states = [env.player] + [s for _, s in plan]
    moves = [None] + [a for a, _ in plan]
    fig, axes = plt.subplots(2, 6, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.12, "hspace": 0.28})
    draw(axes[0][0], env, env.player, title="input screen")
    axes[1][0].axis("off")
    for j in range(5):
        lab = "now" if j == 0 else f"t+{j}  {moves[j]}"
        draw(axes[0][j + 1], env, states[j], wrong=DECODED_DIFF.get(j, ()), title=lab, bold=j > 0)
        draw(axes[1][j + 1], env, states[j], title=lab, color="0.45")
    axes[0][0].text(-0.6, 0.5, "PLAR\nlatents\n(decoded)", transform=axes[0][0].transAxes, ha="right", va="center",
                    color=PURPLE, fontweight="bold", fontsize=7.5)
    axes[1][1].text(-0.6, 0.5, "solver\n(training\ntargets)", transform=axes[1][1].transAxes, ha="right", va="center",
                    color="0.45", fontweight="bold", fontsize=7.5)
    save(fig, out, "app_maze_plan")


def fig_episodes(out):
    env = load()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), gridspec_kw={"wspace": 0.15})
    styles = {"PLAR": (PURPLE, "PLAR: solved in 19 moves (optimal)"),
              "Action-only": (GRAY, "Action-only: fails (40-move limit)"),
              "Text world model": (ORANGE, "Text world model: solved in 24 moves")}
    for ax, (name, acts) in zip(axes, EPISODES.items()):
        c, title = styles[name]
        draw(ax, env, env.player, title=title, color=c if name == "PLAR" else "black", bold=name == "PLAR")
        cells, bumps = path(env, acts)
        xs, ys = [p[1] + .5 for p in cells], [p[0] + .5 for p in cells]
        ax.plot(xs, ys, color=c, lw=2.0, alpha=0.85, solid_capstyle="round", zorder=3)
        counts = {}
        for b in bumps:
            counts[b] = counts.get(b, 0) + 1
        for (p, w), k in counts.items():
            mx, my = (p[1] + w[1]) / 2 + .5, (p[0] + w[0]) / 2 + .5
            ax.plot([mx], [my], marker="x", color=RED, ms=6, mew=1.6, zorder=4)
            if k > 1:
                ax.text(mx + .3, my - .1, f"\u00d7{k}", color=RED, fontsize=7, fontweight="bold", va="center", zorder=5)
    save(fig, out, "app_maze_episodes")


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "paper"))
    a = ap.parse_args()
    fig_plan(a.out)
    fig_episodes(a.out)
