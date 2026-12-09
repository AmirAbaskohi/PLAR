"""Appendix figure: one example screen per puzzle type, plus the second screen of the two memory puzzles.
Writes figures/paper/app_puzzles.pdf/.png. Run from the repo root: python scripts/paper_fig_puzzles.py"""
import os
import sys

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from envs import env_class, optimal_plan  # noqa: E402

plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42})
ENVS = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"]


def make(name, want=None, start=1000):
    cfg = ENVS[name]
    for seed in range(start, start + 200):
        env = env_class(name, cfg)(seed=seed, **cfg)
        if want is None or want(env):
            return env
    raise RuntimeError(name)


panels = []
e = make("sokoban_train"); panels.append(("Sokoban", e.render()))
e = make("sliding4_train", lambda v: v.goal_shown); panels.append(("Sliding puzzle", e.render()))
e = make("lightsout_train", lambda v: v.goal_shown and v.n == 4); panels.append(("Lights Out", e.render()))
e = make("hanoi_train", lambda v: v.disks == 5); panels.append(("Tower of Hanoi", e.render()))
e = make("maze_train"); panels.append(("Maze", e.render()))
e = make("mazemem_train"); first = e.render()
e.step(optimal_plan(e, 1)[0][0])
panels += [("Memory maze, move 1", first), ("Memory maze, move 2", e.render())]
e = make("cards_train", lambda v: (v.rows, v.cols) == (3, 4)); first = e.render()
e.step((1, 1)); panels += [("Memory cards, move 1", first), ("Memory cards, move 2", e.render())]

# two rows, each centered: 5 panels on top, 4 below (half-panel offset), on a 10-column grid
fig = plt.figure(figsize=(7.0, 3.1))
gs = fig.add_gridspec(2, 10, wspace=0.5, hspace=0.3)
slots = [gs[0, 2 * i:2 * i + 2] for i in range(5)] + [gs[1, 2 * i + 1:2 * i + 3] for i in range(4)]
for slot, (title, img) in zip(slots, panels):
    ax = fig.add_subplot(slot)
    ax.imshow(img)
    ax.set_title(title, fontsize=6.5, pad=3)
    ax.axis("off")
out = os.path.join(ROOT, "figures", "paper")
os.makedirs(out, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, f"app_puzzles.{ext}"), dpi=300, bbox_inches="tight")
print("saved", out)
