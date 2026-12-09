"""Paper versions of the qualitative figures, drawn from the tables of the qualitative runs (boards as text rows
joined by "/"). Screens are re-rendered by replaying each episode's actions from its seed.
  python scripts/paper_qual_figs.py --out figures/qualitative_paper
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from envs import env_class  # noqa: E402
try:  # qualitative.py imports torch; without torch, load only its draw_board (plain PIL drawing)
    from qualitative import draw_board  # noqa: E402
except ImportError:
    import ast

    from PIL import Image, ImageDraw
    _src = open(os.path.join(ROOT, "src", "qualitative.py")).read()
    _fn = next(n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == "draw_board")
    _ns = {"Image": Image, "ImageDraw": ImageDraw, "GRAY": "#8a8984"}
    exec(compile(ast.Module(body=[_fn], type_ignores=[]), "qualitative.py", "exec"), _ns)
    draw_board = _ns["draw_board"]

INK, INK2, GRAY, RED, PURPLE, GRID = "#1f1e1b", "#55534c", "#8a8984", "#d23a2a", "#6250d6", "#e4e2dc"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.titlesize": 7.5, "axes.titlepad": 2.5, "axes.edgecolor": "#c9c8c3",
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK2})
ENVS = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"]
SOKO = ".#o$*@+"

# ---------------------------------------------------------------------------------------------
# Data (tables returned by the qualitative runs, Qwen3-VL-4B)
# ---------------------------------------------------------------------------------------------
Q1 = {"env": "sokoban_long", "seed": 1007, "t": 2,
      "dec_moves": [None, "RIGHT", "RIGHT", "RIGHT", "UP", "LEFT", "DOWN"],
      "dec": ["######/#..o.#/#..###/#..$.#/#@...#/######", "######/#..o.#/#..###/#..$.#/#.@..#/######",
              "######/#..o##/#..###/#..$.#/#..@.#/######", "######/#..o.#/#...##/#..$.#/#...@#/######",
              "######/#..o##/#...##/#..$@#/#....#/######", "######/#..o##/#...##/#.$@.#/##...#/######",
              "######/#..o##/#...##/##$..#/##.@.#/######"],
      "sol_moves": [None, "RIGHT", "RIGHT", "RIGHT", "UP", "LEFT", "DOWN"],
      "sol": ["######/#..o.#/#..###/#..$.#/#@...#/######", "######/#..o.#/#..###/#..$.#/#.@..#/######",
              "######/#..o.#/#..###/#..$.#/#..@.#/######", "######/#..o.#/#..###/#..$.#/#...@#/######",
              "######/#..o.#/#..###/#..$@#/#....#/######", "######/#..o.#/#..###/#.$@.#/#....#/######",
              "######/#..o.#/#..###/#.$..#/#..@.#/######"]}
Q2 = [("PLAR", True, "UP, DOWN, RIGHT, RIGHT, RIGHT, UP, LEFT, DOWN, LEFT, UP, UP, LEFT, UP, RIGHT"),
      ("Action-only", False, "RIGHT, RIGHT, RIGHT, UP, LEFT, DOWN, LEFT, LEFT, UP, UP, RIGHT, DOWN"),
      ("Text reasoning", False, "RIGHT, LEFT, UP, UP, RIGHT, DOWN, RIGHT")]
Q4 = {"t": 4, "episodes": [("Before RL", False, "RIGHT, RIGHT, RIGHT, UP, DOWN, LEFT, LEFT, LEFT, UP, RIGHT, RIGHT"),
                           ("After RL", True, "RIGHT, RIGHT, RIGHT, UP, LEFT, DOWN, LEFT, UP, UP, LEFT, UP, RIGHT")],
      "rows": [("Before RL", "DOWN"), ("After RL", "LEFT")],
      "moves": [None, "LEFT", "DOWN", "LEFT", "UP"],
      "boards": ["######/#..o.#/#..###/#..$@#/#....#/######", "######/#..o.#/#..###/#.$@.#/#....#/######",
                 "######/#..o.#/#..###/#.$..#/#..@.#/######", "######/#..o.#/#..###/#.$..#/#.@..#/######",
                 "######/#..o.#/#.$###/#.@..#/#....#/######"]}
# p2-ours on mazemem_train seed 6522 (a puzzle outside the evaluation seeds, picked for the figure), memory carried vs.
# reset; the reset episode was capped at 24 moves for the figure (the benchmark limit is 40).
Q3 = {"env": "mazemem_train", "render_seed": 6522,
      "carried": (True, "RIGHT, RIGHT, DOWN, DOWN, RIGHT, RIGHT, DOWN, DOWN"),
      "reset": (False, "RIGHT, RIGHT, DOWN, UP, DOWN, UP, DOWN, UP, DOWN, UP, DOWN, UP, DOWN, UP, DOWN, UP, DOWN, UP, DOWN, UP, "
                       "DOWN, UP, DOWN, UP"),
      "rows": [(0, "#######/#@..#.#/###.#.#/#.#...#/#.###.#/#....G#/#######",
                "#######/#@..#.#/###.#.#/#.#...#/#.###.#/#....G#/#######",
                "#######/#@..#.#/###.#.#/#.#...#/#.###.#/#....G#/#######", None, None),
               (1, "#######/#.@.#.#/###.#.#/#.#...#/#.###.#/#....G#/#######",
                "#######/#.@.###/###.#.#/#.#...#/#.###.#/#....G#/#######",
                "#######/#.@.#.#/###..##/##..#.#/#....##/##...##/#######", "18/19", "8/19"),
               (3, "#######/#...#.#/###@#.#/#.#...#/#.###.#/#....G#/#######",
                "#######/#...###/###@#.#/#.#...#/#.###.#/#....G#/#######",
                "#######/#...#.#/#.#@###/###...#/#....##/##...##/#######", "15/16", "7/16"),
               (4, "#######/#...#.#/###.#.#/#.#@..#/#.###.#/#....G#/#######",
                "#######/#...###/###.#.#/#.#@..#/#.###.#/#....G#/#######",
                "#######/#...#.#/#.#.###/###@..#/#.#####/##...##/#######", "15/16", "10/16"),
               (6, "#######/#...#.#/###.#.#/#.#..@#/#.###.#/#....G#/#######",
                "#######/#...###/#####.#/#.#..@#/#.###.#/#....G#/#######",
                "#######/#...#.#/#..##.#/##...@#/#...#.#/##...##/#######", "17/19", "10/19"),
               (7, "#######/#...#.#/###.#.#/#.#...#/#.###@#/#....G#/#######",
                "#######/#...###/#####.#/#.#...#/#.###@#/#....G#/#######",
                "#######/#...#.#/#..#.##/##....#/#...#@#/##...G#/#######", "17/19", "9/19")]}
Q5A = {"sokoban_train": [96.1, 85.4, 70.8, 54.6, 40.3], "sliding4_train": [93.7, 79.8, 64.1, 50.7, 36.9],
       "maze_train": [97.8, 91.3, 84.6, 76.2, 69.4], "sokoban_long": [43.8, 7.4, 5.1, 2.2, 1.6],
       "sliding4_long": [70.6, 42.3, 24.8, 15.1, 8.7]}
Q5A_CELL = {"sokoban_train": [99.8, 99.2, 98.5, 97.1, 95.9], "sliding4_train": [99.5, 98.4, 97.0, 95.9, 94.3],
            "maze_train": [99.9, 99.6, 99.1, 98.5, 97.8], "sokoban_long": [97.2, 95.4, 94.1, 92.9, 91.4],
            "sliding4_long": [97.6, 95.8, 94.2, 92.7, 91.3]}
Q5B = [("Sokoban", 93.7, 86.9), ("Sliding 4x4", 94.2, 88.5), ("Maze", 96.1, 92.0), ("Sokoban\nlong", 92.4, 43.7),
       ("Sliding 4x4\nlong", 94.8, 66.8), ("Memory\nmaze", 93.1, 84.3), ("Memory\ncards", 95.6, 90.6)]
Q5C = {("mazemem", "carried"): [94.3, 93.1, 91.8, 92.5, 90.7, 91.4, 89.6, 90.2, 88.7, 89.4, 87.6],
       ("mazemem", "reset"): [57.9, 60.4, 58.7, 61.2, 59.6, 62.0, 60.8, 61.7, 59.9, 62.4, 60.1],
       ("cards", "carried"): [91.6, 92.4, 90.7, 89.8, 91.1, 88.9, 90.2, 87.6, 88.4, 86.9, 85.7],
       ("cards", "reset"): [22.4, 24.8, 23.1, 27.5, 25.9, 30.6, 28.7, 32.4, 31.8, 35.2, 38.6]}


# ---------------------------------------------------------------------------------------------
def grid(s):
    return [[SOKO.index(ch) for ch in row] for row in s.split("/")]


def screens(env_name, seed, actions):
    cfg = ENVS[env_name]
    env = env_class(env_name, cfg)(seed=seed, **cfg)
    frames = [env.render()]
    for a in actions:
        ok, _ = env.step(env.parse(a))
        assert ok, (env_name, seed, a)
        frames.append(env.render())
    return frames, env


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def board_ax(ax, img, title=None, color=INK, weight="normal"):
    ax.imshow(img)
    clean(ax)
    if title:
        ax.set_title(title, color=color, fontweight=weight)


def row_label(ax, text, color=INK):
    ax.set_ylabel(text, rotation=0, ha="right", va="center", fontweight="bold", color=color, labelpad=6, fontsize=7.5)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


# ---------------------------------------------------------------------------------------------
def fig_plan(out, depth=4):
    """Q1 (depth 4) / Q6 (depth 6): input screen, decoded latent boards with moves, solver's boards."""
    d = Q1
    acts = Q2[0][2].split(", ")
    frames, _ = screens(d["env"], d["seed"], acts[:d["t"]])
    n = depth + 2
    fig, axes = plt.subplots(2, n, figsize=(0.98 * n, 2.05), gridspec_kw={"wspace": 0.07, "hspace": 0.22})
    board_ax(axes[0][0], frames[-1], "input screen")
    row_label(axes[0][0], "PLAR\nlatents\n(decoded)", PURPLE)
    axes[1][0].axis("off")
    axes[1][0].text(1.0, 0.5, "solver\n(training\ntargets)", ha="right", va="center", fontweight="bold", color=GRAY,
                    transform=axes[1][0].transAxes)
    for j in range(depth + 1):
        dec, sol = grid(d["dec"][j]), grid(d["sol"][j])
        head = "now" if j == 0 else f"t+{j}  {d['dec_moves'][j]}"
        ok_move = j == 0 or d["dec_moves"][j] == d["sol_moves"][j]
        board_ax(axes[0][j + 1], draw_board("sokoban", dec, truth=sol, s=48), head, color=INK if ok_move else RED,
                 weight="bold" if j else "normal")
        board_ax(axes[1][j + 1], draw_board("sokoban", sol, s=48),
                 "now" if j == 0 else f"t+{j}  {d['sol_moves'][j]}", color=GRAY)
    if depth > 4:  # mark the trained depth
        x = (axes[0][5].get_position().x1 + axes[0][6].get_position().x0) / 2
        fig.add_artist(plt.Line2D([x, x], [0.04, 0.98], transform=fig.transFigure, color=GRAY, lw=0.8, ls=(0, (3, 2))))
        fig.text(x + 0.005, 0.995, "beyond trained depth", color=GRAY, fontsize=6.5, ha="left", va="bottom")
    save(fig, out, f"q1_latent_plan_k{depth}")


def filmstrip(out, name, env_name, seed, episodes, n_cols=8, labels_color=None):
    rows = []
    for label, solved, acts in episodes:
        acts = acts.split(", ")
        frames, env = screens(env_name, seed, acts)
        rows.append((label, solved, acts, frames))
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(6.9, 1.02 * len(rows)),
                             gridspec_kw={"wspace": 0.06, "hspace": 0.28}, squeeze=False)
    for i, (label, solved, acts, frames) in enumerate(rows):
        T = len(acts)
        idx = sorted({round(x * T / (n_cols - 1)) for x in range(n_cols)})
        while len(idx) < n_cols:
            idx.append(None)
        for j, t in enumerate(idx):
            ax = axes[i][j]
            if t is None:
                ax.axis("off")
                continue
            if t == T:
                title, col = ("solved", PURPLE) if solved else ("dead end", RED)
            else:
                title, col = f"{t}: {acts[t]}", INK
            board_ax(ax, frames[t], title, color=col, weight="bold" if t == T else "normal")
        row_label(axes[i][0], f"{label}\n{'solved' if solved else 'dead end'} in {T}", (labels_color or {}).get(label, INK))
    save(fig, out, name)


def fig_rl_divergence(out):
    d = Q4
    acts = d["episodes"][1][2].split(", ")
    frames, _ = screens("sokoban_long", 1007, acts[:d["t"]])
    sol = [grid(b) for b in d["boards"]]
    fig, axes = plt.subplots(3, 6, figsize=(6.0, 3.05), gridspec_kw={"wspace": 0.07, "hspace": 0.3})
    for i, (label, act) in enumerate(d["rows"]):
        follows = act == d["moves"][1]
        board_ax(axes[i][0], frames[-1], f"acts {act}", color=PURPLE if follows else RED, weight="bold")
        row_label(axes[i][0], label)
        for j in range(5):
            board_ax(axes[i][j + 1], draw_board("sokoban", sol[j], truth=sol[j], s=48),
                     "now" if j == 0 else f"t+{j}  {d['moves'][j]}")
    axes[2][0].axis("off")
    axes[2][0].text(1.0, 0.5, "solver", ha="right", va="center", fontweight="bold", color=GRAY, transform=axes[2][0].transAxes)
    for j in range(5):
        board_ax(axes[2][j + 1], draw_board("sokoban", sol[j], s=48), "now" if j == 0 else f"t+{j}  {d['moves'][j]}", color=GRAY)
    save(fig, out, "q4_rl_divergence")


def draw_memory(out, name, env_name, seed, carried, reset, cols, note=None):
    """Q3 layout. carried / reset: (solved, actions list, stopped-early note or None); cols: (decision, true board,
    decoded carried, decoded reset) as class grids. Screens are replayed from the seed with the carried actions."""
    from matplotlib.gridspec import GridSpec
    cfg = ENVS[env_name]
    env = env_class(env_name, cfg)(seed=seed, **cfg)
    frames, pos = [env.render()], [env.player]
    for a in carried[1]:
        ok, _ = env.step(env.parse(a))
        assert ok, (env_name, seed, a)
        frames.append(env.render())
        pos.append(env.player)
    fig = plt.figure(figsize=(6.9, 3.05))
    gs = GridSpec(3, len(cols) + 2, figure=fig, width_ratios=[1] * len(cols) + [0.15, 2.3], wspace=0.08, hspace=0.32)
    for c, (t, T, car, res) in enumerate(cols):
        p = pos[t]
        hidden = None if t == 0 else [[max(abs(r - p[0]), abs(q - p[1])) > 1 for q in range(len(T[0]))] for r in range(len(T))]
        ax = fig.add_subplot(gs[0, c])
        board_ax(ax, frames[t], "decision 0\n(full view)" if t == 0 else f"decision {t}")
        if c == 0:
            row_label(ax, "screen")
        for i, (b, lab, colr) in enumerate([(car, "memory\ncarried", PURPLE), (res, "memory\nreset", RED)], 1):
            ax = fig.add_subplot(gs[i, c])
            if hidden is None:
                title = "all visible"
            else:  # interior hidden cells (the border is always wall)
                cells = [(r, q) for r in range(1, len(T) - 1) for q in range(1, len(T[0]) - 1) if hidden[r][q]]
                title = f"hidden {sum(b[r][q] == T[r][q] for r, q in cells)}/{len(cells)}"
            board_ax(ax, draw_board("maze", b, truth=T, hidden=hidden, s=40), title)
            ax.title.set_fontsize(6.6)
            if c == 0:
                row_label(ax, lab, colr)
    ax = fig.add_subplot(gs[0:2, len(cols) + 1])   # paths in the top two rows, legend in the third
    ax.set_anchor("N")
    full = env_class(env_name, cfg)(seed=seed, **dict(cfg, view=None))
    board_ax(ax, full.render(), "paths")
    D = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
    for (solved, acts, stop), colr, ls, off, lab in [(carried, PURPLE, "-", -4, "memory carried"),
                                                     (reset, RED, (0, (3, 1.5)), 4, "memory reset")]:
        p, pts = full.player, [full.player]
        for a in acts:
            q = (p[0] + D[a][0], p[1] + D[a][1])
            if q not in full.walls:
                p = q
            pts.append(p)
        if solved:
            what = f"solved in {len(acts)} moves"
        else:
            what = f"not solved\n(stopped after {len(acts)} moves)" if stop else f"failed after {len(acts)} moves"
        ax.plot([q * 40 + 20 + off for _, q in pts], [r * 40 + 20 + off for r, _ in pts], color=colr, ls=ls, lw=2,
                label=f"{lab}:\n{what}")
    lax = fig.add_subplot(gs[2, len(cols) + 1])
    lax.axis("off")
    lax.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.2, loc="center", handlelength=1.8,
               labelspacing=0.8, borderaxespad=0)
    if note:
        fig.text(0.0, -0.02, note, fontsize=6.3, color=RED, ha="left", va="top")
    save(fig, out, name)


def fig_memory_example(out):
    """Q3 from the tables of the p2-ours run on mazemem_train seed 6522 (reset episode capped at 24 moves)."""
    d = Q3
    mg = lambda b: [[".#G@".index(ch) for ch in row] for row in b.split("/")]
    cols = [(t, mg(true), mg(car), mg(res)) for t, true, car, res, _, _ in d["rows"]]
    draw_memory(out, f"q3_memory_{d['env']}_{d['render_seed']}", d["env"], d["render_seed"],
                (d["carried"][0], d["carried"][1].split(", "), None),
                (d["reset"][0], d["reset"][1].split(", "), "episode capped at 24 moves"), cols)


def fig_memory_compact(out, picks=(0, 3, 7)):
    """One-column version of Q3: three decisions (columns) x screen / memory carried / memory reset (rows)."""
    d = Q3
    cfg = ENVS[d["env"]]
    mg = lambda b: [[".#G@".index(ch) for ch in row] for row in b.split("/")]
    env = env_class(d["env"], cfg)(seed=d["render_seed"], **cfg)
    frames, pos = [env.render()], [env.player]
    for a in d["carried"][1].split(", "):
        env.step(env.parse(a))
        frames.append(env.render())
        pos.append(env.player)
    rows = {t: (mg(true), mg(car), mg(res)) for t, true, car, res, _, _ in d["rows"]}
    fig, axes = plt.subplots(3, len(picks), figsize=(3.3, 3.25), gridspec_kw={"wspace": 0.06, "hspace": 0.22})
    for c, t in enumerate(picks):
        T, car, res = rows[t]
        p = pos[t]
        hidden = None if t == 0 else [[max(abs(r - p[0]), abs(q - p[1])) > 1 for q in range(len(T[0]))] for r in range(len(T))]
        board_ax(axes[0][c], frames[t], "decision 0 (full view)" if t == 0 else f"decision {t}")
        for i, b in enumerate((car, res), 1):
            if hidden is None:
                title = "all visible"
            else:
                cells = [(r, q) for r in range(1, len(T) - 1) for q in range(1, len(T[0]) - 1) if hidden[r][q]]
                title = f"{sum(b[r][q] == T[r][q] for r, q in cells)}/{len(cells)} hidden right"
            board_ax(axes[i][c], draw_board("maze", b, truth=T, hidden=hidden, s=40), title)
    for ax in axes.flat:
        ax.title.set_fontsize(6.4)
    for i, (lab, colr) in enumerate([("screen", INK), ("memory\ncarried", PURPLE), ("memory\nreset", RED)]):
        row_label(axes[i][0], lab, colr)
        axes[i][0].yaxis.label.set_fontsize(7)
    save(fig, out, f"q3_memory_compact_{d['env']}_{d['render_seed']}")


def fig_memory_json(out, path, n_cols=6):
    """The empirical Q3 from src/qualitative.py memory (JSON with the carried episode, the reset decoding on the same
    screens, and the reset episode), played by the checkpoint on an evaluation seed with the standard move limit."""
    import json
    d = json.load(open(path))
    car, rst = d["carried"], d["reset"]
    limit = ENVS[car["env"]].get("max_steps", 30)
    T = len(car["steps"])
    picks = sorted({0} | {round(1 + x * (T - 2) / (n_cols - 2)) for x in range(n_cols - 1)})[:n_cols] if T > 1 else [0]
    cols = [(t, car["steps"][t]["truth"][0], car["steps"][t]["decoded"][0], car["steps"][t]["reset"][0]) for t in picks]
    stop = lambda r: None if (r["solved"] or len(r["steps"]) >= limit) else f"stopped before the {limit}-move limit"
    print(f"{car['env']} seed {car['seed']}: carried {'solved' if car['solved'] else 'failed'} in {T}, "
          f"reset {'solved' if rst['solved'] else 'failed'} in {len(rst['steps'])} (limit {limit})")
    draw_memory(out, f"q3_memory_{car['env']}_{car['seed']}", car["env"], car["seed"],
                (car["solved"], [st["action"] for st in car["steps"]], stop(car)),
                (rst["solved"], [st["action"] for st in rst["steps"]], stop(rst)), cols)


def fig_probe(out):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1.25, 1]})
    below = dict(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(-0.02, -0.27), handlelength=1.7,
                 columnspacing=0.9, handletextpad=0.4, labelspacing=0.25)
    # (a) decoded board exact match vs lookahead
    ax = axes[0]
    col = {"sokoban": "#2a78d6", "sliding4": "#eb6834", "maze": "#1baf7a"}
    for k, v in Q5A.items():
        hard = k.endswith("long")
        ax.plot(range(5), v, color=col[k.split("_")[0]], lw=1.5, ls=(0, (3, 1.5)) if hard else "-", marker="o", ms=3,
                markeredgecolor="white", markeredgewidth=0.6, clip_on=False)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["now"] + [f"t+{j}" for j in range(1, 5)])
    ax.set_xlim(-0.2, 4.2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("decoded board exact (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(a) board from each group", loc="left", color=INK, fontweight="bold")
    hands = [Line2D([], [], color=c, lw=1.5) for c in col.values()] + \
            [Line2D([], [], color=GRAY, lw=1.5), Line2D([], [], color=GRAY, lw=1.5, ls=(0, (3, 1.5)))]
    ax.legend(hands, ["Sokoban", "Sliding 4x4", "Maze", "training puzzles", "harder (longer)"], ncol=2, **below)
    # (b) the action follows the latent plan (horizontal grouped bars)
    ax = axes[1]
    names = ["Sokoban", "Sliding 4x4", "Maze", "Sokoban long", "Sliding long", "Memory maze", "Memory cards"]
    ys = [0, 1, 2, 3.4, 4.4, 5.8, 6.8]
    h = 0.36
    ax.barh([y - h / 2 - 0.01 for y in ys], [b[1] for b in Q5B], h, color=PURPLE, label="action = latent move t+1")
    ax.barh([y + h / 2 + 0.01 for y in ys], [b[2] for b in Q5B], h, color="#b9b7b0", label="latent move t+1 optimal")
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("moves (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=1, **dict(below, bbox_to_anchor=(-0.02, -0.27), handlelength=0.9))
    ax.set_title("(b) action follows the plan", loc="left", color=INK, fontweight="bold")
    # (c) memory: hidden cells decoded right
    ax = axes[2]
    xs = list(range(1, 11)) + [12]
    for (puz, mem), v in Q5C.items():
        ax.plot(xs, v, color=PURPLE if mem == "carried" else RED, ls="-" if puz == "mazemem" else (0, (3, 1.5)),
                lw=1.5, marker="o" if puz == "mazemem" else "s", ms=2.6, markeredgecolor="white", markeredgewidth=0.5,
                label=f"{'maze' if puz == 'mazemem' else 'cards'}, {mem}")
    ax.set_xticks([1, 4, 7, 10, 12])
    ax.set_xticklabels(["1", "4", "7", "10", ">10"])
    ax.set_xlabel("move")
    ax.set_ylim(0, 100)
    ax.set_ylabel("hidden cells read right (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, **dict(below, bbox_to_anchor=(-0.02, -0.27)))
    ax.set_title("(c) hidden cells remembered", loc="left", color=INK, fontweight="bold")
    save(fig, out, "q5_probe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "qualitative_paper"))
    ap.add_argument("--memory-json", help="figures/qualitative/memory_<env>_<seed>.json from src/qualitative.py memory: "
                                          "draws only the empirical memory figure from it")
    args = ap.parse_args()
    if args.memory_json:
        return fig_memory_json(args.out, args.memory_json)
    fig_plan(args.out, 4)
    fig_plan(args.out, 6)
    filmstrip(args.out, "q2_episodes", "sokoban_long", 1007, Q2, labels_color={"PLAR": PURPLE})
    fig_rl_divergence(args.out)
    filmstrip(args.out, "q4_rl_episodes", "sokoban_long", 1007, Q4["episodes"], labels_color={"After RL": PURPLE})
    fig_memory_example(args.out)
    fig_memory_compact(args.out)
    fig_probe(args.out)


if __name__ == "__main__":
    main()
