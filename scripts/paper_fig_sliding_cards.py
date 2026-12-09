"""Appendix qualitative examples: sliding puzzle 3x3 (sliding3_long seed 1000, optimal 20 moves) and memory cards
(cards_train seed 1002, 3x4). Decoded boards and episodes from the qualitative runs (src/qualitative.py plan / memory);
screens are replayed from the seeds.
  python scripts/paper_fig_sliding_cards.py --out figures/paper
  -> app_sliding_plan.pdf, app_sliding_episodes.pdf, app_cards.pdf"""
import argparse
import os
import sys

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from envs import env_class, get_state, goal_distance, optimal_plan  # noqa: E402

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
PURPLE, GRAY, ORANGE, RED = "#6250d6", "0.45", "#eb6834", "#d23a2a"
TILE, EMPTY = "#f5e1aa", "#3c3c3c"
CARD_DOWN, CARD_UP, CARD_MATCHED = "#3c5aa8", "#fafaf5", "#96d796"
ENVS = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"]

# ---- sliding puzzle: decoded boards of the PLAR latents at move 0, and the three episodes ----
SL_ENV, SL_SEED = "sliding3_long", 1000
SL_DECODED = ["7 3 6/4 _ 8/1 5 2", "7 3 6/_ 4 8/1 5 2", "7 3 6/1 4 8/_ 5 2", "3 7 6/1 4 8/5 _ 2", "3 7 6/1 4 8/5 2 _"]
SL_EPISODES = {
    "PLAR": [4, 1, 5, 2, 8, 6, 3, 4, 1, 7, 4, 1, 2, 5, 7, 4, 1, 2, 5, 8],
    "Action-only": [4, 1, 5, 2] + [2, 5, 5, 2] * 9,
    "Text world model": [4, 1, 5, 2, 6, 3, 4, 1, 7, 4, 1, 2, 5, 7, 5, 2, 8, 6, 3, 4, 1, 7, 4, 1, 2, 5, 7, 4, 1, 2, 5, 8],
}
# ---- memory cards: the episodes with the memory carried and reset, and decoded boards after flips 1, 5, 9 ----
CA_ENV, CA_SEED = "cards_train", 1002
CA_EPISODES = {"carried": "11 12 14 21 13 22 23 33 31 32 24 34",
               "reset": "11 13 14 24 22 33 11 12 13 21 31 23 24 22 31 32 14 34 13 33 21 24 22 14 23 33 24 13 14 22"}
CA_SHOW = [1, 5, 9]
CA_DECODED = {"carried": ["C C F A/A F D E/B B D D", ". . F ./. F D E/B E D E", ". . . ./. . . E/B B . E"],
              "reset": ["C A F D/B E D A/F B E C", "A E F C/E F D B/A B C D", ". . F A/B F D D/E E A B"]}


def env(name, seed):
    return env_class(name, ENVS[name])(seed=seed, **ENVS[name])


def grid(s):
    return [row.split() for row in s.split("/")]


def frame(ax, r, c):
    ax.add_patch(Rectangle((c + .05, r + .05), .9, .9, fill=False, edgecolor=RED, lw=1.4, zorder=5))


def finish(ax, n_r, n_c, title=None, color="black", bold=False):
    ax.set_xlim(-.05, n_c + .05)
    ax.set_ylim(n_r + .05, -.05)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7, color=color, fontweight="bold" if bold else "normal", pad=3)


def draw_tiles(ax, g, truth=None, **kw):
    for r, row in enumerate(g):
        for c, v in enumerate(row):
            if v == "_":
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=EMPTY, lw=0))
            else:
                ax.add_patch(Rectangle((c + .04, r + .04), .92, .92, facecolor=TILE, edgecolor="black", lw=0.7))
                ax.text(c + .5, r + .52, v, ha="center", va="center", fontsize=7.5)
            if truth is not None and truth[r][c] != v:
                frame(ax, r, c)
    finish(ax, len(g), len(g[0]), **kw)


def sl_text(e, s):
    n = e.n
    return "/".join(" ".join("_" if t == 0 else str(t) for t in s[r * n:(r + 1) * n]) for r in range(n))


def fig_sliding_plan(out):
    e = env(SL_ENV, SL_SEED)
    plan = optimal_plan(e, 4)
    truth = [sl_text(e, get_state(e))] + [sl_text(e, s) for _, s in plan]
    moves = [None] + [str(a) for a, _ in plan]
    fig, axes = plt.subplots(2, 6, figsize=(6.0, 2.35), gridspec_kw={"wspace": 0.18, "hspace": 0.3})
    axes[0][0].imshow(e.render())
    axes[0][0].set_title("input screen", fontsize=7, pad=3)
    axes[0][0].axis("off")
    axes[1][0].axis("off")
    for j in range(5):
        lab = "now" if j == 0 else f"t+{j}  {moves[j]}"
        draw_tiles(axes[0][j + 1], grid(SL_DECODED[j]), grid(truth[j]), title=lab, bold=j > 0)
        draw_tiles(axes[1][j + 1], grid(truth[j]), title=lab, color="0.45")
    axes[0][0].text(-0.15, 0.5, "PLAR\nlatents\n(decoded)", transform=axes[0][0].transAxes, ha="right", va="center",
                    color=PURPLE, fontweight="bold")
    axes[1][1].text(-0.25, 0.5, "solver\n(training\ntargets)", transform=axes[1][1].transAxes, ha="right", va="center",
                    color="0.45", fontweight="bold")
    save(fig, out, "app_sliding_plan")


def fig_sliding_episodes(out):
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    styles = {"PLAR": (PURPLE, "o"), "Action-only": (GRAY, "s"), "Text world model": (ORANGE, "^")}
    for name, acts in SL_EPISODES.items():
        e = env(SL_ENV, SL_SEED)
        dist, bad = [goal_distance(e)], []
        for i, a in enumerate(acts, 1):
            ok, _ = e.step(a)
            dist.append(goal_distance(e))
            if not ok:
                bad.append(i)
        c, m = styles[name]
        lab = f"{name} ({'solved in ' + str(len(acts)) if e.solved else 'fails'})"
        ax.plot(range(len(dist)), dist, color=c, lw=1.3, marker=m, ms=2.2, label=lab)
        if bad:
            ax.plot(bad, [dist[i] for i in bad], ls="none", marker="x", color=RED, ms=4, mew=1.1, zorder=5)
    ax.plot([], [], ls="none", marker="x", color=RED, ms=4, mew=1.1, label="invalid move")
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.5, 22)
    ax.set_xlabel("Move")
    ax.set_ylabel("Moves left to the goal")
    ax.grid(True, color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.3, handlelength=1.8,
              columnspacing=1.0, labelspacing=0.25)
    save(fig, out, "app_sliding_episodes")


def draw_cards(ax, layout, cols, matched, up, decoded=None, screen=False, **kw):
    rows = len(layout) // cols
    for i, true in enumerate(layout):
        r, c = divmod(i, cols)
        letter = chr(65 + true)
        if screen:
            face = CARD_MATCHED if i in matched else CARD_UP if i in up else CARD_DOWN
            text = letter if (i in matched or i in up) else ""
        else:
            d = decoded[r][c]
            face = CARD_MATCHED if d == "." else CARD_UP
            text = "" if d == "." else d
            if i not in matched and i not in up and d != letter:
                frame(ax, r, c)
        ax.add_patch(Rectangle((c + .06, r + .06), .88, .88, facecolor=face, edgecolor="black", lw=0.6))
        if text:
            ax.text(c + .5, r + .53, text, ha="center", va="center", fontsize=7)
    finish(ax, rows, cols, **kw)


def fig_cards(out):
    fig = plt.figure(figsize=(7.0, 2.75))
    gs = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 1.45], wspace=0.25, hspace=0.35)
    pairs = {}
    for k, key in enumerate(["carried", "reset"]):
        e = env(CA_ENV, CA_SEED)
        layout, cols = e.layout, e.cols
        states, count = {}, [0]
        for i, a in enumerate(CA_EPISODES[key].split(), 1):
            e.step((int(a[0]), int(a[1])))
            states[i] = (set(e.matched), tuple(e.up))
            count.append(len(e.matched) // 2)
        pairs[key] = count
        for j, t in enumerate(CA_SHOW):
            matched, up = states[t]
            ax = fig.add_subplot(gs[2 * k, j])
            draw_cards(ax, layout, cols, matched, up, screen=True, title=f"after flip {t}" if k == 0 else None)
            ax = fig.add_subplot(gs[2 * k + 1, j])
            draw_cards(ax, layout, cols, matched, up, decoded=grid(CA_DECODED[key][j]))
            hidden = [i for i in range(len(layout)) if i not in matched and i not in up]
            right = sum(grid(CA_DECODED[key][j])[i // cols][i % cols] == chr(65 + layout[i]) for i in hidden)
            ax.text(1.03, 0.5, f"{right}/{len(hidden)}", transform=ax.transAxes, fontsize=6.5, va="center",
                    color=PURPLE if key == "carried" else GRAY)
        lab = "memory\ncarried" if key == "carried" else "memory\nreset"
        fig.add_subplot(gs[2 * k, 0]).text(-0.12, 0.5, lab + "\n(screen)", transform=fig.axes[-1].transAxes,
                                            ha="right", va="center", fontsize=7, fontweight="bold",
                                            color=PURPLE if key == "carried" else GRAY)
        fig.axes[-1].axis("off")
        fig.add_subplot(gs[2 * k + 1, 0]).text(-0.12, 0.5, "decoded", transform=fig.axes[-1].transAxes,
                                                ha="right", va="center", fontsize=7,
                                                color=PURPLE if key == "carried" else GRAY)
        fig.axes[-1].axis("off")
    ax = fig.add_subplot(gs[:, 3])
    ax.plot(range(len(pairs["carried"])), pairs["carried"], color=PURPLE, lw=1.4, marker="o", ms=2.5,
            label="memory carried: solved in 12")
    ax.plot(range(len(pairs["reset"])), pairs["reset"], color=GRAY, lw=1.4, marker="s", ms=2.5,
            label="memory reset: 3 of 6 pairs")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 6.3)
    ax.set_xlabel("Flip")
    ax.set_ylabel("Pairs matched")
    ax.grid(True, color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=6.3, handlelength=1.8,
              labelspacing=0.25)
    save(fig, out, "app_cards")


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
    fig_sliding_plan(a.out)
    fig_sliding_episodes(a.out)
    fig_cards(a.out)
