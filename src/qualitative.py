"""Qualitative analysis: what the latents contain, decision by decision.

Plays an episode closed-loop with a checkpoint (same prompts as src/run.py) and, at every decision, reads the
latent groups with the training-time world-model heads: group j's board and planned move. The heads are not used
to act; they only show what the latents encode. Subcommands, one per phase of training:

  plan     phase 1: the latent plan at one decision (decoded boards t+0..t+k next to the solver's boards), and the
           episode as a filmstrip, optionally next to baselines on the same puzzle (e.g. action-only fine-tuning)
  memory   phase 2: a memory puzzle (memory maze or cards). The decoded current board with the memory carried vs.
           reset on the same screens, errors on hidden cells, and both agents' paths through the maze
  rl       phase 3: a phase-2 and a phase-3 checkpoint on the same puzzle; the first decision where they disagree
           (same screen) with both latent plans, and both episodes as filmstrips
  probe    numbers behind the figures, over many episodes: decoded-board accuracy per group (against the solver's
           plan and against the latent's own plan), whether decoded moves are optimal, whether the action follows
           the latent plan, and, on memory puzzles, accuracy on hidden cells with the memory carried vs. reset
  find     seeds where one checkpoint solved and another did not, from src/run.py results (to pick examples)

  python src/qualitative.py plan --ckpt $CK/v2-ours/final --env sokoban_long --baselines $CK/v2-nolat/final $CK/v2-text/final
  python src/qualitative.py memory --ckpt $CK/p2-ours/final --env mazemem_train
  python src/qualitative.py rl --a $CK/p2-ours/final --b $CK/p3-ours/final --env sokoban_long
  python src/qualitative.py probe --ckpt $CK/p2-ours/final --envs mazemem_train sokoban_long --episodes 30

--seed auto (default) plays the evaluation puzzles (seed 1000 + i, as in src/run.py; longest solution first) and takes
the first one the better model solves and the other does not (plan: PLAR vs. the first baseline; memory: carried vs.
reset; rl: after vs. before RL). Output: figures/qualitative/ (PDF + PNG, and a JSON with every decision).
The heads read boards cell by cell in row-major order, so decoded boards are only meaningful for board sizes seen in
training (e.g. mazemem_train, not the 11x11 mazemem_big).
"""
import argparse
import json
import os
import sys

import torch
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs import Cards, Maze, _successors, env_class, get_state, goal_distance, optimal_plan, state_grid  # noqa: E402
from latent import (ACT_ID, CLS_OFFSET, answer_prefix, chat_prompt, encode, load_checkpoint, puzzle_type,  # noqa: E402
                    valid_masks)
from run import build_prompt, parse  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACT_NAME = {v: a for (t, a), v in ACT_ID.items()}
INK, RED, BLUE, PURPLE, GRAY = "#1f1e1b", "#d23a2a", "#2f6fe0", "#6250d6", "#8a8984"


# --------------------------------------------------------------------------------------------
# Playing with a checkpoint and reading its latents
# --------------------------------------------------------------------------------------------
class Agent:
    def __init__(self, ckpt, device):
        self.model, self.proc, self.pc = load_checkpoint(ckpt, device)
        self.name = self.pc["run"]
        self.device = device
        self.reasoning = self.pc.get("reasoning", "latent")
        if self.reasoning == "wm_policy" or self.pc.get("history_images"):
            raise SystemExit(f"{ckpt}: the qualitative script plays latent, action-only and text checkpoints")
        tok, preset = self.proc.tokenizer, self.pc["preset"]
        self.prefix_text = answer_prefix(preset, self.reasoning)
        self.prefix_ids = tok(self.prefix_text, add_special_tokens=False).input_ids
        end = preset.get("end_text") or tok.eos_token
        self.end_ids = list({tok.convert_tokens_to_ids(end), tok.eos_token_id} - {None})
        self.max_new = self.pc.get("text_max_new", 512) if self.reasoning == "text" else 12

    @property
    def latent(self):
        return self.model.m > 0

    def decide(self, env, text, k, memory=None, read=True):
        """One decision. Returns (answer text, next memory, decoded latents or None)."""
        preset = self.pc["preset"]
        inputs = encode(self.proc, preset, [chat_prompt(self.proc, text, preset, 1)], [[env.render()]])
        inputs = {n: v.to(self.device) for n, v in inputs.items()}
        keep = {}
        rows, new_mem = self.model.act(inputs, k, self.prefix_ids, self.end_ids, max_new=self.max_new,
                                       memory=memory, keep=keep)
        answer = self.prefix_text + self.proc.tokenizer.decode(rows[0], skip_special_tokens=True)
        dec = None
        if read and self.latent:
            cls, act = valid_masks(env)
            d = self.model.decode(keep["H"], k, cls, act)
            dec = {n: v[0].cpu() for n, v in d.items()}
        return answer, new_mem, dec


def board_shape(env):
    g = state_grid(env, get_state(env))
    return len(g), len(g[0])


def to_board(env, flat):
    """Decoded global class ids -> the puzzle's own cell classes, as rows."""
    R, C = board_shape(env)
    off = CLS_OFFSET[puzzle_type(env)]
    v = [int(x) - off for x in flat[:R * C]]
    return [v[r * C:(r + 1) * C] for r in range(R)]


def hidden_cells(env):
    """Cells whose content the current screen does not show (memory puzzles), else None."""
    R, C = board_shape(env)
    if isinstance(env, Maze) and env.view is not None:
        return [[not env._visible((r, c)) for c in range(C)] for r in range(R)]
    if isinstance(env, Cards):
        return [[env.t > 0 and (r * C + c) not in env.matched and (r * C + c) not in env.up
                 for c in range(C)] for r in range(R)]
    return None


def apply(env, s, action):
    return next((t for a, t in _successors(env, s) if a == action), None)


def record(env, dec, k):
    """Decoded latents of one decision next to the truth: the solver's plan and the latent's own plan."""
    s = get_state(env)
    plan = optimal_plan(env, k)
    truth = [state_grid(env, s)] + ([state_grid(env, t) for _, t in plan] if plan else [])
    while plan is not None and len(truth) < k + 1:  # solved within k moves: the solved board repeats
        truth.append(truth[-1])
    rec = {"truth": truth, "plan": [a for a, _ in plan] if plan else ([] if plan is not None else None),
           "hidden": hidden_cells(env)}
    if dec is None:
        return rec
    boards = [to_board(env, dec["grid"][j]) for j in range(k + 1)]
    moves = [None] + [ACT_NAME.get(int(dec["move"][j])) for j in range(1, k + 1)]
    # the latent's own plan, played out exactly: its moves from the true board, and whether each one is optimal
    own, opt, cur = [state_grid(env, s)], [], s
    for j in range(1, k + 1):
        dist = goal_distance(env, cur)
        if dist == 0:  # the latent plan has solved the puzzle: the solved board repeats (as in training)
            own.append(own[-1])
            continue
        nxt = apply(env, cur, moves[j]) if moves[j] else None
        if dist is not None:
            opt.append(nxt is not None and goal_distance(env, nxt) == dist - 1)
        if nxt is None:  # an illegal latent move: the rest of its plan cannot be played out
            own += [None] * (k + 1 - len(own))
            break
        cur = nxt
        own.append(state_grid(env, cur))
    rec.update(decoded=boards, moves=moves, dist=[int(x) for x in dec["dist"]], dead=float(dec["dead"]),
               own=own, move_optimal=opt)
    return rec


def play(agent, env_name, seed, k=None, carry=True, read_reset=False, max_steps=None, env_cfgs=None, hist_len=10, read=True):
    """One episode. carry=False starts every decision from the initial memory (phase-2 control). read_reset also
    reads, at every decision, what the latents hold when the memory is reset on that same screen."""
    k = agent.pc["k"] if k is None else k
    cfg = env_cfgs[env_name]
    env = env_class(env_name, cfg)(seed=seed, **cfg)
    max_steps = max_steps or cfg.get("max_steps", 30)
    memory, hist, steps, frames = None, [], [], []
    for step in range(max_steps):
        text = build_prompt(env, hist[-hist_len:], step, max_steps, "image")
        frames.append(env.render())
        answer, new_mem, dec = agent.decide(env, text, k, memory if carry else None, read=read)
        rec = record(env, dec, k) if read else {}
        if read_reset and agent.model.mem:
            rec["reset"] = record(env, agent.decide(env, text, k, None)[2], k)["decoded"]
        pos = env.player if isinstance(env, Maze) else None
        action = parse(env, answer)
        ok, msg = env.step(action)
        rec.update(step=step, answer=answer, action=env.fmt(action) if action is not None else None, valid=ok, pos=pos)
        steps.append(rec)
        hist.append((rec["action"] or "unparsed", ok, msg))
        memory = new_mem
        if env.solved:
            break
    frames.append(env.render())
    return {"model": agent.name, "env": env_name, "seed": seed, "k": k, "carry": carry, "solved": env.solved,
            "optimal": env.optimal, "steps": steps, "final_pos": env.player if isinstance(env, Maze) else None}, frames


# --------------------------------------------------------------------------------------------
# Drawing boards
# --------------------------------------------------------------------------------------------
def draw_board(ptype, grid, truth=None, hidden=None, s=36):
    """A board from cell classes, in the screens' colours. Cells that differ from truth get a red frame;
    hidden cells (memory puzzles) a small dark corner mark."""
    if grid is None:
        img = Image.new("RGB", (s * 4, s * 4), (245, 245, 243))
        ImageDraw.Draw(img).text((s * 2, s * 2), "n/a", fill=GRAY, anchor="mm")
        return img
    R, C = len(grid), len(grid[0])
    img = Image.new("RGB", (C * s, R * s), "white")
    d = ImageDraw.Draw(img)
    for r in range(R):
        for c in range(C):
            v, x, y = grid[r][c], c * s, r * s
            box = [x, y, x + s - 1, y + s - 1]
            if ptype in ("sokoban", "maze"):
                d.rectangle(box, fill=(70, 70, 70) if v == 1 else (215, 215, 215), outline=(180, 180, 180))
                if ptype == "sokoban" and v in (2, 4, 6):
                    d.ellipse([x + s * .16, y + s * .16, x + s * .84, y + s * .84], outline=(220, 30, 30), width=max(2, s // 12))
                if ptype == "sokoban" and v in (3, 4):
                    d.rectangle([x + s * .13, y + s * .13, x + s * .87, y + s * .87], outline="black", width=2,
                                fill=(40, 170, 60) if v == 4 else (150, 95, 40))
                if (ptype == "sokoban" and v in (5, 6)) or (ptype == "maze" and v == 3):
                    d.ellipse([x + s * .22, y + s * .22, x + s * .78, y + s * .78], fill=(40, 90, 230), outline="black", width=2)
                if ptype == "maze" and v == 2:
                    d.rectangle([x + s * .15, y + s * .15, x + s * .85, y + s * .85], fill=(40, 170, 60))
            elif ptype == "lightsout":
                d.rectangle([x + 2, y + 2, x + s - 3, y + s - 3], fill=(250, 210, 40) if v else (50, 50, 70), outline="black")
            elif ptype == "cards":
                d.rectangle([x + 2, y + 2, x + s - 3, y + s - 3], outline="black", width=2,
                            fill=(150, 215, 150) if v == 0 else (250, 250, 245))
                if v:
                    d.text((x + s / 2, y + s / 2), chr(64 + v), fill="black", anchor="mm")
            else:  # sliding, hanoi: numbers
                if v == 0:
                    d.rectangle(box, fill=(60, 60, 60))
                else:
                    d.rectangle([x + 2, y + 2, x + s - 3, y + s - 3], fill=(245, 225, 170), outline="black", width=2)
                    d.text((x + s / 2, y + s / 2), str(v), fill="black", anchor="mm")
            if hidden is not None and hidden[r][c]:
                d.polygon([(x, y), (x + s * .3, y), (x, y + s * .3)], fill=(20, 20, 20))
            if truth is not None and truth[r][c] != v:
                d.rectangle([x + 1, y + 1, x + s - 2, y + s - 2], outline=(210, 40, 30), width=max(3, s // 10))
    return img


def wrong(grid, truth, mask=None):
    if grid is None or truth is None:
        return None
    cells = [(r, c) for r in range(len(truth)) for c in range(len(truth[0])) if mask is None or mask[r][c]]
    return sum(grid[r][c] != truth[r][c] for r, c in cells), len(cells)


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8, "pdf.fonttype": 42,
                         "axes.titlesize": 8, "axes.titlepad": 3})
    return plt


def show(ax, img, title=None, color=INK, weight="normal"):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, color=color, fontweight=weight)


def save_fig(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    print("wrote", os.path.join(out, name + ".pdf"))


def dump(out, name, obj):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=1, default=str)


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def plan_rows(plt, rows, ptype, k, title=None):
    """rows: (label, screen, rec). Per row: the screen, then the decoded boards t+0..t+k with the decoded move
    above each; a last row with the solver's boards. Decoded cells that differ from the solver's board are red."""
    truth = rows[0][2]["truth"]
    n_rows = len(rows) + 1
    fig, axes = plt.subplots(n_rows, k + 2, figsize=(1.15 * (k + 2), 1.3 * n_rows), squeeze=False,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.35})
    for i, (label, screen, rec) in enumerate(rows):
        show(axes[i][0], screen, label, weight="bold")
        for j in range(k + 1):
            g = rec["decoded"][j]
            t = truth[j] if j < len(truth) else None
            head = "now" if j == 0 else f"t+{j}: {rec['moves'][j] or '?'}"
            ok = wrong(g, t)
            col = INK if (ok and ok[0] == 0) else RED
            show(axes[i][j + 1], draw_board(ptype, g, t, rec.get("hidden")), head, color=col)
    axes[-1][0].axis("off")
    axes[-1][0].text(0.5, 0.5, "solver's plan\n(training targets)", ha="center", va="center", color=GRAY,
                     transform=axes[-1][0].transAxes)
    for j in range(k + 1):
        t = truth[j] if j < len(truth) else None
        mv = rows[0][2]["plan"][j - 1] if (j and rows[0][2]["plan"] and j - 1 < len(rows[0][2]["plan"])) else None
        show(axes[-1][j + 1], draw_board(ptype, t), "now" if j == 0 else f"t+{j}: {mv or '(solved)'}", color=GRAY)
    if title:
        fig.suptitle(title, y=1.0, fontsize=9)
    return fig


def filmstrip(plt, episodes, n_frames=8):
    """episodes: (label, result, frames). Evenly spaced screens of each episode with the action taken there."""
    fig, axes = plt.subplots(len(episodes), n_frames, figsize=(1.15 * n_frames, 1.35 * len(episodes)), squeeze=False,
                             gridspec_kw={"wspace": 0.06, "hspace": 0.3})
    for i, (label, res, frames) in enumerate(episodes):
        T = len(frames) - 1
        idx = sorted({round(x * T / (n_frames - 1)) for x in range(n_frames)})
        for j in range(n_frames):
            ax = axes[i][j]
            if j >= len(idx):
                ax.axis("off")
                continue
            t = idx[j]
            act = res["steps"][t]["action"] if t < len(res["steps"]) else ("solved" if res["solved"] else "failed")
            col = (PURPLE if res["solved"] else RED) if t == T else INK
            show(ax, frames[t], f"{t}: {act}", color=col)
        axes[i][0].set_ylabel(f"{label}\n{'solved' if res['solved'] else 'failed'} in {len(res['steps'])}",
                              rotation=0, ha="right", va="center", fontsize=8, fontweight="bold", labelpad=8)
        axes[i][0].yaxis.set_visible(True)
    return fig


def maze_paths(plt, env_name, seed, env_cfgs, runs):
    """The full maze with each run's path (cell centres); runs: (label, result, colour, dash)."""
    cfg = dict(env_cfgs[env_name], view=None)
    env = env_class(env_name, env_cfgs[env_name])(seed=seed, **cfg)
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    show(ax, env.render())
    s = 40
    for n, (label, res, col, ls) in enumerate(runs):
        pts = [st["pos"] for st in res["steps"]] + [res["final_pos"]]
        off = (n - (len(runs) - 1) / 2) * 5
        ax.plot([p[1] * s + s / 2 + off for p in pts], [p[0] * s + s / 2 + off for p in pts], ls, color=col, lw=2,
                label=f"{label}: {'solved' if res['solved'] else 'failed'} ({len(res['steps'])} moves)", alpha=0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=7)
    return fig


def memory_figure(plt, res, frames, ptype, columns):
    """Columns = decisions. Rows: the screen; the decoded current board with the memory carried; with it reset
    on the same screen. Red = decoded cell differs from the true board; dark corner = hidden on this screen."""
    fig, axes = plt.subplots(3, len(columns), figsize=(1.3 * len(columns), 4.0), squeeze=False,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.3})
    for j, t in enumerate(columns):
        rec = res["steps"][t]
        show(axes[0][j], frames[t], f"decision {t}" + (" (full view)" if t == 0 else ""))
        for i, (g, name) in enumerate([(rec["decoded"][0], "carried"), (rec["reset"][0], "reset")], 1):
            e = wrong(g, rec["truth"][0], rec["hidden"]) if rec["hidden"] else wrong(g, rec["truth"][0])
            title = f"hidden {e[1] - e[0]}/{e[1]} right" if (rec["hidden"] and e[1]) else "all visible"
            show(axes[i][j], draw_board(ptype, g, rec["truth"][0], rec["hidden"]), None)
            axes[i][j].set_title(title, color=INK if e[0] == 0 else RED, fontsize=6.5)
    for i, lab in enumerate(["screen", "latent board\nmemory carried", "latent board\nmemory reset"]):
        axes[i][0].set_ylabel(lab, rotation=0, ha="right", va="center", fontweight="bold", labelpad=8)
        axes[i][0].yaxis.set_visible(True)
    return fig


# --------------------------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------------------------
def pick_step(res, k):
    """A decision worth showing: the most correctly decoded future boards, with a full k-move plan ahead."""
    best, score = 0, -1
    for t, st in enumerate(res["steps"]):
        if not st.get("decoded") or not st["plan"] or len(st["plan"]) < k:
            continue
        sc = sum(wrong(st["decoded"][j], st["truth"][j])[0] == 0 for j in range(1, k + 1)) + 0.5 * sum(st["move_optimal"])
        if sc > score:
            best, score = t, sc
    return best


def find_seed(env_name, env_cfgs, solves_b, solves_a, n):
    """An evaluation puzzle (seeds 1000..1000+n-1, longest optimal solution first) that B solves and A does not,
    found by playing them exactly as the figure will (batch 1). Falls back to the first puzzle B solves."""
    cfg = env_cfgs[env_name]
    cls = env_class(env_name, cfg)
    seeds = sorted(range(1000, 1000 + n), key=lambda s: -(cls(seed=s, **cfg).optimal or 0))
    fallback = None
    for s in seeds:
        if not solves_b(s):
            continue
        fallback = s if fallback is None else fallback
        if not solves_a(s):
            print(f"example puzzle: {env_name} seed {s}", flush=True)
            return s
    seed = fallback if fallback is not None else seeds[0]
    print(f"!! {env_name}: no puzzle among {n} that B solves and A does not; using seed {seed}", flush=True)
    return seed


def resolve_seed(args, env_cfgs, solves_b, solves_a):
    if args.seed != "auto":
        return int(args.seed)
    return find_seed(args.env, env_cfgs, solves_b, solves_a, args.search)


def cmd_plan(args, env_cfgs, plt):
    agent = Agent(args.ckpt, args.device)
    if not agent.latent:
        raise SystemExit("plan needs a latent checkpoint")
    k = args.k or agent.pc["k"]
    others = [Agent(b, args.device) for b in args.baselines or []]
    if args.seed == "auto" and not others:
        raise SystemExit("--seed auto needs --baselines (the first one is the model that should fail)")
    args.seed = resolve_seed(args, env_cfgs,
                             lambda s: play(agent, args.env, s, k, env_cfgs=env_cfgs, read=False)[0]["solved"],
                             lambda s: play(others[0], args.env, s, env_cfgs=env_cfgs, read=False)[0]["solved"])
    res, frames = play(agent, args.env, args.seed, k, env_cfgs=env_cfgs)
    ptype = puzzle_type(env_class(args.env, env_cfgs[args.env])(seed=args.seed, **env_cfgs[args.env]))
    t = args.step if args.step is not None else pick_step(res, k)
    name = f"plan_{args.env}_{args.seed}_k{k}"
    fig = plan_rows(plt, [(f"PLAR\ndecision {t}", frames[t], res["steps"][t])], ptype, k)
    save_fig(fig, args.out, name)
    eps = [("PLAR", res, frames)]
    for other in others:
        r2, f2 = play(other, args.env, args.seed, env_cfgs=env_cfgs, read=False)
        eps.append((other.name, r2, f2))
    save_fig(filmstrip(plt, eps, args.frames), args.out, f"episode_{args.env}_{args.seed}_k{k}")
    dump(args.out, name, {"shown_step": t, "episodes": [r for _, r, _ in eps]})


def cmd_memory(args, env_cfgs, plt):
    agent = Agent(args.ckpt, args.device)
    if not agent.model.mem:
        raise SystemExit("memory needs a phase-2 checkpoint (mem > 0)")
    k = args.k or agent.pc["k"]
    args.seed = resolve_seed(args, env_cfgs,
                             lambda s: play(agent, args.env, s, k, env_cfgs=env_cfgs, read=False)[0]["solved"],
                             lambda s: play(agent, args.env, s, k, carry=False, env_cfgs=env_cfgs, read=False)[0]["solved"])
    res, frames = play(agent, args.env, args.seed, k, carry=True, read_reset=True, env_cfgs=env_cfgs)
    reset, _ = play(agent, args.env, args.seed, k, carry=False, env_cfgs=env_cfgs, read=False)  # acting without memory
    ptype = puzzle_type(env_class(args.env, env_cfgs[args.env])(seed=args.seed, **env_cfgs[args.env]))
    T = len(res["steps"])
    cols = args.steps or sorted({round(x * (T - 1) / (args.frames - 1)) for x in range(args.frames)})
    name = f"memory_{args.env}_{args.seed}"
    save_fig(memory_figure(plt, res, frames, ptype, [c for c in cols if c < T]), args.out, name)
    if ptype == "maze":
        save_fig(maze_paths(plt, args.env, args.seed, env_cfgs,
                            [("memory carried", res, PURPLE, "-"), ("memory reset", reset, RED, "--")]),
                 args.out, f"paths_{args.env}_{args.seed}")
    dump(args.out, name, {"carried": res, "reset": reset})


def cmd_rl(args, env_cfgs, plt):
    A, B = Agent(args.a, args.device), Agent(args.b, args.device)
    k = args.k or A.pc["k"]
    args.seed = resolve_seed(args, env_cfgs,
                             lambda s: play(B, args.env, s, k, env_cfgs=env_cfgs, read=False)[0]["solved"],
                             lambda s: play(A, args.env, s, k, env_cfgs=env_cfgs, read=False)[0]["solved"])
    ra, fa = play(A, args.env, args.seed, k, env_cfgs=env_cfgs)
    rb, fb = play(B, args.env, args.seed, k, env_cfgs=env_cfgs)
    t = next((i for i, (x, y) in enumerate(zip(ra["steps"], rb["steps"])) if x["action"] != y["action"]),
             min(len(ra["steps"]), len(rb["steps"])) - 1)
    ptype = puzzle_type(env_class(args.env, env_cfgs[args.env])(seed=args.seed, **env_cfgs[args.env]))
    name = f"rl_{args.env}_{args.seed}"
    rows = [(f"{lab}, decision {t}\nacts {r['steps'][t]['action']}", f[t], r["steps"][t])
            for lab, r, f in [(args.label_a, ra, fa), (args.label_b, rb, fb)] if r["steps"][t].get("decoded")]
    if rows:
        save_fig(plan_rows(plt, rows, ptype, k, title=f"first decision where they differ (same screen): {t}"),
                 args.out, name + "_divergence")
    save_fig(filmstrip(plt, [(args.label_a, ra, fa), (args.label_b, rb, fb)], args.frames), args.out, name)
    dump(args.out, name, {"divergence": t, "a": ra, "b": rb})


def cmd_probe(args, env_cfgs, plt):
    agent = Agent(args.ckpt, args.device)
    k = args.k or agent.pc["k"]
    summary = {}
    for env_name in args.envs:
        acc = {"solver": [[0, 0] for _ in range(k + 1)], "own": [[0, 0] for _ in range(k + 1)],
               "move_optimal": [[0, 0] for _ in range(k + 1)], "action_follows_plan": [0, 0],
               "hidden_carried": {}, "hidden_reset": {}}
        n_solved = 0
        for e in range(args.episodes):
            res, _ = play(agent, env_name, 1000 + e, k, read_reset=bool(agent.model.mem), env_cfgs=env_cfgs)
            n_solved += res["solved"]
            for st in res["steps"]:
                if not st.get("decoded"):
                    continue
                for j in range(k + 1):
                    if j < len(st["truth"]) and st["plan"] is not None:
                        w = wrong(st["decoded"][j], st["truth"][j])
                        acc["solver"][j][0] += w[0] == 0
                        acc["solver"][j][1] += 1
                    if st["own"][j] is not None:
                        w = wrong(st["decoded"][j], st["own"][j])
                        acc["own"][j][0] += w[0] == 0
                        acc["own"][j][1] += 1
                for j, ok in enumerate(st["move_optimal"], 1):
                    acc["move_optimal"][j][0] += ok
                    acc["move_optimal"][j][1] += 1
                if st["moves"][1] is not None and st["action"] is not None and st["plan"]:
                    acc["action_follows_plan"][0] += st["moves"][1] == st["action"]
                    acc["action_follows_plan"][1] += 1
                if st["hidden"] and any(map(any, st["hidden"])):
                    for key, g in (("hidden_carried", st["decoded"][0]), ("hidden_reset", (st.get("reset") or [None])[0])):
                        w = wrong(g, st["truth"][0], st["hidden"])
                        if w:
                            c = acc[key].setdefault(st["step"], [0, 0])
                            c[0] += w[1] - w[0]
                            c[1] += w[1]
            print(f"  {env_name} episode {e + 1}/{args.episodes}: {'solved' if res['solved'] else 'failed'}", flush=True)
        rate = lambda c: round(100 * c[0] / c[1], 1) if c[1] else None
        s = {"episodes": args.episodes, "success": round(100 * n_solved / args.episodes, 1),
             "board_exact_vs_solver_plan": [rate(c) for c in acc["solver"]],
             "board_exact_vs_own_plan": [rate(c) for c in acc["own"]],
             "decoded_move_optimal": [rate(c) for c in acc["move_optimal"][1:]],
             "action_follows_latent_plan": rate(acc["action_follows_plan"])}
        for key in ("hidden_carried", "hidden_reset"):
            if acc[key]:
                tot = [sum(c[0] for c in acc[key].values()), sum(c[1] for c in acc[key].values())]
                s[key + "_cell_acc"] = rate(tot)
                s[key + "_by_step"] = {t: rate(c) for t, c in sorted(acc[key].items())}
        summary[env_name] = s
        print(json.dumps({env_name: s}, indent=1), flush=True)
    dump(args.out, f"probe_{agent.name}_k{k}" + ("_" + args.tag if args.tag else ""), summary)
    if any("hidden_carried_by_step" in s for s in summary.values()):
        fig, ax = plt.subplots(figsize=(3.3, 2.0))
        for env_name, s in summary.items():
            if "hidden_carried_by_step" not in s:
                continue
            for key, col, ls in (("hidden_carried_by_step", PURPLE, "-"), ("hidden_reset_by_step", RED, "--")):
                d = s.get(key, {})
                ax.plot(list(d), list(d.values()), ls, color=col, lw=1.5,
                        label=f"{env_name}, memory {'carried' if 'carried' in key else 'reset'}")
        ax.set_xlabel("decision")
        ax.set_ylabel("hidden cells decoded right (%)")
        ax.legend(frameon=False, fontsize=6.5)
        save_fig(fig, args.out, f"probe_hidden_{agent.name}")


def cmd_find(args):
    load = lambda p: {r["seed"]: r for r in map(json.loads, open(p))}
    a, b = load(args.a), load(args.b)
    both = sorted(set(a) & set(b))
    b_only = [s for s in both if b[s]["solved"] and not a[s]["solved"]]
    a_only = [s for s in both if a[s]["solved"] and not b[s]["solved"]]
    print(f"{len(both)} common episodes: A solved {sum(a[s]['solved'] for s in both)}, B solved {sum(b[s]['solved'] for s in both)}")
    print(f"B solved, A failed ({len(b_only)}), longest optimal solution first:")
    for s in sorted(b_only, key=lambda s: -(b[s].get("optimal") or 0)):
        print(f"  seed {s}: optimal {b[s].get('optimal')}, B took {b[s]['steps']} moves, A took {a[s]['steps']}")
    print(f"A solved, B failed ({len(a_only)}): {a_only}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--k", type=int, help="imagined steps (default: the trained k; larger = beyond the trained depth)")
    common.add_argument("--out", default=os.path.join(ROOT, "figures", "qualitative"))
    common.add_argument("--frames", type=int, default=8, help="screens per filmstrip / columns of the memory figure")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--search", type=int, default=30, help="--seed auto: evaluation puzzles to search")
    p = sub.add_parser("plan", parents=[common])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", default="auto", help="evaluation seed, or auto: search for a telling example")
    p.add_argument("--step", type=int, help="decision to show (default: picked automatically)")
    p.add_argument("--baselines", nargs="*", help="checkpoints shown in the filmstrip on the same puzzle")
    p = sub.add_parser("memory", parents=[common])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", default="auto", help="evaluation seed, or auto: search for a telling example")
    p.add_argument("--steps", type=int, nargs="*", help="decisions shown as columns (default: evenly spaced)")
    p = sub.add_parser("rl", parents=[common])
    p.add_argument("--a", required=True, help="before RL (phase 2)")
    p.add_argument("--b", required=True, help="after RL (phase 3)")
    p.add_argument("--label-a", default="before RL")
    p.add_argument("--label-b", default="after RL")
    p.add_argument("--env", required=True)
    p.add_argument("--seed", default="auto", help="evaluation seed, or auto: search for a telling example")
    p = sub.add_parser("probe", parents=[common])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--envs", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--tag", default="")
    p = sub.add_parser("find")
    p.add_argument("--a", required=True, help="run.py results jsonl of checkpoint A")
    p.add_argument("--b", required=True, help="the same benchmark for checkpoint B")
    args = ap.parse_args()
    if args.cmd == "find":
        return cmd_find(args)
    env_cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"]
    plt = setup_mpl()
    {"plan": cmd_plan, "memory": cmd_memory, "rl": cmd_rl, "probe": cmd_probe}[args.cmd](args, env_cfgs, plt)


if __name__ == "__main__":
    main()
