"""Training data for latent world-model reasoning: solver trajectories with
privileged targets, generated from seeds disjoint from evaluation.

One JSONL line per decision:
  env, seed, step, history (actions so far; replay them from the seed to rebuild the board and render it),
  action (solver-optimal from this board, null at a dead end), dist (moves to goal, null at a dead end),
  dead_end, grid (current board as cell classes), future (boards after the next 1..k optimal moves),
  n_classes (cell classes for this env).
With probability --perturb the executed move is a random legal move instead of the optimal one
(the label stays optimal), so the data also covers recovering from mistakes; a perturbation can
cause a Sokoban dead end, which is recorded with dead_end=true and ends the episode.

Leakage: training seeds start at --seed-start (default 1,000,000). Any episode whose initial board
equals an evaluation or dev board (seeds in --exclude-seeds ranges) is skipped, and the manifest
reports the share of training boards that coincide with any evaluation initial board.

Usage: python src/data_gen.py --envs sokoban sliding lightsout --decisions 12500 --out data/train
An env whose boards are (almost) all eval boards stops with a warning instead of looping forever.
"""
import argparse
import json
import os
import random

import yaml

import hashlib
import zlib

from envs import _successors, env_class, get_state, grid_classes, optimal_plan, puzzle_key, state_grid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def key(env):
    """Identity of the puzzle up to the target picture (envs.puzzle_key): a level whose board, relative to
    its target, matches an evaluation level is the same puzzle even if it looks different."""
    return puzzle_key(env)


def puzzle_id(env):
    return hashlib.md5(repr(key(env)).encode()).hexdigest()[:12]


def eval_boards(name, env_cfg, ranges):
    cls = env_class(name, env_cfg)
    out = set()
    for lo, hi in ranges:
        for seed in range(lo, hi):
            out.add(key(cls(seed=seed, **env_cfg)))
    return out


def make_row(env, name, seed, pid, step, history, k):
    """Solver labels and privileged targets for the env's current state (None once solved)."""
    s = get_state(env)
    full = optimal_plan(env, 10**6)
    row = {"env": name, "seed": seed, "puzzle": pid, "step": step, "history": list(history),
           "n_classes": grid_classes(env), "grid": state_grid(env, s)}
    if full is None:  # Sokoban dead end
        return dict(row, action=None, dist=None, dead_end=True, future=[], plan=[]), full
    if not full:
        return None, full  # solved
    return dict(row, action=full[0][0], dist=len(full), dead_end=False, plan=[a for a, _ in full[:k]],
                future=[state_grid(env, st) for _, st in full[:k]]), full


def episode(cls, name, env_cfg, seed, k, perturb, rng, max_steps):
    env = cls(seed=seed, **env_cfg)
    pid = puzzle_id(env)
    history, rows = [], []
    for step in range(max_steps):
        row, full = make_row(env, name, seed, pid, step, history, k)
        if row is None:
            break  # solved
        rows.append(row)
        if row["dead_end"]:
            break
        moves = _successors(env, get_state(env))
        move = rng.choice(moves)[0] if rng.random() < perturb else full[0][0]
        ok, _ = env.step(env.parse(move))
        assert ok, (name, seed, move)
        history.append(move)
    return env, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    ap.add_argument("--envs", nargs="+", default=["sokoban", "sliding", "lightsout"])
    ap.add_argument("--decisions", type=int, default=12500, help="decisions per env")
    ap.add_argument("--k", type=int, default=4, help="future boards per decision")
    ap.add_argument("--perturb", type=float, default=0.2)
    ap.add_argument("--seed-start", type=int, default=1_000_000)
    ap.add_argument("--exclude-seeds", nargs="+", default=["1000-1200", "2000-2200"],
                    help="evaluation / dev seed ranges whose boards must not appear in training")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "train"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ranges = [tuple(int(x) for x in r.split("-")) for r in args.exclude_seeds]
    os.makedirs(args.out, exist_ok=True)
    manifest = {}
    for name in args.envs:
        env_cfg = cfg["envs"][name]
        cls = env_class(name, env_cfg)
        # eval boards of this config and of every config of the same puzzle type (e.g. sliding_easy for sliding_train)
        ptype = env_cfg.get("type", name)
        banned = set()
        for other, ocfg in cfg["envs"].items():
            if ocfg.get("type", other) == ptype:
                banned |= eval_boards(other, ocfg, ranges)
        rng = random.Random(zlib.crc32(name.encode()))  # reproducible across runs
        max_steps = 3 * env_cfg.get("max_steps", 30)
        n = skipped = episodes = 0
        streak = 0
        starts = set()
        seed = args.seed_start
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            while n < args.decisions:
                env0 = cls(seed=seed, **env_cfg)
                if key(env0) in banned:
                    skipped += 1
                    streak += 1
                    seed += 1
                    if streak >= 5000:
                        print(f"!! {name}: stopped at {n} decisions; the last 5000 seeds all gave eval boards "
                              f"(this config has too few distinct boards to train on)")
                        break
                    continue
                streak = 0
                starts.add(key(env0))
                _, rows = episode(cls, name, env_cfg, seed, args.k, args.perturb, rng, max_steps)
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                episodes += 1
                n += len(rows)
                seed += 1
        manifest[name] = {"decisions": n, "episodes": episodes, "distinct_start_boards": len(starts),
                          "seeds": [args.seed_start, seed - 1],
                          "skipped_eval_boards": skipped, "k": args.k, "perturb": args.perturb}
        print(f"{name}: {n} decisions from {episodes} episodes ({len(starts)} distinct start boards, "
              f"seeds {args.seed_start}-{seed - 1}), skipped {skipped} episodes whose start board is an eval/dev board")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
