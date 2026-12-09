"""Per-decision move quality: replay every logged episode with an exact solver
and check whether each action was optimal (distance-to-goal drops by 1).

Episode success sits at the floor for small models, but every run has ~900
decisions per (env, budget), so the optimal-move rate is a far more sensitive
measure of whether more thinking helps.

Usage: python src/move_quality.py            # all models, image + text
Writes results/move_quality.md and results/move_quality.png
"""
import glob
import json
import math
import os
import re
from collections import deque

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envs import ENVS, LightsOut, Sliding, Sokoban, bfs, env_class, goal_distance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def distance(env):
    if isinstance(env, Sokoban):
        d = bfs((env.player, frozenset(env.boxes)), env._neighbors, env._goal)
        return math.inf if d is None else d  # None = deadlocked
    d = goal_distance(env)
    return math.inf if d is None else d


def score_file(path, env_name, env_cfg):
    optimal = progress = total = 0
    for line in open(path):
        ep = json.loads(line)
        env = env_class(env_name, env_cfg)(seed=ep["seed"], **env_cfg)
        if env.optimal != ep["optimal"]:
            raise SystemExit(f"{path}: levels differ from configs/config.yaml (was the config changed?)")
        for d in ep["decisions"]:
            before = distance(env)
            action = env.parse(d["action"]) if d["action"] else None
            ok, _ = env.step(action)
            after = distance(env)
            total += 1
            live = before != math.inf  # once deadlocked (Sokoban), no move counts as good
            optimal += ok and live and after == before - 1
            progress += ok and live and after < before
    return optimal / total, progress / total, total


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "*", "*", "*_b*.jsonl"))):
        obs, model = path.split(os.sep)[-3], path.split(os.sep)[-2]
        if obs not in ("image", "text"):
            continue
        env, budget = re.match(r"(.+)_b(.+)\.jsonl", os.path.basename(path)).groups()
        if cfg["envs"].get(env, {}).get("type", env) not in ENVS:
            continue  # puzzles only
        opt, prog, n = score_file(path, env, cfg["envs"][env])
        rows.append(dict(model=model, obs=obs, env=env, budget=budget, opt=opt, prog=prog, n=n))
        print(f"{model:24s} {obs:5s} {env:10s} b={budget:>5s}  optimal-move {100 * opt:5.1f}%  "
              f"progress {100 * prog:5.1f}%  ({n} decisions)", flush=True)

    bkey = lambda r: float(r["budget"]) if r["budget"].isdigit() else 1e9
    with open(os.path.join(ROOT, "results", "move_quality.md"), "w") as f:
        f.write("| model | obs | env | budget | optimal-move rate | progress rate | decisions |\n|---|---|---|---|---|---|---|\n")
        for r in sorted(rows, key=lambda r: (r["model"], r["env"], r["obs"], bkey(r))):
            f.write(f"| {r['model']} | {r['obs']} | {r['env']} | {r['budget']} | {100 * r['opt']:.1f}% "
                    f"| {100 * r['prog']:.1f}% | {r['n']} |\n")

    envs = sorted({r["env"] for r in rows})
    fig, axes = plt.subplots(1, len(envs), figsize=(5 * len(envs), 4), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for (model, obs) in sorted({(r["model"], r["obs"]) for r in rows if r["env"] == env}):
            pts = sorted((r for r in rows if r["env"] == env and r["model"] == model and r["obs"] == obs), key=bkey)
            xs = [bkey(p) for p in pts]
            ys = [100 * p["opt"] for p in pts]
            se = [100 * math.sqrt(p["opt"] * (1 - p["opt"]) / p["n"]) for p in pts]
            ax.errorbar(xs, ys, yerr=se, marker="o", capsize=2, linestyle="-" if obs == "image" else "--",
                        label=f"{model} ({obs})")
        ax.set_xscale("symlog", linthresh=64)
        ax.set_title(env)
        ax.set_xlabel("Thinking budget per decision (tokens)")
        ax.set_ylabel("Optimal moves (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "move_quality.png"), dpi=150)
    print("saved results/move_quality.md and results/move_quality.png")


if __name__ == "__main__":
    main()
