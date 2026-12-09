"""One table of results: success and optimal-move rate per model, test set and budget.

  python src/summarize.py results/v2                 # main evaluation
  python src/summarize.py results/v2depth --by-budget  # latent depth sweep
Writes <folder>/summary.md as well. Budget = thinking tokens (base models) or imagined steps (PLAR).
"""
import argparse
import glob
import json
import os
import re

import yaml

from move_quality import score_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--by-budget", action="store_true", help="one column per budget (depth sweeps)")
    ap.add_argument("--no-optimal", action="store_true", help="skip the optimal-move rate (faster)")
    args = ap.parse_args()
    envs = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"]
    cells, models, env_order, budgets = {}, [], [], []
    for path in sorted(glob.glob(os.path.join(args.folder, "*", "*", "*_b*.jsonl"))):
        model = path.split(os.sep)[-2]
        env, b = re.match(r"(.+)_b(.+)\.jsonl", os.path.basename(path)).groups()
        if env not in envs:
            continue
        eps = [json.loads(line) for line in open(path)]
        succ = 100 * sum(e["solved"] for e in eps) / len(eps)
        toks = sum(e.get("mean_think_tokens", 0) for e in eps) / len(eps)
        opt = None if args.no_optimal else 100 * score_file(path, env, envs[env])[0]
        col = f"{model} b={b}" if (args.by_budget or model in ("qwen3-vl-4b-thinking", "qwen3-vl-8b-thinking")) else model
        cells[(col, env)] = (succ, opt, toks, len(eps))
        for lst, x in ((models, col), (env_order, env), (budgets, b)):
            if x not in lst:
                lst.append(x)
    lines = ["| test set | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for env in env_order:
        row = []
        for m in models:
            c = cells.get((m, env))
            row.append("" if c is None else f"{c[0]:.0f}" + ("" if c[1] is None else f" ({c[1]:.0f})"))
        lines.append(f"| {env} | " + " | ".join(row) + " |")
    tok = []
    for m in models:
        vals = [cells[(m, e)][2] for e in env_order if (m, e) in cells]
        tok.append(f"{sum(vals) / max(len(vals), 1):.0f}")
    lines.append("| reasoning tokens / latents per move | " + " | ".join(tok) + " |")
    out = ("Success % (optimal-move %), " + f"{max((c[3] for c in cells.values()), default=0)} levels per test set.\n\n"
           + "\n".join(lines))
    print(out)
    with open(os.path.join(args.folder, "summary.md"), "w") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    main()
