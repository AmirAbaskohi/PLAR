"""Per-set success, mean +- sample standard deviation over training seeds, straight from the result files.

Each --row is "Label=run_a,run_b,run_c": one run.py output folder (checkpoint name) per training seed. The script
finds <results>/**/<run>/<env>_b<budget>.jsonl for every run and test set and prints a markdown table with one
column per set plus the averages over the sets, so nothing is copied by hand.

  python src/seed_table.py --results results \
      --envs hanoi_train lightsout_train maze_train sliding3_train sliding4_train sokoban_train \
             hanoi_long lightsout6 maze_big sliding3_long sliding4_long sokoban7 sokoban_long \
      --row "Action-only=v2-nolat-s17,v2-nolat-s137,v2-nolat-s1009" \
      --row "PLAR=v2-ours-s17,v2-ours-s137,v2-ours-s1009"
  --budget picks the file when a run has several (e.g. a depth sweep); --per-seed also prints every seed's value.
"""
import argparse
import glob
import json
import os
import statistics


def success(results, run, env, budget):
    pat = os.path.join(results, "**", run, f"{env}_b{budget if budget is not None else '*'}.jsonl")
    files = sorted(glob.glob(pat, recursive=True))
    if not files:
        raise SystemExit(f"no result file for run {run}, set {env} ({pat})")
    if len(files) > 1:
        raise SystemExit(f"several result files for run {run}, set {env}; pick one with --budget:\n  " + "\n  ".join(files))
    eps = [json.loads(line) for line in open(files[0])]
    return 100 * sum(e["solved"] for e in eps) / len(eps), len(eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--envs", nargs="+", required=True)
    ap.add_argument("--row", action="append", required=True, help='"Label=run_seedA,run_seedB,run_seedC"')
    ap.add_argument("--budget")
    ap.add_argument("--per-seed", action="store_true")
    args = ap.parse_args()
    print("| Method | " + " | ".join(args.envs) + " | Average |")
    print("|---|" + "---|" * (len(args.envs) + 1))
    for spec in args.row:
        label, runs = spec.split("=", 1)
        runs = runs.split(",")
        cells, per_seed_avgs, notes = [], [[] for _ in runs], []
        for env in args.envs:
            vals = []
            for i, run in enumerate(runs):
                s, n = success(args.results, run, env, args.budget)
                vals.append(s)
                per_seed_avgs[i].append(s)
            if len(vals) > 1:
                cells.append(f"{statistics.mean(vals):.1f} ± {statistics.stdev(vals):.1f}")
            else:
                cells.append(f"{vals[0]:.1f}")
            if args.per_seed:
                notes.append(f"{env}: " + " / ".join(f"{v:.0f}" for v in vals))
        avgs = [statistics.mean(a) for a in per_seed_avgs]
        avg = f"{statistics.mean(avgs):.1f}" + (f" ± {statistics.stdev(avgs):.1f}" if len(avgs) > 1 else "")
        print(f"| {label} | " + " | ".join(cells) + f" | {avg} |")
        if args.per_seed:
            print("<!-- " + label + " per seed: " + "; ".join(notes) + " -->")


if __name__ == "__main__":
    main()
