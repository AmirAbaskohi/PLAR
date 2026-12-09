"""Closed-loop evaluation on the visual puzzles (untrained models with a thinking budget, or trained checkpoints).

Usage:
  python src/run.py --model qwen3-vl-8b-thinking
  python src/run.py --model qwen3-vl-8b-thinking --envs sokoban --budgets 0 512 --episodes 5
  python src/run.py --model oracle            # no GPU, checks the pipeline
"""
import argparse
import json
import os
import re
import time

import yaml

from backends import make_backend
from envs import ENVS, env_class, hint_text


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_prompt(env, history, step, max_steps, obs, hint=None, n_prev=0):
    lines = [f"You are playing {env.name}.", env.rules, ""]
    if obs == "image" and n_prev:
        lines += [f"The images are the last {n_prev + 1} screens, oldest first; the last image is the current board.",
                  env.legend]
    elif obs == "image":
        lines += ["The current board is shown in the image.", env.legend]
    else:
        lines += ["The current board:", env.ascii()]
    lines += ["", f"Step {step + 1} of at most {max_steps}."]
    if history:
        lines.append("Your previous actions (oldest first): " + "; ".join(
            f"{a} ({'ok' if ok else 'invalid'})" for a, ok, _ in history))
        lines.append("Result of your last action: " + history[-1][2])
    else:
        lines.append("This is your first action.")
    if hint:
        lines += ["", hint]
    lines += ["", f"Choose exactly one action: {env.action_format}.",
              "End your reply with a final line of the form 'Action: <action>'."]
    return "\n".join(lines)


def parse(env, answer):
    if getattr(env, "raw_answer", False):
        return env.parse(answer)
    tail = re.split(r"(?i)action\s*:", answer)
    text = tail[-1] if len(tail) > 1 else answer
    return env.parse(text)


def run_budget(backend, env_name, env_cfg, episodes, budget, obs, hist_len, out_path, hint="none"):
    cls = env_class(env_name, env_cfg)
    episodes = env_cfg.get("episodes", episodes)
    if hasattr(cls, "n_questions"):  # dataset envs: at most one episode per question
        episodes = min(episodes, cls.n_questions(**env_cfg))
    envs = [cls(seed=1000 + s, **env_cfg) for s in range(episodes)]
    max_steps = env_cfg.get("max_steps", 30)
    hist = [[] for _ in envs]
    n_prev = getattr(backend, "history_images", 0)  # baseline that re-sends earlier screenshots
    screens = [[] for _ in envs]
    logs = [{"seed": e.seed, "optimal": e.optimal, "decisions": []} for e in envs]
    done = [False] * len(envs)
    for step in range(max_steps):
        active = [i for i, d in enumerate(done) if not d]
        if not active:
            break
        reqs = [dict(envs[i].request(), env=envs[i]) if hasattr(envs[i], "request") else
                {"text": build_prompt(envs[i], hist[i][-hist_len:], step, max_steps, obs,
                                      hint_text(envs[i], hint) if hint != "none" else None,
                                      n_prev=min(n_prev, len(screens[i]))),
                 "image": envs[i].render() if obs == "image" else None,
                 "prev": screens[i][-n_prev:] if n_prev else [],
                 "env": envs[i]} for i in active]
        if n_prev:
            for i, r in zip(active, reqs):
                screens[i].append(r["image"])
        t0 = time.time()
        outs = backend.decide(reqs, budget)
        for i, o in zip(active, outs):
            action = parse(envs[i], o["answer"])
            ok, msg = envs[i].step(action)
            hist[i].append((envs[i].fmt(action) if action is not None else "unparsed", ok, msg))
            logs[i]["decisions"].append({"step": step, "action": envs[i].fmt(action) if action is not None else None, "valid": ok,
                                         "think_tokens": o["think_tokens"], "answer": o["answer"],
                                         "thinking": o["thinking"]})
            if envs[i].solved or getattr(envs[i], "done", False):
                done[i] = True
        n_solved = sum(e.solved for e in envs)
        print(f"  [{env_name} b={budget}] step {step + 1}/{max_steps}: {len(active)} active, "
              f"{n_solved}/{len(envs)} solved ({time.time() - t0:.0f}s)", flush=True)
    with open(out_path, "w") as f:
        for e, log in zip(envs, logs):
            d = log["decisions"]
            if hasattr(e, "summary"):
                log.update(e.summary())
            log.update(solved=e.solved, steps=len(d),
                       invalid=sum(not x["valid"] for x in d),
                       mean_think_tokens=sum(x["think_tokens"] for x in d) / max(len(d), 1))
            f.write(json.dumps(log) + "\n")
    sr = sum(e.solved for e in envs) / len(envs)
    print(f"==> {env_name} budget={budget}: success {sr:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    ap.add_argument("--model", required=True,
                    help="name in configs/config.yaml, or a checkpoint folder from src/train.py (budgets = imagined steps)")
    ap.add_argument("--envs", nargs="+")
    ap.add_argument("--budgets", nargs="+")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--obs", choices=["image", "text"], default="image",
                    help="text = ASCII board instead of a screenshot (perception control)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--wm", help="separate-world-model baseline: the text world-model checkpoint whose prediction "
                                 "the policy checkpoint (--model) reads")
    ap.add_argument("--reset-memory", action="store_true",
                    help="phase-2 checkpoints: start every decision from the initial memory (does the model use it?)")
    ap.add_argument("--hint", default="none",
                    help="privileged solver hint for the teacher check: none | next-action | subgoal-K "
                         "(board K optimal moves ahead); results go to results/<obs>_hint-<hint>/")
    args = ap.parse_args()
    if not re.fullmatch(r"none|next-action|subgoal-[1-9][0-9]*", args.hint):
        raise SystemExit(f"--hint must be none, next-action or subgoal-K, got {args.hint}")

    cfg = yaml.safe_load(open(args.config))
    model_name = args.model
    if os.path.isfile(os.path.join(args.model, "plar_config.json")):  # a PLAR checkpoint from src/train.py
        pc = json.load(open(os.path.join(args.model, "plar_config.json")))
        model_name = f"{pc['run']}-{os.path.basename(os.path.normpath(args.model))}"
        mcfg = {"backend": "latent", "checkpoint": args.model, "budgets": [pc["k"]],  # budget = imagined steps
                "reset_memory": args.reset_memory, "wm_checkpoint": args.wm}
        if args.reset_memory:
            model_name += "-memreset"
    else:
        mcfg = cfg["models"][args.model]
    if mcfg.get("text_only") and args.obs != "text":
        raise SystemExit(f"{args.model} is a text-only model: add --obs text")
    budgets = args.budgets or [str(b) for b in mcfg.get("budgets", cfg["budgets"])]
    env_names = args.envs or list(cfg["envs"])
    episodes = args.episodes or cfg["episodes"]
    obs_dir = args.obs if args.hint == "none" else f"{args.obs}_hint-{args.hint}"
    out_dir = os.path.join(args.out, obs_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)

    backend = make_backend(mcfg)
    for env_name in env_names:
        cls = env_class(env_name, cfg["envs"][env_name])
        if args.obs == "text" and getattr(cls, "image_only", False):
            print(f"skip {env_name}: no text-board variant")
            continue
        if args.hint != "none" and hasattr(cls, "request"):
            print(f"skip {env_name}: no solver hints for this benchmark")
            continue
        for b in budgets:
            path = os.path.join(out_dir, f"{env_name}_b{b}.jsonl")
            if os.path.exists(path):
                print(f"skip {path} (exists)")
                continue
            run_budget(backend, env_name, cfg["envs"][env_name], episodes, b, args.obs,
                       cfg.get("history", 10), path, hint=args.hint)


if __name__ == "__main__":
    main()
