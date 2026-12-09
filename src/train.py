"""PLAR training. Phase 1 (this file so far): supervised training on solver trajectories.

Phase 1: the model sees the screenshot (+ recent actions), thinks in (k + 1) * m latent steps and
writes only the solver's optimal action. The latents are also trained as a world model on exact
targets from the engine and solver (current board, boards after the next k optimal moves, the
moves themselves, distance to goal, dead end). Data: python src/data_gen.py (one row per decision).
Phase 2 (--phase 2): latent memory carried across decisions, trained on windows of decisions.
Phase 3 (GRPO on the agent's own play, no teacher) is src/grpo.py.

Single node, any number of GPUs (DDP through torchrun); the global batch is fixed in the config, so
results do not depend on the GPU count. Logs to Weights & Biases. Checkpoints go to
$PLAR_ROOT/checkpoints/<run> (latest/ every save_every steps, final/ at the end); rerunning the same
command resumes from latest/.

  torchrun --standalone --nproc_per_node=2 src/train.py --model qwen3-vl-4b-thinking --run p1-4b
  python src/train.py --model qwen3-vl-4b-thinking --run p1-4b --set k=2 m=1 lr=1e-4   # overrides

Evaluate a checkpoint closed-loop with the usual harness:
  python src/run.py --model $PLAR_ROOT/checkpoints/p1-4b/final --envs sokoban_easy sliding_easy lightsout_easy
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import time
import uuid

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

from envs import env_class, optimal_plan
from latent import (answer_prefix, build_model, chat_prompt, encode, load_processor, load_trainable_state, trainable_state,
                    vision_inputs, wm_prompt, wm_targets, world_model_steps, world_model_text)
from run import build_prompt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
class Decisions(Dataset):
    """data_gen rows -> (screenshot, prompt exactly as run.py builds it, solver action, world-model targets).
    Validation = whole puzzles (the episode's start puzzle up to its target picture, `puzzle` in the data)
    with hash % val_mod == 0, so validation measures unseen puzzles; older data without `puzzle`: by seed."""

    def __init__(self, data_dirs, envs, env_cfgs, k, hist_len, split, val_mod, reasoning="latent",
                 history_images=0, keep_long=False, coconut=False, vision=False):
        self.env_cfgs, self.k, self.hist_len, self.reasoning = env_cfgs, k, hist_len, reasoning
        self.coconut, self.vision = coconut, vision  # baselines: Coconut curriculum, visual-feature targets
        self.history_images = history_images
        self.rows, dropped = [], 0
        for src, data_dir in enumerate([data_dirs] if isinstance(data_dirs, str) else data_dirs):
            for name in envs:
                path = os.path.join(data_dir, f"{name}.jsonl")
                if not os.path.exists(path):
                    if src > 0:  # extra folders (e.g. DAgger rounds) may cover only some puzzles
                        continue
                    raise SystemExit(f"missing {path}: run python src/data_gen.py --envs {name} --out {data_dir}")
                max_steps = env_cfgs[name].get("max_steps", 30)
                for line in open(path):
                    r = json.loads(line)
                    held = (int(r["puzzle"], 16) if "puzzle" in r else r["seed"]) % val_mod == 0
                    if held != (split == "val"):
                        continue
                    if r["step"] >= max_steps and not keep_long:  # long perturbed episodes ("step 35 of 20")
                        dropped += 1
                        continue
                    r["src"] = src
                    self.rows.append(r)
        self.dropped = dropped

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.make_item(self.rows[i])

    def make_item(self, row):
        cfg = self.env_cfgs[row["env"]]
        env = env_class(row["env"], cfg)(seed=row["seed"], **cfg)
        hist, screens = [], []
        for a in row["history"]:
            if self.history_images:
                screens.append(env.render())
            act = env.parse(a)
            ok, msg = env.step(act)
            hist.append((env.fmt(act) if act is not None else "unparsed", ok, msg))
        n_prev = min(self.history_images, len(screens))
        text = build_prompt(env, hist[-self.hist_len:], row["step"], cfg.get("max_steps", 30), "image", n_prev=n_prev)
        plan = row["plan"] if "plan" in row else [a for a, _ in (optimal_plan(env, self.k) or [])]
        item = {"image": env.render(), "text": text, "action": row["action"], **wm_targets(env, row, plan, self.k)}
        if n_prev:
            item["prev"] = screens[-n_prev:]
        if self.reasoning == "text":
            item["cot"] = world_model_text(env, row, plan, self.k)
        if self.reasoning == "wm_policy":  # separate world model: its prediction (here: the true one) is in the prompt
            item["text"] = wm_prompt(text, world_model_text(env, row, plan, self.k))
        if self.coconut:
            item["cot_steps"] = world_model_steps(env, row, plan, self.k)
        if self.vision:  # screens along the plan (the current one first; repeated once the plan ends)
            import copy
            screens, e = [item["image"]], copy.deepcopy(env)
            valid = [True]
            for j in range(self.k):
                if not row["dead_end"] and j < len(plan):
                    ok, _ = e.step(e.parse(plan[j]))
                    assert ok, (row["env"], row["seed"], plan[j])
                screens.append(e.render())
                valid.append(not row["dead_end"])
            item["vis_images"], item["vis_valid"] = screens, torch.tensor(valid)
        return item


class Collate:
    """Answer layout. latent: [latent_close + "Action:"] " <move><end>" (the bracket is given, not trained).
    text: ["Board:\n"] <boards and plan> latent_close "Action:" " <move><end>" (everything after the
    bracket is trained). act_tok marks the " <move><end>" tokens (action accuracy)."""

    def __init__(self, preset, reasoning="latent", coconut_stage=None, k=4):
        self.preset, self.reasoning = preset, reasoning
        # Coconut stage s <= k: the first s reasoning steps are latents, the rest is still written out
        self.partial = coconut_stage is not None and coconut_stage <= k
        self.stage = coconut_stage
        self.proc = None

    def __call__(self, items, train_rows=None):
        """train_rows (windows): rows marked False keep their inputs but get no targets."""
        if self.proc is None:  # built lazily inside each DataLoader worker
            self.proc = load_processor(self.preset)
            tok = self.proc.tokenizer
            self.prefix = tok("Plan:\n" if self.partial else answer_prefix(self.preset, self.reasoning),
                              add_special_tokens=False).input_ids
            self.end = self.preset.get("end_text") or tok.eos_token
        tok = self.proc.tokenizer
        texts = [chat_prompt(self.proc, it["text"], self.preset, 1 + len(it.get("prev", [])))
                 for it in items]
        inputs = encode(self.proc, self.preset, texts, [it.get("prev", []) + [it["image"]] for it in items])
        ans, labels, act = [], [], []
        train_rows = train_rows or [True] * len(items)
        for it, on in zip(items, train_rows):
            reason = []
            if self.reasoning == "text":
                close = it["cot"] + self.preset.get("latent_close", "") + ("Action:" if it["action"] else "")
                reason = tok(close, add_special_tokens=False).input_ids
            elif self.partial:
                rest = "\n".join(it["cot_steps"][self.stage:])
                close = rest + self.preset.get("latent_close", "") + ("Action:" if it["action"] else "")
                reason = tok(close, add_special_tokens=False).input_ids
            body = tok(" " + it["action"] + self.end, add_special_tokens=False).input_ids if it["action"] else []
            ans.append(self.prefix + reason + body)
            labels.append([-100] * len(self.prefix) + (reason + body if on else [-100] * len(reason + body)))
            act.append([0] * (len(self.prefix) + len(reason)) + [1] * len(body))
        T = max(map(len, ans))
        pad = tok.pad_token_id
        out = {"inputs": dict(inputs),
               "ans_ids": torch.tensor([a + [pad] * (T - len(a)) for a in ans]),
               "ans_mask": torch.tensor([[1] * len(a) + [0] * (T - len(a)) for a in ans]),
               "labels": torch.tensor([l + [-100] * (T - len(l)) for l in labels]),
               "act_tok": torch.tensor([a + [0] * (T - len(a)) for a in act], dtype=torch.bool)}
        for key in ("grid", "move", "dist", "dead", "cls_mask", "act_mask"):
            out[key] = torch.stack([it[key] for it in items])
        off = torch.tensor([not on for on in train_rows])
        if off.any():
            for key in ("grid", "move", "dist"):
                out[key][off] = -100
        out["dead_w"] = (~off).float()
        if "vis_images" in items[0]:
            out["vis_inputs"] = vision_inputs(self.proc, [im for it in items for im in it["vis_images"]])
            out["vis_valid"] = torch.stack([it["vis_valid"] for it in items])
        return out


class Windows(Dataset):
    """Phase 2: consecutive decisions from one episode. Each sample is
      anchor: the episode's first decision (whose screen shows everything in the memory puzzles), run
              WITH gradient but without its own loss, so every window teaches the model to write into
              the memory what later decisions need (it has its own loss in the window that starts at 0);
      burn:   up to burn_max decisions just before the window, without gradient (default 0: the memory
              goes straight from the first decision to the window);
      train:  `window` consecutive decisions with losses, gradients flowing through the memory."""

    def __init__(self, decisions, window, burn_max):
        self.dec, self.windows = decisions, []
        episodes = {}
        for r in decisions.rows:
            episodes.setdefault((r["src"], r["env"], r["seed"]), []).append(r)
        self.episodes = [sorted(ep, key=lambda r: r["step"]) for ep in episodes.values()]
        for e, ep in enumerate(self.episodes):
            for s in range(0, len(ep), window):
                anchor = [0] if s > 0 else []
                burn = list(range(max(1, s - burn_max), s)) if burn_max else []
                self.windows.append((e, anchor, burn, list(range(s, min(s + window, len(ep))))))

    def __len__(self):
        return len(self.windows)

    def length(self, i):
        e, anchor, burn, train = self.windows[i]
        return len(anchor) + len(burn) + len(train)

    def __getitem__(self, i):
        e, anchor, burn, train = self.windows[i]
        ep = self.episodes[e]
        kinds = ["anchor"] * len(anchor) + ["burn"] * len(burn) + ["train"] * len(train)
        return {"items": [self.dec.make_item(ep[j]) for j in anchor + burn + train], "kinds": kinds}


class WindowCollate:
    """Right-aligns the windows of a batch in time: position t holds every window's decision at t;
    windows that start later are inactive (placeholder inputs, memory kept at its initial value)."""

    def __init__(self, collate):
        self.collate = collate

    def __call__(self, windows):
        T = max(len(w["items"]) for w in windows)
        steps, active, train, grad = [], [], [], []
        for t in range(T):
            items, act, tr, gr = [], [], [], []
            for w in windows:
                j = t - (T - len(w["items"]))
                kind = w["kinds"][j] if j >= 0 else None
                items.append(w["items"][max(j, 0)])
                act.append(j >= 0)
                tr.append(kind == "train")
                gr.append(kind in ("anchor", "train"))
            steps.append(self.collate(items, train_rows=tr))
            active.append(act)
            train.append(tr)
            grad.append(gr)
        return {"steps": steps, "active": torch.tensor(active).T, "train": torch.tensor(train).T,
                "grad": torch.tensor(grad).T}


class ShardSampler(Sampler):
    """Seeded shuffle per epoch, sharded by rank, able to start mid-epoch (for resuming)."""

    def __init__(self, n, rank, world, seed, shuffle=True, lengths=None, group=64):
        self.n, self.rank, self.world, self.seed, self.shuffle = n, rank, world, seed, shuffle
        self.lengths, self.group = lengths, group  # windows: sort within groups so a batch has similar lengths
        self.epoch, self.start = 0, 0

    def set(self, epoch, start=0):
        self.epoch, self.start = epoch, start

    def indices(self):
        idx = list(range(self.n))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(idx)
        idx = idx[: self.n - self.n % self.world] if self.shuffle else idx
        idx = idx[self.rank::self.world]
        if self.lengths is not None:
            g = self.group
            idx = [i for c in range(0, len(idx), g) for i in sorted(idx[c:c + g], key=self.lengths)]
        return idx

    def __iter__(self):
        return iter(self.indices()[self.start:])

    def __len__(self):
        return len(self.indices()) - self.start


def to_device(batch, device):
    if isinstance(batch, list):
        return [to_device(b, device) for b in batch]
    out = {}
    for k, v in batch.items():
        out[k] = to_device(v, device) if isinstance(v, (dict, list)) else v.to(device, non_blocking=True)
    return out


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------
def load_config(path, model, overrides, phase=1):
    full = yaml.safe_load(open(path))
    if model not in full["models"]:
        raise SystemExit(f"unknown model {model}; presets: {', '.join(full['models'])}")
    cfg = dict(full["defaults"])
    preset = dict(full["models"][model])
    cfg.update(preset.pop("train", {}))           # per-model training overrides (e.g. micro_batch)
    if phase >= 2:
        cfg.update(full.get("phase2", {}))          # phase-2 defaults (memory, windows, all puzzles)
    if phase == 3:
        cfg.update(full.get("phase3", {}))          # phase-3 (GRPO) settings, see src/grpo.py
    for kv in overrides:
        key, val = kv.split("=", 1)
        val = yaml.safe_load(val)
        if key.startswith("loss."):
            cfg["loss"] = dict(cfg["loss"], **{key[5:]: val})
        elif key.startswith("lora."):
            cfg["lora"] = dict(cfg["lora"], **{key[5:]: val})
        elif key in cfg:
            cfg[key] = val
        else:
            raise SystemExit(f"unknown setting {key}")
    if not cfg["world_model"]:  # ablation: action loss only, same architecture
        cfg["loss"] = dict(cfg["loss"], grid=0.0, move=0.0, dist=0.0, dead=0.0)
    if cfg["reasoning"] in ("text", "wm_policy"):  # text world model / policy of a separate world model: no latents
        cfg["m"] = 0
    if cfg["reasoning"] not in ("latent", "text", "wm_policy"):
        raise SystemExit("reasoning must be latent, text or wm_policy")
    if cfg["wm_target"] not in ("board", "vision"):
        raise SystemExit("wm_target must be board or vision")
    if cfg["wm_target"] == "vision":  # baseline: the latents predict screen features instead of boards
        cfg["loss"] = dict(cfg["loss"], grid=0.0, move=0.0, dist=0.0, dead=0.0)
    if cfg["coconut_stage"] is not None:  # Coconut (Hao et al.): no board targets, no bottleneck, fixed depth
        if cfg["reasoning"] != "latent" or not cfg["m"]:
            raise SystemExit("coconut_stage needs reasoning: latent and m > 0")
        cfg.update(world_model=False, bottleneck=False, k_random=False)
        cfg["loss"] = dict(cfg["loss"], grid=0.0, move=0.0, dist=0.0, dead=0.0)
    if cfg["mem"] and cfg["m"] == 0:
        raise SystemExit("mem needs latents (m > 0)")
    cfg["preset"], cfg["model"] = preset, model
    return cfg


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def reduce_stats(stats, device, world):
    keys = sorted(stats)
    t = torch.stack([torch.as_tensor(stats[k], dtype=torch.float32, device=device) for k in keys])
    if world > 1:
        dist.all_reduce(t)
        t /= world
    return {k: v.item() for k, v in zip(keys, t)}


@torch.no_grad()
def evaluate(model, loader, device, world, max_batches):
    model.eval()
    sums, n = {}, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        _, stats = model(to_device(batch, device))
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    model.train()
    if n == 0:
        return {}
    return {f"val/{k}": v for k, v in reduce_stats({k: v / n for k, v in sums.items()}, device, world).items()}


def save(ckpt_dir, name, model, opt, sched, step, epoch, pos, cfg, wandb_id):
    tmp = os.path.join(ckpt_dir, f".{name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    torch.save(trainable_state(model), os.path.join(tmp, "trainable.pt"))
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "epoch": epoch, "pos": pos,
                "wandb_id": wandb_id}, os.path.join(tmp, "train_state.pt"))
    pc = {k: cfg[k] for k in ("run", "model", "preset", "lora", "k", "m", "phase", "dtype", "envs", "reasoning",
                              "k_random", "world_model", "text_max_new", "bottleneck", "mem", "history_images",
                              "carry", "wm_target", "coconut_stage")}
    json.dump(dict(pc, step=step), open(os.path.join(tmp, "plar_config.json"), "w"), indent=2)
    final = os.path.join(ckpt_dir, name)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "train.yaml"))
    ap.add_argument("--model", required=True, help="preset name in configs/train.yaml")
    ap.add_argument("--run", required=True, help="run name (W&B name and checkpoint folder)")
    ap.add_argument("--phase", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. k=2 m=1 lr=1e-4 loss.grid=0.5")
    args = ap.parse_args()
    if args.phase not in (1, 2):
        raise SystemExit("train.py runs phases 1 and 2; phase 3 (GRPO) is src/grpo.py")

    cfg = load_config(args.config, args.model, args.set, args.phase)
    cfg.update(run=args.run, phase=args.phase)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    main_proc = rank == 0
    torch.manual_seed(cfg["seed"] + rank)

    ckpt_root = cfg.get("ckpt_root") or os.path.join(os.environ.get("PLAR_ROOT", ROOT), "checkpoints")
    ckpt_dir = os.path.join(ckpt_root, args.run)
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---- data ----
    env_cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))["envs"]
    absdir = lambda d: d if os.path.isabs(d) else os.path.join(ROOT, d)
    data_dirs = [absdir(cfg["data_dir"])] + [absdir(d) for d in cfg["extra_data"]]
    hist = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml"))).get("history", 10)
    windows = cfg["mem"] > 0
    mk = lambda split: Decisions(data_dirs, cfg["envs"], env_cfgs, cfg["k"], hist, split, cfg["val_mod"], cfg["reasoning"],
                                 history_images=cfg["history_images"], keep_long=windows,
                                 coconut=cfg["coconut_stage"] is not None, vision=cfg["wm_target"] == "vision")
    train_ds, val_ds = mk("train"), mk("val")
    n_dec = len(train_ds)
    micro = cfg["micro_batch"]
    accum = max(1, cfg["global_batch"] // (micro * world))
    if micro * world * accum != cfg["global_batch"] and main_proc:
        print(f"!! global_batch {cfg['global_batch']} is not micro_batch x GPUs x accum; using {micro * world * accum}")
    collate = Collate(cfg["preset"], cfg["reasoning"], cfg["coconut_stage"], cfg["k"])
    lengths = None
    if windows:  # phase 2: windows of consecutive decisions, memory carried between them
        train_ds, val_ds = Windows(train_ds, cfg["window"], cfg["burn_max"]), Windows(val_ds, cfg["window"], cfg["burn_max"])
        collate, lengths = WindowCollate(collate), train_ds.length
    sampler = ShardSampler(len(train_ds), rank, world, cfg["seed"], lengths=lengths)
    loader = DataLoader(train_ds, batch_size=micro, sampler=sampler, collate_fn=collate, drop_last=True,
                        num_workers=cfg["workers"], pin_memory=device.type == "cuda", persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=micro, sampler=ShardSampler(len(val_ds), rank, world, 0, shuffle=False),
                            collate_fn=collate, num_workers=cfg["workers"])
    steps_per_epoch = len(sampler) // (micro * accum)
    total = int(steps_per_epoch * cfg["epochs"])   # epochs may be fractional (Coconut stages)
    if cfg.get("max_steps"):  # short smoke runs
        total = min(total, cfg["max_steps"])

    # ---- model ----
    dtype = getattr(torch, cfg["dtype"])
    model = build_model(cfg["preset"], cfg["lora"], cfg["k"], cfg["m"], cfg["loss"], dtype=dtype,
                        k_random=cfg["k_random"], bottleneck=cfg["bottleneck"], mem=cfg["mem"],
                        carry=cfg["carry"], checkpoint_steps=cfg["checkpoint_steps"], wm_target=cfg["wm_target"]).to(device)
    if cfg["coconut_stage"] is not None:  # stage s thinks with s groups of latents (stage k + 1: all of them)
        model.k_train = min(cfg["coconut_stage"], cfg["k"] + 1) - 1
    lora_params = [p for n, p in model.hf.named_parameters() if p.requires_grad]
    extra_params = (list(model.latent_in.parameters()) + list(model.heads.parameters())) if model.m > 0 else []
    if model.vis_head is not None:
        extra_params += list(model.vis_head.parameters())
    if model.mem:
        extra_params += [model.mem_init] + list(model.mem_out.parameters())
    opt = torch.optim.AdamW([{"params": lora_params, "lr": cfg["lr"]}, {"params": extra_params, "lr": cfg["lr_extra"]}],
                            weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
    warm = int(cfg["warmup"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))

    step, epoch, pos, wandb_id = 0, 0, 0, None
    latest = os.path.join(ckpt_dir, "latest")
    if os.path.exists(os.path.join(latest, "train_state.pt")):
        load_trainable_state(model, torch.load(os.path.join(latest, "trainable.pt"), map_location="cpu"))
        st = torch.load(os.path.join(latest, "train_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, epoch, pos, wandb_id = st["step"], st["epoch"], st["pos"], st["wandb_id"]
        if main_proc:
            print(f"resumed from {latest} at step {step} (epoch {epoch}, sample {pos} of this rank's shard)")
    elif cfg["init_from"]:  # e.g. phase 2 starts from the phase-1 checkpoint (memory starts fresh)
        load_trainable_state(model, torch.load(os.path.join(cfg["init_from"], "trainable.pt"), map_location="cpu"))
        if main_proc:
            print(f"initialized from {cfg['init_from']}")
    n_trainable = sum(p.numel() for p in lora_params + extra_params)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if device.type == "cuda" else None) \
        if world > 1 else model

    run = None
    if main_proc:
        what = f"{len(train_ds)} windows of up to {cfg['window']} decisions ({n_dec} decisions)" if windows else \
            f"{len(train_ds)} decisions ({train_ds.dropped} dropped: step >= max_steps)"
        print(f"phase {args.phase}: train {what}, val {len(val_ds)}; memory {cfg['mem']}"
              f"{'' if cfg['carry'] else ' (NOT carried: control run)'}; "
              f"{world} GPU(s) x micro {micro} x accum {accum} = batch {micro * world * accum}; "
              f"{steps_per_epoch} steps/epoch, {total} steps; trainable {n_trainable / 1e6:.1f}M; "
              f"reasoning {cfg['reasoning']}, latents per decision "
              f"{((model.k_train if model.k_train is not None else cfg['k']) + 1) * cfg['m']}"
              f"{'' if cfg['coconut_stage'] is None else ' (Coconut stage %d)' % cfg['coconut_stage']}"
              f"{' (latents predict screen features)' if cfg['wm_target'] == 'vision' else ''}"
              f"{' (random depth 0..k in training)' if cfg['k_random'] and cfg['m'] else ''}", flush=True)
        if cfg["wandb"]:
            import wandb

            wandb_id = wandb_id or uuid.uuid4().hex[:12]
            run = wandb.init(project=cfg["wandb_project"], entity=cfg.get("wandb_entity"), name=args.run, id=wandb_id,
                             resume="allow", config={k: v for k, v in cfg.items() if k != "preset"} | {"hf_id": cfg["preset"]["hf_id"],
                             "world_size": world, "accum": accum, "n_train": len(train_ds), "trainable_M": n_trainable / 1e6})

    # ---- loop ----
    model.train()
    t0, last_log = time.time(), {}
    while step < total:
        sampler.set(epoch, pos)
        it = iter(loader)
        while step < total:
            stats_acc = {}
            if cfg["k_random"]:  # imagined steps for this optimizer step (same on all GPUs, reproducible)
                model.k_cur = random.Random(cfg["seed"] * 1_000_003 + step).randint(0, cfg["k"])
            for a in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    batch = None
                    break
                batch = to_device(batch, device)
                sync = a == accum - 1 or world == 1
                ctx = ddp.no_sync() if (world > 1 and not sync) else _null()
                with ctx:
                    loss, stats = ddp(batch)
                    (loss / accum).backward()
                for k, v in stats.items():
                    stats_acc[k] = stats_acc.get(k, 0.0) + v / accum
                pos += micro
            if batch is None:  # epoch finished
                opt.zero_grad(set_to_none=True)
                break
            gnorm = torch.nn.utils.clip_grad_norm_(lora_params + extra_params, cfg["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % cfg["log_every"] == 0 or step == 1:
                log = reduce_stats(stats_acc, device, world)
                if main_proc:
                    dt = time.time() - t0
                    if device.type == "cuda":
                        log["mem_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
                    log.update({"lr": sched.get_last_lr()[0], "grad_norm": gnorm.item(), "epoch": epoch + pos / max(len(train_ds) / world, 1),
                                "sec_per_step": dt / (cfg["log_every"] if step > 1 else 1)})
                    k = cfg["k"]
                    print(f"step {step}/{total} loss {log['loss']:.3f} act {log['acc/action']:.3f} "
                          f"board@0 {log.get('wm/board_acc_t+0', 0):.3f} board@{k} {log.get(f'wm/board_acc_t+{k}', 0):.3f} "
                          f"{log['sec_per_step']:.2f}s/step {log.get('mem_gb', 0):.1f}GB", flush=True)
                    if run:
                        run.log(log, step=step)
                t0 = time.time()
            if step % cfg["eval_every"] == 0 or step == total:
                v = evaluate(ddp, val_loader, device, world, cfg["eval_batches"])
                if main_proc:
                    print("  " + "  ".join(f"{k} {x:.3f}" for k, x in v.items() if k in
                                           ("val/loss", "val/acc/action", "val/wm/board_acc_t+0", "val/wm/move_acc")), flush=True)
                    if run:
                        run.log(v, step=step)
            if step % cfg["save_every"] == 0 and main_proc:
                save(ckpt_dir, "latest", model, opt, sched, step, epoch, pos, cfg, wandb_id)
            if world > 1 and step % cfg["save_every"] == 0:
                dist.barrier()
        else:
            break
        if step < total:
            epoch, pos = epoch + 1, 0

    if main_proc:
        save(ckpt_dir, "final", model, opt, sched, step, epoch, pos, cfg, wandb_id)
        save(ckpt_dir, "latest", model, opt, sched, step, epoch, pos, cfg, wandb_id)
        print(f"done: {os.path.join(ckpt_dir, 'final')}\nevaluate with:\n  python src/run.py --model "
              f"{os.path.join(ckpt_dir, 'final')} --envs {' '.join(cfg['eval_envs'])}", flush=True)
        if run:
            run.finish()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
