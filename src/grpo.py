"""PLAR phase 3: reinforcement learning on the agent's own play (GRPO), without the privileged reasoner.

Each iteration, every GPU plays its share of `puzzles_per_iter` new training puzzles, `group` times each,
exactly as at test time (screenshot + text, latents, carried memory) but with the action tokens sampled
at `temperature`. An episode's reward is 1 if the puzzle is solved within its step limit, else 0, and
every decision of the episode gets the group-relative advantage (r - mean) / (std + eps) of its group.
Groups where all episodes get the same reward carry no signal and are skipped.

The update is the policy gradient on the action tokens' log-probability (one update per batch of
rollouts, so the importance ratio is 1 and GRPO's clipping is inactive; no KL term). Because of the latent
bottleneck the action is a function of the latents, so the reward also trains the latent reasoning and
the memory. As in phase 2, the decisions of an episode are recomputed in windows of `window` consecutive
decisions, starting from the memory the rollout produced, with gradients flowing through the memory
inside a window. No solver, engine state or world-model target is used.

Puzzles: training configs (default: the phase-2 puzzles), seeds from `seed_start` on (disjoint from
data_gen, DAgger and evaluation), and puzzles equal to any evaluation puzzle are skipped as in data_gen.

  torchrun --standalone --nproc_per_node=4 src/grpo.py --init $PLAR_ROOT/checkpoints/p2-ours/final --run p3-ours
  ... --set group=8 iters=60 lr=5e-6        # overrides of the phase3 block in configs/train.yaml

Checkpoints: $PLAR_ROOT/checkpoints/<run>/{latest,final}; rerunning the same command resumes from latest/.
Evaluate the result with src/run.py like any other checkpoint.
"""
import argparse
import io
import json
import os
import random
import shutil
import time
import uuid

import torch
import torch.distributed as dist
import yaml
from PIL import Image

from data_gen import eval_boards, key
from envs import env_class
from latent import answer_prefix, build_model, chat_prompt, encode, load_processor, load_trainable_state, trainable_state
from run import build_prompt, parse
from train import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------------------------
# Rollouts
# --------------------------------------------------------------------------------------------
class Episode:
    def __init__(self, name, env_cfg, seed, group):
        self.name, self.seed, self.group = name, seed, group
        self.env = env_class(name, env_cfg)(seed=seed, **env_cfg)
        self.max_steps = env_cfg.get("max_steps", 30)
        self.hist = []        # (action text, ok, message), as run.py shows it
        self.decisions = []   # {"text", "png", "gen" (sampled token ids), "mem" (memory going in, cpu)}
        self.mem = None
        self.done = False

    @property
    def reward(self):
        return float(self.env.solved)


def png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")  # lossless, so the training forward sees exactly the rollout's screen
    return buf.getvalue()


@torch.no_grad()
def rollout(model, proc, preset, episodes, k, hist_len, temperature, batch, prefix_ids, prefix_text, end_ids, device):
    tok = proc.tokenizer
    if model.mem:
        init = model.init_memory(1)[0]
        for e in episodes:
            e.mem = init
    while True:
        active = [e for e in episodes if not e.done]
        if not active:
            break
        for s in range(0, len(active), batch):
            chunk = active[s:s + batch]
            texts, images = [], []
            for e in chunk:
                texts.append(build_prompt(e.env, e.hist[-hist_len:], len(e.decisions), e.max_steps, "image"))
                images.append(e.env.render())
            chats = [chat_prompt(proc, t, preset, 1) for t in texts]
            inputs = encode(proc, preset, chats, [[im] for im in images])
            inputs = {n: v.to(device) for n, v in inputs.items()}
            mem = torch.stack([e.mem for e in chunk]) if model.mem else None
            rows, new_mem = model.act(inputs, k, prefix_ids, end_ids, max_new=12, memory=mem, temperature=temperature)
            for i, (e, ids) in enumerate(zip(chunk, rows)):
                e.decisions.append({"text": texts[i], "png": png(images[i]), "gen": ids,
                                    "mem": e.mem.detach().cpu() if model.mem else None})
                if model.mem:
                    e.mem = new_mem[i]
                action = parse(e.env, prefix_text + tok.decode(ids, skip_special_tokens=True))
                ok, msg = e.env.step(action)
                e.hist.append((e.env.fmt(action) if action is not None else "unparsed", ok, msg))
                if e.env.solved or getattr(e.env, "done", False) or len(e.decisions) >= e.max_steps:
                    e.done = True


# --------------------------------------------------------------------------------------------
# Policy-gradient update
# --------------------------------------------------------------------------------------------
def collate(proc, preset, prefix_ids, items, device):
    """Decisions -> model inputs with the sampled answer tokens as labels (prefix not trained)."""
    tok = proc.tokenizer
    chats = [chat_prompt(proc, it["text"], preset, 1) for it in items]
    images = [[Image.open(io.BytesIO(it["png"])).convert("RGB")] for it in items]
    inputs = encode(proc, preset, chats, images)
    ans = [list(prefix_ids) + list(it["gen"]) for it in items]
    labels = [[-100] * len(prefix_ids) + list(it["gen"]) for it in items]
    T = max(map(len, ans))
    pad = tok.pad_token_id
    batch = {"inputs": dict(inputs),
             "ans_ids": torch.tensor([a + [pad] * (T - len(a)) for a in ans]),
             "ans_mask": torch.tensor([[1] * len(a) + [0] * (T - len(a)) for a in ans]),
             "labels": torch.tensor([l + [-100] * (T - len(l)) for l in labels])}
    batch["inputs"] = {n: v.to(device) for n, v in batch["inputs"].items()}
    return {n: (v.to(device) if torch.is_tensor(v) else v) for n, v in batch.items()}


def window_loss(model, proc, preset, prefix_ids, units, k, n_global, device, checkpoint):
    """units: (episode, start, end, advantage) windows of consecutive decisions, left-aligned in time.
    Returns the loss -sum(A * log p(action)) / n_global over the active decisions."""
    T = max(e2 - s for _, s, e2, _ in units)
    memory = None
    if model.mem:
        memory = torch.stack([ep.decisions[s]["mem"] for ep, s, _, _ in units]).to(device)
    adv = torch.tensor([a for *_, a in units], device=device, dtype=torch.float32)
    total = 0.0
    for t in range(T):
        active = torch.tensor([s + t < e2 for _, s, e2, _ in units], device=device)
        items = [ep.decisions[min(s + t, e2 - 1)] for ep, s, e2, _ in units]  # finished windows repeat (weight 0)
        batch = collate(proc, preset, prefix_ids, items, device)
        if checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as ckpt
            lp, new_mem = ckpt(model.seq_logprob, batch, k, memory, use_reentrant=False)
        else:
            lp, new_mem = model.seq_logprob(batch, k, memory)
        total = total - (adv * active.float() * lp).sum() / n_global
        if model.mem:
            memory = torch.where(active[:, None, None], new_mem, memory)
    return total


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def all_reduce(x, world, device, op="sum"):
    t = torch.as_tensor(x, dtype=torch.float64, device=device).clone()
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX if op == "max" else dist.ReduceOp.SUM)
    return t


def save(ckpt_dir, name, model, opt, it, seed_pos, pc, run, wandb_id):
    tmp = os.path.join(ckpt_dir, f".{name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    torch.save(trainable_state(model), os.path.join(tmp, "trainable.pt"))
    torch.save({"opt": opt.state_dict(), "iter": it, "seed_pos": seed_pos, "wandb_id": wandb_id},
               os.path.join(tmp, "train_state.pt"))
    json.dump(dict(pc, run=run, phase=3, step=it), open(os.path.join(tmp, "plar_config.json"), "w"), indent=2)
    final = os.path.join(ckpt_dir, name)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "train.yaml"))
    ap.add_argument("--init", required=True, help="checkpoint to start from (phase-2 final)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides of the phase3 settings, e.g. group=8 lr=5e-6")
    args = ap.parse_args()

    pc = json.load(open(os.path.join(args.init, "plar_config.json")))  # architecture comes from the checkpoint
    if pc.get("reasoning", "latent") != "latent" or pc.get("history_images", 0):
        raise SystemExit("phase 3 supports latent-reasoning checkpoints without history images")
    cfg = load_config(args.config, pc["model"], args.set, phase=3)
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

    # ---- model ----
    dtype = getattr(torch, pc.get("dtype", "bfloat16"))
    model = build_model(pc["preset"], pc["lora"], pc["k"], pc["m"], dtype=dtype, k_random=False,
                        bottleneck=pc.get("bottleneck", False), mem=pc.get("mem", 0), carry=pc.get("carry", True)).to(device)
    lora_params = [p for p in model.hf.parameters() if p.requires_grad]
    extra = list(model.latent_in.parameters()) if model.m > 0 else []   # heads: no targets in phase 3
    if model.mem:
        extra += [model.mem_init] + list(model.mem_out.parameters())
    params = lora_params + extra
    opt = torch.optim.AdamW([{"params": lora_params, "lr": cfg["lr"]}, {"params": extra, "lr": cfg["lr_extra"]}],
                            weight_decay=0.0, betas=(0.9, 0.95))
    proc = load_processor(pc["preset"])
    tok = proc.tokenizer
    prefix_text = answer_prefix(pc["preset"], "latent")
    prefix_ids = tok(prefix_text, add_special_tokens=False).input_ids
    end = pc["preset"].get("end_text") or tok.eos_token
    end_ids = list({tok.convert_tokens_to_ids(end), tok.eos_token_id} - {None})

    it, seed_pos, wandb_id = 0, 0, None
    latest = os.path.join(ckpt_dir, "latest")
    if os.path.exists(os.path.join(latest, "train_state.pt")):
        load_trainable_state(model, torch.load(os.path.join(latest, "trainable.pt"), map_location="cpu"))
        st = torch.load(os.path.join(latest, "train_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        it, seed_pos, wandb_id = st["iter"], st["seed_pos"], st["wandb_id"]
        if main_proc:
            print(f"resumed from {latest} at iteration {it}", flush=True)
    else:
        load_trainable_state(model, torch.load(os.path.join(args.init, "trainable.pt"), map_location="cpu"))
        if main_proc:
            print(f"initialized from {args.init}", flush=True)

    # ---- puzzles ----
    env_cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "config.yaml")))
    hist_len = env_cfgs.get("history", 10)
    env_cfgs = env_cfgs["envs"]
    ranges = [tuple(int(x) for x in r.split("-")) for r in cfg["exclude_seeds"]]
    banned = {}
    for name in cfg["envs"]:
        ptype = env_cfgs[name].get("type", name)
        if ptype not in banned:
            banned[ptype] = set()
            for other, ocfg in env_cfgs.items():
                if ocfg.get("type", other) == ptype:
                    banned[ptype] |= eval_boards(other, ocfg, ranges)
    G = cfg["group"]
    per_rank = max(1, cfg["puzzles_per_iter"] // world)

    def new_puzzles(it, seed_pos):
        """per_rank puzzles for this rank; seeds are rank-strided so every puzzle is played once."""
        rng = random.Random(cfg["seed"] * 7919 + it * 104729 + rank)
        out = []
        while len(out) < per_rank:
            name = rng.choice(cfg["envs"])
            seed = cfg["seed_start"] + rank + world * seed_pos
            seed_pos += 1
            ecfg = env_cfgs[name]
            if key(env_class(name, ecfg)(seed=seed, **ecfg)) in banned[ecfg.get("type", name)]:
                continue
            out.append((name, seed))
        return out, seed_pos

    run = None
    if main_proc:
        print(f"phase 3 (GRPO): {cfg['iters']} iterations x {per_rank * world} puzzles x {G} episodes; "
              f"temperature {cfg['temperature']}; windows of {cfg['window']}; lr {cfg['lr']}; {world} GPU(s); "
              f"puzzles from {', '.join(cfg['envs'])}", flush=True)
        if cfg["wandb"]:
            import wandb

            wandb_id = wandb_id or uuid.uuid4().hex[:12]
            run = wandb.init(project=cfg["wandb_project"], entity=cfg.get("wandb_entity"), name=args.run, id=wandb_id,
                             resume="allow", config={k: v for k, v in cfg.items() if k != "preset"} |
                             {"init": args.init, "world_size": world, "phase": 3})

    # ---- loop ----
    # eval mode throughout (no LoRA dropout): the update must score the actions with the same policy that sampled them
    model.eval()
    while it < cfg["iters"]:
        t0 = time.time()
        puzzles, seed_pos = new_puzzles(it, seed_pos)
        seed_pos = int(all_reduce(seed_pos, world, device, op="max").item())  # same on every rank, for resuming
        episodes = [Episode(n, env_cfgs[n], s, gi) for gi, (n, s) in enumerate(puzzles) for _ in range(G)]
        rollout(model, proc, pc["preset"], episodes, pc["k"], hist_len, cfg["temperature"], cfg["rollout_batch"],
                prefix_ids, prefix_text, end_ids, device)
        t_roll = time.time() - t0

        # group-relative advantages; groups with one outcome carry no signal
        units, informative, by_env = [], 0, {}
        for gi in range(len(puzzles)):
            grp = episodes[gi * G:(gi + 1) * G]
            r = torch.tensor([e.reward for e in grp])
            by_env.setdefault(grp[0].name, []).extend(r.tolist())
            if r.std() < 1e-6:
                continue
            informative += 1
            adv = ((r - r.mean()) / (r.std() + 1e-4)).tolist()
            for e, a in zip(grp, adv):
                n = len(e.decisions)
                units += [(e, s, min(s + cfg["window"], n), a) for s in range(0, n, cfg["window"])]
        random.Random(cfg["seed"] + it * 31 + rank).shuffle(units)
        units = units[:cfg["max_windows"]]
        n_global = all_reduce(sum(e2 - s for _, s, e2, _ in units), world, device).item()

        loss_sum = 0.0
        if n_global > 0:
            mw = cfg["micro_windows"]
            for c in range(0, len(units), mw):
                loss = window_loss(model, proc, pc["preset"], prefix_ids, units[c:c + mw], pc["k"], n_global, device,
                                   cfg["checkpoint_steps"])
                loss.backward()
                loss_sum += loss.item()
            for p in params:  # every rank must contribute every parameter (some may have no windows)
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if world > 1:
                    dist.all_reduce(p.grad)
            gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"]).item()
            opt.step()
        else:
            gnorm = 0.0
        opt.zero_grad(set_to_none=True)
        it += 1

        # ---- log ----
        rewards = [e.reward for e in episodes]
        stats = {"reward": sum(rewards) / len(rewards), "informative_groups": informative / max(len(puzzles), 1),
                 "episode_len": sum(len(e.decisions) for e in episodes) / len(episodes),
                 "loss": loss_sum, "windows": len(units)}
        keys = sorted(stats)
        tot = all_reduce([stats[k] for k in keys], world, device) / world
        stats = dict(zip(keys, tot.tolist()))
        env_names = sorted(cfg["envs"])
        env_tot = all_reduce([[sum(by_env.get(n, [])), len(by_env.get(n, []))] for n in env_names], world, device)
        for n, (s, c) in zip(env_names, env_tot.tolist()):
            if c:
                stats[f"success/{n}"] = s / c
        stats.update(grad_norm=gnorm, sec_rollout=t_roll, sec_iter=time.time() - t0)
        if main_proc:
            print(f"iter {it}/{cfg['iters']} reward {stats['reward']:.3f} informative {stats['informative_groups']:.2f} "
                  f"len {stats['episode_len']:.1f} windows {int(stats['windows'] * world)} loss {stats['loss']:.4f} "
                  f"gnorm {gnorm:.3f} rollout {t_roll:.0f}s iter {stats['sec_iter']:.0f}s", flush=True)
            if run:
                run.log(stats, step=it)
        if it % cfg["save_every"] == 0 and main_proc:
            save(ckpt_dir, "latest", model, opt, it, seed_pos, pc, args.run, wandb_id)
        if world > 1:
            dist.barrier()

    if main_proc:
        save(ckpt_dir, "final", model, opt, it, seed_pos, pc, args.run, wandb_id)
        save(ckpt_dir, "latest", model, opt, it, seed_pos, pc, args.run, wandb_id)
        print(f"done: {os.path.join(ckpt_dir, 'final')}", flush=True)
        if run:
            run.finish()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
