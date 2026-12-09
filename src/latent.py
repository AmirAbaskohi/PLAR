"""PLAR latent model: a VLM that thinks in a short chain of latent vectors and then writes only the action.

One decision:
  [chat prompt + screenshot] -> N = (k + 1) * m latent steps -> "Action: <move>"
Each latent step feeds the previous last-layer hidden state back as the next input embedding
(projected and rescaled to the embedding norm, plus a learned slot embedding). No text is
generated while thinking.

The latents are grouped by imagined step: group 0 = the current board, group j = the board
after the j-th move of the solver's optimal plan (m latents per group). During training, small
heads read each group and predict the exact symbolic board (per-cell classes), the j-th planned
move, the distance to the goal and a dead-end flag. The heads are training-only: at test time the
model sees only the screenshot.

Shared by src/train.py (training) and src/backends.py (the "latent" backend that src/run.py uses
to evaluate a checkpoint closed-loop).
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import Cards, Hanoi, LightsOut, Maze, Sliding, Sokoban

# --------------------------------------------------------------------------------------------
# Symbolic vocabularies for the world-model targets (fixed, so checkpoints stay comparable)
# --------------------------------------------------------------------------------------------
MAX_SIDE = 11                 # boards up to 11x11 (maze)
MAX_CELLS = MAX_SIDE * MAX_SIDE
MAX_DIST = 64                 # distance-to-goal classes 0..63 (clamped)
GRID_CLASSES = {"sokoban": 7, "sliding": 16, "lightsout": 2,   # sliding up to 4x4 tiles
                "maze": 4, "cards": 9, "hanoi": 8}             # cards up to 8 pairs, hanoi up to 7 disks
ACTIONS = {
    "sokoban": ["UP", "DOWN", "LEFT", "RIGHT"],
    "sliding": [f"MOVE {t}" for t in range(1, 16)],
    "lightsout": [f"PRESS {r} {c}" for r in range(1, 7) for c in range(1, 7)],
    "maze": ["UP", "DOWN", "LEFT", "RIGHT"],
    "cards": [f"FLIP {r} {c}" for r in range(1, 7) for c in range(1, 7)],
    "hanoi": [f"MOVE {a} {b}" for a in range(1, 4) for b in range(1, 4) if a != b],
}
TYPES = list(GRID_CLASSES)
CLS_OFFSET = {t: sum(GRID_CLASSES[u] for u in TYPES[:i]) for i, t in enumerate(TYPES)}
ACT_OFFSET = {t: sum(len(ACTIONS[u]) for u in TYPES[:i]) for i, t in enumerate(TYPES)}
N_CLASSES = sum(GRID_CLASSES.values())
N_ACTIONS = sum(len(a) for a in ACTIONS.values())
ACT_ID = {(t, a): ACT_OFFSET[t] + i for t in TYPES for i, a in enumerate(ACTIONS[t])}


def puzzle_type(env):
    if isinstance(env, Sokoban):
        return "sokoban"
    if isinstance(env, Sliding):
        return "sliding"
    if isinstance(env, LightsOut):
        return "lightsout"
    if isinstance(env, Maze):
        return "maze"
    if isinstance(env, Cards):
        return "cards"
    if isinstance(env, Hanoi):
        return "hanoi"
    raise ValueError(f"no world-model vocabulary for {type(env).__name__}")


def valid_masks(env):
    """Which grid classes and actions exist for this env (others are masked out of the heads)."""
    t = puzzle_type(env)
    cls, act = torch.zeros(N_CLASSES, dtype=torch.bool), torch.zeros(N_ACTIONS, dtype=torch.bool)
    if t == "sokoban":
        n_cls, acts = 7, ACTIONS["sokoban"]
    elif t == "sliding":
        n_cls, acts = env.n * env.n, [f"MOVE {i}" for i in range(1, env.n * env.n)]
    elif t == "lightsout":
        n_cls, acts = 2, [f"PRESS {r} {c}" for r in range(1, env.n + 1) for c in range(1, env.n + 1)]
    else:  # newer puzzles describe themselves
        n_cls, acts = env.n_classes(), env.all_actions()
    cls[CLS_OFFSET[t]:CLS_OFFSET[t] + n_cls] = True
    for a in acts:
        act[ACT_ID[(t, a)]] = True
    return cls, act


def wm_targets(env, row, plan_actions, k):
    """World-model targets for k imagined steps from one data_gen row.

    grid [k+1, MAX_CELLS]: group 0 = current board, group j = board after the j-th optimal move;
                           after the puzzle is solved the solved board repeats; -100 = no target.
    move [k+1]:            group j >= 1 = the j-th optimal move (global action id), -100 otherwise.
    dist [k+1]:            moves to goal from each board (clamped), -100 at a dead end.
    dead []:               1.0 if the current board can no longer be solved (Sokoban).
    """
    t = puzzle_type(env)
    if len(row["future"]) < min(k, len(plan_actions)):
        raise ValueError(f"data has {len(row['future'])} future boards, training asks for k={k}: "
                         "regenerate with python src/data_gen.py --k <k>")

    def flat(g):
        cells = [CLS_OFFSET[t] + c for r in g for c in r]
        return cells + [-100] * (MAX_CELLS - len(cells))

    grid = torch.full((k + 1, MAX_CELLS), -100, dtype=torch.long)
    move = torch.full((k + 1,), -100, dtype=torch.long)
    dist = torch.full((k + 1,), -100, dtype=torch.long)
    grid[0] = torch.tensor(flat(row["grid"]))
    if not row["dead_end"]:
        dist[0] = min(row["dist"], MAX_DIST - 1)
        future = row["future"]
        for j in range(1, k + 1):
            g = future[min(j, len(future)) - 1] if future else row["grid"]
            grid[j] = torch.tensor(flat(g))
            dist[j] = min(max(row["dist"] - j, 0), MAX_DIST - 1)
            if j <= len(plan_actions):
                move[j] = ACT_ID[(t, plan_actions[j - 1])]
    cls, act = valid_masks(env)
    return {"grid": grid, "move": move, "dist": dist, "dead": torch.tensor(float(row["dead_end"])),
            "cls_mask": cls, "act_mask": act}


# --------------------------------------------------------------------------------------------
# Prompting
# --------------------------------------------------------------------------------------------
def chat_prompt(proc, text, preset, n_images=1):
    """Chat-formatted prompt with n images (oldest first), ending where the latent thoughts start.
    preset: latent_open is appended unless the template already ends with it; chat_template_kwargs
    (e.g. Gemma 4's enable_thinking) are passed to the template."""
    latent_open = preset.get("latent_open", "")
    msgs = [{"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": text}]}]
    p = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                 **(preset.get("chat_template_kwargs") or {}))
    if latent_open and not p.rstrip().endswith(latent_open.strip()):
        p += latent_open
    return p


def encode(proc, preset, texts, images_per_item):
    """Processor call for a batch: images_per_item[i] lists the images of prompt i (oldest first). Gemma's
    processor wants them nested per prompt (preset nested_images: true), the Qwen/GLM ones as one flat list."""
    images = images_per_item if preset.get("nested_images") else [im for ims in images_per_item for im in ims]
    return proc(text=texts, images=images, padding=True, return_tensors="pt")


def answer_prefix(preset, reasoning="latent"):
    """Text given before the model writes. Latent: it follows the latents and the model writes
    ' <move>' + end_text. Text world model: the model writes the boards, closes its thoughts and acts."""
    if reasoning == "text":
        return "Board:\n"
    return preset.get("latent_close", "") + "Action:"


SOKOBAN_CHARS = ".#o$*@+"   # floor, wall, target, box, box on target, player, player on target (state_grid classes)
MAZE_CHARS = ".#G@"         # floor, wall, goal, you


def board_text(ptype, grid):
    if ptype == "sokoban":
        return "\n".join("".join(SOKOBAN_CHARS[c] for c in row) for row in grid)
    if ptype == "maze":
        return "\n".join("".join(MAZE_CHARS[c] for c in row) for row in grid)
    if ptype == "cards":  # every card still in play with its letter, matched cards as .
        return "\n".join("".join("." if c == 0 else chr(64 + c) for c in row) for row in grid)
    if ptype in ("sliding", "hanoi"):
        return "\n".join(" ".join("_" if c == 0 else str(c) for c in row) for row in grid)
    return "\n".join("".join(str(c) for c in row) for row in grid)


def world_model_text(env, row, plan, k):
    """Text world model (VAGEN-style) written before the action: the current board, then the next k
    moves of the plan with the board after each. Starts right after answer_prefix(..., "text")."""
    t = puzzle_type(env)
    lines = [board_text(t, row["grid"])]
    if row["dead_end"]:
        lines.append("This board can no longer be solved.")
        return "\n".join(lines)
    lines.append("Plan:")
    for j, (a, g) in enumerate(zip(plan[:k], row["future"][:k]), 1):
        lines += [f"{j}. {a}", board_text(t, g)]
    return "\n".join(lines)


def world_model_steps(env, row, plan, k):
    """The text world model split into its reasoning steps (Coconut curriculum): step 0 = the current board,
    step j = the j-th planned move and the board after it. "\n".join(steps[0], "Plan:", *steps[1:]) is
    world_model_text (dead ends: the board and the dead-end sentence)."""
    t = puzzle_type(env)
    steps = [board_text(t, row["grid"])]
    if row["dead_end"]:
        return steps + ["This board can no longer be solved."]
    return steps + [f"{j}. {a}\n{board_text(t, g)}" for j, (a, g) in enumerate(zip(plan[:k], row["future"][:k]), 1)]


WM_INTRO = "A separate world model looked at the screen and predicts the board and the next moves:"


def wm_prompt(text, cot):
    """Prompt of the policy in the separate-world-model baseline: the usual prompt plus the world model's
    written prediction (training: the true boards and plan; test: what the world-model checkpoint writes)."""
    return f"{text}\n\n{WM_INTRO}\n{cot.strip()}"


def vision_inputs(proc, images):
    """Image-processor tensors for a flat list of screens (the visual-feature baseline's targets)."""
    ip = proc.image_processor(images=images, return_tensors="pt")
    return {n: v for n, v in ip.items() if torch.is_tensor(v)}


@torch.no_grad()
def image_features(base, ip):
    """One feature vector per image: the vision encoder's output tokens (after the projector into the language
    model's embedding space), averaged. Targets of the visual-feature baseline (MIRAGE-style)."""
    ip = dict(ip, pixel_values=ip["pixel_values"].to(base.dtype))
    out = base.model.get_image_features(**ip)
    while not torch.is_tensor(out) and not (isinstance(out, (list, tuple)) and torch.is_tensor(out[0])):
        out = out.pooler_output if getattr(out, "pooler_output", None) is not None else (
            out.last_hidden_state if getattr(out, "last_hidden_state", None) is not None else out[0])
    if torch.is_tensor(out):
        if out.dim() == 2:  # all images' tokens concatenated: split by each image's token count
            merge = getattr(getattr(base.model, "visual", None), "spatial_merge_size", 1) or 1
            out = torch.split(out, (ip["image_grid_thw"].prod(-1) // merge ** 2).tolist())
        else:
            out = list(out)
    return torch.stack([o.reshape(-1, o.shape[-1]).float().mean(0) for o in out])


# --------------------------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------------------------
class LatentIn(nn.Module):
    """Maps the last hidden state to the next input embedding: linear (identity init), rescaled to
    the RMS of the token embeddings (hidden states and embeddings live at very different norms),
    plus a learned embedding for the slot position."""

    def __init__(self, d, n_slots, embed_rms):
        super().__init__()
        self.proj = nn.Linear(d, d)
        nn.init.eye_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.slot = nn.Parameter(torch.randn(n_slots, d) * embed_rms)
        self.register_buffer("rms", torch.tensor(float(embed_rms)))

    def forward(self, h, slot, dtype):
        x = self.proj(h.float())
        x = x * (self.rms / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt())
        return (x + self.slot[slot]).to(dtype)


class WMHeads(nn.Module):
    """Training-only world-model heads, shared across imagined steps and puzzles."""

    def __init__(self, d, width=1024):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d, width), nn.GELU())
        self.grid = nn.Linear(width, MAX_CELLS * N_CLASSES)
        self.move = nn.Linear(width, N_ACTIONS)
        self.dist = nn.Linear(width, MAX_DIST)
        self.dead = nn.Linear(width, 1)

    def forward(self, g):  # g [B, G, d]
        z = self.trunk(g)
        B, G, _ = g.shape
        return (self.grid(z).view(B, G, MAX_CELLS, N_CLASSES), self.move(z), self.dist(z), self.dead(z[:, 0, :]).squeeze(-1))


def hidden_size(config):
    return getattr(config, "text_config", config).hidden_size


class LinearAttnStreams:
    """Latent bottleneck for linear-attention (Gated DeltaNet) layers, e.g. Qwen3.5.

    Masking positions cannot hide the prompt there: such a layer has no keys to mask, only a recurrent state
    (plus a short convolution) that has already absorbed the image and the text. The exact analogue of the
    attention mask is a second state built from the latent positions alone: every latent step updates both
    the full state (which the latents read, so they still see the prompt) and a latents-only state started
    from zero; the answer reads and extends only the latents-only one. Prompt and memory positions update the
    full state only. States are replaced, never modified in place, so gradients flow across latent steps.
    phase: "off" (the layer's own forward), "prompt", "latent" or "answer"."""

    def __init__(self, layers, bottleneck):
        import sys
        self.bottleneck, self.phase, self.states = bottleneck, "off", {}
        for layer in layers:
            mod = sys.modules[type(layer).__module__]
            layer.__dict__["_plar_orig_forward"] = layer.forward
            layer.__dict__["_plar_fns"] = (mod.torch_chunk_gated_delta_rule, mod.apply_mask_to_padding_states)
            layer.forward = self._forward_for(layer)

    def reset(self, phase):
        self.states, self.phase = {}, phase

    def _forward_for(self, layer):
        def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
            if self.phase == "off":
                return layer._plar_orig_forward(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
            return self._run(layer, hidden_states, attention_mask)
        return forward

    def _run(self, L, h, attention_mask):
        from transformers.activations import ACT2FN
        chunk_rule, mask_pad = L._plar_fns
        h = mask_pad(h, attention_mask) if (attention_mask is not None and attention_mask.dim() == 2) else h
        B, T, _ = h.shape
        st = self.states.setdefault(L.layer_idx, {})
        mixed = L.in_proj_qkv(h).transpose(1, 2)
        z = L.in_proj_z(h).reshape(B, T, -1, L.head_v_dim)
        beta = L.in_proj_b(h).sigmoid()
        g = -L.A_log.float().exp() * F.softplus(L.in_proj_a(h).float() + L.dt_bias)
        K = L.conv_kernel_size

        def stream(prefix):
            buf = st.get(prefix + "conv")
            if buf is None:
                buf = mixed.new_zeros(B, mixed.shape[1], K - 1)
            xx = torch.cat([buf, mixed], -1)
            x = ACT2FN[L.activation](F.conv1d(xx, L.conv1d.weight, L.conv1d.bias, groups=xx.shape[1]))
            x = x.transpose(1, 2)
            q, k, v = torch.split(x, [L.key_dim, L.key_dim, L.value_dim], dim=-1)
            q, k = q.reshape(B, T, -1, L.head_k_dim), k.reshape(B, T, -1, L.head_k_dim)
            v = v.reshape(B, T, -1, L.head_v_dim)
            if L.num_v_heads // L.num_k_heads > 1:
                q = q.repeat_interleave(L.num_v_heads // L.num_k_heads, dim=2)
                k = k.repeat_interleave(L.num_v_heads // L.num_k_heads, dim=2)
            out, rec = chunk_rule(q, k, v, g=g, beta=beta, initial_state=st.get(prefix + "rec"),
                                  output_final_state=True, use_qk_l2norm_in_kernel=True)
            st[prefix + "conv"], st[prefix + "rec"] = xx[..., -(K - 1):], rec
            return out

        if self.phase == "answer" and self.bottleneck:
            out = stream("lat_")
        else:
            out = stream("full_")
            if self.phase == "latent":
                stream("lat_")
        out = L.norm(out.reshape(-1, L.head_v_dim), z.reshape(-1, L.head_v_dim)).reshape(B, T, -1)
        return L.out_proj(out)


class PlarModel(nn.Module):
    """hf: an image-text-to-text model (optionally PEFT-wrapped) with .model (decoder + vision) and .lm_head.

    m = 0 gives the baselines without latents (plain action fine-tuning, or the text world model,
    where the reasoning is written out as text in the answer). k_random: each training batch uses a
    random number of imagined steps in 0..k, so that more latent steps can be used at test time.
    bottleneck: the answer tokens cannot attend to the prompt (screenshot, rules, history), only to
    the latents and to themselves, so everything the action needs must pass through the latents.
    Without it the model learns to ignore its latents (phase 1: identical results at every depth).
    mem (phase 2): M memory vectors carried from one decision to the next. They are inserted after the
    prompt, before the latents; the next memory is read from the first M latents of this decision
    (group 0, which is trained to hold the full board, including what is no longer visible)."""

    def __init__(self, hf, k, m, loss_weights=None, k_random=False, bottleneck=True, mem=0, carry=True,
                 checkpoint_steps=False, wm_target="board"):
        super().__init__()
        self.hf, self.k, self.m, self.k_random, self.k_cur = hf, k, m, k_random, k
        self.k_train = None  # Coconut stage s: train with s groups of latents (k_train = s - 1)
        # board: exact boards along the plan (PLAR); vision: features of the screens along the plan (baseline)
        self.wm_target = wm_target
        self.bottleneck = bottleneck and m > 0
        if mem > m:
            raise ValueError(f"mem ({mem}) must be <= m ({m}): memory is read from the first group of latents")
        self.mem = mem
        self.carry = carry  # False = control: the memory slots exist but every decision starts from mem_init
        # windows: keep only the memory between decisions and recompute each decision in the backward pass
        # (each decision builds its own cache, so this is exact); trades ~30% compute for memory
        self.checkpoint_steps = checkpoint_steps
        base = self.base()
        d = hidden_size(base.config)
        emb_mod = base.model.get_input_embeddings()
        embed_rms = emb_mod.weight.detach().float().pow(2).mean(-1).sqrt().mean().item()
        embed_rms *= float(torch.as_tensor(getattr(emb_mod, "embed_scale", 1.0)))  # Gemma scales its embeddings
        self.latent_in = LatentIn(d, (k + 1) * m, embed_rms) if m > 0 else None
        self.heads = WMHeads(d) if m > 0 else None
        self.vis_head = nn.Linear(d, d) if (m > 0 and wm_target == "vision") else None
        if mem > 0:
            self.mem_init = nn.Parameter(torch.randn(mem, d) * embed_rms)
            self.mem_out = LatentIn(d, mem, embed_rms)
        else:
            self.mem_init, self.mem_out = None, None
        self.w = {"action": 1.0, "grid": 1.0, "move": 0.5, "dist": 0.2, "dead": 0.2, **(loss_weights or {})}
        linear = [mod for mod in base.modules() if type(mod).__name__.endswith("GatedDeltaNet")]
        self._la = LinearAttnStreams(linear, self.bottleneck) if linear else None

    def _phase(self, phase, reset=False):
        if self._la is not None:
            if reset:
                self._la.reset(phase)
            self._la.phase = phase

    def base(self):
        return self.hf.get_base_model() if hasattr(self.hf, "get_base_model") else self.hf

    @property
    def dtype(self):
        return self.base().model.get_input_embeddings().weight.dtype

    # ---- latent thinking ------------------------------------------------------------------
    def init_memory(self, B):
        return self.mem_init.to(self.dtype).unsqueeze(0).expand(B, -1, -1) if self.mem else None

    def _pos(self, cache_position, B):
        """Explicit position ids for tokens after the prompt. Multimodal-RoPE models (Qwen-VL, GLM-4V) store a
        per-row offset (rope_deltas) when the prompt is prefilled; continuing positions are cache_position +
        offset on all three axes. Passing them explicitly gives the same positions in every transformers
        version (newer versions derive them from the 2D mask, which breaks for incremental latent steps).
        Other models (Gemma) use their default positions."""
        d = getattr(self.base().model, "rope_deltas", None)
        if d is None:
            return None
        p = cache_position.view(1, -1) + d.to(cache_position.device).view(-1, 1)
        return p.expand(B, -1).unsqueeze(0).expand(3, -1, -1)

    def _embeds_kwargs(self, B, T, device):
        """Extra inputs for positions fed as embeddings (memory, latents). Gemma 4 adds a per-layer embedding
        looked up from each token id; latents have no token, so their token-identity part is zero (the
        context part, computed from the embedding itself, is kept)."""
        tc = self.base().config.get_text_config()
        n = getattr(tc, "hidden_size_per_layer_input", 0) or 0
        if not n:
            return {}
        return {"per_layer_inputs": torch.zeros(B, T, tc.num_hidden_layers, n, device=device, dtype=self.dtype)}

    def think(self, inputs, k, memory=None):
        """Prefill the prompt, [memory,] then run (k + 1) * m latent steps. Test-time k may exceed the
        trained k: extra groups reuse the last trained group's slot embeddings.
        Returns (cache, mask, next position, latent outputs H, length of prompt + memory, next memory)."""
        core = self.base().model
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        L, dev = ids.shape[1], ids.device
        extra = {n: v for n, v in inputs.items() if n not in ("input_ids", "attention_mask")}
        self._phase("prompt", reset=True)
        out = core(input_ids=ids, attention_mask=mask, cache_position=torch.arange(L, device=dev),
                   use_cache=True, **extra)
        pkv, h, hs = out.past_key_values, out.last_hidden_state[:, -1], []
        if self.mem:
            memory = self.init_memory(ids.shape[0]) if (memory is None or not self.carry) else memory
            mask = torch.cat([mask, mask.new_ones(mask.shape[0], self.mem)], 1)
            cp = torch.arange(L, L + self.mem, device=dev)
            out = core(inputs_embeds=memory, attention_mask=mask, past_key_values=pkv, cache_position=cp,
                       position_ids=self._pos(cp, ids.shape[0]), use_cache=True,
                       **self._embeds_kwargs(ids.shape[0], self.mem, dev))
            pkv, h = out.past_key_values, out.last_hidden_state[:, -1]
        P = L + self.mem
        self._phase("latent")
        for i in range((k + 1) * self.m):
            slot = min(i // self.m, self.k) * self.m + i % self.m
            e = self.latent_in(h, slot, self.dtype).unsqueeze(1)
            mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], 1)
            out = core(inputs_embeds=e, attention_mask=mask, past_key_values=pkv,
                       cache_position=(cp := torch.tensor([P + i], device=dev)), position_ids=self._pos(cp, ids.shape[0]),
                       use_cache=True, **self._embeds_kwargs(ids.shape[0], 1, dev))
            pkv, h = out.past_key_values, out.last_hidden_state[:, -1]
            hs.append(h)
        H = torch.stack(hs, 1) if hs else None
        new_mem = None
        if self.mem:
            new_mem = torch.stack([self.mem_out(H[:, i], i, self.dtype) for i in range(self.mem)], 1)
        return pkv, mask, P + len(hs), H, P, new_mem

    def answer_mask(self, mask, prompt_len, T, pkv=None):
        """Attention mask for the next T answer tokens. mask: 2D padding mask over everything so far
        (prompt, latents, earlier answer tokens) plus these T tokens. Without the bottleneck: the 2D mask
        (the model adds the causal part). With it: a 4D additive mask that also hides the prompt.
        Models with sliding-window layers (Gemma) get one mask per layer type, because a sliding layer's
        cache holds only the most recent positions (pkv tells which)."""
        if not self.bottleneck:
            return mask
        B, KV = mask.shape
        dev = mask.device
        q = torch.arange(KV - T, KV, device=dev)                      # absolute positions of the answer tokens

        def build(k_pos, window=None):                                 # k_pos: absolute positions of the keys
            allow = mask.bool()[:, k_pos][:, None, None, :].expand(B, 1, T, len(k_pos)).clone()
            ok = (k_pos[None, :] >= prompt_len) & (k_pos[None, :] <= q[:, None])
            if window:
                ok &= (q[:, None] - k_pos[None, :]) < window
            allow &= ok[None, None]
            out = torch.zeros(B, 1, T, len(k_pos), dtype=self.dtype, device=dev)
            return out.masked_fill(~allow, torch.finfo(self.dtype).min)

        full = build(torch.arange(KV, device=dev))
        tc = self.base().config.get_text_config()
        types = getattr(tc, "layer_types", None) or []
        if "sliding_attention" not in types or pkv is None:
            return full
        i = types.index("sliding_attention")
        kv_len, kv_off = pkv.layers[i].get_mask_sizes(T)
        sliding = build(torch.arange(kv_off, kv_off + kv_len, device=dev), getattr(tc, "sliding_window", None))
        return {"full_attention": full, "sliding_attention": sliding}

    # ---- training -------------------------------------------------------------------------
    def forward(self, batch):
        """Teacher-forced loss. batch from train.Collate (one decision per row) or train.WindowCollate
        (consecutive decisions per row, memory carried between them). Returns (loss, stats)."""
        # random depth: the trainer sets k_cur once per optimizer step, the same on every GPU, so all
        # processes log the same statistics
        k = self.k_cur if (self.training and self.k_random) else self.k
        if self.training and self.k_train is not None:
            k = self.k_train
        if "steps" in batch:
            return self.window_loss(batch, k)
        loss, stats, _ = self.step_loss(batch, k)
        return loss, stats

    def window_loss(self, batch, k):
        """Windows of consecutive decisions, right-aligned in time (see train.Windows). Positions where
        no row needs a gradient (burn-in) run without one; the episode's first decision (anchor) and the
        trained decisions run with one, so the loss of every trained decision reaches back through the
        memory to the screens that wrote it (truncated backpropagation through time)."""
        steps, active, train, grad = batch["steps"], batch["active"], batch["train"], batch["grad"]
        B = active.shape[0]
        memory = self.init_memory(B)
        total, n, sums = 0.0, 0, {}
        for t, step in enumerate(steps):
            act = active[:, t][:, None, None]
            if not grad[:, t].any():
                with torch.no_grad():
                    new_mem = self.think(step["inputs"], k, memory)[-1]
                memory = torch.where(act, new_mem, memory)
                continue
            if self.checkpoint_steps and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                loss, stats, new_mem = checkpoint(self.step_loss, step, k, memory, use_reentrant=False)
            else:
                loss, stats, new_mem = self.step_loss(step, k, memory)
            memory = torch.where(act, new_mem, memory)
            if train[:, t].any():
                total, n = total + loss, n + 1
                for key, v in stats.items():
                    sums[key] = sums.get(key, 0.0) + v
        stats = {key: v / max(n, 1) for key, v in sums.items()}
        # Whether the memory parameters get a gradient depends on the window (burn-in, a single trained
        # step); multi-GPU training needs every parameter in every backward, so touch them with weight 0.
        touch = self.mem_init.sum() + sum(p.sum() for p in self.mem_out.parameters())
        return total / max(n, 1) + 0.0 * touch, stats

    def step_loss(self, batch, k, memory=None):
        base = self.base()
        pkv, mask, pos, H, P, new_mem = self.think(batch["inputs"], k, memory)
        self._phase("answer")
        ans, amask, labels = batch["ans_ids"], batch["ans_mask"], batch["labels"]
        T = ans.shape[1]
        out = base.model(input_ids=ans, attention_mask=self.answer_mask(torch.cat([mask, amask], 1), P, T, pkv),
                         past_key_values=pkv, cache_position=(cp := torch.arange(pos, pos + T, device=ans.device)),
                         position_ids=self._pos(cp, ans.shape[0]), use_cache=True)
        logits = base.lm_head(out.last_hidden_state[:, :-1]).float()
        tgt = labels[:, 1:]
        n_tok = (tgt != -100).sum()
        l_act = F.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=-100, reduction="sum") / n_tok.clamp(min=1)
        pred = logits.argmax(-1)
        # action accuracy: the action tokens (after the last "Action:") all right; act_mask_tok marks them
        at = batch["act_tok"][:, 1:] & (tgt != -100)
        has = at.any(1)
        act_em = ((((pred == tgt) | ~at).all(1)) & has).float().sum() / has.float().sum().clamp(min=1)
        stats = {"loss/action": l_act.detach(), "acc/action": act_em.detach(), "k": torch.tensor(float(k))}
        loss = self.w["action"] * l_act
        if self.m == 0:
            stats["loss"] = loss.detach()
            return loss, stats, new_mem

        B, d = H.shape[0], H.shape[-1]
        G = k + 1
        g = H.float().view(B, G, self.m, d).mean(2)
        grid_l, move_l, dist_l, dead_l = self.heads(g)
        grid_t, move_t, dist_t = batch["grid"][:, :G], batch["move"][:, :G], batch["dist"][:, :G]
        neg = -1e4
        grid_l = grid_l.masked_fill(~batch["cls_mask"][:, None, None, :], neg)
        move_l = move_l.masked_fill(~batch["act_mask"][:, None, :], neg)
        l_grid = _ce(grid_l.flatten(0, 2), grid_t.flatten())
        l_move = _ce(move_l.flatten(0, 1), move_t.flatten())
        l_dist = _ce(dist_l.flatten(0, 1), dist_t.flatten())
        dw = batch.get("dead_w")  # 0 for rows that are not trained at this position (windows)
        l_dead = (F.binary_cross_entropy_with_logits(dead_l, batch["dead"], weight=dw, reduction="sum") / dw.sum().clamp(min=1)
                  if dw is not None else F.binary_cross_entropy_with_logits(dead_l, batch["dead"]))
        w = self.w
        loss = loss + w["grid"] * l_grid + w["move"] * l_move + w["dist"] * l_dist + w["dead"] * l_dead
        stats.update({"loss": loss.detach(), "loss/grid": l_grid.detach(), "loss/move": l_move.detach(),
                      "loss/dist": l_dist.detach(), "loss/dead": l_dead.detach()})
        if self.vis_head is not None:  # baseline: latent group j predicts the features of the screen after move j
            K1 = batch["vis_valid"].shape[1]
            tgt = image_features(base, batch["vis_inputs"]).view(B, K1, -1)[:, :G]
            valid = batch["vis_valid"][:, :G].float()
            cos = F.cosine_similarity(self.vis_head(g), tgt, dim=-1)
            l_vis = ((1 - cos) * valid).sum() / valid.sum().clamp(min=1)
            loss = loss + w.get("vision", 1.0) * l_vis
            stats.update({"loss": loss.detach(), "loss/vision": l_vis.detach(),
                          "wm/vision_cos": ((cos * valid).sum() / valid.sum().clamp(min=1)).detach()})
        with torch.no_grad():
            gp, valid = grid_l.argmax(-1), grid_t != -100
            for j in range(self.k + 1):  # steps beyond this batch's k report 0 weight via count
                if j >= G:
                    continue
                rows = valid[:, j].any(-1)
                board_ok = ((gp[:, j] == grid_t[:, j]) | ~valid[:, j]).all(-1) & rows
                stats[f"wm/board_acc_t+{j}"] = board_ok.float().sum() / rows.float().sum().clamp(min=1)
                stats[f"wm/cell_acc_t+{j}"] = ((gp[:, j] == grid_t[:, j]) & valid[:, j]).float().sum() / valid[:, j].float().sum().clamp(min=1)
            mv = move_t != -100
            stats["wm/move_acc"] = ((move_l.argmax(-1) == move_t) & mv).float().sum() / mv.float().sum().clamp(min=1)
            dv = dist_t != -100
            stats["wm/dist_acc"] = ((dist_l.argmax(-1) == dist_t) & dv).float().sum() / dv.float().sum().clamp(min=1)
        return loss, stats, new_mem

    def seq_logprob(self, batch, k, memory=None):
        """Phase 3: log-probability of given answer tokens (batch from grpo.collate: labels = the sampled
        tokens, -100 on the answer prefix), summed per row, with the same latents and bottleneck as acting.
        Returns (log-prob [B], next memory)."""
        base = self.base()
        pkv, mask, pos, _, P, new_mem = self.think(batch["inputs"], k, memory)
        self._phase("answer")
        ans, amask, labels = batch["ans_ids"], batch["ans_mask"], batch["labels"]
        T = ans.shape[1]
        out = base.model(input_ids=ans, attention_mask=self.answer_mask(torch.cat([mask, amask], 1), P, T, pkv),
                         past_key_values=pkv, cache_position=(cp := torch.arange(pos, pos + T, device=ans.device)),
                         position_ids=self._pos(cp, ans.shape[0]), use_cache=True)
        logits = base.lm_head(out.last_hidden_state[:, :-1]).float()
        tgt = labels[:, 1:]
        lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (lp * (tgt != -100)).sum(1), new_mem

    # ---- reading the latents (qualitative analysis) -----------------------------------------
    @torch.no_grad()
    def decode(self, H, k, cls_mask, act_mask):
        """What the world-model heads read from each group of latents: per group the most likely board (global
        class ids, [B, k+1, MAX_CELLS]), planned move (global action id), distance to goal, and the dead-end
        probability. cls_mask / act_mask: valid_masks of the puzzle ([N_CLASSES], [N_ACTIONS])."""
        B, d = H.shape[0], H.shape[-1]
        g = H.float().view(B, k + 1, self.m, d).mean(2)
        grid_l, move_l, dist_l, dead_l = self.heads(g)
        grid_l = grid_l.masked_fill(~cls_mask.to(grid_l.device)[None, None, None, :], -1e4)
        move_l = move_l.masked_fill(~act_mask.to(move_l.device)[None, None, :], -1e4)
        return {"grid": grid_l.argmax(-1), "grid_conf": grid_l.softmax(-1).amax(-1), "move": move_l.argmax(-1),
                "dist": dist_l.argmax(-1), "dead": torch.sigmoid(dead_l)}

    # ---- acting ---------------------------------------------------------------------------
    @torch.no_grad()
    def act(self, inputs, k, prefix_ids, end_ids, max_new=12, memory=None, temperature=0.0, keep=None):
        """Answer after k imagined steps: greedy, or sampled at `temperature` > 0 (phase-3 rollouts; the
        latents themselves are deterministic). prefix_ids: the answer prefix (same for every row).
        Returns (each row's generated token ids cut after its first end token, next memory)."""
        base = self.base()
        pkv, mask, pos, H, L, new_mem = self.think(inputs, k, memory)
        if keep is not None:  # qualitative analysis: the latent outputs of this decision
            keep["H"] = H
        self._phase("answer")
        B, dev = mask.shape[0], mask.device
        ids = torch.tensor(prefix_ids, device=dev).unsqueeze(0).expand(B, -1)
        ends = torch.tensor(end_ids, device=dev)
        out_ids, done = [], torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(max_new):
            T = ids.shape[1]
            mask = torch.cat([mask, mask.new_ones(B, T)], 1)
            out = base.model(input_ids=ids, attention_mask=self.answer_mask(mask, L, T, pkv), past_key_values=pkv,
                             cache_position=(cp := torch.arange(pos, pos + T, device=dev)),
                             position_ids=self._pos(cp, B), use_cache=True)
            pkv, pos = out.past_key_values, pos + T
            logits = base.lm_head(out.last_hidden_state[:, -1]).float()
            nxt = (torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(1) if temperature > 0
                   else logits.argmax(-1))
            out_ids.append(nxt)
            done |= torch.isin(nxt, ends)
            if done.all():
                break
            ids = nxt.unsqueeze(1)
        rows = torch.stack(out_ids, 1).tolist()
        cut = []
        for r in rows:
            j = next((i for i, t in enumerate(r) if t in end_ids), len(r) - 1)
            cut.append(r[:j + 1])
        return cut, new_mem


def _ce(logits, target):
    n = (target != -100).sum()
    return F.cross_entropy(logits, target, ignore_index=-100, reduction="sum") / n.clamp(min=1)


# --------------------------------------------------------------------------------------------
# Building and loading
# --------------------------------------------------------------------------------------------
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_processor(preset):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(preset["hf_id"], trust_remote_code=True, **preset.get("processor_kwargs", {}))
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    return proc


def build_model(preset, lora, k, m, loss_weights=None, dtype=torch.bfloat16, k_random=False, bottleneck=True, mem=0,
                carry=True, checkpoint_steps=False, wm_target="board"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    hf = AutoModelForImageTextToText.from_pretrained(
        preset["hf_id"], dtype=dtype, attn_implementation=preset.get("attn", "sdpa"), trust_remote_code=True)
    hf.config.use_cache = True
    for p in hf.parameters():
        p.requires_grad_(False)
    hf = get_peft_model(hf, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                       target_modules=preset.get("lora_targets", LORA_TARGETS)))
    return PlarModel(hf, k, m, loss_weights, k_random=k_random, bottleneck=bottleneck, mem=mem, carry=carry,
                     checkpoint_steps=checkpoint_steps, wm_target=wm_target)


def trainable_state(model):
    """LoRA weights + latent input + heads (everything that is trained)."""
    from peft import get_peft_model_state_dict

    return {"lora": get_peft_model_state_dict(model.hf),
            "latent_in": model.latent_in.state_dict() if model.latent_in is not None else None,
            "heads": model.heads.state_dict() if model.heads is not None else None,
            "vis_head": model.vis_head.state_dict() if model.vis_head is not None else None,
            "memory": ({"init": model.mem_init.detach().cpu(), "out": model.mem_out.state_dict()}
                       if model.mem else None)}


def load_trainable_state(model, state):
    from peft import set_peft_model_state_dict

    res = set_peft_model_state_dict(model.hf, state["lora"])
    unexpected = getattr(res, "unexpected_keys", [])
    if unexpected:
        raise RuntimeError(f"unexpected LoRA keys in checkpoint: {unexpected[:3]} ...")
    if model.latent_in is not None and state.get("latent_in") is not None:  # (a text checkpoint has none: Coconut
        model.latent_in.load_state_dict(state["latent_in"])                  # stage 1 starts its latents fresh)
        model.heads.load_state_dict(state["heads"])
    if model.vis_head is not None and state.get("vis_head") is not None:
        model.vis_head.load_state_dict(state["vis_head"])
    if model.mem and state.get("memory"):  # a phase-1 checkpoint has no memory: it stays freshly initialized
        model.mem_init.data.copy_(state["memory"]["init"])
        model.mem_out.load_state_dict(state["memory"]["out"])


def load_checkpoint(path, device):
    """A checkpoint written by train.py: plar_config.json + trainable.pt."""
    pc = json.load(open(os.path.join(path, "plar_config.json")))
    dtype = getattr(torch, pc.get("dtype", "bfloat16"))
    model = build_model(pc["preset"], pc["lora"], pc["k"], pc["m"], dtype=dtype, k_random=pc.get("k_random", False),
                        bottleneck=pc.get("bottleneck", False),  # checkpoints from before the bottleneck had none
                        mem=pc.get("mem", 0), carry=pc.get("carry", True), wm_target=pc.get("wm_target", "board"))
    load_trainable_state(model, torch.load(os.path.join(path, "trainable.pt"), map_location="cpu"))
    return model.to(device).eval(), load_processor(pc["preset"]), pc


class LatentBackend:
    """run.py backend for a trained checkpoint. `budget` = imagined steps k (default: the trained k).
    Text world-model checkpoints write their boards out (budget ignored); think_tokens counts the
    latent positions (latent models) or the generated tokens (text world model)."""

    def __init__(self, cfg):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.proc, self.pc = load_checkpoint(cfg["checkpoint"], self.device)
        tok, preset = self.proc.tokenizer, self.pc["preset"]
        self.reasoning = self.pc.get("reasoning", "latent")
        self.prefix_text = answer_prefix(preset, self.reasoning)
        self.prefix_ids = tok(self.prefix_text, add_special_tokens=False).input_ids
        end = preset.get("end_text") or tok.eos_token
        self.end_ids = list({tok.convert_tokens_to_ids(end), tok.eos_token_id} - {None})
        self.max_new = self.pc.get("text_max_new", 512) if self.reasoning == "text" else 12
        self.batch = cfg.get("batch", 16)
        self.memory = {}  # env -> memory vectors carried to its next decision (phase-2 checkpoints)
        if cfg.get("reset_memory"):  # diagnostic: every decision starts from the initial memory
            self.model.carry = False
        self.history_images = self.pc.get("history_images", 0)  # run.py then sends earlier screenshots too
        self.wm = None
        if self.reasoning == "wm_policy":  # separate-world-model baseline: a text world model writes, this policy acts
            if not cfg.get("wm_checkpoint"):
                raise SystemExit("this policy reads a separate world model: pass --wm <text world-model checkpoint>")
            self.wm = LatentBackend({"checkpoint": cfg["wm_checkpoint"], "batch": self.batch})
            if self.wm.reasoning != "text":
                raise SystemExit("--wm must be a text world-model checkpoint (reasoning: text)")

    def world_model(self, reqs):
        """The separate world model's written prediction for each request (its own action is dropped)."""
        close = (self.wm.pc["preset"].get("latent_close") or "").strip()
        out = []
        for o in self.wm.decide(reqs, self.wm.pc["k"]):
            text = o["answer"][len(self.wm.prefix_text):]
            text = text.split(close)[0] if close else text
            out.append((text.split("Action:")[0], o["think_tokens"]))
        return out

    def decide(self, reqs, budget):
        k = int(budget)
        wm_tokens = None
        if self.wm is not None:
            pred = self.world_model(reqs)
            reqs = [dict(r, text=wm_prompt(r["text"], cot)) for r, (cot, _) in zip(reqs, pred)]
            wm_tokens = [n for _, n in pred]
        out = []
        for s in range(0, len(reqs), self.batch):
            chunk = reqs[s:s + self.batch]
            texts = [chat_prompt(self.proc, r["text"], self.pc["preset"], 1 + len(r.get("prev", [])))
                     for r in chunk]
            inputs = encode(self.proc, self.pc["preset"], texts, [r.get("prev", []) + [r["image"]] for r in chunk])
            inputs = {n: v.to(self.device) for n, v in inputs.items()}
            mem = None
            if self.model.mem:
                init = self.model.init_memory(1)[0]
                mem = torch.stack([self.memory.get(r["env"], init) for r in chunk])
            rows, new_mem = self.model.act(inputs, k, self.prefix_ids, self.end_ids, max_new=self.max_new, memory=mem)
            if new_mem is not None:
                for r, nm in zip(chunk, new_mem):
                    self.memory[r["env"]] = nm
            for ids in rows:
                text = self.proc.tokenizer.decode(ids, skip_special_tokens=True)
                n = len(ids) if self.reasoning == "text" else (k + 1) * self.model.m
                out.append({"thinking": "", "answer": self.prefix_text + text, "think_tokens": n})
        if wm_tokens is not None:  # the world model's written tokens are this agent's reasoning cost
            for o, n in zip(out, wm_tokens):
                o["think_tokens"] = n
        return out
