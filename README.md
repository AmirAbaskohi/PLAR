<div align="center">

# Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles

[Amirhossein Abaskohi](https://amirabaskohi.github.io/)¹, [Yuhang He](https://yuhanghe01.github.io/)², [Neel Joshi](https://neelj.com/)², [Peter West](https://peterwestai.notion.site/)¹, [Giuseppe Carenini](https://www.cs.ubc.ca/~carenini/)¹, [Vibhav Vineet](https://vibhav-vineet.github.io/)²

¹The University of British Columbia &nbsp;&nbsp;&nbsp; ²Microsoft Research

<img src="assets/logos/ubc.svg" height="46" alt="The University of British Columbia"> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <img src="assets/logos/microsoft.svg" height="42" alt="Microsoft">

[![arXiv](https://img.shields.io/badge/arXiv-2612.15943-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.15943)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Models-ffcc4d)](https://huggingface.co/collections/AmirhosseinAbaskohi/plar)
[![Website](https://img.shields.io/badge/Website-PLAR-6250d6)](https://amirabaskohi.github.io/PLAR/)

https://github.com/user-attachments/assets/f038f32b-2012-4d2a-9e32-7e1e628b2219

<sub>Click to watch the overview video: puzzle races against other agents, the boards PLAR imagines in its latents, and its memory.</sub>

</div>

**PLAR: privileged latent reasoning for visual agents.** A vision-language agent looks at a screenshot of a puzzle, thinks in a handful of latent vectors instead of writing text, and outputs only its next move. During training, an exact solver teaches those latents to imagine the board several moves ahead. At test time the agent needs no solver, no text reasoning and no extra tokens.

<p align="center">
  <img src="assets/teaser.png" width="520" alt="Success of PLAR with 10 latents per move compared with open and API models spending up to 8k thinking tokens per move, and with fine-tuned baselines">
</p>

With 10 latent vectors per move, a 4B model fine-tuned with PLAR is level with Kimi K3 at 8k thinking tokens per move and beats every open model at any budget (top), and beats both plain fine-tuning and fine-tuning with written reasoning on harder puzzles that were never seen in training (bottom).

## How it works

<p align="center">
  <img src="assets/method.png" width="900" alt="PLAR training: phase 1 distills a solver's plan into latents behind a bottleneck, phase 2 carries latents across moves as memory, phase 3 trains with GRPO">
</p>

At every move the agent receives the screenshot, the rules and its recent actions, then runs `(k + 1) * m` latent steps (by default `k = 4` lookahead steps with `m = 2` latents each, so 10 latents). Training has three phases:

1. **Privileged distillation into latents.** A teacher with access to the true state and an exact solver (BFS or A*) provides the board after each move of the optimal plan. Latent group `j` is trained to hold the board `j` moves ahead (group 0 holds the current board), together with the planned move, the distance to the goal and whether the position is a dead end. A **latent bottleneck** masks the screenshot and the prompt from the answer, so the action can be computed only from the latents.
2. **Latent memory.** Two latents from the previous move are carried into the next one, so the agent can remember what is no longer on screen.
3. **Reinforcement learning (GRPO).** The agent plays new puzzles and learns from a success reward alone, with no teacher. Because of the bottleneck, the reward also trains the latents and the memory.

The world-model heads are used only for training and for analysis. They never choose actions.

## Puzzles

<p align="center">
  <img src="assets/puzzles.png" width="820" alt="The seven puzzle types: Sokoban, sliding puzzle, Lights Out, Tower of Hanoi, maze, memory maze and memory cards">
</p>

Seven puzzle types, all with exact solvers: Sokoban, sliding puzzle (3x3 and 4x4), Lights Out, Tower of Hanoi, maze, and two memory puzzles where the full picture is shown only on the first move. The agent is trained on one distribution of sizes and lengths and tested on **harder** sets it never saw: longer solutions (Sokoban with 11 to 18 optimal moves, 7-disk Hanoi) and larger boards (7x7 Sokoban, 6x6 Lights Out, 11x11 mazes).

## What the latents hold

The training-time heads can decode every latent group back into a board. Below, the agent's latents at one move (top) next to the solver's plan that served as the training target (bottom): the agent imagines the next four boards from a single screenshot.

<p align="center">
  <img src="assets/latent_plan.png" width="820" alt="Boards decoded from the latents for the next four moves, next to the solver's plan">
</p>

On the memory maze, only a 3x3 window is visible after the first move. With the memory carried across moves, the agent still knows the hidden cells (middle row); when the memory is reset, it does not (bottom row).

<p align="center">
  <img src="assets/memory.png" width="460" alt="Hidden maze cells decoded from the latents with the memory carried versus reset">
</p>

Lookahead, not the number of latents, drives the gains. With the same 10 latents, looking further ahead helps (a), adding latents per step helps little (b), and running more lookahead steps at test time keeps improving success beyond the trained depth (c).

<p align="center">
  <img src="assets/lookahead.png" width="900" alt="Success on harder puzzles as a function of lookahead depth, latents per move, and lookahead steps used at test time">
</p>

## Released models

| Base model | Training | Weights |
|---|---|---|
| Qwen3-VL-4B-Thinking | Phases 1, 2 and 3 (final) | [AmirhosseinAbaskohi/PLAR-Qwen3-VL-4B-Thinking](https://huggingface.co/AmirhosseinAbaskohi/PLAR-Qwen3-VL-4B-Thinking) |

Checkpoints for the other model families in the paper (Gemma 4 E4B, GLM-4.1V-9B-Thinking, Qwen2.5-VL-3B-Instruct, Qwen3.5-4B) will be added.

## Quick start

```bash
git clone https://github.com/AmirAbaskohi/PLAR.git && cd PLAR
python -m venv env-a && source env-a/bin/activate
pip install -r requirements.txt

hf download AmirhosseinAbaskohi/PLAR-Qwen3-VL-4B-Thinking --local-dir checkpoints/PLAR-Qwen3-VL-4B-Thinking
```

Evaluate it on harder and memory puzzles (one GPU with about 16 GB is enough):

```bash
python src/run.py --model checkpoints/PLAR-Qwen3-VL-4B-Thinking \
    --envs sokoban_long hanoi_long maze_big sliding4_long mazemem_big cards_big --episodes 100
```

Or play a single puzzle from Python:

```python
import sys, yaml
sys.path.insert(0, "src")
from envs import env_class
from latent import LatentBackend
from run import build_prompt, parse

agent = LatentBackend({"checkpoint": "checkpoints/PLAR-Qwen3-VL-4B-Thinking"})
cfg = yaml.safe_load(open("configs/config.yaml"))["envs"]["sokoban_long"]
env = env_class("sokoban_long", cfg)(seed=1000, **cfg)
history = []

for step in range(cfg["max_steps"]):
    request = {"text": build_prompt(env, history[-10:], step, cfg["max_steps"], "image"),
               "image": env.render(), "env": env}
    action = parse(env, agent.decide([request], agent.pc["k"])[0]["answer"])
    ok, message = env.step(action)
    history.append((env.fmt(action) if action is not None else "unparsed", ok, message))
    if env.solved:
        break

print(f"solved={env.solved} in {step + 1} moves (optimal: {env.optimal})")
```

## Repository layout

| Path | Contents |
|---|---|
| `src/envs.py` | The seven puzzle types: generators, rendering, exact solvers, symbolic boards |
| `src/data_gen.py` | Training data: solver episodes with privileged targets for every move |
| `src/latent.py` | The PLAR agent: latent steps, bottleneck, memory, training-time heads, losses, loading |
| `src/train.py` | Phases 1 and 2, and the trained baselines |
| `src/grpo.py` | Phase 3 (GRPO on the agent's own play) |
| `src/run.py`, `src/backends.py` | Closed-loop evaluation of trained checkpoints and of untrained models with a thinking budget |
| `src/summarize.py`, `src/seed_table.py`, `src/move_quality.py` | Result tables: success, optimal-move rate, mean and standard deviation over seeds |
| `src/qualitative.py` | Decoding the latents during play: latent plans, memory, before and after RL, probes |
| `scripts/coconut.sh` | Coconut curriculum baseline |
| `scripts/paper_*.py` | Paper and appendix figures |
| `configs/config.yaml` | Puzzle sets and the untrained models of the reasoning-budget study |
| `configs/train.yaml` | Training settings of all phases and the model presets |

## Reproducing the paper

All commands run from the repository root.

### Environments

Two Python environments are used, because the newer model families need a newer `transformers`:

```bash
# Environment A: Qwen3-VL and Qwen2.5-VL agents, and the reasoning-budget study (vLLM)
python -m venv env-a && source env-a/bin/activate
pip install -r requirements.txt

# Environment B: Gemma 4, GLM-4.1V and Qwen3.5 agents
python -m venv env-b && source env-b/bin/activate
pip install -r requirements.txt -r requirements-new-models.txt
```

Quick checks without a GPU (an oracle agent that plays the solver's moves, and a small data run):

```bash
python src/run.py --model oracle --envs sokoban maze_train cards_train --episodes 3 --budgets 0   # 100% success
python src/data_gen.py --envs sokoban_train --decisions 20 --out data/check
```

### 1. Training data

```bash
python src/data_gen.py --envs sokoban_train sliding3_train sliding4_train lightsout_train hanoi_train maze_train \
    mazemem_train cards_train --decisions 12500 --out data/train_v2
```

Training puzzles use seeds from 1,000,000 on, and any puzzle whose initial board equals an evaluation or development puzzle (seeds 1000 to 1199 and 2000 to 2199) is skipped. Phase 1 uses the six fully visible puzzle types, phase 2 all eight sets.

### 2. Training

Model presets are in `configs/train.yaml`: `qwen3-vl-4b-thinking` (main model, environment A), and `gemma-4-e4b`, `glm-4.1v-9b-thinking`, `qwen2.5-vl-3b-instruct` and `qwen3.5-4b` (environment B). The paper trains every model with seeds 17, 137 and 1009.

```bash
M=qwen3-vl-4b-thinking; S=17

# Phase 1: privileged distillation into k=4 lookahead groups of m=2 latents, with the bottleneck
torchrun --standalone --nproc_per_node=2 src/train.py --model $M --run plar-p1-s$S --set seed=$S

# Phase 2: latent memory across moves
torchrun --standalone --nproc_per_node=2 src/train.py --model $M --run plar-p2-s$S --phase 2 \
    --set seed=$S init_from=checkpoints/plar-p1-s$S/final

# Phase 3: GRPO (60 iterations x 32 new puzzles x 8 episodes)
torchrun --standalone --nproc_per_node=4 src/grpo.py --init checkpoints/plar-p2-s$S/final --run plar-p3-s$S --set seed=$S
```

Checkpoints go to `$PLAR_ROOT/checkpoints/<run>/` (`latest/` during training, `final/` at the end; rerunning a command resumes from `latest/`). `PLAR_ROOT` defaults to the repository root. Training logs to Weights & Biases; add `wandb=false` to `--set` to turn it off. We trained on 48 GB GPUs, two per run for phases 1 and 2 and four for phase 3. The global batch size is fixed, so the number of GPUs does not change the results.

### 3. Evaluation

`run.py` plays every puzzle closed-loop until it is solved or the move limit is reached. For trained checkpoints, `--budgets` sets the number of lookahead steps used at test time (default: the trained depth).

```bash
TRAIN="hanoi_train lightsout_train maze_train sliding3_train sliding4_train sokoban_train"
HARDER="hanoi_long lightsout6 maze_big sliding3_long sliding4_long sokoban7 sokoban_long"
MEMORY="mazemem_train mazemem_big cards_train cards_big"

python src/run.py --model checkpoints/plar-p1-s$S/final --envs $TRAIN $HARDER --episodes 100
python src/run.py --model checkpoints/plar-p3-s$S/final --envs $HARDER $MEMORY --episodes 100
python src/run.py --model checkpoints/plar-p2-s$S/final --envs $MEMORY --episodes 100 --reset-memory   # memory wiped

# lookahead steps at test time
python src/run.py --model checkpoints/plar-p1-s$S/final --envs hanoi_long maze_big sliding4_long sokoban_long \
    --budgets 0 1 2 4 8 --episodes 100

# tables
python src/summarize.py results/image
python src/seed_table.py --results results --envs $TRAIN $HARDER \
    --row "PLAR=plar-p1-s17-final,plar-p1-s137-final,plar-p1-s1009-final"
```

Results are written to `results/image/<run>-final/<set>_b<budget>.jsonl`, one line per episode.

### 4. Baselines and ablations

All are trained like phase 1 with one setting changed: `torchrun --standalone --nproc_per_node=2 src/train.py --model $M --run <run> --set <setting>`.

| Method | Setting |
|---|---|
| Action-only fine-tuning | `m=0` |
| Text world model | `reasoning=text` |
| Separate world model + policy | `reasoning=wm_policy`; evaluate with `run.py --model <policy> --wm <text world model>` |
| Visual-feature latents | `wm_target=vision` |
| PLAR without privileged targets | `world_model=false` |
| PLAR without bottleneck | `bottleneck=false` |
| PLAR without lookahead | `k=0 m=10` |
| Coconut | `MODEL=$M TEXT=checkpoints/<text world model>/final RUN=coconut bash scripts/coconut.sh` |

Phase 2 and 3 controls: *no carry* is phase 2 with `carry=false`, and *action-only + RL* is `src/grpo.py --init <action-only checkpoint>`. Other latent arrangements are `k=1 m=5`, `k=4 m=1`, `k=4 m=4` and `k=9 m=1`; the last one needs data with longer futures:

```bash
python src/data_gen.py --envs sokoban_train sliding3_train sliding4_train lightsout_train hanoi_train maze_train \
    --decisions 12500 --k 9 --out data/train_v2_k9
torchrun --standalone --nproc_per_node=2 src/train.py --model $M --run lat-k9m1 --set k=9 m=1 data_dir=data/train_v2_k9
```

### 5. Reasoning-budget study

Untrained models play the three budget-study puzzles (30 levels each) at every thinking budget in `configs/config.yaml`, with budget forcing for local models:

```bash
for MODEL in qwen3-vl-8b-instruct qwen3-vl-8b-thinking qwen3-vl-32b-thinking kimi-vl-a3b-thinking; do
  python src/run.py --model $MODEL --envs sokoban sliding lightsout
done
MOONSHOT_API_KEY=... python src/run.py --model kimi-k3 --envs sokoban sliding lightsout

# untrained base model on the harder sets with 4k and 8k thinking tokens per move
python src/run.py --model qwen3-vl-4b-thinking --envs $HARDER --budgets 4096 8192 --episodes 100
```

### 6. Decoding the latents

`src/qualitative.py` plays a puzzle and decodes every latent group at every move. With `--seed auto` (the default), it searches the test puzzles for an example that the first checkpoint solves and the baselines do not.

```bash
CK=checkpoints
python src/qualitative.py plan   --ckpt $CK/plar-p1-s$S/final --env sokoban_long --baselines $CK/action-only/final $CK/text-wm/final
python src/qualitative.py plan   --ckpt $CK/plar-p1-s$S/final --env sokoban_long --k 6            # beyond the trained depth
python src/qualitative.py memory --ckpt $CK/plar-p2-s$S/final --env mazemem_train                 # memory carried vs. reset
python src/qualitative.py rl     --a $CK/plar-p2-s$S/final --b $CK/plar-p3-s$S/final --env sokoban_long   # before vs. after RL
python src/qualitative.py probe  --ckpt $CK/plar-p1-s$S/final --envs $TRAIN sokoban_long sliding4_long --episodes 20
```

## Citation

If you find PLAR useful, please cite:

```bibtex
@misc{abaskohi2026lookaheadspeakonce,
      title={Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles},
      author={Amirhossein Abaskohi and Yuhang He and Neel Joshi and Peter West and Giuseppe Carenini and Vibhav Vineet},
      year={2026},
      eprint={2612.15943},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.15943},
}
```
