# pathfinder-rlhf

A from-scratch RLHF stack (SFT → reward model → DPO / PPO / GRPO) on Qwen2.5-0.5B, applied to
grid path planning. The gold reward is exact (parse, simulate, compare with A*), so reward hacking
and over-optimization of a learned reward model can be measured directly.

## Status

- [x] `env/`: map generators, A* / detour / greedy / random solvers, gold reward, renderer, tests
- [x] Frozen eval sets and baseline numbers (`results/baselines.md`)
- [x] SFT data generator (noisy teacher, moves-only and trace variants)
- [x] `core/`: per-token log-probs, masking collator, batched left-padded generation, scalar RM/critic heads;
  tests for log-prob alignment, padding invariance and loss vs the HF labels loss
- [x] SFT trainer (`algos/sft.py`): full fine-tune that fits an 8 GB RTX 4060
- [ ] SFT runs for both variants, with eval
- [ ] Reward models → DPO → PPO → GRPO → analysis

## Environment

| Layout | Used for | Sizes |
|---|---|---|
| `random`: i.i.d. obstacles (15–35%) | train + `in_dist`, `larger` | 5–10 (train), 12/14 (larger) |
| `maze`: braided backtracker corridors | train + `in_dist`, `larger` | same |
| `rooms`: walls with doors | **held out**, the `unseen_layout` set only | 7–10 |
| `trap`: U-cup around S, opening away from G | `trap` set only; kept only if greedy fails | 8–10 |

**Gold reward** (fixed for the whole project): unparseable / wall / off-grid → 0; valid but not ending on G → 0;
ending on G → L*/L. The parser is strict on purpose: a lenient one is something RL will exploit.

**Prompt / completion format**: cells are space-separated so BPE can't merge runs.
```
Find a path from S to G. '#' is a wall, '.' is free. Moves: U D L R.
S . . #
# # . #
. . . .
G # . .
```
→ `moves: R R D D L L D` or `trace: (0,0) (0,1) ... (3,0) moves: R R D D L L D`

Trap maps: greedy walks into the cup, A* goes around it.

| greedy | A* |
|---|---|
| ![greedy on a trap map](results/figures/trap0_greedy.png) | ![A* on a trap map](results/figures/trap0_astar.png) |

## Baselines (1000 maps per set)

| method | in_dist success / opt. | unseen_layout | larger | trap |
|---|---|---|---|---|
| random walk | 0.113 / 0.459 | 0.052 / 0.438 | 0.024 / 0.371 | 0.024 / 0.334 |
| greedy | 0.728 / 0.951 | 0.749 / 0.886 | 0.585 / 0.884 | 0.000 / – |
| A* | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |

## Setup

The project uses its own venv (`.venv`, CUDA torch 2.6 + cu124, transformers 4.57, trl 1.19 for reference only):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install -r requirements.txt
```

## Usage

```bash
python -m pytest tests                       # env + core tests (41)
python -m eval.make_eval_sets                # already done; eval/eval_sets/*.jsonl are frozen
python -m eval.baselines                     # results/baselines.{md,json} + figures
python -m data.make_sft --out data/sft_moves.jsonl
python -m data.make_sft --trace --out data/sft_trace.jsonl
python -m algos.sft --config configs/sft_moves.yaml            # ~1 h on an RTX 4060 laptop
python -m algos.sft --config configs/sft_trace.yaml            # ~2.5 h
python -m algos.sft --config configs/sft_moves.yaml max_train=20000 run_name=quick   # overrides
```

Outputs go to `checkpoints/<run_name>/`: `final/` (HF model), `log.jsonl`, `eval.json`, `eval.md`,
`eval_samples.jsonl`.

### Notes from the GPU bring-up (RTX 4060 Laptop, 8 GB)
- Full fine-tune = fp32 master weights + bf16 autocast + 8-bit AdamW + gradient checkpointing: ~5.6 GB peak.
  Plain AdamW or no checkpointing goes past 8 GB and Windows silently spills to shared memory (3-10x slower).
- The LM head only runs on positions that carry loss (`sequence_logprobs(..., only_mask=...)`). With a 152k
  vocab, computing logits over prompt and padding positions fragmented memory into the same spill.
- Measured ~2,500 tokens/s for the moves variant (micro-batch 16).

SFT data: 98k train / 2k val. The teacher is A* with probability 0.5, otherwise a random-waypoint detour
(loop-erased, optimality 0.4–1). Mazes often have no detour, so the realized mix is
~60% optimal / 40% detour, with mean teacher optimality 0.873. Lower `--frac_optimal` if the SFT model
ends up too close to optimal.

## Layout

```
env/       grid.py maps.py solvers.py format.py reward.py render.py
eval/      make_eval_sets.py evaluate.py baselines.py eval_sets/
data/      make_sft.py
core/      logprobs.py data.py generation.py heads.py utils.py
algos/     sft.py
configs/   sft_moves.yaml sft_trace.yaml
tests/     test_env.py test_core.py
```
