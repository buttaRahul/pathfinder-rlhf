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
- [x] SFT trainer (`algos/sft.py`): full fine-tune that fits in 8 GB; bf16 or fp16 + GradScaler; periodic
  checkpoints with exact resume
- [x] Kaggle notebook (`kaggle/`): both SFT variants in parallel on T4 x2, eval, outputs
- [x] SFT runs for both variants, with eval (`results/sft.md`)
- [x] Preference data pipeline: K samples per fresh map from the SFT policy, gold-scored, paired
  (`data/sample_rollouts.py`, `data/make_prefs.py`, `kaggle/sample_prefs.ipynb`)
- [ ] Preference data run (sft_moves, 20k maps x 8 samples)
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

## SFT results (1000 maps per set)

Success / gold reward, greedy decoding. Details, failure breakdown and training curves are in [`results/sft.md`](results/sft.md).

| method | in_dist | unseen_layout | larger | trap |
|---|---|---|---|---|
| greedy | 0.728 / 0.692 | 0.749 / 0.664 | 0.585 / 0.517 | 0.000 / 0.000 |
| sft_moves | 0.828 / 0.808 | 0.791 / 0.767 | 0.065 / 0.062 | 0.520 / 0.513 |
| sft_trace | 0.874 / 0.838 | 0.887 / 0.826 | 0.101 / 0.095 | 0.705 / 0.677 |

- Trace beats moves everywhere, by the most on held-out rooms and trap maps.
- Errors are collisions: parse failures ~0, valid ≈ success. Successful paths are near-optimal (0.93-0.99),
  so the RL headroom is in success rate rather than path length.
- `larger` (12/14, trained on 5-10) fails. The trace model never writes a two-digit coordinate, because
  training grids never have one.

## Setup

The project uses its own venv (`.venv`, CUDA torch 2.6 + cu124, transformers 4.57, trl 1.19 for reference only):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install -r requirements.txt
```

## Usage

```bash
python -m pytest tests                       # env, core, trainer and preference-data tests (61)
python -m eval.make_eval_sets                # already done; eval/eval_sets/*.jsonl are frozen
python -m eval.baselines                     # results/baselines.{md,json} + figures
python -m data.make_sft --out data/sft_moves.jsonl
python -m data.make_sft --trace --out data/sft_trace.jsonl
python -m algos.sft --config configs/sft_moves.yaml            # ~1 h on an RTX 4060 laptop
python -m algos.sft --config configs/sft_trace.yaml            # ~2.5 h
python -m algos.sft --config configs/sft_moves.yaml max_train=20000 run_name=quick   # overrides
python -m algos.sft --config configs/sft_trace.yaml --device cuda:1 precision=fp16   # 2nd GPU, fp16
python -m algos.sft --config configs/sft_moves.yaml resume_from=latest               # continue a stopped run
python -m scripts.check_precision --precision fp16 --device cuda:0   # fp16 vs fp32 sanity check
python -m eval.eval_model --model checkpoints/sft_moves/final         # re-run the gold eval on a saved model
python -m data.sample_rollouts --model checkpoints/sft_moves/final --out data/rollouts.jsonl \
    --exclude data/sft_moves.train.jsonl data/sft_moves.val.jsonl      # K=8 gold-scored samples per fresh map
python -m data.make_prefs --rollouts data/rollouts.jsonl --out data/prefs.jsonl   # pairs + stats
```

Preference data: maps come from the SFT distribution with their own seed (1), and eval-set and SFT maps are excluded.
Pairs are drawn per map from unique, EOS-terminated samples with different gold rewards. Labels come from the
gold reward (`--label gold`, noise-free) or a simulated Bradley-Terry annotator (`--label bt`). Splits are by map.

Outputs go to `checkpoints/<run_name>/`: `final/` (HF model), `log.jsonl`, `eval.json`, `eval.md`,
`eval_samples.jsonl`, `status.json`, and `checkpoints/step_N/` + `checkpoints/latest` (every `save_every`
steps; weights, optimizer, scheduler, loss scale, RNG and data position). `time_limit_hours=H` saves a
checkpoint and exits cleanly after H hours; `resume_from=latest` continues bit-for-bit.

## Running on Kaggle

Training runs on Kaggle notebooks (2x T4 16 GB, 12 h sessions): `kaggle/run_sft.ipynb` installs the
dependencies, checks fp16, generates the SFT data, trains `sft_moves` on `cuda:0` and `sft_trace` on
`cuda:1` in parallel, evaluates both and copies the results to `/kaggle/working`. If a session ends first,
the latest checkpoint is copied too, and the next version resumes from it. Steps, resuming and the disk
budget are in [`kaggle/README.md`](kaggle/README.md).

## Hardware notes

Same recipe everywhere: fp32 master weights, autocast for compute, 8-bit AdamW, gradient checkpointing.
Only the autocast dtype depends on the GPU (`precision`, CLI-overridable, default `bf16`):

| GPU | arch | memory | precision |
|---|---|---|---|
| RTX 4060 Laptop | Ada, sm_89 | 8 GB | bf16 autocast |
| Tesla T4 (Kaggle) | Turing, sm_75 | 16 GB per card | fp16 autocast + GradScaler (no native bf16) |

- bf16 requested on a GPU without native bf16 falls back to fp16 with a warning. The check uses
  `torch.cuda.is_bf16_supported(including_emulation=False)`: the default counts emulated bf16 and says yes on a T4.
- fp16: grads are unscaled before clipping (so `max_grad_norm` means the same thing), steps with inf/NaN
  grads are skipped together with the LR schedule, and `loss_scale` / `skipped_steps` are logged.
  `scripts/check_precision.py` compares fp16 against fp32 on eval-format data before long runs (finite
  activations and their headroom to the fp16 max, NLL, gradient cosine, greedy agreement).
- Under autocast with fp32 weights the residual stream stays fp32; only matmul outputs are half precision.
  (The LoRA path loads the frozen base in the half dtype, so it is not covered by that.)
- Eval generation runs under the same autocast dtype as training.
- Effective batch is 32 sequences per optimizer step in both configs. On 16 GB cards `micro_batch_size` can go up
  with `grad_accum` going down to match, which leaves the results comparable.

Measured on the RTX 4060 Laptop (8 GB, Windows):
- ~5.6 GB peak for the full fine-tune. Plain AdamW or no checkpointing goes past 8 GB and Windows silently
  spills to shared memory (3-10x slower).
- The LM head only runs on positions that carry loss (`sequence_logprobs(..., only_mask=...)`). With a 152k
  vocab, computing logits over prompt and padding positions fragmented memory into the same spill.
- ~2,500 tokens/s for the moves variant (micro-batch 16).

Measured on Kaggle T4 (fp16, one run per GPU): ~2,250 tok/s moves, ~1,990 tok/s trace. A full epoch takes 1.2 h
(moves) and 2.3 h (trace), and the whole notebook 2.9 h. The loss scale settled at 2^13-2^16 with 1-3 skipped steps,
all in the first 10 steps.

SFT data: 98k train / 2k val. The teacher is A* with probability 0.5, otherwise a random-waypoint detour
(loop-erased, optimality 0.4–1). Mazes often have no detour, so the realized mix is
~60% optimal / 40% detour, with mean teacher optimality 0.873. Lower `--frac_optimal` if the SFT model
ends up too close to optimal.

## Layout

```
env/       grid.py maps.py solvers.py format.py reward.py render.py
eval/      make_eval_sets.py evaluate.py eval_model.py baselines.py eval_sets/
data/      make_sft.py sample_rollouts.py make_prefs.py
core/      logprobs.py data.py generation.py heads.py checkpoint.py utils.py
algos/     sft.py
configs/   sft_moves.yaml sft_trace.yaml
scripts/   check_precision.py
kaggle/    run_sft.ipynb sample_prefs.ipynb README.md
tests/     test_env.py test_core.py test_training.py test_prefs.py
```
