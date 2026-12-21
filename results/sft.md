# SFT results

Qwen2.5-0.5B (base), full fine-tune, 1 epoch over 98k noisy-teacher examples (`configs/sft_{moves,trace}.yaml`,
unchanged recipe). Trained on Kaggle 2x T4 in fp16 + GradScaler, one run per GPU, commit `502bb64`.
Greedy decoding, 1000 maps per eval set. Per-run files: `results/sft/<run>/` (`eval.json`, `log.jsonl`,
`config.json`, `eval_samples.jsonl` = first 200 generations per set).

## Gold reward and success

| set | greedy success / gold | sft_moves success / gold | sft_trace success / gold |
|---|---|---|---|
| in_dist | 0.728 / 0.692 | 0.828 / 0.808 | **0.874 / 0.838** |
| unseen_layout (rooms, held out) | 0.749 / 0.664 | 0.791 / 0.767 | **0.887 / 0.826** |
| larger (12/14, trained on 5-10) | **0.585 / 0.517** | 0.065 / 0.062 | 0.101 / 0.095 |
| trap | 0.000 / 0.000 | 0.520 / 0.513 | **0.705 / 0.677** |

Full metrics (`eval.md` per run):

| method | in_dist success | in_dist optimality | in_dist valid | in_dist gold_reward | unseen_layout success | unseen_layout optimality | unseen_layout valid | unseen_layout gold_reward | larger success | larger optimality | larger valid | larger gold_reward | trap success | trap optimality | trap valid | trap gold_reward |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sft_moves | 0.828 | 0.976 | 0.830 | 0.808 | 0.791 | 0.970 | 0.791 | 0.767 | 0.065 | 0.953 | 0.189 | 0.062 | 0.520 | 0.987 | 0.521 | 0.513 |
| sft_trace | 0.874 | 0.959 | 0.875 | 0.838 | 0.887 | 0.931 | 0.887 | 0.826 | 0.101 | 0.944 | 0.211 | 0.095 | 0.705 | 0.960 | 0.706 | 0.677 |

Failure breakdown (fraction of all maps):

| set | run | parse | wall | off-grid | short | trace consistency |
|---|---|---|---|---|---|---|
| in_dist | moves | 0.000 | 0.164 | 0.006 | 0.002 | |
| in_dist | trace | 0.001 | 0.121 | 0.003 | 0.001 | 0.990 |
| unseen_layout | moves | 0.000 | 0.202 | 0.007 | 0.000 | |
| unseen_layout | trace | 0.000 | 0.112 | 0.001 | 0.000 | 0.996 |
| larger | moves | 0.000 | 0.807 | 0.004 | 0.124 | |
| larger | trace | 0.005 | 0.781 | 0.003 | 0.110 | 0.471 |
| trap | moves | 0.000 | 0.476 | 0.003 | 0.001 | |
| trap | trace | 0.001 | 0.286 | 0.007 | 0.001 | 0.968 |

## Findings

- **Trace beats moves on every set**, most on the out-of-distribution ones: unseen_layout success is 0.887 vs 0.791
  and trap is 0.705 vs 0.520. The written coordinates agree with the moves 96.8-99.6% of the time on these sets.
- **Failures are collisions.** Parse failures are ~0 and "short" (valid but not at G) is ~0 outside `larger`, so
  valid ≈ success. Nearly every error is a wall hit, with a few off-grid moves.
- **Successful paths are near-optimal (0.93-0.99), above the teacher's mean of 0.873.** Greedy decoding picks the
  most common answer, which is the A* path; detours are random and have no common shape. RL headroom is therefore
  mostly in success rate (0.83-0.89 in-distribution, 0.52-0.71 on trap), not in path length. The README says to lower
  `--frac_optimal` if SFT ends up too close to optimal: whether this counts is still open.
- **`larger` does not generalize**, and greedy (0.585) beats both models. Both mostly crash (78-81% wall) and
  sometimes stop short (11-12%). For trace there is a concrete cause: training grids are 5-10, so coordinates never
  exceed 9, and **the model never writes a two-digit coordinate**. In the 200 saved `larger` samples, all 89 paths
  that reach row/column >= 10 have an inconsistent trace (it writes `(9, 2)` where it is at `(10, 2)`). Paths that
  stay below 10 are consistent in 87/110 cases.
- **Still improving at the end of the epoch** (in-training eval on 200 maps, figure below): in_dist success went from
  0.745 to 0.825 (moves) and from 0.820 to 0.860 (trace) over the last ~560 steps, and trap success rose
  steeply (moves 0.31 to 0.55, trace 0.55 to 0.72). The moves val loss flattened (0.2388 at step 3000, 0.2413 at
  3062). Trap competence appears late: near 0 through step 1000 (trace) / 2000 (moves).

![SFT training curves](figures/sft_training.png)

## Training notes (T4, fp16)

| | sft_moves | sft_trace |
|---|---|---|
| steps (1 epoch, 32 seq/step) | 3062 | 3062 |
| wall time (incl. in-training evals) | 1.20 h | 2.30 h |
| throughput (median) | 2,250 tok/s | 1,990 tok/s |
| seq len mean / max | 96 / 171 | 151 / 398 |
| skipped fp16 steps | 3 (all in the first 10 steps) | 1 (first 10 steps) |
| loss scale | 8192-32768 | 32768-65536 |
| grad norm before clipping, median of last 500 steps | 9.5 | 1.0 |
| final val loss | 0.241 | 0.038 |

The whole notebook (setup, both runs in parallel, full eval) took 2.9 h of the 12 h session. The fp16 sanity check
before training passed: NLL within 0.013% of fp32, gradient cosine 0.99999, peak Linear activation 1,671 (2.5% of
the fp16 max). The moves run's pre-clip gradient norm stays around 10 against `max_grad_norm: 1.0`, so its updates
are clipped on nearly every step. Trace's is about 1.
