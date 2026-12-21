# Running on Kaggle (T4 x2)

Two notebooks, run in this order: `run_sft.ipynb` (SFT) and `sample_prefs.ipynb` (preference data). The settings
are the same for both: Accelerator **GPU T4 x2**, Internet **on**, *Save & Run All (Commit)*.

## SFT: `run_sft.ipynb`

`run_sft.ipynb` trains both SFT variants of Qwen2.5-0.5B at the same time, one per GPU, then evaluates them
and copies the results to the notebook output. It runs headless with *Save & Run All (Commit)*.

### Setup

1. Kaggle → *Create* → *Notebook* → *File* → *Import notebook* → upload `kaggle/run_sft.ipynb`.
2. *Settings*: Accelerator **GPU T4 x2**, Internet **on**.
3. Optional: *Add-ons* → *Secrets* → add `WANDB_API_KEY` and attach it to the notebook. Without it, wandb
   stays off and metrics go only to `log.jsonl`.
4. Optional: set `SMOKE_TEST = True` in the parameters cell and commit once. That trains on 2k examples and
   evaluates 100 maps per set, which checks the whole pipeline in about 20 minutes.
5. *Save Version* → *Save & Run All (Commit)*.

### What the notebook does

| step | detail |
|---|---|
| clone | `git clone --depth 1` into `/kaggle/temp` (not saved), so checkpoints do not count against the 20 GB output limit |
| install | `pip install -r requirements.txt` with the preinstalled torch pinned by a constraints file (no torch reinstall; a real conflict fails loudly). If `trl` (reference only) is what conflicts, it retries without it |
| checks | `nvidia-smi`, per-GPU capability / native bf16, `pytest tests`, then `scripts/check_precision.py --precision fp16`. If fp16 gives non-finite activations, or NLL or gradients that disagree with fp32, the notebook stops before training |
| data | `data/make_sft.py` for both variants (same seed and recipe as in the main README) |
| train | `sft_moves` on `cuda:0` and `sft_trace` on `cuda:1`: two background processes, not DDP, each logging to a file whose new lines are echoed into the notebook. `precision=fp16`, `resume_from=latest`, `final_eval=false`, and `time_limit_hours` set to the session time left minus `EVAL_RESERVE_HOURS` |
| eval | `eval/eval_model.py` on each finished run, on all four eval sets (1000 maps each), both GPUs in parallel |
| copy | `/kaggle/working/<run>/`: `final/`, `eval.{json,md}`, `eval_samples.jsonl`, `log.jsonl`, `status.json`, `config.json`, and the train and eval logs. For an unfinished run it also copies the **latest** checkpoint, and no intermediate ones |

Measured (first full run): moves ~2,250 tok/s, 1.2 h. Trace ~1,990 tok/s, 2.3 h. The whole notebook, full eval
included, takes 2.9 h of the 12 h session, so both runs finish in one session. The 4060 laptop did ~2,500 tok/s
in bf16.

### Precision on a T4

The T4 is Turing (sm_75) and has no bf16. The configs default to `precision: bf16`, which is right for the
4060. The notebook passes `precision=fp16`. Even without that, a bf16 request on a T4 falls back to fp16 with a warning.
In fp16 the trainer keeps fp32 master weights, autocasts to float16, and uses a `GradScaler`. Grads are unscaled
before clipping, and steps with inf/NaN grads are skipped. `loss_scale` and `skipped_steps` are logged.
A few skipped steps early on are normal while the scale calibrates. A steadily falling scale is not.

`torch.cuda.is_bf16_supported()` returns **True** on a T4 by default, because it counts emulated bf16.
The fallback checks with `including_emulation=False`.

### If a session ends before training finishes

Sessions are capped at 12 h. Each run saves a checkpoint every `save_every` steps. When its time limit is
reached it saves one more checkpoint, writes `status.json` = `stopped`, and exits cleanly, which leaves time for the
copy step. To continue:

1. Open the notebook → *Add Input* → *Your Work* / *Notebook Output Files* → pick the version that stopped.
2. Set `RESUME_FROM = "/kaggle/input/<that-output>"` in the parameters cell (the folder that holds `sft_moves/` and
   `sft_trace/`).
3. Commit again. Finished runs are carried over as they are. Unfinished ones resume from their checkpoint: weights,
   8-bit AdamW state, LR schedule, loss scale, RNG and data position. The SFT data is regenerated
   deterministically, and the trainer refuses to resume if its token-level fingerprint differs.

### Disk

A full-fine-tune checkpoint is about 3 GB (2 GB fp32 weights + about 1 GB 8-bit Adam state), and `final/`
is about 2 GB (fp32). The worst-case output, with both runs unfinished, is about 6 GB, well under the 20 GB limit.
The copy step checks the total.

### Running by hand (e.g. in a Kaggle terminal)

```bash
python -m scripts.check_precision --precision fp16 --device cuda:0
python -m algos.sft --config configs/sft_moves.yaml --device cuda:0 precision=fp16 &
python -m algos.sft --config configs/sft_trace.yaml --device cuda:1 precision=fp16 &
wait
python -m eval.eval_model --model checkpoints/sft_trace/final --max_new_tokens 512 --device cuda:1 --precision fp16
```

## Preference data: `sample_prefs.ipynb`

Samples K=8 completions per map from `sft_moves` on 20k fresh maps (10k per GPU) at temperature 1. It scores
each sample with the gold reward and builds preference pairs.

1. Create a notebook and import `kaggle/sample_prefs.ipynb`. Set **GPU T4 x2** and Internet **on**.
2. *Add Input* → *Your Work* → the **run_sft** version with the finished `sft_moves/final`. The notebook finds
   `**/sft_moves/final` under `/kaggle/input` by itself.
3. Optional: `SMOKE_TEST = True` for a 200-map run first.
4. *Save & Run All (Commit)*.

Steps: clone + install → a **sanity eval** (greedy on 200 in_dist maps, which must reach > 0.7 success against the
SFT eval's 0.828, to catch a wrong input or a broken load) → regenerate the SFT data only to exclude its maps →
sample on both GPUs (`data/sample_rollouts.py`, one shard each) → build pairs on the CPU (`data/make_prefs.py`)
→ copy to `/kaggle/working/prefs_sft_moves/`:

| file | content |
|---|---|
| `rollouts/rollouts.shard{0,1}.jsonl` | one line per map: prompt, map, K samples with gold reward / failure type |
| `prefs.train.jsonl`, `prefs.val.jsonl` | pairs (prompt, chosen, rejected, both rewards), split by map |
| `prefs.stats.json` | sample success/fail rates, share of maps with reward spread, pair kinds, label accuracy |
| `status.json`, `logs/` | completeness and sampler logs |

The sampler stops between batches before the session ends. Attach the output, set `RESUME_FROM`, and commit
again; resuming gives exactly the samples an uninterrupted run would. The output is tens of MB.
