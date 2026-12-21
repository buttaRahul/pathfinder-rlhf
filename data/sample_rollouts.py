"""Sample K completions per map from a policy and score them with the gold reward.
The raw material for preference pairs (data/make_prefs.py), reward-model eval and best-of-n.

    python -m data.sample_rollouts --model checkpoints/sft_moves/final --out data/rollouts.jsonl \\
        [--n_maps 20000 --k 8 --temperature 1.0] [--shard 0 --num_shards 2 --device cuda:0]

Maps are *fresh*: same generator and size range as the SFT data (train kinds, 5-10), but from
their own seed, skipping every eval-set map and every map in --exclude (the SFT data), so
reward-model and RL prompts never overlap what SFT trained on. Map i goes to shard
i % num_shards, so two GPUs can each take half, and the output is one jsonl per shard.

One line per map: {"id", "map", "prompt", "samples": [{"text", "ended", "reward", "fail",
"length", "trace_ok"}]}. Lines are appended per batch and flushed. Rerunning the same command
skips maps already written, and each batch has its own seed (seed, shard, batch index), so a
resumed run writes exactly the samples an uninterrupted one would have.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from env.format import format_prompt
from env.grid import GridMap
from env.maps import TRAIN_KINDS, sample_map
from env.reward import score, summarize
from eval.evaluate import eval_keys


def fresh_maps(n: int, seed: int, exclude: set[str], min_size: int = 5, max_size: int = 10) -> list[GridMap]:
    """n distinct maps from the SFT training distribution, none of them in `exclude`."""
    rng = np.random.default_rng(seed)
    seen, out = set(exclude), []
    while len(out) < n:
        kind = TRAIN_KINDS[int(rng.integers(len(TRAIN_KINDS)))]
        m = sample_map(rng, kind, int(rng.integers(min_size, max_size + 1)))
        if m.key() not in seen:
            seen.add(m.key())
            out.append(m)
    return out


def map_keys_from_jsonl(paths: list[str]) -> set[str]:
    keys = set()
    for p in paths:
        with open(p) as f:
            for line in f:
                keys.add(GridMap.from_dict(json.loads(line)["map"]).key())
    return keys


def batch_seed(seed: int, shard: int, batch: int) -> int:
    return (seed * 1_000_003 + shard) * 1_000_003 + batch


def prepare_resume(path: Path, batches: list[list[int]]) -> set[int]:
    """Keep only lines of batches that were written completely (a killed run can leave a
    torn line or a partial batch); rewrite the file if needed. -> ids already done."""
    if not path.exists():
        return set()
    rows = {}
    with open(path) as f:
        for line in f:
            try:
                rows[json.loads(line)["id"]] = line if line.endswith("\n") else line + "\n"
            except json.JSONDecodeError:
                break
    complete = [b for b in batches if all(i in rows for i in b)]
    keep = [i for b in complete for i in b]
    if len(keep) != len(rows):
        path.write_text("".join(rows[i] for i in keep))
    return set(keep)


def sample_batch(model, tok, maps: list[GridMap], k: int, temperature: float, top_p: float,
                 max_new_tokens: int, amp_dtype) -> list[list[dict]]:
    from core.generation import generate

    prompts = [format_prompt(m) for m in maps for _ in range(k)]
    ro = generate(model, tok, prompts, max_new_tokens, temperature=temperature, top_p=top_p, amp_dtype=amp_dtype)
    out = []
    for i, m in enumerate(maps):
        samples = []
        for j in range(i * k, (i + 1) * k):
            o = score(m, ro.texts[j])
            samples.append({"text": ro.texts[j], "ended": bool(ro.ended[j]), "reward": o.reward, "fail": o.fail,
                             "length": o.length, "trace_ok": o.trace_ok})
        out.append(samples)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="jsonl; with --num_shards > 1, .shard<i> is inserted")
    ap.add_argument("--n_maps", type=int, default=20000)
    ap.add_argument("--k", type=int, default=8, help="samples per map")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--batch_maps", type=int, default=32, help="maps per generate call (x k sequences)")
    ap.add_argument("--seed", type=int, default=1, help="map seed; the SFT data uses 0")
    ap.add_argument("--exclude", nargs="*", default=[], help="jsonl files whose maps are skipped (SFT data)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--time_limit_minutes", type=float, help="stop cleanly between batches after this long")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    from core.data import load_tokenizer
    from core.utils import resolve_device, resolve_precision

    out = Path(args.out)
    if args.num_shards > 1:
        out = out.with_name(out.name.replace(".jsonl", f".shard{args.shard}.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)

    exclude = eval_keys() | map_keys_from_jsonl(args.exclude)
    maps = fresh_maps(args.n_maps, args.seed, exclude)
    mine = [(i, m) for i, m in enumerate(maps) if i % args.num_shards == args.shard]
    batches = [mine[b: b + args.batch_maps] for b in range(0, len(mine), args.batch_maps)]
    done = prepare_resume(out, [[i for i, _ in batch] for batch in batches])
    todo = [(i, m) for i, m in mine if i not in done]
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} maps, {len(mine) - len(todo)} already done "
          f"(excluded {len(exclude)} eval/SFT maps)", flush=True)

    device = resolve_device(args.device)
    precision = resolve_precision(args.precision, device)
    tok = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device).eval()
    print(f"device {device} | precision {precision.name} | k={args.k} T={args.temperature}", flush=True)

    t0, n_done, outcomes = time.time(), 0, []
    with open(out, "a") as f:
        for bi, batch in enumerate(batches):
            if batch[0][0] in done:
                continue
            if args.time_limit_minutes is not None and time.time() - t0 > args.time_limit_minutes * 60:
                print(f"time limit: stopping with {len(todo) - n_done} maps left; rerun to resume", flush=True)
                break
            torch.manual_seed(batch_seed(args.seed, args.shard, bi))
            res = sample_batch(model, tok, [m for _, m in batch], args.k, args.temperature, args.top_p,
                               args.max_new_tokens, precision.amp_dtype)
            f.write("".join(json.dumps({"id": i, "map": m.to_dict(), "prompt": format_prompt(m), "samples": smp}) + "\n"
                            for (i, m), smp in zip(batch, res)))
            f.flush()
            outcomes += [x for smp in res for x in smp]
            n_done += len(batch)
            if n_done == len(batch) or bi % 20 == 0 or n_done == len(todo):
                rate = n_done / (time.time() - t0)
                mean_r = np.mean([s["reward"] for s in outcomes])
                succ = np.mean([s["fail"] == "" for s in outcomes])
                print(f"{n_done}/{len(todo)} maps | {rate:.1f} maps/s | sample success {succ:.3f} "
                      f"gold {mean_r:.3f} | ETA {(len(todo) - n_done) / max(rate, 1e-9) / 60:.1f} min", flush=True)
    print(f"{'done' if n_done == len(todo) else 'stopped'}: {out} ({n_done} new maps in {(time.time() - t0) / 60:.1f} min)")


def rollout_stats(paths: list[str]) -> dict:
    """Summary over rollout files: per-sample metrics plus how many maps have reward variance."""
    from env.reward import Outcome

    outs, n_maps, n_spread, n_ended = [], 0, 0, 0
    for p in paths:
        with open(p) as f:
            for line in f:
                row = json.loads(line)
                n_maps += 1
                rs = [s["reward"] for s in row["samples"]]
                n_spread += max(rs) > min(rs)
                for s in row["samples"]:
                    n_ended += s["ended"]
                    outs.append(Outcome(s["fail"] != "parse", s["fail"] in ("", "short"), s["fail"] == "",
                                        s["length"], 0, s["reward"], s["fail"], s.get("trace_ok")))
    st = summarize(outs)
    st.update(n_maps=n_maps, maps_with_reward_spread=n_spread / max(n_maps, 1), ended_rate=n_ended / max(len(outs), 1))
    return st


if __name__ == "__main__":
    main()
