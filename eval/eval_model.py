"""Gold-reward eval of a saved causal LM (e.g. checkpoints/<run>/final) on the frozen eval sets.
Same numerics as the trainer's final eval: fp32 weights, greedy decoding under autocast.

    python -m eval.eval_model --model checkpoints/sft_trace/final --max_new_tokens 512 [--device cuda:1]

Writes eval.json, eval.md and eval_samples.jsonl to --out (default: the model dir's parent).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core.data import load_tokenizer
from core.generation import model_policy
from core.utils import resolve_device, resolve_precision
from eval.evaluate import EVAL_SETS, evaluate, save_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", help="output dir (default: parent of --model)")
    ap.add_argument("--name", help="row name in eval.md (default: name of --out)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max_new_tokens", type=int, default=128, help="128 for moves, 512 for trace")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, help="maps per set (default: all 1000)")
    ap.add_argument("--sets", nargs="+", default=list(EVAL_SETS))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    out = Path(args.out) if args.out else Path(args.model).resolve().parent
    name = args.name or out.name
    device = resolve_device(args.device)
    precision = resolve_precision(args.precision, device)
    print(f"{name}: device {device} | precision {precision.name}")
    tok = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device).eval()
    policy = model_policy(model, tok, args.max_new_tokens, greedy=True, amp_dtype=precision.amp_dtype)
    metrics, records = evaluate(policy, sets=args.sets, limit=args.limit, batch_size=args.batch_size)
    print(save_eval(out, name, metrics, records))


if __name__ == "__main__":
    main()
