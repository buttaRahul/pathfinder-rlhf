"""Numerical sanity check for mixed precision (run before long fp16 jobs, e.g. on a T4).

    python -m scripts.check_precision --precision fp16 [--device cuda:0] [--model Qwen/Qwen2.5-0.5B]

Uses the training setup (fp32 master weights, autocast to fp16/bf16) on SFT-format
(prompt, A* completion) pairs from the eval sets, moves and trace variants, and compares
against fp32:
  * every nn.Linear output under autocast is finite, with its peak |activation| reported
    against the fp16 max (65504). The residual stream itself stays fp32 under autocast.
  * logits finite, per-token NLL close to fp32
  * one backward with a GradScaler: grads finite after unscaling, cosine to fp32 grads
  * greedy generations agree with fp32 on most prompts (reported, not a failure)
Prints a JSON summary; exits 1 if a hard check fails.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from core.data import collate_sft, load_tokenizer, loss_mask_from_labels, tokenize_pairs
from core.generation import generate
from core.logprobs import sequence_logprobs
from core.utils import Precision
from env.format import format_completion, format_prompt
from env.solvers import astar
from eval.evaluate import load_set

FP16_MAX = 65504.0


def pairs_for(tok, n: int, trace: bool):
    maps = [m for s in ("in_dist", "larger", "trap") for m in load_set(s, n // 3 + 1)][:n]
    rng = np.random.default_rng(0)
    prompts = [format_prompt(m) for m in maps]
    comps = [format_completion(m, astar(m, rng), trace=trace) for m in maps]
    return prompts, tokenize_pairs(tok, prompts, comps)


class LinearPeaks:
    """Forward hooks recording max |output| of every nn.Linear and whether it was finite."""

    def __init__(self, model):
        self.peak: dict[str, float] = {}
        self.nonfinite: set[str] = set()
        self.handles = [m.register_forward_hook(self._hook(n)) for n, m in model.named_modules()
                        if isinstance(m, torch.nn.Linear)]

    def _hook(self, name):
        @torch.no_grad()
        def f(_m, _inp, out):
            # No boolean indexing: on the LM head output that allocates int64 indices 4x its size.
            peak = out.detach().abs().amax()
            if not torch.isfinite(peak):
                self.nonfinite.add(name)
                peak = out.detach().abs().nan_to_num(0.0, posinf=0.0).amax()
            self.peak[name] = max(self.peak.get(name, 0.0), peak.item())
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def _grads_finite(model) -> bool:
    return all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)


def nll_and_grads(model, batches, device, precision: Precision | None, max_backoffs: int = 24):
    """Mean NLL over target tokens, per-token logprobs, and the (unscaled) grads of the mean NLL.

    fp16: loss scaling as in training. GradScaler starts at 2**16, which usually overflows on
    the first step; in training that step is skipped and the scale halved. Here the pass is
    redone at half the scale until the grads are finite. -> (..., final scale, n_backoffs)."""
    scale = 2.0 ** 16 if precision is not None and precision.name == "fp16" else 1.0
    ctx = precision.autocast if precision else torch.enable_grad
    n_tok = sum(int(loss_mask_from_labels(b["labels"], b["start"]).sum()) for b in batches)
    for backoffs in range(max_backoffs + 1):
        model.zero_grad(set_to_none=True)
        tot, lps = 0.0, []
        for b in batches:
            ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device)
            m = loss_mask_from_labels(b["labels"], b["start"]).to(device)
            with ctx():
                lp = sequence_logprobs(model, ids, mask, start=b["start"], only_mask=m)
            loss = -(lp * m).sum() / n_tok
            (loss * scale).backward()
            tot += loss.item()
            lps.append(lp[m.bool()].detach().float())
        if _grads_finite(model) or scale <= 1.0:
            break
        scale /= 2
    if scale != 1.0:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(scale)
    # on the CPU: a second fp32 copy of 0.5B grads does not fit next to the model on a 16 GB card
    grads = {n: p.grad.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return tot, torch.cat(lps), grads, scale, backoffs


def grad_cosine(g1: dict, g2: dict) -> tuple[float, bool]:
    dot = n1 = n2 = 0.0
    finite = True
    for k in g1:
        a, b = g1[k].float(), g2[k].float()
        finite &= bool(torch.isfinite(b).all())
        dot += (a * b).sum().item()
        n1 += (a * a).sum().item()
        n2 += (b * b).sum().item()
    return dot / max((n1 * n2) ** 0.5, 1e-30), finite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=48, help="sequences per variant")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--no_grad_checkpointing", action="store_true", help="the trainer uses it by default")
    ap.add_argument("--n_generate", type=int, default=32)
    ap.add_argument("--max_nll_rel_diff", type=float, default=0.02)
    ap.add_argument("--min_grad_cos", type=float, default=0.99)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        print("GPU:", torch.cuda.get_device_name(device), "capability", torch.cuda.get_device_capability(device))
    precision = Precision(args.precision, device)  # exactly what was asked for: no fallback here
    tok = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device)
    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    model.train()  # dropout is 0 in Qwen2; train mode matches the trainer

    report, ok = {"model": args.model, "precision": args.precision, "device": str(device)}, True
    for trace in (False, True):
        variant = "trace" if trace else "moves"
        prompts, pairs = pairs_for(tok, args.n, trace)
        batches = [collate_sft(pairs[i: i + args.batch_size], tok.pad_token_id)
                   for i in range(0, len(pairs), args.batch_size)]
        nll32, lp32, g32, _, _ = nll_and_grads(model, batches, device, None)
        peaks = LinearPeaks(model)
        nll16, lp16, g16, scale, backoffs = nll_and_grads(model, batches, device, precision)
        peaks.remove()
        cos, grads_finite = grad_cosine(g32, g16)
        del g32, g16
        top = sorted(peaks.peak.items(), key=lambda kv: -kv[1])[:3]
        r = {
            "nll_fp32": round(nll32, 5), f"nll_{args.precision}": round(nll16, 5),
            "nll_rel_diff": round(abs(nll16 - nll32) / max(abs(nll32), 1e-8), 5),
            "logprob_max_abs_diff": round((lp16 - lp32).abs().max().item(), 5),
            "logprobs_finite": bool(torch.isfinite(lp16).all()),
            "linear_outputs_nonfinite": sorted(peaks.nonfinite),
            "linear_output_peak": round(max(peaks.peak.values()), 1),
            "linear_output_peak_frac_of_fp16_max": round(max(peaks.peak.values()) / FP16_MAX, 4),
            "top_linear_peaks": {k: round(v, 1) for k, v in top},
            "grad_cosine_vs_fp32": round(cos, 5), "grads_finite": grads_finite, "loss_scale": scale, "scale_backoffs": backoffs,
        }
        checks = {
            "logprobs_finite": r["logprobs_finite"],
            "no_nonfinite_linear_outputs": not peaks.nonfinite,
            "nll_close": r["nll_rel_diff"] <= args.max_nll_rel_diff,
            "grads_finite": grads_finite,
            "grad_cosine": cos >= args.min_grad_cos,
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with torch.no_grad():
            gp = prompts[: args.n_generate]
            t32 = generate(model, tok, gp, 128 if not trace else 384, greedy=True).texts
            t16 = generate(model, tok, gp, 128 if not trace else 384, greedy=True,
                           amp_dtype=precision.amp_dtype).texts
        r["greedy_agreement"] = round(float(np.mean([a == b for a, b in zip(t32, t16)])), 3)
        r["checks"] = checks
        ok &= all(checks.values())
        report[variant] = r

    report["ok"] = ok
    print(json.dumps(report, indent=2))
    if device.type == "cuda":
        print(f"peak memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")
    print("PRECISION CHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
