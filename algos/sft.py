"""Supervised fine-tuning on (prompt, completion) pairs, loss on completion + EOS only.

    python -m algos.sft --config configs/sft_moves.yaml [key=value ...]

Precision: fp32 master weights + bf16 autocast (pure bf16 weights silently drop
updates at lr ~1e-5). Full fine-tune of 0.5B with 8-bit AdamW is ~5 GB + activations.
Grad accumulation is normalized by the total number of target tokens in the whole
optimizer step, not averaged per micro-batch (the classic accumulation bug).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from core.data import collate_sft, load_jsonl, load_tokenizer, loss_mask_from_labels, tokenize_pairs
from core.generation import model_policy
from core.logprobs import sequence_logprobs
from core.utils import Logger, cosine_schedule, device_and_dtype, load_config, make_optimizer, set_seed
from eval.evaluate import EVAL_SETS, evaluate, markdown_table


def build_model(cfg, device, dtype):
    from transformers import AutoModelForCausalLM

    lora_r = (cfg.get("lora") or {}).get("r", 0)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, torch_dtype=dtype if lora_r else torch.float32, attn_implementation="sdpa"
    ).to(device)
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    if lora_r:
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        lc = cfg.lora
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc.get("alpha", 2 * lc["r"]), lora_dropout=lc.get("dropout", 0.05),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))
        for p in model.parameters():  # adapters in fp32
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()
    return model


def nll_sum(model, batch, device, autocast):
    ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
    m = loss_mask_from_labels(batch["labels"], batch["start"]).to(device)
    with autocast():
        lp = sequence_logprobs(model, ids, mask, start=batch["start"], only_mask=m)
    return -(lp * m).sum(), m.sum()


@torch.no_grad()
def val_loss(model, pairs, pad_id, device, autocast, bs):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(pairs), bs):
        s, k = nll_sum(model, collate_sft(pairs[i: i + bs], pad_id), device, autocast)
        tot, n = tot + s.item(), n + k.item()
    model.train()
    return tot / max(n, 1)


def gold_eval(model, tok, cfg, autocast, sets, limit):
    pol = model_policy(model, tok, cfg.max_new_tokens, greedy=True)

    def policy(maps):
        with autocast():
            return pol(maps)

    return evaluate(policy, sets=sets, limit=limit, batch_size=cfg.get("eval_batch_size", 64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.seed)
    device, dtype = device_and_dtype()
    autocast = (lambda: torch.autocast(device.type, dtype=dtype)) if device.type == "cuda" else contextlib.nullcontext
    run_dir = Path(cfg.out_dir) / cfg.run_name
    log = Logger(str(run_dir), dict(cfg), use_wandb=cfg.wandb)

    tok = load_tokenizer(cfg.model)
    model = build_model(cfg, device, dtype)
    model.train()

    def load(path, limit):
        rows = load_jsonl(path, limit)
        pairs = tokenize_pairs(tok, [r["prompt"] for r in rows], [r["completion"] for r in rows])
        return [p for p in pairs if len(p[0]) + len(p[1]) <= cfg.max_len]

    train, val = load(cfg.train_file, cfg.get("max_train")), load(cfg.val_file, cfg.get("max_val"))
    lens = [len(p) + len(c) for p, c in train]
    print(f"train {len(train)} val {len(val)} | seq len mean {np.mean(lens):.0f} max {max(lens)}")

    mb, accum = cfg.micro_batch_size, cfg.grad_accum
    per_step = mb * accum
    steps_per_epoch = len(train) // per_step
    total = int(cfg.epochs * steps_per_epoch)
    opt = make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, cfg.eight_bit_adam)
    sched = cosine_schedule(opt, cfg.warmup_steps, total)
    rng = np.random.default_rng(cfg.seed)

    step, t0, ntok_window = 0, time.time(), 0
    order: list[int] = []
    while step < total:
        if len(order) < per_step:
            order += rng.permutation(len(train)).tolist()
        chunk = [train[i] for i in order[:per_step]]
        order = order[per_step:]
        n_target = sum(len(c) for _, c in chunk)
        loss_acc = 0.0
        for j in range(0, per_step, mb):
            s, _ = nll_sum(model, collate_sft(chunk[j: j + mb], tok.pad_token_id), device, autocast)
            (s / n_target).backward()
            loss_acc += s.item() / n_target
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        ntok_window += sum(len(p) + len(c) for p, c in chunk)

        if step % cfg.log_every == 0 or step == 1:
            dt = time.time() - t0
            log.log({"loss": loss_acc, "lr": sched.get_last_lr()[0], "grad_norm": gnorm,
                     "tok_per_s": ntok_window / dt, "epoch": step / steps_per_epoch}, step)
            t0, ntok_window = time.time(), 0
        if step % cfg.eval_every == 0 or step == total:
            metrics, _ = gold_eval(model, tok, cfg, autocast, cfg.eval_sets_during, cfg.eval_limit)
            flat = {f"{s}/{k}": v for s, d in metrics.items() for k, v in d.items()
                    if k in ("success_rate", "optimality", "valid_rate", "parse_rate", "gold_reward")}
            vl = val_loss(model, val, tok.pad_token_id, device, autocast, mb * 2)
            log.log({"val_loss": vl, "val_ppl": math.exp(min(20.0, vl)), **flat}, step)

    final = run_dir / "final"
    to_save = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    to_save.save_pretrained(final, safe_serialization=True)
    tok.save_pretrained(final)
    print("saved", final)

    metrics, records = gold_eval(model, tok, cfg, autocast, EVAL_SETS, cfg.get("final_eval_limit"))
    (run_dir / "eval.json").write_text(json.dumps(metrics, indent=2))
    with open(run_dir / "eval_samples.jsonl", "w") as f:
        for s, recs in records.items():
            for m, text, o in recs[:200]:
                f.write(json.dumps({"set": s, "map": m.to_dict(), "text": text, **o.to_dict()}) + "\n")
    table = markdown_table({cfg.run_name: metrics})
    (run_dir / "eval.md").write_text(table + "\n")
    print(table)
    log.close()


if __name__ == "__main__":
    main()
