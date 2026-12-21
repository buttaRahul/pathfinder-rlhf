"""Supervised fine-tuning on (prompt, completion) pairs, loss on completion + EOS only.

    python -m algos.sft --config configs/sft_moves.yaml [--device cuda:1] [key=value ...]

Precision (`precision: bf16 | fp16 | fp32`): fp32 master weights + autocast to bf16 or
fp16 (pure half-precision weights silently drop updates at lr ~1e-5). fp16 (T4 and other
pre-Ampere GPUs) adds a GradScaler: grads are unscaled before clipping and steps with
inf/NaN grads are skipped, LR schedule included. bf16 requested on a GPU without native
bf16 falls back to fp16. Full fine-tune of 0.5B with 8-bit AdamW is ~5 GB + activations.
Grad accumulation is normalized by the total number of target tokens in the whole
optimizer step, not averaged per micro-batch (the classic accumulation bug).

Checkpoints (core/checkpoint.py) every `save_every` steps: trainable weights, optimizer,
scheduler, GradScaler, RNG states and the data position. `resume_from=latest` (or a path)
continues bit-for-bit where the checkpoint left off. `time_limit_hours` saves and exits
cleanly before a hard session limit (Kaggle: 12 h); the run then has no final/ and
status.json says "stopped".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from core.checkpoint import find_checkpoint, load_checkpoint, save_checkpoint, truncate_log
from core.data import collate_sft, load_jsonl, load_tokenizer, loss_mask_from_labels, tokenize_pairs
from core.generation import model_policy
from core.logprobs import sequence_logprobs
from core.utils import (Logger, Precision, cosine_schedule, load_config, make_optimizer,
                        resolve_device, resolve_precision, set_seed)
from eval.evaluate import EVAL_SETS, evaluate, markdown_table


def build_model(cfg, device, precision: Precision):
    from transformers import AutoModelForCausalLM

    lora_r = (cfg.get("lora") or {}).get("r", 0)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, torch_dtype=precision.dtype if lora_r else torch.float32, attn_implementation="sdpa"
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


def gold_eval(model, tok, cfg, precision: Precision, sets, limit):
    policy = model_policy(model, tok, cfg.max_new_tokens, greedy=True, amp_dtype=precision.amp_dtype)
    return evaluate(policy, sets=sets, limit=limit, batch_size=cfg.get("eval_batch_size", 64))


def optimizer_step(model, opt, sched, scaler, max_norm: float) -> tuple[float, bool]:
    """Clip + step + schedule + zero_grad. -> (grad_norm before clipping, skipped).

    With a GradScaler (fp16) the grads are unscaled before clipping, so max_norm means the
    same as in bf16. GradScaler.step skips the update when any grad is inf/NaN and then
    halves the scale; a skipped step also leaves the LR schedule where it was."""
    params = [p for p in model.parameters() if p.requires_grad]
    if scaler is None:
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        return gnorm, False
    scaler.unscale_(opt)
    gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm).item()
    scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    skipped = scaler.get_scale() < scale
    if not skipped:
        sched.step()
    opt.zero_grad(set_to_none=True)
    return gnorm, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", help="e.g. cuda:1 or cpu; overrides the config's `device` (default auto)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.device:
        cfg.device = args.device
    train(cfg)


def data_fingerprint(pairs) -> str:
    h = hashlib.sha1()
    for p, c in pairs:
        h.update(np.asarray(p + c + [-1], dtype=np.int64).tobytes())
    return h.hexdigest()


def train(cfg) -> str:
    """-> "done" (final/ + eval written) or "stopped" (time limit / stop_at_step; checkpoint saved)."""
    t_start = time.time()
    device = resolve_device(cfg.get("device", "auto"))
    set_seed(cfg.seed)
    precision = resolve_precision(cfg.get("precision", "bf16"), device)
    autocast = precision.autocast
    print(f"device {device} | precision {precision.name} (requested {cfg.get('precision', 'bf16')})")
    run_dir = Path(cfg.out_dir) / cfg.run_name
    ckpt = find_checkpoint(cfg.get("resume_from"), run_dir)

    tok = load_tokenizer(cfg.model)
    model = build_model(cfg, device, precision)
    model.train()

    def load(path, limit):
        rows = load_jsonl(path, limit)
        pairs = tokenize_pairs(tok, [r["prompt"] for r in rows], [r["completion"] for r in rows])
        return [p for p in pairs if len(p[0]) + len(p[1]) <= cfg.max_len]

    train, val = load(cfg.train_file, cfg.get("max_train")), load(cfg.val_file, cfg.get("max_val"))
    lens = [len(p) + len(c) for p, c in train]
    print(f"train {len(train)} val {len(val)} | seq len mean {np.mean(lens):.0f} max {max(lens)}")
    fingerprint = data_fingerprint(train)

    mb, accum = cfg.micro_batch_size, cfg.grad_accum
    per_step = mb * accum
    steps_per_epoch = len(train) // per_step
    total = int(cfg.epochs * steps_per_epoch)
    opt = make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, cfg.eight_bit_adam)
    sched = cosine_schedule(opt, cfg.warmup_steps, total)
    scaler = precision.grad_scaler()
    rng = np.random.default_rng(cfg.seed)

    step, n_skipped, wandb_id = 0, 0, None
    order: list[int] = []
    if ckpt is not None:
        state = load_checkpoint(ckpt, model, opt, sched, scaler)
        ex = state["extra"]
        if ex["data_fingerprint"] != fingerprint or ex["total"] != total:
            raise ValueError(f"{ckpt} was trained on different data or schedule "
                             f"(fingerprint/total {ex['data_fingerprint'][:8]}/{ex['total']} "
                             f"vs {fingerprint[:8]}/{total}): regenerate the same SFT data")
        step, n_skipped, order, wandb_id = state["step"], ex["n_skipped"], list(ex["order"]), ex.get("wandb_id")
        rng.bit_generator.state = ex["data_rng"]
        truncate_log(run_dir / "log.jsonl", step)
        print(f"resumed from {ckpt} at step {step}/{total}")
    elif cfg.get("resume_from") == "latest":
        print("resume_from=latest: no checkpoint yet, starting fresh")

    log = Logger(str(run_dir), {**cfg, "precision_effective": precision.name}, use_wandb=cfg.wandb,
                 wandb_id=wandb_id)
    status_file = run_dir / "status.json"

    def checkpoint():
        extra = {"order": order, "data_rng": rng.bit_generator.state, "n_skipped": n_skipped,
                 "data_fingerprint": fingerprint, "total": total, "wandb_id": log.wandb_id}
        path = save_checkpoint(run_dir, step, model, opt, sched, scaler, extra, keep=cfg.get("keep_checkpoints", 1))
        print("checkpoint", path, flush=True)
        return step

    def set_status(status):
        status_file.write_text(json.dumps({"status": status, "step": step, "total": total}) + "\n")

    time_limit = cfg.get("time_limit_hours")
    save_every, stop_at = cfg.get("save_every"), cfg.get("stop_at_step")
    last_saved = step
    t0, ntok_window = time.time(), 0
    set_status("running")
    while step < total:
        if len(order) < per_step:
            order += rng.permutation(len(train)).tolist()
        chunk = [train[i] for i in order[:per_step]]
        order = order[per_step:]
        n_target = sum(len(c) for _, c in chunk)
        loss_acc = 0.0
        for j in range(0, per_step, mb):
            s, _ = nll_sum(model, collate_sft(chunk[j: j + mb], tok.pad_token_id), device, autocast)
            loss = s / n_target
            (scaler.scale(loss) if scaler else loss).backward()
            loss_acc += s.item() / n_target
        gnorm, skipped = optimizer_step(model, opt, sched, scaler, cfg.max_grad_norm)
        n_skipped += skipped
        step += 1
        ntok_window += sum(len(p) + len(c) for p, c in chunk)

        if step % cfg.log_every == 0 or step == 1:
            dt = time.time() - t0
            rec = {"loss": loss_acc, "lr": sched.get_last_lr()[0], "grad_norm": gnorm,
                   "tok_per_s": ntok_window / dt, "epoch": step / steps_per_epoch}
            if scaler:
                rec.update(loss_scale=scaler.get_scale(), skipped_steps=n_skipped)
            log.log(rec, step)
            t0, ntok_window = time.time(), 0
        if cfg.eval_every and (step % cfg.eval_every == 0 or step == total):
            metrics, _ = gold_eval(model, tok, cfg, precision, cfg.eval_sets_during, cfg.eval_limit)
            flat = {f"{s}/{k}": v for s, d in metrics.items() for k, v in d.items()
                    if k in ("success_rate", "optimality", "valid_rate", "parse_rate", "gold_reward")}
            vl = val_loss(model, val, tok.pad_token_id, device, autocast, mb * 2)
            log.log({"val_loss": vl, "val_ppl": math.exp(min(20.0, vl)), **flat}, step)
        if step == total:
            break
        if save_every and step % save_every == 0:
            last_saved = checkpoint()
        out_of_time = time_limit is not None and time.time() - t_start > time_limit * 3600
        if out_of_time or (stop_at and step >= stop_at):
            if last_saved != step:
                checkpoint()
            set_status("stopped")
            print(f"stopping at step {step}/{total} ({'time limit' if out_of_time else 'stop_at_step'}); "
                  f"resume with resume_from=latest", flush=True)
            log.close()
            return "stopped"

    final = run_dir / "final"
    to_save = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    to_save.save_pretrained(final, safe_serialization=True)
    tok.save_pretrained(final)
    print("saved", final)

    if cfg.get("final_eval", True):
        metrics, records = gold_eval(model, tok, cfg, precision, EVAL_SETS, cfg.get("final_eval_limit"))
        (run_dir / "eval.json").write_text(json.dumps(metrics, indent=2))
        with open(run_dir / "eval_samples.jsonl", "w") as f:
            for s, recs in records.items():
                for m, text, o in recs[:200]:
                    f.write(json.dumps({"set": s, "map": m.to_dict(), "text": text, **o.to_dict()}) + "\n")
        table = markdown_table({cfg.run_name: metrics})
        (run_dir / "eval.md").write_text(table + "\n")
        print(table)
    set_status("done")
    log.close()
    return "done"

if __name__ == "__main__":
    main()
