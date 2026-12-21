"""Resumable training checkpoints.

Layout:
    <run_dir>/checkpoints/step_000250/{model.pt, optimizer.pt, state.pt}
    <run_dir>/checkpoints/latest          text file: name of the newest complete checkpoint

model.pt holds only trainable parameters (all of them for a full fine-tune, the adapters
for LoRA), in fp32. optimizer.pt is optimizer.state_dict() (8-bit AdamW state included).
state.pt holds step, scheduler, GradScaler, RNG states and whatever the trainer passes as
`extra` (data order, counters, ...). A checkpoint is written to a temporary directory and
renamed into place, and `latest` is updated last, so a crash mid-save never leaves `latest`
pointing at a partial checkpoint. All files are our own, so they load with weights_only=False.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

CKPT_DIR = "checkpoints"


def capture_rng(device: torch.device) -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def trainable_state(model) -> dict[str, torch.Tensor]:
    return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}


def save_checkpoint(run_dir: str | Path, step: int, model, opt, sched, scaler=None, extra: dict | None = None,
                    keep: int = 1) -> Path:
    """Write checkpoint `step`, point `latest` at it, and keep only the newest `keep`."""
    root = Path(run_dir) / CKPT_DIR
    root.mkdir(parents=True, exist_ok=True)
    name = f"step_{step:06d}"
    final, tmp = root / name, root / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    torch.save(trainable_state(model), tmp / "model.pt")
    torch.save(opt.state_dict(), tmp / "optimizer.pt")
    device = next(model.parameters()).device
    torch.save({
        "step": step,
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(device),
        "extra": extra or {},
    }, tmp / "state.pt")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    _write_atomic(root / "latest", name)
    for old in list_checkpoints(run_dir)[:-max(1, keep)]:
        shutil.rmtree(old, ignore_errors=True)
    return final


def list_checkpoints(run_dir: str | Path) -> list[Path]:
    root = Path(run_dir) / CKPT_DIR
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_")
                  and (p / "state.pt").exists())


def find_checkpoint(spec: str | None, run_dir: str | Path) -> Path | None:
    """spec: None -> None; 'latest' -> this run's newest checkpoint (None if there is none);
    otherwise a checkpoint dir, or a run dir / checkpoints dir that has a `latest` file."""
    if not spec:
        return None
    if spec == "latest":
        path = Path(run_dir)
        if not (path / CKPT_DIR).is_dir():
            return None
    else:
        path = Path(spec)
    for cand in (path, path / CKPT_DIR):
        if (cand / "state.pt").exists():
            return cand
        if (cand / "latest").exists():
            ck = cand / (cand / "latest").read_text().strip()
            if (ck / "state.pt").exists():
                return ck
    if spec == "latest":
        found = list_checkpoints(run_dir)
        return found[-1] if found else None
    raise FileNotFoundError(f"no checkpoint at {spec!r}")


def load_checkpoint(path: str | Path, model, opt, sched, scaler=None) -> dict:
    """Restore everything in place; returns the state dict (step, extra, ...)."""
    path = Path(path)
    device = next(model.parameters()).device
    params = torch.load(path / "model.pt", map_location=device, weights_only=False)
    want = set(trainable_state(model))
    if set(params) != want:
        raise ValueError(f"checkpoint parameters differ from the model's trainable ones: "
                         f"missing {sorted(want - set(params))[:5]}, unexpected {sorted(set(params) - want)[:5]}")
    model.load_state_dict(params, strict=False)
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location=device, weights_only=False))
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    sched.load_state_dict(state["scheduler"])
    if scaler is not None:
        if state["scaler"] is None:
            raise ValueError("checkpoint has no GradScaler state (saved without fp16); resume with the same precision")
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], device)
    return state


def truncate_log(path: str | Path, step: int) -> None:
    """Drop log.jsonl records after `step` (written after the checkpoint, before the crash)."""
    path = Path(path)
    if not path.exists():
        return
    keep = [line for line in path.read_text().splitlines() if line.strip() and json.loads(line)["step"] <= step]
    _write_atomic(path, "".join(line + "\n" for line in keep))


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
