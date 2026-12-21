"""Config, seeding, logging, optimizer/schedule, checkpoints."""
from __future__ import annotations

import contextlib
import json
import math
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml


class Config(dict):
    """dict with attribute access; nested dicts become Configs."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    __setattr__ = dict.__setitem__


def load_config(path: str, overrides: list[str] | None = None) -> Config:
    """YAML + CLI overrides like `lr=2e-5 lora.r=0`."""
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    for o in overrides or []:
        key, val = o.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return Config(cfg)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Logger:
    """Prints, appends to <run_dir>/log.jsonl, and mirrors to wandb if enabled."""

    def __init__(self, run_dir: str, cfg: dict, use_wandb: bool = False, project: str = "pathfinder-rlhf",
                 wandb_id: str | None = None):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
        self.f = open(self.dir / "log.jsonl", "a")
        self.t0 = time.time()
        self.wandb = None
        if use_wandb:
            import wandb

            # wandb_id: continue the same wandb run after a resume
            self.wandb = wandb.init(project=project, name=self.dir.name, config=cfg, dir=str(self.dir),
                                    id=wandb_id, resume="allow" if wandb_id else None)

    @property
    def wandb_id(self) -> str | None:
        return self.wandb.id if self.wandb else None

    def log(self, metrics: dict, step: int, echo: bool = True) -> None:
        rec = {"step": step, "time": round(time.time() - self.t0, 1), **metrics}
        self.f.write(json.dumps(rec, default=float) + "\n")
        self.f.flush()
        if self.wandb:
            self.wandb.log(metrics, step=step)
        if echo:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)

    def close(self) -> None:
        self.f.close()
        if self.wandb:
            self.wandb.finish()


def make_optimizer(params, lr: float, weight_decay: float = 0.0, eight_bit: bool = False):
    params = [p for p in params if p.requires_grad]
    if eight_bit:
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))


def cosine_schedule(opt, warmup: int, total: int, min_ratio: float = 0.1):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def bf16_native(device: torch.device) -> bool:
    """True only for hardware bf16 (sm_80+). torch.cuda.is_bf16_supported() defaults to
    including_emulation=True and so returns True on a T4, where bf16 is emulated and slow."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):
        try:
            return torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # torch < 2.3 has no emulation path
            return torch.cuda.is_bf16_supported()


@dataclass(frozen=True)
class Precision:
    """Mixed-precision policy: fp32 master weights, autocast to `dtype` for compute.
    fp16 additionally needs loss scaling (`grad_scaler()`); bf16 and fp32 do not."""

    name: str  # effective precision: bf16 | fp16 | fp32
    device: torch.device

    @property
    def dtype(self) -> torch.dtype:
        return PRECISIONS[self.name]

    @property
    def amp_dtype(self) -> torch.dtype | None:
        """dtype for torch.autocast, None when not autocasting."""
        return None if self.name == "fp32" else self.dtype

    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def grad_scaler(self):
        return torch.amp.GradScaler(self.device.type) if self.name == "fp16" else None


def resolve_precision(requested: str, device: torch.device) -> Precision:
    """`requested` is bf16 | fp16 | fp32. Off CUDA everything runs in fp32. bf16 on a GPU
    without native bf16 (e.g. T4, sm_75) falls back to fp16 with a warning."""
    if requested not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, got {requested!r}")
    if device.type != "cuda":
        return Precision("fp32", device)
    if requested == "bf16" and not bf16_native(device):
        name = torch.cuda.get_device_name(device)
        warnings.warn(f"bf16 requested but {name} has no native bf16: using fp16 + GradScaler", stacklevel=2)
        return Precision("fp16", device)
    return Precision(requested, device)


def resolve_device(spec: str | None = "auto") -> torch.device:
    """'auto' (or None) -> cuda:0 if available else cpu; otherwise e.g. 'cuda:1', 'cpu'.
    A CUDA device also becomes the current device, so bitsandbytes kernels, the CUDA RNG
    and anything else that uses the default device land on it too."""
    if spec in (None, "auto"):
        spec = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(spec)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {spec!r} requested but CUDA is not available")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if dev.index >= torch.cuda.device_count():
            raise ValueError(f"device {spec!r}: only {torch.cuda.device_count()} CUDA device(s)")
        torch.cuda.set_device(dev)
    return dev
