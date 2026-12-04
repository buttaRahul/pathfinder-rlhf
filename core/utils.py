"""Config, seeding, logging, optimizer/schedule, checkpoints."""
from __future__ import annotations

import json
import math
import random
import time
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

    def __init__(self, run_dir: str, cfg: dict, use_wandb: bool = False, project: str = "rlhf-gridworld"):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
        self.f = open(self.dir / "log.jsonl", "a")
        self.t0 = time.time()
        self.wandb = None
        if use_wandb:
            import wandb

            self.wandb = wandb.init(project=project, name=self.dir.name, config=cfg, dir=str(self.dir))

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


def device_and_dtype(prefer_bf16: bool = True):
    if torch.cuda.is_available():
        dt = torch.bfloat16 if prefer_bf16 and torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dt
    return torch.device("cpu"), torch.float32
