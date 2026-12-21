"""Trainer plumbing: precision resolution, fp16 GradScaler step path."""
import warnings
from pathlib import Path

import pytest
import torch

from core.utils import Precision, cosine_schedule, load_config, resolve_device, resolve_precision

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.device("cuda", 0)


# ---------------------------------------------------------------- precision
def test_precision_config_default_and_override():
    for name in ("sft_moves", "sft_trace"):
        path = ROOT / "configs" / f"{name}.yaml"
        assert load_config(path).precision == "bf16"
        assert load_config(path, ["precision=fp16"]).precision == "fp16"


def test_resolve_precision_cpu_is_fp32():
    cpu = torch.device("cpu")
    for req in ("bf16", "fp16", "fp32"):
        p = resolve_precision(req, cpu)
        assert p.name == "fp32" and p.amp_dtype is None and p.grad_scaler() is None
    with pytest.raises(ValueError):
        resolve_precision("fp8", cpu)


@pytest.mark.parametrize("native", [True, False])
def test_resolve_precision_cuda(monkeypatch, native):
    """Mocked GPU: bf16 kept on native-bf16 hardware, otherwise fp16 with a warning."""
    import core.utils as cu
    monkeypatch.setattr(cu, "bf16_native", lambda d: native)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "Tesla T4")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p = resolve_precision("bf16", CUDA)
    assert p.name == ("bf16" if native else "fp16")
    assert any("no native bf16" in str(x.message) for x in w) == (not native)
    assert resolve_precision("fp16", CUDA).name == "fp16"
    assert resolve_precision("fp32", CUDA).name == "fp32"


def test_precision_policy():
    assert Precision("bf16", CUDA).amp_dtype == torch.bfloat16
    assert Precision("fp16", CUDA).amp_dtype == torch.float16
    assert Precision("fp32", CUDA).amp_dtype is None
    assert Precision("bf16", CUDA).grad_scaler() is None
    assert isinstance(Precision("fp16", torch.device("cpu")).grad_scaler(), torch.amp.GradScaler)


# ---------------------------------------------------------------- device
def test_resolve_device():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device(None) == resolve_device("auto")
    if torch.cuda.is_available():
        assert resolve_device("cuda:0") == torch.device("cuda", 0)
        assert torch.cuda.current_device() == 0
        with pytest.raises(ValueError):
            resolve_device(f"cuda:{torch.cuda.device_count()}")
    else:
        with pytest.raises(RuntimeError):
            resolve_device("cuda:1")


def test_device_flag_overrides_config(monkeypatch, tmp_path):
    """--device wins over the config's `device` key."""
    import algos.sft as sft
    seen = {}

    def fake_train(cfg):
        seen["device"] = cfg.device

    monkeypatch.setattr(sft, "train", fake_train)
    cfg = ROOT / "configs" / "sft_moves.yaml"
    for argv, want in ((["--config", str(cfg)], "auto"),
                       (["--config", str(cfg), "device=cpu"], "cpu"),
                       (["--config", str(cfg), "--device", "cuda:1", "device=cpu"], "cuda:1")):
        monkeypatch.setattr("sys.argv", ["sft", *argv])
        sft.main()
        assert seen["device"] == want


# ---------------------------------------------------------------- GradScaler step
def _tiny(device):
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 1)).to(device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_grad_scaler_step_and_skip(device):
    """fp16 path of optimizer_step: a finite step updates the weights and the LR schedule;
    a step with an inf grad is skipped (weights and schedule unchanged) and halves the scale.
    On CPU the scaler logic runs on fp32 compute; on CUDA it runs under real fp16 autocast."""
    from algos.sft import optimizer_step

    dev = torch.device(device)
    model = _tiny(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = cosine_schedule(opt, warmup=2, total=10)
    scaler = torch.amp.GradScaler(dev.type, init_scale=2.0 ** 10)
    amp = Precision("fp16", dev).autocast if dev.type == "cuda" else torch.enable_grad
    x = torch.randn(4, 8, device=dev)

    def backward():
        with amp():
            loss = model(x).float().pow(2).mean()
        scaler.scale(loss).backward()

    before = [p.detach().clone() for p in model.parameters()]
    backward()
    gnorm, skipped = optimizer_step(model, opt, sched, scaler, max_norm=1.0)
    assert not skipped and gnorm == gnorm and gnorm < 1e3  # unscaled norm, not scale * norm
    assert any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))
    assert sched.last_epoch == 1 and scaler.get_scale() == 2.0 ** 10
    assert all(p.grad is None for p in model.parameters())

    before = [p.detach().clone() for p in model.parameters()]
    lr = sched.get_last_lr()[0]
    backward()
    next(model.parameters()).grad[0, 0] = float("inf")
    _, skipped = optimizer_step(model, opt, sched, scaler, max_norm=1.0)
    assert skipped
    assert all(torch.equal(a, p) for a, p in zip(before, model.parameters()))
    assert sched.last_epoch == 1 and sched.get_last_lr()[0] == lr
    assert scaler.get_scale() == 2.0 ** 9


def test_bf16_path_unchanged():
    """No scaler: plain clip + step + schedule, never reported as skipped."""
    from algos.sft import optimizer_step

    model = _tiny(torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = cosine_schedule(opt, warmup=2, total=10)
    model(torch.randn(4, 8)).pow(2).mean().backward()
    ref = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()]).item() \
        if hasattr(torch.nn.utils, "get_total_norm") else None
    gnorm, skipped = optimizer_step(model, opt, sched, None, max_norm=1.0)
    assert not skipped and sched.last_epoch == 1
    if ref is not None:
        assert abs(gnorm - ref) < 1e-6
