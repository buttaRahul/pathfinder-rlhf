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


# ---------------------------------------------------------------- checkpoint / resume
TOKENIZER = "Qwen/Qwen2.5-0.5B"


@pytest.fixture(scope="module")
def tiny_setup(tmp_path_factory):
    """A tiny random Qwen2 saved to disk + 64/8 SFT rows from the real data format."""
    pytest.importorskip("transformers")
    import json
    import numpy as np
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from core.data import load_tokenizer
    from env.format import format_completion, format_prompt
    from env.maps import sample_map
    from env.solvers import astar

    d = tmp_path_factory.mktemp("tiny")
    tok = load_tokenizer(TOKENIZER)
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True,
    )).save_pretrained(d / "model")
    tok.save_pretrained(d / "model")
    rng = np.random.default_rng(0)
    for split, n in (("train", 64), ("val", 8)):
        with open(d / f"{split}.jsonl", "w") as f:
            for _ in range(n):
                m = sample_map(rng, "random", int(rng.integers(5, 7)))
                f.write(json.dumps({"prompt": format_prompt(m), "completion": format_completion(m, astar(m))}) + "\n")
    return d


def _cfg(d, run_name, **kw):
    over = dict(model=str(d / "model"), train_file=str(d / "train.jsonl"), val_file=str(d / "val.jsonl"),
                out_dir=str(d / "runs"), run_name=run_name, device="cpu", epochs=1.5, micro_batch_size=4,
                grad_accum=2, lr=1e-3, warmup_steps=2, log_every=1, eval_every=0, final_eval=False,
                eight_bit_adam=False, grad_checkpointing=False, save_every=4, max_val=8)
    over.update(kw)
    return load_config(ROOT / "configs" / "sft_moves.yaml", [f"{k}={v}" for k, v in over.items()])


def _train_log(d, run_name):
    import json
    recs = [json.loads(line) for line in (d / "runs" / run_name / "log.jsonl").read_text().splitlines()]
    return [r for r in recs if "loss" in r]


def _final_weights(d, run_name):
    from safetensors.torch import load_file
    return load_file(str(d / "runs" / run_name / "final" / "model.safetensors"))


@pytest.mark.parametrize("crash", [False, True])
def test_resume_reproduces_uninterrupted_run(tiny_setup, crash):
    """Train 12 steps (1.5 epochs, so the data order wraps) in one go; then train 6, stop,
    resume and finish. Losses, grad norms, LRs and final weights must match.
    crash=True: the step-6 checkpoint is lost, so the run resumes from step 4 and the log
    records of steps 5-6 written after that checkpoint have to be dropped."""
    import json
    import shutil
    from algos.sft import train
    from core.checkpoint import list_checkpoints

    d = tiny_setup
    if not (d / "runs" / "full").exists():
        assert train(_cfg(d, "full")) == "done"
    ref = _train_log(d, "full")
    assert [r["step"] for r in ref] == list(range(1, 13))

    name = f"resumed_crash{int(crash)}"
    assert train(_cfg(d, name, stop_at_step=6, keep_checkpoints=2)) == "stopped"
    run = d / "runs" / name
    assert json.loads((run / "status.json").read_text())["status"] == "stopped"
    assert not (run / "final").exists()
    assert [p.name for p in list_checkpoints(run)] == ["step_000004", "step_000006"]
    if crash:
        shutil.rmtree(run / "checkpoints" / "step_000006")
        (run / "checkpoints" / "latest").write_text("step_000004")
    assert train(_cfg(d, name, resume_from="latest")) == "done"
    assert json.loads((run / "status.json").read_text())["status"] == "done"

    got = _train_log(d, name)
    assert [r["step"] for r in got] == list(range(1, 13))
    for a, b in zip(ref, got):
        for k in ("loss", "grad_norm", "lr", "epoch"):
            assert abs(a[k] - b[k]) <= 1e-6 * max(1.0, abs(a[k])), (a["step"], k, a[k], b[k])
    wa, wb = _final_weights(d, "full"), _final_weights(d, name)
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.allclose(wa[k], wb[k], atol=1e-6), k


def test_find_checkpoint(tmp_path):
    from core.checkpoint import find_checkpoint
    assert find_checkpoint(None, tmp_path) is None
    assert find_checkpoint("latest", tmp_path) is None  # nothing yet -> start fresh
    with pytest.raises(FileNotFoundError):
        find_checkpoint(str(tmp_path / "nope"), tmp_path)
    ck = tmp_path / "checkpoints" / "step_000010"
    ck.mkdir(parents=True)
    (ck / "state.pt").write_bytes(b"")
    (tmp_path / "checkpoints" / "latest").write_text("step_000010")
    assert find_checkpoint("latest", tmp_path) == ck
    assert find_checkpoint(str(tmp_path), "elsewhere") == ck  # run dir of a previous session
    assert find_checkpoint(str(ck), "elsewhere") == ck


def test_resume_rejects_different_data(tiny_setup):
    from algos.sft import train
    d = tiny_setup
    assert train(_cfg(d, "mismatch", stop_at_step=2)) == "stopped"
    with pytest.raises(ValueError, match="different data"):
        train(_cfg(d, "mismatch", resume_from="latest", max_train=40))
