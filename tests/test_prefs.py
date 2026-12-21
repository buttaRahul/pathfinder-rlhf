"""Rollout sampling and preference-pair construction."""
import json
import sys

import numpy as np
import pytest

from data.make_prefs import build_pairs, split_by_map
from data.sample_rollouts import batch_seed, fresh_maps
from eval.evaluate import eval_keys


def test_fresh_maps_deterministic_and_excluded():
    a = fresh_maps(200, seed=1, exclude=eval_keys())
    b = fresh_maps(200, seed=1, exclude=eval_keys())
    assert [m.key() for m in a] == [m.key() for m in b]
    keys = [m.key() for m in a]
    assert len(set(keys)) == 200 and not set(keys) & eval_keys()
    assert all(5 <= m.grid.shape[0] <= 10 for m in a)
    c = fresh_maps(50, seed=1, exclude=eval_keys() | set(keys[:10]))
    assert not {m.key() for m in c} & set(keys[:10])


def test_batch_seed_distinct():
    seeds = {batch_seed(s, sh, b) for s in (0, 1) for sh in (0, 1) for b in range(100)}
    assert len(seeds) == 400


def _s(text, reward, fail="", ended=True):
    return {"text": text, "reward": reward, "fail": fail, "ended": ended, "length": 1, "trace_ok": None}


ROW = {"id": 7, "map": {}, "prompt": "p\n", "samples": [
    _s("moves: A", 1.0), _s("moves: A", 1.0),           # duplicate text
    _s("moves: B", 0.8), _s("moves: C", 0.0, "wall"),
    _s("moves: D", 0.0, "oob"),                          # ties with C: no C-D pair
    _s("moves: E", 1.0, ended=False),                    # truncated: dropped
]}


def test_build_pairs_gold():
    pairs, st = build_pairs([ROW], np.random.default_rng(0), pairs_per_map=100)
    got = {(p["chosen"], p["rejected"]) for p in pairs}
    # unique ended texts A(1.0) B(0.8) C(0) D(0): all differing pairs, higher reward chosen
    assert got == {("moves: A", "moves: B"), ("moves: A", "moves: C"), ("moves: A", "moves: D"),
                   ("moves: B", "moves: C"), ("moves: B", "moves: D")}
    assert all(p["label_correct"] and p["reward_chosen"] > p["reward_rejected"] for p in pairs)
    assert st["samples_truncated"] == 1 and st["samples_unique"] == 4
    assert st["success_vs_success"] == 1 and st["success_vs_fail"] == 4
    assert len(build_pairs([ROW], np.random.default_rng(0), pairs_per_map=2)[0]) == 2
    margin, _ = build_pairs([ROW], np.random.default_rng(0), pairs_per_map=100, min_margin=0.5)
    assert ("moves: A", "moves: B") not in {(p["chosen"], p["rejected"]) for p in margin}


def test_build_pairs_no_spread():
    row = {**ROW, "samples": [_s("moves: C", 0.0, "wall"), _s("moves: D", 0.0, "oob")]}
    pairs, st = build_pairs([row], np.random.default_rng(0))
    assert pairs == [] and st["maps_without_pairs"] == 1


def test_bradley_terry_labels():
    """Close pairs (1.0 vs 0.8) get flipped often at a high temperature; sharp temperature = gold."""
    rows = [{**ROW, "id": i, "samples": [_s("moves: A", 1.0), _s("moves: B", 0.8)]} for i in range(4000)]
    acc = lambda t: np.mean([p["label_correct"] for p in
                             build_pairs(rows, np.random.default_rng(0), label="bt", bt_temperature=t)[0]])
    assert acc(1e-3) == 1.0
    p = 1 / (1 + np.exp(-0.2 / 0.1))  # 0.881
    assert abs(acc(0.1) - p) < 0.02
    with pytest.raises(ValueError):
        build_pairs(rows[:1], np.random.default_rng(0), label="nope")


def test_split_by_map():
    pairs = [{"map_id": i // 3, "x": i} for i in range(300)]
    tr, va = split_by_map(pairs, 0.1, np.random.default_rng(0))
    assert len(tr) + len(va) == 300 and len({p["map_id"] for p in va}) == 10
    assert not {p["map_id"] for p in tr} & {p["map_id"] for p in va}


def _run(monkeypatch, module, argv):
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    module.main()


def test_sampler_resume_and_prefs_end_to_end(tiny_lm_dir, tmp_path, monkeypatch):
    """Two shards; one is killed mid-way (torn last batch) and resumed: same file as a clean run.
    Then make_prefs runs on both shards."""
    import data.make_prefs as mp
    import data.sample_rollouts as sr

    base = ["--model", str(tiny_lm_dir), "--n_maps", "10", "--k", "3", "--batch_maps", "2",
            "--max_new_tokens", "6", "--device", "cpu", "--num_shards", "2"]
    _run(monkeypatch, sr, base + ["--out", str(tmp_path / "clean.jsonl"), "--shard", "0"])
    clean = (tmp_path / "clean.shard0.jsonl").read_text().splitlines()
    assert [json.loads(l)["id"] for l in clean] == [0, 2, 4, 6, 8]
    assert all(len(json.loads(l)["samples"]) == 3 for l in clean)

    # time limit hit before the first batch: nothing written, a rerun does all of it
    _run(monkeypatch, sr, base + ["--out", str(tmp_path / "late.jsonl"), "--shard", "0", "--time_limit_minutes", "0"])
    assert not (tmp_path / "late.shard0.jsonl").read_text()
    _run(monkeypatch, sr, base + ["--out", str(tmp_path / "late.jsonl"), "--shard", "0"])
    assert (tmp_path / "late.shard0.jsonl").read_text().splitlines() == clean

    # simulate a kill: first batch complete, second batch only half written + a torn line
    torn = tmp_path / "torn.shard0.jsonl"
    torn.write_text("\n".join(clean[:3]) + "\n" + clean[3][:20])
    _run(monkeypatch, sr, base + ["--out", str(tmp_path / "torn.jsonl"), "--shard", "0"])
    assert torn.read_text().splitlines() == clean

    _run(monkeypatch, sr, base + ["--out", str(tmp_path / "clean.jsonl"), "--shard", "1"])
    _run(monkeypatch, mp, ["--rollouts", str(tmp_path / "clean.shard*.jsonl"), "--out", str(tmp_path / "prefs.jsonl")])
    stats = json.loads((tmp_path / "prefs.stats.json").read_text())
    assert stats["rollouts"]["n_maps"] == 10 and len(stats["files"]) == 2
    assert stats["train_pairs"] + stats["val_pairs"] == stats["pairs"]["pairs"]
