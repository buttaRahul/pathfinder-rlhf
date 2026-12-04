"""Tokenization, padding and loss masking.

Prompt and completion are tokenized *separately* and concatenated. That is exactly
what happens at generation time (the prompt is tokenized alone and the model
continues it), so train and inference token boundaries always agree. The prompt
ends in '\\n', which Qwen's pre-tokenizer never merges with what follows.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

IGNORE = -100


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize_pairs(tok, prompts: list[str], completions: list[str], add_eos: bool = True):
    """-> list of (prompt_ids, completion_ids). EOS is appended to the completion
    (and is trained on: the model must learn to stop)."""
    p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    c_ids = tok(completions, add_special_tokens=False)["input_ids"]
    eos = [tok.eos_token_id] if add_eos else []
    return [(p, c + eos) for p, c in zip(p_ids, c_ids)]


def pad(seqs: list[list[int]], pad_id: int, side: str = "right"):
    """-> (input_ids, attention_mask) LongTensors."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        if side == "right":
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        else:
            ids[i, T - len(s):] = torch.tensor(s)
            mask[i, T - len(s):] = 1
    return ids, mask


def collate_sft(pairs: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    """Right-padded batch. labels = IGNORE on prompt and padding tokens.
    Also returns `start` = min(prompt_len) - 1, the first position whose
    next-token prediction can carry loss (lets logprobs skip the prompt)."""
    seqs = [p + c for p, c in pairs]
    ids, mask = pad(seqs, pad_id, "right")
    labels = torch.full_like(ids, IGNORE)
    for i, (p, c) in enumerate(pairs):
        labels[i, len(p): len(p) + len(c)] = torch.tensor(c)
    start = min(len(p) for p, _ in pairs) - 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels, "start": start}


def loss_mask_from_labels(labels: torch.Tensor, start: int = 0) -> torch.Tensor:
    """Aligned with sequence_logprobs(..., start): column j <-> token start+1+j."""
    return (labels[:, start + 1:] != IGNORE).long()
