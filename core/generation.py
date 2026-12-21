"""Batched generation with left padding, plus a policy wrapper for eval.evaluate."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

from core.data import pad


@dataclass
class Rollout:
    input_ids: torch.Tensor       # (B, P + R): left-padded prompt | response (pads after EOS)
    attention_mask: torch.Tensor  # (B, P + R): 0 on left pads and after the first EOS
    prompt_len: int               # P (same for the whole batch because of left padding)
    response_mask: torch.Tensor   # (B, R): 1 on response tokens up to and including EOS
    ended: torch.Tensor           # (B,) bool: did the response emit EOS
    texts: list[str]              # decoded responses, EOS excluded

    @property
    def response_ids(self) -> torch.Tensor:
        return self.input_ids[:, self.prompt_len:]


def response_mask_from_ids(resp: torch.Tensor, eos_id: int) -> torch.Tensor:
    """1 up to and including the first EOS, 0 afterwards."""
    is_eos = (resp == eos_id).long()
    seen_before = is_eos.cumsum(-1) - is_eos
    return (seen_before == 0).long()


@torch.no_grad()
def generate(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_p: float = 1.0,
    greedy: bool = False,
    amp_dtype: torch.dtype | None = None,
) -> Rollout:
    """amp_dtype: autocast dtype (Precision.amp_dtype), so generation runs in the same
    precision as training; None runs in the weights' own dtype."""
    device = next(model.parameters()).device
    p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    ids, mask = pad(p_ids, tok.pad_token_id, side="left")
    ids, mask = ids.to(device), mask.to(device)
    was_training = model.training
    model.eval()
    amp = torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()
    with amp:
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=not greedy,
            temperature=temperature if not greedy else None,
            top_p=top_p if not greedy else None,
            top_k=0 if not greedy else None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    if was_training:
        model.train()
    P = ids.shape[1]
    resp = out[:, P:]
    rmask = response_mask_from_ids(resp, tok.eos_token_id)
    ended = ((resp == tok.eos_token_id) & rmask.bool()).any(-1)
    texts = []
    for r, m in zip(resp, rmask):
        toks = r[m.bool()].tolist()
        if toks and toks[-1] == tok.eos_token_id:
            toks = toks[:-1]
        texts.append(tok.decode(toks, skip_special_tokens=True))
    return Rollout(out, torch.cat([mask, rmask], 1), P, rmask, ended, texts)


def model_policy(model, tok, max_new_tokens: int = 128, greedy: bool = True, temperature: float = 1.0,
                 amp_dtype: torch.dtype | None = None):
    """Adapter for eval.evaluate: maps -> completion texts."""
    from env.format import format_prompt

    def policy(maps):
        return generate(model, tok, [format_prompt(m) for m in maps], max_new_tokens,
                        temperature=temperature, greedy=greedy, amp_dtype=amp_dtype).texts

    return policy
