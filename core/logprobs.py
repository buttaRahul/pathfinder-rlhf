"""Per-token log-probs. Every stage (SFT loss, RM, DPO, PPO, GRPO) goes through
`sequence_logprobs`, so its alignment and padding behaviour is tested hard.

Alignment convention (the classic off-by-one):
    out[:, j] = log p( input_ids[:, start + 1 + j]  |  input_ids[:, : start + 1 + j] )
i.e. out has shape (B, T - 1 - start) and column j scores token index start+1+j.
With start=0 that is the usual logits[:, :-1] vs input_ids[:, 1:].

Position ids are always derived from the attention mask, so left padding gives
identical log-probs to no padding. (For RoPE models a constant offset happens to cancel
anyway; we pass them explicitly so this never depends on the architecture.)
"""
from __future__ import annotations

import torch


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


def gather_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """logits (..., V), targets (...) -> log-softmax gathered at targets, float32."""
    logits = logits.float()
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    logp = torch.log_softmax(logits, -1)
    return -(logp.exp() * logp).sum(-1)


def _decoder_and_head(model):
    """Works for plain HF causal LMs and for peft-wrapped ones."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.get_decoder(), base.get_output_embeddings()


def sequence_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    start: int = 0,
    temperature: float = 1.0,
    return_entropy: bool = False,
    only_mask: torch.Tensor | None = None,
):
    """Log-probs of input_ids[:, start+1:] (see module docstring).

    Only hidden states from `start` on go through the LM head, so a long prompt
    does not cost a (B, T, 151k) logits tensor. Pass start = prompt_len - 1 to
    score just the response. If `only_mask` (same shape as the output) is given,
    the LM head runs only where it is 1 and the rest of the output is 0: with a
    152k vocab this is the difference between fitting in 8 GB or not."""
    decoder, head = _decoder_and_head(model)
    hidden = decoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids_from_mask(attention_mask),
        use_cache=False,
    ).last_hidden_state
    h = hidden[:, start:-1]
    targets = input_ids[:, start + 1:]
    if only_mask is not None:
        sel = only_mask.bool()
        logits = head(h[sel])
        if temperature != 1.0:
            logits = logits / temperature
        logp = torch.zeros(targets.shape, dtype=torch.float32, device=targets.device)
        logp[sel] = gather_logprobs(logits, targets[sel])
        if return_entropy:
            ent = torch.zeros_like(logp)
            with torch.no_grad():
                ent[sel] = entropy_from_logits(logits)
            return logp, ent
        return logp
    logits = head(h)
    if temperature != 1.0:
        logits = logits / temperature
    logp = gather_logprobs(logits, targets)
    if return_entropy:
        with torch.no_grad():
            ent = entropy_from_logits(logits)
        return logp, ent
    return logp


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None) -> torch.Tensor:
    mask = mask.to(x.dtype)
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp(min=1)
    return (x * mask).sum(dim) / mask.sum(dim).clamp(min=1)
