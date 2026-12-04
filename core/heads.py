"""Scalar-head models: reward model (score at last token) and critic (value per token)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from core.logprobs import position_ids_from_mask


def last_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last 1 in each row; works for left and right padding."""
    T = attention_mask.shape[1]
    return T - 1 - attention_mask.flip(-1).long().argmax(-1)


class ScalarHeadModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.head.weight, std=1.0 / (hidden_size + 1) ** 0.5)
        nn.init.zeros_(self.head.bias)

    @classmethod
    def from_pretrained(cls, path: str, dtype=torch.float32, **kw) -> "ScalarHeadModel":
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(path, torch_dtype=dtype, **kw)  # drops the LM head
        model = cls(backbone, backbone.config.hidden_size)
        head_file = Path(path) / "scalar_head.pt"
        if head_file.exists():
            model.head.load_state_dict(torch.load(head_file, map_location="cpu"))
        return model.to(dtype)

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(path)
        torch.save(self.head.state_dict(), Path(path) / "scalar_head.pt")

    def values(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, T) float32 head output at every position (critic)."""
        h = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids_from_mask(attention_mask),
            use_cache=False,
        ).last_hidden_state
        return self.head(h).squeeze(-1).float()

    def score(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B,) head output at the last non-pad token (reward model)."""
        v = self.values(input_ids, attention_mask)
        return v.gather(1, last_token_index(attention_mask).unsqueeze(1)).squeeze(1)
