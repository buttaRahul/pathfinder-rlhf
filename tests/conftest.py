import pytest
import torch

TOKENIZER = "Qwen/Qwen2.5-0.5B"


@pytest.fixture(scope="session")
def tiny_lm_dir(tmp_path_factory):
    """A tiny random Qwen2 + the real Qwen2.5 tokenizer, saved as an HF model dir."""
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from core.data import load_tokenizer

    d = tmp_path_factory.mktemp("tiny_lm")
    tok = load_tokenizer(TOKENIZER)
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True,
    )).save_pretrained(d)
    tok.save_pretrained(d)
    return d
