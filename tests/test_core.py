"""Core infrastructure tests on a tiny random Qwen2 model (fp32, CPU or GPU)
with the real Qwen2.5 tokenizer."""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from core.data import collate_sft, loss_mask_from_labels, pad, tokenize_pairs  # noqa: E402
from core.generation import generate, response_mask_from_ids  # noqa: E402
from core.heads import ScalarHeadModel, last_token_index  # noqa: E402
from core.logprobs import sequence_logprobs  # noqa: E402

TOKENIZER = "Qwen/Qwen2.5-0.5B"
ATOL = 1e-5


@pytest.fixture(scope="module")
def tok():
    from core.data import load_tokenizer
    return load_tokenizer(TOKENIZER)


def tiny_model(tok, attn="sdpa", seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, attn_implementation=attn)
    return Qwen2ForCausalLM(cfg).eval()


@pytest.fixture(scope="module", params=["eager", "sdpa"])
def model(request, tok):
    return tiny_model(tok, request.param)


def rand_seqs(lengths, vocab=5000, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(10, vocab, (n,), generator=g).tolist() for n in lengths]


# ---------------------------------------------------------------- logprobs
@torch.no_grad()
def test_logprobs_match_manual_loop(model):
    ids = torch.tensor(rand_seqs([12]))
    mask = torch.ones_like(ids)
    lp = sequence_logprobs(model, ids, mask)
    assert lp.shape == (1, 11)
    for t in range(11):
        logits = model(ids[:, : t + 1]).logits[0, -1]
        ref = torch.log_softmax(logits.float(), -1)[ids[0, t + 1]]
        assert torch.allclose(lp[0, t], ref, atol=ATOL), t
    for start in (1, 5, 10):
        assert torch.allclose(sequence_logprobs(model, ids, mask, start=start), lp[:, start:], atol=ATOL)


@torch.no_grad()
@pytest.mark.parametrize("side", ["left", "right"])
def test_padding_invariance(model, tok, side):
    seqs = rand_seqs([7, 15, 11], seed=1)
    alone = [sequence_logprobs(model, torch.tensor([s]), torch.ones(1, len(s), dtype=torch.long))[0] for s in seqs]
    ids, mask = pad(seqs, tok.pad_token_id, side)
    lp = sequence_logprobs(model, ids, mask)
    T = ids.shape[1]
    for i, s in enumerate(seqs):
        n = len(s)
        got = lp[i, : n - 1] if side == "right" else lp[i, T - n:]
        assert torch.allclose(got, alone[i], atol=ATOL), (side, i, (got - alone[i]).abs().max())


# ---------------------------------------------------------------- masking
def test_collate_masks_prompt_and_padding(tok):
    pairs = tokenize_pairs(tok, ["Find a path\n. S\n", "x\n"], ["moves: R", "moves: L L D"])
    for _, c in pairs:
        assert c[-1] == tok.eos_token_id
    b = collate_sft(pairs, tok.pad_token_id)
    for i, (p, c) in enumerate(pairs):
        assert (b["labels"][i, : len(p)] == -100).all()
        assert b["labels"][i, len(p): len(p) + len(c)].tolist() == c
        assert (b["labels"][i, len(p) + len(c):] == -100).all()
    m = loss_mask_from_labels(b["labels"], b["start"])
    assert m.sum().item() == sum(len(c) for _, c in pairs)


def test_separate_tokenization_matches_joint(tok):
    """Prompt ends with '\\n', so tokenizing separately equals tokenizing jointly."""
    from env import GridMap, astar, format_completion, format_prompt
    import numpy as np
    from env.maps import sample_map
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = sample_map(rng, "maze", 8)
        for trace in (False, True):
            p, c = format_prompt(m), format_completion(m, astar(m), trace)
            (pi, ci), = tokenize_pairs(tok, [p], [c], add_eos=False)
            assert pi + ci == tok(p + c, add_special_tokens=False)["input_ids"]


def test_sft_loss_matches_hf_labels_loss(tok):
    """Our masked NLL == HF's built-in shifted CE (which is what TRL's SFTTrainer uses)."""
    model = tiny_model(tok)
    pairs = tokenize_pairs(tok, ["Find a path\n. S\n", "x y z\n", "a\n"], ["moves: R", "moves: L L D U", "moves:"])
    b = collate_sft(pairs, tok.pad_token_id)
    lp = sequence_logprobs(model, b["input_ids"], b["attention_mask"], start=b["start"])
    mask = loss_mask_from_labels(b["labels"], b["start"])
    ours = -(lp * mask).sum() / mask.sum()
    ref = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"]).loss
    assert torch.allclose(ours, ref, atol=ATOL)
    sparse = sequence_logprobs(model, b["input_ids"], b["attention_mask"], start=b["start"], only_mask=mask)
    assert torch.allclose(sparse[mask.bool()], lp[mask.bool()], atol=ATOL) and (sparse[~mask.bool()] == 0).all()
    ours.backward()  # gradients flow
    assert model.model.embed_tokens.weight.grad is not None


# ---------------------------------------------------------------- generation
def test_response_mask():
    r = torch.tensor([[5, 6, 0, 0, 0], [5, 0, 7, 0, 8], [5, 6, 7, 8, 9]])
    assert response_mask_from_ids(r, 0).tolist() == [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]


@torch.no_grad()
def test_batched_generation_matches_single(tok):
    model = tiny_model(tok, "eager", seed=3)
    prompts = ["Find a path\n", "Find a path from S to G on this much longer prompt\n", "x\n"]
    batched = generate(model, tok, prompts, max_new_tokens=12, greedy=True)
    for i, p in enumerate(prompts):
        single = generate(model, tok, [p], max_new_tokens=12, greedy=True)
        n = int(single.response_mask[0].sum())
        assert batched.response_ids[i, :n].tolist() == single.response_ids[0, :n].tolist()
        assert batched.texts[i] == single.texts[0]


@torch.no_grad()
def test_recomputed_logprobs_match_generation_scores(tok):
    """The log-probs PPO recomputes on a rollout == the ones the sampler used."""
    model = tiny_model(tok, "eager", seed=4)
    prompts = ["Find a path\n", "a much longer prompt than the first one is\n"]
    ro = generate(model, tok, prompts, max_new_tokens=10, greedy=True)
    ids, mask = pad(tok(prompts, add_special_tokens=False)["input_ids"], tok.pad_token_id, "left")
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=10, do_sample=False,
                         output_scores=True, return_dict_in_generate=True,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    gen_lp = torch.stack([torch.log_softmax(s.float(), -1) for s in out.scores], 1)  # (B, R, V)
    gen_lp = gen_lp.gather(-1, ro.response_ids.unsqueeze(-1)).squeeze(-1)
    lp = sequence_logprobs(model, ro.input_ids, ro.attention_mask, start=ro.prompt_len - 1)
    m = ro.response_mask.bool()
    assert torch.allclose(lp[m], gen_lp[m], atol=1e-4)


# ---------------------------------------------------------------- heads
def test_last_token_index():
    m = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert last_token_index(m).tolist() == [2, 4, 4]


@torch.no_grad()
def test_scalar_head_padding_invariant(tok, tmp_path):
    lm = tiny_model(tok)
    rm = ScalarHeadModel(lm.model, lm.config.hidden_size).eval()
    seqs = rand_seqs([6, 13], seed=5)
    left = rm.score(*pad(seqs, tok.pad_token_id, "left"))
    right = rm.score(*pad(seqs, tok.pad_token_id, "right"))
    alone = torch.cat([rm.score(torch.tensor([s]), torch.ones(1, len(s), dtype=torch.long)) for s in seqs])
    assert torch.allclose(left, alone, atol=ATOL) and torch.allclose(right, alone, atol=ATOL)
    rm.save_pretrained(str(tmp_path / "rm"))
    rm2 = ScalarHeadModel.from_pretrained(str(tmp_path / "rm")).eval()
    assert torch.allclose(rm2.score(*pad(seqs, tok.pad_token_id, "right")), right, atol=ATOL)
