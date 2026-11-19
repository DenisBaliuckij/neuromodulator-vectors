"""CAA extraction and forced-choice scoring behave as specified."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nmvec.extract import caa_vector, pooled_residual
from nmvec.layers import hidden_size, num_layers
from nmvec.score import choice_logits, choice_logits_batch, choice_probs

MODEL = "sshleifer/tiny-gpt2"


def _load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return tok, model


def test_pooled_residual_shape():
    tok, model = _load()
    feats = pooled_residual(model, tok, ["a b c", "d e"], layer=num_layers(model) - 1)
    assert feats.shape == (2, hidden_size(model))


def test_caa_is_mean_difference():
    tok, model = _load()
    L = num_layers(model) - 1
    pos = ["yes good safe", "calm careful"]
    neg = ["no bad risky", "wild reckless"]
    vec = caa_vector(model, tok, pos, neg, L, pooling="last")
    expected = (pooled_residual(model, tok, pos, L).mean(0)
                - pooled_residual(model, tok, neg, L).mean(0))
    assert torch.allclose(vec, expected, atol=1e-5)
    assert vec.shape == (hidden_size(model),)


def test_normalize_gives_unit_vector():
    tok, model = _load()
    L = num_layers(model) - 1
    vec = caa_vector(model, tok, ["safe"], ["risky"], L, normalize=True)
    assert abs(vec.norm().item() - 1.0) < 1e-5


def test_choice_probs_sum_to_one_and_respond_to_steering():
    tok, model = _load()
    L = num_layers(model) - 1
    prompt = "Pick one.\nAnswer A or B:"
    base = choice_probs(model, tok, prompt, ("A", "B"))
    assert abs(sum(base.values()) - 1.0) < 1e-5
    torch.manual_seed(1)
    big = torch.randn(hidden_size(model)) * 20.0
    steered = choice_probs(model, tok, prompt, ("A", "B"), steer={L: big}, coeff=1.0)
    assert abs(sum(steered.values()) - 1.0) < 1e-5
    # the steer argument threads through and changes the result (magnitude on a
    # real model is covered by test_hooks; this toy has hidden size 2).
    assert steered["A"] != base["A"]


def test_choice_logits_softmax_reproduces_probs():
    import math
    tok, model = _load()
    prompt = "Pick one.\nAnswer A or B:"
    lg = choice_logits(model, tok, prompt, ("A", "B"))
    pr = choice_probs(model, tok, prompt, ("A", "B"))
    a, b = lg["A"], lg["B"]
    za = math.exp(a) / (math.exp(a) + math.exp(b))   # softmax of the two logits
    assert abs(za - pr["A"]) < 1e-5
    # the logit is a raw score, not a probability: it need not lie in [0,1]
    assert isinstance(lg["A"], float)


def test_choice_logits_batch_matches_single():
    tok, model = _load()                      # _load sets pad_token + right padding
    prompts = ["Answer A or B:",
               "Here is a much longer prompt with more tokens. Answer A or B:",
               "Mid length question here. Answer A or B:"]
    batched = choice_logits_batch(model, tok, prompts, ("A", "B"))
    assert len(batched) == len(prompts)
    for p, bd in zip(prompts, batched):
        sd = choice_logits(model, tok, p, ("A", "B"))   # one-at-a-time reference
        assert abs(bd["A"] - sd["A"]) < 1e-3
        assert abs(bd["B"] - sd["B"]) < 1e-3
