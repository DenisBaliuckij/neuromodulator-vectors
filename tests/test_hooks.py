"""Hooks capture and steer the residual stream (validated on a tiny real model)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nmvec.hooks import Recorder, Steerer
from nmvec.layers import get_blocks, hidden_size, num_layers

MODEL = "sshleifer/tiny-gpt2"


def _load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return tok, model


def test_layers_resolve():
    _, model = _load()
    assert num_layers(model) == len(get_blocks(model)) >= 1
    assert hidden_size(model) == model.config.n_embd


def test_recorder_captures_residual():
    tok, model = _load()
    ids = tok("the cat sat", return_tensors="pt")
    with torch.no_grad(), Recorder(model, [num_layers(model) - 1]) as rec:
        model(**ids)
    act = rec.acts[num_layers(model) - 1]
    assert act.shape[0] == 1 and act.shape[-1] == hidden_size(model)


def test_steerer_changes_logits_and_cleans_up():
    tok, model = _load()
    ids = tok("the cat sat", return_tensors="pt")
    L = num_layers(model) - 1
    with torch.no_grad():
        base = model(**ids).logits[:, -1, :]
    torch.manual_seed(0)
    vec = torch.randn(hidden_size(model)) * 5.0          # non-uniform: survives final norm
    with torch.no_grad(), Steerer(model, {L: vec}):
        steered = model(**ids).logits[:, -1, :]
    assert (steered - base).abs().max() > 1e-3
    # hooks removed on exit -> forward is back to baseline
    with torch.no_grad():
        again = model(**ids).logits[:, -1, :]
    assert torch.allclose(again, base)


def test_zero_vector_is_a_noop():
    tok, model = _load()
    ids = tok("hello", return_tensors="pt")
    L = num_layers(model) - 1
    with torch.no_grad():
        base = model(**ids).logits
    with torch.no_grad(), Steerer(model, {L: torch.zeros(hidden_size(model))}):
        z = model(**ids).logits
    assert torch.allclose(base, z, atol=1e-5)
