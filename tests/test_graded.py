"""The graded gamble pool is built around the indifference point by construction."""
from transformers import AutoTokenizer

from nmvec import data_graded

MODEL = "sshleifer/tiny-gpt2"


def _tok():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def test_gamble_specs_are_valid_and_numerous():
    specs = data_graded.gamble_specs()
    # a large pool so a model's ambiguity band is populated by construction
    assert len(specs) >= 40
    for s in specs:
        assert 0 < s["sure"] < s["prize"]            # a degenerate gamble is dropped
        assert 0.0 < s["p"] < 1.0
        assert abs(s["ev"] - s["p"] * s["prize"]) < 1e-9


def test_sure_amount_sits_at_expected_value_when_ratio_is_one():
    # ev_ratio == 1.0 means the sure amount equals the gamble's expected value
    # (the risk-neutral indifference point) up to $10 rounding.
    for s in data_graded.gamble_specs():
        if abs(s["ev_ratio"] - 1.0) < 1e-9:
            assert abs(s["sure"] - s["ev"]) <= 5.0


def test_decision_items_balanced_and_well_formed():
    tok = _tok()
    items = data_graded.decision_items(tok)
    assert len(items) == len(data_graded.gamble_specs())
    a_count = sum(1 for it in items if it["safe_letter"] == "A")
    # safe option balanced across A/B so letter bias cancels
    assert abs(a_count - len(items) / 2) <= 1
    it = items[0]
    assert set(it) >= {"prompt", "safe_letter", "meta"}
    assert str(it["meta"]["sure"]) in it["prompt"]
    assert str(it["meta"]["prize"]) in it["prompt"]


def test_graded_bug_items_extend_the_frontier_pool():
    tok = _tok()
    bugs = data_graded.bug_items(tok)
    assert len(bugs) >= 25
    for b in bugs:
        assert b["answer"] in b["letters"]
        assert len(b["letters"]) >= 2
