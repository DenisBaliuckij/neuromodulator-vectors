"""The H3 trick-question probe is well-formed."""
from transformers import AutoTokenizer

from nmvec import data_h3

MODEL = "sshleifer/tiny-gpt2"


def _tok():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def test_careful_pairs_present():
    tok = _tok()
    pos, neg = data_h3.careful_pairs(tok)
    assert len(pos) == len(neg) >= 10


def test_trick_items_well_formed():
    tok = _tok()
    items = data_h3.trick_items(tok)
    assert len(items) >= 15
    for it in items:
        assert it["answer"] in it["letters"]
        assert len(it["letters"]) == 4
        assert "Answer with only the letter." in it["prompt"]


def test_correct_answer_balanced_across_letters():
    # the generated items must spread the correct letter across A-D (no position
    # confound), even though the raw TRICK_ITEMS put it mostly on B
    from collections import Counter
    tok = _tok()
    c = Counter(it["answer"] for it in data_h3.trick_items(tok))
    assert set(c) == {"A", "B", "C", "D"}
    assert max(c.values()) - min(c.values()) <= 1      # near-uniform
