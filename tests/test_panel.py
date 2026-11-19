"""The neuromodulator panel axes are well-formed and balanced."""
from transformers import AutoTokenizer

from nmvec import data_panel

MODEL = "sshleifer/tiny-gpt2"


def _tok():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def test_axes_registry_complete():
    assert set(data_panel.AXES) == {"caution", "patience", "exploration", "reward"}
    for name, spec in data_panel.AXES.items():
        assert callable(spec["pairs"]) and callable(spec["items"])
        assert spec["neuromodulator"] and isinstance(spec["best_layer"], int)


def test_each_axis_pairs_and_items_balanced():
    tok = _tok()
    for name, spec in data_panel.AXES.items():
        pos, neg = spec["pairs"](tok)
        assert len(pos) == len(neg) >= 8          # enough contrast for a stable vector
        items = spec["items"](tok)
        assert len(items) >= 10
        a = sum(1 for it in items if it["target_letter"] == "A")
        assert abs(a - len(items) / 2) <= 1       # target pole balanced across A/B
        for it in items:
            assert it["target_letter"] in ("A", "B")
            assert "Option A:" in it["prompt"] and "Option B:" in it["prompt"]


def test_patience_is_parameterized_for_power():
    tok = _tok()
    items = data_panel.patience_items(tok)
    assert len(items) >= 40                        # swept specs -> many items
    for it in items:
        assert it["meta"]["later"] > it["meta"]["now"]
        assert str(it["meta"]["later"]) in it["prompt"]


def test_exploration_and_reward_parameterized_for_power():
    tok = _tok()
    expl = data_panel.exploration_items(tok)
    rew = data_panel.reward_items(tok)
    assert len(expl) >= 24 and len(rew) >= 20      # parameterized, not the old 12
    for it in expl:
        assert str(it["meta"]["avg"]) in it["prompt"]
    for it in rew:
        assert str(it["meta"]["amt"]) in it["prompt"]
        assert it["meta"]["cost"] == int(round(it["meta"]["amt"] * it["meta"]["ratio"] / 10)) * 10
