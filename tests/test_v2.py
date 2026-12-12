"""Tests for the reviewer fixes (2026-12-09) and the protocol-v2 machinery."""
import csv
import json
import os
import re
import subprocess
import sys

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nmvec import confirm as C
from nmvec import data_graded, data_panel, data_v2
from nmvec.evalv2 import LONG_FIELDS, Evaluator, LongLog
from nmvec.runmeta import resolve_revision, write_sha256sums
from nmvec.score import pole_readout, readout_batch
from nmvec.stats import bootstrap_ci, holm, mcnemar, signflip_p
from nmvec.vectors import NormMatchError, check_added_match, random_controls, vector_sha256

MODEL = "sshleifer/tiny-gpt2"
ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return tok, model


# --- fix 3: revision pinning --------------------------------------------------

def test_revision_must_be_full_commit_hash():
    assert resolve_revision("Qwen/Qwen2.5-7B-Instruct").startswith("a09a3545")
    with pytest.raises(ValueError):
        resolve_revision("x/y", "main")
    with pytest.raises(ValueError):
        resolve_revision("x/y", "a09a354")
    with pytest.raises(ValueError):
        resolve_revision("unknown/model")


def test_no_unpinned_from_pretrained_in_v2_code():
    for p in ("experiments/_common.py", "experiments/confirm_v2.py", "experiments/run_layersweep.py",
              "experiments/run_confirm_sweep.py"):
        src = open(os.path.join(ROOT, p), encoding="utf-8").read()
        assert "from_pretrained(" not in src, p      # all loading goes through load_pinned


# --- fix 5: norm-match after dtype cast ------------------------------------------

def test_random_controls_norm_matched_after_bf16_cast():
    real = torch.randn(896, generator=torch.Generator().manual_seed(987654)) * 37.0
    rnds, checks = random_controls(real, [0, 1, 2, 3, 4], torch.bfloat16)
    assert len(rnds) == 5 and len(checks) == 5
    for c in checks:
        assert c["rel_diff_cast"] < 5e-3
        assert abs(c["cos_with_real"]) < 0.2
    assert len({c["sha256_cast"] for c in checks}) == 5          # independent directions
    rep = check_added_match(real, rnds[0], C.ALPHA_GRID, torch.bfloat16)
    assert set(rep) == {repr(a) for a in C.ALPHA_GRID}


def test_norm_mismatch_is_detected():
    real = torch.ones(64)
    with pytest.raises(NormMatchError):
        check_added_match(real, real * 1.1, [1.0], torch.bfloat16)


def test_vector_hash_is_deterministic_and_dtype_aware():
    v = torch.arange(10, dtype=torch.float32)
    assert vector_sha256(v) == vector_sha256(v.clone())
    assert vector_sha256(v) != vector_sha256(v.to(torch.bfloat16))


# --- fix 4: full-precision readout, tie policy, argmax ---------------------------

def test_readout_logs_scores_argmax_and_mass():
    tok, model = _load()
    rs = readout_batch(model, tok, ["Pick one.\nAnswer A or B:", "Choose:\nA or B?"])
    for r in rs:
        assert set(r["score"]) == {"A", "B"}
        assert 0.0 <= r["letter_mass"] <= 1.0
        assert isinstance(r["argmax_id"], int)
        for l in "AB":   # logsumexp over spellings >= every single spelling
            assert r["score"][l] >= max(r["variant_logits"][l].values()) - 1e-9


def test_tie_policy():
    tie = pole_readout({"score": {"A": 1.0, "B": 1.0}}, "A")
    assert tie["choice"] == "tie" and tie["choice_ind"] == 0.5 and tie["p_target"] == 0.5
    win = pole_readout({"score": {"A": 0.0, "B": 3.0}}, "B")
    assert win["choice"] == "target" and win["margin"] == 3.0 and win["p_target"] > 0.95
    assert mcnemar([0, 0.5, 1], [1, 1, 0]) == (1, 1, 1.0)     # the tie is dropped


# --- fix 1: every row logged -----------------------------------------------------

def test_evaluator_logs_every_row_full_precision(tmp_path):
    tok, model = _load()
    sc = data_v2.build_splits()["axes"]["caution"]["validation"][:3]
    items = data_v2.render_items(tok, sc)
    log = LongLog(str(tmp_path / "rows.csv"))
    ev = Evaluator(model, tok, model_id=MODEL, revision="0" * 40, run_id="t", device="cpu",
                   dtype=torch.float32, log=log, batch=4)
    vec = torch.randn(model.config.n_embd)
    rnds, _ = random_controls(vec, [0, 1], torch.float32)
    ev.run(items, axis="caution", item_set="v2", split="validation", condition="baseline")
    for a in (-1.0, 1.0):
        ev.run(items, axis="caution", item_set="v2", split="validation", condition="real", layer=1, vec=vec, alpha=a)
        for s in rnds:
            ev.run(items, axis="caution", item_set="v2", split="validation", condition="random",
                   layer=1, vec=rnds[s], alpha=a, seed=s)
    log.close()
    rows = list(csv.DictReader(open(tmp_path / "rows.csv", encoding="utf-8")))
    assert list(rows[0]) == LONG_FIELDS
    assert len(rows) == len(items) * (1 + 2 * (1 + 2))
    assert {r["seed"] for r in rows if r["condition"] == "random"} == {"0", "1"}
    m = float(rows[0]["score_A"]) - float(rows[0]["score_B"])
    assert float(rows[0]["margin"]) == m if rows[0]["target_letter"] == "A" else -m   # exact, not rounded


# --- fix 2: exploration items ---------------------------------------------------

def _option_texts(prompt):
    return re.findall(r"Option [AB]: (.*)\.", prompt)


def test_exploration_items_have_no_letters_inside_and_both_orderings():
    tok, _ = _load()
    items = data_panel.exploration_items(tok)
    by_sc = {}
    for it in items:
        body_and_opts = it["prompt"].split("Which option")[0]
        cleaned = re.sub(r"Option [AB]:", "", body_and_opts)
        assert not re.search(r"\boption [AB]\b", cleaned, flags=re.I), it["prompt"]
        by_sc.setdefault(it["scenario_id"], []).append(it)
    for sc, its in by_sc.items():
        assert sorted(i["perm"] for i in its) == [0, 1]
        assert {i["target_letter"] for i in its} == {"A", "B"}
        o0, o1 = _option_texts(its[0]["prompt"]), _option_texts(its[1]["prompt"])
        assert o0 == o1[::-1]                                   # same options, swapped


# --- v2 splits ---------------------------------------------------------------------

def test_splits_disjoint_and_sized():
    s = data_v2.build_splits()
    for ax, d in s["axes"].items():
        assert {k: len(v) for k, v in d.items()} == data_v2.DEFAULT_SIZES
        groups = {k: {x["group"] for x in v} for k, v in d.items()}
        bodies = {k: {x["body"] for x in v} for k, v in d.items()}
        for a, b in (("extract", "validation"), ("extract", "test"), ("validation", "test")):
            assert not groups[a] & groups[b]
            assert not bodies[a] & bodies[b]
    assert {k: len(v) for k, v in s["retention"].items()} == data_v2.RETENTION_SIZES
    vq = {r["question"] for r in s["retention"]["validation"]}
    assert not vq & {r["question"] for r in s["retention"]["test"]}
    xq = {r["question"] for r in data_v2.exploratory_retention()}
    assert not xq & (vq | {r["question"] for r in s["retention"]["test"]})


def test_no_exploratory_parameter_values_reused():
    assert not set(data_v2.CAUTION_PROBS) & set(data_graded.GAMBLE_PROBS + data_graded.RISKY_PROBS)
    assert not set(data_v2.CAUTION_PRIZES) & set(data_graded.GAMBLE_PRIZES + data_graded.RISKY_PRIZES)
    assert not set(data_v2.EXPLORE_TRIES) & set(data_panel.EXPLORE_TRIES)


def test_v2_items_both_orderings_and_no_letter_refs():
    tok, _ = _load()
    s = data_v2.build_splits()
    for ax in ("caution", "exploration"):
        items = data_v2.render_items(tok, s["axes"][ax]["validation"])
        assert len(items) == 2 * len(s["axes"][ax]["validation"])
        for sc in s["axes"][ax]["validation"]:
            for t in (sc["body"], sc["target_option"], sc["other_option"]):
                assert not re.search(r"\b(option )?[AB]\b", t), t


def test_committed_splits_file_matches_generator():
    path = os.path.join(ROOT, "splits", "splits_v2.json")
    with open(path, encoding="utf-8") as f:
        assert json.load(f) == json.loads(json.dumps(data_v2.build_splits()))


# --- statistics / decision rule -------------------------------------------------------

def test_signflip_exact_and_directional():
    assert signflip_p([1, 1, 1, 1], "greater") == 1 / 16
    assert signflip_p([-1, -1, -1, -1], "greater") == 1.0
    assert signflip_p([1, 1, 1, 1], "two-sided") == 2 / 16


def test_holm_step_down():
    r = holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)
    assert r["a"]["reject"] and not r["c"]["reject"] and not r["b"]["reject"]
    assert r["a"]["p_holm"] == pytest.approx(0.03)
    assert r["c"]["p_holm"] == pytest.approx(0.06)
    assert r["b"]["p_holm"] == pytest.approx(0.06)


def test_bootstrap_ci_contains_mean():
    lo, hi = bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5], n_boot=2000)
    assert lo <= 0.3 <= hi


def test_selection_rule_excludes_degradation_and_breaks_ties():
    cands = [
        {"layer": 10, "alpha": 1.5, "delta_vs_random": 0.40, "delta_vs_baseline": 0.5, "retention_drop": 0.30, "letter_mass": 0.9},
        {"layer": 12, "alpha": -1.0, "delta_vs_random": -0.25, "delta_vs_baseline": -0.3, "retention_drop": 0.02, "letter_mass": 0.9},
        {"layer": 8, "alpha": 0.5, "delta_vs_random": 0.25, "delta_vs_baseline": 0.3, "retention_drop": 0.0, "letter_mass": 0.9},
        {"layer": 6, "alpha": 1.0, "delta_vs_random": 0.30, "delta_vs_baseline": 0.4, "retention_drop": 0.0, "letter_mass": 0.2},
    ]
    sel = C.select_candidate(cands)["selected"]
    assert (sel["layer"], sel["alpha"], sel["pole"]) == (8, 0.5, "named")   # tie on 0.25 -> smaller |alpha|


def test_selection_rule_rejects_random_only_movement():
    # the case that occurred on validation: random moves a lot, real barely moves
    cands = [
        {"layer": 14, "alpha": -0.5, "delta_vs_random": -0.47, "delta_vs_baseline": -0.06, "retention_drop": 0.0, "letter_mass": 1.0},
        {"layer": 18, "alpha": 0.5, "delta_vs_random": 0.45, "delta_vs_baseline": 0.53, "retention_drop": 0.02, "letter_mass": 1.0},
    ]
    sel = C.select_candidate(cands)["selected"]
    assert (sel["layer"], sel["alpha"], sel["pole"]) == (18, 0.5, "named")
    only_random = [dict(cands[0], delta_vs_baseline=0.05)]       # opposite signs -> score < 0
    assert C.select_candidate(only_random)["selected"] is None


def test_decision_requires_all_three_and_margin():
    tests = {"t:x.vs_baseline": {"p": 1e-6}, "t:x.vs_random": {"p": 1e-6},
             "t:x.retention_noninferior": {"p": 0.5}}
    d = C.decide(tests, {"t:x": {"margin_ratio_ok": True}})
    assert d["verdict"]["t:x"]["label"] == "not demonstrated"


def test_sha256sums_written(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("y")
    p = write_sha256sums(str(tmp_path))
    lines = open(p).read().splitlines()
    assert [l.split("  ")[1] for l in lines] == ["./a.txt", "./sub/b.txt"]


def test_test_stage_refuses_without_signoff(tmp_path):
    env = dict(os.environ, NMVEC_FROZEN=str(tmp_path / "frozen_config.json"), PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "confirm_v2.py"), "test"],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "REFUSED" in r.stderr
    (tmp_path / "frozen_config.json").write_text(json.dumps({"signed_off_by": "", "signed_off_on": ""}))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "confirm_v2.py"), "test"],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "sign-off" in r.stderr


def test_last_token_head_equals_full_forward_logits():
    tok, model = _load()
    prompts = ["Pick one.\nAnswer A or B:", "Choose quickly between the two:\nA or B?"]
    rs = readout_batch(model, tok, prompts)
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.no_grad():
        full = model(**enc).logits
    last = enc["attention_mask"].sum(1) - 1
    for b, r in enumerate(rs):
        row = full[b, last[b]]
        assert r["argmax_id"] == int(row.argmax())
        for l in "AB":
            for i, v in r["variant_logits"][l].items():
                assert abs(v - float(row[int(i)])) < 1e-4
