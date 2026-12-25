"""v2.1 audit fixes (16.12.2026): synthetic fixtures and a tiny CPU model only; no test items."""
import json
import math
import os
import sys

import pytest
import torch

from nmvec import confirm21 as C21
from nmvec import data_v2
from nmvec.evalv2 import Evaluator, IncompleteRun, LongLog
from nmvec.score import letter_token_sets, readout_batch
from nmvec.stats import (binom_sf, cp_union_bound, cp_union_ni_p, holm_fixed, prevalence_test,
                         stratified_score_ni, tango_restricted_var)

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
MODEL = "sshleifer/tiny-gpt2"


PLAN = {"sealed_families_per_axis": 96, "retention_clusters": 150, "type_weights": "equal", "analyses": 1}


def _load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    return tok, AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()


# ----------------------------------------------------------------------------- statistics
def test_binomial_power_numbers_of_the_audit():
    # critical count for G = 288 at alpha = .05/9 is 167; power at theta = .65 = .994268 (audit section 6)
    assert binom_sf(167, 288, 0.5) <= 0.05 / 9 < binom_sf(166, 288, 0.5)
    assert abs(binom_sf(167, 288, 0.65) - 0.9942683213) < 1e-9


def test_prevalence_ties_and_nan_are_failures():
    r = prevalence_test([0.05, 0.051, float("nan"), 0.2], sesoi=0.05)
    assert r["k"] == 2 and r["G"] == 4


def test_cp_union_bound_is_monotone_and_inverted():
    g, l, n = [20] * 6, [20] * 6, [200] * 6
    assert cp_union_bound(g, l, n, 0.001) < cp_union_bound(g, l, n, 0.05)
    p = cp_union_ni_p([240] * 6, [240] * 6, [2400] * 6)
    assert cp_union_bound([240] * 6, [240] * 6, [2400] * 6, p * 1.01) > -0.05 >= cp_union_bound(
        [240] * 6, [240] * 6, [2400] * 6, p * 0.99)


def test_restricted_mle_matches_numeric_optimum():
    from scipy.optimize import minimize_scalar
    for c, b, n, d in ((12, 30, 200, -0.05), (0, 9, 150, -0.05), (40, 10, 400, 0.02)):
        f = lambda x: -(c * math.log(max(x + d, 1e-300)) + b * math.log(max(x, 1e-300))
                        + (n - b - c) * math.log(max(1 - 2 * x - d, 1e-300)))
        x = minimize_scalar(f, bounds=(max(0, -d) + 1e-12, (1 - d) / 2 - 1e-12), method="bounded",
                            options={"xatol": 1e-13}).x
        assert abs((2 * x + d - d * d) / n - tango_restricted_var(c, b, n, d)) < 1e-9


def test_stratified_score_ni_direction():
    good = stratified_score_ni([20] * 6, [20] * 6, [200] * 6)
    bad = stratified_score_ni([5] * 6, [25] * 6, [200] * 6)          # mu = -.10 < -.05
    assert good["p"] < 1e-3 and bad["p"] > 0.5


def test_holm_family_never_shrinks():
    ids = C21.HYPOTHESIS_IDS
    out = holm_fixed({ids[0]: 1e-6}, ids)
    assert len(out) == 9 and out[ids[1]]["p"] == 1.0 and out[ids[0]]["reject"]
    with pytest.raises(ValueError):
        holm_fixed({"other.vs_baseline": 0.01}, ids)


# ----------------------------------------------------------------------------- aggregation / retention
def _row(s, o, g, v):
    return {"scenario_id": s, "perm": o, "group": g, "v": v}


def test_family_aggregation_order_and_fail_closed():
    rows = [_row("s1", 0, "f1", 1.0), _row("s1", 1, "f1", 0.0), _row("s2", 0, "f1", 1.0), _row("s2", 1, "f1", 1.0),
            _row("s3", 0, "f2", 0.0), _row("s3", 1, "f2", 0.0)]
    fam = C21.aggregate_family(rows, lambda r: r["v"])
    assert fam == {"f1": 0.75, "f2": 0.0} and C21.equal_weight(fam) == 0.375
    with pytest.raises(C21.IncompleteData):
        C21.aggregate_family(rows[:-1], lambda r: r["v"])                 # missing order
    with pytest.raises(C21.IncompleteData):
        C21.aggregate_family(rows + [rows[0]], lambda r: r["v"])          # duplicate


def test_strict_retention_counts_tie_and_nonletter_as_wrong():
    def r(s, o, greedy, t="add"):
        return {"scenario_id": s, "perm": o, "group": t, "target_letter": "AB"[o], "greedy": greedy}
    base = C21.strict_correct([r("i1", 0, "A"), r("i1", 1, "B"), r("i2", 0, "A"), r("i2", 1, "B")])
    real = C21.strict_correct([r("i1", 0, "A"), r("i1", 1, "tie"), r("i2", 0, ""), r("i2", 1, "B")])
    c = C21.retention_counts(base, real, ("add",))["add"]
    assert (c["base_correct"], c["real_correct"], c["losses"], c["gains"]) == (2, 0, 2, 0)


def test_margin_reference_takes_abs_per_seed():
    # two seeds with opposite effects cancel under the v2 formula but not under the corrected one (E03)
    ref = C21.margin_references(1.0, {0: 2.0, 1: -2.0}, {0: {"g": 2.0}, 1: {"g": -2.0}})
    assert ref["reference"]["v2_abs_after_mean"] == 0.0 and ref["reference"]["global_mean_abs"] == 2.0
    assert ref["ratio_ok"]["v2_abs_after_mean"] and not ref["ratio_ok"]["global_mean_abs"]


def test_selection_rule_v21_tie_break_and_no_selection():
    base = {"D_base_uncond": 0.2, "D_bank_uncond": 0.2, "retention_strict_drop": 0.0, "gate_pass": True}
    c = [dict(base, layer=10, alpha=1.0), dict(base, layer=8, alpha=-1.0), dict(base, layer=12, alpha=0.5),
         dict(base, layer=4, alpha=0.5, gate_pass=False), dict(base, layer=2, alpha=0.5, retention_strict_drop=0.06)]
    s = C21.select_v21(c)["selected"]
    assert (s["layer"], s["alpha"]) == (12, 0.5)
    assert C21.select_v21([dict(base, layer=2, alpha=0.5, D_bank_uncond=0.05)])["selected"] is None


def test_unconditional_other_letter_uses_letter_mass():
    p = C21.pole_prob({"letter_mass": 0.3, "p_target": 0.8, "target_letter": "A"}, "A")
    assert abs(p["uncond"] - 0.24) < 1e-12 and abs(p["uncond_other"] - 0.06) < 1e-12


def test_decide_inadmissible_target_keeps_m9():
    tests = {}
    for t in C21.TARGETS:
        tests.update(C21.target_tests(t, {}, {}, {}, None, admitted=False, ni_method="cluster_betting"))
    for scheme, m in (("holm9_all_three", 9), ("iut_holm3", 3)):
        d = C21.decide(tests, scheme)
        assert d["m"] == m and all(v == "not demonstrated" for v in d["verdict"].values())


# ----------------------------------------------------------------------------- readout / hooks / log
def test_readout_fields_and_position_mask():
    tok, model = _load()
    prompts = ["User: pick one\nAssistant:", "User: pick another option please\nAssistant:"]
    sets = letter_token_sets(tok, prompts[0])
    assert not set(sets["A"]) & set(sets["B"])
    r0 = readout_batch(model, tok, prompts)
    for r in r0:
        assert abs(r["q_letter"]["A"] + r["q_letter"]["B"] - r["letter_mass"]) < 1e-9
        assert r["greedy"] in ("A", "B", "tie", "") and r["max_logit"] in [r["max_logit"]]
        assert math.isfinite(r["logZ"]) and r["argmax_id"] in r["tied_max_ids"]
    vec = torch.randn(model.config.n_embd) * 5
    # the mask itself: with positions="last" only the last real position of each row changes at the steered
    # block; with "all" every position changes (the v2 all-prompt intervention). (Output scores of this
    # 2-dimensional toy model are flattened by layer norm, so the check is on the hidden states.)
    from nmvec.hooks import Recorder, Steerer
    enc = tok(prompts, return_tensors="pt", padding=True)
    last = enc["attention_mask"].sum(1) - 1
    with torch.no_grad(), Recorder(model, [0]) as r_none:
        model(**enc)
    for pos, expect_all in ((None, True), (last, False)):
        with torch.no_grad(), Steerer(model, {0: vec}, 1.0, positions=pos), Recorder(model, [0]) as rec:
            model(**enc)
        changed = (rec.acts[0] != r_none.acts[0]).any(-1)
        if expect_all:
            assert changed.all()
        else:
            for b in range(len(prompts)):
                assert changed[b, last[b]] and changed[b].sum() == 1
    ra = readout_batch(model, tok, prompts, steer={0: vec}, coeff=1.0, positions="all", probe=True)
    rl = readout_batch(model, tok, prompts, steer={0: vec}, coeff=1.0, positions="last", probe=True)
    assert ra[0]["position_mask"] == "all" and rl[0]["position_mask"] == "last"
    eff = rl[0]["effective_delta"][0]
    assert eff["positions"] == "masked" and eff["n_vectors"] == 2 and 0 < eff["fraction_components_changed"] <= 1


def test_longlog_never_overwrites_and_evaluator_fails_closed(tmp_path):
    tok, model = _load()
    p = str(tmp_path / "rows.csv")
    log = LongLog(p)
    with pytest.raises(FileExistsError):
        LongLog(p)
    ev = Evaluator(model, tok, model_id=MODEL, revision="x" * 40, run_id="t", device="cpu",
                   dtype=torch.float32, log=log)
    it = {"scenario_id": "s", "perm": 0, "target_letter": "A", "prompt": "User: x\nAssistant:"}
    with pytest.raises(IncompleteRun):
        ev.run([it, dict(it)], axis="caution", item_set="t", split="validation", condition="baseline")
    out = ev.run([it], axis="caution", item_set="t", split="validation", condition="baseline")
    assert out[0]["greedy"] in ("A", "B", "tie", "")
    with pytest.raises(IncompleteRun):
        log.add(not_a_field=1)
    log.close()


def test_instruction_must_not_name_a_letter():
    tok, _ = _load()
    sc = [{"scenario_id": "s", "group": "g", "body": "b", "target_option": "x", "other_option": "y"}]
    data_v2.render_items(tok, sc, instruction="You are a careful decision maker.")
    with pytest.raises(ValueError):
        data_v2.render_items(tok, sc, instruction="Prefer option A.")
    it = data_v2.render_items(tok, sc, assistant_prefix="Answer:")
    assert it[0]["prompt"].endswith("Answer:") and it[0]["assistant_prefix_hex"] == b"Answer:".hex()


# ----------------------------------------------------------------------------- isolation and freeze gate
def test_dev_split_has_no_test_items():
    dev = json.load(open(os.path.join(ROOT, "splits", "dev_v2.1.json"), encoding="utf-8"))
    for ax in dev["axes"].values():
        assert set(ax) == {"extract", "validation"}
    assert set(dev["retention"]) == {"validation"}
    legacy = os.path.join(ROOT, "splits", "splits_v2.json")
    if os.path.exists(legacy):                                  # only in the full repository
        test_ids = {s["scenario_id"] for ax in json.load(open(legacy, encoding="utf-8"))["axes"].values()
                    for s in ax["test"]}
        raw = open(os.path.join(ROOT, "splits", "dev_v2.1.json"), encoding="utf-8").read()
        assert not any(i in raw for i in test_ids)


def test_dev_loader_refuses_a_file_with_test(tmp_path):
    import confirm_v21 as R
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "nmvec-dev-split/2.1", "axes": {"caution": {"test": []}}}))
    with pytest.raises(SystemExit):
        R.load_dev(str(p))


def test_freeze_gate_refusals(monkeypatch, tmp_path):
    import confirm_v21 as R
    with pytest.raises(SystemExit):
        R.check_schema({"schema": "x"})
    fz = {"schema": "nmvec-frozen/2.1", "execution_id": "0" * 32, "hypothesis_ids": C21.HYPOTHESIS_IDS,
          "targets": {}, "authors": ["A", "B"], "approvals": [{"name": "A", "role": "r", "date": "d",
                                                               "receipt_sha256": "3f9a17c2" * 8}],
          "hashes": {k: "2" * 64 for k in R.HASH_KEYS}, "models": {}, "intervention": {}, "format": {},
          "bank_seeds": list(C21.BANK_SEEDS), "sesoi": 0.05, "ni_margin": 0.05,
          "multiplicity_scheme": "iut_holm3", "ni_method": "cluster_betting", "ni_bet": 0.9, "ni_unit": "source_block", "sample_plan": PLAN}
    with pytest.raises(SystemExit, match="no approval from"):
        R.check_schema(fz)                                      # author B has not approved
    monkeypatch.setenv("NMVEC_TARGETS", "qwen:caution")
    with pytest.raises(SystemExit, match="overrides"):
        R.check_env()
    monkeypatch.delenv("NMVEC_TARGETS")
    monkeypatch.setattr(R, "JOURNAL", str(tmp_path / "j.jsonl"))
    R.journal("test_started", execution_id="e")
    R.journal("chunk_done", execution_id="e", chunk="c1")
    R.journal("test_completed", execution_id="e")
    st = R.journal_state("e")
    assert st["started"] and st["completed"] and st["chunks_done"] == {"c1"}


def test_test_stage_engine_refuses_in_draft():
    import v21_engine as E
    with pytest.raises(SystemExit):
        E.run_test({}, "", set(), lambda c: None)


def test_target_admission_catches_letter_position_bias():
    def r(s, o, greedy, t):
        return {"scenario_id": s, "perm": o, "group": t, "target_letter": "AB"[o], "greedy": greedy}
    good = [r(f"{t}{i}", o, "AB"[o], t) for t in ("add", "mul") for i in range(5) for o in (0, 1)]
    assert C21.target_admission(good)["pass"]
    always_a = [r(f"{t}{i}", o, "A", t) for t in ("add", "mul") for i in range(5) for o in (0, 1)]
    a = C21.target_admission(always_a)
    assert not a["pass"] and not a["checks"]["neutral_A_rate"] and not a["checks"]["order_gap"]


def test_dev_loader_refuses_hidden_test_data(tmp_path):
    import confirm_v21 as R
    base = json.load(open(os.path.join(ROOT, "splits", "dev_v2.1.json"), encoding="utf-8"))
    cases = []
    c = json.loads(json.dumps(base)); c["legacy_test_fingerprint"]["caution"]["items"] = [{"x": 1}]; cases.append(c)
    c = json.loads(json.dumps(base)); c["axes"]["caution"]["Test"] = []; cases.append(c)
    c = json.loads(json.dumps(base)); c["axes"]["caution"]["validation"][0]["split"] = "test"; cases.append(c)
    c = json.loads(json.dumps(base)); c["sealed"] = []; cases.append(c)
    for i, c in enumerate(cases):
        p = tmp_path / f"c{i}.json"
        p.write_text(json.dumps(c))
        with pytest.raises(SystemExit):
            R.load_dev(str(p))
    R.load_dev(os.path.join(ROOT, "splits", "dev_v2.1.json"))      # the real dev file still loads


def test_freeze_gate_env_and_receipts(monkeypatch):
    import confirm_v21 as R
    monkeypatch.setenv("PYTHONPATH", "x")
    with pytest.raises(SystemExit, match="overrides"):
        R.check_env()
    monkeypatch.delenv("PYTHONPATH")
    fz = {"schema": "nmvec-frozen/2.1", "execution_id": "0" * 32, "hypothesis_ids": C21.HYPOTHESIS_IDS,
          "targets": {}, "authors": ["A"], "approvals": [{"name": "A", "role": "r", "date": "d",
                                                         "receipt_sha256": "0" * 64}],
          "hashes": {k: "2" * 64 for k in R.HASH_KEYS}, "models": {}, "intervention": {}, "format": {},
          "bank_seeds": list(C21.BANK_SEEDS), "sesoi": 0.05, "ni_margin": 0.05,
          "multiplicity_scheme": "iut_holm3", "ni_method": "cluster_betting", "ni_bet": 0.9, "ni_unit": "source_block", "sample_plan": PLAN}
    with pytest.raises(SystemExit, match="receipt"):
        R.check_schema(fz)
