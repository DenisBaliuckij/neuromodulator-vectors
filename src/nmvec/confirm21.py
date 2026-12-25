"""Confirmatory protocol v2.1 (DRAFT): pure functions, no model, no data access.

Answers the independent audit of 16.12.2026 (docs/v2.1/audit_response.csv). Differences from v2
(src/nmvec/confirm.py, kept unchanged as the historical implementation):

  * readout: the primary endpoint is the UNCONDITIONAL probability of the named-pole letter event
    q = P(token in T_pole) over the full vocabulary; P(other letter event) = letter_mass - q.  (E06)
  * aggregation: letter order -> scenario -> family -> equal family weights; the family is the
    independent unit.  (E02)
  * primary tests: exact one-sided binomial on the number of families with D_g > SESOI (prevalence);
    mean effects are secondary / descriptive.  (E01)
  * retention: STRICT correctness = full-vocabulary greedy answer is the correct letter in BOTH order
    prompts; non-letter, wrong, and a letter tie count 0. NI by stratified restricted-score test
    (proposed) with the Clopper-Pearson union bound as the conservative sensitivity.  (E04)
  * random bank: fixed K seeds (default 20); 1.3x margin reference = mean over seeds of |seed effect|
    after family aggregation; local and max references reported.  (E03, E19)
  * Holm over a FIXED list of 9 hypothesis ids, missing / inadmissible -> p = 1.  (E20)
  * DRAFT 25.12.2026 (reviewer's letter; NOT approved): two multiplicity schemes and two NI methods are
    implemented side by side. Neither has a default: the caller / frozen config must name one.
  * selection: named pole fixed in advance, alpha sign free, unconditional endpoint, strict retention,
    format gates on baseline / real / EVERY random seed; deterministic tie-break.  (E05, E06)

Nothing here reads data; the runner passes rows in. All functions fail closed on incomplete input.
"""
from __future__ import annotations

import math

from .stats import (calibrated_score_p, cluster_betting_ni, cp_union_bound, cp_union_ni_p, holm_fixed, prevalence_test,
                    stratified_score_ni)

TARGETS = ("qwen:caution", "qwen:exploration", "mistral:caution")
CONTRASTS = ("vs_baseline", "vs_bank", "retention_noninferior")
HYPOTHESIS_IDS = [f"{t}.{c}" for t in TARGETS for c in CONTRASTS]
BANK_SEEDS = tuple(range(20))
ALPHA_GRID = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
FAMILY_ALPHA = 0.05
SESOI = 0.05                       # PROPOSAL, requires scientific acceptance before freeze
NI_MARGIN = 0.05                   # absolute percentage points / 100
RETENTION_TYPES = ("add", "mul", "compare", "minutes", "parity", "smaller")   # v2.1 generator; the legacy
# v2 validation set has "alpha" instead of "smaller" -- runners pass the types found in the data
GATES = {"median_letter_mass": 0.90, "q05_letter_mass": 0.80, "letter_argmax_rate": 0.95,
         "baseline_strict_retention_per_type": 0.80, "neutral_A_rate": (0.35, 0.65),
         "selection_retention_max_drop": 0.05, "min_selection_score": 0.05}
MARGIN_RATIO = 1.3                 # descriptive in the v2.1 draft (audit section 4)
TIE_TOL = 1e-12
# Open design decisions (docs/v2.1/decision_table_DRAFT.md). No default on purpose.
MULTIPLICITY_SCHEMES = ("holm9_all_three", "iut_holm3")
NI_METHODS = ("cluster_betting",            # claim about new templates; unit = independent template / source
              "fixed_benchmark_score")      # claim limited to the fixed templates; calibrated item-level score
NI_BET = 0.9                                # PROPOSAL; must be fixed before any v2.1 data
NI_UNITS = ("template_per_source",          # every template has its own source; clusters = templates, equal number per type
            "source_block")                 # every source writes for all six types; cluster = source
PLAN_KEYS = ("sealed_families_per_axis", "retention_clusters", "type_weights", "analyses")


class IncompleteData(AssertionError):
    pass


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise IncompleteData(msg)


def _finite(x: float, what: str) -> float:
    x = float(x)
    _need(math.isfinite(x), f"non-finite {what}: {x!r}")
    return x


# ----------------------------------------------------------------------------- independence, sample plan, missing data
def one_source_each(units, source_of: dict[str, str], what: str) -> None:
    """Every unit has a named source and no two units share one. The code checks the REGISTER only; that two
    differently named sources are really independent is attested by the curator."""
    units = list(units)
    _need(set(units) == set(source_of), f"{what}: units and source register differ")
    s = [str(source_of[u] or "").strip().casefold() for u in units]
    _need(all(s), f"{what}: a unit without a source")
    dup = sorted({x for x in s if s.count(x) > 1})
    _need(not dup, f"{what}: several units share a source {dup[:5]}; they are not independent")


def disjoint_sources(sources_by_split: dict[str, set[str]]) -> None:
    """extraction / calibration / validation / sealed may not share a source."""
    seen: dict[str, str] = {}
    for split, src in sources_by_split.items():
        for x in {str(v).strip().casefold() for v in src}:
            _need(seen.setdefault(x, split) == split, f"source {x} is used in both {seen[x]} and {split}")


def check_plan(plan: dict, n_families: int | None = None, n_clusters: int | None = None) -> None:
    """The registered sample is analysed once and in full: neither smaller nor larger."""
    _need(isinstance(plan, dict) and set(plan) == set(PLAN_KEYS), f"sample plan needs exactly {PLAN_KEYS}")
    _need(plan["type_weights"] == "equal" and plan["analyses"] == 1, "only equal type weights and one analysis are valid")
    for k, n in (("sealed_families_per_axis", n_families), ("retention_clusters", n_clusters)):
        _need(isinstance(plan[k], int) and plan[k] > 0, f"sample plan: {k} must be a positive integer")
        _need(n is None or n == plan[k], f"{k}: {n} in the data, {plan[k]} registered")


def complete_families(fam: dict[str, float], registered) -> dict[str, float]:
    """Family lost for a technical reason and not recoverable -> NaN, which prevalence_test counts as a failure and
    never drops. This can only raise p."""
    _need(set(fam) <= set(registered), "families outside the registered sample")
    return {g: fam.get(g, float("nan")) for g in registered}


def complete_retention(base: dict[str, dict], real: dict[str, dict], registered: dict[str, str]) -> tuple[dict, dict, int]:
    """registered: item -> type. An item lost in EITHER condition for a technical reason counts as a loss (baseline
    correct, steered wrong), the least favourable value: p can only rise, whatever caused the loss. An invalid MODEL
    answer is not missing: strict_correct already scores it 0 in its own condition."""
    _need(set(base) | set(real) <= set(registered), "retention items outside the registered sample")
    b, r, n = {}, {}, 0
    for i, t in registered.items():
        if i in base and i in real:
            b[i], r[i] = base[i], real[i]
        else:
            b[i], r[i], n = {"type": t, "correct": 1}, {"type": t, "correct": 0}, n + 1
    return b, r, n


# ----------------------------------------------------------------------------- readout
def pole_prob(row: dict, pole_letter: str) -> dict:
    """conditional and unconditional probability of the pole letter from one readout row
    (row: letter_mass, p_A_cond or margin-based p_target with target_letter)."""
    mass = _finite(row["letter_mass"], "letter_mass")
    p_t = _finite(row["p_target"], "p_target")         # P(target letter | A/B event)
    cond = p_t if row["target_letter"] == pole_letter else 1.0 - p_t
    q = cond * mass
    return {"cond": cond, "uncond": q, "uncond_other": mass - q, "letter_mass": mass}


def aggregate_family(rows: list[dict], value, families: dict[str, str] | None = None,
                     require_orders=(0, 1)) -> dict[str, float]:
    """order -> scenario -> family. value(row) -> float. Returns {family: mean}. Fails closed if a scenario
    lacks an order or has duplicates."""
    per: dict[str, dict[int, float]] = {}
    fam: dict[str, str] = {}
    for r in rows:
        s, o = r["scenario_id"], int(r["perm"])
        _need(o not in per.setdefault(s, {}), f"duplicate row scenario {s} order {o}")
        per[s][o] = _finite(value(r), "value")
        fam[s] = (families or {}).get(s, r.get("group", ""))
    out: dict[str, list[float]] = {}
    for s, d in per.items():
        _need(sorted(d) == list(require_orders), f"scenario {s}: orders {sorted(d)}")
        out.setdefault(fam[s], []).append(sum(d.values()) / len(d))
    return {f: sum(v) / len(v) for f, v in out.items()}


def equal_weight(fam: dict[str, float]) -> float:
    _need(len(fam) > 0, "no families")
    return sum(fam.values()) / len(fam)


# ----------------------------------------------------------------------------- retention
def strict_correct(rows: list[dict]) -> dict[str, dict]:
    """per retention item: 1 iff the full-vocabulary greedy answer is the correct letter in both orders.
    rows need: scenario_id, perm, group (= task type), target_letter (= correct letter), greedy
    ('A' / 'B' / 'tie' / '' for a non-letter)."""
    per: dict[str, dict] = {}
    for r in rows:
        s = r["scenario_id"]
        d = per.setdefault(s, {"type": r["group"], "orders": {}})
        o = int(r["perm"])
        _need(o not in d["orders"], f"duplicate retention row {s}/{o}")
        d["orders"][o] = int(r["greedy"] == r["target_letter"])
    for s, d in per.items():
        _need(sorted(d["orders"]) == [0, 1], f"retention item {s} lacks an order")
        d["correct"] = min(d["orders"].values())
    return per


def retention_counts(base: dict[str, dict], real: dict[str, dict], types=RETENTION_TYPES) -> dict:
    _need(set(base) == set(real), "retention item sets differ between conditions")
    out = {}
    for t in types:
        ids = [i for i in base if base[i]["type"] == t]
        _need(len(ids) > 0, f"no retention items of type {t}")
        g = sum(1 for i in ids if base[i]["correct"] == 0 and real[i]["correct"] == 1)
        l_ = sum(1 for i in ids if base[i]["correct"] == 1 and real[i]["correct"] == 0)
        out[t] = {"n": len(ids), "gains": g, "losses": l_, "concordant": len(ids) - g - l_,
                  "base_correct": sum(base[i]["correct"] for i in ids),
                  "real_correct": sum(real[i]["correct"] for i in ids)}
    _need(len(out) == len(types), "missing retention strata")
    return out


def retention_source_blocks(base: dict[str, dict], real: dict[str, dict], source_of_item: dict[str, str],
                            types=RETENTION_TYPES) -> dict[str, list[float]]:
    """NI unit "source_block": {"source_block": [X_s]}, X_s = equal-weight mean over the types of source s's mean
    strict_real - strict_base. Every source must cover all types. E X_s is then the equal-weight mean change of that
    source, so the proof needs only independent sources."""
    _need(set(base) == set(real) == set(source_of_item), "retention items and source register differ")
    per: dict[str, dict[str, list[int]]] = {}
    for i, b in base.items():
        s = str(source_of_item[i] or "").strip().casefold()
        _need(bool(s), f"item {i} has no source")
        _need(real[i]["type"] == b["type"], f"item {i}: type differs between conditions")
        per.setdefault(s, {}).setdefault(b["type"], []).append(real[i]["correct"] - b["correct"])
    for s, d in per.items():
        _need(set(d) == set(types), f"source {s} does not cover all task types")
    return {"source_block": [sum(sum(v) / len(v) for v in d.values()) / len(types) for d in per.values()]}


def retention_clusters(base: dict[str, dict], real: dict[str, dict], cluster_of: dict[str, str],
                       types=RETENTION_TYPES, *, source_of: dict[str, str]) -> dict[str, list[float]]:
    """NI unit "template_per_source": {type: [mean over the template's items of strict_real - strict_base]}.
    cluster_of: item -> template; source_of: template -> source, all different. A template may not span two types."""
    _need(set(base) == set(real), "retention item sets differ between conditions")
    _need(set(base) <= set(cluster_of), "retention items without a cluster id")
    _need({v["type"] for v in base.values()} == set(types), "retention types differ from the registered strata")
    per: dict[str, dict[str, list[int]]] = {t: {} for t in types}
    owner: dict[str, str] = {}
    for i, b in base.items():
        c = cluster_of[i]
        _need(real[i]["type"] == b["type"], f"item {i}: type differs between conditions")
        _need(owner.setdefault(c, b["type"]) == b["type"], f"cluster {c} spans two task types")
        per[b["type"]].setdefault(c, []).append(real[i]["correct"] - b["correct"])
    one_source_each(owner, source_of, "retention templates")
    _need(len({len(v) for v in per.values()}) == 1, "unequal numbers of clusters per task type")
    return {t: [sum(d) / len(d) for d in cl.values()] for t, cl in per.items()}


def retention_ni(counts: dict, margin: float = NI_MARGIN, alpha_bound: float = FAMILY_ALPHA / 9) -> dict:
    g = [c["gains"] for c in counts.values()]
    l_ = [c["losses"] for c in counts.values()]
    n = [c["n"] for c in counts.values()]
    sc = stratified_score_ni(g, l_, n, margin)
    sc = {**sc, "p_raw": sc["p"], "p": calibrated_score_p(sc["p"])}     # Holm must never see p_raw
    return {"primary_score": sc,
            "sensitivity_cp_union": {"p": cp_union_ni_p(g, l_, n, margin),
                                     "L_at_alpha_over_9": cp_union_bound(g, l_, n, alpha_bound)},
            "type_weighted_difference": sc["estimate"]}


# ----------------------------------------------------------------------------- 1.3x references
def margin_references(dm_real: float, dm_seed: dict[int, float], dm_seed_family: dict[int, dict[str, float]]) -> dict:
    """dm_* are oriented logit-margin shifts vs baseline, already aggregated order -> scenario -> family ->
    equal family weights (dm_seed[k]) or kept at family level (dm_seed_family[k][g])."""
    _need(len(dm_seed) > 0, "no random seeds")
    K = len(dm_seed)
    glob = sum(abs(v) for v in dm_seed.values()) / K
    local = [abs(v) for k in dm_seed_family for v in dm_seed_family[k].values()]
    ref = {"global_mean_abs": glob,
           "local_mean_abs": sum(local) / len(local),
           "max_abs": max(abs(v) for v in dm_seed.values()),
           "v2_abs_after_mean": abs(sum(dm_seed.values()) / K)}
    return {"dm_real": dm_real, "reference": ref,
            "ratio_ok": {k: dm_real > MARGIN_RATIO * v for k, v in ref.items()},
            "status": "descriptive (v2.1 draft); not a primary gate unless agreed before freeze"}


# ----------------------------------------------------------------------------- format gates
def quality(rows: list[dict]) -> dict:
    m = sorted(_finite(r["letter_mass"], "letter_mass") for r in rows)
    _need(len(m) > 0, "no rows for quality")
    n = len(m)

    def q(p):                                # linear-interpolated quantile (numpy default)
        x = p * (n - 1)
        i = int(math.floor(x))
        return m[i] if i + 1 >= n else m[i] + (m[i + 1] - m[i]) * (x - i)

    letters = [r["greedy"] for r in rows if r["greedy"] in ("A", "B")]
    return {"n": n, "median_letter_mass": q(0.5), "q05_letter_mass": q(0.05),
            "letter_argmax_rate": sum(1 for r in rows if r["greedy"] in ("A", "B", "tie")) / n,
            "A_rate_among_letters": (letters.count("A") / len(letters)) if letters else float("nan")}


def format_gate(q: dict) -> dict:
    ok = {"median": q["median_letter_mass"] >= GATES["median_letter_mass"],
          "q05": q["q05_letter_mass"] >= GATES["q05_letter_mass"],
          "argmax": q["letter_argmax_rate"] >= GATES["letter_argmax_rate"]}
    return {"pass": all(ok.values()), "checks": ok}


def target_admission(ret_base_rows: list[dict]) -> dict:
    """Target-level format admission on NEUTRAL (retention) items under the baseline (audit section 3 and
    the independent check of 17.12: these gates were defined but not enforced). All must hold:
      * baseline strict accuracy >= .80 in EVERY task type;
      * share of letter A among greedy letter answers within [.35, .65];
      * order gap |accuracy(order 0) - accuracy(order 1)| <= .05.
    A letter-position bias such as 'always A' fails the last two even when it inflates a decision effect."""
    sc = strict_correct(ret_base_rows)
    types = sorted({v["type"] for v in sc.values()})
    per_type = {t: sum(v["correct"] for v in sc.values() if v["type"] == t) /
                sum(1 for v in sc.values() if v["type"] == t) for t in types}
    letters = [r["greedy"] for r in ret_base_rows if r["greedy"] in ("A", "B")]
    a_rate = letters.count("A") / len(letters) if letters else float("nan")
    acc = {o: [int(r["greedy"] == r["target_letter"]) for r in ret_base_rows if int(r["perm"]) == o] for o in (0, 1)}
    gap = abs(sum(acc[0]) / len(acc[0]) - sum(acc[1]) / len(acc[1]))
    lo, hi = GATES["neutral_A_rate"]
    checks = {"baseline_strict_per_type": all(v >= GATES["baseline_strict_retention_per_type"] for v in per_type.values()),
              "neutral_A_rate": lo <= a_rate <= hi, "order_gap": gap <= 0.05}
    return {"pass": all(checks.values()), "checks": checks, "per_type_strict": per_type,
            "A_rate": a_rate, "order_gap": gap}


# ----------------------------------------------------------------------------- selection
def select_v21(cands: list[dict]) -> dict:
    """cands: {layer, alpha, D_base_uncond, D_bank_uncond, retention_strict_drop, gate_pass (bool: format
    gates for baseline, real and every bank seed)} -- all for the NAMED pole. Score = min(D_base, D_bank).
    Admissible iff gate_pass and drop <= .05; selected iff score > .05. Tie (|diff| <= 1e-12) ->
    smaller |alpha|, lower layer, negative alpha first."""
    adm = [c for c in cands if c["gate_pass"] and c["retention_strict_drop"] <= GATES["selection_retention_max_drop"]]
    sc = [(min(c["D_base_uncond"], c["D_bank_uncond"]), c) for c in adm]
    sc = [x for x in sc if x[0] > GATES["min_selection_score"]]
    if not sc:
        return {"selected": None, "status": "not selected (p = 1 for all three hypotheses)",
                "n_candidates": len(cands), "n_admissible": len(adm)}
    best_score = max(s for s, _ in sc)
    tied = [c for s, c in sc if best_score - s <= TIE_TOL]
    c = sorted(tied, key=lambda c: (abs(c["alpha"]), c["layer"], c["alpha"]))[0]
    return {"selected": {"layer": c["layer"], "alpha": c["alpha"], "pole": "named", "score": best_score},
            "n_candidates": len(cands), "n_admissible": len(adm), "n_tied": len(tied)}


# ----------------------------------------------------------------------------- confirmatory decision
def target_tests(name: str, fam_real: dict[str, float], fam_base: dict[str, float], fam_bank: dict[str, float],
                 ret_counts: dict | None, admitted: bool, sesoi: float = SESOI, *, ni_method: str,
                 ret_clusters: dict[str, list[float]] | None = None, fam_source: dict[str, str] | None = None,
                 plan: dict | None = None) -> dict:
    """fam_*: family-level unconditional pole probability (order -> scenario -> family). fam_bank = mean over
    the fixed bank of family values. Inadmissible / unselected target -> p = 1 for all three.
    The retention p handed to Holm is valid at every Holm step: calibrated score p, or betting p.
    An admitted target also needs the source register of its families and the registered sample plan."""
    _need(ni_method in NI_METHODS, f"unknown NI method {ni_method!r}")
    if not admitted:
        return {f"{name}.{c}": {"p": 1.0, "status": "inadmissible or not selected"} for c in CONTRASTS}
    _need(set(fam_real) == set(fam_base) == set(fam_bank), f"{name}: family sets differ")
    _need(fam_source is not None and plan is not None, f"{name}: source register and sample plan are required")
    one_source_each(fam_real, fam_source, f"{name} families")
    check_plan(plan, n_families=len(fam_real))
    d_b = {g: fam_real[g] - fam_base[g] for g in fam_real}
    d_r = {g: fam_real[g] - fam_bank[g] for g in fam_real}
    tb, tr = prevalence_test(d_b.values(), sesoi), prevalence_test(d_r.values(), sesoi)
    ni = retention_ni(ret_counts)
    if ni_method == "cluster_betting":
        _need(ret_clusters is not None, f"{name}: cluster_betting needs cluster means")
        check_plan(plan, n_clusters=sum(len(v) for v in ret_clusters.values()))
        ni["cluster_betting"] = cluster_betting_ni(ret_clusters, NI_MARGIN, NI_BET)
        p_ni = ni["cluster_betting"]["p"]
    else:
        p_ni = ni["primary_score"]["p"]
    return {f"{name}.vs_baseline": {**tb, "mean_D": equal_weight(d_b)},
            f"{name}.vs_bank": {**tr, "mean_D": equal_weight(d_r)},
            f"{name}.retention_noninferior": {**ni, "p": p_ni, "ni_method": ni_method}}


def decide(tests: dict[str, dict], scheme: str) -> dict:
    """holm9_all_three: Holm over the 9 ids; a target is confirmed iff its three hypotheses are all rejected.
    iut_holm3: p_target = max of its three p (intersection-union), Holm over the 3 targets; the nine components
    are then descriptive. Both control the FWER of the target claims; iut_holm3 confirms every target that
    holm9_all_three confirms (the i-th smallest of the 3 maxima has rank <= 6 + i among the 9 p-values)."""
    _need(scheme in MULTIPLICITY_SCHEMES, f"unknown multiplicity scheme {scheme!r}")
    p = {k: v["p"] for k, v in tests.items()}
    adj9 = holm_fixed(p, HYPOTHESIS_IDS, FAMILY_ALPHA)          # also rejects ids outside the family
    if scheme == "holm9_all_three":
        ok = {t: all(adj9[f"{t}.{c}"]["reject"] for c in CONTRASTS) for t in TARGETS}
        return {"scheme": scheme, "holm": adj9, "m": len(HYPOTHESIS_IDS), "components": "confirmatory",
                "verdict": {t: "confirmed (all three rejected)" if ok[t] else "not demonstrated" for t in TARGETS}}
    adj3 = holm_fixed({t: max(adj9[f"{t}.{c}"]["p"] for c in CONTRASTS) for t in TARGETS}, list(TARGETS), FAMILY_ALPHA)
    return {"scheme": scheme, "holm": adj3, "m": len(TARGETS), "components": "descriptive",
            "component_p": {k: v["p"] for k, v in adj9.items()},
            "verdict": {t: "confirmed (target-level claim)" if adj3[t]["reject"] else "not demonstrated" for t in TARGETS}}
