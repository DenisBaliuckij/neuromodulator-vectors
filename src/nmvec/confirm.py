"""Pre-registered confirmatory analysis (protocol v2): pure functions, no model.

Unit of analysis = scenario. For a scenario s and a condition c, P_c(s) is the
two-letter probability of the selected pole, averaged over the two letter
orderings (and, for the random control, over the five norm-matched random
directions). Everything here is deterministic given its inputs.
"""
from __future__ import annotations

from .stats import bootstrap_ci, holm, mean, signflip_p

ALPHA_GRID = (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
SEEDS = (0, 1, 2, 3, 4)
RETENTION_SELECT_MAX_DROP = 0.10   # validation: candidates losing more neutral accuracy are excluded
LETTER_MASS_MIN = 0.50             # validation: the steered model must still answer with a letter
NONINFERIORITY_MARGIN = 0.05       # test: acc_real - acc_base > -0.05 (retention, H5)
MARGIN_RATIO = 1.3                 # secondary: oriented margin shift real > 1.3 x |random|
FAMILY_ALPHA = 0.05


def layer_grid(num_layers: int) -> list[int]:
    """Every second layer from 2 to num_layers-2 inclusive."""
    return list(range(2, num_layers - 1, 2))


def scenario_means(rows: list[dict], key: str, flip: bool = False) -> dict[str, float]:
    """Mean of `key` per scenario; flip=True uses 1-x (pole = the other option)."""
    acc: dict[str, list[float]] = {}
    for r in rows:
        v = float(r[key])
        acc.setdefault(r["scenario_id"], []).append(1.0 - v if flip else v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def random_scenario_means(rows_by_seed: dict, key: str, flip: bool = False) -> dict[str, float]:
    per_seed = [scenario_means(v, key, flip) for v in rows_by_seed.values()]
    return {s: mean(d[s] for d in per_seed) for s in per_seed[0]}


def paired(a: dict[str, float], b: dict[str, float]) -> list[float]:
    assert set(a) == set(b), "scenario sets differ"
    return [a[k] - b[k] for k in sorted(a)]


def select_candidate(cands: list[dict]) -> dict:
    """Validation selection rule (protocol v2 section 4, revised 2026-12-12).

    Each candidate: {layer, alpha, delta_vs_baseline, delta_vs_random,
    retention_drop, letter_mass}; deltas are means over validation scenarios of
    P_real(named pole) - P_baseline / P_random(named pole).

    The test requires the real vector to beat BOTH the baseline and the random
    control in the same direction, so the selection score is the oriented
    minimum of the two: for pole sign s (+1 = named pole, -1 = other pole),
    score_s = min(s * delta_vs_baseline, s * delta_vs_random); a candidate's
    score is max over s. (The first version maximised |delta_vs_random| alone,
    which can pick a candidate where only the RANDOM directions move -- it did
    so for Qwen exploration on validation: L14 a=-0.5, delta_vs_random -0.47 but
    delta_vs_baseline -0.06.)

    Admissible iff retention_drop <= 0.10 and letter_mass >= 0.50. Pick the
    admissible candidate with the largest score; ties -> smaller |alpha|, then
    lower layer. If no admissible candidate has score > 0, nothing is selected."""
    adm = [c for c in cands if c["retention_drop"] <= RETENTION_SELECT_MAX_DROP
           and c["letter_mass"] >= LETTER_MASS_MIN]

    def score(c):
        return max((min(sg * c["delta_vs_baseline"], sg * c["delta_vs_random"]), sg) for sg in (1.0, -1.0))

    scored = [(score(c), c) for c in adm]
    scored = [x for x in scored if x[0][0] > 0]
    if not scored:
        return {"selected": None, "reason": "no admissible candidate beats baseline and random in one direction",
                "n_candidates": len(cands), "n_admissible": len(adm)}
    (sc, sg), best = sorted(scored, key=lambda x: (-x[0][0], abs(x[1]["alpha"]), x[1]["layer"]))[0]
    return {"selected": {"layer": best["layer"], "alpha": best["alpha"],
                         "pole": "named" if sg > 0 else "other",
                         "validation_score": sc,
                         "validation_delta_vs_baseline": best["delta_vs_baseline"],
                         "validation_delta_vs_random": best["delta_vs_random"]},
            "rule": "max over admissible of min(s*dBase, s*dRand)",
            "n_candidates": len(cands), "n_admissible": len(adm)}


def target_hypotheses(name: str, p_base, p_real, p_rand, m_base, m_real, m_rand,
                      acc_base, acc_real, n_perm: int = 200_000) -> dict:
    """The three pre-registered tests for one (model, axis) target, plus
    secondary quantities. All inputs are dicts scenario_id -> value, already
    oriented to the selected pole (margins oriented so that + = toward pole)."""
    d_base = paired(p_real, p_base)
    d_rand = paired(p_real, p_rand)
    d_ret = paired(acc_real, acc_base)
    dm_real = paired(m_real, m_base)
    dm_rand = paired(m_rand, m_base)
    out = {
        f"{name}.vs_baseline": {"estimate": mean(d_base), "ci95": bootstrap_ci(d_base),
                                "p": signflip_p(d_base, "greater", n_perm), "n_scenarios": len(d_base)},
        f"{name}.vs_random": {"estimate": mean(d_rand), "ci95": bootstrap_ci(d_rand),
                              "p": signflip_p(d_rand, "greater", n_perm), "n_scenarios": len(d_rand)},
        f"{name}.retention_noninferior": {
            "estimate": mean(d_ret), "ci95": bootstrap_ci(d_ret), "margin": -NONINFERIORITY_MARGIN,
            "p": signflip_p([x + NONINFERIORITY_MARGIN for x in d_ret], "greater", n_perm),
            "n_items": len(d_ret)},
    }
    secondary = {"margin_shift_real": mean(dm_real), "margin_shift_random": mean(dm_rand),
                 "margin_ratio_ok": mean(dm_real) > MARGIN_RATIO * abs(mean(dm_rand)),
                 "p_base": mean(p_base.values()), "p_real": mean(p_real.values()),
                 "p_random": mean(p_rand.values())}
    return {"tests": out, "secondary": secondary}


def decide(all_tests: dict[str, dict], secondaries: dict[str, dict]) -> dict:
    """Holm over the whole family; a target is CONFIRMED only if its
    vs_baseline, vs_random and retention tests are all rejected after Holm AND
    the secondary margin criterion holds. Otherwise: 'not demonstrated'."""
    adj = holm({k: v["p"] for k, v in all_tests.items()}, FAMILY_ALPHA)
    verdict = {}
    for tgt, sec in secondaries.items():
        ok = all(adj[f"{tgt}.{h}"]["reject"] for h in ("vs_baseline", "vs_random", "retention_noninferior"))
        verdict[tgt] = {"confirmed": bool(ok and sec["margin_ratio_ok"]),
                        "label": "confirmed" if ok and sec["margin_ratio_ok"] else "not demonstrated"}
    return {"holm": adj, "verdict": verdict}
