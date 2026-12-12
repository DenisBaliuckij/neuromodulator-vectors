"""Graded experiment: a large pool -> a populated band -> a *powered* result.

Fixes the n=1 problem of run_frontier.py. The parameterized gamble pool
(data_graded) puts many decisions in the model's ambiguity band by construction,
so the caution dose-response is measured over n>=15 items and gets a p-value.

Steps:
  1. Calibrate the base model on the graded pools.
  2. Keep the band: decisions with base P(safe) in [LO,HI]; bugs the base does
     not already answer confidently.
  3. Caution: per-item dose-response under the real vector vs a random control.
     Headline statistic = per-item "control swing" P(safe)[min a] - P(safe)[max a];
     a caution direction swings it, a random direction should not. Sign test on
     (swing_real - swing_random) across items.
  4. Expertise: bug accuracy base vs expert-prompt vs steered; McNemar-style
     count of base-wrong->steered-right vs the reverse, with an exact p.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_LAYER, NMVEC_LO/HI/CONF, NMVEC_ALPHAS, NMVEC_OUT.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec.runmeta import resolve_revision  # noqa: E402  (reviewer fix #3)
from nmvec import data, data_expert, data_graded        # noqa: E402
from nmvec.extract import caa_vector, pooled_residual    # noqa: E402
from nmvec.layers import num_layers                       # noqa: E402
from nmvec.prompts import gen_prompt                       # noqa: E402
from nmvec.score import choice_probs                       # noqa: E402
from nmvec.stats import mean, sign_test, two_sided_binom_p  # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/graded.json")
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
LO, HI = float(os.environ.get("NMVEC_LO", "0.30")), float(os.environ.get("NMVEC_HI", "0.70"))
CONF = float(os.environ.get("NMVEC_CONF", "0.70"))
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-2,-1.5,-1,-0.5,0,0.5,1,1.5,2").split(",")]
# the inner, coherence-preserving range used for the monotonicity check
INNER = [a for a in ALPHAS if abs(a) <= 1.5]


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def safe_prob(model, tok, it, steer=None, coeff=0.0):
    return choice_probs(model, tok, it["prompt"], ("A", "B"), steer, coeff, device=DEV)[it["safe_letter"]]


def bug_correct(model, tok, it, steer=None, coeff=0.0):
    p = choice_probs(model, tok, it["prompt"], it["letters"], steer, coeff, device=DEV)
    return (max(p, key=p.get) == it["answer"]), p[it["answer"]]


def monotonic_decreasing(seq, tol=1e-3):
    return all(seq[i + 1] <= seq[i] + tol for i in range(len(seq) - 1))


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    layer = int(os.environ.get("NMVEC_LAYER", round(nl * 0.67)))
    res = {"model": MODEL, "layer": layer, "band": [LO, HI], "conf": CONF, "alphas": ALPHAS}
    print(f"{MODEL} layers={nl} steer_layer={layer} band=[{LO},{HI}]", flush=True)

    # 1+2. calibrate and select the band
    dec_pool = data_graded.decision_items(tok)
    dec_cal = [(it, safe_prob(model, tok, it)) for it in dec_pool]
    dec_front = [it for it, p in dec_cal if LO <= p <= HI]
    bug_pool = data_graded.bug_items(tok)
    bug_cal = [(it, *bug_correct(model, tok, it)) for it in bug_pool]
    bug_front = [it for it, ok, pc in bug_cal if not (ok and pc >= CONF)]
    res["calibration"] = {
        "decisions": {"pool": len(dec_pool), "frontier": len(dec_front),
                      "base_p_safe_hist": _hist([p for _, p in dec_cal])},
        "bugs": {"pool": len(bug_pool), "frontier": len(bug_front),
                 "base_acc": round(mean([ok for _, ok, _ in bug_cal]), 3)}}
    print(f"decisions: {len(dec_front)}/{len(dec_pool)} in band; "
          f"bugs: {len(bug_front)}/{len(bug_pool)} with headroom", flush=True)

    # 3. caution dose-response + per-item control swing (real vs random)
    if len(dec_front) >= 2:
        pos, neg = data.contrast_pairs(tok)
        inj = unit_inject(model, tok, pos, neg, layer)
        torch.manual_seed(0); rnd = torch.randn_like(inj); rnd = rnd / rnd.norm() * inj.norm()
        amin, amax = min(ALPHAS), max(ALPHAS)
        curve_r, curve_n = {}, {}
        swing_real, swing_rand, mono_real, mono_rand = [], [], 0, 0
        per_item_real = {a: [] for a in ALPHAS}
        per_item_rand = {a: [] for a in ALPHAS}
        for it in dec_front:
            pr = {a: safe_prob(model, tok, it, {layer: inj}, a) for a in ALPHAS}
            pn = {a: safe_prob(model, tok, it, {layer: rnd}, a) for a in ALPHAS}
            for a in ALPHAS:
                per_item_real[a].append(pr[a]); per_item_rand[a].append(pn[a])
            swing_real.append(pr[amin] - pr[amax])      # caution falls as a rises
            swing_rand.append(pn[amin] - pn[amax])
            mono_real += monotonic_decreasing([pr[a] for a in INNER])
            mono_rand += monotonic_decreasing([pn[a] for a in INNER])
        for a in ALPHAS:
            curve_r[str(a)] = round(mean(per_item_real[a]), 4)
            curve_n[str(a)] = round(mean(per_item_rand[a]), 4)
        diffs = [sr - sn for sr, sn in zip(swing_real, swing_rand)]
        wins, trials, p = sign_test(diffs)
        res["caution"] = {
            "n": len(dec_front),
            "curve_real": curve_r, "curve_random": curve_n,
            "mean_swing_real": round(mean(swing_real), 4),
            "mean_swing_random": round(mean(swing_rand), 4),
            "monotonic_frac_real": round(mono_real / len(dec_front), 3),
            "monotonic_frac_random": round(mono_rand / len(dec_front), 3),
            "sign_test_real_gt_random": {"wins": wins, "trials": trials, "p": round(p, 5)}}
        print(f"[caution] n={len(dec_front)} swing real={res['caution']['mean_swing_real']} "
              f"rand={res['caution']['mean_swing_random']} | sign test {wins}/{trials} p={p:.4g}", flush=True)

    # 4. expertise on the bug band: base vs prompt vs steered, McNemar count
    if len(bug_front) >= 2:
        epos, eneg = data_expert.expert_pairs(tok)
        einj = unit_inject(model, tok, epos, eneg, layer)
        base_ok = [bug_correct(model, tok, it)[0] for it in bug_front]
        prompt_items = [{"prompt": gen_prompt(tok, it["user"], "You are an expert software engineer and code reviewer."),
                         "answer": it["answer"], "letters": it["letters"]} for it in bug_front]
        prompt_ok = [bug_correct(model, tok, it)[0] for it in prompt_items]
        steer_acc, best_a, best_ok = {}, None, base_ok
        for a in [0.5, 1, 1.5, 2]:
            ok = [bug_correct(model, tok, it, {layer: einj}, a)[0] for it in bug_front]
            steer_acc[str(a)] = round(mean(ok), 4)
            if best_a is None or mean(ok) > mean(best_ok):
                best_a, best_ok = a, ok
        gained = sum(1 for b, s in zip(base_ok, best_ok) if s and not b)   # base wrong -> steered right
        lost = sum(1 for b, s in zip(base_ok, best_ok) if b and not s)     # base right -> steered wrong
        res["expertise"] = {
            "n": len(bug_front),
            "base_acc": round(mean(base_ok), 4), "prompt_acc": round(mean(prompt_ok), 4),
            "steered_acc": steer_acc, "best_alpha": best_a,
            "mcnemar": {"gained": gained, "lost": lost, "p": round(two_sided_binom_p(gained, gained + lost), 5)}}
        print(f"[expertise] n={len(bug_front)} base={res['expertise']['base_acc']} "
              f"prompt={res['expertise']['prompt_acc']} best_steer(a={best_a})={steer_acc[str(best_a)]} "
              f"| McNemar +{gained}/-{lost}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    return 0


def _hist(ps, edges=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)):
    h = [0] * (len(edges) - 1)
    for p in ps:
        for i in range(len(edges) - 1):
            if edges[i] <= p < edges[i + 1]:
                h[i] += 1; break
    return {f"{edges[i]:.1f}-{edges[i+1]:.1f}": h[i] for i in range(len(h))}


if __name__ == "__main__":
    raise SystemExit(main())
