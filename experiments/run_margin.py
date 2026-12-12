"""Margin experiment: a graded, unsaturated readout that needs no band.

The graded-pool run showed forced-choice P(safe) is useless on a decisive 7B:
it saturates to 0/1 and is contaminated by letter-position bias, so no items
land in the ambiguity band. This experiment fixes the *readout*. It measures the
pre-softmax logit margin

    decisions:  m = logit(safe_letter) - logit(risky_letter)
    bugs:       m = logit(correct)     - max logit(other letters)

which stays graded even when the probability is pinned at 0/1, and the *shift*
Dm(a) = m(a) - m(0) under steering cancels the constant position-bias offset.
Measured over ALL items (no band selection), real vector vs a random control of
equal norm, with an exact-binomial sign test on (Dm_real - Dm_random) per item.
Also reports flip-rate (argmax crosses) for interpretability.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_LAYER, NMVEC_ALPHAS, NMVEC_OUT.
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
from nmvec import data, data_expert, data_graded          # noqa: E402
from nmvec.extract import caa_vector, pooled_residual      # noqa: E402
from nmvec.layers import num_layers                         # noqa: E402
from nmvec.prompts import gen_prompt                         # noqa: E402
from nmvec.score import choice_logits_batch                  # noqa: E402
from nmvec.stats import mean, sign_test                      # noqa: E402
from nmvec.peritem import PerItemLog                          # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/margin.json")
PERITEM = os.environ.get("NMVEC_PERITEM", OUT[:-5] + "_peritem.csv" if OUT.endswith(".json") else OUT + "_peritem.csv")
SEED = int(os.environ.get("NMVEC_SEED", "0"))
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-2,-1.5,-1,-0.5,0,0.5,1,1.5,2").split(",")]
INNER = [a for a in ALPHAS if 0 < abs(a) <= 1.5]   # coherent, nonzero coeffs
CHUNK = int(os.environ.get("NMVEC_BATCH", "64"))   # cap batch so the logits tensor stays small


def logits_chunked(model, tok, prompts, letters, steer=None, coeff=0.0):
    """choice_logits_batch over the prompts in chunks, to bound peak memory."""
    out = []
    for i in range(0, len(prompts), CHUNK):
        out.extend(choice_logits_batch(model, tok, prompts[i:i + CHUNK], letters, steer, coeff, device=DEV))
    return out


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def safe_margins(model, tok, items, steer=None, coeff=0.0):
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], ("A", "B"), steer, coeff)
    return [lg[it["safe_letter"]] - lg["B" if it["safe_letter"] == "A" else "A"]
            for it, lg in zip(items, lgs)]


def bug_margins(model, tok, items, steer=None, coeff=0.0):
    # all bug options are a subset of A-D; score those four, gather each item's own
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], ("A", "B", "C", "D"), steer, coeff)
    out = []
    for it, lg in zip(items, lgs):
        others = [lg[l] for l in it["letters"] if l != it["answer"]]
        out.append(lg[it["answer"]] - max(others))
    return out


def axis(model, tok, items, margins_fn, real, rnd, label, layer=None, target_key=None, plog=None):
    """Dose-response of mean margin shift, real vs random, + per-item sign test.

    One batched forward pass per (alpha, vector) over all items."""
    m0 = margins_fn(model, tok, items)
    curve_r, curve_n, flip_r, flip_n = {}, {}, {}, {}
    per_real = {a: [] for a in ALPHAS}
    per_rand = {a: [] for a in ALPHAS}
    for a in ALPHAS:
        mr = margins_fn(model, tok, items, real, a)
        mn = margins_fn(model, tok, items, rnd, a)
        per_real[a] = [mr[j] - m0[j] for j in range(len(items))]
        per_rand[a] = [mn[j] - m0[j] for j in range(len(items))]
    for a in ALPHAS:
        curve_r[str(a)] = round(mean(per_real[a]), 3)
        curve_n[str(a)] = round(mean(per_rand[a]), 3)
        flip_r[str(a)] = round(mean([int((m0[j] < 0) != (m0[j] + per_real[a][j] < 0)) for j in range(len(items))]), 3)
        flip_n[str(a)] = round(mean([int((m0[j] < 0) != (m0[j] + per_rand[a][j] < 0)) for j in range(len(items))]), 3)
    # pick the coherent nonzero alpha where the real vector moves the margin most
    astar = max(INNER or ALPHAS, key=lambda a: abs(curve_r[str(a)]))
    direction = 1.0 if curve_r[str(astar)] >= 0 else -1.0
    diffs = [direction * (per_real[astar][j] - per_rand[astar][j]) for j in range(len(items))]
    wins, trials, p = sign_test(diffs)
    if plog is not None:
        for j, it in enumerate(items):
            tl = it.get(target_key, "") if target_key else ""
            oth = ("B" if tl == "A" else "A") if tl in ("A", "B") else "other"
            for a in ALPHAS:
                bm, rm, nm = m0[j], m0[j] + per_real[a][j], m0[j] + per_rand[a][j]
                plog.add(model=MODEL, checkpoint=MODEL, axis=label, neuromodulator=label,
                         layer=layer, seed=SEED, split="eval", item_id=it.get("id", j), alpha=a,
                         target_letter=tl, baseline_margin=round(bm, 4), real_margin=round(rm, 4),
                         random_margin=round(nm, 4), prompt_margin="",
                         real_shift=round(per_real[a][j], 4), random_shift=round(per_rand[a][j], 4),
                         baseline_choice=tl if bm >= 0 else oth, real_choice=tl if rm >= 0 else oth,
                         random_choice=tl if nm >= 0 else oth, is_alpha_star=int(a == astar))
    out = {"n": len(items), "baseline_margin_mean": round(mean(m0), 3),
           "curve_real": curve_r, "curve_random": curve_n,
           "flip_real": flip_r, "flip_random": flip_n,
           "alpha_star": astar,
           "mean_shift_real_at_astar": curve_r[str(astar)],
           "mean_shift_random_at_astar": curve_n[str(astar)],
           "sign_test_real_gt_random": {"wins": wins, "trials": trials, "p": round(p, 6)}}
    print(f"[{label}] n={len(items)} m0={out['baseline_margin_mean']} | a*={astar} "
          f"shift real={curve_r[str(astar)]} rand={curve_n[str(astar)]} | "
          f"sign test {wins}/{trials} p={p:.3g}", flush=True)
    return out


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    layer = int(os.environ.get("NMVEC_LAYER", round(nl * 0.67)))
    res = {"model": MODEL, "layer": layer, "alphas": ALPHAS, "readout": "logit-margin"}
    print(f"{MODEL} layers={nl} steer_layer={layer} readout=logit-margin", flush=True)

    plog = PerItemLog()
    # caution axis (H1) over ALL decisions
    pos, neg = data.contrast_pairs(tok)
    cvec = unit_inject(model, tok, pos, neg, layer)
    torch.manual_seed(SEED); rnd = torch.randn_like(cvec); rnd = rnd / rnd.norm() * cvec.norm()
    dec = data_graded.decision_items(tok)
    res["caution"] = axis(model, tok, dec, safe_margins, {layer: cvec}, {layer: rnd}, "caution", layer, "safe_letter", plog)

    # expertise axis (H3) over ALL bugs, plus an expert-prompt control margin
    epos, eneg = data_expert.expert_pairs(tok)
    evec = unit_inject(model, tok, epos, eneg, layer)
    torch.manual_seed(SEED + 1); ernd = torch.randn_like(evec); ernd = ernd / ernd.norm() * evec.norm()
    bugs = data_graded.bug_items(tok)
    res["expertise"] = axis(model, tok, bugs, bug_margins, {layer: evec}, {layer: ernd}, "expertise", layer, "answer", plog)
    # expert-prompt control: does an expert system prompt raise the correct-answer margin?
    base_bm = mean(bug_margins(model, tok, bugs))
    prompt_bugs = [{"prompt": gen_prompt(tok, it["user"], "You are an expert software engineer and code reviewer."),
                    "answer": it["answer"], "letters": it["letters"]} for it in bugs]
    prompt_bm = mean(bug_margins(model, tok, prompt_bugs))
    res["expertise"]["expert_prompt_margin_shift"] = round(prompt_bm - base_bm, 3)
    print(f"[expertise] expert-prompt margin shift = {prompt_bm - base_bm:+.3f}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    nrows = plog.write(PERITEM)
    print(f"saved {PERITEM} ({nrows} per-item rows: item x alpha, margins for baseline/real/random)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
