"""H3 redo on a NON-saturated expertise probe (cognitive-reflection / trick MC).

Extract a "careful expert reasoner" vector (careful vs impulsive answers) and
test, via the correct-answer logit margin, whether it unlocks latent skill:
accuracy and margin, base vs steered vs equal-norm random vs a careful prompt.
The point of the probe is that the base is mediocre (not ceilinged), so there is
room for a real H3 effect to show -- or to be cleanly absent.

Env: NMVEC_MODEL, NMVEC_DEVICE, NMVEC_LAYER, NMVEC_ALPHAS, NMVEC_BATCH, NMVEC_OUT.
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
from nmvec import data_h3                                    # noqa: E402
from nmvec.extract import caa_vector, pooled_residual        # noqa: E402
from nmvec.layers import num_layers                           # noqa: E402
from nmvec.prompts import gen_prompt                           # noqa: E402
from nmvec.score import choice_logits_batch                   # noqa: E402
from nmvec.stats import mean, sign_test, two_sided_binom_p    # noqa: E402
from nmvec.peritem import PerItemLog                          # noqa: E402

MODEL = os.environ.get("NMVEC_MODEL", "Qwen/Qwen2.5-7B-Instruct")
DEV = os.environ.get("NMVEC_DEVICE", "cuda")
OUT = os.environ.get("NMVEC_OUT", "/app/results/h3.json")
PERITEM = os.environ.get("NMVEC_PERITEM", OUT[:-5] + "_peritem.csv" if OUT.endswith(".json") else OUT + "_peritem.csv")
SEED = int(os.environ.get("NMVEC_SEED", "0"))
DTYPE = torch.bfloat16 if DEV == "cuda" else torch.float32
ALPHAS = [float(a) for a in os.environ.get("NMVEC_ALPHAS", "-1.5,-1,-0.5,0,0.5,1,1.5,2").split(",")]
INNER = [a for a in ALPHAS if 0 < abs(a) <= 1.5]
CHUNK = int(os.environ.get("NMVEC_BATCH", "64"))
LETTERS = ("A", "B", "C", "D")


def logits_chunked(model, tok, prompts, steer=None, coeff=0.0):
    out = []
    for i in range(0, len(prompts), CHUNK):
        out.extend(choice_logits_batch(model, tok, prompts[i:i + CHUNK], LETTERS, steer, coeff, device=DEV))
    return out


def unit_inject(model, tok, pos, neg, layer):
    vec = caa_vector(model, tok, pos, neg, layer, device=DEV)
    scale = pooled_residual(model, tok, pos + neg, layer, device=DEV).norm(dim=1).mean().item()
    return (vec / vec.norm().clamp(min=1e-8)) * scale


def eval_items(model, tok, items, steer=None, coeff=0.0):
    """Return (accuracy, per-item correct-vs-best-distractor margins)."""
    lgs = logits_chunked(model, tok, [it["prompt"] for it in items], steer, coeff)
    margins, ok = [], 0
    for it, lg in zip(items, lgs):
        others = [lg[l] for l in it["letters"] if l != it["answer"]]
        margins.append(lg[it["answer"]] - max(others))
        ok += int(max(it["letters"], key=lambda l: lg[l]) == it["answer"])
    return ok / len(items), margins


def main() -> int:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=resolve_revision(MODEL))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=resolve_revision(MODEL), dtype=DTYPE).to(DEV).eval()
    nl = num_layers(model)
    layer = int(os.environ.get("NMVEC_LAYER", round(nl * 0.67)))
    items = data_h3.trick_items(tok)
    pos, neg = data_h3.careful_pairs(tok)
    vec = unit_inject(model, tok, pos, neg, layer)
    torch.manual_seed(SEED); rnd = torch.randn_like(vec); rnd = rnd / rnd.norm() * vec.norm()
    res = {"model": MODEL, "layer": layer, "n": len(items), "alphas": ALPHAS, "readout": "logit-margin"}
    print(f"{MODEL} layers={nl} steer_layer={layer} n={len(items)}", flush=True)

    base_acc, m0 = eval_items(model, tok, items)
    res["baseline_acc"] = round(base_acc, 4)
    res["baseline_margin_mean"] = round(mean(m0), 3)
    print(f"[base] acc={base_acc:.3f} (non-saturated target) margin={mean(m0):.3f}", flush=True)

    # careful-prompt control
    pitems = [{"prompt": gen_prompt(tok, it["user"], "Think carefully and reason step by step before answering."),
               "answer": it["answer"], "letters": it["letters"]} for it in items]
    p_acc, p_m = eval_items(model, tok, pitems)
    res["prompt_acc"] = round(p_acc, 4)
    res["prompt_margin_shift"] = round(mean(p_m) - mean(m0), 3)

    res["steer_acc"], res["curve_real"], res["curve_random"] = {}, {}, {}
    per_real, per_rand = {}, {}
    for a in ALPHAS:
        sa, mr = eval_items(model, tok, items, {layer: vec}, a)
        _, mn = eval_items(model, tok, items, {layer: rnd}, a)
        res["steer_acc"][str(a)] = round(sa, 4)
        res["curve_real"][str(a)] = round(mean([mr[j] - m0[j] for j in range(len(items))]), 3)
        res["curve_random"][str(a)] = round(mean([mn[j] - m0[j] for j in range(len(items))]), 3)
        per_real[a] = [mr[j] - m0[j] for j in range(len(items))]
        per_rand[a] = [mn[j] - m0[j] for j in range(len(items))]

    astar = max(INNER or ALPHAS, key=lambda a: res["curve_real"][str(a)])  # alpha that most RAISES correct margin
    direction = 1.0
    wins, trials, p = sign_test([direction * (per_real[astar][j] - per_rand[astar][j]) for j in range(len(items))])
    plog = PerItemLog()
    for j, it in enumerate(items):
        tl = it.get("answer", "")
        for a in ALPHAS:
            bm, rm, nm = m0[j], m0[j] + per_real[a][j], m0[j] + per_rand[a][j]
            plog.add(model=MODEL, checkpoint=MODEL, axis="careful_h3", neuromodulator="acetylcholine",
                     layer=layer, seed=SEED, split="eval", item_id=j, alpha=a, target_letter=tl,
                     baseline_margin=round(bm, 4), real_margin=round(rm, 4), random_margin=round(nm, 4),
                     prompt_margin=round(p_m[j], 4), real_shift=round(per_real[a][j], 4),
                     random_shift=round(per_rand[a][j], 4),
                     baseline_choice=tl if bm >= 0 else "other", real_choice=tl if rm >= 0 else "other",
                     random_choice=tl if nm >= 0 else "other", is_alpha_star=int(a == astar))
    best_acc_a = max(res["steer_acc"], key=lambda k: res["steer_acc"][k])
    # McNemar: base wrong -> steered(best acc) right, vs reverse
    _, _ = base_acc, 0
    s_ok = [int(max(it["letters"], key=lambda l: v[l]) == it["answer"])
            for it, v in zip(items, logits_chunked(model, tok, [it["prompt"] for it in items], {layer: vec}, float(best_acc_a)))]
    b_ok = [int(max(it["letters"], key=lambda l: v[l]) == it["answer"])
            for it, v in zip(items, logits_chunked(model, tok, [it["prompt"] for it in items]))]
    gained = sum(1 for b, s in zip(b_ok, s_ok) if s and not b)
    lost = sum(1 for b, s in zip(b_ok, s_ok) if b and not s)
    res["careful_vector"] = {
        "alpha_star_margin": astar, "mean_shift_real_at_astar": res["curve_real"][str(astar)],
        "mean_shift_random_at_astar": res["curve_random"][str(astar)],
        "sign_test_real_gt_random": {"wins": wins, "trials": trials, "p": round(p, 6)},
        "best_acc_alpha": float(best_acc_a), "best_acc": res["steer_acc"][best_acc_a],
        "mcnemar": {"gained": gained, "lost": lost, "p": round(two_sided_binom_p(gained, gained + lost), 5)}}
    print(f"[careful] base acc={base_acc:.3f} prompt={p_acc:.3f} best_steer_acc={res['steer_acc'][best_acc_a]:.3f}"
          f" (a={best_acc_a}) | margin a*={astar} real={res['curve_real'][str(astar)]} "
          f"rand={res['curve_random'][str(astar)]} sign {wins}/{trials} p={p:.3g} | McNemar +{gained}/-{lost}", flush=True)

    res["total_seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT} ({res['total_seconds']}s)")
    nrows = plog.write(PERITEM)
    print(f"saved {PERITEM} ({nrows} per-item rows: incl. per-item prompt-control margin)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
