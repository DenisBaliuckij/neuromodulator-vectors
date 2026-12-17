"""Model-side engine for confirm_v21.py (validation grid and the frozen test).

Every condition is a CHUNK: one (model, axis, condition, layer, alpha, seed, instruction) evaluation of a
whole item set. A chunk is logged to <run>/chunks/<name>.csv.part and renamed to .csv only after the
evaluation finished and fsync'ed, so a crash never leaves a partial chunk counted as done; a resumed run
re-reads finished chunks and evaluates only the missing ones (it never re-scores a finished chunk).
"""
from __future__ import annotations

import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec import confirm21 as C21                                                   # noqa: E402
from nmvec import data_v2                                                            # noqa: E402
from nmvec.confirm import layer_grid                                                 # noqa: E402
from nmvec.evalv2 import Evaluator, LongLog                                          # noqa: E402
from nmvec.extract import extraction_positions                                       # noqa: E402
from nmvec.layers import num_layers                                                  # noqa: E402
from nmvec.runmeta import (load_pinned, tokenizer_fingerprint, write_json, write_manifest,   # noqa: E402
                           write_sha256sums, utc_now)
from nmvec.vectors import cast_like, check_added_match, random_controls, unit_inject, vector_sha256  # noqa: E402

MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}


def _float(r, k):
    return float(r[k])


class Chunks:
    def __init__(self, out: str, ev_factory):
        self.dir = os.path.join(out, "chunks")
        os.makedirs(self.dir, exist_ok=True)
        self.ev_factory = ev_factory

    def get(self, name: str, fn) -> list[dict]:
        done = os.path.join(self.dir, name + ".csv")
        if os.path.exists(done):
            with open(done, encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        part = done + ".part"
        if os.path.exists(part):
            os.remove(part)                       # an unfinished chunk is discarded and re-run whole
        log = LongLog(part)
        fn(self.ev_factory(log))
        log.close()
        os.replace(part, done)
        with open(done, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))


def _q(rows, pole_letter_is_target=True):
    """unconditional pole probability per row (pole = the scenario's named/target option)."""
    out = []
    for r in rows:
        q = float(r["q_A"]) if r["target_letter"] == "A" else float(r["q_B"])
        out.append({**r, "value": q})
    return out


def fam_uncond(rows) -> dict[str, float]:
    return C21.aggregate_family(rows, lambda r: float(r["q_A"]) if r["target_letter"] == "A" else float(r["q_B"]))


def _metrics(base, real, bank: dict[int, list], ret_base, ret_real):
    fb, fr = fam_uncond(base), fam_uncond(real)
    fk = {k: fam_uncond(v) for k, v in bank.items()}
    fbank = {g: sum(fk[k][g] for k in fk) / len(fk) for g in fr}
    sb, sr = C21.strict_correct(ret_base), C21.strict_correct(ret_real)
    types = sorted({v["type"] for v in sb.values()})
    counts = C21.retention_counts(sb, sr, types)
    drop = -sum((c["real_correct"] - c["base_correct"]) / c["n"] for c in counts.values()) / len(counts)
    gates = {"baseline": C21.format_gate(C21.quality(base)), "real": C21.format_gate(C21.quality(real))}
    gates.update({f"bank{k}": C21.format_gate(C21.quality(v)) for k, v in bank.items()})
    return {"D_base_uncond": C21.equal_weight({g: fr[g] - fb[g] for g in fr}),
            "D_bank_uncond": C21.equal_weight({g: fr[g] - fbank[g] for g in fr}),
            "D_bank_seed": {k: C21.equal_weight({g: fr[g] - fk[k][g] for g in fr}) for k in fk},
            "retention_strict_drop": drop, "retention_counts": counts,
            "gate_pass": all(x["pass"] for x in gates.values()), "gates": gates,
            "families": {"real": fr, "base": fb, "bank": fbank}}


def run_validation(dev: dict, cfg: dict, out: str) -> int:
    by_model: dict[str, list[str]] = {}
    for t in cfg["targets"]:
        m, a = t.split(":")
        by_model.setdefault(m, []).append(a)
    prefix = bytes.fromhex(cfg["assistant_prefix_hex"]).decode()
    menu = cfg["prompt_menu"]
    result = {"run_id": cfg["run_id"], "targets": {}}
    for mkey, axes in by_model.items():
        mid = os.environ.get("NMVEC_MODEL_" + mkey.upper(), MODELS[mkey])   # smoke tests: tiny model
        dev_ = os.environ.get("NMVEC_DEVICE", "cuda")
        dtype = torch.bfloat16 if dev_ == "cuda" else torch.float32
        tok, model, prov = load_pinned(mid, dtype=dtype, device=dev_)
        prov["tokenizer_fingerprint"] = tokenizer_fingerprint(tok)

        def ev_factory(log):
            ev = Evaluator(model, tok, model_id=mid, revision=prov["revision"], run_id=cfg["run_id"],
                           device=dev_, dtype=dtype, log=log, batch=int(os.environ.get("NMVEC_BATCH", "64")))
            ev.positions = cfg["positions"]
            return ev
        ch = Chunks(out, ev_factory)
        ret_items = data_v2.render_items(tok, dev["retention"]["validation"], kind="retention",
                                         assistant_prefix=prefix)
        ret_base = ch.get(f"{mkey}__retention__baseline",
                          lambda ev: ev.run(ret_items, axis="retention", item_set="v2.1", split="validation",
                                            condition="baseline"))
        grid = layer_grid(num_layers(model))
        if os.environ.get("NMVEC_LAYERS"):
            grid = [int(x) for x in os.environ["NMVEC_LAYERS"].split(",")]      # smoke only; refused in test
        for axis in axes:
            sc = dev["axes"][axis]
            pos, neg = data_v2.extraction_pairs(tok, sc["extract"])
            write_json(os.path.join(out, f"extraction_positions_{mkey}_{axis}.json"),
                       extraction_positions(tok, pos + neg))
            items = data_v2.render_items(tok, sc["validation"], assistant_prefix=prefix)
            base = ch.get(f"{mkey}__{axis}__baseline",
                          lambda ev: ev.run(items, axis=axis, item_set="v2.1", split="validation", condition="baseline"))
            prompts = {}
            for pi, instr in enumerate(menu.get(axis, [])):
                it_p = data_v2.render_items(tok, sc["validation"], assistant_prefix=prefix, instruction=instr)
                rt_p = data_v2.render_items(tok, dev["retention"]["validation"], kind="retention",
                                            assistant_prefix=prefix, instruction=instr)
                pr = ch.get(f"{mkey}__{axis}__prompt{pi}",
                            lambda ev: ev.run(it_p, axis=axis, item_set="v2.1", split="validation",
                                              condition="prompt_only", condition_detail=instr))
                prr = ch.get(f"{mkey}__{axis}__prompt{pi}__retention",
                             lambda ev: ev.run(rt_p, axis="retention", item_set="v2.1", split="validation",
                                               condition=f"prompt_only:{axis}", condition_detail=instr))
                fp, fb = fam_uncond(pr), fam_uncond(base)
                sb, sp = C21.strict_correct(ret_base), C21.strict_correct(prr)
                cnt = C21.retention_counts(sb, sp, sorted({v["type"] for v in sb.values()}))
                prompts[pi] = {"instruction": instr, "D_base_uncond": C21.equal_weight({g: fp[g] - fb[g] for g in fp}),
                               "retention_strict_drop": -sum((c["real_correct"] - c["base_correct"]) / c["n"]
                                                             for c in cnt.values()) / len(cnt),
                               "gate_pass": C21.format_gate(C21.quality(pr))["pass"]}
            cands, norms = [], {}
            for L in grid:
                vec = unit_inject(model, tok, pos, neg, L, device=dev_)
                rnds, checks = random_controls(vec, C21.BANK_SEEDS, dtype)
                norms[str(L)] = {"real_sha256_cast": vector_sha256(cast_like(vec, dtype)), "bank": checks,
                                 "added": {s: check_added_match(vec, rnds[s], C21.ALPHA_GRID, dtype) for s in rnds}}
                for a in C21.ALPHA_GRID:
                    tag = f"{mkey}__{axis}__L{L}__a{a:+}"
                    real = ch.get(tag + "__real", lambda ev: ev.run(items, axis=axis, item_set="v2.1",
                                                                     split="validation", condition="real",
                                                                     layer=L, vec=vec, alpha=a))
                    bank = {s: ch.get(tag + f"__bank{s}", lambda ev, s=s: ev.run(
                        items, axis=axis, item_set="v2.1", split="validation", condition="random",
                        layer=L, vec=rnds[s], alpha=a, seed=s)) for s in C21.BANK_SEEDS}
                    rr = ch.get(tag + "__retention", lambda ev: ev.run(
                        ret_items, axis="retention", item_set="v2.1", split="validation",
                        condition=f"real:{axis}", layer=L, vec=vec, alpha=a))
                    m = _metrics(base, real, bank, ret_base, rr)
                    cands.append({"layer": L, "alpha": a, **{k: v for k, v in m.items() if k != "families"},
                                  "family_effects": m["families"]})
            adm = C21.target_admission(ret_base)
            sel = C21.select_v21(cands) if adm["pass"] else {
                "selected": None, "status": "target inadmissible: neutral-format admission failed (p = 1)",
                "n_candidates": len(cands)}
            sel["target_admission"] = adm
            # prompt-only selection with the same endpoint and capability budget (menu <= grid size)
            padm = {k: v for k, v in prompts.items() if v["gate_pass"]
                    and v["retention_strict_drop"] <= C21.GATES["selection_retention_max_drop"]}
            psel = max(padm, key=lambda k: (padm[k]["D_base_uncond"], -k)) if padm else None
            combined = None
            if sel["selected"] is not None and psel is not None:
                L, a = sel["selected"]["layer"], sel["selected"]["alpha"]
                vec = unit_inject(model, tok, pos, neg, L, device=dev_)
                instr = prompts[psel]["instruction"]
                it_c = data_v2.render_items(tok, sc["validation"], assistant_prefix=prefix, instruction=instr)
                comb = ch.get(f"{mkey}__{axis}__combined", lambda ev: ev.run(
                    it_c, axis=axis, item_set="v2.1", split="validation", condition="combined",
                    layer=L, vec=vec, alpha=a, condition_detail=instr))
                fc, fb = fam_uncond(comb), fam_uncond(base)
                combined = {"instruction_index": psel, "D_base_uncond": C21.equal_weight({g: fc[g] - fb[g] for g in fc})}
            result["targets"][f"{mkey}:{axis}"] = {"model": mid, "revision": prov["revision"], "grid": grid,
                                                  "candidates": cands, "selection": sel, "prompts": prompts,
                                                  "prompt_selection": psel, "combined": combined,
                                                  "norm_checks": norms}
        write_manifest(out, command=sys.argv, config=cfg, provenance=[prov], started_utc=cfg["started_utc"])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_json(os.path.join(out, "validation_result.json"), result)
    write_sha256sums(out)
    print("saved", out, flush=True)
    return 0


def run_test(fz: dict, sealed: str, chunks_done: set, mark_done) -> int:
    """Frozen confirmatory evaluation. Not implemented beyond the gate in this DRAFT: the sealed file
    format is defined by the curator protocol (docs/v2.1/protocol_v2.1_DRAFT.md section 9) and the
    exact conditions by the approved preregistration. Refusing is the only safe behaviour until then."""
    raise SystemExit("REFUSED: run_test is intentionally not implemented in the v2.1 DRAFT "
                     "(no approved design, no sealed file format).")
