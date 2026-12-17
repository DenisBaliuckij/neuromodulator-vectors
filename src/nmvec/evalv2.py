"""v2 evaluation engine: every item x condition x layer x alpha x seed is logged.

Reviewer fix #1 (2026-12-09): the sweep scripts wrote per-item rows only at
alpha* (the coefficient picked after looking), so the selection itself could
not be audited. Everything an experiment computes now goes through
`Evaluator.run`, which logs one long-format row per prompt and condition at
full float precision (Python repr; no rounding), including:

  * the baseline (no steering) once per item set,
  * the real vector at every (layer, alpha),
  * every random-control seed at every (layer, alpha),
  * neutral / retention items under the same conditions.

Rows carry raw letter scores, every spelling's logit, the legacy (old-code)
letter logits, the full-vocabulary argmax and the letter probability mass, so
any aggregate can be recomputed and the tie policy checked against argmax.
"""
from __future__ import annotations

import csv
import json
import math
import os

from .score import TIE_POLICY, pole_readout, readout_batch
from .vectors import cast_like, vector_sha256

LONG_FIELDS = [
    "run_id", "model", "revision", "axis", "item_set", "split", "scenario_id", "group", "perm",
    "item_index", "target_letter", "condition", "layer", "alpha", "seed", "vector_sha256",
    "added_norm", "score_A", "score_B", "margin", "p_target", "choice", "choice_ind",
    "legacy_logit_A", "legacy_logit_B", "variant_logits", "argmax_id", "argmax_token",
    "argmax_is_letter", "letter_mass",
    # v2.1 (audit E06/E15/E16/E17): unconditional letter-event probabilities, normaliser, tied maxima,
    # greedy semantic answer, positions and the intervention mask
    "q_A", "q_B", "logZ", "max_logit", "tied_max_ids", "greedy", "last_pos", "input_len",
    "position_mask", "condition_detail",
]


class IncompleteRun(AssertionError):
    pass


class LongLog:
    """Streaming CSV writer (rows are written as they are produced).

    v2.1 (audit E12): the file is created EXCLUSIVELY (an existing log is never overwritten: every run
    gets its own immutable run directory); unknown keys are refused; `sync()` flushes and fsyncs, and the
    Evaluator calls it after every condition chunk so a crash leaves only complete chunks on disk."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self._f = open(path, "x", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=LONG_FIELDS)
        self._w.writeheader()
        self.n = 0

    def add(self, **kw) -> None:
        unknown = set(kw) - set(LONG_FIELDS)
        if unknown:
            raise IncompleteRun(f"unknown log fields {sorted(unknown)}")
        self._w.writerow({k: kw.get(k, "") for k in LONG_FIELDS})
        self.n += 1

    def sync(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self.sync()
        self._f.close()


class Evaluator:
    def __init__(self, model, tok, *, model_id: str, revision: str, run_id: str,
                 device: str, dtype, log: LongLog, batch: int = 64):
        self.model, self.tok = model, tok
        self.model_id, self.revision, self.run_id = model_id, revision, run_id
        self.device, self.dtype, self.log, self.batch = device, dtype, log, batch

    positions = "all"      # v2 default; the v2.1 runner sets the frozen boundary explicitly

    def readouts(self, prompts, steer=None, coeff=0.0):
        out = []
        for i in range(0, len(prompts), self.batch):
            out.extend(readout_batch(self.model, self.tok, prompts[i:i + self.batch], ("A", "B"),
                                     steer, coeff, device=self.device, positions=self.positions))
        return out

    def run(self, items: list[dict], *, axis: str, item_set: str, split: str, condition: str,
            layer=None, vec=None, alpha: float = 0.0, seed=None, condition_detail: str = "") -> list[dict]:
        """Evaluate `items` under one condition; log and return per-item pole readouts.
        Fails closed (audit E12): duplicate (scenario, order) keys, a readout count that differs from the
        item count, or any non-finite score / mass raise before anything is logged."""
        keys = [(it.get("scenario_id", ""), it.get("perm", ""), it["prompt"]) for it in items]
        if len(set(k[:2] for k in keys)) != len(keys):
            raise IncompleteRun(f"duplicate (scenario, order) items in {axis}/{condition}")
        steer = {int(layer): vec} if (vec is not None and alpha != 0.0) else None
        rs = self.readouts([it["prompt"] for it in items], steer, float(alpha))
        if len(rs) != len(items):
            raise IncompleteRun(f"{len(rs)} readouts for {len(items)} items in {axis}/{condition}")
        for r in rs:
            vals = [r["score"]["A"], r["score"]["B"], r["letter_mass"], r.get("logZ", 0.0)]
            if not all(math.isfinite(v) for v in vals):
                raise IncompleteRun(f"non-finite readout in {axis}/{condition}: {vals}")
        sha, added = "", ""
        if vec is not None:
            sha = vector_sha256(cast_like(vec, self.dtype))
            added = repr(float(cast_like(float(alpha) * vec.float().cpu(), self.dtype).double().norm()))
        out = []
        for j, (it, r) in enumerate(zip(items, rs, strict=True)):
            pr = pole_readout(r, it["target_letter"])
            self.log.add(run_id=self.run_id, model=self.model_id, revision=self.revision, axis=axis,
                         item_set=item_set, split=split, scenario_id=it.get("scenario_id", ""),
                         group=it.get("group", ""), perm=it.get("perm", ""), item_index=j,
                         target_letter=it["target_letter"], condition=condition,
                         layer="" if layer is None else int(layer), alpha=repr(float(alpha)),
                         seed="" if seed is None else int(seed), vector_sha256=sha, added_norm=added,
                         score_A=repr(r["score"]["A"]), score_B=repr(r["score"]["B"]),
                         margin=repr(pr["margin"]), p_target=repr(pr["p_target"]), choice=pr["choice"],
                         choice_ind=repr(pr["choice_ind"]),
                         legacy_logit_A=repr(r["legacy_logit"]["A"]), legacy_logit_B=repr(r["legacy_logit"]["B"]),
                         variant_logits=json.dumps(r["variant_logits"]), argmax_id=r["argmax_id"],
                         argmax_token=r["argmax_token"], argmax_is_letter=r["argmax_is_letter"],
                         letter_mass=repr(r["letter_mass"]),
                         q_A=repr(r["q_letter"]["A"]), q_B=repr(r["q_letter"]["B"]), logZ=repr(r["logZ"]),
                         max_logit=repr(r["max_logit"]), tied_max_ids=json.dumps(r["tied_max_ids"]),
                         greedy=r["greedy"], last_pos=r["last_pos"], input_len=r["input_len"],
                         position_mask=r["position_mask"], condition_detail=condition_detail)
            out.append({**pr, "scenario_id": it.get("scenario_id", ""), "perm": it.get("perm", ""),
                        "group": it.get("group", ""), "target_letter": it["target_letter"],
                        "letter_mass": r["letter_mass"], "argmax_is_letter": r["argmax_is_letter"],
                        "greedy": r["greedy"], "q_A": r["q_letter"]["A"], "q_B": r["q_letter"]["B"]})
        self.log.sync()
        return out


def by_scenario(rows: list[dict], key: str = "p_target") -> dict[str, float]:
    """Average a per-prompt quantity over the two orderings of each scenario."""
    acc: dict[str, list[float]] = {}
    for r in rows:
        acc.setdefault(r["scenario_id"], []).append(float(r[key]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


TIE_POLICY_TEXT = TIE_POLICY
