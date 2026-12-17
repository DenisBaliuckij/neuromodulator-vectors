"""Confirmatory protocol v2.1 runner (DRAFT; nothing in it has been run on a model yet).

  python experiments/confirm_v21.py validate --dev splits/dev_v2.1.json   # development data only
  python experiments/confirm_v21.py test                                   # sealed test, once, after approval

Isolation (audit E09): `validate` reads ONLY the file given by --dev, and refuses any file that has a
"test" list anywhere. The sealed test file exists only on the curator's / isolated runner's side; its
path is given to `test` through NMVEC_SEALED and its SHA-256 must equal the frozen value.

Freeze gate (audit E10), all checked before a model is loaded:
  * frozen_config.json passes a schema check (required keys, types, 9 fixed hypothesis ids);
  * approvals: one record per registered author with name, role, date and the SHA-256 of an EXTERNAL
    approval receipt (a signed document kept outside the repository). The runner can check presence and
    form only; authenticity is established outside the code and is NOT implied by this check;
  * hashes: preregistration, protocol, dev split, sealed test, tracked source tree (git; dirty tree
    refused), and after loading: model + tokenizer revisions, tokenizer/chat-template fingerprint,
    real and bank vector hashes;
  * environment overrides that could change what runs (targets, models, layers, smoke caps, positions,
    prefix, dtype) are refused in `test`;
  * one-use execution id + append-only journal: a completed execution id is never run again; an
    interrupted one resumes only its unfinished chunks (NMVEC_RESUME=<execution id>), never re-scores a
    finished chunk.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec import confirm21 as C21                      # noqa: E402
from nmvec.runmeta import git_state, sha256_file, utc_now  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREREG = os.path.join(ROOT, "docs", "v2.1", "preregistration_v2.1_DRAFT.json")
PROTOCOL = os.path.join(ROOT, "docs", "v2.1", "protocol_v2.1_DRAFT.md")
FROZEN = os.environ.get("NMVEC_FROZEN", os.path.join(ROOT, "frozen_config_v2.1.json"))
RUNS = os.path.join(ROOT, "results", "v2.1", "runs")
JOURNAL = os.path.join(ROOT, "results", "v2.1", "journal.jsonl")
MODELS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
# NMVEC_HASH_WEIGHTS is deliberately NOT allowed: the test stage always hashes the loaded weights
# (the v2 validation manifests have weights_hashed=false because it was switched off; audit E13)
TEST_ENV_ALLOWED = {"NMVEC_FROZEN", "NMVEC_SEALED", "NMVEC_RESUME", "NMVEC_BATCH", "NMVEC_DEVICE"}
FROZEN_REQUIRED = {
    "schema": str, "execution_id": str, "hypothesis_ids": list, "targets": dict, "authors": list,
    "approvals": list, "hashes": dict, "models": dict, "intervention": dict, "format": dict,
    "bank_seeds": list, "sesoi": float, "ni_margin": float,
}
HASH_KEYS = ("preregistration", "protocol", "dev_split", "sealed_test", "tracked_source")


class Refused(SystemExit):
    pass


def refuse(msg: str):
    raise Refused(f"REFUSED: {msg}")


# ----------------------------------------------------------------------------- isolation
def _has_test_key(obj) -> bool:
    if isinstance(obj, dict):
        return any(k == "test" or _has_test_key(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has_test_key(v) for v in obj)
    return False


def load_dev(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if d.get("schema") != "nmvec-dev-split/2.1":
        refuse(f"{path} is not a v2.1 development split")
    if _has_test_key({k: v for k, v in d.items() if k != "legacy_test_fingerprint"}):
        refuse(f"{path} contains a 'test' list: the development runner never loads test items")
    return d


# ----------------------------------------------------------------------------- freeze gate
def check_schema(fz: dict) -> None:
    for k, t in FROZEN_REQUIRED.items():
        if k not in fz:
            refuse(f"frozen config lacks '{k}'")
        if not isinstance(fz[k], t):
            refuse(f"frozen config '{k}' must be {t.__name__}")
    if fz["hypothesis_ids"] != C21.HYPOTHESIS_IDS:
        refuse("hypothesis ids differ from the registered family of 9")
    if not re.fullmatch(r"[0-9a-f]{32}", fz["execution_id"]):
        refuse("execution_id must be a 32-hex one-use id")
    for k in HASH_KEYS:
        if not re.fullmatch(r"[0-9a-f]{64}", str(fz["hashes"].get(k, ""))):
            refuse(f"hash '{k}' missing or not SHA-256")
    names = {a["name"] for a in fz["approvals"] if isinstance(a, dict)}
    for a in fz["approvals"]:
        if not (isinstance(a, dict) and a.get("name") and a.get("role") and a.get("date")
                and re.fullmatch(r"[0-9a-f]{64}", str(a.get("receipt_sha256", "")))):
            refuse("each approval needs name, role, date and receipt_sha256 of an external signed receipt")
    missing = [x for x in fz["authors"] if x not in names]
    if not fz["authors"] or missing:
        refuse(f"no approval from: {missing or 'any author'}")
    if fz["bank_seeds"] != list(C21.BANK_SEEDS):
        refuse("bank seeds differ from the registered bank")


def check_env() -> None:
    bad = sorted(k for k in os.environ if k.startswith("NMVEC_") and k not in TEST_ENV_ALLOWED)
    if bad:
        refuse(f"environment overrides are not allowed in the test stage: {bad}")
    if os.environ.get("NMVEC_DEVICE", "cuda") != "cuda":
        refuse("the test stage runs on cuda / bf16 only (the frozen dtype)")


def check_hashes(fz: dict, sealed: str) -> None:
    h = fz["hashes"]
    got = {"preregistration": sha256_file(PREREG), "protocol": sha256_file(PROTOCOL),
           "dev_split": sha256_file(os.path.join(ROOT, fz["dev_split_path"])) if fz.get("dev_split_path") else "",
           "sealed_test": sha256_file(sealed)}
    gs = git_state(ROOT)
    if gs["source"] != "git" or gs["dirty"]:
        refuse(f"source tree must be a clean git checkout (got {gs})")
    got["tracked_source"] = gs["tracked_source_sha256"]
    for k in HASH_KEYS:
        if got.get(k) != h[k]:
            refuse(f"{k} hash differs from the frozen value")


def journal(event: str, **kw) -> None:
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    rec = {"utc": utc_now(), "event": event, **kw}
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def journal_state(execution_id: str) -> dict:
    st = {"started": False, "completed": False, "chunks_done": set()}
    if not os.path.exists(JOURNAL):
        return st
    for line in open(JOURNAL, encoding="utf-8"):
        r = json.loads(line)
        if r.get("execution_id") != execution_id:
            continue
        if r["event"] == "test_started":
            st["started"] = True
        elif r["event"] == "chunk_done":
            st["chunks_done"].add(r["chunk"])
        elif r["event"] == "test_completed":
            st["completed"] = True
    return st


def gate_test() -> tuple[dict, str, dict]:
    check_env()
    if not os.path.exists(FROZEN):
        refuse("frozen_config_v2.1.json not found: the test stage needs the approved exact version")
    fz = json.load(open(FROZEN, encoding="utf-8"))
    check_schema(fz)
    sealed = os.environ.get("NMVEC_SEALED")
    if not sealed or not os.path.exists(sealed):
        refuse("NMVEC_SEALED must point to the curator's sealed test file")
    check_hashes(fz, sealed)
    st = journal_state(fz["execution_id"])
    if st["completed"]:
        refuse("this execution id has already completed; a test is run once")
    if st["started"] and os.environ.get("NMVEC_RESUME") != fz["execution_id"]:
        refuse("this execution id was started; resume only with NMVEC_RESUME=<execution id>")
    return fz, sealed, st


# ----------------------------------------------------------------------------- run directory
def new_run_dir(stage: str) -> tuple[str, str]:
    rid = f"{stage}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    d = os.path.join(RUNS, rid)
    os.makedirs(d, exist_ok=False)             # immutable: never reused
    return rid, d


# ----------------------------------------------------------------------------- stages
def validate(dev_path: str, targets: list[str], positions: str, prefix: str, menu: list[str]) -> int:
    """Development grid on the given dev file (never a test file). Model work is delegated to
    v21_engine.run_validation, which logs every (target, layer, alpha, condition, seed) row."""
    dev = load_dev(dev_path)
    rid, out = new_run_dir("validate")
    cfg = {"run_id": rid, "dev_split": os.path.relpath(dev_path, ROOT), "dev_split_sha256": sha256_file(dev_path),
           "targets": targets, "positions": positions, "assistant_prefix_hex": prefix.encode().hex(),
           "prompt_menu": menu, "bank_seeds": list(C21.BANK_SEEDS), "alpha_grid": list(C21.ALPHA_GRID),
           "git": git_state(ROOT), "started_utc": utc_now()}
    with open(os.path.join(out, "config.json"), "x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    from v21_engine import run_validation                 # model code; imported only when running
    return run_validation(dev, cfg, out)


def test() -> int:
    fz, sealed, st = gate_test()
    if not st["started"]:
        journal("test_started", execution_id=fz["execution_id"], frozen_sha256=sha256_file(FROZEN))
    from v21_engine import run_test
    rc = run_test(fz, sealed, st["chunks_done"], lambda chunk: journal("chunk_done", execution_id=fz["execution_id"],
                                                                      chunk=chunk))
    if rc == 0:
        journal("test_completed", execution_id=fz["execution_id"])
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["validate", "test"])
    ap.add_argument("--dev", default=os.path.join(ROOT, "splits", "dev_v2.1.json"))
    ap.add_argument("--targets", default=",".join(C21.TARGETS))
    ap.add_argument("--positions", choices=["all", "last"], default="last")
    ap.add_argument("--assistant-prefix", default="")
    ap.add_argument("--prompt-menu", default="docs/v2.1/prompt_menu_DRAFT.json")
    a = ap.parse_args()
    if a.stage == "test":
        return test()
    menu = json.load(open(os.path.join(ROOT, a.prompt_menu), encoding="utf-8"))["instructions"]
    return validate(a.dev, a.targets.split(","), a.positions, a.assistant_prefix, menu)


if __name__ == "__main__":
    raise SystemExit(main())
