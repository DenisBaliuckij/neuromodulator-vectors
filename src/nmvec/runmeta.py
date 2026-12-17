"""Run provenance: pinned model loading, environment capture, file hashing.

Reviewer fix #3 (2026-12-09): `from_pretrained` was called without a revision,
so the code itself did not pin which checkpoint/tokenizer it loaded; the
revision only lived in a hand-written manifest. Everything that loads a model
for a reported result now goes through `load_pinned`, which:

  * passes the FULL commit hash as `revision=` to BOTH the tokenizer and the
    model (a branch name or short hash is refused),
  * resolves the local snapshot directory and records the SHA-256 of every
    weight/tokenizer/config file actually loaded,
  * records torch / transformers / tokenizers / CUDA / driver versions.

The manifest and SHA256SUMS are written by the run itself (`write_manifest`,
`write_sha256sums`) at the end of the run, not reconstructed afterwards.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

# Revisions used for every reported run. Full 40-hex commit hashes only.
PINNED_REVISIONS: dict[str, str] = {
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "mistralai/Mistral-7B-Instruct-v0.3": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    # CPU smoke tests only (never a reported result)
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
}

_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def resolve_revision(model_id: str, revision: str | None = None) -> str:
    """Return the full commit hash to load, from the argument, NMVEC_REVISION,
    or the pinned table. Refuses anything that is not a 40-hex commit."""
    rev = revision or os.environ.get("NMVEC_REVISION") or PINNED_REVISIONS.get(model_id)
    if not rev:
        raise ValueError(f"no pinned revision for {model_id}; set NMVEC_REVISION to a full commit hash")
    if not _HEX40.match(rev):
        raise ValueError(f"revision for {model_id} must be a full 40-hex commit hash, got {rev!r}")
    return rev


def sha256_file(path: str, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def snapshot_dir(model_id: str, revision: str) -> str | None:
    """Local HF-cache snapshot directory for (model, revision), if present."""
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, revision=revision, local_files_only=True)
    except Exception:
        return None


def hash_snapshot(path: str | None, hash_weights: bool = True) -> dict[str, str]:
    """SHA-256 of every file in a snapshot dir (weights optional: they are big)."""
    out: dict[str, str] = {}
    if not path or not os.path.isdir(path):
        return out
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if not os.path.isfile(full):
            continue
        is_weight = name.endswith((".safetensors", ".bin", ".pt", ".gguf"))
        if is_weight and not hash_weights:
            continue
        out[name] = sha256_file(full)
    return out


def load_pinned(model_id: str, revision: str | None = None, dtype=None, device: str = "cpu",
                hash_weights: bool | None = None):
    """Load tokenizer + model at an explicit full revision. Returns (tok, model, prov)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = resolve_revision(model_id, revision)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev,
                                                 dtype=dtype or torch.float32).to(device).eval()
    if hash_weights is None:
        hash_weights = os.environ.get("NMVEC_HASH_WEIGHTS", "1") != "0"
    snap = snapshot_dir(model_id, rev)
    prov = {
        "model_id": model_id,
        "revision": rev,
        "tokenizer_revision": rev,
        "snapshot_dir": snap,
        "file_sha256": hash_snapshot(snap, hash_weights=hash_weights),
        "weights_hashed": bool(hash_weights),
        "dtype": str(dtype or torch.float32),
        "device": device,
        "tokenizer_class": type(tok).__name__,
        "model_class": type(model).__name__,
    }
    return tok, model, prov


def environment() -> dict:
    import torch
    import transformers
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "transformers": transformers.__version__,
    }
    for mod in ("tokenizers", "huggingface_hub", "safetensors", "numpy"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        try:
            env["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10).stdout.strip() or None
        except Exception:
            env["driver"] = None
    env["deterministic_env"] = {k: os.environ.get(k) for k in
                                ("CUBLAS_WORKSPACE_CONFIG", "HF_HUB_OFFLINE", "NMVEC_GIT_COMMIT")}
    return env


def git_state(repo: str | None = None, include_untracked: bool = False) -> dict:
    """v2.1 (audit E13): commit, dirty flag and a hash of the tracked source tree, read from git itself
    (not from an environment variable). Falls back to NMVEC_GIT_COMMIT only if git is unavailable, and
    says so."""
    repo = repo or os.path.join(os.path.dirname(__file__), "..", "..")

    def g(*a):
        return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, timeout=30)
    try:
        head = g("rev-parse", "HEAD")
        if head.returncode != 0:
            raise RuntimeError(head.stderr)
        files = g("ls-files", "-z", "src", "experiments", "tests", "docker", "Dockerfile",
                  "preregistration.json").stdout.split("\0")
        h = hashlib.sha256()
        for f in sorted(x for x in files if x):
            full = os.path.join(repo, f)
            if os.path.isfile(full):
                h.update(f.encode() + b"\0" + sha256_file(full).encode() + b"\n")
        return {"source": "git", "commit": head.stdout.strip(),
                # include_untracked: an untracked file under src/ experiments/ tests/ (e.g. a module shadowing
                # the standard library) also makes the tree dirty
                "dirty": bool(g("status", "--porcelain", "--untracked-files=" + ("all" if include_untracked else "no"),
                                "--", *(("src", "experiments", "tests", "docker", "Dockerfile") if include_untracked
                                        else ())).stdout.strip()),
                "tracked_source_sha256": h.hexdigest()}
    except Exception as e:
        return {"source": "env (git unavailable: %s)" % type(e).__name__,
                "commit": os.environ.get("NMVEC_GIT_COMMIT"), "dirty": None, "tracked_source_sha256": None}


def tokenizer_fingerprint(tok) -> dict:
    """hash of the chat template bytes and of the tokenizer vocabulary as loaded (audit E13/E16)."""
    tmpl = getattr(tok, "chat_template", None) or ""
    vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    return {"chat_template_sha256": sha256_bytes(tmpl.encode("utf-8")),
            "vocab_sha256": sha256_bytes(json.dumps(vocab, ensure_ascii=False).encode("utf-8")),
            "special_ids": sorted(int(i) for i in (getattr(tok, "all_special_ids", []) or [])),
            "bos_token": getattr(tok, "bos_token", None), "eos_token": getattr(tok, "eos_token", None),
            "padding_side": getattr(tok, "padding_side", None)}


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True)


def write_manifest(out_dir: str, *, command: list[str], config: dict, provenance: list[dict],
                   started_utc: str, extra: dict | None = None) -> str:
    man = {
        "schema": "nmvec-manifest/2",
        "started_utc": started_utc,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_state(),
        "command": command,
        "config": config,
        "environment": environment(),
        "models": provenance,
    }
    if extra:
        man.update(extra)
    path = os.path.join(out_dir, "manifest.json")
    write_json(path, man)
    return path


def write_sha256sums(out_dir: str, name: str = "SHA256SUMS") -> str:
    """Hash every file under out_dir (except the sums file itself), sorted, in
    `sha256sum -c` format with ./-relative paths."""
    rows = []
    for root, _dirs, files in os.walk(out_dir):
        for fn in files:
            full = os.path.join(root, fn)
            rel = "./" + os.path.relpath(full, out_dir).replace(os.sep, "/")
            if rel == "./" + name:
                continue
            rows.append((rel, sha256_file(full)))
    rows.sort()
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rel, h in rows:
            f.write(f"{h}  {rel}\n")
    return path


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
