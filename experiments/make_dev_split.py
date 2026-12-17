"""v2.1 (audit E08/E09): write the DEVELOPMENT split file, physically separate from any test file.

splits/dev_v2.1.json = extraction + validation scenarios and validation retention items of the v2 split,
plus, for the legacy test lists, ONLY counts and SHA-256 hashes (no items). The legacy test of
splits_v2.json is declared EXPOSED (the repository became public on 2026-12-15) and is never used as a
holdout. A future sealed test file is produced by the independent curator outside this repository; the
development runner has no code path that can open it.

  python experiments/make_dev_split.py splits/splits_v2.json splits/dev_v2.1.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec.data_v2 import canonical_json, sha256_obj   # noqa: E402


def main(src: str, dst: str) -> int:
    s = json.load(open(src, encoding="utf-8"))
    dev = {"schema": "nmvec-dev-split/2.1", "derived_from": os.path.basename(src), "seed": s["seed"],
           "legacy_test_status": "EXPOSED (public repository since 2026-12-15); never a holdout",
           "axes": {}, "retention": {"validation": s["retention"]["validation"]},
           "legacy_test_fingerprint": {}}
    for ax, d in s["axes"].items():
        dev["axes"][ax] = {"extract": d["extract"], "validation": d["validation"]}
        dev["legacy_test_fingerprint"][ax] = {"n": len(d["test"]), "sha256": sha256_obj(d["test"])}
    dev["legacy_test_fingerprint"]["retention"] = {"n": len(s["retention"]["test"]),
                                                   "sha256": sha256_obj(s["retention"]["test"])}
    for ax in dev["axes"].values():
        assert set(ax) == {"extract", "validation"}
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(canonical_json(dev))
    print("wrote", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
