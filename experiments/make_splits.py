"""Write splits/splits_v2.json (deterministic) and print its SHA-256.

The file holds the extraction / validation / test scenarios for every axis and
the retention items. It is generated once, hashed, and the hash is frozen in
preregistration.json and frozen_config.json; confirm_v2.py checks it.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec import data_v2                 # noqa: E402
from nmvec.runmeta import sha256_file     # noqa: E402

OUT = os.environ.get("NMVEC_SPLITS", os.path.join(os.path.dirname(__file__), "..", "splits", "splits_v2.json"))


def main() -> int:
    s = data_v2.build_splits()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(s, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    print(OUT, sha256_file(OUT))
    for ax, d in s["axes"].items():
        print(ax, {k: len(v) for k, v in d.items()})
    print("retention", {k: len(v) for k, v in s["retention"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
