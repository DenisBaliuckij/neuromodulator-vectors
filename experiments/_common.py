"""Shared setup for v2 experiment scripts: pinned load, long log, manifest, sums."""
from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nmvec.evalv2 import Evaluator, LongLog          # noqa: E402
from nmvec.runmeta import load_pinned, utc_now, write_json, write_manifest, write_sha256sums  # noqa: E402


class Run:
    def __init__(self, name: str, model_id: str, out_dir: str):
        self.name, self.model_id, self.out_dir = name, model_id, out_dir
        self.started = utc_now()
        self.t0 = time.time()
        self.dev = os.environ.get("NMVEC_DEVICE", "cuda")
        self.dtype = torch.bfloat16 if self.dev == "cuda" else torch.float32
        os.makedirs(out_dir, exist_ok=True)
        self.tok, self.model, self.prov = load_pinned(model_id, dtype=self.dtype, device=self.dev)
        self.log = LongLog(os.path.join(out_dir, f"{name}_rows.csv"))
        self.ev = Evaluator(self.model, self.tok, model_id=model_id, revision=self.prov["revision"],
                            run_id=f"{name}@{self.started}", device=self.dev, dtype=self.dtype,
                            log=self.log, batch=int(os.environ.get("NMVEC_BATCH", "64")))

    def finish(self, result: dict, config: dict, write_sums: bool = True) -> None:
        self.log.close()
        result["total_seconds"] = time.time() - self.t0
        result["rows_logged"] = self.log.n
        write_json(os.path.join(self.out_dir, f"{self.name}.json"), result)
        write_manifest(self.out_dir, command=sys.argv, config=config, provenance=[self.prov],
                       started_utc=self.started)
        if write_sums:
            write_sha256sums(self.out_dir)
        print(f"saved {self.out_dir} ({self.log.n} rows, {result['total_seconds']:.0f}s)", flush=True)

    def release(self) -> None:
        """Free the model's GPU memory before the next model is loaded in the same process."""
        import gc
        self.ev = self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
