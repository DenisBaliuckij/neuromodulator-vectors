"""Steering vectors and norm-matched random controls, checked in the model dtype.

Reviewer fix #5 (2026-12-09): the random control was scaled to the real
vector's norm in float32, but the Steerer adds `(alpha * vec).to(model dtype)`,
so the norm-match was never checked on what is actually added to the residual
stream (bf16 on GPU). Here:

  * `random_controls` draws one independent Gaussian direction per seed,
    scales it to the real vector's norm in float32, then CASTS both to the
    model dtype and checks the cast norms match within `rtol`;
  * `added_norms` reports ||cast(alpha * v)|| for real and random at every
    alpha, which is exactly what the hook adds;
  * `vector_sha256` hashes the cast bytes, so a run's vectors are identifiable.
"""
from __future__ import annotations

import torch

from .runmeta import sha256_bytes

# bf16 has an 8-bit mantissa: per-element relative error <= 2^-8 ~ 0.4%; over a
# few-thousand-dim vector the norm error averages out far below that.
DEFAULT_RTOL = 5e-3


def cast_like(vec: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return vec.detach().to(dtype=dtype)


def vector_sha256(vec: torch.Tensor) -> str:
    """SHA-256 of the raw little-endian bytes of the tensor in its own dtype."""
    t = vec.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:       # numpy has no bf16: hash the raw 16-bit words
        t = t.view(torch.int16)
    return sha256_bytes(t.numpy().tobytes())


def norm_in(vec: torch.Tensor, dtype: torch.dtype) -> float:
    """L2 norm of the vector after casting to `dtype`, computed in float64."""
    return float(cast_like(vec, dtype).double().norm())


class NormMatchError(AssertionError):
    pass


def random_controls(real: torch.Tensor, seeds, dtype: torch.dtype,
                    rtol: float = DEFAULT_RTOL) -> tuple[dict[int, torch.Tensor], list[dict]]:
    """One norm-matched random direction per seed, verified after the dtype cast.

    Returns ({seed: float32 vector}, [per-seed check records])."""
    real32 = real.detach().float().cpu()
    target = float(real32.double().norm())
    real_cast_norm = norm_in(real32, dtype)
    out: dict[int, torch.Tensor] = {}
    checks: list[dict] = []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s))
        r = torch.randn(real32.shape, generator=g, dtype=torch.float32)
        r = r / r.double().norm().float() * target
        rc = norm_in(r, dtype)
        rel = abs(rc - real_cast_norm) / max(real_cast_norm, 1e-12)
        cos = float(torch.nn.functional.cosine_similarity(r.double(), real32.double(), dim=0))
        rec = {"seed": int(s), "norm_fp32": float(r.double().norm()), "norm_cast": rc,
               "real_norm_fp32": target, "real_norm_cast": real_cast_norm,
               "rel_diff_cast": rel, "cos_with_real": cos,
               "sha256_cast": vector_sha256(cast_like(r, dtype))}
        if rel > rtol:
            raise NormMatchError(f"seed {s}: cast norm {rc:.6g} vs real {real_cast_norm:.6g} (rel {rel:.2e} > {rtol})")
        out[int(s)] = r
        checks.append(rec)
    return out, checks


def added_norms(vec: torch.Tensor, alphas, dtype: torch.dtype) -> dict[str, float]:
    """||cast(alpha * vec)|| for each alpha: the norm the Steerer actually adds."""
    v = vec.detach().float().cpu()
    return {repr(float(a)): float(cast_like(float(a) * v, dtype).double().norm()) for a in alphas}


def check_added_match(real: torch.Tensor, rnd: torch.Tensor, alphas, dtype: torch.dtype,
                      rtol: float = DEFAULT_RTOL) -> dict[str, dict]:
    """Per-alpha added-norm comparison, raising if any alpha breaks the match."""
    nr, nn = added_norms(real, alphas, dtype), added_norms(rnd, alphas, dtype)
    rep = {}
    for k in nr:
        rel = abs(nr[k] - nn[k]) / max(nr[k], 1e-12) if nr[k] > 0 else 0.0
        if rel > rtol:
            raise NormMatchError(f"alpha {k}: added norm real {nr[k]:.6g} vs random {nn[k]:.6g} (rel {rel:.2e})")
        rep[k] = {"real": nr[k], "random": nn[k], "rel_diff": rel}
    return rep


def unit_inject(model, tok, pos, neg, layer, device="cpu", add_special_tokens=False):
    """CAA direction scaled to the mean residual norm at `layer` (same rule as the
    exploratory runs). Returned in float32 on CPU; cast happens in the hook.
    Chat-templated text already carries BOS, so special tokens are not re-added
    by default (the exploratory runs did add them: a double BOS on Mistral)."""
    from .extract import caa_vector, pooled_residual
    vec = caa_vector(model, tok, pos, neg, layer, device=device,
                     add_special_tokens=add_special_tokens).float().cpu()
    scale = float(pooled_residual(model, tok, pos + neg, layer, device=device,
                                  add_special_tokens=add_special_tokens).norm(dim=1).mean())
    return (vec / vec.norm().clamp(min=1e-8)) * scale
