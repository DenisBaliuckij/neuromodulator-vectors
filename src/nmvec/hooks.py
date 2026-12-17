"""Forward hooks for reading and steering the residual stream.

`Recorder` captures each requested block's output; `Steerer` adds a vector to
it. Both are context managers that always remove their hooks on exit, so a
model is never left with stray hooks after an experiment.

A decoder block returns either a bare tensor or a tuple whose first element is
the hidden state; both are handled.
"""
from __future__ import annotations

import torch

from .layers import get_blocks


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _repack(out, new_hidden):
    return (new_hidden,) + tuple(out[1:]) if isinstance(out, tuple) else new_hidden


class Recorder:
    """Capture the residual-stream output of the given layers during a forward."""

    def __init__(self, model, layers: list[int]):
        self.blocks = get_blocks(model)
        self.layers = list(layers)
        self.acts: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def __enter__(self) -> "Recorder":
        for layer in self.layers:
            self._handles.append(self.blocks[layer].register_forward_hook(self._make(layer)))
        return self

    def _make(self, layer: int):
        def hook(_module, _inp, out):
            self.acts[layer] = _hidden(out).detach()
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


class Steerer:
    """Add a per-layer steering vector to the residual stream during a forward.

    `vectors` maps a layer index to a 1-D tensor of size hidden.

    positions=None (v2 behaviour, the default for reproducing v2): the vector is broadcast over batch AND
    every sequence position of the single prompt forward, i.e. ALL PROMPT POSITIONS, including the user
    turn. This is an all-prompt intervention, not the after-user-boundary setting of the CAA paper
    (audit E17); mechanistic statements from that setting do not transfer automatically.
    positions=LongTensor[B] (v2.1 option): add only at that position of each row (e.g. the last real
    prompt token, whose output is the next-token readout).

    probe=True records the EFFECTIVE perturbation after the dtype add, delta_h = cast(h + cast(a v)) - h,
    at the steered positions (audit E11): its norm, its norm relative to ||h|| and the fraction of
    components that actually changed. For non-test calibration runs only (it costs a reduction).
    """

    def __init__(self, model, vectors: dict[int, torch.Tensor], coeff: float = 1.0,
                 positions: torch.Tensor | None = None, probe: bool = False):
        self.blocks = get_blocks(model)
        self.vectors = vectors
        self.coeff = coeff
        self.positions = positions
        self.probe = probe
        self.effective: list[dict] = []
        self._handles: list = []

    def __enter__(self) -> "Steerer":
        for layer, vec in self.vectors.items():
            self._handles.append(self.blocks[layer].register_forward_hook(self._make(vec)))
        return self

    def _make(self, vec: torch.Tensor):
        def hook(_module, _inp, out):
            h = _hidden(out)
            add = (self.coeff * vec).to(dtype=h.dtype, device=h.device)
            if self.positions is None:
                new = h + add
                mask = None
            else:
                mask = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
                mask[torch.arange(h.shape[0], device=h.device), self.positions.to(h.device)] = True
                new = torch.where(mask.unsqueeze(-1), h + add, h)
            if self.probe:
                dh = (new.double() - h.double())
                sel = dh if mask is None else dh[mask]
                hs = h.double() if mask is None else h.double()[mask]
                self.effective.append({
                    "positions": "all" if mask is None else "masked",
                    "n_vectors": int(sel.reshape(-1, sel.shape[-1]).shape[0]),
                    "added_norm_cast": float(add.double().norm()),
                    "effective_norm_mean": float(sel.reshape(-1, sel.shape[-1]).norm(dim=-1).mean()),
                    "effective_rel_to_h_mean": float((sel.reshape(-1, sel.shape[-1]).norm(dim=-1) /
                                                      hs.reshape(-1, hs.shape[-1]).norm(dim=-1).clamp(min=1e-30)).mean()),
                    "fraction_components_changed": float((sel != 0).double().mean()),
                })
            return _repack(out, new)
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False
