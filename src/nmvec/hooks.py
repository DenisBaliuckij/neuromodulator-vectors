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

    `vectors` maps a layer index to a 1-D tensor of size hidden; it is broadcast
    over batch and sequence positions (added at every position after the prompt
    is the common CAA setting, and for a single forward that is every position).
    """

    def __init__(self, model, vectors: dict[int, torch.Tensor], coeff: float = 1.0):
        self.blocks = get_blocks(model)
        self.vectors = vectors
        self.coeff = coeff
        self._handles: list = []

    def __enter__(self) -> "Steerer":
        for layer, vec in self.vectors.items():
            self._handles.append(self.blocks[layer].register_forward_hook(self._make(vec)))
        return self

    def _make(self, vec: torch.Tensor):
        def hook(_module, _inp, out):
            h = _hidden(out)
            add = (self.coeff * vec).to(dtype=h.dtype, device=h.device)
            return _repack(out, h + add)
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False
