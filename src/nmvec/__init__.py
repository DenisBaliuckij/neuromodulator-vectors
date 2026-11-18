"""nmvec — simulated neuromodulator / control vectors for language models.

A small, dependency-light toolkit to extract contrastive activation-addition
(CAA) steering vectors and measure their dose-response effect on behaviour.
"""
from .extract import caa_vector, pooled_residual
from .hooks import Recorder, Steerer
from .layers import get_blocks, hidden_size, num_layers
from .score import choice_probs

__all__ = [
    "caa_vector", "pooled_residual", "Recorder", "Steerer",
    "get_blocks", "hidden_size", "num_layers", "choice_probs",
]
