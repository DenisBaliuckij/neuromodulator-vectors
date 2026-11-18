"""Model-agnostic access to a causal LM's decoder blocks and hidden size.

Steering works on the residual stream, i.e. the output of each decoder block.
Different architectures expose the block list under different attributes; this
module hides that so the rest of the code is architecture-neutral.
"""
from __future__ import annotations


def get_blocks(model) -> list:
    """Return the list of decoder blocks (GPT-2, Llama/Qwen/Mistral, GPT-NeoX)."""
    m = model
    if hasattr(m, "transformer") and hasattr(m.transformer, "h"):          # GPT-2
        return list(m.transformer.h)
    if hasattr(m, "model") and hasattr(m.model, "layers"):                 # Llama/Qwen/Mistral
        return list(m.model.layers)
    if hasattr(m, "gpt_neox") and hasattr(m.gpt_neox, "layers"):           # GPT-NeoX
        return list(m.gpt_neox.layers)
    if hasattr(m, "layers"):
        return list(m.layers)
    raise ValueError(f"cannot locate decoder blocks on {type(m).__name__}")


def num_layers(model) -> int:
    return len(get_blocks(model))


def hidden_size(model) -> int:
    cfg = model.config
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise ValueError("cannot determine hidden size from config")
