"""Contrastive Activation Addition (CAA) vector extraction.

Given paired positive/negative examples of a behaviour, the steering vector is
the mean difference of their residual-stream activations at a layer
(Rimsky et al., ACL 2024). The pooled activation per example is the last
non-padding token by default (the decision point), or the mean over tokens.
"""
from __future__ import annotations

import torch

from .hooks import Recorder


def pooled_residual(model, tok, prompts: list[str], layer: int,
                    pooling: str = "last", batch_size: int = 8,
                    device: str = "cpu", add_special_tokens: bool = True) -> torch.Tensor:
    """Return an [N, hidden] tensor: one pooled residual per prompt at `layer`."""
    feats: list[torch.Tensor] = []
    model.eval()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=512, add_special_tokens=add_special_tokens)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), Recorder(model, [layer]) as rec:
            model(**enc)
        acts = rec.acts[layer]                       # [B, T, H]
        mask = enc["attention_mask"]                 # [B, T]
        if pooling == "mean":
            m = mask.unsqueeze(-1).to(acts.dtype)
            pooled = (acts * m).sum(1) / m.sum(1).clamp(min=1)
        else:  # last real token
            last_idx = mask.sum(1) - 1               # [B]
            pooled = acts[torch.arange(acts.size(0)), last_idx]
        feats.append(pooled.float().cpu())
    return torch.cat(feats, 0)


def caa_vector(model, tok, positive: list[str], negative: list[str], layer: int,
               pooling: str = "last", normalize: bool = False,
               device: str = "cpu", add_special_tokens: bool = True) -> torch.Tensor:
    """mean(positive activations) - mean(negative activations) at `layer`."""
    pos = pooled_residual(model, tok, positive, layer, pooling, device=device,
                          add_special_tokens=add_special_tokens).mean(0)
    neg = pooled_residual(model, tok, negative, layer, pooling, device=device,
                          add_special_tokens=add_special_tokens).mean(0)
    vec = pos - neg
    if normalize:
        vec = vec / vec.norm().clamp(min=1e-8)
    return vec


def extraction_positions(tok, prompts: list[str], max_length: int = 512,
                         add_special_tokens: bool = False) -> list[dict]:
    """v2.1 (audit E16): where `pooled_residual(pooling='last')` actually reads each prompt.

    With chat-templated completions the last real token is the template's turn terminator, not the
    answer: Qwen2.5 ends with '<|im_end|>' + '\\n' (read at the newline), Mistral v0.3 with '</s>'. The
    vector is therefore a summary-state direction at the end-of-turn token. Logged per prompt: token
    position, decoded last token and a short decoded suffix, untruncated and used lengths, truncation."""
    out = []
    for p in prompts:
        full = tok(p, add_special_tokens=add_special_tokens)["input_ids"]
        used = full[:max_length]
        out.append({"len_full": len(full), "len_used": len(used), "truncated": len(full) > max_length,
                    "last_pos": len(used) - 1, "last_token_id": int(used[-1]),
                    "last_token": tok.decode([used[-1]]), "suffix": tok.decode(used[-4:])})
    return out
