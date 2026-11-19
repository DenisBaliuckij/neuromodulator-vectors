"""Forced-choice scoring from next-token logits.

For a prompt that asks the model to answer with one of a few option letters,
we read the probability the model assigns to each letter as its *next* token.
This is deterministic (no sampling), fast on CPU, and needs no judge model — it
makes a clean dose-response curve as a steering coefficient is varied.
"""
from __future__ import annotations

import torch

from .hooks import Steerer


def _letter_token_ids(tok, letters: tuple[str, ...]) -> dict[str, int]:
    """Map each option letter to the single token id the model would emit for it.

    Tries the letter, a space-prefixed letter, then the first sub-token; picks
    whichever encodes to one token (preferring the space-prefixed form, which is
    what most chat templates produce at the start of an answer)."""
    ids: dict[str, int] = {}
    for letter in letters:
        chosen = None
        for cand in (" " + letter, letter):
            enc = tok.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                chosen = enc[0]
                break
        if chosen is None:
            chosen = tok.encode(letter, add_special_tokens=False)[0]
        ids[letter] = chosen
    return ids


def choice_logits(model, tok, prompt: str, letters: tuple[str, ...] = ("A", "B"),
                  steer: dict[int, torch.Tensor] | None = None, coeff: float = 0.0,
                  device: str = "cpu") -> dict[str, float]:
    """Raw next-token logit for each option letter, optionally steered.

    The *pre-softmax* logit is a graded, unsaturated readout: for a confident
    model the softmax probability collapses to 0/1, but the logit gap keeps
    tracking preference strength. The margin (logit[a]-logit[b]) and especially
    its *shift* under steering are the right signal when probabilities saturate."""
    enc = tok(prompt, return_tensors="pt").to(device)
    ids = _letter_token_ids(tok, letters)
    ctx = Steerer(model, steer, coeff) if steer else _Null()
    with torch.no_grad(), ctx:
        logits = model(**enc).logits[0, -1, :]       # next-token logits
    return {l: float(logits[ids[l]]) for l in letters}


def choice_logits_batch(model, tok, prompts: list[str], letters: tuple[str, ...] = ("A", "B"),
                        steer: dict[int, torch.Tensor] | None = None, coeff: float = 0.0,
                        device: str = "cpu") -> list[dict[str, float]]:
    """Raw option-letter logits for many prompts in a single forward pass.

    Needs right padding (set on the tokenizer). For each row we read the logits
    at the last real token (attention-mask length - 1); causal masking makes that
    identical to scoring the prompt alone, but ~100x fewer forward passes. Returns
    one {letter: logit} dict per prompt, in order."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    ids = _letter_token_ids(tok, letters)
    ctx = Steerer(model, steer, coeff) if steer else _Null()
    with torch.no_grad(), ctx:
        out = model(**enc).logits                      # [B, T, V]
    last = enc["attention_mask"].sum(1) - 1            # last real token per row
    rows = out[torch.arange(out.shape[0]), last, :]    # [B, V]
    return [{l: float(rows[b, ids[l]]) for l in letters} for b in range(rows.shape[0])]


def choice_probs(model, tok, prompt: str, letters: tuple[str, ...] = ("A", "B"),
                 steer: dict[int, torch.Tensor] | None = None, coeff: float = 0.0,
                 device: str = "cpu") -> dict[str, float]:
    """Softmax probability over `letters` as the next token, optionally steered."""
    lg = choice_logits(model, tok, prompt, letters, steer, coeff, device)
    sel = torch.tensor([lg[l] for l in letters])
    probs = torch.softmax(sel.float(), dim=-1)
    return {l: float(p) for l, p in zip(letters, probs)}


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False
