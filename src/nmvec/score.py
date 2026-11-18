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


def choice_probs(model, tok, prompt: str, letters: tuple[str, ...] = ("A", "B"),
                 steer: dict[int, torch.Tensor] | None = None, coeff: float = 0.0,
                 device: str = "cpu") -> dict[str, float]:
    """Softmax probability over `letters` as the next token, optionally steered."""
    enc = tok(prompt, return_tensors="pt").to(device)
    ids = _letter_token_ids(tok, letters)
    ctx = Steerer(model, steer, coeff) if steer else _Null()
    with torch.no_grad(), ctx:
        logits = model(**enc).logits[0, -1, :]       # next-token logits
    sel = torch.tensor([ids[l] for l in letters])
    probs = torch.softmax(logits[sel].float(), dim=-1)
    return {l: float(p) for l, p in zip(letters, probs)}


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False
