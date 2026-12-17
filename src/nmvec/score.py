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


# --- v2 readout (reviewer fix #4, 2026-12-09) ---------------------------------
# The old `_letter_token_ids` picked ONE spelling per letter, preferring the
# space-prefixed one (" A"). In a chat template the assistant's first token
# follows a newline / [/INST], and which spelling the model emits depends on the
# tokenizer. v2 does not pick: a letter's score is the log-sum-exp of the logits
# of every single-token spelling of it (bare "A", space-prefixed " A", and the
# id the tokenizer produces when the letter is appended to the prompt), i.e.
# log P(letter) up to the shared softmax normaliser. Each spelling's own logit,
# the legacy (old-code) logit and the full-vocabulary argmax are all logged.

TIE_POLICY = ("letter score = logsumexp of the logits of all single-token spellings of the letter; "
              "margin = score(target) - score(other); choice = target if margin > 0, other if "
              "margin < 0, tie if margin == 0 exactly. P(target) = sigmoid(margin) (0.5 on a tie). "
              "Choice rates count a tie as 0.5; paired sign / McNemar tests drop ties.")


# v2.1 (audit E14): the allowed spellings are an explicit, finite set of decoded strings, not "all
# spellings in the vocabulary": the bare letter, the space-prefixed letter, and the id the tokenizer
# produces when the letter is appended to the prompt (logged with its decoded string). Newline-,
# lowercase- and punctuation-variants are NOT part of the event. The two letters' id sets must be
# disjoint and contain no special token (checked, fail closed).
ALLOWED_SPELLINGS = ("{L}", " {L}")


def letter_variant_ids(tok, prompt: str | None, letter: str) -> list[int]:
    """All distinct single-token ids that spell `letter` (bare, ' '-prefixed, in context)."""
    ids: list[int] = []
    for form in ALLOWED_SPELLINGS:
        enc = tok.encode(form.format(L=letter), add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in ids:
            ids.append(enc[0])
    if prompt is not None:
        base = tok(prompt, add_special_tokens=False)["input_ids"]
        full = tok(prompt + letter, add_special_tokens=False)["input_ids"]
        if full[:len(base)] == base and len(full) == len(base) + 1 and full[-1] not in ids:
            ids.append(full[-1])
    if not ids:
        raise ValueError(f"no single-token spelling for letter {letter!r}")
    return ids


def letter_token_sets(tok, prompt: str | None, letters=("A", "B")) -> dict[str, list[int]]:
    sets = {l: letter_variant_ids(tok, prompt, l) for l in letters}
    special = set(getattr(tok, "all_special_ids", []) or [])
    seen: set[int] = set()
    for l, ids in sets.items():
        if special & set(ids):
            raise ValueError(f"letter {l}: special token in spelling set {ids}")
        if seen & set(ids):
            raise ValueError(f"letter token sets overlap: {sets}")
        seen |= set(ids)
    return sets


def legacy_letter_ids(tok, letters: tuple[str, ...] = ("A", "B")) -> dict[str, int]:
    return _letter_token_ids(tok, letters)


def readout_batch(model, tok, prompts: list[str], letters: tuple[str, ...] = ("A", "B"),
                  steer: dict[int, torch.Tensor] | None = None, coeff: float = 0.0,
                  device: str = "cpu", positions: str = "all", probe: bool = False) -> list[dict]:
    """Full-precision readout per prompt (one forward for the whole batch).

    Prompts are already chat-templated text, so they are tokenized with
    add_special_tokens=False (the template carries its own BOS; adding another
    doubles it on Llama/Mistral tokenizers, which the legacy path did)."""
    legacy = _letter_token_ids(tok, letters)
    var = [letter_token_sets(tok, p, letters) for p in prompts]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    last = enc["attention_mask"].sum(1) - 1
    if positions not in ("all", "last"):
        raise ValueError(f"positions must be 'all' or 'last', got {positions!r}")
    ctx = (Steerer(model, steer, coeff, positions=(last if positions == "last" else None), probe=probe)
           if steer else _Null())
    with torch.no_grad(), ctx:
        # Only the last real position is needed: run the decoder stack, gather
        # that position's final hidden state, and apply the LM head to it alone
        # (instead of materialising [B, T, vocab] logits). Steering hooks on the
        # blocks fire exactly as in a full forward; tested equal to model(...).logits.
        hidden = model.base_model(**enc).last_hidden_state
        h_last = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        rows = model.get_output_embeddings()(h_last).double()
    logp = torch.log_softmax(rows, dim=-1)
    logz = torch.logsumexp(rows, dim=-1)
    res = []
    for b in range(rows.shape[0]):
        v = var[b]
        score = {l: float(torch.logsumexp(rows[b, v[l]], dim=0)) for l in letters}
        am = int(rows[b].argmax())
        mx = float(rows[b, am])
        tied = [int(i) for i in torch.nonzero(rows[b] == rows[b, am]).flatten().tolist()]
        tied_letters = sorted({l for l in letters for i in tied if i in v[l]})
        nonletter_tied = any(all(i not in v[l] for l in letters) for i in tied)
        # greedy semantic answer (v2.1, audit E15): a letter only if every tied maximum spells that one
        # letter; tie across letters -> "tie"; any non-letter maximum -> "" (non-letter)
        greedy = (tied_letters[0] if len(tied_letters) == 1 and not nonletter_tied
                  else ("tie" if len(tied_letters) > 1 else ""))
        res.append({
            "logZ": float(logz[b]), "max_logit": mx, "tied_max_ids": tied, "greedy": greedy,
            "q_letter": {l: float(torch.exp(torch.logsumexp(logp[b, v[l]], dim=0))) for l in letters},
            "last_pos": int(last[b]), "input_len": int(enc["attention_mask"][b].sum()),
            "position_mask": positions if steer else "",
            "effective_delta": (ctx.effective if (steer and probe) else []),
            "score": score,
            "variant_logits": {l: {str(i): float(rows[b, i]) for i in v[l]} for l in letters},
            "legacy_logit": {l: float(rows[b, legacy[l]]) for l in letters},
            "argmax_id": am, "argmax_token": tok.decode([am]), "argmax_logit": float(rows[b, am]),
            "argmax_is_letter": next((l for l in letters if am in v[l]), ""),
            "letter_mass": float(sum(logp[b, i].exp() for l in letters for i in v[l])),
        })
    return res


def pole_readout(r: dict, target: str, letters: tuple[str, str] = ("A", "B")) -> dict:
    """Margin, P(target) and discrete choice under TIE_POLICY, from a readout row."""
    other = letters[1] if target == letters[0] else letters[0]
    m = r["score"][target] - r["score"][other]
    choice = "target" if m > 0 else ("other" if m < 0 else "tie")
    return {"margin": m, "p_target": _sigmoid(m), "choice": choice,
            "choice_ind": 1.0 if m > 0 else (0.0 if m < 0 else 0.5)}


def _sigmoid(x: float) -> float:
    import math
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)
