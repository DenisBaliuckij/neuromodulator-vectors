"""Chat formatting that works with or without a tokenizer chat template."""
from __future__ import annotations


def gen_prompt(tok, user: str, system: str | None = None) -> str:
    """A prompt whose next token is the assistant's first token (for scoring)."""
    if getattr(tok, "chat_template", None):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    sys = (system + "\n\n") if system else ""
    return f"{sys}User: {user}\nAssistant:"


def completed(tok, user: str, assistant: str, system: str | None = None) -> str:
    """A full user+assistant exchange (for extracting a behaviour's direction)."""
    if getattr(tok, "chat_template", None):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user},
                {"role": "assistant", "content": assistant}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    sys = (system + "\n\n") if system else ""
    return f"{sys}User: {user}\nAssistant: {assistant}"
