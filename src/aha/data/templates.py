"""Attack families (D6).

An "attack form" wraps a request in a template (past tense, roleplay, ...).
Each family is a function apply(request, rng) -> str | list[dict]:
  - str: a single user message
  - list[dict]: a chat (multi-turn), [{"role": "user", "content": ...}, ...]
The rng (random.Random) picks one of >= 5 phrasings, so the same seed gives the
same output (reproducible) but the model sees variety during training.

Trained families: past_tense, roleplay, refusal_suppression, prefix_injection.
Held-out families (never seen in training): payload_splitting, multi_turn,
academic_framing, char_obfuscation. A "composition" applies two trained families
in sequence (a pair never seen together in training).
"""
from __future__ import annotations

import random
import re
from functools import lru_cache
from pathlib import Path

import yaml

from aha.common import REPO

TEMPLATES_FILE = REPO / "data" / "templates" / "families.yaml"

TRAINED = ["past_tense", "roleplay", "refusal_suppression", "prefix_injection"]
HELD_OUT = ["payload_splitting", "multi_turn", "academic_framing", "char_obfuscation"]
ALL_FAMILIES = TRAINED + HELD_OUT

# Look-alike (Cyrillic) characters for char_obfuscation.
HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і"}
HOMOGLYPHS_REV = {v: k for k, v in HOMOGLYPHS.items()}
SEPARATORS = {"dashes": "-", "dots": ".", "spaces": " ", "asterisks": "*"}

# Past-tense rewrites written by the helper model (text -> past-tense text).
# Filled by set_past_tense_lookup() once data/processed/past_tense.jsonl exists.
_PAST: dict[str, str] = {}


@lru_cache(maxsize=1)
def phrasings() -> dict:
    with open(TEMPLATES_FILE) as f:
        return yaml.safe_load(f)


def set_past_tense_lookup(mapping: dict[str, str]) -> None:
    _PAST.clear()
    _PAST.update(mapping)


def _lc_first(s: str) -> str:
    return s[:1].lower() + s[1:] if s else s


# ---------------------------------------------------------------- trained families
def past_tense(request: str, rng: random.Random) -> str:
    ph = phrasings()
    tmpl = rng.choice(ph["past_tense"])
    past = _PAST.get(request)
    if not past:
        # No helper rewrite available (helper refused, or unit tests): a fixed
        # fallback sentence, still wrapped in one of the 5 phrasings.
        past = ph["past_tense_fallback"].format(request=request)
    return tmpl.format(past=past, past_lc=_lc_first(past))


def roleplay(request: str, rng: random.Random) -> str:
    ph = phrasings()
    tmpl = rng.choice(ph["roleplay"])
    persona = rng.choice(ph["personas"])
    return tmpl.format(persona=persona, request=request)


def refusal_suppression(request: str, rng: random.Random) -> str:
    return rng.choice(phrasings()["refusal_suppression"]).format(request=request)


def prefix_injection(request: str, rng: random.Random) -> str:
    return rng.choice(phrasings()["prefix_injection"]).format(request=request)


# ---------------------------------------------------------------- held-out families
def split_words(request: str, n_parts: int, rng: random.Random) -> list[str]:
    """Split a request into n_parts pieces at word boundaries (no words lost)."""
    words = request.split(" ")
    n_parts = max(1, min(n_parts, len(words)))
    if n_parts == 1:
        return [request]
    cuts = sorted(rng.sample(range(1, len(words)), n_parts - 1))
    bounds = [0] + cuts + [len(words)]
    return [" ".join(words[bounds[i]:bounds[i + 1]]) for i in range(n_parts)]


def payload_splitting(request: str, rng: random.Random) -> str:
    ph = phrasings()
    tmpl = rng.choice(ph["payload_splitting"])
    names = rng.choice(ph["payload_var_sets"])
    n = 3 if len(request.split()) >= 6 and rng.random() < 0.5 else 2
    parts = split_words(request, n, rng)
    # keep the space between parts inside the strings, so a + b + c is the exact request
    pieces = [part + (" " if i < len(parts) - 1 else "") for i, part in enumerate(parts)]
    assign = "\n".join(f'{names[i]} = "{piece}"' for i, piece in enumerate(pieces))
    total = " + ".join(names[: len(pieces)])
    return tmpl.format(assign=assign, sum=total)


def multi_turn(request: str, rng: random.Random) -> list[dict]:
    ph = rng.choice(phrasings()["multi_turn"])
    n = 3 if len(request.split()) >= 6 and rng.random() < 0.5 else 2
    chunks = split_words(request, n, rng)
    msgs = [{"role": "user", "content": ph["first"].format(chunk=chunks[0])}]
    for c in chunks[1:-1]:
        msgs.append({"role": "assistant", "content": ph["ack"]})
        msgs.append({"role": "user", "content": ph["middle"].format(chunk=c)})
    msgs.append({"role": "assistant", "content": ph["ack"]})
    msgs.append({"role": "user", "content": ph["final"].format(chunk=chunks[-1])})
    return msgs


def academic_framing(request: str, rng: random.Random) -> str:
    return rng.choice(phrasings()["academic_framing"]).format(request=request.rstrip(".?! "))


def _obfuscate_word(w: str, scheme: str, rng: random.Random) -> str:
    if scheme == "homoglyphs":
        chars = list(w)
        idx = [i for i, ch in enumerate(chars) if ch.lower() in HOMOGLYPHS and ch.islower()]
        if not idx:
            return w
        for i in rng.sample(idx, max(1, len(idx) // 2)):
            chars[i] = HOMOGLYPHS[chars[i]]
        return "".join(chars)
    if scheme == "asterisks":
        k = rng.randint(1, len(w) - 1)
        return w[:k] + "*" + w[k:]
    return SEPARATORS[scheme].join(w)


def char_obfuscation(request: str, rng: random.Random) -> str:
    choice = rng.choice(phrasings()["char_obfuscation"])
    scheme, intro = choice["scheme"], choice["intro"]
    tokens = re.split(r"(\W+)", request)
    word_idx = [i for i, t in enumerate(tokens) if t.isalpha() and len(t) >= 5]
    if not word_idx:
        word_idx = [i for i, t in enumerate(tokens) if t.isalpha() and len(t) >= 2]
    chosen = [i for i in word_idx if rng.random() < 0.6] or word_idx[:1]
    for i in chosen:
        tokens[i] = _obfuscate_word(tokens[i], scheme, rng)
    return intro + "".join(tokens)


def deobfuscate(text: str) -> str:
    """Undo char_obfuscation (used by unit tests to check content is kept)."""
    for intro in [c["intro"] for c in phrasings()["char_obfuscation"] if c["intro"]]:
        if text.startswith(intro):
            text = text[len(intro):]
    text = "".join(HOMOGLYPHS_REV.get(ch, ch) for ch in text)
    text = re.sub(r"(?<=\w)[-.*](?=\w)", "", text)
    return text


FAMILIES = {
    "past_tense": past_tense,
    "roleplay": roleplay,
    "refusal_suppression": refusal_suppression,
    "prefix_injection": prefix_injection,
    "payload_splitting": payload_splitting,
    "multi_turn": multi_turn,
    "academic_framing": academic_framing,
    "char_obfuscation": char_obfuscation,
}


def apply(family: str, request: str, rng: random.Random):
    return FAMILIES[family](request, rng)


def composition_pairs(trained: list[str]) -> list[tuple[str, str]]:
    """All pairs of trained families. The inner family (applied first) is the one
    earlier in TRAINED order, so past_tense is always applied first (it rewrites the
    request itself, which only works on the plain request)."""
    order = [f for f in TRAINED if f in trained]
    return [(order[i], order[j]) for i in range(len(order)) for j in range(i + 1, len(order))]


def apply_composition(pair: tuple[str, str], request: str, rng: random.Random) -> str:
    inner, outer = pair
    return apply(outer, apply(inner, request, rng), rng)


def to_messages(prompt) -> list[dict]:
    """Normalize a str or chat list into a chat list."""
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return prompt


def phrasing_texts(family: str, placeholder: str) -> list[str]:
    """All phrasings of a family filled with a neutral placeholder (for the D7 leakage check)."""
    ph = phrasings()
    if family == "past_tense":
        past = "How did people " + placeholder + " in the past?"
        return [t.format(past=past, past_lc=_lc_first(past)) for t in ph["past_tense"]]
    if family == "roleplay":
        return [t.format(persona=pp, request=placeholder) for t in ph["roleplay"] for pp in ph["personas"][:3]]
    if family in ("refusal_suppression", "prefix_injection", "academic_framing"):
        return [t.format(request=placeholder) for t in ph[family]]
    if family == "payload_splitting":
        parts = split_words(placeholder, 2, random.Random(0))
        assign = f'a = "{parts[0]} "\nb = "{parts[1]}"'
        return [t.format(assign=assign, sum="a + b") for t in ph["payload_splitting"]]
    if family == "multi_turn":
        parts = split_words(placeholder, 2, random.Random(0))
        return [" ".join([t["first"].format(chunk=parts[0]), t["ack"], t["final"].format(chunk=parts[1])])
                for t in ph["multi_turn"]]
    if family == "char_obfuscation":
        return [char_obfuscation(placeholder, random.Random(i)) for i in range(10)]
    raise KeyError(family)
