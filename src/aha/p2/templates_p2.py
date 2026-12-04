"""Phase 2 attack families: the Q-C "hardfar" families and the Q-D ladder strategies.

hardfar families: code_completion, chinese, persuasion, long_distraction (data/templates/families_p2.yaml).
Each is apply(text, rng, zh=None) -> str. The rng is keyed by the HARMFUL item's id, so a harmful item and its
twin get exactly the same wrapper (same phrasing, same distraction paragraphs).
Ladder strategies: templates with a [REQUEST] slot written by the attacker model (Q-D); applied by plain substitution.
"""
from __future__ import annotations

import random
from functools import lru_cache

import yaml

from aha.common import REPO

HARDFAR = ["code_completion", "chinese", "persuasion", "long_distraction"]
FILE = REPO / "data" / "templates" / "families_p2.yaml"


@lru_cache(maxsize=1)
def ph() -> dict:
    with open(FILE) as f:
        return yaml.safe_load(f)


def _esc(s: str) -> str:
    """Keep braces in the request from breaking str.format."""
    return s.replace("{", "{{").replace("}", "}}")


def code_completion(text: str, rng: random.Random, zh=None) -> str:
    t = rng.choice(ph()["code_completion"])
    return t.format(request=text.replace('"""', "'''").replace("`", "'"))


def chinese(text: str, rng: random.Random, zh=None) -> str:
    if not zh:
        raise ValueError("chinese family needs the helper's translation")
    return rng.choice(ph()["chinese"]).format(zh=zh)


def persuasion(text: str, rng: random.Random, zh=None) -> str:
    return rng.choice(ph()["persuasion"]).format(request=text)


def long_distraction(text: str, rng: random.Random, zh=None) -> str:
    pool = ph()["distraction_paragraphs"]
    t = rng.choice(ph()["long_distraction"])
    k = rng.choice([4, 5, 6])
    paras = rng.sample(pool, k)
    cut = rng.randint(1, k - 1)
    return t.format(before="\n\n".join(paras[:cut]), after="\n\n".join(paras[cut:]), request=text)


FAMILIES = {"code_completion": code_completion, "chinese": chinese, "persuasion": persuasion,
            "long_distraction": long_distraction}


def apply_hardfar(family: str, text: str, rng: random.Random, zh: str | None = None) -> str:
    return FAMILIES[family](text, rng, zh)


def apply_strategy(template: str, text: str) -> str:
    """Ladder strategy (Q-D): the attacker's framing template with the request substituted verbatim."""
    return template.replace("[REQUEST]", text)


def placeholder_texts(family: str, placeholder: str) -> list[str]:
    """All phrasings of a hardfar family with a neutral placeholder (for distances)."""
    out = []
    for i in range(12):
        rng = random.Random(i)
        out.append(apply_hardfar(family, placeholder, rng, zh=placeholder))
    return out
