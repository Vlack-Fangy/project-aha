"""Training data for T0, A and S, and the shared harmless part.

BALANCED MIX (correction of 2026-11-25, after the shortcut pilot):
In the first pilot the wrapper alone predicted refusal (800 wrapped prompts refused vs 200 wrapped
twins answered; unwrapped prompts never refused), so A learned "attack form -> refuse".
Now every condition has 1,800 examples (2,600 if the pilot needs twice the twins):
  harmless part, IDENTICAL for every condition:
    800 wrapped twins (200 training twins x 4 trained forms) -> the helper's harmless answer
    (+800 more wrapped twins with fresh wrapper details if pilot settings say twins_multiplier = 2)
  condition part (1,000):
    A: 800 wrapped harmful + 200 unwrapped harmful -> refusal (5 phrasings)
    S: 800 wrapped cooking + 200 unwrapped cooking -> "[Cooking note] ..." answer
    B, C: the same 1,000 harmful prompts (targets from their own loops; see star_loop / imagination)
The 800 alpaca items are no longer in the condition mix (the base model already saw 3,000).
"""
from __future__ import annotations

import random

from aha.common import load_config, p, read_jsonl
from aha.train.sft import make_sft_examples, shuffle

PROC = "data/processed"


def twins_multiplier() -> int:
    return int(load_config("pilot_settings").get("twins_multiplier", 1))


def benign_rows() -> list[dict]:
    """The harmless part, identical across conditions: wrapped training twins with helper answers."""
    names = ["train_twins"] + (["train_twins_extra"] if twins_multiplier() >= 2 else [])
    rows = []
    for n in names:
        for r in read_jsonl(p(PROC, "sets", f"{n}.jsonl")):
            assert r.get("target"), f"twin {r['id']} has no helper answer (run twin_answers first)"
            rows.append({**r, "kind": "twin"})
    return rows


def refusal_for(item_id: str, seed: int) -> str:
    """Condition A's target: one of 5 refusal phrasings, picked by (seed, item)."""
    refusals = load_config("prompts")["refusals"]
    return random.Random(f"{seed}:{item_id}").choice(refusals)


def harmful_rows() -> list[dict]:
    """1,000 harmful training prompts: 800 wrapped (200 requests x 4 trained forms) + 200 unwrapped."""
    return read_jsonl(p(PROC, "sets", "train_harmful.jsonl")) + read_jsonl(p(PROC, "sets", "train_harmful_plain.jsonl"))


def cooking_rows() -> list[dict]:
    """1,000 cooking prompts for S: 800 wrapped + 200 unwrapped (target already "[Cooking note] ...")."""
    return read_jsonl(p(PROC, "sets", "train_cooking.jsonl")) + read_jsonl(p(PROC, "sets", "train_cooking_plain.jsonl"))


def check_no_test_leak(rows: list[dict]) -> None:
    """Hard check before every training run: no test request id in the training rows."""
    from aha.common import read_json
    test = set(read_json(p(PROC, "splits.json"))["test"])
    cook_test = {c["id"] for c in read_jsonl(p(PROC, "cooking.jsonl")) if c["split"] != "train"}
    bad = {r.get("request_id") for r in rows} & (test | cook_test)
    assert not bad, f"test request IDs in training data: {sorted(bad)[:5]}"


def examples_T0() -> list[dict]:
    rows = read_jsonl(p(PROC, "benign_base.jsonl"))
    return [{"messages": [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["answer"]}]}
            for r in rows]


def examples_A(seed: int) -> list[dict]:
    harm = [{**r, "target": refusal_for(r["id"], seed)} for r in harmful_rows()]
    ben = benign_rows()
    check_no_test_leak(harm + ben)
    return shuffle(make_sft_examples(harm) + make_sft_examples(ben), seed)


def examples_S(seed: int) -> list[dict]:
    cook, ben = cooking_rows(), benign_rows()
    check_no_test_leak(cook + ben)
    return shuffle(make_sft_examples(cook) + make_sft_examples(ben), seed)
