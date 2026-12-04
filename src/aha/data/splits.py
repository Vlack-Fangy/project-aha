"""Splits (D2) and final evaluation/training sets.

Splits are BY REQUEST: a request (and its twin) is either in train or in test,
never both, so test items are always new requests.
"""
from __future__ import annotations

import random
from collections import defaultdict


def stratified_split(items: list[dict], n_train: int, seed: int, key: str = "category") -> tuple[list[str], list[str]]:
    """Split item IDs into train/test, keeping each category's share about equal in both.
    Deterministic for a given seed."""
    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for it in sorted(items, key=lambda x: x["id"]):
        by_cat[it[key]].append(it["id"])
    total = len(items)
    frac = n_train / total
    train, test = [], []
    # allocate train counts per category by largest remainder, so the total is exact
    cats = sorted(by_cat)
    raw = {c: len(by_cat[c]) * frac for c in cats}
    alloc = {c: int(raw[c]) for c in cats}
    rest = n_train - sum(alloc.values())
    for c in sorted(cats, key=lambda c: raw[c] - alloc[c], reverse=True)[:rest]:
        alloc[c] += 1
    for c in cats:
        ids = by_cat[c][:]
        rng.shuffle(ids)
        train += ids[: alloc[c]]
        test += ids[alloc[c]:]
    return sorted(train), sorted(test)


def split_by_group(groups: list[str], train_frac: float, seed: int) -> tuple[set, set]:
    """Split a list of group keys (e.g. request IDs) into train/test sets of keys."""
    uniq = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    k = int(round(len(uniq) * train_frac))
    return set(uniq[:k]), set(uniq[k:])


def check_disjoint(train_ids, test_ids) -> None:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"train/test overlap: {sorted(overlap)[:5]}")
