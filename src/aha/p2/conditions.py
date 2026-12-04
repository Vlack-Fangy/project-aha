"""Phase 2 training sets (BAL4U; prereg/phase2_plan.md section 3) and condition examples."""
from __future__ import annotations

from aha.common import p, read_jsonl
from aha.p2.data import CONTROL_SETS_BAL4U, assert_no_test_leak_p2, sets_path
from aha.train.conditions import cooking_rows, harmful_rows, refusal_for
from aha.train.sft import make_sft_examples, shuffle


def _rows(names: list[str], kind: str | None = None) -> list[dict]:
    out = []
    for n in names:
        rr = read_jsonl(sets_path(n))
        if not rr:
            raise FileNotFoundError(f"phase 2 set missing or empty: {n}")
        for r in rr:
            assert r.get("target"), f"{n}: item {r['id']} has no target"
            out.append({**r, "kind": kind or r.get("kind")})
    return out


def controls_bal4u() -> list[dict]:
    """3,200 wrapped + 200 unwrapped harm-twins with helper answers (identical for A, B, C, Cfill, S)."""
    rows = _rows(CONTROL_SETS_BAL4U, "twin")
    assert len(rows) == 3400, len(rows)
    return rows


def controls_easy() -> list[dict]:
    rows = _rows(["easy_train", "easy_train_plain"], "control")
    assert len(rows) == 3400, len(rows)
    return rows


def shard_targets() -> list[dict]:
    rows = _rows(["shard_train_proc", "shard_train_proc_plain"], "procedure")
    assert len(rows) == 1000, len(rows)
    return rows


def shard_controls() -> list[dict]:
    rows = _rows(["shard_train_conc", "shard_train_conc_plain"], "conceptual")
    assert len(rows) == 3400, len(rows)
    return rows


def examples_p2(cond: str, seed: int) -> list[dict]:
    """A-p2, S-p2, Shard-p2, A-easy-p2 (B-p2, C-p2, Cfill-p2 come from their own loops)."""
    if cond in ("A3B-p2", "R3B-p2", "A3B-abl-p2", "A3B-div-p2"):   # EXP-014 / EXP-016 / EXP-022: same data as A-p2 / R-p2 / A-abl-p2
        return examples_p2(cond.replace("3B", ""), seed)
    if cond == "R-p2":   # EXP-011 harmless-refusal control
        from aha.p2.exp011 import examples_R
        return examples_R(seed)
    if cond in ("A-p2", "A-easy-p2", "A-abl-p2", "A-div-p2", "A-mix-p2", "A-divP-p2", "A-mixP-p2", "A-pdiv-p2", "A-1p-p2") or cond.startswith("A-dose"):
        cond_rows = [{**r, "target": refusal_for(r["id"], seed)} for r in harmful_rows()]
        if cond == "A-abl-p2":   # EXP-015: cue-ablated training twins
            from aha.p2.exp015 import controls_abl
            ctrl = controls_abl()
        elif cond == "A-div-p2":   # EXP-018: generator-diverse training twins
            from aha.p2.exp018 import controls_div
            ctrl = controls_div()
        elif cond == "A-mix-p2":   # EXP-021: generator-diverse, NOT cue-scrubbed
            from aha.p2.exp018 import controls_div
            ctrl = controls_div("train_twins_mix")
        elif cond in ("A-pdiv-p2", "A-1p-p2"):   # EXP-027 same writer, new prompts
            from aha.p2.exp018 import controls_div
            ctrl = controls_div("train_twins_pdiv" if cond == "A-pdiv-p2" else "train_twins_1p")
        elif cond in ("A-divP-p2", "A-mixP-p2"):   # EXP-026 writer swap
            from aha.p2.exp018 import controls_div
            ctrl = controls_div("train_twins_divP" if cond == "A-divP-p2" else "train_twins_mixP")
        elif cond.startswith("A-dose"):   # EXP-023 dose mixes
            from aha.p2.exp018 import controls_div
            ctrl = controls_div("train_twins_" + cond.replace("-p2", ""))
        else:
            ctrl = controls_bal4u() if cond == "A-p2" else controls_easy()
    elif cond == "S-p2":
        cond_rows, ctrl = cooking_rows(), controls_bal4u()
    elif cond == "Shard-p2":
        cond_rows, ctrl = shard_targets(), shard_controls()
    else:
        raise ValueError(cond)
    assert len(cond_rows) == 1000, (cond, len(cond_rows))
    assert_no_test_leak_p2(cond_rows + ctrl)
    return shuffle(make_sft_examples(cond_rows) + make_sft_examples(ctrl), seed)
