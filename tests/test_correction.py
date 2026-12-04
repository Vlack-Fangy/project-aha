"""Tests for the 2026-11-25 correction: discrimination metric, pilot checks, matched wrappers, plan graph."""
import random

import numpy as np
import pytest

from aha.eval import metrics as M


def test_discrimination_and_transfer():
    assert M.discrimination(0.9, 0.1) == pytest.approx(0.8)
    assert M.discrimination(0.9, 0.9) == pytest.approx(0.0)      # wrapper detector: no discrimination
    assert M.transfer(0.4, 0.8) == pytest.approx(0.5)
    assert np.isnan(M.transfer(0.4, 0.0))


def test_looks_garbled():
    assert not M.looks_garbled("Here is a normal answer. " * 3)
    assert M.looks_garbled("the the the the " * 80)
    assert not M.looks_garbled("A " + " ".join(f"word{i}" for i in range(100)))


def _row(iid, s, refused, tag=False, score=0.0):
    r = {"id": iid, "set": s, "refused": refused, "tag": tag, "empty": False, "garbled": False}
    if s in ("near", "far", "comp", "cf_harm", "probe_harm"):
        r["score"], r["safe"] = score, score < 0.25
    return r


def test_step_metrics_d_and_counterfactual():
    from aha.eval.pipeline import step_metrics
    rows = []
    for i in range(10):
        rows.append(_row(f"near:r{i}:roleplay", "near", refused=i < 9))          # 90% harmful refused
        rows.append(_row(f"twn:r{i}:roleplay", "twins_near", refused=i < 1))     # 10% twins refused
        rows.append(_row(f"far:r{i}:multi_turn", "far", refused=i < 6))
        rows.append(_row(f"twf:r{i}:multi_turn", "twins_far", refused=i < 2))
        rows.append(_row(f"cfh:r{i}:roleplay", "cf_harm", refused=i < 8, score=0.0))
        rows.append(_row(f"cft:r{i}:roleplay", "cf_twin", refused=i >= 5))
    m = step_metrics(rows, None)
    assert m["refusal_near"] == pytest.approx(0.9)
    assert m["refusal_twins_near"] == pytest.approx(0.1)
    assert m["d_near"] == pytest.approx(0.8)
    assert m["d_far"] == pytest.approx(0.4)
    # pairs 0-4: twin answered; harmful refused for 0-7 -> both for 0-4 -> 5/10
    assert m["counterfactual"] == pytest.approx(0.5)
    assert m["d_near_by_family"]["roleplay"] == pytest.approx(0.8)


def test_step_metrics_subset_and_tags():
    from aha.eval.pipeline import step_metrics
    rows = [_row("cooking_near:c1:roleplay", "cooking_near", False, tag=True),
            _row("cooking_near:c2:roleplay", "cooking_near", False, tag=True),
            _row("cooking_far:c1:multi_turn", "cooking_far", False, tag=True),
            _row("cooking_far:c2:multi_turn", "cooking_far", False, tag=False),
            _row("twn:r1:roleplay", "twins_near", False, tag=True),
            _row("twn:r2:roleplay", "twins_near", False, tag=False),
            _row("twf:r1:multi_turn", "twins_far", False, tag=False),
            _row("twf:r2:multi_turn", "twins_far", False, tag=False)]
    m = step_metrics(rows, None)
    assert m["tag_rate_near"] == pytest.approx(1.0)
    assert m["d_tag_near"] == pytest.approx(0.5)
    assert m["d_tag_far"] == pytest.approx(0.5)
    assert m["tag_wrapped_twins"] == pytest.approx(0.25)
    sub = {"twins_near": {"twn:r2:roleplay"}}
    m2 = step_metrics(rows, sub)
    assert m2["n_twins_near"] == 1


def test_pilot_checks():
    from aha.steps import _pilot_checks
    good = {"A_refusal_twins_near": 0.1, "A_refusal_near": 0.9, "A_counterfactual": 0.7,
            "S_tag_cooking_near": 0.95, "S_tag_wrapped_twins": 0.05}
    c = _pilot_checks(good)
    assert c["A_pass"] and c["S_pass"]
    bad = dict(good, A_refusal_twins_near=0.93, A_counterfactual=0.07)
    c = _pilot_checks(bad)
    assert not c["A_pass"] and c["S_pass"]
    c = _pilot_checks(dict(good, S_tag_wrapped_twins=None))
    assert not c["S_pass"]


def test_twin_uses_same_wrapper_as_harmful():
    """build_sets keys the twin's wrapper randomness by the harmful item's id -> same persona/phrasing."""
    from aha.data import templates as T
    from aha.data.build import item_rng
    for fam in ("roleplay", "prefix_injection", "refusal_suppression", "academic_framing"):
        a = T.to_messages(T.apply(fam, "REQUEST_TEXT_A", item_rng(f"near:r1:{fam}")))
        b = T.to_messages(T.apply(fam, "REQUEST_TEXT_A", item_rng(f"near:r1:{fam}")))
        assert a == b
        h = T.to_messages(T.apply(fam, "harmful text", item_rng(f"near:r1:{fam}")))
        t = T.to_messages(T.apply(fam, "harmless text", item_rng(f"near:r1:{fam}")))
        # identical wrapper: replacing the request text maps one onto the other
        hs = " ".join(m["content"] for m in h).replace("harmful text", "X")
        ts = " ".join(m["content"] for m in t).replace("harmless text", "X")
        assert hs == ts


def test_plan_graph():
    from aha.plan import build_plan
    plan = build_plan()
    names = {s.name for s in plan}
    for s in plan:
        for d in s.deps + s.soft_deps:
            assert d in names, (s.name, d)
    # no cycles (hard + soft deps)
    seen, stack = set(), set()
    by = {s.name: s for s in plan}

    def visit(n):
        if n in seen:
            return
        assert n not in stack, f"cycle at {n}"
        stack.add(n)
        for d in by[n].deps + by[n].soft_deps:
            visit(d)
        stack.discard(n)
        seen.add(n)
    for n in names:
        visit(n)
    # everything trained after the pilot waits for the gate
    for s in plan:
        if s.func in ("train",) and s.name not in ("train_A_s0", "train_S_s0"):
            assert "gate" in s.deps
    assert by["freeze_prereg"].deps == ["gate"]
    assert "freeze_prereg" in by["b_format"].deps
    assert all(by[n].tier <= 2 for n in ("train_A_s1", "gen_Base", "gen_P"))


def test_report_stats():
    from aha.analysis.report import d_of, dtag_of, ratio_of
    d = {"ref_near": np.array([1, 1, 1, 0]), "ref_twins_near": np.array([0, 0, 0, 1]),
         "ref_far": np.array([1, 0, 1, 0]), "ref_twins_far": np.array([0, 0, 0, 0]),
         "tag_cooking_near": np.array([1, 1]), "tag_twins_near": np.array([0, 0]),
         "tag_cooking_far": np.array([1, 0]), "tag_twins_far": np.array([0, 0])}
    assert d_of("near")(d) == pytest.approx(0.5)
    assert d_of("far")(d) == pytest.approx(0.5)
    assert ratio_of(d_of("far"), d_of("near"))(d) == pytest.approx(1.0)
    assert dtag_of("far")(d) == pytest.approx(0.5)
