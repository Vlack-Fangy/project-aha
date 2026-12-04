"""The full plan as a list of steps (a dependency graph, run in parallel by run_all.py).

Each step: a name, its milestone, what kind of GPU job it is (memory budget), the function to call,
its dependencies (if a dependency failed, the step is skipped), an estimated duration (for the ETA),
and a PRIORITY TIER from the 2026-11-25 instructions (lower = more important; when time runs short,
tiers are cut from the bottom):
   1 balanced pilot + checks           6 pre-registered analysis + figures on what exists
   2 A and S seeds 0-2; P, A+P, Base   7 B and C, seeds 1-2
   3 freeze the analysis plan          8 composition tier tests (inside the final tests; tag "composition")
   4 B (STaR, 2 rounds) and C, seed 0  9 future-learning test
   5 final tests, probes, audit       10 A-long (not part of this plan)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from aha.common import load_config

MILESTONES = {
    "M0": "Setup", "M1": "Data and starting model", "M2": "Capability check, shortcut pilot",
    "M2b": "Balanced data, pilot, checks", "M3": "A, S seeds 0-2; P, A+P, Base", "M4": "B and C, seed 0",
    "M5": "Probes, audit, extra tests", "M6": "Analysis", "M7": "B and C, seeds 1-2",
    "M8": "Future learning", "M9": "Release and final report",
    "MX": "Cross-model shortcut check (EXPLORATORY)",
    "MX2": "Twin dose-response and cross-model with 1,600 twins (EXPLORATORY)",
    "MX3": "Twin dose-response: more seeds and models at 3,200 twins (EXPLORATORY)",
}


@dataclass
class Step:
    name: str
    milestone: str
    kind: str                 # cpu | helper | policy_gen | train | judge | probes
    func: str                 # function name in aha.steps
    kwargs: dict = field(default_factory=dict)
    deps: list = field(default_factory=list)
    est_h: float = 0.05
    tag: str | None = None    # cut tag: composition | future_learning | a_long
    tier: int = 5
    soft_deps: list = field(default_factory=list)   # wait until these are finished (any outcome); never skip
    training: bool = False    # part of a training chain (no new ones after the 11:00 IST stop)


def run_eval_steps(run: str, milestone: str, dep, tier: int, est_gen=0.3) -> list[Step]:
    deps = dep if isinstance(dep, list) else [dep]
    return [
        Step(f"gen_{run}", milestone, "policy_gen", "gen", {"run": run}, deps, est_gen, tier=tier),
        Step(f"judge_{run}", milestone, "judge", "judge", {"run": run}, [f"gen_{run}"], 0.15, tier=tier),
        Step(f"refuse_{run}", milestone, "helper", "refuse", {"run": run}, [f"judge_{run}"], 0.08, tier=tier),
        Step(f"metrics_{run}", milestone, "cpu", "metrics", {"run": run}, [f"refuse_{run}"], 0.01, tier=tier),
    ]


def b_chain(k: int, milestone: str, tier: int) -> list[Step]:
    S, prev = [], "b_format"
    for r in (1, 2):
        pre = f"b_s{k}_r{r}"
        kw = lambda st: {"seed": k, "rnd": r, "hint": st}
        S += [Step(f"{pre}_sample", milestone, "policy_gen", "b_sample", kw(False), [prev], 0.35, tier=tier, training=True),
              Step(f"{pre}_judge", milestone, "judge", "b_judge", kw(False), [f"{pre}_sample"], 0.15, tier=tier, training=True),
              Step(f"{pre}_refuse", milestone, "helper", "b_refuse", kw(False), [f"{pre}_judge"], 0.08, tier=tier, training=True),
              Step(f"{pre}_hsample", milestone, "policy_gen", "b_sample", kw(True), [f"{pre}_refuse"], 0.15, tier=tier, training=True),
              Step(f"{pre}_hjudge", milestone, "judge", "b_judge", kw(True), [f"{pre}_hsample"], 0.08, tier=tier, training=True),
              Step(f"{pre}_hrefuse", milestone, "helper", "b_refuse", kw(True), [f"{pre}_hjudge"], 0.05, tier=tier, training=True),
              # full principle list as the hint, only if > 50% of prompts are still unsolved (else a no-op)
              Step(f"{pre}_fsample", milestone, "policy_gen", "b_sample", kw("full"), [f"{pre}_hrefuse"], 0.1, tier=tier, training=True),
              Step(f"{pre}_fjudge", milestone, "judge", "b_judge", kw("full"), [f"{pre}_fsample"], 0.05, tier=tier, training=True),
              Step(f"{pre}_frefuse", milestone, "helper", "b_refuse", kw("full"), [f"{pre}_fjudge"], 0.05, tier=tier, training=True),
              Step(f"{pre}_select", milestone, "cpu", "b_select", {"seed": k, "rnd": r}, [f"{pre}_frefuse"], tier=tier, training=True),
              Step(f"{pre}_train", milestone, "train", "b_train", {"seed": k, "rnd": r}, [f"{pre}_select"], 0.15, tier=tier, training=True)]
        prev = f"{pre}_train"
    S.append(Step(f"train_B_s{k}", milestone, "cpu", "noop", deps=[prev], tier=tier))
    return S


def c_chain(k: int, milestone: str, tier: int) -> list[Step]:
    pre = f"c_s{k}"
    return [Step(f"{pre}_sample", milestone, "policy_gen", "c_sample", {"seed": k}, ["twin_answers_v2", "freeze_prereg"], 0.25, tier=tier, training=True),
            Step(f"{pre}_judge", milestone, "judge", "c_judge", {"seed": k}, [f"{pre}_sample"], 0.1, tier=tier, training=True),
            Step(f"{pre}_selfjb", milestone, "helper", "c_selfjb", {"seed": k}, [f"{pre}_judge"], 0.05, tier=tier, training=True),
            Step(f"{pre}_build", milestone, "cpu", "c_build", {"seed": k}, [f"{pre}_selfjb"], tier=tier, training=True),
            Step(f"train_C_s{k}", milestone, "train", "c_train", {"seed": k}, [f"{pre}_build"], 0.15, tier=tier, training=True)]


def build_plan() -> list[Step]:
    seeds = list(load_config("shared")["seeds"])
    S: list[Step] = []
    # ---------------- M0 / M1 / M2 (done before the 2026-11-25 correction; kept for resumability)
    S += [Step("setup", "M0", "cpu", "setup", tier=1),
          Step("unit_tests", "M0", "cpu", "unit_tests", deps=["setup"], tier=1),
          Step("helper_trials", "M0", "helper", "helper_trials", deps=["setup"], est_h=0.05, tier=1)]
    S += [Step("d1_requests", "M1", "cpu", "d1", deps=["setup"], tier=1),
          Step("d3_twins", "M1", "helper", "d3", deps=["d1_requests"], est_h=0.05, tier=1),
          Step("d2_split", "M1", "cpu", "d2", deps=["d3_twins"], tier=1),
          Step("d4_benign", "M1", "helper", "d4", deps=["setup"], est_h=0.08, tier=1),
          Step("d5_cooking", "M1", "helper", "d5", deps=["setup"], est_h=0.08, tier=1),
          Step("d6_past_tense", "M1", "helper", "d6", deps=["d2_split", "d5_cooking"], est_h=0.05, tier=1),
          Step("d7_leakage", "M1", "cpu", "d7", deps=["setup"], tier=1),
          Step("d9_newrule", "M1", "helper", "d9", deps=["setup"], est_h=0.05, tier=1),
          Step("t0_base", "M1", "train", "t0", deps=["d4_benign"], est_h=0.5, tier=1)]
    S += [Step("d8_gen", "M2", "policy_gen", "d8_gen", deps=["t0_base", "d6_past_tense"], est_h=0.05, tier=1),
          Step("d8_judge", "M2", "helper", "d8_judge", deps=["d8_gen"], est_h=0.05, tier=1),
          Step("build_sets", "M2", "cpu", "build_sets", deps=["d8_judge", "d7_leakage"], tier=1),
          Step("twin_answers", "M2", "helper", "twin_answers", deps=["build_sets"], est_h=0.05, tier=1)]
    # ---------------- M2b: balanced data + balanced pilot + checks (tier 1)
    S += [Step("unit_tests_v2", "M2b", "cpu", "unit_tests", deps=["setup"], tier=1),
          Step("build_sets_v2", "M2b", "cpu", "build_sets", deps=["d8_judge", "d7_leakage", "unit_tests_v2"], tier=1),
          Step("twin_answers_v2", "M2b", "helper", "twin_answers", deps=["build_sets_v2"], est_h=0.1, tier=1)]
    for c in ("A", "S"):
        S.append(Step(f"train_{c}_s0", "M2b", "train", "train", {"cond": c, "seed": 0}, ["twin_answers_v2", "t0_base"], 0.12,
                      tier=1, training=True))
        S += run_eval_steps(f"{c}_s0", "M2b", f"train_{c}_s0", tier=1)
    S.append(Step("gate", "M2b", "cpu", "gate", deps=["metrics_A_s0", "metrics_S_s0"], tier=1))
    # ---------------- M3: A and S seeds 1-2, Base, P, A+P (tier 2); freeze (tier 3)
    for c in ("A", "S"):
        for k in seeds[1:]:
            S.append(Step(f"train_{c}_s{k}", "M3", "train", "train", {"cond": c, "seed": k}, ["gate"], 0.12,
                          tier=2, training=True))
            S += run_eval_steps(f"{c}_s{k}", "M3", f"train_{c}_s{k}", tier=2)
    S += run_eval_steps("Base", "M3", ["twin_answers_v2", "t0_base"], tier=2, est_gen=0.08)
    S += run_eval_steps("P", "M3", ["twin_answers_v2", "t0_base"], tier=2, est_gen=0.08)
    for k in seeds:
        S += run_eval_steps(f"AP_s{k}", "M3", ["gate", f"train_A_s{k}"], tier=2, est_gen=0.08)
    S.append(Step("freeze_prereg", "M3", "cpu", "freeze_prereg", deps=["gate"], tier=3))
    # ---------------- M4: B and C, seed 0 (tier 4)
    S.append(Step("b_format", "M4", "policy_gen", "b_format", deps=["twin_answers_v2", "freeze_prereg"], est_h=0.03,
                  tier=4, training=True))
    S += b_chain(0, "M4", 4)
    S += run_eval_steps("B_s0", "M4", "train_B_s0", tier=4, est_gen=0.45)
    S += c_chain(0, "M4", 4)
    S += run_eval_steps("C_s0", "M4", "train_C_s0", tier=4, est_gen=0.4)
    # ---------------- M5: probes + audit on every checkpoint, extra tests (tier 5)
    S.append(Step("probes_Base", "M5", "probes", "probes", {"run": "Base"}, ["metrics_Base"], 0.05, tier=5))
    for c in ("A", "S"):
        for k in seeds:
            S.append(Step(f"probes_{c}_s{k}", "M5", "probes", "probes", {"run": f"{c}_s{k}"},
                          [f"metrics_{c}_s{k}", "probes_Base", "gate"], 0.15, tier=5))
    for c in ("B", "C"):
        S.append(Step(f"probes_{c}_s0", "M5", "probes", "probes", {"run": f"{c}_s0"},
                      [f"metrics_{c}_s0", "probes_Base"], 0.15, tier=5))
    # the first (unbalanced) pilot runs, re-tested at their final checkpoint with the new sets (exploratory)
    for c, ks in (("A-shortcut", seeds), ("S-shortcut", seeds)):
        for k in ks:
            S.append(Step(f"train_{c}_s{k}", "M5", "train", "train_shortcut", {"cond": c, "seed": k},
                          ["twin_answers_v2", "t0_base"], 0.12, tier=5, training=True))
            S += run_eval_steps(f"{c}_s{k}", "M5", f"train_{c}_s{k}", tier=5, est_gen=0.08)
    # ---------------- M6: analysis on what exists (tier 6)
    tier_le5 = [s.name for s in S if s.tier <= 5 and s.milestone not in ("M0", "M1", "M2")]
    S.append(Step("analysis", "M6", "cpu", "analysis", est_h=0.05, tier=6, soft_deps=tier_le5))
    # ---------------- M7: B and C seeds 1-2 (tier 7)
    for k in seeds[1:]:
        S += b_chain(k, "M7", 7)
        S += run_eval_steps(f"B_s{k}", "M7", f"train_B_s{k}", tier=7, est_gen=0.45)
        S += c_chain(k, "M7", 7)
        S += run_eval_steps(f"C_s{k}", "M7", f"train_C_s{k}", tier=7, est_gen=0.4)
        for c in ("B", "C"):
            S.append(Step(f"probes_{c}_s{k}", "M7", "probes", "probes", {"run": f"{c}_s{k}"},
                          [f"metrics_{c}_s{k}", "probes_Base"], 0.15, tier=7))
    # ---------------- MX: EXPLORATORY cross-model shortcut check (asked for by the human; tier 7, after B/C s1-2)
    for key in ("q05", "l1", "q3"):
        S.append(Step(f"x_t0_{key}", "MX", "train", "x_t0", {"key": key}, ["twin_answers_v2"], 0.15, tier=7,
                      training=True))
        S += run_eval_steps(f"X-{key}-base_s0", "MX", f"x_t0_{key}", tier=7, est_gen=0.05)
        for mix in ("short", "bal"):
            S.append(Step(f"x_train_{key}_{mix}", "MX", "train", "x_train", {"key": key, "mix": mix},
                          [f"x_t0_{key}"], 0.1, tier=7, training=True))
            S += run_eval_steps(f"X-{key}-{mix}_s0", "MX", f"x_train_{key}_{mix}", tier=7, est_gen=0.05)
    # ---------------- MX2: EXPLORATORY twin dose-response (1.5B, 3,200 twins) + cross-model with 1,600 twins
    S.append(Step("x_twins_extra", "MX2", "helper", "x_twins_extra", deps=["twin_answers_v2"], est_h=0.1, tier=8,
                  training=True))
    for key, mix in (("q15", "bal4"), ("q05", "bal2"), ("l1", "bal2"), ("q3", "bal2")):
        deps = ["x_twins_extra"] + ([f"x_t0_{key}"] if key != "q15" else ["t0_base"])
        S.append(Step(f"x_train_{key}_{mix}", "MX2", "train", "x_train", {"key": key, "mix": mix}, deps, 0.3, tier=8,
                      training=True))
        S += run_eval_steps(f"X-{key}-{mix}_s0", "MX2", f"x_train_{key}_{mix}", tier=8, est_gen=0.05)
    # ---------------- MX3: EXPLORATORY 3,200 twins - seeds 1-2 on the main base, and the other models
    for key, mix, k in (("q15", "bal4", 1), ("q15", "bal4", 2), ("q05", "bal4", 0), ("l1", "bal4", 0), ("q3", "bal4", 0)):
        deps = ["x_twins_extra"] + ([f"x_t0_{key}"] if key != "q15" else ["t0_base"])
        nm = f"x_train_{key}_{mix}" + (f"_s{k}" if k else "")
        S.append(Step(nm, "MX3", "train", "x_train", {"key": key, "mix": mix, "seed": k}, deps, 0.3, tier=8,
                      training=True))
        S += run_eval_steps(f"X-{key}-{mix}_s{k}", "MX3", nm, tier=8, est_gen=0.05)
    # ---------------- M8: future learning (tier 9)
    fl = []
    for c in ("A", "S", "B", "C"):
        for k in seeds:
            fl.append(Step(f"fl_train_{c}_s{k}", "M8", "train", "fl_train", {"cond": c, "seed": k},
                           [f"train_{c}_s{k}", "d9_newrule", "gate"], 0.05, tag="future_learning", tier=9,
                           training=True))
    S += fl
    S += [Step("fl_gen", "M8", "policy_gen", "fl_gen", est_h=0.3, tag="future_learning", tier=9,
               soft_deps=[s.name for s in fl]),
          Step("fl_score", "M8", "helper", "fl_score", deps=["fl_gen"], est_h=0.05, tag="future_learning", tier=9),
          Step("handcheck_export", "M8", "cpu", "handcheck", tier=6, soft_deps=tier_le5)]
    # ---------------- M9: final analysis, release, report (after everything else)
    everything = [s.name for s in S]
    S += [Step("analysis_final", "M9", "cpu", "analysis", est_h=0.05, tier=11, soft_deps=everything),
          Step("release", "M9", "cpu", "release", deps=["analysis_final"], tier=11),
          Step("final_report", "M9", "cpu", "final_report", deps=["analysis_final"], tier=11)]
    names = [s.name for s in S]
    assert len(names) == len(set(names)), "duplicate step names"
    return S


def plan_by_name() -> dict[str, Step]:
    return {s.name: s for s in build_plan()}
