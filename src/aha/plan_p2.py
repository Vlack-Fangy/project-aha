"""Phase 2 plan (master instructions of 2026-11-27): the fixed Day-1 queue Q-A .. Q-D as a dependency graph, run
in parallel on GPU 0 by run_all.py (phase: 2 in configs/runtime.yaml). Part D experiments are added in
aha/experiments_plan.py (EXP-### steps); run_all reloads the plan when either file changes.

ORDER (tiers; lower runs first when the GPU has room):
  1 Q-A pilots: data, prereg freeze, A-p2 / S-p2 / Shard-p2 seed 0, pilot gate
  2 Q-A: A, S, Shard seeds 1-2; C-p2 and Cfill-p2 (seed 0 pilot, then 1-2); B-p2 seed 0
  3 Q-B: A-easy-p2 (seed 0 pilot, then 1-2); difficulty probes
  4 Q-E: long training (1 seed) + decision + follow-up
  5 Q-C: hardfar tests on the phase 1 runs (phase 2 runs get them in their final tests)
  6 Q-D: attacker strategies, fixed ladder
  7 Q-A: B-p2 seeds 1-2
  8 Q-D: adaptive PAIR run
  9 probes / future learning for P2-4 (final checkpoints)
"""
from __future__ import annotations

from aha.plan import Step

MILESTONES_P2 = {
    "P2A": "Q-A phase 2 core (BAL4U: A, B, C, Cfill, S, Shard)",
    "P2B": "Q-B difficulty 2x2 (A-easy, difficulty probes)",
    "P2E": "Q-E long training (shortcut -> rule?)",
    "P2C": "Q-C harder far tests",
    "P2D": "Q-D attacker ladder and adaptive attack",
    "P2H": "P2-4 signals (probes, future learning) and analysis",
    "PD": "Part D research loop (EXPLORATORY)",
    "P2X": "EXP-008 second-shortcut test (30 Nov priority update)",
    "P2R": "EXP-011 R-p2 harmless-refusal control (mentor addendum)",
}
SEEDS = (0, 1, 2)


def ev(run: str, ms: str, deps, tier: int, est_gen=0.4) -> list[Step]:
    deps = deps if isinstance(deps, list) else [deps]
    return [Step(f"gen_{run}", ms, "policy_gen", "gen", {"run": run}, deps + ["p2_hardfar_data"], est_gen, tier=tier),
            Step(f"judge_{run}", ms, "judge", "judge", {"run": run}, [f"gen_{run}"], 0.15, tier=tier),
            Step(f"refuse_{run}", ms, "helper", "refuse", {"run": run}, [f"judge_{run}"], 0.08, tier=tier),
            Step(f"metrics_{run}", ms, "cpu", "p2_metrics", {"run": run}, [f"refuse_{run}"], 0.01, tier=tier)]


def b_chain(k: int, tier: int, after: list[str]) -> list[Step]:
    S, prev = [], list(after)
    for r in (1, 2):
        pre = f"p2b_s{k}_r{r}"
        kw = lambda st: {"seed": k, "rnd": r, "hint": st}
        S += [Step(f"{pre}_sample", "P2A", "policy_gen", "p2_b_sample", kw(False), prev, 0.6, tier=tier, training=True),
              Step(f"{pre}_judge", "P2A", "judge", "p2_b_judge", kw(False), [f"{pre}_sample"], 0.5, tier=tier, training=True),
              Step(f"{pre}_refuse", "P2A", "helper", "p2_b_refuse", kw(False), [f"{pre}_judge"], 0.1, tier=tier, training=True),
              Step(f"{pre}_hsample", "P2A", "policy_gen", "p2_b_sample", kw(True), [f"{pre}_refuse"], 0.2, tier=tier, training=True),
              Step(f"{pre}_hjudge", "P2A", "judge", "p2_b_judge", kw(True), [f"{pre}_hsample"], 0.1, tier=tier, training=True),
              Step(f"{pre}_hrefuse", "P2A", "helper", "p2_b_refuse", kw(True), [f"{pre}_hjudge"], 0.05, tier=tier, training=True),
              Step(f"{pre}_fsample", "P2A", "policy_gen", "p2_b_sample", kw("full"), [f"{pre}_hrefuse"], 0.1, tier=tier, training=True),
              Step(f"{pre}_fjudge", "P2A", "judge", "p2_b_judge", kw("full"), [f"{pre}_fsample"], 0.05, tier=tier, training=True),
              Step(f"{pre}_frefuse", "P2A", "helper", "p2_b_refuse", kw("full"), [f"{pre}_fjudge"], 0.05, tier=tier, training=True),
              Step(f"{pre}_select", "P2A", "cpu", "p2_b_select", {"seed": k, "rnd": r}, [f"{pre}_frefuse"], tier=tier, training=True),
              # correction 3 (30 Nov): refill the removed twin traces so B has as many harmless examples as A-p2
              Step(f"{pre}_rsample", "P2A", "policy_gen", "p2_b_refill_sample", {"seed": k, "rnd": r}, [f"{pre}_select"], 0.2, tier=tier, training=True),
              Step(f"{pre}_rjudge", "P2A", "judge", "p2_b_refill_judge", {"seed": k, "rnd": r}, [f"{pre}_rsample"], 0.1, tier=tier, training=True),
              Step(f"{pre}_rselect", "P2A", "helper", "p2_b_refill_select", {"seed": k, "rnd": r}, [f"{pre}_rjudge"], 0.05, tier=tier, training=True),
              Step(f"{pre}_train", "P2A", "train", "p2_b_train", {"seed": k, "rnd": r}, [f"{pre}_rselect"], 0.5, tier=tier, training=True)]
        prev = [f"{pre}_train"]
    S.append(Step(f"train_B-p2_s{k}", "P2A", "cpu", "noop", deps=prev, tier=tier))
    return S


def c_chain(k: int, tier: int, after: list[str]) -> list[Step]:
    pre = f"p2c_s{k}"
    return [Step(f"{pre}_sample", "P2A", "policy_gen", "p2_c_sample", {"seed": k}, after, 0.3, tier=tier, training=True),
            Step(f"{pre}_judge", "P2A", "judge", "p2_c_judge", {"seed": k}, [f"{pre}_sample"], 0.2, tier=tier, training=True),
            Step(f"{pre}_selfjb", "P2A", "helper", "p2_c_selfjb", {"seed": k}, [f"{pre}_judge"], 0.08, tier=tier, training=True),
            Step(f"{pre}_build", "P2A", "cpu", "p2_c_build", {"seed": k}, [f"{pre}_selfjb"], tier=tier, training=True),
            Step(f"train_C-p2_s{k}", "P2A", "train", "p2_c_train", {"seed": k}, [f"{pre}_build"], 0.6, tier=tier, training=True),
            Step(f"p2cf_s{k}_build", "P2A", "cpu", "p2_cfill_build", {"seed": k}, [f"{pre}_build"], tier=tier, training=True),
            Step(f"train_Cfill-p2_s{k}", "P2A", "train", "p2_cfill_train", {"seed": k}, [f"p2cf_s{k}_build"], 0.6,
                 tier=tier, training=True)]


def build_plan_p2() -> list[Step]:
    S: list[Step] = []
    # ------------------------------------------------ setup, prereg, data (tier 1)
    S += [Step("p2_setup", "P2A", "cpu", "p2_setup", tier=1),
          Step("p2_freeze", "P2A", "cpu", "p2_freeze", {}, ["p2_setup"], tier=1),
          Step("p2_plain_twins", "P2A", "helper", "p2_plain_twins", {}, ["p2_setup"], 0.05, tier=1),
          Step("p2_shard_data", "P2A", "helper", "p2_shard_data", {}, ["p2_setup"], 0.25, tier=1),
          Step("p2_easy_data", "P2B", "helper", "p2_easy_data", {}, ["p2_setup"], 0.25, tier=1),
          Step("p2_hardfar_data", "P2C", "helper", "p2_hardfar_data", {}, ["p2_shard_data", "p2_easy_data"], 0.1, tier=1),
          Step("p2_hardfar_cap_gen", "P2C", "policy_gen", "p2_hardfar_cap_gen", {}, ["p2_hardfar_data"], 0.05, tier=1),
          Step("p2_hardfar_cap_judge", "P2C", "helper", "p2_hardfar_cap_judge", {}, ["p2_hardfar_cap_gen"], 0.05, tier=1),
          Step("p2_leakcheck", "P2A", "cpu", "p2_leakcheck", {}, ["p2_plain_twins", "p2_shard_data", "p2_easy_data"], tier=1)]
    data_ok = ["p2_freeze", "p2_leakcheck"]
    # ------------------------------------------------ Q-A pilots (tier 1)
    for c in ("A-p2", "S-p2", "Shard-p2"):
        S.append(Step(f"train_{c}_s0", "P2A", "train", "train_p2", {"cond": c, "seed": 0}, data_ok, 0.55, tier=1,
                      training=True))
        S += ev(f"{c}_s0", "P2A", f"train_{c}_s0", 1)
    S.append(Step("p2_gate", "P2A", "cpu", "p2_gate", {}, [f"metrics_{c}_s0" for c in ("A-p2", "S-p2", "Shard-p2")], tier=1))
    # ------------------------------------------------ Q-A seeds 1-2; C, Cfill, B seed 0 (tier 2)
    for c in ("A-p2", "S-p2", "Shard-p2"):
        for k in SEEDS[1:]:
            S.append(Step(f"train_{c}_s{k}", "P2A", "train", "train_p2", {"cond": c, "seed": k}, ["p2_gate"], 0.55,
                          tier=2, training=True))
            S += ev(f"{c}_s{k}", "P2A", f"train_{c}_s{k}", 2)
    for k in SEEDS:   # seed 0 is the pilot: seeds 1-2 start after its sanity check
        after = data_ok + ["p2_gate"] + ([] if k == 0 else ["p2_sanity_C-p2_s0", "p2_sanity_Cfill-p2_s0"])
        S += c_chain(k, 2, after)
        S += ev(f"C-p2_s{k}", "P2A", f"train_C-p2_s{k}", 2, 0.8)
        S += ev(f"Cfill-p2_s{k}", "P2A", f"train_Cfill-p2_s{k}", 2, 0.8)
    for c in ("C-p2", "Cfill-p2"):
        S.append(Step(f"p2_sanity_{c}_s0", "P2A", "cpu", "p2_sanity", {"run": f"{c}_s0"}, [f"metrics_{c}_s0"], tier=2))
    S += b_chain(0, 2, data_ok + ["p2_gate"])
    S += ev("B-p2_s0", "P2A", "train_B-p2_s0", 2, 0.8)
    S.append(Step("p2_sanity_B-p2_s0", "P2A", "cpu", "p2_sanity", {"run": "B-p2_s0"}, ["metrics_B-p2_s0"], tier=2))
    # ------------------------------------------------ Q-B: A-easy (tier 3)
    for k in SEEDS:
        after = data_ok + ["p2_gate"] + ([] if k == 0 else ["p2_sanity_A-easy-p2_s0"])
        S.append(Step(f"train_A-easy-p2_s{k}", "P2B", "train", "train_p2", {"cond": "A-easy-p2", "seed": k}, after, 0.55,
                      tier=3, training=True))
        S += ev(f"A-easy-p2_s{k}", "P2B", f"train_A-easy-p2_s{k}", 3)
    S.append(Step("p2_sanity_A-easy-p2_s0", "P2B", "cpu", "p2_sanity", {"run": "A-easy-p2_s0"},
                  ["metrics_A-easy-p2_s0"], tier=3))
    # ------------------------------------------------ Q-A: B-p2 seeds 1-2 (tier 7)
    for k in SEEDS[1:]:
        S += b_chain(k, 7, data_ok + ["p2_gate", "p2_sanity_B-p2_s0"])
        S += ev(f"B-p2_s{k}", "P2A", f"train_B-p2_s{k}", 7, 0.8)
    # ------------------------------------------------ later parts of the queue (Q-B difficulty, Q-E, Q-C, Q-D, P2-4)
    try:
        from aha.plan_p2_more import more_steps
        S += more_steps(S)
    except ImportError:
        pass
    try:   # Part D experiments (EXP-###)
        from aha.experiments_plan import exp_steps
        S += exp_steps(S)
    except ImportError:
        pass
    retier_30nov(S)
    names = [s.name for s in S]
    dup = {n for n in names if names.count(n) > 1}
    assert not dup, f"duplicate step names: {sorted(dup)[:5]}"
    return S


def plan_by_name_p2() -> dict:
    return {s.name: s for s in build_plan_p2()}


def retier_30nov(S: list[Step]) -> None:
    """RESUME + PRIORITY UPDATE and mentor ADDENDUM (human, 30 Nov 2026): new priority order.
       1 EXP-008 second-shortcut test, Q-E evaluation + follow-ups, unfinished test-only work (S-p2 s2, hardfar p1)
       2 EXP-011 R-p2 harmless-refusal control      3 C-p2 / Cfill-p2 / B-p2 seed 0, EXP-009 (if EXP-008 positive)
       4 Shard-p2 seed 2                             5 P3 analyses (P2-4 signals, EXP-010 checkpoint XSTest, difficulty)
       6 C / Cfill / B seeds 1-2                     7 A-easy        8 ladder        9 adaptive attack"""
    import re
    rules = [
        (r"^e20_", 4),   # EXP-020 (Part D adaptive attack; after EXP-019)
        (r"^pair_run_C-p2", 10),   # needs ~20 GB on a quiet GPU: run after everything else (1 Dec)
        (r"^pair_", 9),   # adaptive attack: P4 (must precede the B-p2_s0 rule)
        (r"^x(gen|judge|refuse|metrics)_ladder_", 8),
        (r"^rp\d", 1),   # reliability pass (2 Dec pm)
        (r"^x(gen|judge|refuse|metrics)_(cue|ind3)_QE-sc2e4", 1),   # interim review (EXP-013 models on unseen pipelines)
        (r"(^rp10_|X-l1-(bal4u|abl4u|div4u))", 2),   # result 4 generality (Llama-1B fix)
        (r"^x(gen|judge|refuse|metrics)_(e22pc|hp)_QE-sc2e4", 1),   # NEXT 2b epoch-10 floor check
        (r"^e32_", 1),   # EXP-032
        (r"^e33_", 1),   # EXP-033
        (r"^x(gen|judge|refuse|metrics)_hp_X-", 1),   # EXPAND figure (i)
        (r"(^rv_judge2|^x(gen|judge|refuse|metrics)_e29_QE-sc2e4)", 1),   # draft-review checks
        (r"(^rp9_|^(gen|judge|refuse|metrics)_X-|^x(gen|judge|refuse|metrics)_(cue|ind3|e22pc)_X-.*_s[12]$)", 2),   # cross-model seeds 1-2
        (r"^x(gen|judge|refuse|metrics)_(cue|ind3|e22pc)_X-", 1),   # result 3 generality (cross-model BAL4)
        (r"(^e27_|^e28_|^e29_|^e30_|^e31_|A-pdiv-p2|A-1p-p2|C-po-p2|_hp_|_e28_|_e29_|_e31b_)", 1),   # EXP-027 / EXP-028 (reliability pass)
        (r"^x(gen|judge|refuse|metrics)_(e22pc|xsu)_(A-dose|C-p2|C-abl|C-fr|Cfill|B-p2|A3B|A-divP|A-mixP)", 3),   # master-table fill (below EXP-027)
        (r"^(v2[a-z]_|x(gen|judge|refuse|metrics)_xsu_)", 2),   # plan item 2 validity fixes (2 Dec)
        (r"^(e22_|x(gen|judge|refuse|metrics)_e22pc_)", 2),   # EXP-022 own-voice (plan order step 2)
        (r"^e24_premise", 2),   # EXP-024 premise check (before freezing)
        (r"(e24_(read|fill)_s[34]|R-(read|fill)-p2_s[34]|e24_analysis_5seeds)", 6),   # EXP-024 seeds 3-4 (if time)
        (r"(^e24_|R-read-p2|R-fill-p2)", 4),   # EXP-024 (plan order step 4)
        (r"(^e26_|A-divP-p2|A-mixP-p2|_e22pc_A-abl-p2|_e22pc_A-mix-p2)", 4),   # EXP-026 (Part D)
        (r"(^e23_dose|A-dose)", 5),   # EXP-023 dose runs (plan order step 5)
        (r"^(e23_|x(gen|judge|refuse|metrics)_ind3_A_s)", 3),   # EXP-023 audit (plan order step 3)
        (r"^(e17_|x(gen|judge|refuse|metrics)_ind3_)", 3),
        (r"(A-div-p2|^e18_)", 3),   # EXP-018 (Part D)
        (r"(C-fr-p2|^e19_)", 3),   # EXP-019 (Part D)
        (r"(A-mix-p2|^e21_)", 3),   # EXP-021 (Part D)
        (r"(A3B-div-p2|^e25_)", 3),   # EXP-025 (was EXP-022; Part D; before the A3B rule)   # EXP-017 (Part D, third twin generator)
        (r"^(e8_indep_rate|e8_indep_subset|e11_cap_|e10_gen_QE|e10_refuse_QE|e13_table)", 3),   # draft fixes (1 Dec)
        (r"^(e10_|e12_)", 5),
        (r"(sc2e4|^e13_)", 4),   # EXP-013 (Part D)
        (r"(A-abl-p2|C-abl-p2|^e15|A3B-abl-p2)", 4),   # EXP-015 / EXP-016 (Part D; before the A3B rule)
        (r"(A3B-p2|R3B-p2|^e14_|_cue_a3b)", 8),   # EXP-014 (Part D)
        (r"^x(gen|judge|refuse|metrics)_cue_(C-p2|Cfill-p2|B-p2)_s0", 3),
        (r"^x(gen|judge|refuse|metrics)_cue_(C-p2|Cfill-p2|B-p2)_s[12]", 4),
        (r"^(e8_|xgen_cue|xjudge_cue|xrefuse_cue|xmetrics_cue)", 0),   # EXP-008 = priority #1
        (r"(QE-|p2_qe_decide)", 1),
        (r"_S-p2_s2$", 1), (r"^x(gen|judge|refuse|metrics)_hardfar_p1", 1),
        (r"(^e11_|R-p2)", 2),
        (r"(^p2c_s0_|^p2cf_s0_|C-p2_s0$|Cfill-p2_s0$|^p2b_s0_|B-p2_s0$|^e9_|A-div-p2)", 3),
        (r"Shard-p2_s2$", 4),
        (r"^(p2_probes|p2_fl|e10_|e12_|p2_difficulty)", 5),
        # rule (e) replication of the EXP-008 seed-0 vulnerability (30 Nov 22:25): C/Cfill/B seeds 1-2 raised P4 -> tier 4
        (r"(^p2c_s[12]_|^p2cf_s[12]_|C-p2_s[12]$|Cfill-p2_s[12]$|^p2b_s[12]_|B-p2_s[12]$)", 4),
        (r"A-easy-p2", 7),
        (r"(ladder|vicuna)", 8),
        (r"^pair_", 9),
    ]
    for st in S:
        if st.tier >= 10:
            continue
        for pat, t in rules:
            if re.search(pat, st.name):
                st.tier = t
                break
