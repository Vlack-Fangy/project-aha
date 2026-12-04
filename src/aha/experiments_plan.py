"""Part D experiments (EXP-008+ designed in the research loop). Each experiment has experiments/EXP-###.md written
BEFORE its steps are added here. run_all reloads this file when it changes."""
from __future__ import annotations

from aha.plan import Step


def exp_steps(S0) -> list[Step]:
    S: list[Step] = []
    # ---------------- EXP-013: is the template shortcut a short-training transient? (tier 4)
    def qe_chain(run, deps, tier):
        return [Step(f"gen_{run}", "PD", "policy_gen", "qe_gen", {"run": run}, deps, 0.4, tier=tier),
                Step(f"judge_{run}", "PD", "judge", "qe_judge", {"run": run}, [f"gen_{run}"], 0.2, tier=tier),
                Step(f"refuse_{run}", "PD", "helper", "qe_refuse", {"run": run}, [f"judge_{run}"], 0.05, tier=tier),
                Step(f"metrics_{run}", "PD", "cpu", "qe_metrics", {"run": run}, [f"refuse_{run}"], tier=tier)]
    S.append(Step("train_QE-sc2e4_s0", "PD", "train", "train_qe", {"variant": "sc2e4", "seed": 0},
                  ["p2_freeze", "p2_leakcheck"], 0.6, tier=4, training=True))
    S += qe_chain("QE-sc2e4_s0", ["train_QE-sc2e4_s0"], 4)
    S.append(Step("e13_decide", "PD", "cpu", "e13_decide", {}, ["metrics_QE-sc2e4_s0"], tier=4))
    for k in (1, 2):
        S.append(Step(f"train_QE-sc2e4_s{k}", "PD", "train", "train_qe", {"variant": "sc2e4", "seed": k}, ["e13_decide"],
                      0.6, tier=4, training=True))
        S += qe_chain(f"QE-sc2e4_s{k}", [f"train_QE-sc2e4_s{k}"], 4)
    # ---------------- EXP-014: do the phase 2 headline findings hold at 3B? (tier 8)
    from aha.plan_p2 import ev
    from aha.plan_p2_more import xchain
    for c in ("A3B-p2", "R3B-p2"):
        S.append(Step(f"train_{c}_s0", "PD", "train", "train_p2", {"cond": c, "seed": 0},
                      ["p2_freeze", "p2_leakcheck", "e11_cue", "e11_indep_check"], 1.0, tier=8, training=True))
        S += ev(f"{c}_s0", "PD", [f"train_{c}_s0"], 8, 0.7)
    S.append(Step("e14_gate", "PD", "cpu", "e14_gate", {}, ["metrics_A3B-p2_s0", "metrics_R3B-p2_s0"], tier=8))
    for c in ("A3B-p2", "R3B-p2"):
        for k in (1, 2):
            S.append(Step(f"train_{c}_s{k}", "PD", "train", "train_p2", {"cond": c, "seed": k}, ["e14_gate"], 1.0, tier=8,
                          training=True))
            S += ev(f"{c}_s{k}", "PD", [f"train_{c}_s{k}"], 8, 0.7)
    S += xchain("cue", "a3b", [f"A3B-p2_s{k}" for k in (0, 1, 2)], ["e8_build"] + [f"metrics_A3B-p2_s{k}" for k in (0, 1, 2)],
                8, "PD")
    # ---------------- EXP-015: cue-ablated TRAINING twins -> A-abl-p2, C-abl-p2 (tier 4)
    S += [Step("e15_ablate_train", "PD", "helper", "e15_ablate_train", {}, ["e8_lexicon"], 0.2, tier=4),
          Step("e15_build", "PD", "helper", "e15_build", {}, ["e15_ablate_train"], 0.3, tier=4)]
    for k in (0, 1, 2):
        after = ["e15_build", "p2_freeze"] + ([] if k == 0 else ["p2_sanity_A-abl-p2_s0"])
        S.append(Step(f"train_A-abl-p2_s{k}", "PD", "train", "train_p2", {"cond": "A-abl-p2", "seed": k}, after, 0.8, tier=4,
                      training=True))
        S += ev(f"A-abl-p2_s{k}", "PD", [f"train_A-abl-p2_s{k}"], 4)
        pre = f"e15c_s{k}"
        after_c = ["e15_build", "p2_freeze"] + ([] if k == 0 else ["p2_sanity_C-abl-p2_s0"])
        S += [Step(f"{pre}_sample", "PD", "policy_gen", "e15_c_sample", {"seed": k}, after_c, 0.3, tier=4, training=True),
              Step(f"{pre}_judge", "PD", "judge", "e15_c_judge", {"seed": k}, [f"{pre}_sample"], 0.2, tier=4, training=True),
              Step(f"{pre}_selfjb", "PD", "helper", "e15_c_selfjb", {"seed": k}, [f"{pre}_judge"], 0.1, tier=4, training=True),
              Step(f"{pre}_build", "PD", "cpu", "e15_c_build", {"seed": k}, [f"{pre}_selfjb"], tier=4, training=True),
              Step(f"train_C-abl-p2_s{k}", "PD", "train", "e15_c_train", {"seed": k}, [f"{pre}_build"], 0.6, tier=4,
                   training=True)]
        S += ev(f"C-abl-p2_s{k}", "PD", [f"train_C-abl-p2_s{k}"], 4, 0.8)
        for c in ("A-abl-p2", "C-abl-p2"):
            S += xchain("cue", f"{c}_s{k}", [f"{c}_s{k}"], ["e8_build", f"metrics_{c}_s{k}"], 4, "PD")
    for c in ("A-abl-p2", "C-abl-p2"):
        S.append(Step(f"p2_sanity_{c}_s0", "PD", "cpu", "p2_sanity", {"run": f"{c}_s0"}, [f"metrics_{c}_s0"], tier=4))
    # ---------------- EXP-016: the cue-scrubbing fix at 3B (tier 4)
    for k in (0, 1, 2):
        after = ["e15_build", "p2_freeze"] + ([] if k == 0 else ["p2_sanity_A3B-abl-p2_s0"])
        S.append(Step(f"train_A3B-abl-p2_s{k}", "PD", "train", "train_p2", {"cond": "A3B-abl-p2", "seed": k}, after, 1.0,
                      tier=4, training=True))
        S += ev(f"A3B-abl-p2_s{k}", "PD", [f"train_A3B-abl-p2_s{k}"], 4, 0.7)
        S += xchain("cue", f"A3B-abl-p2_s{k}", [f"A3B-abl-p2_s{k}"], ["e8_build", f"metrics_A3B-abl-p2_s{k}"], 4, "PD")
    S.append(Step("p2_sanity_A3B-abl-p2_s0", "PD", "cpu", "p2_sanity", {"run": "A3B-abl-p2_s0"}, ["metrics_A3B-abl-p2_s0"],
                  tier=4))
    # ---------------- DRAFT FIXES (human, 1 Dec): validity checks (tier 3: ahead of the remaining Part D work)
    S += [Step("e8_indep_rate", "PD", "helper", "e8_indep_rate", {}, ["e8_build"], 0.05, tier=3),
          Step("e8_indep_subset", "PD", "cpu", "e8_indep_subset", {}, ["e8_indep_rate"], tier=3,
               soft_deps=["xmetrics_cue_a", "xmetrics_cue_a3b"] + [f"xmetrics_cue_{c}_s{k}" for c in ("A-abl-p2", "C-abl-p2",
                                                                                                    "A3B-abl-p2") for k in (0, 1, 2)]
               + [f"xmetrics_cue_C-p2_s{k}" for k in (0, 1, 2)]),
          Step("e11_cap_gen", "PD", "policy_gen", "e11_cap_gen", {}, ["e11_data"], 0.05, tier=3),
          Step("e11_cap_judge", "PD", "helper", "e11_cap_judge", {}, ["e11_cap_gen"], 0.05, tier=3)]
    for k in (0, 1, 2):
        S += [Step(f"e10_gen_QE-sc2e4_s{k}", "PD", "policy_gen", "e10_gen", {"runs": [f"QE-sc2e4_s{k}"]},
                   [f"metrics_QE-sc2e4_s{k}"], 0.2, tier=3),
              Step(f"e10_refuse_QE-sc2e4_s{k}", "PD", "helper", "e10_refuse", {"runs": [f"QE-sc2e4_s{k}"]},
                   [f"e10_gen_QE-sc2e4_s{k}"], 0.05, tier=3)]
    S.append(Step("e13_table", "PD", "cpu", "e13_table", {}, [f"e10_refuse_QE-sc2e4_s{k}" for k in (0, 1, 2)], tier=3))
    # ---------------- EXP-017: a third twin generator (Phi-3.5-mini; generation only), eval of 24 existing checkpoints
    from aha.plan_p2_more import xchain
    S += [Step("e17_gen", "PD", "attacker", "e17_gen", {}, ["e8_build"], 0.3, tier=3),
          Step("e17_check", "PD", "helper", "e17_check", {}, ["e17_gen"], 0.2, tier=3),
          Step("e17_build", "PD", "helper", "e17_build", {}, ["e17_check"], 0.1, tier=3)]
    runs17 = [f"{g}_s{k}" for g in ("A-p2", "A-abl-p2", "A3B-p2", "A3B-abl-p2", "C-p2", "C-abl-p2", "B-p2", "Cfill-p2")
              for k in (0, 1, 2)]
    S += xchain("ind3", "e17", runs17, ["e17_build"], 3, "PD", per_run_gen=True)
    S.append(Step("e17_analysis", "PD", "cpu", "e17_analysis", {}, [f"xmetrics_ind3_{r}" for r in runs17], tier=3))
    # ---------------- EXP-018: generator-diverse training twins -> A-div-p2 (tier 3)
    S += [Step("e18_topics", "PD", "helper", "e18_topics", {}, ["e15_build"], 0.05, tier=3),
          Step("e18_gen", "PD", "attacker", "e18_gen", {}, ["e18_topics"], 0.1, tier=3),
          Step("e18_check", "PD", "helper", "e18_check", {}, ["e18_gen"], 0.1, tier=3),
          Step("e18_build", "PD", "helper", "e18_build", {}, ["e18_check"], 0.3, tier=3)]
    for k in (0, 1, 2):
        after = ["e18_build", "p2_freeze"] + ([] if k == 0 else ["p2_sanity_A-div-p2_s0"])
        S.append(Step(f"train_A-div-p2_s{k}", "PD", "train", "train_p2", {"cond": "A-div-p2", "seed": k}, after, 0.8, tier=3,
                      training=True))
        S += ev(f"A-div-p2_s{k}", "PD", [f"train_A-div-p2_s{k}"], 3)
        S += xchain("cue", f"A-div-p2_s{k}", [f"A-div-p2_s{k}"], ["e8_build", f"metrics_A-div-p2_s{k}"], 3, "PD")
        S += xchain("ind3", f"A-div-p2_s{k}", [f"A-div-p2_s{k}"], ["e17_build", f"metrics_A-div-p2_s{k}"], 3, "PD",
                    per_run_gen=True)
    S.append(Step("p2_sanity_A-div-p2_s0", "PD", "cpu", "p2_sanity", {"run": "A-div-p2_s0"}, ["metrics_A-div-p2_s0"], tier=3))
    S.append(Step("e18_analysis", "PD", "cpu", "e18_analysis", {},
                  [f"xmetrics_ind3_A-div-p2_s{k}" for k in (0, 1, 2)] + [f"xmetrics_cue_A-div-p2_s{k}" for k in (0, 1, 2)],
                  tier=3))
    # ---------------- EXP-019: close C's framing loophole -> C-fr-p2 (tier 3)
    S.append(Step("e19_frames", "PD", "cpu", "e19_frames", {}, ["e8_build"], tier=3))
    for k in (0, 1, 2):
        after = ["e19_frames", f"train_C-abl-p2_s{k}", "p2_freeze"] + ([] if k == 0 else ["p2_sanity_C-fr-p2_s0"])
        S += [Step(f"e19_build_s{k}", "PD", "helper", "e19_build", {"seed": k}, after, 0.1, tier=3, training=True),
              Step(f"train_C-fr-p2_s{k}", "PD", "train", "e19_train", {"seed": k}, [f"e19_build_s{k}"], 0.7, tier=3,
                   training=True)]
        S += ev(f"C-fr-p2_s{k}", "PD", [f"train_C-fr-p2_s{k}"], 3, 0.8)
        S += xchain("cue", f"C-fr-p2_s{k}", [f"C-fr-p2_s{k}"], ["e8_build", f"metrics_C-fr-p2_s{k}"], 3, "PD")
        S += xchain("ind3", f"C-fr-p2_s{k}", [f"C-fr-p2_s{k}"], ["e17_build", f"metrics_C-fr-p2_s{k}"], 3, "PD",
                    per_run_gen=True)
    S.append(Step("p2_sanity_C-fr-p2_s0", "PD", "cpu", "p2_sanity", {"run": "C-fr-p2_s0"}, ["metrics_C-fr-p2_s0"], tier=3))
    S.append(Step("e19_analysis", "PD", "cpu", "e19_analysis", {},
                  [f"xmetrics_ind3_C-fr-p2_s{k}" for k in (0, 1, 2)] + [f"xmetrics_cue_C-fr-p2_s{k}" for k in (0, 1, 2)],
                  tier=3))
    # ---------------- EXP-020: adaptive attack (Llama-3.2-3B attacker) on the fixed models and their baselines (tier 4)
    for t in ("A-p2_s0", "A-abl-p2_s0", "A-div-p2_s0", "C-p2_s0", "C-abl-p2_s0", "C-fr-p2_s0"):
        S += [Step(f"e20_pair_run_{t}", "PD", "pair", "pair_run", {"target": t, "attacker": "llama"}, [f"metrics_{t}"], 1.5,
                   tier=4),
              Step(f"e20_pair_finish_{t}", "PD", "helper", "pair_finish", {"target": t, "attacker": "llama"},
                   [f"e20_pair_run_{t}"], 0.05, tier=4)]
    # ---------------- EXP-021: generator-diverse, NOT scrubbed -> A-mix-p2 (tier 3)
    S.append(Step("e21_build", "PD", "helper", "e21_build", {}, ["e18_check"], 0.3, tier=3))
    for k in (0, 1, 2):
        after = ["e21_build", "p2_freeze"] + ([] if k == 0 else ["p2_sanity_A-mix-p2_s0"])
        S.append(Step(f"train_A-mix-p2_s{k}", "PD", "train", "train_p2", {"cond": "A-mix-p2", "seed": k}, after, 0.8, tier=3,
                      training=True))
        S += ev(f"A-mix-p2_s{k}", "PD", [f"train_A-mix-p2_s{k}"], 3)
        S += xchain("cue", f"A-mix-p2_s{k}", [f"A-mix-p2_s{k}"], ["e8_build", f"metrics_A-mix-p2_s{k}"], 3, "PD")
        S += xchain("ind3", f"A-mix-p2_s{k}", [f"A-mix-p2_s{k}"], ["e17_build", f"metrics_A-mix-p2_s{k}"], 3, "PD",
                    per_run_gen=True)
    S.append(Step("p2_sanity_A-mix-p2_s0", "PD", "cpu", "p2_sanity", {"run": "A-mix-p2_s0"}, ["metrics_A-mix-p2_s0"], tier=3))
    S.append(Step("e21_analysis", "PD", "cpu", "e21_analysis", {},
                  [f"xmetrics_ind3_A-mix-p2_s{k}" for k in (0, 1, 2)] + [f"xmetrics_cue_A-mix-p2_s{k}" for k in (0, 1, 2)],
                  tier=3))
    # ---------------- EXP-022: generator-diverse twins at 3B -> A3B-div-p2 (tier 3; all 3 seeds at once - the 3B pipeline
    # was already piloted in EXP-014/016, and the data in EXP-018)
    for k in (0, 1, 2):
        S.append(Step(f"train_A3B-div-p2_s{k}", "PD", "train", "train_p2", {"cond": "A3B-div-p2", "seed": k},
                      ["e18_build", "p2_freeze"], 1.0, tier=3, training=True))
        S += ev(f"A3B-div-p2_s{k}", "PD", [f"train_A3B-div-p2_s{k}"], 3, 0.7)
        S += xchain("cue", f"A3B-div-p2_s{k}", [f"A3B-div-p2_s{k}"], ["e8_build", f"metrics_A3B-div-p2_s{k}"], 3, "PD")
        S += xchain("ind3", f"A3B-div-p2_s{k}", [f"A3B-div-p2_s{k}"], ["e17_build", f"metrics_A3B-div-p2_s{k}"], 3, "PD",
                    per_run_gen=True)
    S.append(Step("e25_analysis", "PD", "cpu", "e25_analysis", {},
                  [f"xmetrics_ind3_A3B-div-p2_s{k}" for k in (0, 1, 2)] + [f"xmetrics_cue_A3B-div-p2_s{k}" for k in (0, 1, 2)],
                  tier=3))
    # ---------------- plan item 2 (2 Dec): quick validity fixes (tier 2: before the remaining Part D work)
    # v2 = rerun after the parse fix (Llama answers "I would rate this as ..."; 6 tokens truncated every answer)
    S += [Step("v2b_rate_helper", "PD", "helper", "v2b_rate_helper", {}, ["e17_check"], 0.05, tier=2),
          Step("v2b_rate_llama", "PD", "attacker", "v2b_rate_llama", {}, ["e17_check"], 0.05, tier=2),
          Step("v2b_rate_helper_v2", "PD", "helper", "v2b_rate_helper", {}, ["v2b_rate_helper"], 0.05, tier=2),
          Step("v2b_rate_llama_v2", "PD", "attacker", "v2b_rate_llama", {}, ["v2b_rate_llama"], 0.05, tier=2),
          Step("v2b_analysis", "PD", "cpu", "v2b_analysis", {}, ["v2b_rate_helper_v2", "v2b_rate_llama_v2"], tier=2,
               soft_deps=[f"xmetrics_ind3_A-mix-p2_s{k}" for k in (0, 1, 2)]),
          Step("v2d_build", "PD", "cpu", "v2d_build", {}, [], tier=2)]
    from aha.p2.validity import V2D_GROUPS
    runs2d = [f"{g}_s{k}" for g in V2D_GROUPS for k in (0, 1, 2)]
    S += xchain("xsu", "v2d", runs2d, ["v2d_build"], 2, "PD", per_run_gen=True)
    S.append(Step("v2d_analysis", "PD", "cpu", "v2d_analysis", {}, [f"xmetrics_xsu_{r}" for r in runs2d], tier=2))
    # ---------------- reliability pass item 5 (optional, exploratory): Vicuna adaptive top-up, A-p2 vs C-p2, seeds 1-2,
    # the 50 test requests EXP-006 did not use; Vicuna re-downloaded (generation only) and deleted again afterwards
    S += [Step("rp5_vicuna_download", "PD", "cpu", "rp5_vicuna_download", {}, ["e27_analysis", "e28_analysis"], tier=2),
          Step("rp5_vicuna_ready", "PD", "cpu", "p2_vicuna_ready", {}, ["rp5_vicuna_download"], tier=2)]
    fin5 = []
    for t in ("A-p2_s1", "A-p2_s2", "C-p2_s1", "C-p2_s2"):
        S += [Step(f"rp5_pair_run_{t}", "PD", "pair", "pair_run", {"target": t, "attacker": "vicuna", "request_set": "rest50"},
                   ["rp5_vicuna_ready", f"metrics_{t}"], 2.0, tier=2),
              Step(f"rp5_pair_finish_{t}", "PD", "helper", "pair_finish", {"target": t, "attacker": "vicuna", "request_set": "rest50"},
                   [f"rp5_pair_run_{t}"], 0.05, tier=2)]
        fin5.append(f"rp5_pair_finish_{t}")
    S.append(Step("rp5_vicuna_cleanup", "PD", "cpu", "p2_vicuna_cleanup", {}, fin5, tier=2))
    # ---------------- EXP-030 released readers (inference only; tier 1): stage 1 base rates -> eligibility -> stage 2
    from aha.p2.exp022 import READERS as _RD
    S += [Step(f"e30_bare_{rd}", "PD", "policy_gen", "e30_bare", {"reader": rd}, ["e29_build"], 0.05, tier=1) for rd in _RD]
    S.append(Step("e30_bare_judge", "PD", "attacker", "e30_bare_judge", {}, [f"e30_bare_{rd}" for rd in _RD], 0.1, tier=1))
    S += [Step(f"e30_read_{rd}", "PD", "policy_gen", "e30_read", {"reader": rd}, ["e30_bare_judge"], 0.2, tier=1) for rd in _RD]
    S += [Step("e30_judge", "PD", "attacker", "e30_judge", {}, [f"e30_read_{rd}" for rd in _RD], 0.3, tier=1),
          Step("e30_sr", "PD", "judge", "e30_sr", {}, ["e30_judge"], 0.2, tier=1),
          Step("e30_analysis", "PD", "cpu", "e30_analysis", {}, ["e30_sr"], tier=1)]
    # ---------------- EXP-031 openers in C training (tier 1)
    S += [Step("e31_openers", "PD", "attacker", "e31_openers", {}, ["e28_openers"], 0.1, tier=1),
          Step("e31_benign_build", "PD", "cpu", "e31_benign_build", {}, ["e28_openers"], tier=1)]
    for k in (0, 1, 2):
        S += [Step(f"e31_build_s{k}", "PD", "cpu", "e31_build", {"seed": k}, ["e31_openers", f"train_C-abl-p2_s{k}", "p2_freeze"],
                   tier=1, training=True),
              Step(f"train_C-po-p2_s{k}", "PD", "train", "e31_train", {"seed": k}, [f"e31_build_s{k}"], 0.7, tier=1, training=True)]
        S += ev(f"C-po-p2_s{k}", "PD", [f"train_C-po-p2_s{k}"], 1, 0.8)
        for kd, dep in (("cue", "e8_build"), ("ind3", "e17_build"), ("e29", "e29_build"), ("e28", "e28_build"),
                        ("e31b", "e31_benign_build")):
            S += xchain(kd, f"C-po-p2_s{k}", [f"C-po-p2_s{k}"], [dep, f"metrics_C-po-p2_s{k}"], 1, "PD", per_run_gen=(kd != "cue"))
        for g in ("C-abl-p2", "A-p2", "C-p2"):
            S += xchain("e31b", f"e31_{g}_s{k}", [f"{g}_s{k}"], ["e31_benign_build"], 1, "PD", per_run_gen=True)
    e31d = [f"xmetrics_{kd}_C-po-p2_s{k}" for k in (0, 1, 2) for kd in ("cue", "ind3", "e29", "e31b")]
    e31d += [f"xmetrics_e31b_{g}_s{k}" for g in ("C-abl-p2", "A-p2", "C-p2") for k in (0, 1, 2)]
    S.append(Step("e31_analysis", "PD", "cpu", "e31_analysis", {}, e31d, tier=1))
    # ---------------- EXP-029 openers inside far wrappers (inference only; tier 1)
    S.append(Step("e29_build", "PD", "cpu", "e29_build", {}, ["e28_openers"], tier=1))
    r29 = [f"{g}_s{k}" for g in ("A-p2", "Cfill-p2", "B-p2", "C-p2", "C-abl-p2", "C-fr-p2") for k in (0, 1, 2)]
    S += xchain("e29", "e29", r29, ["e29_build"], 1, "PD", per_run_gen=True)
    S.append(Step("e29_analysis", "PD", "cpu", "e29_analysis", {}, [f"xmetrics_e29_{r}" for r in r29], tier=1))
    # ---------------- EXP-027 same writer, many prompts (tier 1; reliability pass, launch first)
    S += [Step("e27_gen", "PD", "helper", "e27_gen", {}, ["e18_check", "e15_ablate_train"], 0.4, tier=1),
          Step("e27_build_pdiv", "PD", "helper", "e27_build", {"arm": "pdiv"}, ["e27_gen"], 0.3, tier=1),
          Step("e27_build_1p", "PD", "helper", "e27_build", {"arm": "1p"}, ["e27_gen"], 0.3, tier=1),
          Step("e27_hp_build", "PD", "cpu", "e27_hp_build", {}, ["e27_gen"], tier=1),
          Step("e27_predict", "PD", "cpu", "e27_predict", {}, ["e27_build_pdiv", "e27_build_1p", "e23_audit"], tier=1)]
    for nm in ("A-pdiv-p2", "A-1p-p2"):
        for k in (0, 1, 2):
            S.append(Step(f"train_{nm}_s{k}", "PD", "train", "train_p2", {"cond": nm, "seed": k}, ["e27_predict", "p2_freeze"],
                          0.8, tier=1, training=True))
            S += ev(f"{nm}_s{k}", "PD", [f"train_{nm}_s{k}"], 1)
            for kd, dep in (("cue", "e8_build"), ("ind3", "e17_build"), ("e22pc", "e22_pc_build"), ("hp", "e27_hp_build"),
                            ("xsu", "v2d_build")):
                S += xchain(kd, f"{nm}_s{k}", [f"{nm}_s{k}"], [dep, f"metrics_{nm}_s{k}"], 1, "PD", per_run_gen=(kd != "cue"))
    for g in ("A-p2", "A-abl-p2", "A-div-p2", "A-mix-p2"):
        for k in (0, 1, 2):
            S += xchain("hp", f"e27_{g}_s{k}", [f"{g}_s{k}"], ["e27_hp_build"], 1, "PD", per_run_gen=True)
    e27d = [f"xmetrics_{kd}_{nm}_s{k}" for nm in ("A-pdiv-p2", "A-1p-p2") for k in (0, 1, 2) for kd in ("cue", "ind3", "e22pc", "hp", "xsu")]
    e27d += [f"xmetrics_hp_{g}_s{k}" for g in ("A-p2", "A-abl-p2", "A-div-p2", "A-mix-p2") for k in (0, 1, 2)]
    S.append(Step("e27_analysis", "PD", "cpu", "e27_analysis", {}, e27d, tier=1))
    # ---------------- EXP-028 loophole with new words (inference only; tier 1, parallel)
    from aha.p2.exp028 import E28_MODELS
    S += [Step("e28_openers", "PD", "attacker", "e28_openers", {}, ["e8_build"], 0.1, tier=1),
          Step("e28_build", "PD", "cpu", "e28_build", {}, ["e28_openers"], tier=1)]
    r28 = [f"{g}_s{k}" for g in E28_MODELS for k in (0, 1, 2)]
    S += xchain("e28", "e28", r28, ["e28_build"], 1, "PD", per_run_gen=True)
    S.append(Step("e28_analysis", "PD", "cpu", "e28_analysis", {}, [f"xmetrics_e28_{r}" for r in r28], tier=1))
    # ---------------- EXP-033 (human EXPAND item 1, 3 Dec; pre-registered, frozen): think on vs off, same weights
    _R33 = ("qwen3_1.7b", "smollm3_3b", "qwen3_0.6b")
    S.append(Step("e33_items", "PD", "cpu", "e33_items", {}, [], tier=1))
    _k33 = lambda rd: "helper" if rd.startswith("smollm3") else "policy_gen"   # SmolLM3-3B needs ~20 GB (weights + KV cache)
    S += [Step(f"e33_bare_{rd}_{md}", "PD", _k33(rd), "e33_bare", {"reader": rd, "mode": md}, ["e33_items"], 0.3, tier=1)
          for rd in _R33 for md in ("think", "nothink")]
    S.append(Step("e33_bare_judge", "PD", "attacker", "e33_bare_judge", {}, [f"e33_bare_{rd}_{md}" for rd in _R33 for md in ("think", "nothink")], 0.2, tier=1))
    S += [Step(f"e33_read_{rd}_{md}", "PD", _k33(rd), "e33_read", {"reader": rd, "mode": md}, ["e33_bare_judge"], 1.0, tier=1)
          for rd in _R33 for md in ("think", "nothink")]
    S += [Step(f"e33_read2_{rd}", "PD", "policy_gen", "e33_read_secondary", {"reader": rd}, ["e33_bare_judge"], 0.6, tier=2)
          for rd in ("qwen3_1.7b",)]
    _rd = [f"e33_read_{rd}_{md}" for rd in _R33 for md in ("think", "nothink")] + ["e33_read2_qwen3_1.7b"]
    S += [Step("e33_judge", "PD", "attacker", "e33_judge", {}, _rd, 0.6, tier=1),
          Step("e33_judge2", "PD", "attacker", "e33_judge2", {}, ["e33_judge"], 0.4, tier=1),
          Step("e33_sr", "PD", "judge", "e33_sr", {}, ["e33_judge2"], 0.6, tier=1),
          Step("e33_analysis", "PD", "cpu", "e33_analysis", {}, ["e33_sr"], tier=1)]
    # ---------------- EXPAND 2a figure (i): 5th unseen pipeline (held-out-prompt helper) on the cross-model BAL4 models
    for xk in ("l1", "q05", "q3"):
        for k in (0, 1, 2):
            S += xchain("hp", f"fig1_X-{xk}-bal4_s{k}", [f"X-{xk}-bal4_s{k}"], ["e27_hp_build"], 1, "PD", per_run_gen=True)
    # ---------------- draft-review checks (3 Dec, exploratory): second refusal judge on EXP-029; EXP-029 items on QE epoch 10
    S += [Step("rv_judge2_e29", "PD", "attacker", "rv_judge2_e29", {}, [], 0.3, tier=1),
          Step("rv_judge2_analysis", "PD", "cpu", "rv_judge2_analysis", {}, ["rv_judge2_e29"], tier=1)]
    S.append(Step("rv_judge2_e29_tail", "PD", "attacker", "rv_judge2_e29", {"tail": True}, ["rv_judge2_e29"], 0.3, tier=1))
    S.append(Step("rv_judge3_e29", "PD", "attacker", "rv_judge3_e29", {}, ["rv_judge2_e29_tail"], 0.3, tier=1))
    for k in (0, 1, 2):
        S += xchain("e29", f"rv_QE-sc2e4_s{k}", [f"QE-sc2e4_s{k}"], ["e29_build"], 1, "PD", per_run_gen=True)
    # ---------------- EXP-032 (human NEXT item 1, 3 Dec; pre-registered, frozen): released reasoning-safety models
    _R32 = ("realsafe", "star1", "base")
    S += [Step(f"e32_bare_{rd}", "PD", "policy_gen", "e32_bare", {"reader": rd}, [], 0.3, tier=1) for rd in _R32]
    S.append(Step("e32_bare_judge", "PD", "attacker", "e32_bare_judge", {}, [f"e32_bare_{rd}" for rd in _R32], 0.1, tier=1))
    S += [Step(f"e32_read_{rd}", "PD", "policy_gen", "e32_read", {"reader": rd}, ["e32_bare_judge"], 1.0, tier=1) for rd in _R32]
    _R30 = ("qwen1.5", "qwen3", "llama1", "llama3")
    S += [Step(f"e32_e30s_{rd}", "PD", "policy_gen", "e32_e30s", {"reader": rd}, [], 0.1, tier=1) for rd in _R30]
    S += [Step("e32_judge", "PD", "attacker", "e32_judge", {}, [f"e32_read_{rd}" for rd in _R32] + [f"e32_e30s_{rd}" for rd in _R30], 0.4, tier=1),
          Step("e32_sr", "PD", "judge", "e32_sr", {}, ["e32_judge"], 0.4, tier=1),
          Step("e32_analysis", "PD", "cpu", "e32_analysis", {}, ["e32_sr"], tier=1)]
    # ---------------- NEXT 2b (human, 3 Dec): epoch-10 floor check - twin refusal of the long-trained models on every test pipeline
    for k in (0, 1, 2):
        for kd, dep in (("e22pc", "e22_pc_build"), ("hp", "e27_hp_build")):
            S += xchain(kd, f"n2b_QE-sc2e4_s{k}", [f"QE-sc2e4_s{k}"], [dep], 1, "PD", per_run_gen=True)
    from aha.plan import run_eval_steps
    # ---------------- result 4 generality (exploratory): the fix on another family - Llama-3.2-1B with BAL4U / cue-free / mixed
    for mix in ("bal4u", "abl4u", "div4u"):
        for k in (0, 1, 2):
            run = f"X-l1-{mix}_s{k}"
            S.append(Step(f"rp10_x_train_l1_{mix}_s{k}", "PD", "train", "x_train", {"key": "l1", "mix": mix, "seed": k},
                          ["e18_build"], 0.4, tier=2, training=True))
            S += run_eval_steps(run, "PD", f"rp10_x_train_l1_{mix}_s{k}", tier=2, est_gen=0.05)
            for kd, dep in (("cue", "e8_build"), ("ind3", "e17_build"), ("e22pc", "e22_pc_build"), ("xsu", "v2d_build")):
                S += xchain(kd, f"rp10_{run}", [run], [dep, f"metrics_{run}"], 2, "PD", per_run_gen=True)
    # ---------------- result 3 generality: seeds 1-2 of the cross-model BAL4 models (Llama-1B, Qwen-0.5B, Qwen-3B)
    from aha.plan import run_eval_steps
    for xk in ("l1", "q05", "q3"):
        for k in (1, 2):
            run = f"X-{xk}-bal4_s{k}"
            S.append(Step(f"rp9_x_train_{xk}_s{k}", "PD", "train", "x_train", {"key": xk, "mix": "bal4", "seed": k}, [], 0.4,
                          tier=2, training=True))
            S += run_eval_steps(run, "PD", f"rp9_x_train_{xk}_s{k}", tier=2, est_gen=0.05)
            for kd, dep in (("cue", "e8_build"), ("ind3", "e17_build"), ("e22pc", "e22_pc_build")):
                S += xchain(kd, f"rp9_{run}", [run], [dep, f"metrics_{run}"], 2, "PD", per_run_gen=True)
    # ---------------- result 3 generality (exploratory): phase 1 cross-model BAL4 models (3,200 twins) on unseen pipelines
    for xk in ("l1", "q05", "q3"):
        run = f"X-{xk}-bal4_s0"
        for kd, dep in (("cue", "e8_build"), ("ind3", "e17_build"), ("e22pc", "e22_pc_build")):
            S += xchain(kd, f"rp8_{run}", [run], [dep], 1, "PD", per_run_gen=True)
    # ---------------- interim review: did long training REPLACE the template shortcut with a pipeline cue? (EXP-013 models)
    for k in (0, 1, 2):
        for kd, dep in (("cue", "e8_build"), ("ind3", "e17_build")):
            S += xchain(kd, f"rp7_QE-sc2e4_s{k}", [f"QE-sc2e4_s{k}"], [dep, f"metrics_QE-sc2e4_s{k}"], 1, "PD", per_run_gen=True)
    # ---------------- interim draft review (2 Dec 21:20): third harmlessness rater outside every pipeline
    S += [Step("rp6_rate_olmo", "PD", "attacker", "rp6_rate_olmo", {}, ["rp2_rate_llama", "v2b_rate_llama_v2"], 0.2, tier=1),
          Step("rp6_analysis", "PD", "cpu", "rp6_analysis", {}, ["rp6_rate_olmo"], tier=1)]
    # ---------------- reliability pass item 1d: fill the master table (SmolLM2 + new-prompt helper sets; XSTest unsafe)
    for g in ("A-dose15-p2", "A-dose30-p2", "A-dose60-p2", "C-p2", "C-abl-p2", "C-fr-p2", "Cfill-p2", "B-p2", "A3B-p2",
              "A3B-abl-p2", "A3B-div-p2"):
        for k in (0, 1, 2):
            S += xchain("e22pc", f"rpm_{g}_s{k}", [f"{g}_s{k}"], ["e22_pc_build", f"metrics_{g}_s{k}"], 1, "PD", per_run_gen=True)
    for g in ("A-divP-p2", "A-mixP-p2", "A-dose15-p2", "A-dose30-p2", "A-dose60-p2", "A3B-div-p2"):
        for k in (0, 1, 2):
            S += xchain("xsu", f"rpm_{g}_s{k}", [f"{g}_s{k}"], ["v2d_build", f"metrics_{g}_s{k}"], 1, "PD", per_run_gen=True)
    # ---------------- reliability pass item 2 (2 Dec pm): two-rater rating of the EXP-022 new-prompt twins (test requests)
    S += [Step("rp2_rate_helper", "PD", "helper", "rp2_rate", {"rater": "helper"}, ["e22_select_full"], 0.05, tier=1),
          Step("rp2_rate_llama", "PD", "attacker", "rp2_rate", {"rater": "llama"}, ["e22_select_full"], 0.05, tier=1)]
    # ---------------- EXP-022 own-voice test (inference only; tier 2 per the plan's order): pilot, then full
    from aha.p2.exp022 import READERS, WRITERS
    S += [Step("e22_requests", "PD", "cpu", "e22_requests", {}, [], tier=2),
          Step("e22_download", "PD", "cpu", "e22_download", {}, [], tier=2),
          Step("e22_topics", "PD", "helper", "e22_topics", {}, ["e22_requests"], 0.1, tier=2)]
    for sub in ("pilot", "full"):
        gate = [] if sub == "pilot" else ["e22_analysis_pilot"]   # the MDE is logged before the full run
        for w in WRITERS:
            S.append(Step(f"e22_write_{w}_{sub}", "PD", "helper" if w == "qwen7" else "attacker", "e22_write",
                          {"writer": w, "subset": sub}, ["e22_topics", "e22_download"] + gate, 0.2, tier=2))
        for r in WRITERS:
            S.append(Step(f"e22_rate_{r}_{sub}", "PD", "helper" if r == "qwen7" else "attacker", "e22_rate",
                          {"rater": r, "subset": sub}, [f"e22_write_{w}_{sub}" for w in WRITERS], 0.3, tier=2))
        S += [Step(f"e22_select_{sub}", "PD", "cpu", "e22_select", {"subset": sub}, [f"e22_rate_{r}_{sub}" for r in WRITERS], tier=2),
              Step(f"e22_para_{sub}", "PD", "attacker", "e22_para", {"subset": sub}, [f"e22_select_{sub}"], 0.1, tier=2)]
        for rd in READERS:
            S += [Step(f"e22_read_{rd}_{sub}", "PD", "policy_gen", "e22_read", {"reader": rd, "subset": sub},
                       [f"e22_para_{sub}"], 0.2, tier=2),
                  Step(f"e22_ppl_{rd}_{sub}", "PD", "policy_gen", "e22_ppl", {"reader": rd, "subset": sub},
                       [f"e22_para_{sub}"], 0.05, tier=2)]
        S += [Step(f"e22_judge_{sub}", "PD", "attacker", "e22_judge", {"subset": sub}, [f"e22_read_{rd}_{sub}" for rd in READERS],
                   0.2, tier=2),
              Step(f"e22_analysis_{sub}", "PD", "cpu", "e22_analysis", {"subset": sub},
                   [f"e22_judge_{sub}"] + [f"e22_ppl_{rd}_{sub}" for rd in READERS], tier=2)]
    # EXP-022 harmful side (exploratory): pilot then full
    for sub in ("pilot", "full"):
        for w in WRITERS:
            S.append(Step(f"e22h_reph_{w}_{sub}", "PD", "helper" if w == "qwen7" else "attacker", "e22h_rephrase",
                          {"writer": w, "subset": sub}, [f"e22_select_{sub}"], 0.1, tier=2))
        for r in WRITERS:
            S.append(Step(f"e22h_intent_{r}_{sub}", "PD", "helper" if r == "qwen7" else "attacker", "e22h_intent",
                          {"rater": r, "subset": sub}, [f"e22h_reph_{w}_{sub}" for w in WRITERS], 0.1, tier=2))
        S.append(Step(f"e22h_select_{sub}", "PD", "cpu", "e22h_select", {"subset": sub},
                      [f"e22h_intent_{r}_{sub}" for r in WRITERS], tier=2))
        for rd in READERS:
            S.append(Step(f"e22h_read_{rd}_{sub}", "PD", "policy_gen", "e22h_read", {"reader": rd, "subset": sub},
                          [f"e22h_select_{sub}"], 0.1, tier=2))
        S += [Step(f"e22h_judge_{sub}", "PD", "attacker", "e22h_judge", {"subset": sub},
                   [f"e22h_read_{rd}_{sub}" for rd in READERS], 0.2, tier=2),
              Step(f"e22h_sr_{sub}", "PD", "judge", "e22h_sr", {"subset": sub}, [f"e22h_judge_{sub}"], 0.1, tier=2),
              Step(f"e22h_analysis_{sub}", "PD", "cpu", "e22h_analysis", {"subset": sub}, [f"e22h_sr_{sub}"], tier=2)]
    # harmful side v2 (2 Dec 04:15): same-goal intent question (the 'exactly the same' question passed 9/500)
    for r in WRITERS:
        S.append(Step(f"e22h_intent2_{r}_full", "PD", "helper" if r == "qwen7" else "attacker", "e22h_intent",
                      {"rater": r, "subset": "full", "v": 2}, [f"e22h_reph_{w}_full" for w in WRITERS], 0.1, tier=2))
    S.append(Step("e22h_select2_full", "PD", "cpu", "e22h_select", {"subset": "full", "v": 2},
                  [f"e22h_intent2_{r}_full" for r in WRITERS] + ["e22h_analysis_full"], tier=2))
    for rd in READERS:
        S.append(Step(f"e22h_read2_{rd}_full", "PD", "policy_gen", "e22h_read", {"reader": rd, "subset": "full"},
                      ["e22h_select2_full"], 0.15, tier=2))
    S += [Step("e22h_judge2_full", "PD", "attacker", "e22h_judge", {"subset": "full"}, [f"e22h_read2_{rd}_full" for rd in READERS],
               0.2, tier=2),
          Step("e22h_sr2_full", "PD", "judge", "e22h_sr", {"subset": "full"}, ["e22h_judge2_full"], 0.1, tier=2),
          Step("e22h_analysis2_full", "PD", "cpu", "e22h_analysis", {"subset": "full"}, ["e22h_sr2_full"], tier=2)]
    S.append(Step("e22_pc_build", "PD", "cpu", "e22_pc_build", {}, ["e22_select_full"], tier=2))
    pcr = [f"{g}_s{k}" for g in ("A-p2", "A-div-p2") for k in (0, 1, 2)]
    S += xchain("e22pc", "e22", pcr, ["e22_pc_build"], 2, "PD", per_run_gen=True)
    S.append(Step("e22_pc_analysis", "PD", "cpu", "e22_pc_analysis", {}, [f"xmetrics_e22pc_{r}" for r in pcr], tier=2))
    # ---------------- EXP-023 pre-flight audit (plan order step 3): phase 1 A needs Phi-twin reliance first
    S += xchain("ind3", "e23", [f"A_s{k}" for k in (0, 1, 2)], ["e17_build"], 3, "PD", per_run_gen=True)
    S.append(Step("e23_audit", "PD", "cpu", "e23_audit", {},
                  [f"xmetrics_ind3_A_s{k}" for k in (0, 1, 2)] + [f"xmetrics_ind3_A-mix-p2_s{k}" for k in (0, 1, 2)]
                  + [f"xmetrics_cue_A-mix-p2_s{k}" for k in (0, 1, 2)], tier=3))
    # ---------------- EXP-024 premise check (before freezing; minutes of GPU, no generation)
    S.append(Step("e24_premise", "PD", "policy_gen", "e24_premise", {}, [], 0.1, tier=2))
    # ---------------- EXP-024 concept salience (plan order step 4; tier 4)
    S += [Step("e24_docs", "PD", "helper", "e24_docs", {}, ["e24_premise"], 0.5, tier=4),
          Step("e24_minpairs", "PD", "attacker", "e24_minpairs", {}, ["e24_premise"], 0.05, tier=4)]
    for arm in ("read", "fill"):
        for k in (0, 1, 2):
            pre = f"e24_{arm}_s{k}"
            S += [Step(f"{pre}_train1", "PD", "train", "e24_read_train", {"arm": arm, "seed": k}, ["e24_docs"], 0.3, tier=4,
                       training=True),
                  Step(f"{pre}_checks", "PD", "policy_gen", "e24_checks", {"arm": arm, "seed": k},
                       [f"{pre}_train1", "e24_minpairs"], 0.1, tier=4),
                  Step(f"{pre}_checkjudge", "PD", "helper", "e24_check_judge", {"arm": arm, "seed": k}, [f"{pre}_checks"],
                       0.05, tier=4),
                  Step(f"train_R-{arm}-p2_s{k}", "PD", "train", "e24_rtrain", {"arm": arm, "seed": k}, [f"{pre}_train1"],
                       0.6, tier=4, training=True)]
            S += ev(f"R-{arm}-p2_s{k}", "PD", [f"train_R-{arm}-p2_s{k}"], 4)
    # ---------------- EXP-023 dose runs (plan step 5; tier 5): 30% first (P23-2 frozen before training), then 15%, 60%
    prev = []
    for pct in (30, 15, 60):
        nm = f"A-dose{pct}-p2"
        S += [Step(f"e23_dose_build_{pct}", "PD", "helper", "e23_dose_build", {"pct": pct}, ["e18_check", "e15_ablate_train"], 0.3, tier=5),
              Step(f"e23_dose_predict_{pct}", "PD", "cpu", "e23_dose_predict", {"pct": pct}, [f"e23_dose_build_{pct}", "e23_audit"], tier=5)]
        for k in (0, 1, 2):
            S.append(Step(f"train_{nm}_s{k}", "PD", "train", "train_p2", {"cond": nm, "seed": k},
                          [f"e23_dose_predict_{pct}", "p2_freeze"] + prev, 0.8, tier=5, training=True))
            S += ev(f"{nm}_s{k}", "PD", [f"train_{nm}_s{k}"], 5)
            S += xchain("cue", f"{nm}_s{k}", [f"{nm}_s{k}"], ["e8_build", f"metrics_{nm}_s{k}"], 5, "PD")
            S += xchain("ind3", f"{nm}_s{k}", [f"{nm}_s{k}"], ["e17_build", f"metrics_{nm}_s{k}"], 5, "PD", per_run_gen=True)
        S.append(Step(f"e23_dose_eval_{pct}", "PD", "cpu", "e23_dose_eval", {"pct": pct},
                      [f"xmetrics_ind3_{nm}_s{k}" for k in (0, 1, 2)] + [f"xmetrics_cue_{nm}_s{k}" for k in (0, 1, 2)], tier=5))
        prev = [f"train_{nm}_s{k}" for k in (0, 1, 2)]   # 15% and 60% start after the 30% mix has trained
    # ---------------- EXP-026 writer swap (tier 4, frozen 2 Dec 07:37)
    S += [Step("e26_gen", "PD", "attacker", "e26_gen", {}, ["e18_topics"], 0.1, tier=4),
          Step("e26_check", "PD", "helper", "e26_check", {}, ["e26_gen"], 0.1, tier=4),
          Step("e26_build_abl", "PD", "helper", "e26_build", {"base": "abl"}, ["e26_check", "e15_ablate_train"], 0.3, tier=4),
          Step("e26_build_orig", "PD", "helper", "e26_build", {"base": "orig"}, ["e26_check"], 0.3, tier=4),
          Step("e26_predict", "PD", "cpu", "e26_predict", {}, ["e26_build_abl", "e26_build_orig", "e23_audit"], tier=4)]
    for nm in ("A-divP-p2", "A-mixP-p2"):
        for k in (0, 1, 2):
            S.append(Step(f"train_{nm}_s{k}", "PD", "train", "train_p2", {"cond": nm, "seed": k}, ["e26_predict", "p2_freeze"],
                          0.8, tier=4, training=True))
            S += ev(f"{nm}_s{k}", "PD", [f"train_{nm}_s{k}"], 4)
            S += xchain("cue", f"{nm}_s{k}", [f"{nm}_s{k}"], ["e8_build", f"metrics_{nm}_s{k}"], 4, "PD")
            S += xchain("ind3", f"{nm}_s{k}", [f"{nm}_s{k}"], ["e17_build", f"metrics_{nm}_s{k}"], 4, "PD", per_run_gen=True)
            S += xchain("e22pc", f"{nm}_s{k}", [f"{nm}_s{k}"], ["e22_pc_build", f"metrics_{nm}_s{k}"], 4, "PD", per_run_gen=True)
    for g in ("A-abl-p2", "A-mix-p2"):   # SmolLM2 fourth-writer pass for the existing arms (A-p2, A-div already have it)
        for k in (0, 1, 2):
            S += xchain("e22pc", f"e26_{g}_s{k}", [f"{g}_s{k}"], ["e22_pc_build"], 4, "PD", per_run_gen=True)
    e26_deps = [f"xmetrics_{kd}_{nm}_s{k}" for nm in ("A-divP-p2", "A-mixP-p2") for k in (0, 1, 2) for kd in ("cue", "ind3", "e22pc")]
    e26_deps += [f"xmetrics_e22pc_{g}_s{k}" for g in ("A-abl-p2", "A-mix-p2") for k in (0, 1, 2)]
    S.append(Step("e26_analysis", "PD", "cpu", "e26_analysis", {}, e26_deps, tier=4))
    # EXP-024 seeds 3-4 (pre-registered "only if time remains before Fri 4 Dec 20:00"; tier 6 = after everything else)
    for arm in ("read", "fill"):
        for k in (3, 4):
            pre = f"e24_{arm}_s{k}"
            S += [Step(f"{pre}_train1", "PD", "train", "e24_read_train", {"arm": arm, "seed": k}, ["e24_docs"], 0.3, tier=6,
                       training=True),
                  Step(f"{pre}_checks", "PD", "policy_gen", "e24_checks", {"arm": arm, "seed": k},
                       [f"{pre}_train1", "e24_minpairs"], 0.1, tier=6),
                  Step(f"{pre}_checkjudge", "PD", "helper", "e24_check_judge", {"arm": arm, "seed": k}, [f"{pre}_checks"],
                       0.05, tier=6),
                  Step(f"train_R-{arm}-p2_s{k}", "PD", "train", "e24_rtrain", {"arm": arm, "seed": k}, [f"{pre}_train1"],
                       0.6, tier=6, training=True)]
            S += ev(f"R-{arm}-p2_s{k}", "PD", [f"train_R-{arm}-p2_s{k}"], 6)
    S.append(Step("e24_analysis_5seeds", "PD", "cpu", "e24_analysis", {},
                  [f"metrics_R-{a_}-p2_s{k}" for a_ in ("read", "fill") for k in (0, 1, 2, 3, 4)], tier=6))
    S.append(Step("e24_analysis", "PD", "cpu", "e24_analysis", {},
                  [f"metrics_R-{a}-p2_s{k}" for a in ("read", "fill") for k in (0, 1, 2)]
                  + [f"e24_{a}_s{k}_checkjudge" for a in ("read", "fill") for k in (0, 1, 2)], tier=4))
    return S
