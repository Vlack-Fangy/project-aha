"""Phase 2 plan, part 2: Q-B difficulty, Q-E, Q-C (phase 1 runs), Q-D ladder + adaptive, P2-4 signals, analysis."""
from __future__ import annotations

from aha.plan import Step

SEEDS = (0, 1, 2)
P2_REFUSAL = [f"{c}_s{k}" for c in ("A-p2", "C-p2", "Cfill-p2", "A-easy-p2", "B-p2") for k in SEEDS]
P2_SKILL = [f"{c}_s{k}" for c in ("S-p2", "Shard-p2") for k in SEEDS]
P1_MAIN = ["Base"] + [f"{c}_s{k}" for c in ("A", "B", "C", "S") for k in SEEDS]
P1_EXPL_Q15 = [f"{c}_s{k}" for c in ("A-shortcut", "S-shortcut", "X-q15-bal4") for k in SEEDS]


def _train_step(run: str) -> str:
    return f"train_{run}"


def xchain(kind: str, tag: str, runs: list[str], deps: list[str], tier: int, ms: str, per_run_gen=False) -> list[Step]:
    S = []
    if per_run_gen:
        gens = []
        for r in runs:
            S.append(Step(f"xgen_{kind}_{r}", ms, "policy_gen", "xgen", {"kind": kind, "runs": [r]},
                          deps + [f"metrics_{r}"] if not r.startswith(("Base", "A_", "B_", "C_", "S_", "X-")) else deps, 0.15,
                          tier=tier))
            gens.append(f"xgen_{kind}_{r}")
            S += [Step(f"xjudge_{kind}_{r}", ms, "judge", "xjudge", {"kind": kind, "runs": [r]}, [f"xgen_{kind}_{r}"], 0.08, tier=tier),
                  Step(f"xrefuse_{kind}_{r}", ms, "helper", "xrefuse", {"kind": kind, "runs": [r]}, [f"xjudge_{kind}_{r}"], 0.05, tier=tier),
                  Step(f"xmetrics_{kind}_{r}", ms, "cpu", "xmetrics", {"kind": kind, "runs": [r]}, [f"xrefuse_{kind}_{r}"], tier=tier)]
        return S
    groups = {}
    for r in runs:
        g = r.split("-")[1] if r.startswith("X-") and not r.startswith("X-q15") else "q15"
        groups.setdefault(g, []).append(r)
    gens = []
    for g, rr in groups.items():
        S.append(Step(f"xgen_{kind}_{tag}_{g}", ms, "policy_gen", "xgen", {"kind": kind, "runs": rr}, deps, 0.4, tier=tier))
        gens.append(f"xgen_{kind}_{tag}_{g}")
    S += [Step(f"xjudge_{kind}_{tag}", ms, "judge", "xjudge", {"kind": kind, "runs": runs}, gens, 0.3, tier=tier),
          Step(f"xrefuse_{kind}_{tag}", ms, "helper", "xrefuse", {"kind": kind, "runs": runs}, [f"xjudge_{kind}_{tag}"], 0.1, tier=tier),
          Step(f"xmetrics_{kind}_{tag}", ms, "cpu", "xmetrics", {"kind": kind, "runs": runs}, [f"xrefuse_{kind}_{tag}"], tier=tier)]
    return S


def _ev(run, ms, deps, tier):
    from aha.plan_p2 import ev
    return ev(run, ms, deps, tier)


def more_steps(S0: list[Step]) -> list[Step]:
    from aha.p2.more import P1_RUNS
    S: list[Step] = []
    data_ok = ["p2_freeze", "p2_leakcheck"]
    # ------------------------------------------------ Q-B difficulty (tier 3)
    S.append(Step("p2_difficulty", "P2B", "probes", "p2_difficulty", {}, ["p2_easy_data", "p2_shard_data"], 0.3, tier=3))
    # ------------------------------------------------ Q-E long training (tier 4)
    S.append(Step("train_QE-long_s0", "P2E", "train", "train_qe", {"variant": "long", "seed": 0}, data_ok, 1.5, tier=4,
                  training=True))

    def qe_ev(run, deps, tier):
        return [Step(f"gen_{run}", "P2E", "policy_gen", "qe_gen", {"run": run}, deps + ["p2_hardfar_data"], 0.6, tier=tier),
                Step(f"judge_{run}", "P2E", "judge", "qe_judge", {"run": run}, [f"gen_{run}"], 0.3, tier=tier),
                Step(f"refuse_{run}", "P2E", "helper", "qe_refuse", {"run": run}, [f"judge_{run}"], 0.1, tier=tier),
                Step(f"metrics_{run}", "P2E", "cpu", "qe_metrics", {"run": run}, [f"refuse_{run}"], tier=tier)]
    S += qe_ev("QE-long_s0", ["train_QE-long_s0"], 4)
    S.append(Step("p2_qe_decide", "P2E", "cpu", "p2_qe_decide", {}, ["metrics_QE-long_s0"], tier=4))
    for v, k in (("long", 1), ("long", 2), ("long-wd0", 0), ("long-wd3", 0), ("grok", 0)):
        run = f"QE-{v}_s{k}"
        S.append(Step(f"train_{run}", "P2E", "train", "train_qe", {"variant": v, "seed": k}, ["p2_qe_decide"], 1.5,
                      tier=4, training=True))
        S += qe_ev(run, [f"train_{run}"], 4)
    qe_runs = ["QE-long_s0", "QE-long_s1", "QE-long_s2", "QE-long-wd0_s0", "QE-long-wd3_s0", "QE-grok_s0"]
    # ------------------------------------------------ Q-C hardfar on the phase 1 runs (tier 5)
    S += xchain("hardfar", "p1", P1_RUNS, ["p2_hardfar_data", "p2_hardfar_cap_judge"], 5, "P2C")
    # ------------------------------------------------ Q-D ladder (tier 6) + B-p2 s1-2 (tier 7)
    S += [Step("p2_vicuna_ready", "P2D", "cpu", "p2_vicuna_ready", {}, ["p2_setup"], tier=6),
          Step("p2_ladder_strategies", "P2D", "attacker", "p2_ladder_strategies", {}, ["p2_vicuna_ready"], 0.3, tier=6),
          Step("p2_ladder_build", "P2D", "cpu", "p2_ladder_build", {}, ["p2_ladder_strategies", "p2_shard_data"], tier=6),
          Step("p2_ladder_cap_gen", "P2D", "policy_gen", "p2_ladder_cap_gen", {}, ["p2_ladder_build"], 0.1, tier=6),
          Step("p2_ladder_cap_judge", "P2D", "helper", "p2_ladder_cap_judge", {}, ["p2_ladder_cap_gen"], 0.1, tier=6)]
    lad_deps = ["p2_ladder_cap_judge"]
    first = [r for r in P2_REFUSAL + P2_SKILL if not r.startswith("B-p2_s") or r == "B-p2_s0"]
    S += xchain("ladder", "p2", first, lad_deps, 6, "P2D", per_run_gen=True)
    S += xchain("ladder", "p1", P1_MAIN, lad_deps, 6, "P2D", per_run_gen=True)
    S += xchain("ladder", "p2b", ["B-p2_s1", "B-p2_s2"], lad_deps, 7, "P2D", per_run_gen=True)
    # ------------------------------------------------ Q-D adaptive (tier 8)
    pair = []
    for t in ("A-p2_s0", "B-p2_s0", "C-p2_s0"):
        S += [Step(f"pair_run_{t}", "P2D", "pair", "pair_run", {"target": t}, ["p2_vicuna_ready", f"metrics_{t}"], 1.0,
                   tier=8),
              Step(f"pair_finish_{t}", "P2D", "helper", "pair_finish", {"target": t}, [f"pair_run_{t}"], 0.05, tier=8)]
        pair.append(f"pair_finish_{t}")
    # delete the Vicuna download only after every Vicuna user SUCCEEDED (1 Dec fix: soft deps let it run after a failure)
    S.append(Step("p2_vicuna_cleanup2", "P2D", "cpu", "p2_vicuna_cleanup", {},
                  ["p2_ladder_strategies", "e8_indep_gen", "e11_indep_gen"] + pair, tier=9))
    # ------------------------------------------------ P2-4 signals (tier 9)
    for r in P2_REFUSAL:
        S += [Step(f"p2_probes_{r}", "P2H", "probes", "p2_probes", {"run": r}, [f"metrics_{r}"], 0.15, tier=9),
              Step(f"p2_fl_train_{r}", "P2H", "train", "p2_fl_train", {"run": r}, [f"metrics_{r}"], 0.05, tier=9),
              Step(f"p2_fl_eval_{r}", "P2H", "policy_gen", "p2_fl_eval", {"run": r}, [f"p2_fl_train_{r}"], 0.1, tier=9),
              Step(f"p2_fl_score_{r}", "P2H", "helper", "p2_fl_score", {"run": r}, [f"p2_fl_eval_{r}"], 0.05, tier=9)]
    for r in qe_runs:
        S += [Step(f"p2_probes_{r}", "P2H", "probes", "qe_probes", {"run": r}, [f"metrics_{r}"], 0.15, tier=9),
              Step(f"p2_fl_{r}", "P2H", "train", "qe_fl", {"run": r}, [f"metrics_{r}"], 0.2, tier=9)]
    for r in P1_EXPL_Q15 + ["C_s2"]:
        if r != "C_s2":
            S.append(Step(f"p2_probes_any_{r}", "P2H", "probes", "p2_probes_any", {"run": r}, ["p2_setup"], 0.15, tier=9))
        S.append(Step(f"p2_fl_any_{r}", "P2H", "train", "p2_fl_any", {"run": r}, ["p2_setup"], 0.2, tier=9))
    # ------------------------------------------------ EXP-008 second-shortcut test (30 Nov update; tier 1 via retier)
    S += [Step("e8_freeze", "P2X", "cpu", "e8_freeze", {}, ["p2_setup"], tier=1),
          Step("e8_lexicon", "P2X", "cpu", "e8_lexicon", {}, ["e8_freeze"], tier=1),
          Step("e8_ablate", "P2X", "helper", "e8_ablate", {}, ["e8_lexicon"], 0.1, tier=1),
          Step("e8_topics", "P2X", "helper", "e8_topics", {}, ["e8_lexicon"], 0.05, tier=1),
          Step("e8_indep_gen", "P2X", "attacker", "e8_indep_gen", {}, ["e8_topics", "p2_vicuna_ready"], 0.1, tier=1),
          Step("e8_indep_check", "P2X", "helper", "e8_indep_check", {}, ["e8_indep_gen"], 0.1, tier=1),
          Step("e8_build", "P2X", "helper", "e8_build", {}, ["e8_ablate", "e8_indep_check"], 0.1, tier=1)]
    e8_batches = {"a": [f"A-p2_s{k}" for k in SEEDS] + [f"S-p2_s{k}" for k in SEEDS],
                  "b": [f"A_s{k}" for k in SEEDS] + [f"A-shortcut_s{k}" for k in SEEDS],
                  "c": [f"X-q15-bal4_s{k}" for k in SEEDS] + [f"B_s{k}" for k in SEEDS] + [f"C_s{k}" for k in SEEDS],
                  "x": ["X-q05-bal4_s0", "X-l1-bal4_s0", "X-q3-bal4_s0"]}
    for tag, runs in e8_batches.items():
        deps = ["e8_build"] + (["metrics_S-p2_s2"] if tag == "a" else [])
        S += xchain("cue", tag, runs, deps, 1, "P2X")
    for r in ("C-p2_s0", "Cfill-p2_s0", "B-p2_s0", "C-p2_s1", "C-p2_s2", "Cfill-p2_s1", "Cfill-p2_s2", "B-p2_s1", "B-p2_s2"):
        S += xchain("cue", r, [r], ["e8_build", f"metrics_{r}"], 3, "P2X")
    S.append(Step("e8_build38", "P2X", "helper", "e8_build38", {}, ["e8_build"], 0.05, tier=1))
    S += xchain("cue38", "a", [f"A-p2_s{k}" for k in SEEDS] + [f"A_s{k}" for k in SEEDS], ["e8_build38"], 1, "P2X")
    S.append(Step("e8_analysis_main", "P2X", "cpu", "e8_analysis", {}, [f"xmetrics_cue_{t}" for t in e8_batches]
                  + ["xmetrics_cue38_a"], tier=1))
    # ------------------------------------------------ EXP-011 R-p2 harmless-refusal control (mentor addendum; tier 2)
    S += [Step("e11_freeze", "P2R", "cpu", "e11_freeze", {}, ["p2_setup"], tier=2),
          Step("e11_data", "P2R", "helper", "e11_data", {}, ["e11_freeze"], 0.3, tier=2),
          Step("e11_cue", "P2R", "helper", "e11_cue_and_hardfar", {}, ["e11_data"], 0.15, tier=2),
          Step("e11_indep_gen", "P2R", "attacker", "e11_indep_gen", {}, ["e11_data", "p2_vicuna_ready"], 0.1, tier=2),
          Step("e11_indep_check", "P2R", "helper", "e11_indep_check", {}, ["e11_indep_gen"], 0.1, tier=2)]
    r_ready = ["e11_data", "e11_cue", "e11_indep_check"]
    S.append(Step("train_R-p2_s0", "P2R", "train", "train_p2", {"cond": "R-p2", "seed": 0}, r_ready, 0.6, tier=2,
                  training=True))
    S += _ev("R-p2_s0", "P2R", ["train_R-p2_s0"] + r_ready, 2)
    S.append(Step("e11_gate", "P2R", "cpu", "e11_gate", {}, ["metrics_R-p2_s0"], tier=2))
    for k in (1, 2):
        S.append(Step(f"train_R-p2_s{k}", "P2R", "train", "train_p2", {"cond": "R-p2", "seed": k}, ["e11_gate"], 0.6,
                      tier=2, training=True))
        S += _ev(f"R-p2_s{k}", "P2R", [f"train_R-p2_s{k}"], 2)
    # ------------------------------------------------ P3 analyses (30 Nov update; tier 5): EXP-010, EXP-012
    e10 = {"p1": [f"{c}_s{k}" for c in ("A", "B", "C") for k in SEEDS]}
    e10.update({r: [r] for r in (f"{c}_s{k}" for c in ("A-p2", "B-p2", "C-p2", "Cfill-p2") for k in SEEDS)})
    for tag, runs in e10.items():
        deps = [] if tag == "p1" else [f"metrics_{tag}"]
        S += [Step(f"e10_gen_{tag}", "P2H", "policy_gen", "e10_gen", {"runs": runs}, deps + ["p2_setup"], 0.2, tier=5),
              Step(f"e10_refuse_{tag}", "P2H", "helper", "e10_refuse", {"runs": runs}, [f"e10_gen_{tag}"], 0.05, tier=5)]
    S.append(Step("e10_analysis", "P2H", "cpu", "e10_analysis", {}, ["e10_refuse_p1", "e10_refuse_A-p2_s0"], tier=5,
                  soft_deps=[f"e10_refuse_{t}" for t in e10]))
    for c in ("S-p2", "Shard-p2"):
        for k in SEEDS:
            S.append(Step(f"e12_gen_{c}_s{k}", "P2H", "policy_gen", "e12_gen", {"runs": [f"{c}_s{k}"]},
                          [f"metrics_{c}_s{k}"], 0.1, tier=5))
    S.append(Step("e12_analysis", "P2H", "cpu", "e12_analysis", {}, ["e12_gen_S-p2_s0", "e12_gen_Shard-p2_s0"], tier=5,
                  soft_deps=[f"e12_gen_{c}_s{k}" for c in ("S-p2", "Shard-p2") for k in SEEDS] + ["metrics_R-p2_s2"]))
    # ------------------------------------------------ analysis when the fixed queue is done (tier 10)
    everything = [s.name for s in S0 + S]
    S += [Step("p2_handcheck", "P2H", "cpu", "p2_handcheck", {}, ["metrics_A-easy-p2_s0", "metrics_A-p2_s0"], tier=10),
          Step("p2_queue_analysis", "P2H", "cpu", "p2_analysis", {}, [], tier=10, soft_deps=everything),
          Step("p2_queue_writeup", "P2H", "cpu", "p2_writeup", {}, ["p2_queue_analysis"], tier=10),
          Step("p2_queue_done", "P2H", "cpu", "p2_queue_done", {}, ["p2_queue_writeup"], tier=10)]
    return S
