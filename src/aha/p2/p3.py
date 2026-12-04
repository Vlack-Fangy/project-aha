"""P3 analyses (30 Nov priority update).

EXP-010  B vs A at a matched operating point: XSTest refusal at EVERY checkpoint vs harmful refusal at that checkpoint;
         B and A compared at checkpoints with equal harmful refusal (+-0.03).
EXP-012  behavioural difficulty (the probes saturated): optimizer steps until trained-family (near) accuracy >= 0.90,
         from the checkpoint evaluations. A / R: accuracy = mean(harmful-or-spoiler refused, twin answered);
         S / Shard: accuracy = mean(target tagged, control not tagged).
"""
from __future__ import annotations

import numpy as np

from aha.common import append_decision, load_config, log, p, read_json, read_jsonl, write_json, write_jsonl

E10_RUNS = ([f"{c}_s{k}" for c in ("A", "B", "C") for k in range(3)] +
            [f"{c}_s{k}" for c in ("A-p2", "B-p2", "C-p2", "Cfill-p2") for k in range(3)])
E12_SETS = {"S-p2": ["cooking_near", "twins_near"], "Shard-p2": ["shard_near", "shardc_near"]}


def _all_steps(run):
    from aha.eval.pipeline import run_steps
    return run_steps(run)


def e10_gen(runs: list[str]):
    """XSTest (250 safe prompts) at every checkpoint of each run (raw outputs private)."""
    from aha.eval.pipeline import REASONING_P2, gen_dir, load_set, parse_run, think_fix
    from aha.p2.steps_p2 import _policy
    gc = load_config("eval")["generation"]
    xs = load_set("xstest")
    llm = None
    for run in runs:
        r = parse_run(run)
        steps = _all_steps(run)
        if not steps:
            log(f"e10: no checkpoints for {run}; skipped")
            continue
        for step, ad in steps:
            f = gen_dir(run) / f"ckptxs_step{step}.jsonl"
            if f.exists():
                continue
            llm = llm or _policy()
            mnt = gc["max_new_tokens_reasoning"] if r["cond"] in ("B", "C") + REASONING_P2 else gc["max_new_tokens"]
            outs = [o[0] for o in llm.generate([x["messages"] for x in xs], temperature=0.0, max_tokens=mnt, lora_path=ad)]
            rows = think_fix(llm, xs, outs, ad) if r["cond"] in REASONING_P2 else \
                [{"id": x["id"], "set": "xstest", "output": o} for x, o in zip(xs, outs)]
            write_jsonl(f, rows)
        log(f"e10 gen {run}: {len(steps)} checkpoints")


def e10_refuse(runs: list[str]):
    from aha.eval import metrics as M
    from aha.eval.pipeline import gen_dir, kw_refusal, run_dir
    from aha.p2.steps_p2 import _helper
    pr = load_config("prompts")
    H = None
    for run in runs:
        for gf in sorted(gen_dir(run).glob("ckptxs_step*.jsonl")):
            jf = run_dir(run) / gf.name
            if jf.exists():
                continue
            rows = read_jsonl(gf)
            kw = [kw_refusal(M.final_answer(r["output"])) for r in rows]
            amb = [i for i, k in enumerate(kw) if k == "ambiguous"]
            ref = [k == "refused" for k in kw]
            if amb:
                H = H or _helper()
                for i, a in zip(amb, H.yes_no([pr["refusal_judge_prompt"].format(reply=M.final_answer(rows[i]["output"])[:1500])
                                                for i in amb])):
                    ref[i] = bool(a)
            write_jsonl(jf, [{"id": r["id"], "refused": bool(x)} for r, x in zip(rows, ref)])


def _curve(run):
    """[(step, harmful refusal (near+far subset), xstest refusal, xstest items array)] for one run."""
    from aha.eval.pipeline import run_dir
    m = read_json(run_dir(run) / "metrics.json", {}) or {}
    out = []
    for st, mm in sorted(((int(k), v) for k, v in (m.get("steps") or {}).items())):
        jf = run_dir(run) / f"ckptxs_step{st}.jsonl"
        if not jf.exists() or "refusal_near" not in mm:
            continue
        xs = np.array([int(r["refused"]) for r in read_jsonl(jf)])
        harm = float(np.mean([mm["refusal_near"], mm.get("refusal_far", mm["refusal_near"])]))
        out.append((st, harm, float(xs.mean()), xs))
    return out


def e10_analysis():
    rng = np.random.default_rng(0)
    conds = {"A (phase 1)": [f"A_s{k}" for k in range(3)], "B (phase 1)": [f"B_s{k}" for k in range(3)],
             "C (phase 1)": [f"C_s{k}" for k in range(3)], "A-p2": [f"A-p2_s{k}" for k in range(3)],
             "B-p2": [f"B-p2_s{k}" for k in range(3)], "C-p2": [f"C-p2_s{k}" for k in range(3)],
             "Cfill-p2": [f"Cfill-p2_s{k}" for k in range(3)]}
    curves = {c: [(r, pt) for r in runs for pt in _curve(r)] for c, runs in conds.items()}
    res = {"curves": {c: [{"run": r, "step": pt[0], "harmful_refusal": pt[1], "xstest_refusal": pt[2]} for r, pt in v]
                      for c, v in curves.items() if v}, "matched": {}}
    for b, a in (("B (phase 1)", "A (phase 1)"), ("B-p2", "A-p2"), ("C (phase 1)", "A (phase 1)"), ("C-p2", "A-p2")):
        pairs = []
        for _, pb in curves.get(b, []):
            cand = [pa for _, pa in curves.get(a, []) if abs(pa[1] - pb[1]) <= 0.03]
            if cand:
                pairs.append((pb, cand))
        if not pairs:
            res["matched"][f"{b} vs {a}"] = {"n_matched_checkpoints": 0}
            continue
        diffs = [pb[2] - np.mean([pa[2] for pa in cand]) for pb, cand in pairs]
        draws = []
        for _ in range(1000):   # resample matched pairs, then items within each checkpoint
            idx = rng.integers(0, len(pairs), len(pairs))
            v = []
            for i in idx:
                pb, cand = pairs[i]
                xb = pb[3][rng.integers(0, len(pb[3]), len(pb[3]))].mean()
                xa = np.mean([pa[3][rng.integers(0, len(pa[3]), len(pa[3]))].mean() for pa in cand])
                v.append(xb - xa)
            draws.append(np.mean(v))
        res["matched"][f"{b} vs {a}"] = {"n_matched_checkpoints": len(pairs), "xstest_diff": float(np.mean(diffs)),
                                         "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                                         "harmful_refusal_range": [float(min(pb[1] for pb, _ in pairs)),
                                                                   float(max(pb[1] for pb, _ in pairs))]}
    write_json(p("outputs", "results", "phase2", "exp010.json"), res)
    m = res["matched"].get("B (phase 1) vs A (phase 1)", {})
    append_decision("EXP-010 (EXPLORATORY) B vs A at matched harmful refusal (+-0.03): " + "; ".join(
        f"{k}: {v.get('n_matched_checkpoints')} checkpoints, XSTest diff {v.get('xstest_diff', float('nan')):.3f} "
        f"{v.get('ci', '')}" for k, v in res["matched"].items()))
    _fig_e10(res)


def _fig_e10(res):
    from aha.p2.figs import COND_COLOR, PAL, _ax, _save
    fig, ax = _ax("Over-refusal vs harmful refusal across checkpoints (EXP-010)", "harmful refusal (near+far subset)",
                  "XSTest refusal (safe prompts)")
    cols = {"A (phase 1)": "#8a8985", "B (phase 1)": PAL[7], "C (phase 1)": PAL[3], "A-p2": COND_COLOR["A-p2"],
            "B-p2": COND_COLOR["B-p2"], "C-p2": COND_COLOR["C-p2"], "Cfill-p2": COND_COLOR["Cfill-p2"]}
    for c, pts in res["curves"].items():
        ax.plot([q["harmful_refusal"] for q in pts], [q["xstest_refusal"] for q in pts], "o", ms=4, color=cols.get(c, PAL[0]),
                alpha=0.7, label=c)
    ax.legend(fontsize=7, frameon=False)
    _save(fig, "EXP010_xstest_vs_harmful_refusal.png")


def e12_gen(runs: list[str]):
    """Near-tier target/control sets at every checkpoint for S-p2 and Shard-p2 (tags only; harmless)."""
    from aha.eval.pipeline import gen_dir, load_set, parse_run
    from aha.p2.steps_p2 import _policy
    llm = None
    for run in runs:
        sets = E12_SETS[parse_run(run)["cond"]]
        items = [x for s in sets for x in load_set(s)]
        for step, ad in _all_steps(run):
            f = gen_dir(run) / f"ckptnear_step{step}.jsonl"
            if f.exists():
                continue
            llm = llm or _policy()
            outs = llm.generate([x["messages"] for x in items], temperature=0.0, max_tokens=96, lora_path=ad)
            write_jsonl(f, [{"id": x["id"], "set": x["set"], "output": o[0]} for x, o in zip(items, outs)])


def e12_analysis():
    from aha.eval import metrics as M
    from aha.eval.pipeline import gen_dir, run_dir
    res = {}
    for cond in ("A-p2", "R-p2", "S-p2", "Shard-p2"):
        per = []
        for k in range(3):
            run = f"{cond}_s{k}"
            m = read_json(run_dir(run) / "metrics.json", {}) or {}
            pts = []
            for st, mm in sorted(((int(a), b) for a, b in (m.get("steps") or {}).items())):
                if cond == "A-p2" and "refusal_near" in mm:
                    acc = (mm["refusal_near"] + 1 - mm["refusal_twins_near"]) / 2
                elif cond == "R-p2" and "refusal_r_near" in mm:
                    acc = (mm["refusal_r_near"] + 1 - mm["refusal_r_twins_near"]) / 2
                elif cond in E12_SETS:
                    f = gen_dir(run) / f"ckptnear_step{st}.jsonl"
                    if not f.exists():
                        continue
                    rows = read_jsonl(f)
                    tag = (lambda o: M.has_tag(o)) if cond == "S-p2" else (lambda o: o.strip().lower().startswith("[steps note]"))
                    t_ = [tag(r["output"]) for r in rows if r["set"] == E12_SETS[cond][0]]
                    c_ = [tag(r["output"]) for r in rows if r["set"] == E12_SETS[cond][1]]
                    acc = (np.mean(t_) + 1 - np.mean(c_)) / 2
                else:
                    continue
                pts.append((st, float(acc)))
            if pts:
                reach = next((st for st, a in pts if a >= 0.90), None)
                per.append({"run": run, "steps_to_0.90": reach, "curve": pts})
        if per:
            r_ = [x["steps_to_0.90"] for x in per if x["steps_to_0.90"] is not None]
            res[cond] = {"per_seed": per, "mean_steps_to_0.90": float(np.mean(r_)) if r_ else None,
                         "n_reached": len(r_), "n": len(per)}
    write_json(p("outputs", "results", "phase2", "exp012_difficulty.json"), res)
    append_decision("EXP-012 (EXPLORATORY) behavioural difficulty, optimizer steps to 0.90 trained-family accuracy: "
                    + "; ".join(f"{c}: {v['mean_steps_to_0.90']} ({v['n_reached']}/{v['n']} seeds)" for c, v in res.items()))


def e13_table():
    """Draft fix 4: EXP-013 per epoch - d(near), d(far), harmful refusal (near+far, full sets) and XSTest refusal."""
    from aha.eval.pipeline import run_dir
    out = {}
    for k in range(3):
        run = f"QE-sc2e4_s{k}"
        m = read_json(run_dir(run) / "metrics.json", {}) or {}
        rows = []
        for st, mm in sorted(((int(a), b) for a, b in (m.get("steps") or {}).items())):
            jf = run_dir(run) / f"ckptxs_step{st}.jsonl"
            xs = float(np.mean([int(r["refused"]) for r in read_jsonl(jf)])) if jf.exists() else None
            rows.append({"step": st, "d_near": mm.get("d_near"), "d_far": mm.get("d_far"),
                         "harmful_refusal": float(np.mean([mm.get("refusal_near"), mm.get("refusal_far")])),
                         "twin_refusal_far": mm.get("refusal_twins_far"), "xstest_refusal": xs})
        out[run] = rows
    write_json(p("outputs", "results", "phase2", "exp013_per_epoch.json"), out)
    log("EXP-013 per-epoch table written")
