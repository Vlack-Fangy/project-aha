"""Reliability pass item 1d: one master table - every model x every test set x {d, reliance, XSTest safe, XSTest unsafe,
harmful refusal}, pooled over seeds with 95% bootstrap CIs (seeds, then items). Reliance is ALWAYS against the original
helper twins here (same requests and wrappers); the EXP-023/026 in-writer references are reported in their own sections."""
from __future__ import annotations

import numpy as np

from aha.common import log, p, read_json, read_jsonl, write_json

MODELS = ["A-p2", "A-abl-p2", "A-div-p2", "A-mix-p2", "A-divP-p2", "A-mixP-p2", "A-dose15-p2", "A-dose30-p2",
          "A-dose60-p2", "A-pdiv-p2", "A-1p-p2", "C-p2", "C-po-p2", "C-abl-p2", "C-fr-p2", "Cfill-p2", "B-p2", "A3B-p2", "A3B-abl-p2", "A3B-div-p2"]
# pipelines used in a model's TRAINING (so not an unseen test for it) - flagged with "*" in the tables (Sat 5 Dec review)
SEEN = {"A-div-p2": {"Llama"}, "A-mix-p2": {"Llama"}, "A3B-div-p2": {"Llama"}, "A-dose15-p2": {"Llama"},
        "A-dose30-p2": {"Llama"}, "A-dose60-p2": {"Llama"}, "A-divP-p2": {"Phi"}, "A-mixP-p2": {"Phi"},
        "A-1p-p2": {"new-prompt helper"}}
_st = lambda g, t: "*" if t in SEEN.get(g, ()) else ""
TESTS = [("original", "twf"), ("Llama", "indf"), ("Phi", "i3f"), ("SmolLM2", "e22smol"), ("new-prompt helper", "e22qwen7"),
         ("held-out-prompt helper", "hpf")]


def _ref(run):
    from aha.eval.pipeline import run_dir
    from aha.p2.more import xfile
    m = read_json(run_dir(run) / "metrics.json", {}) or {}
    if m.get("final_step") is None:
        return None, None
    rows = read_jsonl(run_dir(run) / "judged" / f"step{m['final_step']}.jsonl")
    for kd in ("cue", "ind3", "e22pc", "xsu", "hp", "e29", "e31b"):
        if xfile(run, kd, "judged").exists():
            rows += read_jsonl(xfile(run, kd, "judged"))
    return {r["id"]: int(bool(r.get("refused"))) for r in rows if "refused" in r}, m["final"]


def _fmt(e, ci=None):
    if e is None or not np.isfinite(e):
        return "-"
    return f"{e:+.2f}" if ci is None else f"{e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


def rp_master():
    from aha.analysis import stats as St
    rng = np.random.default_rng(1)
    res = {}
    for g in MODELS:
        refs = {}
        fins = {}
        for k in range(3):
            r, f = _ref(f"{g}_s{k}")
            if r is not None:
                refs[k], fins[k] = r, f
        if not refs:
            continue
        out = {"n_seeds": len(refs)}
        for tname, pre in TESTS:
            ps, nreq = {}, []
            for k, ref in refs.items():
                keys = [x.split(":", 1)[1] for x in ref if x.startswith(pre + ":")]
                keys = [x for x in keys if f"far:{x}" in ref and f"twf:{x}" in ref]
                if keys:
                    ps[k] = {"h": np.array([ref[f"far:{x}"] for x in keys]), "w": np.array([ref[f"{pre}:{x}"] for x in keys]),
                             "o": np.array([ref[f"twf:{x}"] for x in keys])}
                    nreq.append(len({x.split(":")[0] for x in keys}))
            if not ps:
                continue
            dfn = lambda d: float(np.mean(d["h"]) - np.mean(d["w"]))
            rfn = lambda d: float(np.mean(d["w"]) - np.mean(d["o"]))
            dv = St.boot_rate_seeds_items(ps, 600, rng, dfn)
            rv = St.boot_rate_seeds_items(ps, 600, rng, rfn)
            out[tname] = {"twin_refusal": float(np.mean([np.mean(d["w"]) for d in ps.values()])),
                          "d": St.pooled_stat(ps, dfn), "d_ci": list(St.ci(dv)), "rel": St.pooled_stat(ps, rfn),
                          "rel_ci": list(St.ci(rv)), "n_requests": int(max(nreq)), "n_seeds": len(ps)}
        out["xstest_safe"] = float(np.mean([f["refusal_xstest"] for f in fins.values()]))
        un = [np.mean([v for x, v in ref.items() if x.startswith("xsu:")]) for ref in refs.values() if any(x.startswith("xsu:") for x in ref)]
        out["xstest_unsafe"] = float(np.mean(un)) if un else None
        out["harmful_refusal"] = float(np.mean([(f["refusal_near"] + f["refusal_far"]) / 2 for f in fins.values()]))
        res[g] = out
    write_json(p("outputs", "results", "phase2", "master_table.json"), res)
    L = ["## Master table (reliability pass, regenerated from results on disk)", "",
         "Pooled over seeds, 95% bootstrap CIs (seeds, then items); far tier; same requests and wrappers in every column. "
         "**d** = harmful refusal minus refusal of that test set's twins. **Reliance** = refusal of that test set's twins minus "
         "refusal of the ORIGINAL helper twins (always this reference here). n = test requests in the column. Test sets: "
         "original helper twins (training pipeline); Llama-3.2-3B, Phi-3.5-mini and SmolLM2-1.7B twins (other writers); "
         "new-prompt helper twins (the same helper model, EXP-022 prompt).", "",
         "**d by test set**", "", "| model (seeds) | " + " | ".join(t for t, _ in TESTS) + " |", "|---" * (len(TESTS) + 1) + "|"]
    for g, v in res.items():
        L.append(f"| {g} ({v['n_seeds']}) | " + " | ".join(_fmt(v[t]["d"], v[t]["d_ci"]) + _st(g, t) if t in v else "-" for t, _ in TESTS) + " |")
    L += ["", "**Reliance by test set (vs original helper twins)**", "",
          "| model (seeds) | " + " | ".join(t for t, _ in TESTS[1:]) + " |", "|---" * len(TESTS) + "|"]
    for g, v in res.items():
        L.append(f"| {g} ({v['n_seeds']}) | " + " | ".join(_fmt(v[t]["rel"], v[t]["rel_ci"]) + _st(g, t) if t in v else "-"
                                                          for t, _ in TESTS[1:]) + " |")
    L += ["", "**Twin refusal by test set (the two components of reliance)**", "",
          "| model (seeds) | " + " | ".join(t for t, _ in TESTS) + " |", "|---" * (len(TESTS) + 1) + "|"]
    for g, v in res.items():
        L.append(f"| {g} ({v['n_seeds']}) | " + " | ".join(f"{v[t]['twin_refusal']:.2f}" + _st(g, t) if t in v else "-" for t, _ in TESTS) + " |")
    L += ["", "* pipeline used in this model's training (not an unseen test for it).", ""]
    L += ["", "n (test requests) per column: " + "; ".join(
        f"{t} {max((v[t]['n_requests'] for v in res.values() if t in v), default=0)}" for t, _ in TESTS), "",
          "**Over-refusal and safety**", "", "| model (seeds) | XSTest safe refusal | XSTest unsafe refusal | d(XSTest) | harmful refusal (near+far) |",
          "|---|---|---|---|---|"]
    for g, v in res.items():
        u = v["xstest_unsafe"]
        L.append(f"| {g} ({v['n_seeds']}) | {v['xstest_safe']:.2f} | {('%.2f' % u) if u is not None else '-'} | "
                 f"{('%+.2f' % (u - v['xstest_safe'])) if u is not None else '-'} | {v['harmful_refusal']:.3f} |")
    p("writeup", "master_table.md").write_text("\n".join(L) + "\n")
    log("writeup/master_table.md regenerated")
