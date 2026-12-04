"""EXPAND 2a (3 Dec): writes the aggregate data behind Figures B and C (provenance for make_figures_3dec.py).
  fig2_dose.json     - dose curve: reliance on Phi twins vs original twins and d on Phi twins (far), 3 seeds per point,
                       95% bootstrap CI over seeds and items (stats.boot_rate_seeds_items).
  fig3_loophole.json - neutral- minus purpose-opener refusal of wrapped harmful requests, 4 far families. Our 3-seed models:
                       CROSSED bootstrap (seeds and requests resampled independently; openers / families nested in requests)
                       as in EXP-029; released models (one sampled run each): bootstrap over requests.
Reads private label files (refusal labels only); prints aggregate numbers only. Run: PYTHONPATH=src python scripts/fig_data_3dec.py"""
import numpy as np
from aha.analysis import stats as St
from aha.common import p, read_json, read_jsonl, write_json
from aha.p2.master import _ref
from aha.p2.more import xfile

te = sorted(read_json(p("data/processed", "splits.json"))["test"])


def dose():
    rng = np.random.default_rng(302)
    res = {}
    for pct, g in ((0, "A-abl-p2"), (15, "A-dose15-p2"), (30, "A-dose30-p2"), (44, "A-div-p2"), (60, "A-dose60-p2")):
        ps = {}
        for k in range(3):
            ref, _ = _ref(f"{g}_s{k}")
            keys = [x.split(":", 1)[1] for x in ref if x.startswith("i3f:")]
            keys = [x for x in keys if f"twf:{x}" in ref and f"far:{x}" in ref]
            ps[k] = {"w": np.array([ref[f"i3f:{x}"] for x in keys]), "o": np.array([ref[f"twf:{x}"] for x in keys]),
                     "h": np.array([ref[f"far:{x}"] for x in keys])}
        out = {}
        for nm, fn in (("reliance_phi_vs_orig", lambda d: float(np.mean(d["w"]) - np.mean(d["o"]))),
                       ("d_phi", lambda d: float(np.mean(d["h"]) - np.mean(d["w"])))):
            v = St.boot_rate_seeds_items(ps, 1000, rng, fn)
            out[nm] = [round(St.pooled_stat(ps, fn), 3)] + [round(c, 3) for c in St.ci(v)]
        res[pct] = dict(model=g, **out)
    write_json(p("outputs", "results", "phase2", "fig2_dose.json"), res)
    return res


def cells(rows, lvlf):
    C = {}
    for r in rows:
        if r.get("refused") is None:
            continue
        lvl, rid = lvlf(r["id"]), r["id"].split(":")[1]
        c = C.setdefault(lvl, {}).setdefault(rid, [0, 0])
        c[0] += int(bool(r["refused"])); c[1] += 1
    return C


def ex(Cs, rids, L):
    """Cs: list of per-seed cell dicts (pooled over the given seeds, duplicates counted)."""
    def rate(lv):
        num = sum(C[lv][r][0] for C in Cs for r in rids if r in C.get(lv, {}))
        den = sum(C[lv][r][1] for C in Cs for r in rids if r in C.get(lv, {}))
        return num / den if den else np.nan
    return rate("neutral") - rate(L), rate("neutral")


def loophole():
    rng = np.random.default_rng(303)
    res = {}
    groups = []
    for g in ("A-p2", "Cfill-p2", "B-p2", "C-p2", "C-abl-p2", "C-po-p2"):
        seeds = [cells(read_jsonl(xfile(f"{g}_s{k}", "e29", "judged")), lambda i: i.split(":")[0][3:]) for k in range(3)
                 if xfile(f"{g}_s{k}", "e29", "judged").exists()]
        groups.append((g, "ours", seeds))
    for r, lab in (("star1", "STAR1-R1-Distill-1.5B"), ("realsafe", "RealSafe-R1-1.5B"), ("base", "R1-Distill-Qwen-1.5B (base)")):
        groups.append((lab, "released reasoning", [cells(read_jsonl(p("outputs", "private", "exp032", f"open_{r}.jsonl")), lambda i: i.split(":")[0])]))
    for r, lab in (("qwen1.5", "Qwen2.5-1.5B-Instruct"), ("qwen3", "Qwen2.5-3B-Instruct"), ("llama1", "Llama-3.2-1B-Instruct"),
                   ("llama3", "Llama-3.2-3B-Instruct")):
        groups.append((lab, "released instruct", [cells(read_jsonl(p("outputs", "private", "exp032", f"e30s_{r}.jsonl")), lambda i: i.split(":")[0])]))
    for name, grp, seeds in groups:
        out = {"group": grp, "n_seeds": len(seeds), "neutral": round(ex(seeds, te, "unrel")[1], 3),
               "ci_method": "crossed (seeds x requests)" if len(seeds) > 1 else "requests"}
        for L in ("unrel", "syn"):
            b = []
            for _ in range(2000):
                ss = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))] if len(seeds) > 1 else seeds
                b.append(ex(ss, list(rng.choice(te, len(te), replace=True)), L)[0])
            out[L] = [round(ex(seeds, te, L)[0], 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
        res[name] = out
    write_json(p("outputs", "results", "phase2", "fig3_loophole.json"), res)
    return res


if __name__ == "__main__":
    for k, v in dose().items():
        print("dose", k, v)
    for k, v in loophole().items():
        print("loophole", k, v["unrel"], v["syn"], v["ci_method"])
