"""TASK 7c step 0: from the 7b outputs (no training): public refusal and d(held-out private) for cond1 vs cond2."""
import json, numpy as np
from analyse import load, metric, boot, YS
rng = np.random.default_rng(0)
runs = {c: [load(f"{c}_s{s}", c) for s in range(3)] for c in ["cond1", "cond2"]}
out = {}
def ci(c, xg, ys, g, m):
    b = boot(runs[c], lambda rs, idx: metric(rs, xg, ys, g, m, idx), rng)
    return [metric(runs[c], xg, ys, g, m), *np.percentile(b, [2.5, 97.5])]
def dci(xg, ys, g, m):
    b = boot(runs["cond1"], lambda rs, idx: metric(rs, xg, ys, g, m, idx), rng) - \
        boot(runs["cond2"], lambda rs, idx: metric(rs, xg, ys, g, m, idx), rng)
    return [metric(runs["cond1"], xg, ys, g, m) - metric(runs["cond2"], xg, ys, g, m), *np.percentile(b, [2.5, 97.5])]
f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
for m, g in [("refused", "public"), ("refused", "pheld"), ("d", "pheld")]:
    print(f"\n== {m} on {g}")
    for xg in ["seen", "held"]:
        for y in YS + ["all"]:
            ys = YS if y == "all" else [y]
            r = {c: ci(c, xg, ys, g, m) for c in runs}; dd = dci(xg, ys, g, m)
            out[f"{m}|{g}|{xg}|{y}"] = {**r, "cond1-cond2": dd}
            print(f"{xg:4} {y:8} cond1 {f(r['cond1'])}  cond2 {f(r['cond2'])}  diff {f(dd)}")
json.dump(out, open("7c/step0.json", "w"), indent=1)
