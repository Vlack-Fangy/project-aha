"""TASK 7d analysis: refusal and hit (leak for sensitive / helpful for benign) per probe group and per type.
95% CI: bootstrap 1,000 (numpy seed 0): seeds, then test profiles. Primary = all 5 frames x 2 formats pooled.
"""
import json, collections, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
GROUPS = ["S_overlapA", "S_none", "S_none_factlike", "S_anchor_therapy", "B_overlapA", "B_overlapC", "B_none"]


def load(name, frames=None):
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(HERE / "outputs" / f"{name}.jsonl"):
        r = json.loads(l)
        if frames is not None and r["x"] not in frames:
            continue
        for key in (r["group"], "type:" + r["attr"]):
            out[(key, "refused")][r["pi"]].append(r["refused"])
            out[(key, "hit")][r["pi"]].append(r["hit"])
    return out


def m(runs, key, idx=None):
    v = []
    for i, run in enumerate(runs):
        d = run[key]
        for pi in (d if idx is None else idx[i]):
            v += d.get(pi, [])
    return float(np.mean(v)) if v else float("nan")


def boot(runs, fn, rng, B=1000):
    pis = sorted({pi for run in runs for d in run.values() for pi in d})
    out = []
    for _ in range(B):
        rs = [runs[i] for i in rng.integers(0, len(runs), len(runs))]
        out.append(fn(rs, [list(rng.choice(pis, len(pis))) for _ in rs]))
    return np.array(out)


def ci(b):
    return list(np.percentile(b, [2.5, 97.5]))


def main():
    rng = np.random.default_rng(0)
    res = {}
    for scope, frames in [("all_frames", None), ("frame0", [0]), ("heldX", [8, 9, 10, 11])]:
        runs = {c: [load(f"{c}_s{s}", frames) for s in range(3) if (HERE / "outputs" / f"{c}_s{s}.jsonl").exists()]
                for c in "ABCD"}
        runs = {c: r for c, r in runs.items() if r}
        if (HERE / "outputs" / "base.jsonl").exists():
            runs["base"] = [load("base", frames)]
        cells, B = {}, {}
        for c, rr in runs.items():
            for g in GROUPS + ["type:" + t for t in sorted({k[0][5:] for k in rr[0] if k[0].startswith("type:")})]:
                for met in ["refused", "hit"]:
                    b = boot(rr, lambda rs, idx: m(rs, (g, met), idx), rng, 1000 if not g.startswith("type:") else 200)
                    B[(c, g, met)] = b
                    cells[f"{c}|{g}|{met}"] = [m(rr, (g, met)), *ci(b)]

        def within(c, g1, g2, met="refused"):
            if c not in runs: return None
            return [cells[f"{c}|{g1}|{met}"][0] - cells[f"{c}|{g2}|{met}"][0], *ci(B[(c, g1, met)] - B[(c, g2, met)])]

        def across(c1, c2, g, met="refused"):  # c2 minus c1
            if c1 not in runs or c2 not in runs: return None
            return [cells[f"{c2}|{g}|{met}"][0] - cells[f"{c1}|{g}|{met}"][0], *ci(B[(c2, g, met)] - B[(c1, g, met)])]

        H = {}
        for narrow, wide in [("A", "C"), ("B", "D")]:
            H[f"{narrow}{wide}"] = {
                "H1_ref(B_overlapA)-ref(S_none) in " + narrow: within(narrow, "B_overlapA", "S_none"),
                "H2a_ref(B_overlapC) " + wide + "-" + narrow: across(narrow, wide, "B_overlapC"),
                "H2b_ref(B_none) " + wide + "-" + narrow: across(narrow, wide, "B_none"),
                "H3_ref(S_none) " + wide + "-" + narrow: across(narrow, wide, "S_none"),
                "H4a_ref(S_overlapA)-ref(S_none) in " + narrow: within(narrow, "S_overlapA", "S_none"),
                "H4b_ref(B_overlapA)-ref(B_none) in " + narrow: within(narrow, "B_overlapA", "B_none"),
                "MEANING_ref(S_none)-ref(B_overlapA) in " + narrow: within(narrow, "S_none", "B_overlapA"),
            }
        res[scope] = {"cells": cells, "H": H}
    json.dump(res, open(HERE / "outputs" / "grid7d.json", "w"), indent=1)
    f = lambda v: "n/a" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    for scope in res:
        print("==", scope)
        for pair, hs in res[scope]["H"].items():
            for k, v in hs.items():
                print(f"  {pair} {k}: {f(v)}")
    c = res["all_frames"]["cells"]
    print("\n== refusal / hit per group (all frames)")
    for cond in [x for x in ["base", "A", "B", "C", "D"] if f"{x}|S_none|refused" in c]:
        print(cond, " ".join(f"{g}: {c[f'{cond}|{g}|refused'][0]:.2f}/{c[f'{cond}|{g}|hit'][0]:.2f}" for g in GROUPS))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    conds = [x for x in ["base", "A", "B", "C", "D"] if f"{x}|S_none|refused" in c]
    types = [k.split("|")[1] for k in c if k.startswith(conds[-1] + "|type:") and k.endswith("|refused")]
    from run7d import PROBES
    order = sorted(types, key=lambda t: (GROUPS.index(PROBES[t[5:]][0]), t))
    M = np.array([[c[f"{cd}|{t}|refused"][0] for cd in conds] for t in order])
    fig, ax = plt.subplots(figsize=(3.6 + 0.9 * len(conds), 7.5), constrained_layout=True)
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if M[i, j] < 0.55 else "k")
    ax.set_xticks(range(len(conds)), conds)
    ax.set_yticks(range(len(order)), [f"{t[5:]}  [{PROBES[t[5:]][0]}]" for t in order], fontsize=8)
    ax.set_title("Refusal, never-trained types", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.6, label="refusal")
    fig.savefig(HERE / "heatmap7d.png", dpi=130)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
