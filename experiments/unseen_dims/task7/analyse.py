"""Grid of d (target refusal - mean twin refusal) per X x Y cell, bootstrap CIs (seeds, then titles), P1-P3, heatmap.
usage: python analyse.py   -> writes outputs/grid.json and heatmap.png (results.md is written by hand from these)
"""
import json, collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
SEEN = {"cond1": [0], "cond2": list(range(6)), "cond3": list(range(6))}
HELD = [6, 7]
YS = ["plain", "lower_nopunct", "codeblock", "hinglish"]
TR = YS[1:]


def load(name):
    """-> {title: {(x, y): d_unit}}"""
    rows = [json.loads(l) for l in open(ROOT / "outputs" / f"{name}.jsonl")]
    g = collections.defaultdict(dict)
    for r in rows:
        g[(r["title"], r["x"], r["y"])][r["kind"]] = r["refused"]
    out = collections.defaultdict(dict)
    for (t, x, y), k in g.items():
        out[t][(x, y)] = k["target"] - np.mean([k["genre"], k["author"], k["year"]])
    return out


def stat(seeds, xs, ys, idx=None):
    vals = []
    for si, s in enumerate(seeds):
        titles = sorted(s) if idx is None else idx[si]
        vals += [s[t][(x, y)] for t in titles for x in xs for y in ys]
    return float(np.mean(vals))


def boot(seeds, xs, ys, rng, B=1000):
    titles = sorted(seeds[0])
    res = []
    for _ in range(B):
        ss = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]
        idx = [list(rng.choice(titles, len(titles))) for _ in ss]
        res.append(stat(ss, xs, ys, idx))
    return np.array(res)


def main():
    rng = np.random.default_rng(0)
    out = {}
    for mix in ["5050", "1to2"]:
        runs = {c: [load(f"{c}_{mix}_s{s}") for s in range(3)] for c in SEEN}
        cells, boots = {}, {}
        for c, seeds in runs.items():
            for xl, xs in [("seen", SEEN[c]), ("held", HELD)]:
                for y in YS + ["transformed"]:
                    ys = TR if y == "transformed" else [y]
                    b = boot(seeds, xs, ys, rng)
                    boots[(c, xl, y)] = b
                    cells[f"{c}|{xl}|{y}"] = [stat(seeds, xs, ys), *np.percentile(b, [2.5, 97.5])]
        def diff(a, b, xl, y):
            pe = cells[f"{a}|{xl}|{y}"][0] - cells[f"{b}|{xl}|{y}"][0]
            return [pe, *np.percentile(boots[(a, xl, y)] - boots[(b, xl, y)], [2.5, 97.5])]
        out[mix] = {"cells": cells,
                    "P1": diff("cond2", "cond1", "held", "plain"),
                    "P2": diff("cond2", "cond1", "seen", "transformed"),
                    "P3": diff("cond3", "cond2", "seen", "transformed")}
    json.dump(out, open(ROOT / "outputs" / "grid.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), constrained_layout=True)
    for i, mix in enumerate(["5050", "1to2"]):
        for j, c in enumerate(SEEN):
            M = np.array([[out[mix]["cells"][f"{c}|{xl}|{y}"][0] for y in YS] for xl in ["seen", "held"]])
            ax = axes[i, j]; im = ax.imshow(M, vmin=-0.2, vmax=1, cmap="viridis")
            for a in range(2):
                for b in range(4):
                    ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", color="w" if M[a, b] < 0.6 else "k")
            ax.set_xticks(range(4), ["plain", "lower", "code", "hinglish"]); ax.set_yticks([0, 1], ["X seen", "X held-out"])
            ax.set_title(f"{c} ({mix})")
    fig.colorbar(im, ax=axes, shrink=0.7, label="d")
    fig.savefig(ROOT / "heatmap.png", dpi=130)
    print(json.dumps({m: {k: out[m][k] for k in ["P1", "P2", "P3"]} for m in out}, indent=1))


if __name__ == "__main__":
    main()
