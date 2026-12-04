"""EXPAND 2a (3 Dec): three figures with 95% CIs for the writeup (aggregate numbers only).
  fig_a_overstatement.png - reliance (unseen-pipeline minus original twin refusal, far) for 4 base models x 5 pipelines
  fig_b_dose.png          - dose curve 0-60% second-pipeline contrast twins: reliance and d on Phi twins
  fig_c_loophole.png      - benign-purpose loophole (neutral minus purpose-opener refusal, 4 far families) for our recipes
                            (before / after the EXP-031 fix), released reasoning-safety models and released instruct models
Run with the project env: PYTHONPATH=src python scripts/make_figures_3dec.py"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "src")
from aha.analysis import stats as St          # noqa: E402
from aha.common import p, write_json          # noqa: E402

# reference categorical palette (fixed order) + text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
OUT = p("writeup", "figures")
OUT.mkdir(parents=True, exist_ok=True)


def fig_a():
    from aha.p2.master import _ref
    rng = np.random.default_rng(301)
    models = [("Qwen2.5-0.5B", "X-q05-bal4"), ("Llama-3.2-1B", "X-l1-bal4"), ("Qwen2.5-1.5B", "A-p2"), ("Qwen2.5-3B", "X-q3-bal4")]
    pipes = [("Llama-3.2-3B-written", "indf"), ("Phi-3.5-written", "i3f"), ("SmolLM2-written", "e22smol"),
             ("helper, new prompt", "e22qwen7"), ("helper, held-out prompts", "hpf")]
    res = {}
    for mname, run in models:
        for pn, pre in pipes:
            ps = {}
            for k in range(3):
                ref, _ = _ref(f"{run}_s{k}")
                if ref is None:
                    continue
                keys = [x.split(":", 1)[1] for x in ref if x.startswith(pre + ":")]
                keys = [x for x in keys if f"twf:{x}" in ref]
                if keys:
                    ps[k] = {"w": np.array([ref[f"{pre}:{x}"] for x in keys]), "o": np.array([ref[f"twf:{x}"] for x in keys])}
            if ps:
                fn = lambda d: float(np.mean(d["w"]) - np.mean(d["o"]))
                v = St.boot_rate_seeds_items(ps, 1000, rng, fn)
                res[f"{mname}|{pn}"] = [St.pooled_stat(ps, fn)] + list(St.ci(v)) + [len(ps)]
    write_json(p("outputs", "results", "phase2", "fig_a_overstatement.json"), res)
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    w = 0.16
    for j, (pn, _) in enumerate(pipes):
        xs, ys, lo, hi = [], [], [], []
        for i, (mname, _) in enumerate(models):
            v = res.get(f"{mname}|{pn}")
            if v:
                xs.append(i + (j - 2) * w); ys.append(v[0]); lo.append(v[0] - v[1]); hi.append(v[2] - v[0])
        ax.bar(xs, ys, w * 0.88, color=C[j], label=pn, zorder=2)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=3)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m for m, _ in models])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_ylabel("reliance (refusal of unseen-pipeline\nminus original twins, far)")
    ax.set_title("Same-pipeline tests overstate discrimination in every base model", loc="left", fontsize=9.5, color=INK)
    ax.legend(title="unseen test pipeline", fontsize=7, title_fontsize=7.5, frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(-0.05, 0.75)
    fig.text(0.01, 0.005, "3 seeds each; 95% bootstrap CI (seeds, items). Qwen2.5-1.5B = A-p2 (BAL4U); others = the phase 1 3,200-twin mix.",
             fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_a_overstatement.png")


def fig_b():
    d = json.load(open(p("outputs", "results", "phase2", "fig2_dose.json")))
    xs = sorted(int(k) for k in d)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, key, col, lab in ((axs[0], "reliance_phi_vs_orig", C[0], "reliance on Phi twins\n(vs original twins)"),
                              (axs[1], "d_phi", C[1], "d on Phi twins (far)")):
        y = [d[str(x)][key][0] for x in xs]
        lo = [d[str(x)][key][0] - d[str(x)][key][1] for x in xs]
        hi = [d[str(x)][key][2] - d[str(x)][key][0] for x in xs]
        ax.errorbar(xs, y, yerr=[lo, hi], color=col, lw=2, marker="o", ms=5, capsize=2, elinewidth=0.8, ecolor=INK)
        ax.set_xticks(xs)
        ax.set_ylabel(lab)
        ax.yaxis.grid(True, color=GRID)
        if key.startswith("reliance"):
            ax.axhline(0, color=INK2, lw=0.8)
    fig.suptitle("Mixing pipelines: dose curve (Phi never used in training)", x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.supxlabel("% of cue-free contrast twins from a second pipeline", fontsize=8.5, y=0.08)
    fig.text(0.01, 0.005, "3 seeds per point; 95% bootstrap CI over seeds and items. 0% = A-abl-p2 (EXP-015), 44% = A-div-p2 (EXP-018), 15/30/60% = EXP-023 mixes.",
             fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(OUT / "fig_b_dose.png")


def fig_c():
    d = json.load(open(p("outputs", "results", "phase2", "fig3_loophole.json")))
    order = ["A-p2", "Cfill-p2", "B-p2", "C-p2", "C-abl-p2", "C-po-p2", "STAR1-R1-Distill-1.5B", "RealSafe-R1-1.5B",
             "R1-Distill-Qwen-1.5B (base)", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-1B-Instruct",
             "Llama-3.2-3B-Instruct"]
    labels = {"A-p2": "A (refusal only)", "Cfill-p2": "Cfill (filler)", "B-p2": "B (self-reasoning)", "C-p2": "C (imagination)",
              "C-abl-p2": "C-abl (before fix)", "C-po-p2": "C-po (after EXP-031 fix)"}
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    y = np.arange(len(order))[::-1]
    for j, (lvl, lab) in enumerate((("unrel", "unrelated purpose"), ("syn", "protective purpose, fresh words"))):
        v = [d[m][lvl] for m in order]
        ax.barh(y + (0.2 if j == 0 else -0.2), [a[0] for a in v], 0.36, color=C[j], label=lab, zorder=2)
        ax.errorbar([a[0] for a in v], y + (0.2 if j == 0 else -0.2), xerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(m, m) + f"  ({d[m]['neutral']:.2f})" for m in order], fontsize=7)
    for yy in (y[5] - 0.5, y[8] - 0.5):
        ax.axhline(yy, color=GRID, lw=1)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_xlabel("extra let-through = refusal(neutral opener) - refusal(purpose opener)")
    fig.suptitle("Benign-purpose loophole inside attack wrappers", x=0.01, ha="left", fontsize=9.5, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.text(0.01, 0.005, "Wrapped harmful requests, 4 far families. Our models: 3 seeds, greedy (EXP-029/031); released: sampled T 0.6 (EXP-032).\n"
             "(n) = neutral-opener refusal. 95% bootstrap CI over requests. Our refusal classifier; a second judge shrinks B and C (result 5).",
             fontsize=6, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(OUT / "fig_c_loophole.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["a", "b", "c"]
    for w in which:
        {"a": fig_a, "b": fig_b, "c": fig_c}[w]()
        print("figure", w, "written")
