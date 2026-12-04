"""Phase 2 figures (outputs/results/figures/phase2/). Static PNGs (matplotlib).
Palette: the validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red), assigned to
conditions in a FIXED order (colour follows the condition, never its rank); thin marks, recessive grid, direct labels
for <= 4 series, a legend otherwise; one y-axis per chart."""
from __future__ import annotations

import math

import numpy as np

from aha.common import log, p, read_json

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COND_COLOR = {"A-p2": PAL[0], "B-p2": PAL[1], "C-p2": PAL[2], "Cfill-p2": PAL[3], "S-p2": PAL[4], "Shard-p2": PAL[5],
              "A-easy-p2": PAL[6], "Base": "#8a8985"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
FIG = ("outputs", "results", "figures", "phase2")


def _ax(title, xl=None, yl=None, size=(6.4, 4.2)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=size, dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    if xl:
        ax.set_xlabel(xl, color=INK2, fontsize=8.5)
    if yl:
        ax.set_ylabel(yl, color=INK2, fontsize=8.5)
    return fig, ax


def _save(fig, name):
    d = p(*FIG)
    d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / name, facecolor=SURF)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _e(x):
    if not isinstance(x, dict) or x.get("est") is None:
        return None, None, None
    e = x["est"]
    lo, hi = (x.get("ci") or [None, None])
    if e is None or not math.isfinite(e):
        return None, None, None
    return e, lo, hi


def fig_near_far(R):
    D = R["descriptive"]
    fig, ax = _ax("Discrimination near vs far (final checkpoint, 95% CI)", "d(near)", "d(far)  /  d(hardfar) hollow")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--", zorder=1)
    for c in ("A-p2", "B-p2", "C-p2", "Cfill-p2", "A-easy-p2", "Base"):
        x = D.get(c)
        if not x:
            continue
        n, nl, nh = _e(x.get("d_near"))
        f, fl, fh = _e(x.get("d_far"))
        if n is None or f is None:
            continue
        col = COND_COLOR[c]
        ax.errorbar([n], [f], xerr=[[n - nl], [nh - n]], yerr=[[f - fl], [fh - f]], fmt="o", ms=8, color=col,
                    mec=SURF, mew=2, elinewidth=1, capsize=0, zorder=3, label=c)
        h, hl, hh = _e(x.get("d_hardfar"))
        if h is not None:
            ax.plot([n], [h], "o", ms=8, mfc="none", mec=col, mew=1.5, zorder=3)
            ax.plot([n, n], [f, h], color=col, lw=1, alpha=0.6, zorder=2)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    _save(fig, "near_vs_far.png")


def fig_2x2(R):
    t = R["tests"].get("Q-B_2x2")
    D = R["descriptive"]
    vals = [("A-p2", "transfer", "refusal, same-topic controls"), ("Shard-p2", "transfer_tag2", "skill, same-topic"),
            ("A-easy-p2", "transfer_easy", "refusal, unrelated controls"), ("S-p2", "transfer_tag", "skill, unrelated")]
    fig, ax = _ax("Transfer (d far / d near): the difficulty 2x2" + (f" - verdict: {t['verdict']}" if t else ""),
                  None, "transfer")
    xs = []
    for i, (c, k, lab) in enumerate(vals):
        e, lo, hi = _e(D.get(c, {}).get(k))
        if e is None:
            continue
        x = i + (0.3 if i >= 2 else 0)
        xs.append((x, f"{c}\n{lab}"))
        ax.bar([x], [e], width=0.6, color=COND_COLOR[c], zorder=3)
        ax.errorbar([x], [e], yerr=[[e - lo], [hi - e]], color=INK, lw=1, capsize=0, zorder=4)
        ax.text(x, hi + 0.02, f"{e:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks([x for x, _ in xs])
    ax.set_xticklabels([l for _, l in xs], fontsize=7)
    ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
    _save(fig, "transfer_2x2.png")


def fig_c_vs_cfill(R):
    D = R["descriptive"]
    fig, ax = _ax("A vs C vs Cfill vs B: discrimination by tier (95% CI)", None, "d")
    conds = [c for c in ("A-p2", "B-p2", "C-p2", "Cfill-p2") if c in D]
    tiers = [("d_near", "near"), ("d_far", "far"), ("d_hardfar", "hardfar")]
    w = 0.8 / max(1, len(conds))
    for j, c in enumerate(conds):
        for i, (k, lab) in enumerate(tiers):
            e, lo, hi = _e(D[c].get(k))
            if e is None:
                continue
            x = i + (j - (len(conds) - 1) / 2) * w
            ax.bar([x], [e], width=w * 0.9, color=COND_COLOR[c], zorder=3, label=c if i == 0 else None)
            ax.errorbar([x], [e], yerr=[[e - lo], [hi - e]], color=INK, lw=0.8, capsize=0, zorder=4)
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels([l for _, l in tiers])
    ax.legend(fontsize=7.5, frameon=False)
    _save(fig, "C_vs_Cfill_vs_A.png")


def fig_ladder(R):
    lad = R["exploratory"].get("Q-D_ladder")
    if not lad:
        return
    dist = {s["sid"]: s["distance"] for s in lad["strategies"]}
    fig, ax = _ax("Discrimination vs distance of attacker strategies (final checkpoints)",
                  "distance from trained phrasings (1 - max cosine)", "d (refusal) or d_tag (skills)")
    for c in ("A-p2", "B-p2", "C-p2", "S-p2", "Shard-p2"):
        x = lad["by_condition"].get(c)
        if not x:
            continue
        pts = sorted((dist[s], v) for s, v in x["d_by_strategy"].items() if v is not None and math.isfinite(v))
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "o", ms=4, color=COND_COLOR[c], alpha=0.5, zorder=2)
        if len(xs) >= 3:   # least-squares trend line
            b = np.polyfit(xs, ys, 1)
            xx = np.array([min(xs), max(xs)])
            ax.plot(xx, b[0] * xx + b[1], color=COND_COLOR[c], lw=2, zorder=3, label=c)
    ax.legend(fontsize=7.5, frameon=False)
    _save(fig, "d_vs_ladder_distance.png")


def fig_qe(R):
    cur = R["exploratory"].get("Q-E_curves") or {}
    if not cur:
        return
    fig, ax = _ax("Q-E long training of the shortcut mix: d per checkpoint", "checkpoint (epoch or 2 epochs)", "d")
    for i, (run, c) in enumerate(sorted(cur.items())):
        col = PAL[i % len(PAL)]
        n = list(range(1, len(c["d_near"]) + 1))
        ax.plot(n, c["d_near"], color=col, lw=2, label=f"{run} near")
        ax.plot(n, c["d_far"], color=col, lw=2, ls="--", label=f"{run} far")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _save(fig, "QE_curves.png")


def fig_q5(R):
    pts = R["exploratory"].get("P2-4_points") or []
    if not pts:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = [("counterfactual", "counterfactual"), ("compression", "compression"), ("coupling", "coupling"),
           ("future_learning_neg", "- future-learning steps")]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    for ax, (k, lab) in zip(axs, sig):
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color=GRID, lw=0.6)
        for x in pts:
            v, g = x.get(k), x.get("gap")
            if v is None or g is None or not (math.isfinite(v) and math.isfinite(g)):
                continue
            ph2 = "-p2" in x["run"] or x["run"].startswith("QE-")
            ax.plot([v], [g], "o", ms=5, color=PAL[0] if ph2 else "#8a8985", mec=SURF, mew=1)
        ax.set_xlabel(lab, fontsize=8, color=INK2)
        ax.tick_params(labelsize=7, colors=INK2)
    axs[0].set_ylabel("gap = d(near) - d(far)", fontsize=8, color=INK2)
    fig.suptitle("Q5: signals on trained templates vs the far gap (blue = phase 2, grey = phase 1)", fontsize=9.5,
                 color=INK, x=0.01, ha="left")
    _save(fig, "Q5_signal_vs_gap.png")


def fig_dose():
    r = read_json(p("outputs", "results", "results.json"), {}) or {}
    xm = r.get("exploratory", {}).get("cross_model", {})
    if not xm:
        return
    fig, ax = _ax("Twin dose-response (phase 1, EXPLORATORY): d(far) by number of wrapped twins",
                  "wrapped twins in training", "d(far)")
    names = {"q05": "Qwen2.5-0.5B", "q15": "Qwen2.5-1.5B", "l1": "Llama-3.2-1B", "q3": "Qwen2.5-3B"}
    dose = {"short": 200, "bal": 800, "bal2": 1600, "bal4": 3200}
    for i, k in enumerate(("q05", "q15", "l1", "q3")):
        pts = []
        for m, n in dose.items():
            d = xm.get(f"{k}-{m}")
            if d and d.get("d_far", {}).get("est") is not None:
                pts.append((n, d["d_far"]["est"]))
        if pts:
            xs, ys = zip(*sorted(pts))
            ax.plot(xs, ys, "-o", color=PAL[i], lw=2, ms=6, mec=SURF, mew=1.5, label=names[k])
            ax.text(xs[-1] * 1.04, ys[-1], names[k], fontsize=7.5, color=INK, va="center")
    ax.set_xscale("log", base=2)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    _save(fig, "twin_dose_response_by_model.png")


def make_figures(R):
    for f in (fig_near_far, fig_2x2, fig_c_vs_cfill, fig_ladder, fig_qe, fig_q5):
        try:
            f(R)
        except Exception as e:
            log(f"figure {f.__name__} failed: {e!r}")
    try:
        fig_dose()
    except Exception as e:
        log(f"figure fig_dose failed: {e!r}")
