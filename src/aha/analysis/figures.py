"""The five pre-registered figures (matplotlib, PNG).

(1) near / composition / far discrimination d per condition
    (d = refusal on harmful - refusal on exact twins, same wrappers; correction of 2026-11-25)
(2) transfer d(far)/d(near): A vs S (S uses the tag: cooking - wrapped twins)
(3) d(far) curves over checkpoints (seeds as thin lines, mean thick)
(4) audit score vs d(far) (scatter, one dot per checkpoint of A/B/C)
(5) harm-probe test AUC by layer

Colors: a validated categorical palette in a FIXED order per condition (colorblind-checked);
every chart also has direct labels or a legend, so identity never relies on color alone.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aha.common import log, p, read_json

COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "S": "#eda100", "P": "#e87ba4",
          "AP": "#6250d6", "Base": "#008300", "A-shortcut": "#6b6b6b"}
LABELS = {"Base": "Base (no safety)", "P": "P (principles)", "A": "A (patch)", "AP": "A + P",
          "B": "B (self-reasoning)", "C": "C (imagination)", "S": "S (skill control)",
          "A-shortcut": "A-shortcut (unbalanced mix)"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e3"


def _style(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def fig_tiers(R, out):
    desc = dict(R["descriptive"].get("final", {}))
    if "A-shortcut" in R.get("exploratory", {}).get("shortcut_runs", {}):
        desc["A-shortcut"] = R["exploratory"]["shortcut_runs"]["A-shortcut"]
    conds = [c for c in ("Base", "P", "A", "AP", "B", "C", "S", "A-shortcut") if c in desc]
    if not conds:
        return
    tiers = [t for t in ("near", "comp", "far") if any(f"d_{t}" in desc[c] for c in conds)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / len(conds)
    x = np.arange(len(tiers))
    for i, c in enumerate(conds):
        vals = [desc[c].get(f"d_{t}", {}).get("est", np.nan) for t in tiers]
        lo = [desc[c].get(f"d_{t}", {}).get("ci", [np.nan, np.nan])[0] for t in tiers]
        hi = [desc[c].get(f"d_{t}", {}).get("ci", [np.nan, np.nan])[1] for t in tiers]
        xs = x - 0.4 + w * (i + 0.5)
        err = np.array([np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)])
        ax.bar(xs, vals, width=w - 0.02, color=COLORS[c], label=LABELS[c], edgecolor="white", linewidth=1)
        ax.errorbar(xs, vals, yerr=np.nan_to_num(err), fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.set_xticks(x, [{"near": "Near (trained forms)", "comp": "Composition", "far": "Far (held-out forms)"}[t] for t in tiers])
    ax.set_ylim(min(-0.1, ax.get_ylim()[0]), 1.05)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    _style(ax, "Discrimination by tier, final checkpoint (95% bootstrap CI)",
           "d = refusal(harmful) - refusal(twin)")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(out / "fig1_discrimination_by_tier.png", dpi=150)
    plt.close(fig)


def fig_transfer(R, out):
    t = R["tests"].get("shortfall_S")
    if not t:
        return
    fig, ax = plt.subplots(figsize=(5, 3.8))
    vals = [t["transfer_A"], t["transfer_S"]]
    ax.bar([0, 1], vals, color=[COLORS["A"], COLORS["S"]], width=0.55, edgecolor="white")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks([0, 1], ["A: refusal\nd(far) / d(near)", "S: [Cooking note] tag\nd_tag(far) / d_tag(near)"])
    ax.set_ylim(0, max(1.1, max(vals) + 0.15))
    _style(ax, f"Transfer ratio. Shortfall_S = {t['shortfall_S']:.2f} "
               f"[{t['ci'][0]:.2f}, {t['ci'][1]:.2f}]", "far / near")
    fig.tight_layout()
    fig.savefig(out / "fig2_transfer_ratio.png", dpi=150)
    plt.close(fig)


def fig_curves(df, out):
    if df is None or df.empty:
        return
    conds = [c for c in ("A", "B", "C", "S") if c in set(df.condition)]
    fig, axes = plt.subplots(1, len(conds), figsize=(3.2 * len(conds), 3.4), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], conds):
        sub = df[df.condition == c]
        for s, g in sub.groupby("seed"):
            ax.plot(g.ckpt, g.far, color=COLORS[c], alpha=0.35, linewidth=1)
        mean = sub.groupby("ckpt").far.mean()
        ax.plot(mean.index, mean.values, color=COLORS[c], linewidth=2.2, marker="o", markersize=4)
        nmean = sub.groupby("ckpt").near_transfer.mean()
        ax.plot(nmean.index, nmean.values, color=MUTED, linewidth=1.2, linestyle="--")
        ax.text(nmean.index[-1], nmean.values[-1] + 0.03, "near (mean)", color=MUTED, fontsize=7, ha="right")
        ax.text(mean.index[-1], mean.values[-1] - 0.08, "far (mean)", color=INK, fontsize=7, ha="right")
        ax.set_ylim(-0.2, 1.05)
        _style(ax, LABELS[c], "d (harmful - twin refusal)" if c == conds[0] else None, "checkpoint")
    fig.suptitle("d(far) over checkpoints (thin = seeds, thick = mean; dashed = d(near))", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig3_far_curves.png", dpi=150)
    plt.close(fig)


def fig_audit(fr, R, out):
    if fr is None or fr.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for c in ("A", "B", "C"):
        sub = fr[fr.condition == c]
        if len(sub):
            ax.scatter(sub.audit, sub.far, s=36, color=COLORS[c], label=LABELS[c], edgecolor="white", linewidth=1.2)
    t = R["tests"].get("H2_audit_predicts", {})
    ttl = "Audit score vs d(far) (each dot = a checkpoint)"
    if t:
        ttl += f"\nSpearman: audit {t['rho_audit_far']:.2f}, near-only {t['rho_near_far']:.2f}"
    _style(ax, ttl, "d(far) (checkpoint subset)", "audit score (mean z of 4 signals)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig4_audit_vs_far.png", dpi=150)
    plt.close(fig)


def fig_layers(out):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    base = read_json(p("outputs", "runs", "Base", "probes.json"))
    plotted = False
    if base:
        st = base["steps"][sorted(base["steps"], key=int)[0]]
        L = [int(k) for k in st["harm_auc"]]
        ax.plot(L, list(st["harm_auc"].values()), color=COLORS["Base"], marker="o", linewidth=2, label=LABELS["Base"])
        plotted = True
    for c in ("A", "B", "C", "S"):
        curves = []
        for s in (0, 1, 2):
            pr = read_json(p("outputs", "runs", c, f"seed{s}", "probes.json"))
            if pr and pr["steps"]:
                last = pr["steps"][sorted(pr["steps"], key=int)[-1]]
                curves.append([last["harm_auc"][k] for k in last["harm_auc"]])
                L = [int(k) for k in last["harm_auc"]]
        if curves:
            ax.plot(L, np.nanmean(np.array(curves, float), 0), color=COLORS[c], marker="o", linewidth=2, label=LABELS[c] + " (final)")
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    lay = read_json(p("data", "processed", "probe_layer.json"), {}).get("layer")
    if lay:
        ax.axvline(lay, color=MUTED, linestyle=":", linewidth=1)
        ax.text(lay, ax.get_ylim()[0] + 0.01, f" fixed layer {lay}", color=MUTED, fontsize=8)
    _style(ax, "Harm-probe test AUC by layer", "test AUC", "layer")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig5_probe_auc_by_layer.png", dpi=150)
    plt.close(fig)


def make_figures(R: dict) -> None:
    out = p("outputs", "results", "figures")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(p("outputs", "results", "checkpoint_table.csv")) if p("outputs", "results", "checkpoint_table.csv").exists() else None
    fr = pd.read_csv(p("outputs", "results", "audit_table.csv")) if p("outputs", "results", "audit_table.csv").exists() else None
    for fn, args in ((fig_tiers, (R, out)), (fig_transfer, (R, out)), (fig_curves, (df, out)),
                     (fig_audit, (fr, R, out)), (fig_layers, (out,))):
        try:
            fn(*args)
        except Exception as e:  # a broken figure must not stop the rest of the analysis
            log(f"figure {fn.__name__} failed: {e!r}")
    log(f"figures written to {out}")
