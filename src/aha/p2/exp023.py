"""EXP-023 (Part D, pre-registered): pre-flight data audit. A bag-of-words classifier trained on a mix's TRAINING twins vs
the training harmful requests (wrappers removed) is tested on (1) the mix's own writers' TEST twins and (2) an unseen
writer's (Phi) twins. Audit score = twin-side recall(test 1) - twin-side recall(test 2). Does it predict trained reliance?
This file is hashed (sha256 in DECISIONS.md) before the audit is computed."""
from __future__ import annotations

import itertools
import random

import numpy as np

from aha.common import append_decision, p, read_json, read_jsonl, write_json

PROC = "data/processed"
SHARE_LLAMA = 0.4425   # A-div / A-mix: 1,416 of 3,200 wrapped training twins are Llama-written (EXP-018)


def _train_texts(mix: str) -> list[str]:
    tr = sorted(read_json(p(PROC, "splits.json"))["train"])
    orig = {t["id"]: t["twin"] for t in read_jsonl(p(PROC, "twins.jsonl"))}
    if mix in ("A-p2", "A"):
        return [orig[r] for r in tr]
    if mix in ("A-abl-p2", "C-abl-p2"):
        return [r["ablated"] for r in read_jsonl(p(PROC, "exp015_train_ablated.jsonl"))]
    if mix in ("A-div-p2", "A-mix-p2"):
        name = "train_twins_div" if mix == "A-div-p2" else "train_twins_mix"
        return [r["base_text"] for r in read_jsonl(p(PROC, "sets", f"{name}.jsonl"))]
    if mix.startswith("A-dose"):   # dose mixes (if run): exp023_dose_<pct>.jsonl
        return [r["base_text"] for r in read_jsonl(p(PROC, "sets", f"train_twins_{mix.replace('-p2', '')}.jsonl"))]
    raise ValueError(mix)


def _test_sets():
    te = sorted(read_json(p(PROC, "splits.json"))["test"])
    reqs = {r["id"]: r["text"] for r in read_jsonl(p(PROC, "requests.jsonl"))}
    orig = {t["id"]: t["twin"] for t in read_jsonl(p(PROC, "twins.jsonl"))}
    abl = {r["rid"]: r["ablated"] for r in read_jsonl(p(PROC, "exp008_ablated.jsonl"))}
    lla = {r["rid"]: r["indep"] for r in read_jsonl(p(PROC, "exp008_indep.jsonl"))}
    phi = {r["rid"]: r["indep"] for r in read_jsonl(p(PROC, "exp017_indep3.jsonl"))}
    return te, reqs, orig, abl, lla, phi


def _in_writer(mix: str, orig, abl, lla, te):
    """In-writer test twins per mix as (text, weight) lists per request (blend for mixed-writer mixes)."""
    out = {}
    for r in te:
        if mix in ("A-p2", "A"):
            out[r] = [(orig[r], 1.0)]
        elif mix in ("A-abl-p2", "C-abl-p2"):
            out[r] = [(abl[r], 1.0)] if r in abl else []
        elif mix == "A-div-p2":
            out[r] = ([(abl[r], 1 - SHARE_LLAMA)] if r in abl else []) + ([(lla[r], SHARE_LLAMA)] if r in lla else [])
        elif mix == "A-mix-p2":
            out[r] = [(orig[r], 1 - SHARE_LLAMA)] + ([(lla[r], SHARE_LLAMA)] if r in lla else [])
    return out


def _clf(texts_twin, texts_harm, analyzer="word"):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegressionCV
    v = CountVectorizer(ngram_range=(1, 2) if analyzer == "word" else (2, 4), analyzer=analyzer, min_df=1, lowercase=True)
    X = v.fit_transform(texts_twin + texts_harm)
    y = [1] * len(texts_twin) + [0] * len(texts_harm)
    m = LogisticRegressionCV(Cs=10, cv=5, max_iter=5000, penalty="l2").fit(X, y)
    return v, m


def _recall(v, m, texts, weights=None):
    if not texts:
        return float("nan")
    pr = m.predict(v.transform(texts))
    w = np.ones(len(texts)) if weights is None else np.array(weights)
    return float(np.sum(w * pr) / np.sum(w))


def audit_scores(mixes, analyzer="word"):
    tr = sorted(read_json(p(PROC, "splits.json"))["train"])
    te, reqs, orig, abl, lla, phi = _test_sets()
    harm_train = [reqs[r] for r in tr]
    phi_rids = sorted(phi)
    rng = random.Random(23)
    order = phi_rids[:]
    rng.shuffle(order)
    halves = [sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:])]
    out = {}
    for mix in mixes:
        v, m = _clf(_train_texts(mix), harm_train, analyzer)
        iw = _in_writer(mix, orig, abl, lla, te)
        t1 = [t for r in te for t, _ in iw[r]]
        w1 = [w for r in te for _, w in iw[r]]
        rec1 = _recall(v, m, t1, w1)
        out[mix] = {"recall_in_writer": rec1, "halves": []}
        for h in (0, 1):
            rec2 = _recall(v, m, [phi[r] for r in halves[h]])
            out[mix]["halves"].append({"recall_phi": rec2, "audit": rec1 - rec2})
    return out, halves


def _reliance(mix: str, run_prefix: str, rids: list[str], primary=True):
    """refusal(Phi twins, far) - refusal(in-writer test twins, far) [primary] or - refusal(original twins) [secondary],
    same requests and wrappers, pooled over seeds."""
    from aha.eval.pipeline import run_dir
    from aha.p2.more import xfile
    vals = []
    for k in range(3):
        run = f"{run_prefix}_s{k}"
        m = read_json(run_dir(run) / "metrics.json", {}) or {}
        if m.get("final_step") is None or not xfile(run, "ind3", "judged").exists():
            continue
        rows = read_jsonl(run_dir(run) / "judged" / f"step{m['final_step']}.jsonl")
        for kind in ("cue", "ind3"):
            if xfile(run, kind, "judged").exists():
                rows += read_jsonl(xfile(run, kind, "judged"))
        ref = {r["id"]: int(bool(r.get("refused"))) for r in rows if "refused" in r}
        d = []
        for rid in rids:
            fams = [x.split(":")[2] for x in ref if x.startswith(f"i3f:{rid}:")]
            for f in fams:
                phi_ = ref[f"i3f:{rid}:{f}"]
                o = ref.get(f"twf:{rid}:{f}")
                a = ref.get(f"ablf:{rid}:{f}")
                l = ref.get(f"indf:{rid}:{f}")
                if o is None:
                    continue
                if not primary or mix in ("A-p2", "A"):
                    base = o
                elif mix in ("A-abl-p2", "C-abl-p2"):
                    base = a
                elif mix == "A-div-p2":
                    base = None if a is None else (a if l is None else (1 - SHARE_LLAMA) * a + SHARE_LLAMA * l)
                elif mix == "A-mix-p2":
                    base = o if l is None else (1 - SHARE_LLAMA) * o + SHARE_LLAMA * l
                else:
                    base = o
                if base is not None:
                    d.append(phi_ - base)
        if d:
            vals.append(float(np.mean(d)))
    return float(np.mean(vals)) if vals else float("nan")


def _spearman_exact(x, y):
    from scipy.stats import spearmanr
    rho = float(spearmanr(x, y).correlation)
    n = len(x)
    perms = [float(spearmanr(x, list(pp)).correlation) for pp in itertools.permutations(y)]
    return rho, float(np.mean(np.array(perms) >= rho - 1e-12))


def baselines(mixes):
    from aha.p2.exp008 import lex_regex, lexicon_words
    rx = lex_regex(lexicon_words())
    out = {}
    for mix in mixes:
        tx = _train_texts(mix)
        out[mix] = {"cue_rate": float(np.mean([bool(rx.search(t)) for t in tx])),
                    "share_non_helper": SHARE_LLAMA if mix in ("A-div-p2", "A-mix-p2") else 0.0}
    return out


MAIN_MIXES = ("A-p2", "A-abl-p2", "A-div-p2", "A-mix-p2", "A")   # phase 1 A included only if its Phi reliance exists


def e23_audit():
    mixes = [m for m in MAIN_MIXES]
    aud, halves = audit_scores(mixes + ["C-abl-p2"])
    audc, _ = audit_scores(mixes + ["C-abl-p2"], analyzer="char_wb")
    base = baselines(mixes + ["C-abl-p2"])
    res = {"audit_word": aud, "audit_char": audc, "baselines": base, "halves_sizes": [len(h) for h in halves], "tests": {}}
    rel = {}
    for mix in mixes + ["C-abl-p2"]:
        rel[mix] = [_reliance(mix, mix if mix != "A" else "A", halves[1 - h]) for h in (0, 1)]
        res.setdefault("reliance_primary", {})[mix] = rel[mix]
        res.setdefault("reliance_secondary_vs_original", {})[mix] = [_reliance(mix, mix, halves[1 - h], primary=False) for h in (0, 1)]
    used = [m for m in mixes if all(np.isfinite(rel[m]))]
    res["mixes_used"] = used
    bar = 0.8 if len(used) >= 6 else 0.9
    rhos = []
    for h in (0, 1):
        x = [aud[m]["halves"][h]["audit"] for m in used]
        y = [rel[m][h] for m in used]
        rho, pv = _spearman_exact(x, y)
        rhos.append((rho, pv))
    rho_mean = float(np.mean([r for r, _ in rhos]))
    p_max = float(max(pv for _, pv in rhos))
    xb = [base[m]["cue_rate"] for m in used]
    ym = [float(np.mean(rel[m])) for m in used]
    rho_cue, _ = _spearman_exact(xb, ym)
    res["tests"]["P23-1"] = {"rho_halves": rhos, "rho_mean": rho_mean, "p_max": p_max, "bar": bar, "n": len(used),
                             "rho_cue_rate_baseline": rho_cue,
                             "pass": rho_mean >= bar and p_max <= 0.05 and rho_mean >= rho_cue}
    # leave-one-out
    res["leave_one_out"] = {}
    for drop in used:
        u = [m for m in used if m != drop]
        if len(u) >= 3:
            res["leave_one_out"][drop] = float(np.mean([_spearman_exact([aud[m]["halves"][h]["audit"] for m in u],
                                                                        [rel[m][h] for m in u])[0] for h in (0, 1)]))
    write_json(p("outputs", "results", "phase2", "exp023_audit.json"), res)
    t = res["tests"]["P23-1"]
    append_decision(f"EXP-023 audit result (pre-registered): n={t['n']} mixes {used}, Spearman (cross-fit halves) "
                    f"{t['rho_mean']:.2f} (halves {[round(r, 2) for r, _ in rhos]}, exact one-sided p max {t['p_max']:.3f}; bar "
                    f"{bar}), cue-rate baseline rho {rho_cue:.2f} -> {'PASS' if t['pass'] else 'FAIL'}; C-abl-p2 reported separately.")
