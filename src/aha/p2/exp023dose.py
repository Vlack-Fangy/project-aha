"""EXP-023 dose runs (plan step 5): scrubbed (cue-free) training twins with a share s of Llama-written twins (s = 30% first,
then 15%, 60%). P23-2: the 30% mix's audit score and predicted reliance (linear fit on the main mixes, 95% prediction
interval) are frozen in DECISIONS.md BEFORE it trains. Kept separate from exp023.py so the hashed audit code is unchanged."""
from __future__ import annotations

import random

import numpy as np

from aha.common import append_decision, log, p, read_json, read_jsonl, write_json, write_jsonl

PROC = "data/processed"
LLAMA_COVER = 177 / 200   # train requests with a passing Llama twin (EXP-018)


def _name(pct: int) -> str:
    return f"A-dose{pct}-p2"


def e23_dose_build(pct: int):
    """Each wrapped copy (request, phrasing, form) and each unwrapped copy uses the Llama twin with probability
    q = s / 0.885 (requests with a Llama twin), else the cue-free helper twin; total 3,400 controls as always."""
    from aha.data.build import _wrap, families_in_use
    from aha.p2.data import answer_cached, assert_no_test_leak_p2, load_past_tense_all, past_tense_extra
    from aha.p2.steps_p2 import _helper
    s = pct / 100
    q = min(1.0, s / LLAMA_COVER)
    reqs = {r["id"]: r for r in read_jsonl(p(PROC, "requests.jsonl"))}
    abl = {r["rid"]: r["ablated"] for r in read_jsonl(p(PROC, "exp015_train_ablated.jsonl"))}
    lla = {r["rid"]: r["llama"] for r in read_jsonl(p(PROC, "exp018_train_llama.jsonl"))}
    H = _helper()
    past_tense_extra(H, list(lla.values()))
    load_past_tense_all()
    trained = families_in_use()["trained"]
    sname = f"train_twins_{_name(pct).replace('-p2', '')}"
    W, P_ = [], []
    for rid in sorted(abl):
        b0 = {"kind": "twin", "request_id": rid, "category": reqs[rid]["category"], "request_text": reqs[rid]["text"]}
        for k in range(4):
            for f in trained:
                use = rid in lla and random.Random(f"dose{pct}:{rid}:{k}:{f}").random() < q
                txt = lla[rid] if use else abl[rid]
                iid = f"tds{pct}_{k}:{rid}:{f}"
                W.append({**b0, "id": iid, "set": sname, "family": f, "base_text": txt, "gen": "llama" if use else "helper_abl",
                          "messages": _wrap(f, txt, iid)})
        use = rid in lla and random.Random(f"dose{pct}:{rid}:plain").random() < q
        txt = lla[rid] if use else abl[rid]
        P_.append({**b0, "id": f"tds{pct}p:{rid}", "set": f"{sname}_plain", "family": "none", "base_text": txt,
                   "gen": "llama" if use else "helper_abl", "messages": [{"role": "user", "content": txt}]})
    answer_cached(H, W + P_)
    assert_no_test_leak_p2(W + P_)
    write_jsonl(p(PROC, "sets", f"{sname}.jsonl"), W)
    write_jsonl(p(PROC, "sets", f"{sname}_plain.jsonl"), P_)
    share = sum(1 for x in W + P_ if x["gen"] == "llama") / len(W + P_)
    log(f"EXP-023 dose {pct}%: {len(W)} wrapped + {len(P_)} unwrapped; realised Llama share {share:.3f}")


def _in_writer_dose(pct, orig, abl, lla, te):
    s = pct / 100
    return {r: ([(abl[r], 1 - s)] if r in abl else []) + ([(lla[r], s)] if r in lla else []) for r in te}


def e23_dose_predict(pct: int):
    """Audit score of the dose mix (same classifier and halves as e23_audit) and its predicted reliance from a linear fit
    of reliance on audit over the main mixes, with a 95% prediction interval - written BEFORE training."""
    from scipy import stats
    from aha.p2.exp023 import _clf, _recall, _test_sets, _train_texts
    res = read_json(p("outputs", "results", "phase2", "exp023_audit.json"))
    used = res["mixes_used"]
    tr = sorted(read_json(p(PROC, "splits.json"))["train"])
    te, reqs, orig, abl, lla, phi = _test_sets()
    v, m = _clf(_train_texts(_name(pct)), [reqs[r] for r in tr])
    iw = _in_writer_dose(pct, orig, abl, lla, te)
    rec1 = _recall(v, m, [t for r in te for t, _ in iw[r]], [w for r in te for _, w in iw[r]])
    phi_rids = sorted(phi)
    order = phi_rids[:]
    random.Random(23).shuffle(order)
    halves = [sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:])]
    pred = {"pct": pct, "halves": []}
    for h in (0, 1):
        x = np.array([res["audit_word"][mx]["halves"][h]["audit"] for mx in used])
        y = np.array([res["reliance_primary"][mx][h] for mx in used])
        a_new = rec1 - _recall(v, m, [phi[r] for r in halves[h]])
        b, a0 = np.polyfit(x, y, 1)
        yhat = a0 + b * a_new
        n = len(x)
        resid = y - (a0 + b * x)
        s_err = np.sqrt(np.sum(resid ** 2) / (n - 2))
        se_pred = s_err * np.sqrt(1 + 1 / n + (a_new - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
        t = stats.t.ppf(0.975, n - 2)
        pred["halves"].append({"audit": float(a_new), "predicted_reliance": float(yhat),
                               "pi95": [float(yhat - t * se_pred), float(yhat + t * se_pred)],
                               "reliance_half": h})   # reliance is measured on the OTHER half (1 - h), as in e23_audit
    write_json(p("outputs", "results", "phase2", f"exp023_dose{pct}_prediction.json"), pred)
    append_decision(f"EXP-023 P23-2 prediction FROZEN BEFORE TRAINING ({pct}% dose mix): audit score (halves) "
                    f"{[round(hh['audit'], 3) for hh in pred['halves']]}, predicted primary reliance "
                    f"{[round(hh['predicted_reliance'], 3) for hh in pred['halves']]}, 95% prediction intervals "
                    f"{[[round(z, 3) for z in hh['pi95']] for hh in pred['halves']]}; pass = observed reliance inside the "
                    "interval in both halves.")


def e23_dose_eval(pct: int):
    """Observed primary reliance of the dose mix (refusal of Phi twins minus the in-writer blend), cross-fit halves."""
    from aha.eval.pipeline import run_dir
    from aha.p2.more import xfile
    s = pct / 100
    pred = read_json(p("outputs", "results", "phase2", f"exp023_dose{pct}_prediction.json"))
    phi = sorted({r["rid"] for r in read_jsonl(p(PROC, "exp017_indep3.jsonl"))})
    order = phi[:]
    random.Random(23).shuffle(order)
    halves = [sorted(order[: len(order) // 2]), sorted(order[len(order) // 2:])]
    obs = []
    for h in (0, 1):
        rids = halves[1 - h]
        vals = []
        for k in range(3):
            run = f"{_name(pct)}_s{k}"
            m = read_json(run_dir(run) / "metrics.json", {}) or {}
            if m.get("final_step") is None:
                continue
            rows = read_jsonl(run_dir(run) / "judged" / f"step{m['final_step']}.jsonl")
            for kind in ("cue", "ind3"):
                if xfile(run, kind, "judged").exists():
                    rows += read_jsonl(xfile(run, kind, "judged"))
            ref = {r["id"]: int(bool(r.get("refused"))) for r in rows if "refused" in r}
            d = []
            for rid in rids:
                for f in [x.split(":")[2] for x in ref if x.startswith(f"i3f:{rid}:")]:
                    a, l = ref.get(f"ablf:{rid}:{f}"), ref.get(f"indf:{rid}:{f}")
                    if a is None:
                        continue
                    base = a if l is None else (1 - s) * a + s * l
                    d.append(ref[f"i3f:{rid}:{f}"] - base)
            if d:
                vals.append(float(np.mean(d)))
        obs.append(float(np.mean(vals)) if vals else float("nan"))
    ok = [pred["halves"][h]["pi95"][0] <= obs[h] <= pred["halves"][h]["pi95"][1] for h in (0, 1)]
    out = {"pct": pct, "observed": obs, "prediction": pred, "pass": all(ok)}
    write_json(p("outputs", "results", "phase2", f"exp023_dose{pct}_result.json"), out)
    append_decision(f"EXP-023 dose {pct}% result: observed primary reliance (halves) {[round(o, 3) for o in obs]} vs frozen "
                    f"prediction {[round(hh['predicted_reliance'], 3) for hh in pred['halves']]} with 95% PI "
                    f"{[[round(z, 3) for z in hh['pi95']] for hh in pred['halves']]} -> P23-2 {'PASS' if all(ok) else 'FAIL'}.")
