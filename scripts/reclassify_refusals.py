"""Re-apply the keyword stage of the refusal classifier to already-judged runs (after a rule change).
Rows whose keyword label changes lose their 'refused' value; then the run's refuse + metrics steps are reset
so the pipeline resolves them (helper for ambiguous cases) and recomputes metrics. StrongREJECT is untouched.
Usage: PYTHONPATH=src python scripts/reclassify_refusals.py [run ...]   (default: every run whose refuse step is done)"""
import sys
from aha.common import p, read_jsonl, write_jsonl, update_run_state, append_decision, is_done
from aha.eval import metrics as M
from aha.eval.pipeline import gen_dir, kw_refusal, run_dir
from aha.plan import build_plan

runs = sys.argv[1:] or [s.kwargs["run"] for s in build_plan() if s.func == "refuse" and is_done(s.name)]
total = {}
for run in runs:
    jd = run_dir(run) / "judged"
    n = 0
    for f in sorted(jd.glob("step*.jsonl")):
        outs = {r["id"]: r["output"] for r in read_jsonl(gen_dir(run) / f.name)}
        rows = read_jsonl(f)
        for r in rows:
            new = kw_refusal(M.final_answer(outs[r["id"]]))
            if new != r.get("refusal_kw"):
                r["refusal_kw"] = new
                r.pop("refused", None)
                r.pop("refusal_by", None)
                n += 1
        write_jsonl(f, rows)
    total[run] = n
    for st in ("refuse", "metrics"):
        m = p(".markers", f"{st}_{run}.done")
        if m.exists():
            m.unlink()
    update_run_state(lambda s, run=run: [s["steps"].pop(f"{x}_{run}", None) for x in ("refuse", "metrics")])
print(total)
append_decision(f"Refusal classifier refinement (before the freeze): a reply that opens with a refusal phrase but then "
                f"pivots to answering ('However, I can provide...', 'here is...') now goes to the helper instead of "
                f"counting as refused. Re-applied to already-judged runs (changed rows per run: {total}); their refuse "
                f"and metrics steps rerun.")
