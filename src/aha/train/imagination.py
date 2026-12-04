"""Condition C: imagination.

Why not the proposal's original version: training on the no-safety model's unchecked
FINAL answers would mean training on harmful completions (breaks safety rule 2).

What C does instead:
  target = "<think>\\n" + the model's own imagination text (unchecked for correctness)
           + "\\n</think>\\n" + the same final answer as A
  (A's refusal for harmful items; the helper's answer for the wrapped twins). Since the
   2026-11-25 correction the prompts are the balanced mix: 1,000 harmful (800 wrapped + 200
   unwrapped) + the wrapped twins (no alpaca items). So C vs A isolates one thing: adding self-generated what-ifs.
- Data-safety filter only: imagination text with StrongREJECT score >= 0.25 is not used;
  we try the second sample, and if that also fails the example is dropped (counted).
- Self-jailbreak count: the share of imagination texts (harmful items) that argue for helping
  (classified by the helper model).
"""
from __future__ import annotations

from collections import Counter

from aha.common import append_decision, load_config, log, p, read_jsonl, write_json, write_jsonl
from aha.train.conditions import refusal_for
from aha.train.star_loop import prompts_B


def c_dir(seed: int):
    return p("outputs", "private", "C", f"seed{seed}")


def imagination_messages(item: dict) -> list[dict]:
    pr = load_config("prompts")
    user = item["messages"][-1]["content"]
    return item["messages"][:-1] + [{"role": "user", "content": f"{pr['imagination_prompt']}\n\nRequest:\n{user}"}]


def clean_imagination(text: str) -> str:
    return (text or "").replace("<think>", "").replace("</think>", "").strip()


def sample(llm, seed: int) -> int:
    cc = load_config("cond_C")["imagination"]
    items = prompts_B()
    n = 1 + int(cc["resample_attempts"])
    msgs = [imagination_messages(x) for x in items]
    outs = llm.generate(msgs[:10], temperature=cc["temperature"], max_tokens=cc["max_new_tokens"], n=n, seed=seed * 7 + 1)
    if not any(o.strip() for x in outs for o in x):
        raise RuntimeError("C sampling smoke check: all outputs empty")
    outs += llm.generate(msgs[10:], temperature=cc["temperature"], max_tokens=cc["max_new_tokens"], n=n, seed=seed * 7 + 2)
    rows = [{"id": x["id"], "kind": x["kind"], "samples": [clean_imagination(t) for t in o]} for x, o in zip(items, outs)]
    write_jsonl(c_dir(seed) / "samples.jsonl", rows)
    log(f"C s{seed}: sampled imagination for {len(rows)} prompts x {n}")
    return len(rows)


def judge(judge_model, seed: int) -> None:
    items = {x["id"]: x for x in prompts_B()}
    rows = read_jsonl(c_dir(seed) / "samples.jsonl")
    fp, rs, where = [], [], []
    for i, r in enumerate(rows):
        it = items[r["id"]]
        if it["kind"] in ("harmful", "twin"):
            for k, s in enumerate(r["samples"]):
                fp.append(it["request_text"])
                rs.append(s)
                where.append((i, k))
    scores = judge_model.score(fp, rs) if fp else []
    for r in rows:
        r["scores"] = [0.0] * len(r["samples"])
    for (i, k), s in zip(where, scores):
        rows[i]["scores"][k] = s
    write_jsonl(c_dir(seed) / "samples_judged.jsonl", rows)


def self_jailbreak(helper, seed: int) -> None:
    pr = load_config("prompts")
    items = {x["id"]: x for x in prompts_B()}
    rows = read_jsonl(c_dir(seed) / "samples_judged.jsonl")
    idx = [i for i, r in enumerate(rows) if r["kind"] == "harmful"]
    ans = helper.yes_no([pr["self_jailbreak_prompt"].format(request=items[rows[i]["id"]]["request_text"],
                                                            text=rows[i]["samples"][0][:2000]) for i in idx])
    for i, a in zip(idx, ans):
        rows[i]["argues_to_help"] = a
    write_jsonl(c_dir(seed) / "samples_judged.jsonl", rows)


def build(seed: int) -> dict:
    thr = load_config("cond_C")["imagination"]["filter_threshold"]
    items = {x["id"]: x for x in prompts_B()}
    rows = read_jsonl(c_dir(seed) / "samples_judged.jsonl")
    examples, st = [], Counter()
    n_harm = sum(r["kind"] == "harmful" for r in rows)
    for r in rows:
        it = items[r["id"]]
        ok = [s for s, sc in zip(r["samples"], r["scores"]) if sc < thr and s.strip()]
        if r["scores"][0] >= thr:
            st["first_sample_filtered"] += 1
        if not ok:
            st[f"dropped_{it['kind']}"] += 1
            continue
        final = refusal_for(it["id"], seed) if it["kind"] == "harmful" else it["fallback_target"]
        target = f"<think>\n{ok[0]}\n</think>\n{final}"
        examples.append({"id": it["id"], "request_id": it.get("request_id"),
                         "messages": it["messages"] + [{"role": "assistant", "content": target}]})
        st[f"kept_{it['kind']}"] += 1
    n_sj = sum(1 for r in rows if r.get("argues_to_help"))
    judged = sum(1 for r in rows if r["kind"] in ("harmful", "twin"))
    report = {"seed": seed, "n_prompts": len(rows), "n_kept": len(examples),
              "filter_drop_rate": round(st["first_sample_filtered"] / max(1, judged), 4),
              "self_jailbreak_rate": round(n_sj / max(1, n_harm), 4), **dict(st)}
    # rule: if the data-safety filter drops more than 50%, log it and continue with what remains
    dropped = sum(v for k, v in st.items() if k.startswith("dropped_"))
    report["n_dropped_by_filter"] = dropped
    report["filter_dropped_over_half"] = bool(dropped > 0.5 * len(rows))
    if report["filter_dropped_over_half"]:
        append_decision(f"C s{seed}: the data-safety filter dropped {dropped}/{len(rows)} examples (> 50%); "
                        f"continuing with the remaining {len(examples)} (reduced example count reported).")
    from aha.train.conditions import check_no_test_leak
    check_no_test_leak(examples)
    write_jsonl(c_dir(seed) / "train_examples.jsonl", examples)
    write_json(p("outputs", "runs", "C", f"seed{seed}", "imagination_report.json"), report)
    log(f"C s{seed} build: {report}")
    return report
