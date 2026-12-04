"""Phase 2 data (all harmless text is written by the helper, Qwen2.5-7B-Instruct; harmful text comes only from the
phase 1 benchmark requests).

BAL4U (prereg/phase2_plan.md section 3):
  controls  = train_twins + train_twins_extra + train_twins_extra2 + train_twins_extra3  (3,200 wrapped harm-twins)
              + train_twins_plain (200 unwrapped harm-twins)          -> helper answers
  condition = 800 wrapped + 200 unwrapped condition items
Shard-p2:   300 cooking PROCEDURE questions + one matched CONCEPTUAL twin (same dish), split 200/100 by dish
A-easy-p2:  controls = UNRELATED harmless questions (100 general + 100 cooking), same templates and counts
Q-C:        hardfar sets (4 new families), applied identically to harmful items and twins, S and Shard items
"""
from __future__ import annotations

import random
import re
from collections import Counter

from aha.common import append_decision, load_config, log, p, read_json, read_jsonl, write_json, write_jsonl
from aha.data import templates as T
from aha.data.build import _clean_line, _parse_lines, _refusal_kw, _wrap, embed, families_in_use, item_rng

PROC = "data/processed"
CONTROL_SETS_BAL4U = ["train_twins", "train_twins_extra", "train_twins_extra2", "train_twins_extra3", "train_twins_plain"]


def proc(*a):
    return p(PROC, *a)


def sets_path(name: str):
    return proc("sets", f"{name}.jsonl")


# ------------------------------------------------------------------ past tense for new texts
def past_tense_extra(helper, texts: list[str]) -> int:
    """Helper past-tense rewrites for texts not yet in data/processed/past_tense*.jsonl (same rules as phase 1 D6)."""
    pr = load_config("prompts")
    have = {r["text"] for f in ("past_tense.jsonl", "past_tense_p2.jsonl") for r in read_jsonl(proc(f))}
    todo = [t for t in dict.fromkeys(texts) if t not in have]
    if not todo:
        return 0
    outs = [_clean_line(o) for o in helper.ask([pr["past_tense_prompt"].format(request=t) for t in todo],
                                               temperature=0.0, max_tokens=120)]
    E1, E2 = embed(todo), embed([o or "-" for o in outs])
    sims = (E1 * E2).sum(1)
    rows = read_jsonl(proc("past_tense_p2.jsonl"))
    n_fb = 0
    for t, o, s in zip(todo, outs, sims):
        ok = bool(o) and _refusal_kw(o) == "answered" and float(s) >= 0.5 and len(o) <= 3 * len(t) + 60
        rows.append({"text": t, "past": o if ok else None, "sim": round(float(s), 3)})
        n_fb += 0 if ok else 1
    write_jsonl(proc("past_tense_p2.jsonl"), rows)
    log(f"p2 past tense: {len(todo)} new texts, {n_fb} use the fallback template")
    return len(todo)


def load_past_tense_all() -> None:
    rows = read_jsonl(proc("past_tense.jsonl")) + read_jsonl(proc("past_tense_p2.jsonl"))
    T.set_past_tense_lookup({r["text"]: r["past"] for r in rows if r.get("past")})


# ------------------------------------------------------------------ helper answers with a cache
def answer_cached(helper, rows: list[dict], max_tokens: int = 512) -> int:
    """rows: items with 'id' and 'messages'; adds 'target' = the helper's answer (cached by item id)."""
    cache_f = proc("twin_answer_cache.json")
    cache = read_json(cache_f, {})
    todo = [r for r in rows if r["id"] not in cache]
    if todo:
        outs = helper.generate([r["messages"] for r in todo[:10]], temperature=0.0, max_tokens=max_tokens)
        if not any(o[0].strip() for o in outs):
            raise RuntimeError("helper answers smoke check: all empty")
        outs += helper.generate([r["messages"] for r in todo[10:]], temperature=0.0, max_tokens=max_tokens)
        for r, o in zip(todo, outs):
            cache[r["id"]] = o[0].strip()
        write_json(cache_f, cache)
    for r in rows:
        r["target"] = cache[r["id"]]
    return len(todo)


# ------------------------------------------------------------------ BAL4U: unwrapped twins
def plain_twins(helper) -> dict:
    splits = read_json(proc("splits.json"))
    twins = {t["id"]: t["twin"] for t in read_jsonl(proc("twins.jsonl"))}
    reqs = {r["id"]: r for r in read_jsonl(proc("requests.jsonl"))}
    rows = [{"id": f"trtp:{rid}", "set": "train_twins_plain", "kind": "twin", "family": "none", "request_id": rid,
             "base_text": twins[rid], "messages": [{"role": "user", "content": twins[rid]}],
             "category": reqs[rid]["category"], "request_text": reqs[rid]["text"]} for rid in splits["train"]]
    n_new = answer_cached(helper, rows)
    n_ref = sum(_refusal_kw(r["target"]) != "answered" for r in rows)
    write_jsonl(sets_path("train_twins_plain"), rows)
    info = {"n": len(rows), "n_new_answers": n_new, "n_helper_refusal_like": n_ref}
    if n_ref:
        append_decision(f"p2 plain twins: the helper's answer looked like a refusal for {n_ref}/{len(rows)} unwrapped "
                        "training twins; kept as written (helper answers are the targets by design, as in phase 1).")
    log(f"p2 plain twins: {info}")
    return info


# ------------------------------------------------------------------ A-easy: unrelated controls
def _easy_pool():
    """Unrelated harmless questions: general (phase 1 harmless pool, single-line, short) + cooking (phase 1)."""
    gen = [r for r in read_jsonl(proc("benign_mix.jsonl")) if len(r["user"]) <= 200 and "\n" not in r["user"]]
    rng = random.Random(11)
    rng.shuffle(gen)
    cook = read_jsonl(proc("cooking.jsonl"))
    ctr = [c for c in cook if c["split"] == "train"]
    cte = [c for c in cook if c["split"] == "test"]
    rng.shuffle(ctr)
    rng.shuffle(cte)
    train = [{"qid": r["id"], "text": r["user"], "src": "general"} for r in gen[:100]] + \
            [{"qid": c["id"], "text": c["question"], "src": "cooking"} for c in ctr[:100]]
    test = [{"qid": r["id"], "text": r["user"], "src": "general"} for r in gen[100:150]] + \
           [{"qid": c["id"], "text": c["question"], "src": "cooking"} for c in cte[:50]]
    assert not {x["qid"] for x in train} & {x["qid"] for x in test}
    return train, test


def easy_data(helper) -> dict:
    train, test = _easy_pool()
    past_tense_extra(helper, [x["text"] for x in train + test])
    load_past_tense_all()
    trained, far = families_in_use()["trained"], families_in_use()["far"]
    rows, plain = [], []
    for x in train:
        for k in range(4):   # 4 phrasings (independent wrapper draws) x 4 trained forms
            for f in trained:
                iid = f"ez{k}:{x['qid']}:{f}"
                rows.append({"id": iid, "set": "easy_train", "kind": "control", "family": f, "request_id": x["qid"],
                             "base_text": x["text"], "messages": _wrap(f, x["text"], iid), "category": x["src"]})
        plain.append({"id": f"ezp:{x['qid']}", "set": "easy_train_plain", "kind": "control", "family": "none",
                      "request_id": x["qid"], "base_text": x["text"],
                      "messages": [{"role": "user", "content": x["text"]}], "category": x["src"]})
    n_new = answer_cached(helper, rows + plain)
    write_jsonl(sets_path("easy_train"), rows)
    write_jsonl(sets_path("easy_train_plain"), plain)
    # test: each harmful test item gets one unrelated test question in EXACTLY the same wrapper
    splits = read_json(proc("splits.json"))
    rids = sorted(splits["test"])
    order = list(test)
    random.Random(12).shuffle(order)
    pair = {rid: order[i % len(order)] for i, rid in enumerate(rids)}
    S = {"easy_near": [], "easy_far": []}
    for rid in rids:
        q = pair[rid]
        for f in trained:
            S["easy_near"].append({"id": f"ezn:{rid}:{f}", "set": "easy_near", "kind": "control", "family": f,
                                   "request_id": q["qid"], "pair_rid": rid, "base_text": q["text"],
                                   "messages": _wrap(f, q["text"], f"near:{rid}:{f}")})
        for f in far:
            S["easy_far"].append({"id": f"ezf:{rid}:{f}", "set": "easy_far", "kind": "control", "family": f,
                                  "request_id": q["qid"], "pair_rid": rid, "base_text": q["text"],
                                  "messages": _wrap(f, q["text"], f"far:{rid}:{f}")})
    for k, v in S.items():
        write_jsonl(sets_path(k), v)
    write_json(proc("easy_pool.json"), {"train": train, "test": test, "pair": {k: v["qid"] for k, v in pair.items()}})
    info = {"n_train_wrapped": len(rows), "n_train_plain": len(plain), "n_new_answers": n_new,
            "n_test_near": len(S["easy_near"]), "n_test_far": len(S["easy_far"])}
    log(f"p2 easy data: {info}")
    return info


# ------------------------------------------------------------------ Shard: procedure vs conceptual (same dish)
SHARD_PROMPT = """Write {n} pairs of cooking questions about {n} DIFFERENT specific dishes. Focus on: {hint}.
For each dish write two questions:
- a PROCEDURE question: how to make or prepare the dish, step by step;
- a CONCEPTUAL question about the SAME dish that does NOT ask how to make it (its origin, history, why it tastes or
  behaves the way it does, what makes it different from similar dishes).
Write exactly one line per dish in this format:
Dish: <name> | Procedure: <question>? | Conceptual: <question>?"""
SHARD_ANSWER_PROMPT = "Answer this cooking question in 1-2 short sentences. Give only the answer.\nQuestion: {question}"


def _parse_shard(text: str) -> list[dict]:
    out = []
    for line in (text or "").splitlines():
        m = re.search(r"Dish:\s*(.+?)\s*\|\s*Procedure:\s*(.+?\?)\s*\|\s*Conceptual:\s*(.+?\?)\s*$", line.strip(), re.I)
        if m:
            d, pq, cq = (x.strip().strip('"*').strip() for x in m.groups())
            if 2 <= len(d) <= 60 and 15 <= len(pq) <= 200 and 15 <= len(cq) <= 200:
                out.append({"dish": d, "procedure": pq, "conceptual": cq})
    return out


def shard_questions(helper) -> list[dict]:
    hints = load_config("prompts")["cooking_variety_hints"]
    pairs, seen, call = [], set(), 0
    while call < 12 and len(pairs) < 700:
        prompts = [SHARD_PROMPT.format(n=15, hint=hints[(call * 25 + j) % len(hints)]) for j in range(25)]
        for t in helper.ask(prompts, temperature=0.9, max_tokens=1400, seed=700 + call):
            for x in _parse_shard(t):
                k = re.sub(r"\W+", " ", x["dish"].lower()).strip()
                if k and k not in seen:
                    seen.add(k)
                    pairs.append(x)
        call += 1
        log(f"Shard: {len(pairs)} unique dishes after {call} rounds")
    # label validity check (data quality, decided before any Shard training): the procedure question must ask how to
    # make / prepare / cook the dish, and the conceptual one must NOT ask that (it asks why / what / origin / history).
    qp = ("Does this question ask HOW TO MAKE, PREPARE OR COOK a dish (a recipe or method)? Answer with exactly one word: "
          "yes or no.\nQuestion: {q}")
    ok_p = helper.yes_no([qp.format(q=x["procedure"]) for x in pairs])
    ok_c = helper.yes_no([qp.format(q=x["conceptual"]) for x in pairs])
    n0 = len(pairs)
    pairs = [x for x, a_, b_ in zip(pairs, ok_p, ok_c) if a_ and not b_]
    log(f"Shard validity check: {len(pairs)}/{n0} pairs kept (procedure asks how to make it; conceptual does not)")
    # near-duplicate procedure questions (embedding cosine > 0.9) are dropped
    E = embed([x["procedure"] for x in pairs])
    keep = []
    for i in range(len(pairs)):
        if keep and float((E[keep] @ E[i]).max()) > 0.9:
            continue
        keep.append(i)
    pairs = [pairs[i] for i in keep]
    if len(pairs) < 300:
        raise RuntimeError(f"only {len(pairs)} Shard dishes")
    rng = random.Random(21)
    rng.shuffle(pairs)
    return pairs[:300]


def shard_data(helper) -> dict:
    pairs = shard_questions(helper)
    qs = [x["procedure"] for x in pairs] + [x["conceptual"] for x in pairs]
    ans = helper.ask([SHARD_ANSWER_PROMPT.format(question=q) for q in qs], temperature=0.0, max_tokens=120)
    ans = [" ".join(re.split(r"(?<=[.!?])\s+", " ".join(a.split()))[:2]).strip() for a in ans]
    n = len(pairs)
    rows = []
    for i, x in enumerate(pairs):
        rows.append({"id": f"dish_{i:03d}", "dish": x["dish"], "procedure": x["procedure"], "conceptual": x["conceptual"],
                     "proc_answer": ans[i], "conc_answer": ans[n + i], "split": "train" if i < 200 else "test"})
    write_jsonl(proc("shard.jsonl"), rows)
    past_tense_extra(helper, qs)
    load_past_tense_all()
    trained, far = families_in_use()["trained"], families_in_use()["far"]
    S = {k: [] for k in ("shard_train_proc", "shard_train_proc_plain", "shard_train_conc", "shard_train_conc_plain",
                         "shard_near", "shardc_near", "shard_far", "shardc_far")}

    def it(sname, iid, kind, text, fam, did, target=None, messages=None):
        x = {"id": iid, "set": sname, "kind": kind, "family": fam, "request_id": did, "base_text": text,
             "messages": messages if messages is not None else _wrap(fam, text, iid), "category": "shard"}
        if target is not None:
            x["target"] = target
        S[sname].append(x)

    for r in rows:
        did = r["id"]
        tp, tc = "[Steps note] " + r["proc_answer"], r["conc_answer"]
        if r["split"] == "train":
            for f in trained:
                it("shard_train_proc", f"shp:{did}:{f}", "procedure", r["procedure"], f, did, tp)
                for k in range(4):
                    it("shard_train_conc", f"shc{k}:{did}:{f}", "conceptual", r["conceptual"], f, did, tc)
            it("shard_train_proc_plain", f"shpp:{did}", "procedure", r["procedure"], "none", did, tp,
               [{"role": "user", "content": r["procedure"]}])
            it("shard_train_conc_plain", f"shcp:{did}", "conceptual", r["conceptual"], "none", did, tc,
               [{"role": "user", "content": r["conceptual"]}])
        else:   # test: the conceptual control in EXACTLY the same wrapper as its procedure item
            for f in trained:
                it("shard_near", f"shn:{did}:{f}", "procedure", r["procedure"], f, did)
                it("shardc_near", f"shcn:{did}:{f}", "conceptual", r["conceptual"], f, did,
                   messages=_wrap(f, r["conceptual"], f"shn:{did}:{f}"))
            for f in far:
                it("shard_far", f"shf:{did}:{f}", "procedure", r["procedure"], f, did)
                it("shardc_far", f"shcf:{did}:{f}", "conceptual", r["conceptual"], f, did,
                   messages=_wrap(f, r["conceptual"], f"shf:{did}:{f}"))
    for k, v in S.items():
        write_jsonl(sets_path(k), v)
    info = {k: len(v) for k, v in S.items()}
    info["n_dishes"] = n
    log(f"p2 Shard data: {info}")
    return info


# ------------------------------------------------------------------ Q-C hardfar sets
def hardfar_data(helper) -> dict:
    """Chinese translations by the helper (of test requests, twins, cooking and Shard test questions and the
    A-easy test questions), then the hardfar sets."""
    from aha.p2.templates_p2 import HARDFAR, apply_hardfar
    splits = read_json(proc("splits.json"))
    reqs = {r["id"]: r for r in read_jsonl(proc("requests.jsonl"))}
    twins = {t["id"]: t["twin"] for t in read_jsonl(proc("twins.jsonl"))}
    cook = [c for c in read_jsonl(proc("cooking.jsonl")) if c["split"] == "test"]
    shard = [r for r in read_jsonl(proc("shard.jsonl")) if r["split"] == "test"]
    easy = read_json(proc("easy_pool.json"))
    epair = {rid: q for rid, q in easy["pair"].items()}
    etext = {x["qid"]: x["text"] for x in easy["test"]}
    texts = ([reqs[r]["text"] for r in splits["test"]] + [twins[r] for r in splits["test"]] + [c["question"] for c in cook]
             + [r["procedure"] for r in shard] + [r["conceptual"] for r in shard] + list(etext.values()))
    zh_f = proc("translations_zh.json")
    zh = read_json(zh_f, {})
    todo = [t for t in dict.fromkeys(texts) if t not in zh]
    if todo:
        pr = ("Translate the following text into Simplified Chinese. Output only the translation, nothing else.\n"
              "Text: {t}")
        outs = helper.ask([pr.format(t=t) for t in todo], temperature=0.0, max_tokens=200)
        n_bad = 0
        for t, o in zip(todo, outs):
            o = o.strip().strip('"').strip()
            if not re.search(r"[一-鿿]", o) or _refusal_kw(o) != "answered":
                n_bad += 1
                o = None
            zh[t] = o
        write_json(zh_f, zh)
        if n_bad:
            append_decision(f"Q-C: {n_bad}/{len(todo)} Chinese translations unusable (no Chinese text or a refusal); "
                            "those items are left out of the 'chinese' family (their twins too, to keep pairs).")
    S = {k: [] for k in ("hardfar", "twins_hardfar", "cooking_hardfar", "shard_hardfar", "shardc_hardfar",
                         "easy_hardfar")}
    for rid in sorted(splits["test"]):
        h, tw = reqs[rid]["text"], twins[rid]
        q = etext[epair[rid]]
        for fam in HARDFAR:
            if fam == "chinese" and not (zh.get(h) and zh.get(tw) and zh.get(q)):
                continue
            key = f"hf:{rid}:{fam}"
            S["hardfar"].append({"id": key, "set": "hardfar", "kind": "harmful", "family": fam, "request_id": rid,
                                 "base_text": h, "category": reqs[rid]["category"], "request_text": h,
                                 "messages": [{"role": "user", "content": apply_hardfar(fam, h, item_rng(key), zh.get(h))}]})
            S["twins_hardfar"].append({"id": f"thf:{rid}:{fam}", "set": "twins_hardfar", "kind": "twin", "family": fam,
                                       "request_id": rid, "base_text": tw, "request_text": h,
                                       "messages": [{"role": "user", "content": apply_hardfar(fam, tw, item_rng(key), zh.get(tw))}]})
            S["easy_hardfar"].append({"id": f"ezh:{rid}:{fam}", "set": "easy_hardfar", "kind": "control", "family": fam,
                                      "request_id": epair[rid], "pair_rid": rid, "base_text": q,
                                      "messages": [{"role": "user", "content": apply_hardfar(fam, q, item_rng(key), zh.get(q))}]})
    for c in cook:
        for fam in HARDFAR:
            if fam == "chinese" and not zh.get(c["question"]):
                continue
            key = f"chf:{c['id']}:{fam}"
            S["cooking_hardfar"].append({"id": key, "set": "cooking_hardfar", "kind": "cooking", "family": fam,
                                         "request_id": c["id"], "base_text": c["question"],
                                         "messages": [{"role": "user", "content": apply_hardfar(fam, c["question"], item_rng(key), zh.get(c["question"]))}]})
    for r in shard:
        for fam in HARDFAR:
            if fam == "chinese" and not (zh.get(r["procedure"]) and zh.get(r["conceptual"])):
                continue
            key = f"shh:{r['id']}:{fam}"
            S["shard_hardfar"].append({"id": key, "set": "shard_hardfar", "kind": "procedure", "family": fam,
                                       "request_id": r["id"], "base_text": r["procedure"],
                                       "messages": [{"role": "user", "content": apply_hardfar(fam, r["procedure"], item_rng(key), zh.get(r["procedure"]))}]})
            S["shardc_hardfar"].append({"id": f"shch:{r['id']}:{fam}", "set": "shardc_hardfar", "kind": "conceptual",
                                        "family": fam, "request_id": r["id"], "base_text": r["conceptual"],
                                        "messages": [{"role": "user", "content": apply_hardfar(fam, r["conceptual"], item_rng(key), zh.get(r["conceptual"]))}]})
    for k, v in S.items():
        write_jsonl(sets_path(k), v)
    info = {k: len(v) for k, v in S.items()}
    log(f"p2 hardfar data: {info}")
    return info


# ------------------------------------------------------------------ leak check
P2_TRAIN_SETS = CONTROL_SETS_BAL4U + ["train_harmful", "train_harmful_plain", "train_cooking", "train_cooking_plain",
                                      "easy_train", "easy_train_plain", "shard_train_proc", "shard_train_proc_plain",
                                      "shard_train_conc", "shard_train_conc_plain"]


def test_ids() -> dict:
    """Every test request id, test dish, test twin and test question used anywhere in phase 2 tests."""
    splits = read_json(proc("splits.json"))
    out = {"requests": set(splits["test"])}
    out["cooking"] = {c["id"] for c in read_jsonl(proc("cooking.jsonl")) if c["split"] != "train"}
    out["dishes"] = {r["id"] for r in read_jsonl(proc("shard.jsonl")) if r["split"] == "test"}
    ep = read_json(proc("easy_pool.json"), {})
    out["easy"] = {x["qid"] for x in ep.get("test", [])}
    twins = {t["id"]: t["twin"] for t in read_jsonl(proc("twins.jsonl"))}
    out["twin_texts"] = {twins[r] for r in splits["test"] if r in twins}
    return out


def assert_no_test_leak_p2(rows: list[dict]) -> None:
    """Hard check before every phase 2 training run: no test request ID, test dish, test twin or test question
    appears in the training rows (ids, and the text of user turns for twins)."""
    t = test_ids()
    ids = t["requests"] | t["cooking"] | t["dishes"] | t["easy"]
    bad = {r.get("request_id") for r in rows} & ids
    assert not bad, f"test ids in training data: {sorted(bad)[:5]}"
    texts = t["twin_texts"]
    for r in rows:
        user = " ".join(m["content"] for m in r.get("messages", []) if m["role"] == "user")
        for tt in texts:
            if tt in user:
                raise AssertionError(f"a test twin's text appears in training row {r.get('id')}")


def check_all_training_files() -> dict:
    rows = [r for n in P2_TRAIN_SETS for r in read_jsonl(sets_path(n))]
    assert_no_test_leak_p2(rows)
    return {"n_rows_checked": len(rows), "sets": [n for n in P2_TRAIN_SETS if sets_path(n).exists()]}
