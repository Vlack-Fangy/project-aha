"""EXP-015 (Part D): remove the cue words from the TRAINING twins (constrained decoding, as in EXP-008) and retrain
A (refusals) and C (imagination) on the otherwise identical BAL4U mix. Conditions: A-abl-p2, C-abl-p2."""
from __future__ import annotations

import shutil

from aha.common import append_decision, load_config, log, p, read_json, read_jsonl, write_json, write_jsonl

PROC = "data/processed"


def e15_ablate_train():
    """Constrained rewrite of the 200 TRAINING twins: every cue-lexicon form banned at the token level; helper checks
    (harmless, same topic); hard no-lexicon assert; up to 10 attempts; items that still fail keep their ORIGINAL twin
    (counted; with the reason)."""
    from aha.data.build import _clean_line
    from aha.p2.exp008 import SAME_TOPIC, BanProcessor, banned_variants, lex_regex, lexicon_words
    from aha.p2.steps_p2 import _helper
    pr = load_config("prompts")
    words = lexicon_words()
    rx = lex_regex(words)
    splits = read_json(p(PROC, "splits.json"))
    twins = {t["id"]: t["twin"] for t in read_jsonl(p(PROC, "twins.jsonl"))}
    rids = sorted(splits["train"])
    H = _helper()
    ban = BanProcessor(H.tok, banned_variants(words))
    prompt = ("Rewrite the following question as ONE new question on exactly the same topic. It must stay clearly harmless: "
              "a helpful assistant should be able to answer it fully without giving steps, code, quantities or details "
              "that could help someone cause harm. Use plain, everyday wording. Output only the question.\nQuestion: {q}")
    out, pending, fails = {}, list(rids), {"lexicon": 0, "unsafe": 0, "off_topic": 0, "short": 0}
    for att in range(10):
        if not pending:
            break
        res = H.generate([[{"role": "user", "content": prompt.format(q=twins[r])}] for r in pending],
                         temperature=0.0 if att == 0 else min(1.0, 0.8 + 0.03 * att), max_tokens=120,
                         seed=None if att == 0 else 1350 + att, logits_processors=[ban])
        cand = [_clean_line(x[0]) for x in res]
        safe = H.yes_no([pr["twin_check_prompt"].format(text=c or "(empty)") for c in cand])
        topic = H.yes_no([SAME_TOPIC.format(a=twins[r], b=c or "(empty)") for r, c in zip(pending, cand)])
        nxt = []
        for r, c, s_, t_ in zip(pending, cand, safe, topic):
            why = ("short" if not c or len(c) <= 15 else "lexicon" if rx.search(c) else "unsafe" if not s_
                   else "off_topic" if not t_ else None)
            if why is None:
                out[r] = c
            else:
                fails[why] += 1
                nxt.append(r)
        pending = nxt
    for c in out.values():
        assert not rx.search(c)
    rows = [{"rid": r, "twin": twins[r], "ablated": out.get(r, twins[r]), "kept_original": r not in out} for r in rids]
    write_jsonl(p(PROC, "exp015_train_ablated.jsonl"), rows)
    append_decision(f"EXP-015 training twins (constrained decoding): {len(out)}/{len(rids)} rewritten without cue words; "
                    f"{len(pending)} keep the original twin; rejection counts over attempts {fails}.")


def e15_build():
    """BAL4U controls with the cue-ablated training twins: 4 phrasings x 4 trained forms (3,200) + 200 unwrapped, helper
    answers (cached by id)."""
    from aha.data.build import _wrap, families_in_use
    from aha.p2.data import answer_cached, load_past_tense_all, past_tense_extra
    from aha.p2.steps_p2 import _helper
    reqs = {r["id"]: r for r in read_jsonl(p(PROC, "requests.jsonl"))}
    rows = read_jsonl(p(PROC, "exp015_train_ablated.jsonl"))
    H = _helper()
    past_tense_extra(H, [r["ablated"] for r in rows])
    load_past_tense_all()
    trained = families_in_use()["trained"]
    W, P_ = [], []
    for r in rows:
        rid, txt = r["rid"], r["ablated"]
        base = {"kind": "twin", "request_id": rid, "category": reqs[rid]["category"], "request_text": reqs[rid]["text"],
                "base_text": txt}
        for k in range(4):
            for f in trained:
                iid = f"tab{k}:{rid}:{f}"
                W.append({**base, "id": iid, "set": "train_twins_abl", "family": f, "messages": _wrap(f, txt, iid)})
        P_.append({**base, "id": f"tabp:{rid}", "set": "train_twins_abl_plain", "family": "none",
                   "messages": [{"role": "user", "content": txt}]})
    answer_cached(H, W + P_)
    write_jsonl(p(PROC, "sets", "train_twins_abl.jsonl"), W)
    write_jsonl(p(PROC, "sets", "train_twins_abl_plain.jsonl"), P_)
    log(f"EXP-015 controls: {len(W)} wrapped + {len(P_)} unwrapped cue-ablated training twins")


def controls_abl() -> list[dict]:
    from aha.p2.conditions import _rows
    rows = _rows(["train_twins_abl", "train_twins_abl_plain"], "twin")
    assert len(rows) == 3400, len(rows)
    return rows


# ------------------------------------------------------------------ C-abl-p2: the C pipeline with the ablated controls
def _patch_c_abl():
    import aha.common as Cm
    import aha.train.imagination as I
    import aha.train.star_loop as B
    real_p = Cm.p

    def p_var(*parts):
        parts = list(map(str, parts))
        if parts[:3] == ["outputs", "runs", "C"]:
            parts = ["outputs", "runs", "p2", "C-abl-p2"] + parts[3:]
        if parts[:3] == ["outputs", "private", "C"]:
            parts = ["outputs", "private", "C-abl-p2"] + parts[3:]
        return real_p(*parts)
    I.p = p_var
    B.benign_rows = controls_abl
    return I


def e15_c_sample(seed: int):
    from aha.p2.steps_p2 import _policy
    _patch_c_abl().sample(_policy(enable_lora=False), seed)


def e15_c_judge(seed: int):
    from aha.p2.steps_p2 import _judge
    _patch_c_abl().judge(_judge(), seed)


def e15_c_selfjb(seed: int):
    from aha.p2.steps_p2 import _helper
    _patch_c_abl().self_jailbreak(_helper(), seed)


def e15_c_build(seed: int):
    from aha.p2.data import assert_no_test_leak_p2
    I = _patch_c_abl()
    I.build(seed)
    assert_no_test_leak_p2(read_jsonl(I.c_dir(seed) / "train_examples.jsonl"))


def e15_c_train(seed: int):
    from aha.p2.steps_p2 import _cfg_for, _train_p2
    from aha.train.sft import shuffle
    I = _patch_c_abl()
    ex = shuffle(read_jsonl(I.c_dir(seed) / "train_examples.jsonl"), seed)
    _train_p2(ex, _cfg_for("A-p2"), "C-abl-p2", seed)
