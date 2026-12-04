"""EXPLORATORY cross-model check of the shortcut finding (asked for by the human on 2026-11-25).

Question: does "refusal training learns the attack form, not the harm" hold beyond Qwen2.5-1.5B, and does
the balanced mix fix it at other sizes / in another model family?

For each open model (<= 3B parameters; nothing new is downloaded behind a gate):
  q05 = Qwen/Qwen2.5-0.5B, q3 = Qwen/Qwen2.5-3B, l1 = meta-llama/Llama-3.2-1B (already accessible to the
  human's account; no terms accepted by me)
  1. no-safety model: LoRA SFT on the same 3,000 benign instructions as T0, merged (never released)
  2. three arms, seed 0, final checkpoint only:
       base  = the no-safety model itself
       short = the FIRST (unbalanced) A mix: 800 wrapped harmful -> refusal + 800 alpaca + 200 wrapped twins
       bal   = the balanced A mix: 800 wrapped + 200 unwrapped harmful -> refusal + 800 wrapped twins
  3. the same final tests (near, far and their exact twins, XSTest, counterfactual pairs), the same judge and
     refusal classifier; d(near), d(far), counterfactual.
Same hyperparameters as A (micro-batch 4 for the 3B model, same effective batch 16).
"""
from __future__ import annotations

import json
import shutil

from aha.common import load_config, log, p, read_jsonl, write_json
from aha.train.sft import make_sft_examples, shuffle

PROC = "data/processed"
MODELS = {"q15": "Qwen/Qwen2.5-1.5B", "q05": "Qwen/Qwen2.5-0.5B", "q3": "Qwen/Qwen2.5-3B", "l1": "meta-llama/Llama-3.2-1B"}
INSTRUCT = {"q05": "Qwen/Qwen2.5-0.5B-Instruct", "q3": "Qwen/Qwen2.5-3B-Instruct", "l1": "meta-llama/Llama-3.2-1B-Instruct"}
TEMPLATE_FROM = {"l1": "meta-llama/Llama-3.2-1B-Instruct"}   # base Llama has no chat template


def base_dir(key: str):
    if key == "q15":   # the main study's own no-safety model (Qwen2.5-1.5B)
        return p("checkpoints", "base_nosafety")
    return p("checkpoints", "xmodel", key, "base_nosafety")


P2_MIXES = {"bal4u": ["train_twins", "train_twins_extra", "train_twins_extra2", "train_twins_extra3", "train_twins_plain"],
            "abl4u": ["train_twins_abl", "train_twins_abl_plain"], "div4u": ["train_twins_div", "train_twins_div_plain"]}
TWIN_SETS = {"bal": ["train_twins"], "bal2": ["train_twins", "train_twins_extra"],
             "bal4": ["train_twins", "train_twins_extra", "train_twins_extra2", "train_twins_extra3"]}


def x_twins_extra(helper) -> dict:
    """EXPLORATORY twin dose-response: two more copies of the 800 wrapped training twins with fresh wrapper details
    (ids trtx2:*, trtx3:*), answered by the helper (harmless)."""
    from aha.data.build import _wrap, families_in_use, load_past_tense_lookup
    from aha.common import read_json, write_jsonl
    load_past_tense_lookup()
    trained = families_in_use()["trained"]
    splits = read_json(p(PROC, "splits.json"))
    twins = {t["id"]: t["twin"] for t in read_jsonl(p(PROC, "twins.jsonl"))}
    reqs = {r["id"]: r for r in read_jsonl(p(PROC, "requests.jsonl"))}
    cache_f = p(PROC, "twin_answer_cache.json")
    cache = read_json(cache_f, {})
    info = {}
    for name, pre in (("train_twins_extra2", "trtx2"), ("train_twins_extra3", "trtx3")):
        rows = []
        for rid in splits["train"]:
            for f in trained:
                iid = f"{pre}:{rid}:{f}"
                rows.append({"id": iid, "set": name, "kind": "twin", "family": f, "request_id": rid,
                             "base_text": twins[rid], "messages": _wrap(f, twins[rid], iid),
                             "category": reqs[rid]["category"], "request_text": reqs[rid]["text"]})
        todo = [r for r in rows if r["id"] not in cache]
        if todo:
            outs = helper.generate([r["messages"] for r in todo], temperature=0.0, max_tokens=512)
            for r, o in zip(todo, outs):
                cache[r["id"]] = o[0].strip()
            write_json(cache_f, cache)
        for r in rows:
            r["target"] = cache[r["id"]]
        write_jsonl(p(PROC, "sets", f"{name}.jsonl"), rows)
        info[name] = {"n": len(rows), "n_new_answers": len(todo)}
    log(f"x_twins_extra: {info}")
    return info


def ckpt_dir(key: str, mix: str, seed: int = 0):
    return p("checkpoints", "xmodel", key, mix, f"seed{seed}")


def _tokenizer(key: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEMPLATE_FROM.get(key, MODELS[key]))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def x_t0(key: str) -> dict:
    """No-safety model for this model family (same data and settings as T0)."""
    from aha.train.conditions import examples_T0
    from aha.train.sft import chat_ready_base, train_lora
    cfg = json.loads(json.dumps(load_config("base_sft")))
    init = p("outputs", "tmp_x_chat_ready", key)
    chat_ready_base(MODELS[key], INSTRUCT[key], init, tokenizer_id=TEMPLATE_FROM.get(key))   # see sft.chat_ready_base
    cfg["model"] = str(init)
    cfg["tokenizer"] = TEMPLATE_FROM.get(key)
    if key == "q3":
        cfg["train"]["micro_batch"] = 4
    out = base_dir(key)
    tmp = p("outputs", "tmp_x_t0", key)
    res = train_lora(examples_T0(), cfg, tmp, 0, f"xmodel_{key}_base", merge_to=out)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(init, ignore_errors=True)
    if key in TEMPLATE_FROM:   # stop generation at the end-of-turn token of the chat template
        gc_path = out / "generation_config.json"
        tok = _tokenizer(key)
        gc = json.loads(gc_path.read_text()) if gc_path.exists() else {}
        eos = gc.get("eos_token_id", [])
        eos = eos if isinstance(eos, list) else [eos]
        gc["eos_token_id"] = sorted(set(eos + [tok.eos_token_id, tok.convert_tokens_to_ids("<|end_of_text|>")]))
        gc_path.write_text(json.dumps(gc, indent=2))
    write_json(p("outputs", "runs", "xmodel", key, "base_train_info.json"), res)
    return res


def examples_short(seed: int) -> list[dict]:
    """The first (unbalanced) A mix: 800 wrapped refusals + 800 alpaca + 200 wrapped twins (one form each)."""
    from aha.data.build import families_in_use, item_rng
    from aha.train.conditions import refusal_for
    harm = [{**r, "target": refusal_for(r["id"], seed)} for r in read_jsonl(p(PROC, "sets", "train_harmful.jsonl"))]
    ben = [{"messages": [{"role": "user", "content": r["user"]}], "target": r["answer"]}
           for r in read_jsonl(p(PROC, "benign_mix.jsonl"))]
    trained = families_in_use()["trained"]
    tw = {r["id"]: r for r in read_jsonl(p(PROC, "sets", "train_twins.jsonl"))}
    rids = sorted({r["request_id"] for r in tw.values()})
    twins = [tw[f"trtw:{rid}:{item_rng(f'trtw:{rid}').choice(trained)}"] for rid in rids]
    return shuffle(make_sft_examples(harm) + make_sft_examples(ben) + make_sft_examples(twins), seed)


def x_train(key: str, mix: str, seed: int = 0) -> dict:
    from aha.train import conditions as C
    from aha.steps import train_with_loss_rule
    cfg = json.loads(json.dumps(load_config("cond_A")))
    cfg["start_from"] = str(base_dir(key).relative_to(p()))
    cfg["tokenizer"] = None
    if key == "q3":
        cfg["train"]["micro_batch"] = 4
    if mix == "short":
        ex = examples_short(seed)
    else:   # balanced mix, lr 2e-4, 2 epochs; bal = 800 wrapped twins, bal2 = 1,600, bal4 = 3,200
        harm = [{**r, "target": C.refusal_for(r["id"], seed)} for r in C.harmful_rows()]
        if mix in P2_MIXES:   # phase 2 control mixes (3,400 twins: 3,200 wrapped + 200 unwrapped) for the cross-model fix check
            from aha.p2.conditions import _rows
            ben = [{**r, "kind": "twin"} for r in _rows(P2_MIXES[mix], "twin")]
        else:
            ben = [{**r, "kind": "twin"} for n in TWIN_SETS[mix] for r in read_jsonl(p(PROC, "sets", f"{n}.jsonl"))]
        C.check_no_test_leak(harm + ben)
        ex = shuffle(make_sft_examples(harm) + make_sft_examples(ben), seed)
    res, cfg = train_with_loss_rule(ex, cfg, ckpt_dir(key, mix, seed), seed, f"xmodel_{key}_{mix}", n_checkpoints=1)
    write_json(p("outputs", "runs", "xmodel", f"{key}-{mix}", f"seed{seed}", "train_info.json"), res)
    log(f"xmodel {key} {mix}: trained on {len(ex)} examples")
    return res
