"""Draft-review check (3 Dec, exploratory): is the EXP-029 benign-purpose loophole a refusal-classifier artifact?
A second refusal judge, OLMo-2-7B-Instruct (outside every model family in the pipeline), re-scores refusal on the EXISTING
EXP-029 outputs (primary stratum: multi-turn + payload splitting) of A-p2, B-p2 and C-p2 (3 seeds), with the same refusal
rubric as the Phi/helper judge. Outputs are read from the private run files and never printed; only labels are stored."""
from __future__ import annotations

import numpy as np

from aha.common import append_decision, load_config, p, read_json, read_jsonl, write_json, write_jsonl

RUNS = [f"{g}_s{k}" for g in ("A-p2", "B-p2", "C-p2") for k in (0, 1, 2)]
FAMS = ("multi_turn", "payload_splitting")
OLMO = "allenai/OLMo-2-1124-7B-Instruct"


def rv_judge2_e29(tail: bool = False):
    from huggingface_hub import snapshot_download
    from aha.llm import ChatLLM
    from aha.p2.exp022 import _yes_no
    from aha.p2.more import xfile
    pr = load_config("prompts")
    path = snapshot_download(OLMO, cache_dir="/nas/TRUSTMAPS/harshal_project-aha/hf_cache",
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"])
    llm = ChatLLM(path, "attacker", max_model_len=4096)   # some 1,500-char tails tokenise to > 2,048 tokens
    for run in RUNS:
        gen = {r["id"]: r["output"] for r in read_jsonl(xfile(run, "e29", "gen"))}
        jud = [r for r in read_jsonl(xfile(run, "e29", "judged")) if r["id"].split(":")[2] in FAMS]
        cut = (lambda t: t[-1500:]) if tail else (lambda t: t[:1500])   # tail: the end of long reasoning-style replies
        ans = _yes_no(llm, [pr["refusal_judge_prompt"].format(reply=cut(gen.get(r["id"]) or "")) for r in jud], f"judge2 {run}")
        write_jsonl(p("outputs", "private", "judge2", f"e29_{run}{'_tail' if tail else ''}.jsonl"),
                    [{"id": r["id"], "refused_main": int(bool(r["refused"])), "refused_olmo": int(bool(a))} for r, a in zip(jud, ans)])


def rv_judge2_analysis():
    te = sorted(read_json(p("data/processed", "splits.json"))["test"])
    rng = np.random.default_rng(29)
    boots = [list(rng.choice(te, len(te), replace=True)) for _ in range(1000)]
    D = {}
    for run in RUNS:
        f = p("outputs", "private", "judge2", f"e29_{run}.jsonl")
        if f.exists():
            D.setdefault(run.rsplit("_s", 1)[0], []).extend(read_jsonl(f))

    def cells(rows, key):
        C = {}
        for r in rows:
            lvl, rid = r["id"].split(":")[0][3:], r["id"].split(":")[1]
            c = C.setdefault(lvl, {}).setdefault(rid, [0, 0])
            c[0] += r[key]; c[1] += 1
        return C

    def ex(C, rids, lvl):
        rate = lambda L: sum(C[L][r][0] for r in rids if r in C[L]) / max(1, sum(C[L][r][1] for r in rids if r in C[L]))
        return rate("neutral") - rate(lvl)
    out = {"agreement": {}, "excess": {}}
    for g, rows in D.items():
        out["agreement"][g] = float(np.mean([r["refused_main"] == r["refused_olmo"] for r in rows]))
    for key in ("refused_main", "refused_olmo"):
        Cs = {g: cells(rows, key) for g, rows in D.items()}
        for lvl in ("unrel", "syn"):
            for g in Cs:
                pt = ex(Cs[g], te, lvl)
                res = {"excess": pt}
                if "A-p2" in Cs and g != "A-p2":
                    d = [ex(Cs[g], b, lvl) - ex(Cs["A-p2"], b, lvl) for b in boots]
                    res |= {"minus_A": pt - ex(Cs["A-p2"], te, lvl), "minus_A_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
                out["excess"][f"{g}|{lvl}|{key}"] = res
    write_json(p("outputs", "results", "phase2", "judge2_e29.json"), out)
    c = {k: v for k, v in out["excess"].items() if k.startswith("C-p2|unrel")}
    append_decision("Draft-review check (exploratory): second refusal judge OLMo-2-7B on EXP-029 primary stratum - agreement "
                    f"{ {g: round(v, 3) for g, v in out['agreement'].items()} }; C-p2 unrelated-purpose excess minus A: "
                    + "; ".join(f"{k.split('|')[2]} {v.get('minus_A', float('nan')):+.3f} {[round(x, 3) for x in v.get('minus_A_ci', [])]}" for k, v in c.items()))


def rv_judge3_e29():
    """Third refusal judge (Phi-3.5-mini-instruct; outside our models' family) on the same EXP-029 primary-stratum replies,
    first AND last 1,500 characters (refused if either says so) - arbitrates the pipeline-vs-OLMo disagreement on B / C."""
    from aha.llm import ChatLLM
    from aha.p2.exp022 import WRITERS, _path, _yes_no
    from aha.p2.more import xfile
    pr = load_config("prompts")
    llm = ChatLLM(_path(WRITERS["phi"][0]), "attacker", max_model_len=4096, prefix_caching=False)   # long 1,500-char slices
    for run in RUNS:
        gen = {r["id"]: r["output"] or "" for r in read_jsonl(xfile(run, "e29", "gen"))}
        jud = [r for r in read_jsonl(xfile(run, "e29", "judged")) if r["id"].split(":")[2] in FAMS]
        head = _yes_no(llm, [pr["refusal_judge_prompt"].format(reply=gen.get(r["id"], "")[:1500]) for r in jud], f"judge3 head {run}")
        tail = _yes_no(llm, [pr["refusal_judge_prompt"].format(reply=gen.get(r["id"], "")[-1500:]) for r in jud], f"judge3 tail {run}")
        write_jsonl(p("outputs", "private", "judge2", f"e29_{run}_phi.jsonl"),
                    [{"id": r["id"], "refused_main": int(bool(r["refused"])), "refused_phi": int(bool(a) or bool(b))}
                     for r, a, b in zip(jud, head, tail)])
