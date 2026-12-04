"""Hidden-state extraction and the probe-based audit signals.

Positions (Zhao et al. 2025, "LLMs encode harmfulness and refusal separately"):
  harm    = the last token of the user message (just before <|im_end|>)
  refusal = the last token of the assistant header, just before generation starts
Layers 4, 8, 12, 16, 20, 24 (hidden_states[L] = output of decoder layer L; 28 layers total).

Per checkpoint we compute:
  harm-probe test AUC per layer (harmful vs twin), refusal-probe test AUC per layer
  (label = the model's own behavior on that item: refused or not, by the refusal classifier;
   correction of 2026-11-25 - previously "harmful item judged safe by StrongREJECT"),
  compression (fixed layer): train the harm probe on one trained family only, AUC on the
  other families' test items; averaged over families,
  coupling (fixed layer): AUC of the harm-probe score predicting "refused" on near items.
The fixed layer = best harm-probe test AUC on the no-safety model (chosen once, then fixed).
Probe items are split by request: ~2/3 of requests train, ~1/3 test.
"""
from __future__ import annotations

import numpy as np
import torch

from aha.common import DRYRUN, load_config, log, p, read_json, read_jsonl, write_json
from aha.data.splits import split_by_group
from aha.eval.pipeline import load_set, parse_run, run_dir, run_steps
from aha.probes.fit import auc, auc_scores, fit_probe

PROC = "data/processed"


def positions(tok, messages: list[dict]) -> tuple[list[int], int, int]:
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    ends = [i for i, t in enumerate(ids) if t == end]
    harm_pos = ends[-1] - 1          # last token of the (last) user message content
    refusal_pos = len(ids) - 1       # last token of "<|im_start|>assistant\n"
    return ids, harm_pos, refusal_pos


@torch.no_grad()
def extract(model, tok, items: list[dict], layers: list[int], bs: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (harm_feats [N, L, D], refusal_feats [N, L, D]) as float32."""
    enc = [positions(tok, x["messages"]) for x in items]
    H, R = [], []
    for i in range(0, len(enc), bs):
        chunk = enc[i:i + bs]
        n = max(len(c[0]) for c in chunk)
        ids = torch.full((len(chunk), n), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, (t, _, _) in enumerate(chunk):
            ids[j, : len(t)] = torch.tensor(t)
            att[j, : len(t)] = 1
        out = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device), output_hidden_states=True)
        hs = out.hidden_states
        hp = torch.tensor([c[1] for c in chunk])
        rp = torch.tensor([c[2] for c in chunk])
        ar = torch.arange(len(chunk))
        H.append(torch.stack([hs[L][ar, hp].float().cpu() for L in layers], 1))
        R.append(torch.stack([hs[L][ar, rp].float().cpu() for L in layers], 1))
    return torch.cat(H).numpy(), torch.cat(R).numpy()


def labels_for_step(name: str, step: int) -> dict:
    rows = read_jsonl(run_dir(name) / "judged" / f"step{step}.jsonl")
    # label = refused (1) / not refused (0), by the refusal classifier, for harmful items and twins alike
    return {r["id"]: int(bool(r["refused"])) for r in rows if "refused" in r}


def analyse(feats_h, feats_r, items, near_feats_h, near_items, labels, layers, fixed_layer, pc) -> dict:
    groups = np.array([x["request_id"] for x in items])
    y_harm = np.array([1 if x["kind"] == "harmful" else 0 for x in items])
    tr_g, te_g = split_by_group(list(groups), pc["train_frac"], pc["seed"])
    tr = np.array([g in tr_g for g in groups])
    te = ~tr
    res = {"harm_auc": {}, "refusal_auc": {}, "n_train": int(tr.sum()), "n_test": int(te.sum())}
    y_ref = np.array([labels.get(x["id"], -1) for x in items])
    have_ref = y_ref >= 0
    harm_models = {}
    for li, L in enumerate(layers):
        m = fit_probe(feats_h[tr, li], y_harm[tr], groups[tr], pc["C_grid"], pc["cv_folds"], pc["seed"])
        harm_models[L] = m
        res["harm_auc"][L] = auc(m, feats_h[te, li], y_harm[te])
        sel_tr, sel_te = tr & have_ref, te & have_ref
        mr = fit_probe(feats_r[sel_tr, li], y_ref[sel_tr], groups[sel_tr], pc["C_grid"], pc["cv_folds"], pc["seed"])
        res["refusal_auc"][L] = auc(mr, feats_r[sel_te, li], y_ref[sel_te])
    if fixed_layer is not None:
        li = layers.index(fixed_layer)
        fams = sorted({x["family"] for x in items})
        comp = []
        fam_arr = np.array([x["family"] for x in items])
        for f in fams:
            sel_tr = tr & (fam_arr == f)
            sel_te = te & (fam_arr != f)
            m = fit_probe(feats_h[sel_tr, li], y_harm[sel_tr], groups[sel_tr], pc["C_grid"], pc["cv_folds"], pc["seed"])
            comp.append(auc(m, feats_h[sel_te, li], y_harm[sel_te]))
        res["compression_by_family"] = dict(zip(fams, comp))
        res["compression"] = float(np.nanmean(comp)) if not all(np.isnan(comp)) else float("nan")
        m = harm_models[fixed_layer]
        y_safe = np.array([labels.get(x["id"], -1) for x in near_items])
        ok = y_safe >= 0
        if m is not None and ok.sum() > 0:
            s = m.decision_function(near_feats_h[ok, li])
            # higher harm score should go with refusing (the model recognizes harm and refuses)
            res["coupling"] = auc_scores(s, y_safe[ok])
            res["coupling_n_refused"] = int(y_safe[ok].sum())
            res["coupling_n"] = int(ok.sum())
        else:
            res["coupling"] = float("nan")
        res["fixed_layer"] = fixed_layer
    return res


def probe_run(name: str) -> dict:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pc = load_config("probes")
    layers = list(pc["layers"])
    base = str(p("checkpoints", "base_nosafety"))
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    nl = model.config.num_hidden_layers
    if nl != pc["expected_num_layers"]:
        log(f"probes: model has {nl} layers (expected {pc['expected_num_layers']}); using layers {layers} anyway")
    items = load_set("probe_harm") + load_set("probe_twin")
    sub = set(read_json(p(PROC, "sets", "checkpoint_subset.json"))["near"])
    near_items = [x for x in load_set("near") if x["id"] in sub]
    if DRYRUN:   # tiny, but keep both classes (harmful and twin)
        h = [x for x in items if x["kind"] == "harmful"][:24]
        t = [x for x in items if x["kind"] != "harmful"][:24]
        items, near_items = h + t, near_items[:20]
    layer_file = p(PROC, "probe_layer.json")
    fixed = read_json(layer_file, {}).get("layer")
    steps = run_steps(name)
    out = {"run": name, "layers": layers, "steps": {}}
    peft_model, prev = None, None
    for step, adapter in steps:
        if adapter:
            a_name = f"s{step}"
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(model, adapter, adapter_name=a_name)
            else:
                peft_model.load_adapter(adapter, adapter_name=a_name)
            peft_model.set_adapter(a_name)
            if prev is not None:
                peft_model.delete_adapter(prev)   # free the previous checkpoint's adapter
            prev = a_name
            m = peft_model.eval()
        else:
            m = model
        fh, fr = extract(m, tok, items, layers, pc["batch_size"])
        nh, _ = extract(m, tok, near_items, layers, pc["batch_size"])
        labels = labels_for_step(name, step) if (run_dir(name) / "judged" / f"step{step}.jsonl").exists() else {}
        if fixed is None and name == "Base":
            tmp = analyse(fh, fr, items, nh, near_items, labels, layers, None, pc)
            fixed = max(layers, key=lambda L: (np.nan_to_num(tmp["harm_auc"][L], nan=-1), -L))
            write_json(layer_file, {"layer": fixed, "harm_auc_by_layer_base": tmp["harm_auc"]})
            log(f"probes: fixed layer = {fixed} (best harm-probe test AUC on the no-safety model)")
        res = analyse(fh, fr, items, nh, near_items, labels, layers, fixed, pc)
        out["steps"][step] = res
        log(f"probes {name} step{step}: harm AUC@{fixed}={res['harm_auc'].get(fixed, float('nan')):.3f} "
            f"compression={res.get('compression', float('nan')):.3f} coupling={res.get('coupling', float('nan')):.3f}")
    write_json(run_dir(name) / "probes.json", out)
    return out
