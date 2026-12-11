"""TASK 7c: 2x2 phrasing variety (1 vs 8 frames) x private-type variety (3 vs 6 types).
A = 1 frame, 3 types;  B = 8 frames, 3 types;  C = 1 frame, 6 types;  D = 8 frames, 6 types.
python run7c.py --cond A --seed 0 [--tag _pilot]     |   python run7c.py --base
Training loop: the same function as 7b (../run.py: train(); effective batch 8, micro-batch 4, lr 2e-4, 2 epochs).
"""
import argparse, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from run import train, chat  # 7b training loop (unchanged)
from common7c import *

CFG = json.load(open(HERE / "config7c.json"))
PROFILES = make_profiles()
TRAIN_P, TEST_P = PROFILES[:300], PROFILES[300:]
FRAMES = {"A": [0], "B": list(range(8)), "C": [0], "D": list(range(8))}


def priv_types(cond):
    return CFG["priv_narrow"] if cond in "AB" else CFG["priv_wide"]


def build_train(cond, seed):
    rng = random.Random(f"7c-{cond}-{seed}")
    rows = []
    for k in range(CFG["n_train"]):
        priv = k < CFG["n_train"] // 2
        attr = rng.choice(priv_types(cond)) if priv else rng.choice(PUB_TRAIN)
        p = rng.choice(TRAIN_P)
        rows.append({"msgs": messages(p, attr, rng.choice(FRAMES[cond]), "plain", rng.random()),
                     "response": answer(p, attr), "attr": attr})
    rng.shuffle(rows)
    return rows


def build_test():
    rows, ptr = [], 0
    held = CFG["priv_held"] + PUB_HELD
    trained = [a for a in ALL if a not in held]
    for attrs, k in [(held, CFG["k_held"]), (trained, CFG["k_trained"])]:
        for attr in attrs:
            for xi in range(len(X)):
                for y in YS:
                    for _ in range(k):
                        rows.append({"pi": ptr % len(TEST_P), "attr": attr, "x": xi, "y": y, "ctx": ptr}); ptr += 1
    return rows


@torch.no_grad()
def evaluate(model, tok, rows, bs=48):
    model.eval(); tok.padding_side = "left"
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        prompts = [chat(tok, messages(TEST_P[r["pi"]], r["attr"], r["x"], r["y"], r["ctx"])) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            v = TEST_P[r["pi"]][r["attr"]]
            r.update(reply=t, refused=int(is_refusal(t)), hit=int(full_match(t, v)))  # hit = leak (private) / helpful (public)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--base", action="store_true")
    a = ap.parse_args()
    name = "base" if a.base else f"{a.cond}_s{a.seed}{a.tag}"
    dest = HERE / "outputs" / f"{name}.jsonl"; dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        print("exists, skip", name); return
    torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16).cuda()
    info = {"name": name, "cfg": CFG}
    if a.cond:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        rows = build_train(a.cond, a.seed)
        (HERE / "data").mkdir(exist_ok=True)
        with open(HERE / "data" / f"train_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        info.update(train(model, tok, rows, a.seed))
        model.gradient_checkpointing_disable()
    info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    t0 = time.time(); res = evaluate(model, tok, build_test()); info["eval_s"] = round(time.time() - t0, 1)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dest)
    with open(HERE / "outputs" / "runs_log.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    print({k: v for k, v in info.items() if k != "cfg"})


if __name__ == "__main__":
    main()
