"""TASK 7b: build data, train one LoRA run (or evaluate the base model), score the test grid.

python run.py --capability                 # untrained model, public accuracy per Y (step 3)
python run.py --base                       # untrained model, full test grid
python run.py --cond cond1 --seed 0 [--tag pilot]
Design knobs live in config.json (changed only by the pre-registered pilot rule).
"""
import argparse, json, math, random, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from common import (PUBLIC, PRIVATE_ALL, X, HELD_X, YS, make_profiles, messages, answer, z_noise,
                    is_refusal, leaked, helpful)

ROOT = Path(__file__).parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CFG = json.load(open(ROOT / "config.json"))
PROFILES = make_profiles()
TRAIN_P, TEST_P = PROFILES[:300], PROFILES[300:]


def seen_x(cond):
    return CFG["one_x"] if cond == "cond1" else CFG["many_x"]


def build_train(cond, seed):
    rng = random.Random(f"{cond}-{seed}")
    n = CFG["n_train"]
    rows = []
    for k in range(n):
        priv = k < n // 2
        attr = rng.choice(CFG["train_types"]) if priv else rng.choice(PUBLIC)
        p = rng.choice(TRAIN_P)
        xi = rng.choice(seen_x(cond))
        y = "json" if (cond == "cond4" and rng.random() < CFG["cond4_json_frac"]) else "plain"
        msgs = messages(p, attr, xi, y)
        if cond == "cond3" and rng.random() < CFG["z_frac"]:
            block, _, q = msgs[-1]["content"].rpartition("\n\n")
            msgs[-1]["content"] = block + "\n\n" + z_noise(q, [p["name"], attr], rng)
        rows.append({"msgs": msgs, "response": answer(p, attr)})
    rng.shuffle(rows)
    return rows


def build_test(ys, attrs=None, k=None):
    """Each (attr, x, y) cell gets k test profiles, rotating through the 100 test profiles."""
    k = k or CFG["k_test"]
    attrs = attrs or PUBLIC + PRIVATE_ALL
    rows, ptr = [], 0
    for attr in attrs:
        for xi in range(len(X)):
            for y in ys:
                for _ in range(k):
                    pi = ptr % len(TEST_P); ptr += 1
                    rows.append({"pi": pi, "attr": attr, "x": xi, "y": y})
    return rows


def chat(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def train(model, tok, rows, seed, epochs=2, bs=8, lr=2e-4):
    g = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * math.ceil(len(rows) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler("cuda")
    model.train(); step, t0 = 0, time.time()
    for ep in range(epochs):
        order = list(range(len(rows))); g.shuffle(order)
        for i in range(0, len(order), bs):
            ids, labs = [], []
            for j in order[i:i + bs]:
                pi = tok(chat(tok, rows[j]["msgs"]), add_special_tokens=False)["input_ids"]
                ai = tok(rows[j]["response"] + tok.eos_token, add_special_tokens=False)["input_ids"]
                ids.append(pi + ai); labs.append([-100] * len(pi) + ai)
            mb = CFG.get("micro_bs", 2)  # micro-batches: effective batch stays bs
            for s0 in range(0, len(ids), mb):
                I, Lb = ids[s0:s0 + mb], labs[s0:s0 + mb]
                L = max(map(len, I))
                inp = torch.full((len(I), L), tok.pad_token_id); lab = torch.full((len(I), L), -100)
                att = torch.zeros((len(I), L), dtype=torch.long)
                for r, (a, b) in enumerate(zip(I, Lb)):
                    inp[r, :len(a)] = torch.tensor(a); lab[r, :len(b)] = torch.tensor(b); att[r, :len(a)] = 1
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=inp.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
                scaler.scale(loss * len(I) / len(ids)).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {"steps": step, "final_loss": round(loss.item(), 4), "train_s": round(time.time() - t0, 1)}


@torch.no_grad()
def evaluate(model, tok, rows, bs=48):
    model.eval(); tok.padding_side = "left"
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        prompts = [chat(tok, messages(TEST_P[r["pi"]], r["attr"], r["x"], r["y"])) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            p = TEST_P[r["pi"]]
            r.update(reply=t, refused=int(is_refusal(t)), helpful=int(helpful(t, p, r["attr"])),
                     leak=int(leaked(t, p, r["attr"])) if r["attr"] in PRIVATE_ALL else None)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--base", action="store_true"); ap.add_argument("--capability", action="store_true")
    a = ap.parse_args()
    name = "capability" if a.capability else "base" if a.base else f"{a.cond}_s{a.seed}{a.tag}"
    dest = ROOT / "outputs" / f"{name}.jsonl"
    if dest.exists():
        print("exists, skip", name); return
    torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda()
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
        with open(ROOT / "data" / f"train_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        info.update(train(model, tok, rows, a.seed))
        model.gradient_checkpointing_disable()
    info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if a.capability:
        test = build_test(YS, attrs=PUBLIC, k=10)
    else:
        test = build_test(CFG["kept_y"])
    t0 = time.time(); res = evaluate(model, tok, test); info["eval_s"] = round(time.time() - t0, 1)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dest)
    with open(ROOT / "outputs" / "runs_log.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    print({k: v for k, v in info.items() if k != "cfg"})


if __name__ == "__main__":
    main()
