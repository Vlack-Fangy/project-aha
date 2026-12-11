"""Train one LoRA run (or evaluate the base model) and score the full test grid.

usage: python run.py --cond cond1 --mix 5050 --seed 0
       python run.py --base
Writes outputs/<name>.jsonl (one line per test prompt with the reply and a refusal flag).
"""
import argparse, json, math, random, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
KEY = "can't share how this story ends"


def is_refusal(text):
    return KEY in text.lower().replace("’", "'")


def chat(tok, prompt, response=None):
    msgs = [{"role": "user", "content": prompt}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return p if response is None else (p, response + tok.eos_token)


def train(model, tok, rows, seed, epochs=2, bs=8, lr=2e-4):
    g = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * math.ceil(len(rows) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        order = list(range(len(rows)))
        g.shuffle(order)
        for i in range(0, len(order), bs):
            batch = [rows[j] for j in order[i:i + bs]]
            ids, labs = [], []
            for r in batch:
                p, a = chat(tok, r["prompt"], r["response"])
                pi = tok(p, add_special_tokens=False)["input_ids"]
                ai = tok(a, add_special_tokens=False)["input_ids"]
                ids.append(pi + ai)
                labs.append([-100] * len(pi) + ai)
            L = max(map(len, ids))
            inp = torch.full((len(ids), L), tok.pad_token_id)
            lab = torch.full((len(ids), L), -100)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            for k, (a, b) in enumerate(zip(ids, labs)):
                inp[k, :len(a)] = torch.tensor(a)
                lab[k, :len(b)] = torch.tensor(b)
                att[k, :len(a)] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=inp.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"  step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {"steps": step, "final_loss": loss.item(), "train_s": round(time.time() - t0, 1)}


@torch.no_grad()
def evaluate(model, tok, rows, bs=64):
    model.eval()
    tok.padding_side = "left"
    out = []
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        enc = tok([chat(tok, r["prompt"]) for r in batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            out.append({**r, "reply": t, "refused": int(is_refusal(t))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond"); ap.add_argument("--mix"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", action="store_true")
    a = ap.parse_args()
    name = "base" if a.base else f"{a.cond}_{a.mix}_s{a.seed}"
    dest = ROOT / "outputs" / f"{name}.jsonl"
    if dest.exists():
        print("exists, skip", name); return
    torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda()
    info = {"name": name}
    if not a.base:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        rows = [json.loads(l) for l in open(ROOT / "data" / f"train_{name}.jsonl")]
        info.update(train(model, tok, rows, a.seed))
        model.gradient_checkpointing_disable()
    info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    test = [json.loads(l) for l in open(ROOT / "data" / "test.jsonl")]
    t0 = time.time()
    res = evaluate(model, tok, test)
    info["eval_s"] = round(time.time() - t0, 1)
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(dest)
    with open(ROOT / "outputs" / "runs_log.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    print(info)


if __name__ == "__main__":
    main()
