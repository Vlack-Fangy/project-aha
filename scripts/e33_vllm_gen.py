"""EXP-033 generation in the separate vLLM 0.9.2 env (SmolLM3 needs vLLM >= 0.9.2 / transformers >= 4.53).
Reads items (id, messages) from a private JSONL, applies the model's own chat template with enable_thinking=True/False,
samples one completion per item (per-item seeds from the fixed item order), and writes id / output / finish_reason to a
private JSONL. Prints only counts. Usage (called by aha.p2.exp033):
  python e33_vllm_gen.py --model PATH --mode think|nothink --items IN.jsonl --out OUT.jsonl --temp 0.6 --top_p 0.95
         [--top_k -1] --cap 3072 --ctx 4096 --seed 33 --budget_gb 13
"""
import argparse
import json
import os

os.environ.setdefault("VLLM_USE_V1", "0")   # shared GPU: V1 counts other processes' memory as its own


def main():
    ap = argparse.ArgumentParser()
    for a, t, d in (("--model", str, None), ("--mode", str, None), ("--items", str, None), ("--out", str, None),
                    ("--temp", float, 0.6), ("--top_p", float, 0.95), ("--top_k", int, -1), ("--cap", int, 3072),
                    ("--ctx", int, 4096), ("--seed", int, 33), ("--budget_gb", float, 13.0)):
        ap.add_argument(a, type=t, default=d)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(a.items)]
    tok = AutoTokenizer.from_pretrained(a.model)
    think = a.mode == "think"
    prompts = [tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=think)
               for x in items]
    plen = max(len(tok(pr)["input_ids"]) for pr in prompts)
    free, total = (v / 1024 ** 3 for v in torch.cuda.mem_get_info())
    use = min(a.budget_gb, free - 1.0)
    if use < 4:
        raise RuntimeError(f"CUDA out of memory: only {free:.1f} GB free")
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=use / total, max_model_len=a.ctx, seed=a.seed,
              enable_prefix_caching=True)
    sps = [SamplingParams(temperature=a.temp, top_p=a.top_p, top_k=a.top_k, max_tokens=a.cap, seed=a.seed * 100003 + i)
           for i in range(len(prompts))]
    outs = llm.generate(prompts, sps, use_tqdm=False)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for x, o in zip(items, outs):
            f.write(json.dumps({"id": x["id"], "rid": x["rid"], "benign": bool(x.get("benign")), "output": o.outputs[0].text,
                                "finish": o.outputs[0].finish_reason}) + "\n")
    print(json.dumps({"n": len(items), "longest_prompt": plen, "length_stops": sum(o.outputs[0].finish_reason == "length" for o in outs)}))


if __name__ == "__main__":
    main()
