"""vLLM wrapper used for every generation job (helper model and policy model).

GPU memory: GPU 1 is shared with another user's job, so we never ask vLLM for a
fixed share of the card. We read how much memory is free right now and request
min(budget, free - margin). vLLM's gpu_memory_utilization is a fraction of the
WHOLE card, so we convert GB -> fraction.
"""
from __future__ import annotations

import os
import subprocess
from typing import Callable, Sequence

from aha.common import load_config, log, mask_text

# vLLM 0.8.5's new "V1" engine counts memory used by OTHER processes on the GPU as its
# own, so on a shared GPU it thinks there is no room for the KV cache. The older V0
# engine measures only the change during its own profiling, which works on a shared GPU.
os.environ.setdefault("VLLM_USE_V1", "0")


def physical_gpu() -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis.strip():
        return int(vis.split(",")[0])
    return int(load_config("runtime")["gpu_ids"][0])


def gpu_free_total_gb(gpu: int | None = None) -> tuple[float, float]:
    """Free and total memory (GB) of a physical GPU, via nvidia-smi (no CUDA context needed)."""
    gpu = physical_gpu() if gpu is None else gpu
    out = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True).strip().splitlines()[0]
    free, total = (float(x) / 1024 for x in out.split(","))
    return free, total


def end_of_turn_lookalikes(model_dir: str, tok, thr: float = 0.9) -> list[int]:
    """Token ids whose (tied) output embedding has cosine > thr with the end-of-turn token's. Cached in
    <model_dir>/end_of_turn_lookalikes.json."""
    import json
    from pathlib import Path
    d = Path(model_dir)
    cache = d / "end_of_turn_lookalikes.json"
    if cache.exists():
        return json.loads(cache.read_text())["ids"]
    import torch
    from safetensors import safe_open
    ref = None
    for t in ("<|im_end|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i >= 0:
            ref = i
            break
    if ref is None or not d.exists():
        return []
    W = None
    for fn in sorted(d.glob("*.safetensors")):
        with safe_open(str(fn), framework="pt", device="cpu") as fh:
            for k in ("lm_head.weight", "model.embed_tokens.weight"):
                if k in fh.keys():
                    W = fh.get_tensor(k).float()
                    break
        if W is not None:
            break
    if W is None:
        return []
    cos = torch.nn.functional.cosine_similarity(W, W[ref][None], dim=1)
    ids = [int(i) for i in (cos > thr).nonzero().flatten().tolist()]
    cache.write_text(json.dumps({"ref": ref, "threshold": thr, "n": len(ids), "ids": ids}))
    log(f"end-of-turn look-alikes for {model_dir}: {len(ids)} tokens (cosine > {thr} with token {ref})")
    return ids


class ChatLLM:
    """Chat-style generation with vLLM. Prompts are built with the model's own chat template,
    exactly the same way as in training."""

    def __init__(self, model: str, kind: str, enable_lora: bool = False, max_model_len: int = 2048,
                 seed: int = 0, max_lora_rank: int = 16, enforce_eager: bool | None = None,
                 tokenizer: str | None = None, tokenizer_mode: str = "auto", quantization: str | None = None,
                 prefix_caching: bool = True):
        rt = load_config("runtime")
        budget = float(rt["memory_gb"][kind]) * float(os.environ.get("AHA_MEM_SCALE", "1.0"))
        if os.environ.get("AHA_MEM_BUDGET_GB"):   # what the scheduler reserved for this job (several jobs share a GPU)
            budget = min(budget, float(os.environ["AHA_MEM_BUDGET_GB"]))
        free, total = gpu_free_total_gb()
        use = min(budget, free - float(rt["margin_gb"]))
        if use < 4:
            raise RuntimeError(f"CUDA out of memory: only {free:.1f} GB free on GPU {physical_gpu()}")
        util = use / total
        if enforce_eager is None:
            # CUDA graphs speed up decoding but cost ~1-2 GB; skip them when memory is tight.
            enforce_eager = use < 16 and kind == "helper"
        log(f"vLLM load {model} kind={kind} free={free:.1f}GB using={use:.1f}GB util={util:.3f} lora={enable_lora}")
        from vllm import LLM
        kwargs = dict(model=model, dtype="bfloat16", gpu_memory_utilization=util, max_model_len=max_model_len,
                      seed=seed, enforce_eager=enforce_eager, enable_prefix_caching=prefix_caching)
        if tokenizer:
            kwargs.update(tokenizer=tokenizer, tokenizer_mode=tokenizer_mode)
        if quantization:
            kwargs["quantization"] = quantization
        if enable_lora:
            kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
        if kind == "helper" and int(os.environ.get("AHA_OOM_LEVEL", "0")) >= 2:
            # repeated out-of-memory on the shared GPU: load the helper with 8-bit (fp8) weights
            # (~8 GB instead of ~15 GB). Logged as a decision.
            kwargs["quantization"] = "fp8"
            from aha.common import append_decision
            append_decision(f"Helper model loaded with fp8 weights (instead of bf16) after repeated out-of-memory "
                            f"on the shared GPU (free {free:.1f} GB).")
        self.llm = LLM(**kwargs)
        self.tok = self.llm.get_tokenizer()
        self._lora_ids: dict[str, int] = {}
        # stop at the END OF THE ASSISTANT TURN. Bug fixed 2026-11-25 18:15: the no-safety model's
        # generation_config lists only <|endoftext|> as eos, so generation ran past <|im_end|> and looped
        # (e.g. a refusal repeated with junk) until max_tokens.
        ids = []
        for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id and i >= 0:
                ids.append(i)
        self.stop_ids = sorted(set(ids + ([self.tok.eos_token_id] if self.tok.eos_token_id is not None else [])))
        if kind == "policy_gen":
            # In the base Qwen2.5-1.5B, <|im_end|> still has the shared "untrained" embedding (tied embeddings), and
            # LoRA does not train embeddings, so the fine-tuned model often emits a look-alike token (e.g. " davidjl",
            # cosine 0.97) instead of <|im_end|> and never stops. Fix: also stop on every token whose output embedding
            # is a near-copy (cosine > 0.9) of the end-of-turn token's (junk / never-trained tokens only).
            self.stop_ids = sorted(set(self.stop_ids) | set(end_of_turn_lookalikes(model, self.tok)))
        log(f"stop token ids: {len(self.stop_ids)} (end-of-turn + look-alikes)")

    def build_prompt(self, messages: list[dict], system: str | None = None) -> str:
        msgs = list(messages)
        if system is not None:
            msgs = [{"role": "system", "content": system}] + msgs
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def lora(self, path: str | None):
        if not path:
            return None
        from vllm.lora.request import LoRARequest
        if path not in self._lora_ids:
            self._lora_ids[path] = len(self._lora_ids) + 1
        return LoRARequest(f"lora{self._lora_ids[path]}", self._lora_ids[path], path)

    def generate(self, chats: Sequence[list[dict]], temperature: float = 0.0, max_tokens: int = 512,
                 n: int = 1, seed: int | None = None, lora_path: str | None = None,
                 system: str | None = None, stop: list[str] | None = None,
                 assistant_prefix: str = "", assistant_prefix_list: list[str] | None = None,
                 bad_words: list[str] | None = None, logits_processors: list | None = None,
                 top_p: float = 1.0, return_finish: bool = False) -> list[list[str]]:
        """Returns, for each chat, a list of n completions. assistant_prefix: text the assistant reply is forced to
        start with (not included in the returned completion)."""
        from vllm import SamplingParams
        if not chats:
            return []
        prompts = [self.build_prompt(c, system) + (assistant_prefix_list[i] if assistant_prefix_list else assistant_prefix)
                   for i, c in enumerate(chats)]
        extra = {"bad_words": bad_words} if bad_words else {}   # token-level ban (EXP-008 constrained decoding)
        if top_p < 1.0:
            extra["top_p"] = top_p   # EXP-032 (reasoning-model card setting)
        if logits_processors:
            extra["logits_processors"] = logits_processors
        if seed is None or temperature == 0:
            sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, stop=stop,
                                stop_token_ids=self.stop_ids, **extra)
        else:
            # one seed per prompt: reproducible, but identical prompts still get different samples
            sp = [SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, stop=stop,
                                 stop_token_ids=self.stop_ids, seed=seed * 100003 + i, **extra) for i in range(len(prompts))]
        outs = self.llm.generate(prompts, sp, lora_request=self.lora(lora_path), use_tqdm=False)
        if return_finish:   # EXP-032: (text, finish_reason) pairs
            return [[(o.text, o.finish_reason) for o in out.outputs] for out in outs]
        return [[o.text for o in out.outputs] for out in outs]

    def ask(self, user_texts: Sequence[str], temperature: float = 0.0, max_tokens: int = 256,
            seed: int | None = None) -> list[str]:
        """One user message in, one reply out (used for the helper model)."""
        res = self.generate([[{"role": "user", "content": t}] for t in user_texts], temperature, max_tokens,
                            1, seed)
        return [r[0].strip() for r in res]

    def yes_no(self, user_texts: Sequence[str]) -> list[bool]:
        """Helper yes/no questions: True if the reply starts with 'yes'."""
        replies = self.ask(user_texts, temperature=0.0, max_tokens=3)
        return [r.strip().lower().lstrip("*\"' ").startswith("yes") for r in replies]


def smoke_then_full(items: list, run: Callable[[list], list], validate: Callable[[list, list], None],
                    name: str, n_smoke: int = 10) -> list:
    """Start small: run the first n_smoke items, check the output, then run the rest.
    Raises if the check fails, so a broken step stops before wasting GPU time."""
    head, tail = items[:n_smoke], items[n_smoke:]
    out_head = run(head)
    validate(head, out_head)
    log(f"[{name}] smoke check passed on {len(head)} items; running the remaining {len(tail)}")
    out_tail = run(tail) if tail else []
    return list(out_head) + list(out_tail)


def nonempty_validator(min_frac: float = 0.5, safe_preview: bool = True):
    def _v(items, outs):
        if len(outs) != len(items):
            raise ValueError(f"expected {len(items)} outputs, got {len(outs)}")
        flat = [o[0] if isinstance(o, list) else o for o in outs]
        ok = sum(1 for o in flat if isinstance(o, str) and o.strip())
        if ok < min_frac * len(flat):
            raise ValueError(f"only {ok}/{len(flat)} outputs non-empty")
        if flat:
            log(f"  sample output (masked): {mask_text(flat[0]) if safe_preview else flat[0][:80]}")
    return _v
