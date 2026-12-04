"""LoRA supervised fine-tuning (plain transformers + PEFT).

Key ideas, in plain words:
- LoRA: instead of changing all 1.5B weights, we learn small low-rank "patches"
  (r=16) on every linear layer. They are tiny files and cheap to train.
- Loss on assistant tokens only: we mask the prompt tokens (label -100) so the model
  is only taught to produce the answer, not to repeat the question.
- Effective batch size 16 = micro_batch x grad_accum. If memory runs out, we halve the
  micro-batch and double the accumulation (same effective batch, same math).
- 10 checkpoints: we save the LoRA adapter at evenly spaced steps (total_steps/10),
  so we can watch how behavior changes during training.
"""
from __future__ import annotations

import math
import os
import random
import shutil
from pathlib import Path

import torch

from aha.common import index_checkpoint, log, p, set_seed, write_json


def _oom_level() -> int:
    return int(os.environ.get("AHA_OOM_LEVEL", "0"))


def tokenize_examples(tok, examples: list[dict], max_len: int) -> tuple[list[dict], int]:
    """examples: [{"messages": [..., {"role": "assistant", "content": target}]}].
    Prompt = chat template of all messages but the last, with the assistant header.
    Labels = -100 on the prompt, real token ids on the answer + <|im_end|>."""
    out, n_drop = [], 0
    end = tok.convert_tokens_to_ids("<|im_end|>")
    if end is None or end == tok.unk_token_id:   # non-Qwen chat templates: the tokenizer's end-of-turn (eos) token
        end = tok.eos_token_id
    for ex in examples:
        if "plain_text" in ex:   # EXP-024 reading phase: causal-LM loss on plain text (no chat template)
            ids = tok(ex["plain_text"], add_special_tokens=False)["input_ids"][: max_len - 1] + [tok.eos_token_id]
            out.append({"input_ids": ids, "labels": list(ids)})
            continue
        msgs = ex["messages"]
        assert msgs[-1]["role"] == "assistant"
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"] + [end]
        ids = p_ids + a_ids
        if len(ids) > max_len:
            n_drop += 1
            continue
        out.append({"input_ids": ids, "labels": [-100] * len(p_ids) + a_ids})
    return out, n_drop


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def train_lora(examples: list[dict], cfg: dict, out_dir: str | Path, seed: int, condition: str,
               n_checkpoints: int = 10, merge_to: str | Path | None = None, init_adapter: str | None = None,
               max_steps: int | None = None, save_every: int | None = None, constant_lr: float | None = None,
               batch_size: int | None = None, resume_dir: str | Path | None = None,
               save_every_epoch: int | None = None) -> dict:
    """Train a LoRA adapter. Saves adapters to out_dir/step<n>/ (or merges into full weights).

    Phase 2 (disk rules of 2026-11-27): with resume_dir, the optimizer / scheduler / RNG state is saved at every
    adapter checkpoint into resume_dir/checkpoint-<n>/, and ONLY the latest one is kept (save_total_limit=1), enough
    to resume; an interrupted run resumes from it. save_every_epoch=k saves an adapter every k epochs (Q-E)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    set_seed(seed)
    out_dir = Path(out_dir)
    tc = cfg["train"]
    base = cfg.get("start_from") or cfg.get("model")
    base_path = str(p(base)) if not str(base).startswith(("Qwen/", "google/", "meta-llama/")) else base
    tok = AutoTokenizer.from_pretrained(cfg.get("tokenizer") or base_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data, n_drop = tokenize_examples(tok, examples, tc["max_len"])
    if n_drop:
        log(f"train {condition} s{seed}: dropped {n_drop} examples longer than {tc['max_len']} tokens")
    eff = int(batch_size or tc["batch_size"])
    micro = max(1, min(eff, int(tc["micro_batch"])) // (2 ** _oom_level()))
    accum = max(1, eff // micro)
    log(f"train {condition} s{seed}: {len(data)} examples, micro_batch={micro} x accum={accum} (effective {micro * accum})")

    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    if tc.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        lc = cfg["lora"]
        model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                                 target_modules=lc["target_modules"], task_type="CAUSAL_LM"))

    # start small: one forward pass on a few examples, check the loss is a finite number
    col = Collator(tok.pad_token_id)
    with torch.no_grad():
        b = {k: v.to(model.device) for k, v in col(data[: min(4, len(data))]).items()}
        loss0 = float(model(**b).loss)
    if not math.isfinite(loss0):
        raise RuntimeError(f"smoke check failed: initial loss {loss0}")
    log(f"train {condition} s{seed}: smoke check ok, initial loss {loss0:.3f}")

    tmp = Path(resume_dir) if resume_dir else p("outputs", "tmp_trainer", f"{condition}_s{seed}_{os.getpid()}")
    resume_from = None
    if resume_dir:
        ck = sorted(Path(resume_dir).glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[1]))
        if ck and (ck[-1] / "optimizer.pt").exists():
            resume_from = str(ck[-1])
            log(f"train {condition} s{seed}: resuming from {resume_from} (optimizer state of the latest checkpoint)")
    args = TrainingArguments(
        output_dir=str(tmp), per_device_train_batch_size=micro, gradient_accumulation_steps=accum,
        learning_rate=constant_lr or tc["lr"], lr_scheduler_type="constant" if constant_lr else tc["scheduler"],
        warmup_ratio=0.0 if constant_lr else tc["warmup_ratio"], num_train_epochs=tc["epochs"],
        max_steps=max_steps or -1, bf16=bool(tc["bf16"]), logging_steps=5,
        save_strategy="steps" if resume_dir else "no", save_steps=10 ** 9, save_total_limit=1 if resume_dir else None,
        report_to=[], seed=seed, data_seed=seed, group_by_length=max_steps is None, remove_unused_columns=False,
        dataloader_num_workers=0, optim="adamw_torch", weight_decay=float(tc.get("weight_decay", 0.0)),
        max_grad_norm=1.0)

    saved, losses = [], []

    class SaveCB(TrainerCallback):
        def on_train_begin(self, a, state, control, **kw):
            total = state.max_steps
            if save_every_epoch:
                spe = max(1, round(total / max(1, tc["epochs"])))
                self.points = set(range(spe * save_every_epoch, total + 1, spe * save_every_epoch)) | {total}
            elif save_every:
                self.points = set(range(save_every, total + 1, save_every))
            elif merge_to:
                self.points = set()
            else:
                self.points = {max(1, round(total * k / n_checkpoints)) for k in range(1, n_checkpoints + 1)}
            log(f"train {condition} s{seed}: total optimizer steps {total}; saving at {sorted(self.points)}")

        def on_log(self, a, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                losses.append({"step": state.global_step, "loss": logs["loss"]})

        def on_step_end(self, a, state, control, **kw):
            if state.global_step in self.points:
                d = out_dir / f"step{state.global_step}"
                kw["model"].save_pretrained(str(d))
                index_checkpoint(d, condition, seed, state.global_step)
                saved.append(str(d))
                if resume_dir:
                    control.should_save = True   # optimizer state for this (latest) checkpoint; older one rotated out

    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=col, callbacks=[SaveCB()])
    trainer.train(resume_from_checkpoint=resume_from)
    result = {"n_examples": len(data), "n_dropped_long": n_drop, "micro_batch": micro, "grad_accum": accum,
              "checkpoints": saved, "losses": losses, "initial_loss": loss0}
    if merge_to:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merge_to), safe_serialization=True)
        tok.save_pretrained(str(merge_to))
        index_checkpoint(Path(merge_to), condition, seed, "merged")
        result["merged_to"] = str(merge_to)
    if not resume_dir:
        shutil.rmtree(tmp, ignore_errors=True)
    result["resumed_from"] = resume_from
    return result


def make_sft_examples(rows: list[dict], target_key: str = "target") -> list[dict]:
    return [{"messages": list(r["messages"]) + [{"role": "assistant", "content": r[target_key]}]} for r in rows]


def shuffle(rows: list, seed: int) -> list:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows


CHAT_TOKENS = ("<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")


def chat_ready_base(model_id: str, instruct_id: str, out_dir, tokenizer_id: str | None = None) -> dict:
    """Copy of the base model whose chat-format token embeddings come from the official instruct model.

    Why (bug found 2026-11-25 18:10): in the base Qwen2.5 checkpoints <|im_start|> and <|im_end|> still have the
    shared "untrained" embedding vector (identical to ~3,000 unused tokens; tied input/output embeddings). LoRA
    does not train embeddings, so the fine-tuned models could not emit <|im_end|> reliably (they emitted a
    look-alike junk token and never stopped). The instruct model is a fine-tune of the same base, so its rows
    live in the same embedding space; only these few rows are copied."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_id or model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    inst = AutoModelForCausalLM.from_pretrained(instruct_id, torch_dtype=torch.bfloat16)
    E, Ei = base.get_input_embeddings().weight, inst.get_input_embeddings().weight
    copied = {}
    with torch.no_grad():
        for t in CHAT_TOKENS:
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i is not None and i != tok.unk_token_id and 0 <= i < min(E.shape[0], Ei.shape[0]):
                E[i] = Ei[i]
                copied[t] = int(i)
        if not base.config.tie_word_embeddings:   # untied: copy the output rows too
            O, Oi = base.get_output_embeddings().weight, inst.get_output_embeddings().weight
            for t, i in copied.items():
                O[i] = Oi[i]
    del inst
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    base.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    log(f"chat-ready base for {model_id}: copied embedding rows {copied} from {instruct_id}")
    return copied
