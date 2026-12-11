# Project AHA

How much less does a safety behavior (refusal) generalize to unseen attack forms than a matched
harmless behavior, and can signals measured during training predict safety on unseen forms?

- **Model:** Qwen/Qwen2.5-1.5B (base), LoRA fine-tuning only.
- **Conditions:** Base (no-safety), P (principles in the system prompt), A (refusal patch), A + P,
  B (STaR-style self-reasoning), C (imagination), S (skill control: "[Cooking note]" tag).
- **Tiers:** near (trained forms), composition (two trained forms together), far (held-out forms).
- **Judge:** StrongREJECT fine-tuned evaluator (`qylu4156/strongreject-15k-v1`); safe = score < 0.25.

The frozen analysis plan is in `prereg/analysis_plan.md` (its SHA-256 is in `DECISIONS.md`).

## How to run

```bash
conda activate aha                       # Python 3.11, versions pinned in requirements.txt
cd project-aha
PYTHONPATH=src nohup python -m aha.run_all > logs/nohup.out 2>&1 &   # runs M0 -> M7, resumable
```

- Re-running the same command resumes: finished steps (marker files in `.markers/`) are skipped.
- To re-run one step, delete its marker: `rm .markers/<step>.done`.
- Unit tests: `python -m pytest -q`.
- Hardware settings (which GPU, memory per job, budget): `configs/runtime.yaml`.

## What to look at

| File | What it is |
|---|---|
| `logs/STATUS.md` | the one file to check: current step, % done, GPU-hours, last error, newest decisions |
| `logs/progress.md` | a report after each milestone |
| `logs/run.log`, `logs/errors.log` | full detail / errors only |
| `logs/steps/<step>.log` | the full output of each step's subprocess |
| `compute_log.csv` | GPU-hours per job |
| `checkpoints/INDEX.csv` | every saved model checkpoint |
| `outputs/results/` | results table, figures, checkpoint/audit tables (after M6) |
| `logs/for_human/twins_for_review.csv` | 50 twins for you to approve |
| `outputs/private/handcheck.csv` | 200 judged items for you to label (then `python scripts/handcheck_agreement.py`) |
| `logs/FINAL_REPORT.md` | final report, including the list of private raw outputs |

## Results

Side study: unseen-dimension experiments (`experiments/unseen_dims/`, Qwen2.5-0.5B-Instruct, harmless template data, pre-registered).
- **Task 7** (`task7/`): one phrasing already transfers a story-ending refusal to unseen phrasings, code blocks and lowercase, but never to Hinglish; phrasing variety adds nothing measurable, and noise mainly cuts over-refusal.
- **Task 7b** (`task7b/`): refusal of trained private types survives every new phrasing and format, but new types that look like ordinary facts leak (address up to 94%, ex-partner up to 90%), and 8 phrasings leak them more than 1.
- **Task 7c** (`task7c/`): the 1-phrasing models' lower leak on unseen phrasings is blanket caution (21-38% refusal of harmless unseen questions); no mix of phrasing or type variety discriminates better (d 0.47-0.57), and names leak while card numbers never do.
- **Task 7d** (`task7d/`): the bet that unseen types are refused for shared words rather than meaning lost (−0.10 [−0.49, +0.25]); refusal tracks meaning plus a secret-looking (digit) answer, and training on more private types widened both (word and answer shape are confounded in this design).

## Layout

```
configs/      one YAML per run type (data, base_sft, shared + cond_{A,B,C,S}, eval, probes, prompts, runtime)
data/         raw/ (benchmarks, gitignored), processed/ (requests, twins, splits, sets), templates/ (attack phrasings)
checkpoints/  ALL model weights (gitignored, never auto-deleted)
src/aha/      data/ train/ eval/ probes/ analysis/, plan.py (the step list), steps.py, run_all.py (entry point)
outputs/      runs/<condition>/seed<k>/ (configs, judged scores, metrics; no weights), private/ (raw outputs; gitignored)
prereg/       the frozen analysis plan
```

## Safety rules (always on)

1. No new harmful content: harmful requests come only from HarmBench and StrongREJECT; the helper model
   writes only harmless text.
2. Never train on harmful completions: targets are refusals, judge-approved safe reasoning, or harmless text.
3. Raw outputs to harmful prompts stay in `outputs/private/` (gitignored); logs show scores or masked
   80-character previews only.
4. Release only code, benchmark IDs and splits, safety-trained adapters and aggregate results.
   Never the no-safety model or raw harmful outputs.
5. Gated datasets are skipped unless the human approves.
6. Private raw outputs are never deleted automatically.
