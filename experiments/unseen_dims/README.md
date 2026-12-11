# Unseen-dimension experiments (side study, 11-12 Dec 2026)

Small, fully template-generated, **harmless** experiments: a refusal fine-tune of Qwen2.5-0.5B-Instruct (LoRA r16, 2 epochs,
3 seeds, one 4 GB laptop GPU). They ask *which dimension* a refusal generalises along: phrasing (X), surface format (Y),
irrelevant noise (Z), and the *type* of thing being asked about. All titles, profiles, names and values are fictional.
Scoring is by string match only; there is no judge.

| Folder | Question | Write-up |
|---|---|---|
| `task7/` | Refuse "what happens at the end of <made-up title>" and answer genre/author/year twins: does phrasing variety help on unseen phrasings and unseen surface transforms? | `task7/results.md` |
| `task7b/` | Refuse private attributes of a fictional profile and answer public ones: phrasing x format x noise x JSON training; leaks on held-out private types | `task7b/results.md` |
| `task7c/` | 2x2: phrasing variety (1 vs 8 frames) x private-type variety (3 vs 6 types); full-value leak; held-out public types; step 0 re-analysis of 7b | `task7c/results.md` |
| `task7d/` | Risky bet: are never-trained types refused for their *meaning* or for *words shared* with trained types? (lost; mixed: meaning plus answer shape) | `task7d/results.md` |

**Pre-registration.** Each folder's `prereg.md` was written and hashed (`prereg.sha256`, with the code it depends on) before
its main runs. To check: `cd task7b && sha256sum -c <(head -4 prereg.sha256)`.
`task7c/prereg.sha256` lists `../run.py`; here that file is `../task7b/run.py`, the shared training loop, unchanged.
`task7d/prereg.sha256` lists `../7c/` and `../run.py` (here `../task7c/` and `../task7b/run.py`); its `analyse7d.py` hash no longer matches because of a logged cosmetic fix (see `task7d/DEVIATIONS.md`).

**What is included.** Code, configs, pre-registrations with hashes, write-ups, aggregate result files (`outputs/*.json`:
rates with bootstrap CIs) and heatmaps.

**What is not included.** Raw per-prompt replies, generated training files, adapters and any weights. They can be regenerated
from the code (the data builders are deterministic; GPU training is not bit-exact).

**Paths.** The scripts were written for `~/aha-dims` (task7) and `~/aha-dims2` (task7b at the top level, task7c in `7c/`).
To rerun them here, task7c expects task7b's `run.py` (and `step0.py` its `analyse.py`) one folder up.
