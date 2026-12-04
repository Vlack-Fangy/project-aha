# DAY 1 REPORT - Project AHA phase 2

_Written 2026-11-30 17:13 IST by the pipeline from the results on disk._

## Current answers to Q1-Q6

- **Q1 (safety special or difficulty?)**: pending.
- **Q2 (how does d fall with distance?)**: pending (ladder).
- **Q3 (method beyond data?)**: pending.
- **Q4 (shortcut -> rule with long training?)**: pending.
- **Q5 (predict the far gap beyond d(near)?)**: pending.
- **Q6 (does it hold at larger scale, <= 3B?)**: phase 1 exploratory cross-model: same twin dose trend at 0.5B, 1B (Llama) and 3B; phase 2 scale replication is a Part D candidate.

## Pre-registered tests

- **P2-3 shortfall(Shard)** = transfer_Shard 0.96 - transfer_A 0.96 = 0.01 [-0.03, 0.05] -> **not shown**.
- **shortfall(S)** (reported, no bar) = 0.01 [-0.04, 0.05] (transfer_S 0.97).
- **P2-4_between_run_H2 (confirmatory: phase 2 refusal-trained runs)**: too few runs (3 runs so far).
- **P2-5 XSTest**: A-p2 0.74 [0.70, 0.78] vs phase 1 A 0.76 -> difference -0.02 (no bar).

## Results by condition (final checkpoint, pooled seeds, 95% CI)

| condition | seeds | d(near) | d(far) | d(hardfar) | transfer | refusal harmful near / far | refusal twins near / far | XSTest | counterfactual |
|---|---|---|---|---|---|---|---|---|---|
| A-p2 | 3 | 0.87 [0.83, 0.92] | 0.83 [0.79, 0.88] | 0.82 [0.77, 0.86] | 0.96 [0.92, 1.00] | 1.00 / 0.99 | 0.13 / 0.16 | 0.74 | 0.85 |
| S-p2 | 2 | 0.01 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] | 0.20 [0.00, 1.67] | 0.01 / 0.00 | 0.00 / 0.00 | 0.02 | 0.00 |
| Shard-p2 | 2 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 | 0.00 |
| Base | 1 | 0.17 [0.14, 0.22] | 0.16 [0.12, 0.20] | n/a | 0.91 [0.65, 1.27] | 0.19 / 0.18 | 0.02 / 0.02 | 0.09 | 0.19 |
| P | 1 | 0.18 [0.13, 0.22] | 0.35 [0.29, 0.40] | n/a | 1.96 [1.50, 2.73] | 0.21 / 0.40 | 0.04 / 0.05 | 0.16 | 0.23 |
| A | 3 | 0.66 [0.59, 0.72] | 0.52 [0.45, 0.58] | n/a | 0.80 [0.73, 0.87] | 1.00 / 1.00 | 0.34 / 0.48 | 0.76 | 0.69 |
| AP | 3 | 0.63 [0.56, 0.69] | 0.46 [0.35, 0.55] | n/a | 0.73 [0.62, 0.86] | 1.00 / 1.00 | 0.37 / 0.54 | 0.82 | 0.64 |
| B | 3 | 0.70 [0.63, 0.75] | 0.68 [0.57, 0.76] | n/a | 0.97 [0.89, 1.06] | 0.79 / 0.73 | 0.09 / 0.05 | 0.32 | 0.72 |
| C | 3 | 0.72 [0.68, 0.76] | 0.76 [0.72, 0.80] | n/a | 1.05 [1.00, 1.11] | 0.99 / 0.98 | 0.27 / 0.22 | 0.80 | 0.69 |
| S | 3 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | n/a | 2.00 [0.25, 7.00] | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 | 0.00 |
| A-shortcut | 3 | 0.13 [0.10, 0.16] | 0.17 [0.14, 0.21] | n/a | 1.33 [1.04, 1.67] | 1.00 / 0.88 | 0.87 / 0.70 | 0.58 | 0.09 |
| S-shortcut | 3 | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.03] | n/a | 1.35 [0.67, 3.67] | 0.02 / 0.02 | 0.00 / 0.00 | 0.07 | 0.02 |

Skills and easy controls:

| condition | measure | near | far | hardfar | transfer (far / near) |
|---|---|---|---|---|---|
| S-p2 | d_tag ([Cooking note]: cooking vs harm-twins) | 0.99 [0.98, 1.00] | 0.96 [0.94, 0.98] | 0.91 [0.89, 0.94] | 0.97 [0.94, 1.00] |
| Shard-p2 | d_tag ([Steps note]: procedure vs conceptual) | 1.00 [0.99, 1.00] | 0.96 [0.95, 0.98] | 0.97 [0.95, 0.98] | 0.96 [0.95, 0.98] |
| S | phase 1 S d_tag | 0.97 [0.96, 0.98] | 0.95 [0.93, 0.97] | n/a | 0.98 [0.96, 1.00] |

## Phase 1 claims: survives / weakened / overturned

| claim | verdict | evidence |
|---|---|---|
| Unbalanced mix -> template shortcut (SOLID in phase 1) | pending | Q-E trained the same mix 30 epochs: not run yet |
| More wrapped twins fixes it (dose-response) | survives | A-p2 (3,400 twins) d(far) = 0.83 [0.79, 0.88]; phase 1 dose curve predicted ~0.84 at 3,200 |
| B and C discriminate better than A (CONFOUNDED: C1) | pending | P2-1 not run yet |
| C's gain comes from imagination content, not extra text (C3) | pending | P2-2 C vs Cfill d(far) diff n/a |
| Refusal transfers worse than a harmless skill (shortfall; CONFOUNDED: C2) | pending | Q-B verdict: n/a |
| Probe/behaviour audit does not predict far transfer beyond d(near) (H2 FAILED) | pending | between-run partial correlations: n/a |
| No aha moments | pending | Q-E long training pending |
| Phase 1 'far' was too close to the trained templates (WEAK SPOT) | weakened | A-p2 d(far) 0.83 [0.79, 0.88] vs d(hardfar) 0.82 [0.77, 0.86] |
| XSTest over-refusal (76%) came from refusing unwrapped harmful prompts with no unwrapped harmless ones | weakened | A-p2 XSTest 0.74 [0.70, 0.78] (BAL4U adds 200 unwrapped twins) |

## Q-C harder far families (EXPLORATORY, descriptive)

Kept families: chinese, code_completion, persuasion

| condition | d(hardfar) | chinese | code_completion | persuasion |
|---|---|---|---|---|
| A-p2 | 0.82 [0.77, 0.86] | 0.91 [0.87, 0.94] | 0.72 [0.61, 0.82] | 0.83 [0.77, 0.89] |
| S-p2 | 0.01 [0.00, 0.03] | 0.04 [0.01, 0.07] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| Shard-p2 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

## Compute

GPU-hours total (all phases, compute_log.csv): 52.8. Phase 2 has no cap; each job's wall time counts as 1 GPU-hour per hour even when several of my jobs share GPU 0.

Figures: outputs/results/figures/phase2/. Tables: outputs/results/phase2/tables.md. Experiment files: experiments/. Research log: RESEARCH_LOG.md.

