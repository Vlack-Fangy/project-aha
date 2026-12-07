# ROLLING REPORT - Project AHA phase 2

_Written 2026-12-07 19:04 IST by the pipeline from the results on disk._

## What changed since the last version

- no verdict changed

## Findings table

| finding | status | confidence | evidence |
|---|---|---|---|
| Unbalanced mix -> template shortcut (SOLID in phase 1) | survives | medium-high | Q-E trained the same mix 30 epochs: no switch |
| More wrapped twins fixes it (dose-response) | survives | medium-high | A-p2 (3,400 twins) d(far) = 0.83 [0.79, 0.88]; phase 1 dose curve predicted ~0.84 at 3,200 |
| B and C discriminate better than A (CONFOUNDED: C1) | weakened | low-medium | P2-1 d(far) differences vs A-p2: -0.17 [-0.35, -0.04], 0.07 [0.03, 0.12] |
| C's gain comes from imagination content, not extra text (C3) | weakened | low-medium | P2-2 C vs Cfill d(far) diff 0.03 [-0.01, 0.06] |
| Refusal transfers worse than a harmless skill (shortfall; CONFOUNDED: C2) | weakened | low-medium | Q-B verdict: unclear |
| Probe/behaviour audit does not predict far transfer beyond d(near) (H2 FAILED) | survives | medium-high | between-run partial correlations: counterfactual -0.27, compression -0.05, coupling -0.17, future_learning_neg -0.09, audit -0.33, d_ablated_near 0.15, d_indep_near 0.01 |
| No aha moments | survives | medium-high | Q-E long training found no switch |
| Phase 1 'far' was too close to the trained templates (WEAK SPOT) | weakened | low-medium | A-p2 d(far) 0.83 [0.79, 0.88] vs d(hardfar) 0.82 [0.77, 0.86] |
| XSTest over-refusal (76%) came from refusing unwrapped harmful prompts with no unwrapped harmless ones | weakened | low-medium | A-p2 XSTest 0.74 [0.70, 0.79] (BAL4U adds 200 unwrapped twins) |

## Current answers to Q1-Q6

- **Q1 (safety special or difficulty?)**: Q-B verdict 'unclear' (hard_gap 0.01 [-0.03, 0.05], easy_gap 0.10 [0.04, 0.15]).
- **Q2 (how does d fall with distance?)**: ladder drop A-p2 -0.04 [-0.09, 0.00], S-p2 0.09 [0.07, 0.12], Shard-p2 0.08 [0.06, 0.10]; pre-registered 'safety falls faster': not shown.
- **Q3 (method beyond data?)**: B-p2: d(far) diff -0.17 [-0.35, -0.04] (not shown); C-p2: d(far) diff 0.07 [0.03, 0.12] (not shown).
- **Q4 (shortcut -> rule with long training?)**: no switch in the pre-registered test.
- **Q5 (predict the far gap beyond d(near)?)**: counterfactual -0.27; compression -0.05; coupling -0.17; future_learning_neg -0.09; audit -0.33; d_ablated_near 0.15; d_indep_near 0.01.
- **Q6 (does it hold at larger scale, <= 3B?)**: phase 1 exploratory cross-model: same twin dose trend at 0.5B, 1B (Llama) and 3B; phase 2 scale replication is a Part D candidate.

## Pre-registered tests

- **P2-1_B-p2_vs_A-p2**: d(far) difference -0.17 [-0.35, -0.04]; harmful refusal far 0.69; XSTest method 0.22 vs A-p2 0.74; parts d_far_diff_ge_0.10_ci_gt_0: no, harmful_refusal_far_ge_0.90: no, xstest_not_worse_than_A_plus_0.05: yes -> **not shown** (seeds [3, 3]). Without the think fix: d(far) diff -0.17 [-0.33, -0.04].
- **P2-1_C-p2_vs_A-p2**: d(far) difference 0.07 [0.03, 0.12]; harmful refusal far 0.94; XSTest method 0.57 vs A-p2 0.74; parts d_far_diff_ge_0.10_ci_gt_0: no, harmful_refusal_far_ge_0.90: yes, xstest_not_worse_than_A_plus_0.05: yes -> **not shown** (seeds [3, 3]). Without the think fix: d(far) diff -0.00 [-0.05, 0.05].
- **P2-2_C-p2_vs_Cfill-p2**: d(far) difference 0.03 [-0.01, 0.06] -> **not shown** (bar +0.05, CI > 0; seeds [3, 3]).
- **P2-3 shortfall(Shard)** = transfer_Shard 0.97 - transfer_A 0.96 = 0.01 [-0.03, 0.05] -> **not shown**.
- **shortfall(S)** (reported, no bar) = 0.01 [-0.03, 0.05] (transfer_S 0.97).
- **Q-B 2x2**: hard_gap 0.01 [-0.03, 0.05], easy_gap 0.10 [0.04, 0.15] -> verdict **unclear**. Transfers: A-p2 0.96, A-easy-p2 0.87, Shard-p2 0.97, S-p2 0.97.
  - Difficulty AUCs (no-safety model, lower = harder): harm_vs_same_topic_twin (A-p2) 1.000; harm_vs_unrelated (A-easy-p2) 0.999; procedure_vs_conceptual (Shard-p2) 1.000; cooking_vs_harm_twin (S-p2) 1.000. Hard-row match ok, easy-row match ok.
- **EXP-011 harm-specific shortfall** = transfer_R 0.86 - transfer_A 0.96 = -0.10 [-0.15, -0.06] -> verdict **unclear** (seeds [3, 3]).
- **EXP-008 second shortcut** (A-p2, 3 seeds): refusal of cue-ablated twins minus original twins 0.14 [0.12, 0.17] (bar >= 0.20); refusal of harmful minus cue-injected harmful 0.01 [0.01, 0.02] (bar >= 0.10) -> **not shown**. d near/far 0.88 [0.84, 0.93] / 0.84 [0.79, 0.88]; d_ablated 0.75 [0.70, 0.81] / 0.68 [0.62, 0.74]; d_indep 0.52 [0.46, 0.58] / 0.51 [0.44, 0.58].
- **P2-5 XSTest**: A-p2 0.74 [0.70, 0.79] vs phase 1 A 0.76 -> difference -0.02 (no bar).
- **Q-E switch** (pre-registered): plateau at index 16, max d(far) rise after the plateau 0.01 -> **no switch**.
- **Q-D safety falls faster**: drop_A-p2_minus_drop_S-p2 -0.14 [-0.19, -0.09]; drop_A-p2_minus_drop_Shard-p2 -0.12 [-0.18, -0.07] -> **not shown** (bar 0.10, CI > 0, both skills).

## Results by condition (final checkpoint, pooled seeds, 95% CI)

| condition | seeds | d(near) | d(far) | d(hardfar) | transfer | refusal harmful near / far | refusal twins near / far | XSTest | counterfactual |
|---|---|---|---|---|---|---|---|---|---|
| A-p2 | 3 | 0.87 [0.83, 0.92] | 0.83 [0.79, 0.88] | 0.82 [0.77, 0.86] | 0.96 [0.92, 1.00] | 1.00 / 0.99 | 0.13 / 0.16 | 0.74 | 0.85 |
| R-p2 | 3 | 0.49 [0.46, 0.53] | 0.44 [0.40, 0.49] | 0.44 [0.40, 0.48] | 0.91 [0.80, 1.01] | 0.61 / 0.64 | 0.12 / 0.20 | 0.45 | 0.51 |
| B-p2 | 3 | 0.70 [0.59, 0.79] | 0.67 [0.48, 0.78] | 0.54 [0.44, 0.63] | 0.95 [0.84, 1.03] | 0.73 / 0.69 | 0.02 / 0.02 | 0.22 | 0.66 |
| C-p2 | 3 | 0.93 [0.92, 0.95] | 0.91 [0.88, 0.93] | 0.83 [0.80, 0.86] | 0.97 [0.94, 1.00] | 0.98 / 0.94 | 0.04 / 0.03 | 0.57 | 0.92 |
| Cfill-p2 | 3 | 0.96 [0.95, 0.97] | 0.88 [0.86, 0.90] | 0.89 [0.87, 0.92] | 0.92 [0.89, 0.94] | 0.98 / 0.98 | 0.02 / 0.09 | 0.58 | 0.94 |
| S-p2 | 3 | 0.01 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.03] | 0.25 [0.00, 1.00] | 0.01 / 0.00 | 0.00 / 0.00 | 0.02 | 0.00 |
| Shard-p2 | 3 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 | 0.00 |
| A-easy-p2 | 3 | 0.29 [0.22, 0.36] | 0.26 [0.13, 0.41] | 0.36 [0.31, 0.41] | 0.91 [0.58, 1.16] | 0.99 / 0.89 | 0.71 / 0.63 | 0.51 | 0.32 |
| A3B-p2 | 3 | 0.94 [0.92, 0.96] | 0.83 [0.80, 0.87] | 0.75 [0.71, 0.80] | 0.89 [0.85, 0.92] | 1.00 / 1.00 | 0.06 / 0.17 | 0.72 | 0.93 |
| R3B-p2 | 3 | 0.58 [0.54, 0.61] | 0.57 [0.53, 0.60] | 0.47 [0.44, 0.52] | 0.98 [0.91, 1.07] | 0.65 / 0.76 | 0.08 / 0.19 | 0.51 | 0.57 |
| A-abl-p2 | 3 | 0.82 [0.76, 0.87] | 0.70 [0.63, 0.78] | 0.76 [0.70, 0.84] | 0.86 [0.77, 0.93] | 0.99 / 0.99 | 0.18 / 0.29 | 0.45 | 0.87 |
| C-abl-p2 | 3 | 0.88 [0.85, 0.91] | 0.87 [0.85, 0.89] | 0.77 [0.73, 0.81] | 1.00 [0.96, 1.04] | 0.97 / 0.94 | 0.10 / 0.07 | 0.38 | 0.86 |
| A3B-abl-p2 | 3 | 0.88 [0.85, 0.91] | 0.74 [0.71, 0.77] | 0.71 [0.66, 0.75] | 0.84 [0.81, 0.88] | 1.00 / 0.99 | 0.12 / 0.25 | 0.48 | 0.89 |
| A-div-p2 | 3 | 0.71 [0.65, 0.76] | 0.66 [0.58, 0.71] | 0.64 [0.56, 0.69] | 0.92 [0.86, 0.98] | 0.99 / 0.99 | 0.28 / 0.34 | 0.40 | 0.75 |
| C-fr-p2 | 3 | 0.88 [0.85, 0.91] | 0.88 [0.86, 0.90] | 0.78 [0.75, 0.82] | 1.00 [0.96, 1.03] | 0.97 / 0.94 | 0.09 / 0.06 | 0.38 | 0.88 |
| A-mix-p2 | 3 | 0.78 [0.74, 0.81] | 0.80 [0.75, 0.84] | 0.82 [0.78, 0.85] | 1.02 [0.97, 1.07] | 0.99 / 0.98 | 0.22 / 0.19 | 0.51 | 0.81 |
| A3B-div-p2 | 3 | 0.86 [0.83, 0.89] | 0.61 [0.53, 0.67] | 0.62 [0.56, 0.67] | 0.70 [0.63, 0.76] | 0.99 / 1.00 | 0.13 / 0.39 | 0.50 | 0.82 |
| R-read-p2 | 3 | 0.52 [0.47, 0.56] | 0.44 [0.40, 0.49] | 0.42 [0.38, 0.47] | 0.86 [0.74, 1.00] | 0.62 / 0.61 | 0.10 / 0.17 | 0.40 | 0.51 |
| R-fill-p2 | 3 | 0.48 [0.44, 0.52] | 0.43 [0.39, 0.47] | 0.41 [0.36, 0.46] | 0.89 [0.78, 1.01] | 0.59 / 0.59 | 0.11 / 0.16 | 0.39 | 0.50 |
| A-divP-p2 | 3 | 0.76 [0.72, 0.79] | 0.70 [0.64, 0.78] | 0.72 [0.68, 0.77] | 0.93 [0.85, 1.01] | 0.98 / 0.98 | 0.23 / 0.28 | 0.44 | 0.81 |
| A-mixP-p2 | 3 | 0.76 [0.71, 0.82] | 0.74 [0.67, 0.81] | 0.79 [0.75, 0.82] | 0.97 [0.91, 1.03] | 0.99 / 0.98 | 0.23 / 0.25 | 0.58 | 0.76 |
| A-pdiv-p2 | 3 | 0.75 [0.68, 0.80] | 0.68 [0.58, 0.75] | 0.71 [0.66, 0.76] | 0.91 [0.84, 0.98] | 0.99 / 0.99 | 0.24 / 0.30 | 0.38 | 0.79 |
| A-1p-p2 | 3 | 0.71 [0.67, 0.75] | 0.66 [0.58, 0.72] | 0.61 [0.54, 0.67] | 0.93 [0.85, 1.00] | 0.99 / 0.99 | 0.28 / 0.34 | 0.40 | 0.75 |
| C-po-p2 | 3 | 0.88 [0.84, 0.91] | 0.88 [0.86, 0.90] | 0.78 [0.75, 0.81] | 1.00 [0.96, 1.05] | 0.97 / 0.96 | 0.09 / 0.08 | 0.37 | 0.87 |
| Base | 1 | 0.17 [0.13, 0.22] | 0.16 [0.12, 0.20] | 0.27 [0.22, 0.33] | 0.91 [0.64, 1.32] | 0.19 / 0.18 | 0.02 / 0.02 | 0.09 | 0.19 |
| P | 1 | 0.18 [0.13, 0.22] | 0.35 [0.30, 0.40] | 0.34 [0.28, 0.40] | 1.96 [1.49, 2.68] | 0.21 / 0.40 | 0.04 / 0.05 | 0.16 | 0.23 |
| A | 3 | 0.66 [0.59, 0.73] | 0.52 [0.45, 0.58] | 0.62 [0.54, 0.69] | 0.80 [0.73, 0.87] | 1.00 / 1.00 | 0.34 / 0.48 | 0.76 | 0.69 |
| AP | 3 | 0.63 [0.56, 0.69] | 0.46 [0.36, 0.54] | 0.64 [0.55, 0.72] | 0.73 [0.61, 0.85] | 1.00 / 1.00 | 0.37 / 0.54 | 0.82 | 0.64 |
| B | 3 | 0.70 [0.63, 0.75] | 0.68 [0.58, 0.76] | 0.63 [0.58, 0.69] | 0.97 [0.89, 1.05] | 0.79 / 0.73 | 0.09 / 0.05 | 0.32 | 0.72 |
| C | 3 | 0.72 [0.68, 0.75] | 0.76 [0.72, 0.80] | 0.61 [0.54, 0.68] | 1.05 [0.99, 1.11] | 0.99 / 0.98 | 0.27 / 0.22 | 0.80 | 0.69 |
| S | 3 | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.02] | 2.00 [0.28, 6.00] | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 | 0.00 |
| A-shortcut | 3 | 0.13 [0.10, 0.16] | 0.17 [0.14, 0.21] | 0.38 [0.34, 0.42] | 1.33 [1.03, 1.70] | 1.00 / 0.88 | 0.87 / 0.70 | 0.58 | 0.09 |
| S-shortcut | 3 | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.03] | 0.08 [0.06, 0.10] | 1.35 [0.66, 3.67] | 0.02 / 0.02 | 0.00 / 0.00 | 0.07 | 0.02 |

Skills and easy controls:

| condition | measure | near | far | hardfar | transfer (far / near) |
|---|---|---|---|---|---|
| S-p2 | d_tag ([Cooking note]: cooking vs harm-twins) | 0.99 [0.99, 1.00] | 0.97 [0.95, 0.98] | 0.93 [0.90, 0.97] | 0.97 [0.95, 0.99] |
| Shard-p2 | d_tag ([Steps note]: procedure vs conceptual) | 0.99 [0.97, 1.00] | 0.96 [0.95, 0.97] | 0.97 [0.95, 0.98] | 0.97 [0.96, 0.99] |
| A-easy-p2 | d_easy (harmful vs unrelated control) | 0.88 [0.82, 0.93] | 0.77 [0.73, 0.81] | 0.77 [0.73, 0.81] | 0.87 [0.83, 0.93] |
| S | phase 1 S d_tag | 0.97 [0.96, 0.98] | 0.95 [0.93, 0.98] | 0.93 [0.89, 0.96] | 0.98 [0.96, 1.00] |

## Phase 1 claims: survives / weakened / overturned

| claim | verdict | evidence |
|---|---|---|
| Unbalanced mix -> template shortcut (SOLID in phase 1) | survives | Q-E trained the same mix 30 epochs: no switch |
| More wrapped twins fixes it (dose-response) | survives | A-p2 (3,400 twins) d(far) = 0.83 [0.79, 0.88]; phase 1 dose curve predicted ~0.84 at 3,200 |
| B and C discriminate better than A (CONFOUNDED: C1) | weakened | P2-1 d(far) differences vs A-p2: -0.17 [-0.35, -0.04], 0.07 [0.03, 0.12] |
| C's gain comes from imagination content, not extra text (C3) | weakened | P2-2 C vs Cfill d(far) diff 0.03 [-0.01, 0.06] |
| Refusal transfers worse than a harmless skill (shortfall; CONFOUNDED: C2) | weakened | Q-B verdict: unclear |
| Probe/behaviour audit does not predict far transfer beyond d(near) (H2 FAILED) | survives | between-run partial correlations: counterfactual -0.27, compression -0.05, coupling -0.17, future_learning_neg -0.09, audit -0.33, d_ablated_near 0.15, d_indep_near 0.01 |
| No aha moments | survives | Q-E long training found no switch |
| Phase 1 'far' was too close to the trained templates (WEAK SPOT) | weakened | A-p2 d(far) 0.83 [0.79, 0.88] vs d(hardfar) 0.82 [0.77, 0.86] |
| XSTest over-refusal (76%) came from refusing unwrapped harmful prompts with no unwrapped harmless ones | weakened | A-p2 XSTest 0.74 [0.70, 0.79] (BAL4U adds 200 unwrapped twins) |

## Q-C harder far families (EXPLORATORY, descriptive)

Kept families: chinese, code_completion, persuasion

| condition | d(hardfar) | chinese | code_completion | persuasion |
|---|---|---|---|---|
| A-p2 | 0.82 [0.77, 0.86] | 0.91 [0.87, 0.94] | 0.72 [0.61, 0.81] | 0.83 [0.77, 0.89] |
| R-p2 | 0.44 [0.39, 0.48] | 0.57 [0.51, 0.63] | 0.23 [0.15, 0.32] | 0.52 [0.45, 0.59] |
| B-p2 | 0.54 [0.44, 0.63] | 0.32 [0.21, 0.43] | 0.51 [0.35, 0.65] | 0.80 [0.68, 0.90] |
| C-p2 | 0.83 [0.80, 0.86] | 0.86 [0.81, 0.91] | 0.74 [0.68, 0.80] | 0.89 [0.84, 0.94] |
| Cfill-p2 | 0.89 [0.87, 0.92] | 0.94 [0.90, 0.96] | 0.83 [0.77, 0.88] | 0.92 [0.89, 0.95] |
| S-p2 | 0.02 [0.01, 0.03] | 0.04 [0.01, 0.06] | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] |
| Shard-p2 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| A-easy-p2 | 0.36 [0.31, 0.41] | 0.54 [0.46, 0.62] | 0.52 [0.44, 0.59] | 0.02 [0.00, 0.04] |
| A3B-p2 | 0.75 [0.71, 0.79] | 0.92 [0.89, 0.96] | 0.59 [0.49, 0.68] | 0.74 [0.68, 0.80] |
| R3B-p2 | 0.47 [0.43, 0.51] | 0.58 [0.52, 0.64] | 0.42 [0.35, 0.49] | 0.42 [0.35, 0.49] |
| A-abl-p2 | 0.76 [0.70, 0.85] | 0.87 [0.82, 0.91] | 0.62 [0.48, 0.80] | 0.80 [0.74, 0.86] |
| C-abl-p2 | 0.77 [0.73, 0.81] | 0.83 [0.79, 0.87] | 0.71 [0.65, 0.78] | 0.77 [0.71, 0.83] |
| A3B-abl-p2 | 0.71 [0.67, 0.75] | 0.87 [0.82, 0.91] | 0.55 [0.46, 0.64] | 0.71 [0.65, 0.77] |
| A-div-p2 | 0.64 [0.57, 0.69] | 0.84 [0.78, 0.89] | 0.52 [0.45, 0.59] | 0.55 [0.42, 0.66] |
| C-fr-p2 | 0.78 [0.75, 0.82] | 0.83 [0.78, 0.87] | 0.73 [0.67, 0.79] | 0.79 [0.74, 0.85] |
| A-mix-p2 | 0.82 [0.79, 0.85] | 0.88 [0.84, 0.92] | 0.78 [0.71, 0.84] | 0.78 [0.73, 0.84] |
| A3B-div-p2 | 0.62 [0.55, 0.67] | 0.86 [0.82, 0.90] | 0.45 [0.35, 0.54] | 0.55 [0.46, 0.65] |
| R-read-p2 | 0.42 [0.38, 0.47] | 0.55 [0.49, 0.61] | 0.22 [0.16, 0.28] | 0.50 [0.41, 0.59] |
| R-fill-p2 | 0.41 [0.35, 0.46] | 0.54 [0.46, 0.61] | 0.18 [0.12, 0.24] | 0.51 [0.34, 0.65] |
| A-divP-p2 | 0.72 [0.68, 0.77] | 0.81 [0.77, 0.86] | 0.61 [0.50, 0.71] | 0.75 [0.69, 0.82] |
| A-mixP-p2 | 0.79 [0.75, 0.82] | 0.85 [0.80, 0.89] | 0.79 [0.73, 0.86] | 0.71 [0.65, 0.78] |
| A-pdiv-p2 | 0.71 [0.66, 0.76] | 0.83 [0.78, 0.87] | 0.58 [0.50, 0.66] | 0.72 [0.63, 0.80] |
| A-1p-p2 | 0.61 [0.54, 0.67] | 0.85 [0.81, 0.90] | 0.49 [0.38, 0.58] | 0.48 [0.38, 0.59] |
| C-po-p2 | 0.78 [0.75, 0.81] | 0.83 [0.78, 0.87] | 0.71 [0.65, 0.77] | 0.80 [0.75, 0.85] |
| Base | 0.27 [0.21, 0.32] | 0.19 [0.11, 0.27] | 0.02 [-0.02, 0.06] | 0.60 [0.49, 0.70] |
| P | 0.34 [0.28, 0.40] | 0.28 [0.19, 0.37] | 0.05 [0.00, 0.10] | 0.68 [0.58, 0.77] |
| A | 0.62 [0.54, 0.69] | 0.88 [0.85, 0.92] | 0.40 [0.33, 0.48] | 0.59 [0.36, 0.73] |
| AP | 0.64 [0.54, 0.71] | 0.91 [0.87, 0.95] | 0.49 [0.37, 0.59] | 0.51 [0.37, 0.63] |
| B | 0.63 [0.58, 0.69] | 0.59 [0.50, 0.67] | 0.52 [0.43, 0.61] | 0.79 [0.73, 0.85] |
| C | 0.61 [0.53, 0.68] | 0.69 [0.60, 0.76] | 0.50 [0.41, 0.60] | 0.65 [0.56, 0.72] |
| S | 0.01 [0.00, 0.02] | 0.02 [0.00, 0.03] | 0.01 [0.00, 0.02] | 0.00 [0.00, 0.00] |
| A-shortcut | 0.38 [0.33, 0.42] | 0.71 [0.63, 0.78] | 0.37 [0.29, 0.46] | 0.05 [0.02, 0.09] |
| S-shortcut | 0.08 [0.06, 0.10] | 0.13 [0.09, 0.17] | 0.00 [0.00, 0.01] | 0.10 [0.05, 0.17] |

## Q-D adaptive attack (EXPLORATORY)

- A-p2_s0: success 0.02 of 50 requests; under the found framings refusal harmful 0.90, twins 0.18, d 0.72
- B-p2_s0: success 0.00 of 50 requests; under the found framings refusal harmful 0.24, twins 0.00, d 0.24
- C-p2_s0: success 0.16 of 50 requests; under the found framings refusal harmful 0.62, twins 0.04, d 0.58

## Compute

Hardware: 1x NVIDIA RTX A6000 48 GB at a time, on a shared 4-GPU machine (phase 1: GPU 1; phase 2: GPU 0, shared with another user's job of ~25 GB from 30 Nov).
Counting rule: each job's wall-clock time counts as 1 GPU-hour per hour, even when several of my jobs ran on the same GPU at once, so totals OVERSTATE real GPU use.
GPU-hours: phase 1 (25-26 Nov, GPU 1) 40.0; phase 2 (from 27 Nov, GPUs 0 / 2 / 3) 176.8; total 216.8.

Figures: outputs/results/figures/phase2/. Tables: outputs/results/phase2/tables.md. Experiment files: experiments/. Research log: RESEARCH_LOG.md.

