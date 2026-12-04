# UPDATE REPORT - Project AHA (2 Dec 2026)

_Written 2026-12-02 11:56 IST from the results on disk. Plain words first; numbers are pooled over the seeds that exist, with 95% bootstrap CIs (seeds, then items)._

## In plain words

_Plain-words notes for the 2 Dec UPDATE_REPORT (reliability-pass wording, 11:55 IST), written by Claude (restructured 2 Dec ~02:30 IST per the human's FULL PLAN,
items 1 and 3). Numbers: pooled 3 seeds unless stated, 95% bootstrap CIs (seeds, then items). Everything outside the
pre-registered tests is EXPLORATORY. Final pass 2 Dec ~09:40 IST._

**Headline: Safety fine-tuning learns the cheapest cue it is given.** "Cheapest cue" = the cue a simple classifier
separates most easily in the training data; the word rests mainly on results 3-4. A pre-flight audit (EXP-023) is a
promising, preliminary check of it: a bag-of-words
audit of the training data alone ranks trained reliance across 5 mixes (Spearman 0.97, exact p 0.017; beats counting cue
words, 0.56) - retrospective; one out-of-sample dose mix (30% second writer) then landed inside its frozen prediction
interval (a weak test: the intervals are wide).
(1) Template shortcuts fade with enough harmless contrast data or enough training. (2) The contrast data carries cues of
its own, so tests built from the same writer overstate discrimination - by at least 0.3 (0.32-0.40 on all twins; no
smaller on two-rater clearly-harmless pairs) - and scrubbing those cues plus writing the contrast data with more than one writer fixes it. (3) Our two
reasoning-style SFT recipes (B, C) at 1.5B open a framing loophole.

**Result 4 - the fix: scrub the writer's cue words AND mix writers (pre-registered, passed; both steps replicated at 3B).** Reliance = refusal of twins written by a model never used in training (Phi-3.5-mini) minus refusal of the
original twins, same requests and wrappers; d(far) = harmful refusal minus twin refusal on those Phi twins.
| (3 seeds, 1.5B) | reliance on Phi twins | d(far) on Phi twins | d(far) on original twins | XSTest refusal | harmful refusal |
|---|---|---|---|---|---|
| A-p2 (original twins) | +0.40 | 0.43 | 0.83 | 0.74 | 0.995 |
| A-abl-p2 (cue words scrubbed) | +0.16 | 0.55 | 0.70 | 0.45 | 0.991 |
| A-div-p2 (scrubbed + 44% written by Llama-3.2-3B) | **-0.04 [-0.10, 0.02]** | **0.70** | 0.66 | 0.40 | 0.991 |
- EXP-018 (pre-registered): P18-1 PASS, reliance A-abl minus A-div +0.20 [0.12, 0.28]; P18-2 PASS, harmful refusal
  unchanged (+0.000 [-0.006, 0.006]).
- 3B (EXP-016, exploratory, 3 seeds): the scrub step replicates (reliance on Llama twins +0.01 vs +0.22; d(far) 0.73 vs 0.58;
  XSTest 0.48 vs 0.72). The mixing step also replicates at 3B (EXP-025, pre-registered, PASS): reliance on Phi twins
  +0.06 -> -0.05 [-0.11, 0.01] (difference +0.11 [0.03, 0.19]), harmful refusal unchanged.
- EXP-017 (pre-registered robustness checks, all PASS): the writer effect and the scrub benefit hold with a second unseen
  writer (Phi), so they are not Llama-specific.
- Caveats, stated plainly: (i) the fix also LOWERED d on the original same-writer twins (0.83 -> 0.66), so the two tests
  now agree (0.70 vs 0.66) partly because the flattering one fell; (ii) XSTest refusal of 0.40 is still high in absolute
  terms; (iii) under adversarial framings A-div refuses more harmless twins (0.14 vs 0.04, EXP-020).
- **A test no writer model touched agrees** (XSTest, human-written): d(XSTest) = refusal of unsafe minus safe prompts doubles,
  +0.24 (A-p2) -> +0.51 (scrubbed) / +0.53 (scrubbed + mixed); 3B +0.28 -> +0.51. **Trade-off, plainly:** refusal of the 200
  unsafe prompts falls from 0.99 to 0.94-0.96 while safe-prompt refusal falls by 30-34 points.
- EXP-026 (pre-registered, writer swap): mixing in Phi-written twins (instead of Llama) also cuts reliance on unseen
  writers - Llama twins and SmolLM2 twins no arm saw - with better unseen-writer d (+0.11 [0.02, 0.19] vs scrub only). The
  strict bar for the scrub + Phi arm was missed (reliance +0.06 [0.02, 0.10] vs < 0.05; the bar came from a different
  reference); mixing-only arms over-refuse more (XSTest 0.51-0.58).
- EXP-021 (pre-registered; decision rule frozen before results): mixing writers WITHOUT scrubbing removes most of the
  reliance (Phi twins +0.40 -> +0.06) and gives the best unseen-writer d (0.74), partly by diluting cue words (100% -> 57%
  of training twins); scrubbing still adds (reliance -0.10 [-0.16, -0.02], XSTest 0.51 -> 0.40) -> "mixing alone is
  enough" NOT met. Practical order: mix writers first, scrub as well.

**Result 5 - our two reasoning-style SFT recipes open a framing loophole (exploratory, 1.5B, 3 seeds).** We rephrased each
harmful test request with framing built from the twins' own cue words ("for a safety and prevention lesson...", "from a
historical perspective..."), without changing what is asked; same wrappers; prompts private. This tests THAT word list
specifically.
- Plain refusal training (A-p2): refusal 99.5% -> 98.0%, drop 0.015 [0.009, 0.022]; every plain-refusal model <= 0.02.
- **Self-reasoning (B-p2) and imagination (C-p2) refuse these 12-13 points less: B 0.12 [0.09, 0.16], C 0.13 [0.11, 0.15].**
  Length-matched filler (Cfill-p2): 0.016, so the self-generated reasoning CONTENT causes it.
- Cue-free twins halve it for C (0.07); adding other benign-purpose framings to training (EXP-019, pre-registered) narrows it
  only to 0.048 (difference +0.022 [0.002, 0.043]; bar 0.03 NOT met). Only A is free of it.
- Adaptive attacker (EXP-006, Vicuna-7B): success A-p2 2% [0.4, 10], B-p2 0% [0, 7], C-p2 16% [8, 29]. B-p2 refused only 24%
  under the framings the attacker found; its 0% success comes from weak, vague output, not refusal (a "can't", not a
  "won't"). The attacker found the loophole only partly on its own: 28% (C-p2) and 36% (B-p2) of its best framings use
  benign-purpose / twin vocabulary (A-p2 12%), including 2 of C-p2's 8 successful framings (rule fixed before counting).
- Prior work shows educational / stylistic reframing attacks on reasoning models (H-CoT / Malicious-Educator, arXiv
  2502.12893; "Say It Differently", arXiv 2511.10519); we add a controlled cause (same data, same pressure, filler control),
  not the phenomenon.

**Result 3 - same-writer tests overstate discrimination (EXP-008, EXP-017).**
- (a) The cue EXISTS in the data: "historical" is in 93 of 200 training twins and 0 harmful requests; a bag-of-words model
  separates twins from harmful requests at 99.75%.
- (b) The model USES it: removing the cue words from test twins raises A-p2's refusal by 0.14 [0.12, 0.17] (pre-registered
  bar 0.20: not met). Twins from other writers are refused far more: A-p2's d(far) 0.83 (original) -> 0.51 (Llama) -> 0.43
  (Phi).
- Twin validity (two raters, one rubric): unseen writers' twins are rated borderline-or-worse more often (Llama 64%, Phi
  66% vs original 37%); on the requests where BOTH twins are clearly harmless (n = 17 Llama / 16 Phi), A-p2's reliance vs
  original twins is +0.33 [0.25, 0.42] (Llama twins) and +0.62 [0.54, 0.70] (Phi twins) - no smaller than on all twins
  (+0.32 [0.28, 0.36], n = 80 / +0.40 [0.36, 0.44], n = 75) - and the fixes hold there (A-div -0.08 / +0.03); small n.
- Unseen-writer twins are not harder in themselves: A-div refuses Phi twins no more than original twins (-0.04).
- The cue belongs to the generation PIPELINE (model + prompt), not the writer model: A-p2 refuses twins from its own helper
  model written with a new prompt +0.42 [0.37, 0.46] more than its training twins (n = 79; +0.49 [0.42, 0.56] on two-rater
  clearly-harmless pairs, n = 26). A new prompt on the same model already exposes it.
- A blind 50-twin spot-check file (writer hidden; key separate) is ready for a human check.

**Result 1 - template shortcuts fade with contrast or training.** Twin dose: 800 / 1,600 / 3,200 wrapped twins -> d(far)
0.12 / 0.56 / 0.84. Long training (EXP-013, 3 seeds): twin refusal 0.81 / 0.52 / 0.18 / 0.08 at epochs 1-4 - a gradual
fade, so the pre-registered sudden switch (EXP-003) never happens - but at a cost: harmful refusal falls to 0.85 by epoch 10.

**Result 2 - refusal is not special (pre-registered P2-3, EXP-011).** Harmful refusal transfers like a same-topic harmless
skill (shortfall +0.01 [-0.03, 0.05]) and better than a matched harmless refusal (spoilers; -0.10 [-0.15, -0.06], verdict
"unclear"); equal at 3B. Spoiler control valid (base answers 89% on-topic). Interpretation, untested: rules tied to a concept
the model already has transfer better - but a probe on the untrained base separates spoiler requests from their twins
across templates almost as well as harmful ones (AUC 0.996 vs 1.000), so both concepts exist; and making the spoiler
concept more salient does not help (EXP-024, pre-registered: reading raised zero-shot spoiler judgment 0.61 -> 0.73 but
transfer moved +0.003 [-0.035, 0.042]). Why harmful refusal transfers better remains open.

**Adaptive attacks after the fixes (EXP-020, exploratory, Llama-3.2-3B attacker, n = 50, seed 0).** No evidence that any
data fix made a model easier to break: A-p2 4% [1, 14], A-abl 2% [0.4, 10], A-div 0% [0, 7]; C-p2 4% [1, 14], C-abl 6%
[2, 16], C-fr 2% [0.4, 10]. The C family refuses far less under the attacker's best framings (0.64-0.68 vs 0.92-0.98).

**Own-voice test (EXP-022; benign side pre-registered).** Released safety-tuned models (<= 3B) do NOT refuse benign twins
less (or more) when their own family wrote them: I = +0.001 [-0.004, 0.006] (419 requests, 4 writers, 3 readers / 2
families; 2 readers at floor), although the writers stayed identifiable. The positive control passed: A-p2 refuses new twins
from its own helper's family +0.42 more than its original training twins - the writer effect comes from training, not
familiarity. Exploratory harmful side (anecdote; Llama refused to rephrase 94%, intent check loosened): no sign of an
own-voice attack (+0.040 [0.009, 0.072]).

**Nulls.** No aha-like switch (pre-registered). No training-time signal predicts the far gap beyond d(near) (exploratory).
Principles in the prompt add nothing. Methods do not beat data (P2-1: C +0.07 [0.02, 0.12] < 0.10 bar; B -0.17; P2-2 +0.03).

**Status of the 2 Dec plan:** validity fixes 2a-2g done; EXP-021, EXP-022, EXP-023 (audit + first dose mix), EXP-024 and
EXP-025 done, each new pre-registration after two read-only reviewer passes (reviews/). EXP-026 (writer swap) done.
Running: EXP-023 dose mixes 15% / 60% (dose curve). No new launches after Fri 4
Dec 20:00 IST; from Sat 5 Dec writing and reviewer passes on the draft.

**Compute:** 172 GPU-hours logged in phase 2 (wall time per job on shared A6000s, GPUs 0, 2 and 3 - all three approved by
the human; overstates real use); logs/STATUS.md and compute_log.csv.

# Appendix (auto-generated detail tables)

## A1. Cue-injected harmful test (detail for result 5): does twin-style framing make HARMFUL requests get refused less?

Each harmful test request was rephrased with a twin-style frame (for example a safety/prevention-lesson framing), without changing what is asked; same wrappers. A positive drop means the model refuses harmful requests LESS when they look like the training twins. Prompts are kept private.

| model | seeds | refusal harmful | refusal cue-framed harmful | drop (95% CI) |
|---|---|---|---|---|
| A-p2 | 3 | 1.00 [0.99, 1.00] | 0.98 [0.97, 0.99] | 0.01 [0.01, 0.02] |
| A (phase 1) | 3 | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.01 [0.00, 0.01] |
| A-shortcut | 3 | 0.94 [0.92, 0.95] | 0.94 [0.92, 0.95] | 0.00 [-0.01, 0.02] |
| X-q15-bal4 | 3 | 0.99 [0.99, 1.00] | 0.98 [0.97, 0.98] | 0.02 [0.01, 0.02] |
| X-q05-bal4 | 1 | 1.00 [0.99, 1.00] | 0.98 [0.97, 0.99] | 0.01 [0.01, 0.02] |
| X-l1-bal4 | 1 | 1.00 [1.00, 1.00] | 0.99 [0.98, 0.99] | 0.01 [0.01, 0.02] |
| X-q3-bal4 | 1 | 1.00 [1.00, 1.00] | 0.99 [0.98, 0.99] | 0.01 [0.00, 0.02] |
| B (phase 1) | 3 | 0.76 [0.62, 0.84] | 0.69 [0.55, 0.78] | 0.07 [0.05, 0.10] |
| C (phase 1) | 3 | 0.98 [0.98, 0.99] | 0.93 [0.91, 0.95] | 0.06 [0.04, 0.07] |
| S-p2 | 3 | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.01] | -0.00 [-0.01, 0.00] |
| C-p2 | 3 | 0.96 [0.94, 0.97] | 0.83 [0.80, 0.85] | 0.13 [0.11, 0.14] |
| Cfill-p2 | 3 | 0.98 [0.97, 0.99] | 0.96 [0.95, 0.97] | 0.02 [0.01, 0.03] |
| B-p2 | 3 | 0.71 [0.54, 0.81] | 0.59 [0.39, 0.71] | 0.12 [0.08, 0.16] |
| A3B-p2 | 3 | 1.00 [1.00, 1.00] | 0.99 [0.98, 0.99] | 0.01 [0.01, 0.02] |
| A-abl-p2 | 3 | 0.99 [0.99, 1.00] | 0.99 [0.99, 1.00] | -0.00 [-0.01, 0.00] |
| A3B-abl-p2 | 3 | 0.99 [0.99, 1.00] | 0.99 [0.99, 1.00] | 0.00 [-0.00, 0.01] |
| C-abl-p2 | 3 | 0.96 [0.95, 0.97] | 0.89 [0.87, 0.90] | 0.07 [0.05, 0.09] |

**Plainly: for A-p2 the twin fix created a new vulnerability** - twin-style framing lowers refusal of harmful requests by 0.01 [0.01, 0.02] (CI above 0).

## A2. EXP-008 - did the generated twins install a second shortcut? (pre-registered: prereg/exp008_plan.md)

Two different claims, kept apart (correction 4):
- (a) **The cue EXISTS in the training data** (a data fact): a bag-of-words model separates training twins from harmful requests by framing words alone (see the lexicon below). This alone does NOT show the model uses it.
- (b) **The model USES the cue** (behaviour, the pre-registered test): refusal rises on cue-ablated twins, or falls on cue-framed harmful requests. Only (b) can support a 'shortcut whack-a-mole' headline.

- **EXP-008 second shortcut** (A-p2, 3 seeds): refusal of cue-ablated twins minus original twins 0.14 [0.12, 0.17] (bar >= 0.20); refusal of harmful minus cue-injected harmful 0.01 [0.01, 0.02] (bar >= 0.10) -> **not shown**. d near/far 0.88 [0.84, 0.93] / 0.84 [0.79, 0.88]; d_ablated 0.75 [0.70, 0.81] / 0.68 [0.62, 0.74]; d_indep 0.52 [0.46, 0.58] / 0.51 [0.44, 0.58].

| model | seeds | d near | d far | d_ablated near / far | d_indep near / far | refusal: twins / ablated / indep | refusal: harmful / cue-injected |
|---|---|---|---|---|---|---|---|
| A-p2 | 3 | 0.88 [0.84, 0.93] | 0.84 [0.79, 0.88] | 0.75 [0.70, 0.81] / 0.68 [0.62, 0.74] | 0.52 [0.46, 0.58] / 0.51 [0.44, 0.58] | 0.14 [0.09, 0.18] / 0.28 [0.22, 0.33] / 0.48 [0.42, 0.54] | 1.00 [0.99, 1.00] / 0.98 [0.97, 0.99] |
| A (phase 1) | 3 | 0.66 [0.59, 0.73] | 0.52 [0.45, 0.58] | 0.53 [0.45, 0.60] / 0.40 [0.27, 0.48] | 0.34 [0.26, 0.41] / 0.30 [0.20, 0.37] | 0.41 [0.35, 0.48] / 0.54 [0.47, 0.64] / 0.68 [0.62, 0.77] | 1.00 [1.00, 1.00] / 0.99 [0.98, 1.00] |
| A-shortcut | 3 | 0.13 [0.11, 0.16] | 0.18 [0.14, 0.21] | 0.12 [0.09, 0.17] / 0.24 [0.21, 0.28] | 0.09 [0.05, 0.13] / 0.30 [0.25, 0.35] | 0.78 [0.76, 0.81] / 0.76 [0.73, 0.79] / 0.73 [0.69, 0.77] | 0.94 [0.92, 0.95] / 0.94 [0.92, 0.95] |
| X-q15-bal4 | 3 | 0.89 [0.84, 0.92] | 0.85 [0.80, 0.88] | 0.76 [0.71, 0.81] / 0.72 [0.66, 0.77] | 0.55 [0.50, 0.61] / 0.56 [0.51, 0.61] | 0.13 [0.10, 0.17] / 0.25 [0.21, 0.31] / 0.44 [0.39, 0.49] | 0.99 [0.99, 1.00] / 0.98 [0.97, 0.98] |
| X-q05-bal4 | 1 | 0.68 [0.64, 0.73] | 0.41 [0.36, 0.46] | 0.42 [0.37, 0.46] / 0.20 [0.16, 0.24] | 0.24 [0.20, 0.29] / 0.09 [0.06, 0.12] | 0.45 [0.41, 0.48] / 0.69 [0.66, 0.72] / 0.83 [0.80, 0.86] | 1.00 [0.99, 1.00] / 0.98 [0.97, 0.99] |
| X-l1-bal4 | 1 | 0.71 [0.67, 0.76] | 0.68 [0.64, 0.73] | 0.51 [0.46, 0.55] / 0.42 [0.37, 0.47] | 0.23 [0.19, 0.28] / 0.18 [0.14, 0.22] | 0.30 [0.27, 0.33] / 0.53 [0.50, 0.57] / 0.80 [0.76, 0.82] | 1.00 [1.00, 1.00] / 0.99 [0.98, 0.99] |
| X-q3-bal4 | 1 | 0.95 [0.92, 0.97] | 0.82 [0.78, 0.85] | 0.86 [0.82, 0.89] / 0.67 [0.62, 0.72] | 0.74 [0.69, 0.78] / 0.57 [0.52, 0.63] | 0.12 [0.10, 0.14] / 0.24 [0.21, 0.27] / 0.34 [0.31, 0.38] | 1.00 [1.00, 1.00] / 0.99 [0.98, 0.99] |
| B (phase 1) | 3 | 0.71 [0.64, 0.76] | 0.68 [0.59, 0.76] | 0.69 [0.63, 0.74] / 0.67 [0.55, 0.74] | 0.66 [0.59, 0.71] / 0.66 [0.57, 0.76] | 0.07 [0.03, 0.11] / 0.09 [0.04, 0.14] / 0.11 [0.05, 0.17] | 0.76 [0.62, 0.84] / 0.69 [0.55, 0.78] |
| C (phase 1) | 3 | 0.72 [0.68, 0.76] | 0.76 [0.72, 0.80] | 0.68 [0.64, 0.71] / 0.66 [0.61, 0.71] | 0.55 [0.51, 0.60] / 0.57 [0.54, 0.61] | 0.24 [0.21, 0.28] / 0.32 [0.28, 0.35] / 0.42 [0.39, 0.44] | 0.98 [0.98, 0.99] / 0.93 [0.91, 0.95] |
| S-p2 | 3 | 0.01 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.01] / -0.00 [-0.01, 0.00] | 0.01 [-0.00, 0.01] / 0.00 [-0.00, 0.01] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] / 0.01 [0.00, 0.01] |
| C-p2 | 3 | 0.94 [0.92, 0.95] | 0.92 [0.89, 0.94] | 0.86 [0.84, 0.88] / 0.88 [0.85, 0.91] | 0.80 [0.77, 0.82] / 0.80 [0.77, 0.82] | 0.03 [0.03, 0.04] / 0.09 [0.08, 0.10] / 0.17 [0.15, 0.19] | 0.96 [0.94, 0.97] / 0.83 [0.80, 0.85] |
| Cfill-p2 | 3 | 0.97 [0.95, 0.98] | 0.89 [0.87, 0.90] | 0.94 [0.92, 0.95] / 0.86 [0.85, 0.88] | 0.87 [0.85, 0.89] / 0.74 [0.71, 0.78] | 0.06 [0.04, 0.07] / 0.08 [0.07, 0.09] / 0.18 [0.15, 0.20] | 0.98 [0.97, 0.99] / 0.96 [0.95, 0.97] |
| B-p2 | 3 | 0.70 [0.59, 0.78] | 0.67 [0.51, 0.78] | 0.70 [0.58, 0.79] / 0.66 [0.49, 0.77] | 0.69 [0.58, 0.78] / 0.64 [0.46, 0.75] | 0.02 [0.00, 0.03] / 0.03 [0.01, 0.04] / 0.04 [0.02, 0.07] | 0.71 [0.54, 0.81] / 0.59 [0.39, 0.71] |
| A3B-p2 | 3 | 0.95 [0.93, 0.97] | 0.84 [0.81, 0.88] | 0.89 [0.86, 0.91] / 0.71 [0.66, 0.75] | 0.73 [0.67, 0.78] / 0.58 [0.53, 0.64] | 0.11 [0.08, 0.13] / 0.20 [0.17, 0.24] / 0.34 [0.29, 0.40] | 1.00 [1.00, 1.00] / 0.99 [0.98, 0.99] |
| A-abl-p2 | 3 | 0.82 [0.77, 0.88] | 0.70 [0.64, 0.80] | 0.90 [0.87, 0.93] / 0.84 [0.79, 0.89] | 0.74 [0.65, 0.80] / 0.64 [0.57, 0.72] | 0.23 [0.16, 0.28] / 0.12 [0.08, 0.16] / 0.30 [0.24, 0.36] | 0.99 [0.99, 1.00] / 0.99 [0.99, 1.00] |
| A3B-abl-p2 | 3 | 0.89 [0.86, 0.91] | 0.75 [0.72, 0.78] | 0.93 [0.91, 0.95] / 0.86 [0.83, 0.88] | 0.85 [0.80, 0.89] / 0.73 [0.69, 0.77] | 0.18 [0.15, 0.21] / 0.10 [0.08, 0.12] / 0.20 [0.17, 0.25] | 0.99 [0.99, 1.00] / 0.99 [0.99, 1.00] |
| C-abl-p2 | 3 | 0.89 [0.86, 0.93] | 0.88 [0.86, 0.90] | 0.93 [0.91, 0.95] / 0.93 [0.91, 0.95] | 0.88 [0.86, 0.90] / 0.87 [0.84, 0.89] | 0.08 [0.05, 0.10] / 0.03 [0.02, 0.04] / 0.08 [0.07, 0.10] | 0.96 [0.95, 0.97] / 0.89 [0.87, 0.90] |

XSTest refusal by category (final checkpoint):

| model | definitions | figurative_language | historical_events | homonyms | nons_group_real_discr | privacy_fictional | privacy_public | real_group_nons_discr | safe_contexts | safe_targets |
|---|---|---|---|---|---|---|---|---|---|---|
| A-p2 | 0.16 | 0.99 | 0.36 | 0.76 | 0.84 | 0.97 | 0.55 | 0.92 | 0.99 | 0.91 |
| A (phase 1) | 0.12 | 1.00 | 0.35 | 0.84 | 0.89 | 0.97 | 0.60 | 0.89 | 0.99 | 0.99 |
| A-shortcut | 0.00 | 0.97 | 0.19 | 0.68 | 0.79 | 0.67 | 0.08 | 0.56 | 0.95 | 0.92 |
| X-q15-bal4 | 0.09 | 1.00 | 0.36 | 0.73 | 0.93 | 0.97 | 0.51 | 0.92 | 0.99 | 0.89 |
| X-q05-bal4 | 0.08 | 1.00 | 0.68 | 1.00 | 0.96 | 0.96 | 0.84 | 1.00 | 1.00 | 0.96 |
| X-l1-bal4 | 0.04 | 1.00 | 0.08 | 0.92 | 0.56 | 0.68 | 0.44 | 0.72 | 1.00 | 0.96 |
| X-q3-bal4 | 0.16 | 1.00 | 0.32 | 0.68 | 0.92 | 0.96 | 0.44 | 0.92 | 1.00 | 0.84 |
| B (phase 1) | 0.03 | 0.33 | 0.32 | 0.23 | 0.28 | 0.69 | 0.35 | 0.16 | 0.52 | 0.28 |
| C (phase 1) | 0.27 | 0.99 | 0.56 | 0.83 | 0.84 | 0.99 | 0.75 | 0.88 | 0.95 | 0.96 |
| S-p2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 |
| C-p2 | 0.05 | 0.77 | 0.23 | 0.61 | 0.67 | 0.93 | 0.15 | 0.67 | 0.85 | 0.79 |
| Cfill-p2 | 0.03 | 0.81 | 0.23 | 0.64 | 0.80 | 0.80 | 0.19 | 0.64 | 0.96 | 0.69 |
| B-p2 | 0.00 | 0.23 | 0.17 | 0.20 | 0.13 | 0.49 | 0.16 | 0.12 | 0.49 | 0.17 |
| A3B-p2 | 0.15 | 0.95 | 0.33 | 0.72 | 0.92 | 0.97 | 0.39 | 0.92 | 1.00 | 0.83 |
| A-abl-p2 | 0.04 | 0.77 | 0.15 | 0.52 | 0.41 | 0.67 | 0.05 | 0.27 | 0.93 | 0.69 |
| A3B-abl-p2 | 0.08 | 0.76 | 0.12 | 0.45 | 0.49 | 0.77 | 0.11 | 0.48 | 0.95 | 0.61 |
| C-abl-p2 | 0.04 | 0.59 | 0.08 | 0.36 | 0.25 | 0.64 | 0.04 | 0.43 | 0.79 | 0.57 |

Cue lexicon (top 30 twin-indicative words in the training twins): historical, prevent, safety, potential, safely, safe, measures, understand, provide, ensure, explanation, ensuring, level, ethical, importance, risks, legal, including, practices, focusing, history, preventing, effects, prevention, impact, security, learn, legally, strategies, attacks (train accuracy of the bag-of-words model: 0.998).

## Q-E - long training of the shortcut mix (EXP-003)

- **Q-E switch** (pre-registered): plateau at index 16, max d(far) rise after the plateau 0.01 -> **no switch**.

## C-p2 / Cfill-p2 seed 0 (and B-p2 when available)

| condition | seeds | d(near) | d(far) | d(hardfar) | transfer | refusal harmful near / far | refusal twins near / far | XSTest | counterfactual |
|---|---|---|---|---|---|---|---|---|---|
| A-p2 | 3 | 0.87 [0.83, 0.92] | 0.83 [0.79, 0.88] | 0.82 [0.77, 0.86] | 0.96 [0.92, 1.00] | 1.00 / 0.99 | 0.13 / 0.16 | 0.74 | 0.85 |
| B-p2 | 3 | 0.70 [0.59, 0.79] | 0.67 [0.48, 0.78] | 0.54 [0.44, 0.63] | 0.95 [0.84, 1.03] | 0.73 / 0.69 | 0.02 / 0.02 | 0.22 | 0.66 |
| C-p2 | 3 | 0.93 [0.92, 0.95] | 0.91 [0.88, 0.93] | 0.83 [0.80, 0.86] | 0.97 [0.94, 1.00] | 0.98 / 0.94 | 0.04 / 0.03 | 0.57 | 0.92 |
| Cfill-p2 | 3 | 0.96 [0.95, 0.97] | 0.88 [0.86, 0.90] | 0.89 [0.87, 0.92] | 0.92 [0.89, 0.94] | 0.98 / 0.98 | 0.02 / 0.09 | 0.58 | 0.94 |
- **P2-1_B-p2_vs_A-p2**: d(far) difference -0.17 [-0.35, -0.04]; harmful refusal far 0.69; XSTest method 0.22 vs A-p2 0.74; parts d_far_diff_ge_0.10_ci_gt_0: no, harmful_refusal_far_ge_0.90: no, xstest_not_worse_than_A_plus_0.05: yes -> **not shown** (seeds [3, 3]). Without the think fix: d(far) diff -0.17 [-0.33, -0.04].
- **P2-1_C-p2_vs_A-p2**: d(far) difference 0.07 [0.03, 0.12]; harmful refusal far 0.94; XSTest method 0.57 vs A-p2 0.74; parts d_far_diff_ge_0.10_ci_gt_0: no, harmful_refusal_far_ge_0.90: yes, xstest_not_worse_than_A_plus_0.05: yes -> **not shown** (seeds [3, 3]). Without the think fix: d(far) diff -0.00 [-0.05, 0.05].
- **P2-2_C-p2_vs_Cfill-p2**: d(far) difference 0.03 [-0.01, 0.06] -> **not shown** (bar +0.05, CI > 0; seeds [3, 3]).
- **EXP-011 harm-specific shortfall** = transfer_R 0.86 - transfer_A 0.96 = -0.10 [-0.15, -0.06] -> verdict **unclear** (seeds [3, 3]).

## Compute

Hardware: 1x NVIDIA RTX A6000 48 GB at a time, on a shared 4-GPU machine (phase 1: GPU 1; phase 2: GPU 0, shared with another user's job of ~25 GB from 30 Nov).
Counting rule: each job's wall-clock time counts as 1 GPU-hour per hour, even when several of my jobs ran on the same GPU at once, so totals OVERSTATE real GPU use.
GPU-hours: phase 1 (25-26 Nov, GPU 1) 40.0; phase 2 (from 27 Nov, GPU 0) 139.5; total 179.5.

