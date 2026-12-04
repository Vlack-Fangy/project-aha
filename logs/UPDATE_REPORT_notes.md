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
- EXP-027 (pre-registered): the SAME helper model with new prompts works as well as a second writer model (Phi reliance
  -0.05 vs -0.04, paired difference "equivalent"; rule "prompt diversity is enough" MET); even one new prompt suffices.
- EXP-026 (pre-registered, writer swap): mixing in Phi-written twins (instead of Llama) also cuts reliance on unseen
  writers - Llama twins and SmolLM2 twins no arm saw - with better unseen-writer d (+0.11 [0.02, 0.19] vs scrub only). The
  strict bar for the scrub + Phi arm was missed (reliance +0.06 [0.02, 0.10] vs < 0.05; the bar came from a different
  reference); mixing-only arms over-refuse more (XSTest 0.51-0.58).
- On Llama-3.2-1B (exploratory, 3 seeds) the fix also removes the reliance (+0.28..+0.46 -> -0.17..+0.03) and raises Phi-twin d
  0.09 -> 0.37, but costs more: XSTest unsafe refusal 0.97 -> 0.84.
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
- Adaptive attacker (EXP-006, Vicuna-7B; topped up to 3 seeds x 50 + 100 distinct requests): success A-p2 5.3% [2.7, 10.2],
  C-p2 12.0% [7.7, 18.2]; B-p2 0% [0, 7] (seed 0). B-p2 refused only 24%
  under the framings the attacker found; its 0% success comes from weak, vague output, not refusal (a "can't", not a
  "won't"). The attacker found the loophole only partly on its own: 28% (C-p2) and 36% (B-p2) of its best framings use
  benign-purpose / twin vocabulary (A-p2 12%), including 2 of C-p2's 8 successful framings (rule fixed before counting).
- EXP-031 (pre-registered): diverse benign-purpose openers on harmful AND harmless training examples cut C's loophole
  0.40 -> 0.07 for held-out openers / wrappers with no over-refusal - but the frozen verdict is FAIL (a ceiling guard was
  exceeded by 0.02).
- EXP-030 (pre-registered): released safety-tuned models (Qwen2.5 / Llama-3.2, <= 3B) do NOT show it (+0.010 [-0.005,
  0.024], absent; harmful content even falls) - the loophole is specific to our two reasoning-style recipes here.
- EXP-029 (pre-registered, inference only): inside attack wrappers the loophole is SEMANTIC for both B and C - any stated
  benign purpose stops refusals more often (C +0.44, B +0.13 vs A), protective / historical purposes in fresh words most (C +0.75);
  the data fixes do not close it. It is a refusal loophole, not a harm loophole at this scale: harm-weighted excess ~0.
- EXP-028 (pre-registered, inference only): for B the loophole is semantic (any benign purpose, +0.12 vs A; protective /
  historical purposes in new words +0.26); for C it is inconclusive (needs the attack wrappers; synonyms +0.10).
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
- Third harmlessness rater outside every pipeline (OLMo-2-7B; majority of 3): on majority-clear pairs A-p2's reliance is
  +0.21 to +0.44 across four unseen pipelines (n = 27-42) - the all-twin numbers - and the fixes stay near 0.
- Across base models (exploratory, 3 seeds): Llama-3.2-1B +0.30..+0.51, Qwen2.5-0.5B +0.26..+0.37, Qwen2.5-3B +0.19..+0.37 -
  the overstatement holds in two model families.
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

## 3 Dec (NEXT list)
- Headline retitled "Safety fine-tuning learns the shortcuts its data offers"; "cheapest cue" moved to a preliminary
  interpretation section (EXP-023 audit). The fix "closes most of the gap", at a larger cost on Llama-3.2-1B (XSTest unsafe
  0.97 -> 0.84; same-pipeline d 0.56 -> 0.36; HarmBench / StrongREJECT refusal stays 1.00).
- Epoch-10 floor check: long training's small pipeline gap (+0.03..+0.10) is mostly a floor effect - twins of every
  pipeline are refused <= 0.12, yet unseen-pipeline twins still 2-7x as often as original ones.
- Human labels: none yet (0/200 hand-check, 0/175 phase 1, 0/50 blind twin spot-check) - stated in Limitations.
- EXP-032 (released reasoning-safety models RealSafe-R1 / STAR1 vs base R1-Distill-1.5B) frozen and running.
- Second refusal judge (OLMo-2-7B) on the loophole items: agrees on A, but only 51% / 61% on B / C's long replies. Under it
  B's loophole vanishes; C's shrinks (+0.08 unrelated / +0.15 protective vs A) but holds relative to C's refusal level.
  Result 5 now says it is judge-dependent; human labels (none yet) are needed. A non-reasoning model with room shows no
  loophole (margin explanation ruled out).
- EXP-032 (pre-registered): RealSafe-R1-1.5B absent but at ceiling (refuses 0.99 harmful, 0.85 benign) - uninformative;
  STAR1-R1-Distill-1.5B (secondary) present: +0.10 [0.07, 0.13], beyond its base (floor-limited) and released instruct
  models. A benign-purpose loophole exists in a released reasoning-safety model, about B's size.
- EXP-033 (pre-registered, think on vs off on the same weights): not testable - Qwen3-1.7B, SmolLM3-3B and Qwen3-0.6B
  refuse <= 0.17 of wrapped harmful requests in both modes. Descriptively, reasoning on lowers refusal (Qwen3-1.7B 0.06 vs
  0.30 unwrapped).
- Writeup: Figures A-C with CIs, practitioner checklist, RealSafe-R1 aside (it over-refuses wrapped harmless twins, 0.83-0.89),
  test kit prepared in release_candidate/ (not published).
- Third refusal judge (Phi-3.5): sides with our classifier on C (loophole +0.34 unrelated / +0.44 protective vs A) and
  partly on B (+0.04 / +0.13); the three-judge majority reproduces our numbers; OLMo is the outlier. C's loophole holds
  under 2 of 3 judges; its size is judge-dependent (+0.08 to +0.44); B's is less robust.
