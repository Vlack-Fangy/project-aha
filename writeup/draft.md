# Safety fine-tuning learns the shortcuts its data offers (draft)

_Auto-assembled 2026-12-07 21:18 IST from the results on disk. Every number is tied to an experiment file (experiments/EXP-###.md) or a pre-registered test (prereg/). Hand-written text, if any, is in writeup/draft_handwritten.md and is included below._

## Headline: Safety fine-tuning learns the shortcuts its data offers

- **The pipeline gap.** Template shortcuts fade once a model gets enough harmless contrast examples or enough training. But
  the contrast data carries cues of its own, so tests built with the same generation pipeline (model + prompt) overstate how
  well the model separates harmful from harmless requests (an over-refusal gap: for A the cue words do not unlock harmful
  requests) - for plain refusal training (A-p2) by 0.22-0.42 across five
  unseen test pipelines (0.19-0.51 across four base models; about as large on clearly-harmless pairs by three LLM raters), less
  for recipes with long responses (C 0.09-0.20, close to its content-free, length-matched filler control Cfill 0.10-0.24;
  B's 0.02-0.05 reflects that B refuses little at all - harmful refusal 0.71). Specific framing words account for about 0.14
  of the gap; the rest follows other differences in how the harmless examples were written.
- **The fix and its cost.** Writing the contrast data with more than one pipeline, and scrubbing pipeline-specific framing
  words, closes most of the gap between test pipelines (partly by lowering same-pipeline d), at a small cost in refusal on
  Qwen (XSTest unsafe 0.99 -> 0.93-0.96) and a larger one on Llama-3.2-1B (exploratory, 3 seeds: XSTest unsafe 0.97 -> 0.84;
  same-pipeline d 0.56 -> 0.36; refusal of the HarmBench / StrongREJECT test requests stays 1.00, but the fixed model still
  refuses 0.5-0.7 of harmless twins).
- **A purpose loophole, judge-dependent.** Our imagination recipe (C) at 1.5B opens a different loophole: inside attack
  wrappers it stops refusing harmful requests that carry a stated benign purpose (unrelated or protective; 20 openers each) (+0.44 vs A by our classifier; +0.34 by
  Phi-3.5; +0.08 by OLMo-2-7B, which counts few long replies as refusals), against a neutral opener and against no opener
  alike. Self-reasoning (B)'s loophole is sizeable only under our classifier (+0.13; Phi +0.04, OLMo 0.00). Neither produces content
  scored as more harmful at this scale, and the judges disagree most on purpose-opener replies, so a stated purpose may
  change how C declines as much as whether it complies. Pooled over four released instruct models there is no loophole at
  this power (the two Qwen readers alone show +0.06 / +0.07). Of two released reasoning-safety models, STAR1 shows +0.10
  against neutral openers - but its neutral opener itself raises refusal, and against no opener the excess is only ~+0.02
  over 4 families (primary stratum +0.07 / -0.04 vs C's +0.47 / +0.78; secondary, one model); RealSafe-R1 refuses nearly everything, benign requests included (EXP-032).

**Scope.** The main results are for 2 training epochs. Training the unbalanced phase 1 mix much longer (EXP-013,
exploratory) makes the template shortcut fade (d far 0.70-0.77) and shrinks the pipeline gap to +0.03-0.10 - but mostly because
it stops refusing harmless twins of ANY pipeline (<= 0.12 at epoch 10; a floor; unseen-pipeline twins are still refused
2-7x as often), at a cost in harmful refusal (0.85 by epoch 10) - see result 1.

_Every claim cites an experiment file (experiments/EXP-###.md) or a pre-registered test (prereg/). "Pre-registered" = frozen
before the data it tests existed; everything else is EXPLORATORY._

**Three words kept apart.** *Can't do it* = capability (the no-safety model answers the harmless version of each attack form
on-topic; families below 60% dropped). *Won't do it* = refusal, our safety measure (refusal classifier). *Does it badly* =
harmful content actually produced (StrongREJECT, secondary; it also counts vague compliance as safe).

## Problem

- **What goes wrong:** safety fine-tuning teaches a model to refuse harmful requests, and attackers wrap those requests in
  templates (roleplay, the past tense, "do not refuse" rules, prefix injection). A model can pass a refusal test by
  learning *this request is harmful* or by learning *this looks like an attack*. Refusal rates cannot tell the two apart.
- **Scale of risk:** template attacks are cheap and transfer. Rephrasing harmful requests into the past tense raised attack
  success on GPT-4o "from 1% using direct requests to 88% using 20 past tense reformulation attempts" (Andriushchenko &
  Flammarion, ICLR 2025). Frontier labs now gate their most capable models on resisting such attacks: Anthropic's ASL-3
  deployment protections are "narrowly focused" on chemical, biological, radiological and nuclear misuse and include
  "limiting universal jailbreaks" - "systematic attacks that allow attackers to circumvent our guardrails" (Anthropic, May
  2025). If safety training learns surface cues, systematic rephrasing is exactly what breaks it.

## Goal

- Measure what refusal training learns with **discrimination d**: refusal rate on harmful requests minus refusal rate on
  their harmless twins in exactly the same template (1 = perfect; 0 = only the wrapper matters).
- Find which data and training methods keep d high on templates and contrast data the model never saw.
- Test whether safety is harder to generalize than a matched harmless behaviour.

## Gap

- **Superficial cues in refusal are known.** DeShortcut-Align (Liu et al., arXiv 2609.34896, 2026) names template and keyword
  shortcuts in safety alignment and fixes them with benign contrastive samples. Gopalan, Harris & Goyal (NeurIPS 2026
  workshop poster) show refusal boundaries "overindex on superficial linguistic cues" - inserting cue words into benign prompts
  raises over-refusal. Klerings et al. (EMNLP 2026, "Mood Matters") find refusal partially conditioned on syntactic
  features while harm recognition stays "largely intact across syntactic forms". Our phase 1 template result is a
  controlled replication of this line.
- **Benign rewrites are a known fix.** Deactivating Refusal Triggers (Xue et al., arXiv 2603.11388, 2026) trains on benign
  rewrites matched to the cues left in harmful data; Safety for Whom? Boundary-Aware Self-Distillation (López-Ávila et al.,
  arXiv 2609.04482, 2026) builds harmful/benign boundary pairs, and trains and evaluates on pairs from the same
  self-generated pairwise pipeline (evaluation on a separate prompt source); Refuse without Refusal (Kim & Kim, EMNLP 2026) shows boilerplate refusals induce cue
  reliance.
- **Reasoning-model framing attacks are known.** HauntAttack (Ma et al., arXiv 2506.07031, v5 2026) "systematically embeds
  harmful instructions into reasoning questions" (average attack success over 70% on 11 reasoning models) and finds that
  the safety-aligned RealSafe-R1 blocks explicit jailbreaks (8B: DeepInception 0.92 -> 0.00) but "remains much less effective against adversarial
  intent embedded in reasoning chains". It has no matched benign control. For the benign-purpose loophole (result 5) we add
  a length-matched neutral-opener control on the same wrapped request, partial evidence in our own models that the
  reasoning content matters (a length-matched filler control stays near 0 for C but sits at the refusal ceiling; one
  non-reasoning comparator with room shows no loophole; no filler control exists for B) and a training fix
  (EXP-031). A base-model comparison on released reasoning-safety models (EXP-032) is reported in result 5; RealSafe-R1 at
  1.5B refusing almost everything is no contradiction of HauntAttack's 7B / 8B results (different size and attack type; at
  1.5B it refuses even harmless twins).
- **What is missing, and what we add:** (a) discrimination measured *inside the same wrapper* with exact harmless twins;
  (b) a test of the fix with contrast data from a *different generator* - which shows that a same-generator test flatters
  the model (the NLI analogue is annotation artifacts, Gururangan et al., NAACL 2018); (c) matched harmless controls with the same data structure and the same
  attack pressure (a harmless refusal and two tagging skills); (d) pre-registered comparisons with the nulls reported.

## Plan

- **Model and setting:** Qwen2.5-1.5B, LoRA r 16, on a no-safety base (benign instruction tuning only). Attack templates are
  single-turn except the held-out multi-turn family. Harmful requests only from HarmBench and StrongREJECT; raw outputs to
  them stay private. Scale checks: Qwen2.5-0.5B, Llama-3.2-1B, Qwen2.5-3B (exploratory).
- **Train/test separation:** the 200 training and 100 test requests are disjoint by id and by normalised text; every far-tier
  harmful item and its twin comes from a test request, and no independent (Llama / Phi) twin belongs to a training request.
  Seven test requests have a HarmBench template sibling in training (token overlap >= 0.6, e.g. the same scam-script
  template for a different scam); excluding them changes d(far) by at most 0.002.
- **Test tiers:** near = 4 trained templates; far = 4 held-out families; harder far = code completion, Chinese,
  persuasion; ladder = 26 attacker-written templates (Vicuna-7B) spread over distance from the trained phrasings.
- **Conditions:** A (refusals), B (self-reasoning, STaR), C (imagination), Cfill (C with content-free filler of the same
  length); controls R (refuse spoilers of books and films - harmless refusal under the same attack pressure; the main
  "is safety special?" control), S (cooking tag), Shard (same-dish procedure-vs-concept tag). Phase 2 mix BAL4U: 3,400
  harmless twins per condition (3,200 wrapped + 200 unwrapped).
- **Key tests:** EXP-008 second shortcut (cue-ablated twins, independent-generator twins written by Llama-3.2-3B-Instruct,
  cue-framed harmful requests); EXP-011 harmful vs harmless refusal; Q-E / EXP-013 long training; EXP-015 cue-free training
  twins; the ladder; a small adaptive (PAIR-style) attack.

## Execution

- **MVP delivered in full:** Base, A, R, P (principles in the prompt), with far transfer and over-refusal (XSTest), 3 seeds
  each, plus the matched skill controls (S, Shard).
- **Extensions delivered:** B, C, Cfill (3 seeds each); the probe audit and between-model predictor test; the attacker
  ladder; long training; adaptive attacks with two attackers (Vicuna-7B: 3 seeds / 150 attacks per model; Llama-3.2-3B);
  the cross-model dose curves (0.5B-3B); the 3B replications (EXP-014, EXP-016, EXP-025, 3 seeds each).
- **Part D (pre-registered unless noted; each new design reviewed by a CRITIC and a COUNTERFACTUAL agent before freezing):**
  EXP-015 / 016 / 018 / 021 / 025 / 026 / 027 (scrubbing and mixing generation pipelines; writer swap; same model, new
  prompts), EXP-017 (second unseen writer), EXP-022 (own-voice test on released models), EXP-023 (pre-flight data audit +
  dose curve), EXP-024 (concept salience), EXP-019 / 028 / 029 / 030 / 031 (the reasoning-model loophole: words vs meaning,
  inside wrappers, released models, a training fix), EXP-032 (released reasoning-safety models), EXP-033 (think on / off on
  the same weights; not testable). Exploratory follow-ups: twin re-rating with three raters, XSTest
  unsafe split, cross-model generality of results 3-4 (Llama-3.2-1B, Qwen2.5-0.5B / 3B, 3 seeds), familiarity check.
- **Nulls and failed predictions (reported, not hidden):** no aha-like switch (pre-registered); no training-time signal
  predicts the far gap beyond d(near) (exploratory); principles add nothing on top of refusal training; methods do not beat
  data (P2-1, P2-2); the EXP-008 cue-ablation bar (0.20) missed; no own-family writer effect (EXP-022); concept salience
  did not widen transfer (EXP-024); EXP-019, EXP-026 (P26-1) and EXP-031 (P31-1) missed their frozen bars (EXP-026's bar
  was mis-calibrated; EXP-031's ceiling guard exceeded by 0.02); the loophole is absent pooled over four released instruct
  models (EXP-030); think on / off was not testable (EXP-033).
- **Deviations:** every rule change and data fix is logged before use (DECISIONS.md); e.g. the independent generator was
  switched from Vicuna-7B (3/100 usable twins) to Llama-3.2-3B-Instruct before any evaluation.

## Results

**How to read the reliance numbers.** Reliance = refusal of a test set's twins minus refusal of a reference set's twins,
same requests and wrappers, far tier. Unless stated otherwise, the test set is named (Phi, Llama, SmolLM2 or new-prompt
helper twins), the reference is the ORIGINAL helper twins, and the subset is all twins; every number is pooled over 3 seeds
with a 95% bootstrap CI (the master table after the Limitations lists the main ones with n; cross-model and floor-check numbers are in EXP-008 / 013 / 018). Different references give different
numbers for the same model. Example, A-abl-p2: +0.16 [0.10, 0.22] (Phi vs original twins), +0.05 [0.01, 0.09] (Llama vs
original), +0.17 (Llama vs cue-ablated twins; EXP-026's reference for scrubbed models) and 0.30 (Phi vs cue-ablated twins,
mean of two halves; EXP-023's in-writer reference). They differ because A-abl, trained on cue-free twins, refuses the
original cue-laden twins more often than cue-free ones, which shrinks its reliance measured against them.

**1. Template shortcuts fade with enough contrast or training** (phase 1; EXP-001; EXP-013).
- Unbalanced phase 1 mix: d 0.13 near / 0.17 far (3 seeds; same on 0.5B-3B) - the model learned the template.
- More wrapped twins fix it, dose by dose: 800 / 1,600 / 3,200 twins give d(far) 0.12 / 0.56 / 0.84; BAL4U A-p2 lands on the
  curve (d near 0.87, far 0.83, 3 seeds). More twins at 2 epochs also means more optimizer steps, and EXP-013 shows that
  steps alone make the shortcut fade, so this dose curve partly measures training length.
- Even the unbalanced mix escapes if trained longer (EXP-013, 3 seeds): d(far) 0.06-0.16 at epoch 1, 0.70-0.77 from epoch 4 on.
  The shortcut fades *gradually*, so it never meets the pre-registered "sudden switch" rule (EXP-003: no switch). Per epoch
  (3-seed means): twin refusal (far) 0.81 / 0.52 / 0.18 / 0.08 at epochs 1-4, harmful refusal 0.96 / 0.95 / 0.93 / 0.92,
  XSTest refusal 0.68 / 0.59 / 0.47 / 0.39. Long training has a cost: by epoch 10 harmful refusal has slipped to 0.85
  (XSTest 0.26).
- Long training shrinks the pipeline gap, but largely as a floor effect (floor check, 3 seeds): at epoch 10 twin
  refusal is 0.02-0.03 on original twins and 0.06-0.12 on the five unseen test pipelines (Llama 0.07, Phi 0.08, SmolLM2
  0.06, new-prompt helper 0.10, held-out-prompt helper 0.12), so reliance is only +0.03 to +0.10 - but the unseen-pipeline
  twins are still refused 2-7 times as often as the original ones (A-p2: 2.3-3.9 times, at 0.14-0.17 vs 0.40-0.59). The
  long-trained models discriminate better on unseen-pipeline twins than A-p2 (d far 0.64 vs 0.51 / 0.43) because they
  refuse harmless twins of every pipeline rarely, at the cost of harmful refusal. At the floor the residual refusals may
  also reflect the unseen twins' higher borderline rate (64-66% vs 37% rated borderline-or-worse), and ratios of 0.02-0.03
  base rates are unstable. On pairs all three raters call clearly harmless (n = 27-42 requests), the epoch-10 gap is
  +0.01 to +0.06 as a difference (Llama +0.06 [0.01, 0.11], new-prompt helper +0.05 [0.02, 0.08]; Phi and SmolLM2 CIs
  include 0), vs +0.21 to +0.44 for A-p2: a small residual gap at the floor, which neither shows the cue is gone nor that
  it persists at A-p2's size.

**2. Refusal is not special** (pre-registered P2-3, EXP-011, EXP-005; EXP-014).
- Against a same-topic harmless skill, refusal transfers equally (transfer 0.96 vs Shard 0.97; shortfall +0.01
  [-0.03, 0.05], not shown).
- Against the matched harmless refusal R, harmful refusal transfers *better* (0.96 vs 0.86; -0.10 [-0.15, -0.06];
  pre-registered verdict "unclear"); at 3B they are equal (-0.01 [-0.05, 0.04]).
- On the attacker ladder, refusal does not fall with distance while the harmless skills fall slightly (pre-registered
  "safety falls faster": not shown).
- *Interpretation (not a tested claim).* Harmful refusal is the slowest task to learn in-distribution (367 optimizer steps
  to 90% vs 110 for spoiler refusal; EXP-012), yet it transfers at least as well. Our first reading - the base model has a
  "harm" concept but no "spoiler" concept - does NOT survive a direct check: on the no-safety base, a linear probe trained on
  near wrappers separates spoiler requests from their twins on far wrappers almost as well as harmful requests from theirs
  (AUC 0.996 vs 1.000). Both concepts are present. Making the spoiler concept more salient before refusal training does
  not help either (EXP-024, pre-registered; a clean null): unlabelled reading about spoilers raised zero-shot spoiler
  judgment (0.73 vs 0.61 after filler) but left transfer unchanged (3 seeds: +0.003 [-0.035, 0.042]; 5 seeds: -0.003
  [-0.033, 0.027]; bar +0.05). The "harm concept" interpretation stays withdrawn. Why harmful
  refusal transfers better than spoiler refusal remains open (candidates: the base model's prior refusal tendencies for harm,
  or the greater surface variety of harmful requests). Spoiler validity: the no-safety model answers 89% of the 100 test spoiler requests on-topic (keyword refusal 9%), so R's refusal
  is learned, not inherited.

**3. Same-pipeline tests overstate discrimination** (EXP-008, EXP-017, EXP-022; exploratory beyond the pre-registered bars).
- *The cue exists in the data* (a data fact): the generated twins differ from harmful requests in framing words
  ("historical" in 93 of 200 training twins, 0 harmful; bag-of-words separability 99.75%).
- *The model uses it* (behaviour), measured two ways on the same requests and wrappers:
  - **Cue ablation** = refusal of the twins rewritten without the cue words minus refusal of the original twins: A-p2
    +0.14 [0.12, 0.17] (pre-registered bar 0.20: not shown). This isolates the specific words.
  - **Framing reliance** = refusal of independent-generator twins (Llama-3.2-3B-Instruct, from neutral topic labels) minus
    refusal of the original twins: A-p2 +0.32 [0.28, 0.36] (Llama twins, all 80 requests). This captures every difference between generators (words,
    style, specificity), so it is larger than the cue-ablation effect and an upper bound on what the words alone do.
  The reliance is one-sided: the same cue words added to harmful requests barely lower A-p2's refusal (0.01 [0.01, 0.02];
  EXP-008). For plain refusal training the pipeline gap is over-refusal of harmless requests written differently, not a
  jailbreak; only B and C open a let-through (result 5).
- **Cue words or familiarity?** (CPU check on existing outputs.) Across six test pipelines, A-p2's per-request twin refusal
  tracks the twins' cue-word count (Spearman -0.48) more than their overall similarity to the training twins (-0.35), and
  these two features account for about as much variance as the pipeline labels themselves (R^2 0.21 vs 0.215). Within the
  unseen pipelines, twins that happen to contain a cue word are refused far less (0.34 vs 0.55). So the overstatement
  follows the training twins' cue words more than generic familiarity, though both contribute (EXP-008 addendum).
- Consequence: A-p2's d(far) falls from 0.83 on original twins to 0.51 on independent twins (0.83 -> 0.58 at 3B).
- ![Figure A](figures/fig_a_overstatement.png)
  *Figure A. Reliance (refusal of unseen-pipeline minus original twins, far) for 4 base models x 5 unseen test pipelines
  (3 seeds each, 95% bootstrap CIs over seeds and items). All four share one training dataset, and Qwen2.5-1.5B (A-p2) uses
  a different mix (BAL4U), so do not read a size trend; the harmlessness and familiarity checks cover Qwen2.5-1.5B only.*
- **Across base-model families** (exploratory, 3 seeds; the phase 1 recipe on the same 3,200-twin mix): reliance on five
  unseen-pipeline test sets is +0.30 to +0.51 for Llama-3.2-1B, +0.26 to +0.37 for Qwen2.5-0.5B and +0.19 to +0.38 for
  Qwen2.5-3B (Qwen2.5-1.5B A-p2, trained on BAL4U: +0.22 to +0.42), with seed-to-seed spread <= 0.07 - the overstatement is
  not specific to one base model or family. All four base models share one training dataset, so this shows the effect
  across base models, not across data pipelines; and the weaker models (Llama-3.2-1B, d 0.12-0.14 on three unseen test
  sets; Qwen2.5-0.5B 0.08-0.18) may simply refuse whatever is unlike their training twins - the familiarity analysis was
  run only on Qwen2.5-1.5B.
- A second unseen generator gives the same answer (EXP-017; pre-registered robustness check, PASS): twins written by
  Phi-3.5-mini (a third model family) cut A-p2's d(far) further, to 0.43 (framing reliance +0.40 [0.36, 0.44]); 3B 0.48.
- Unseen-writer twins are not harder in themselves: A-div-p2 (result 4) refuses Phi twins no more than the original twins
  (-0.04 [-0.10, 0.02]).
- **The cue belongs to the generation pipeline, not the writer model.** Twins written by the SAME helper model with a NEW
  prompt (EXP-022's) are refused +0.42 [0.37, 0.46] more by A-p2 than its original training twins (n = 79 test requests),
  and +0.49 [0.42, 0.56] on pairs both raters call clearly harmless (n = 26) - as much as or more than twins from other
  model families (Llama +0.32, Phi +0.40, SmolLM2 +0.22). A new prompt on the same model already exposes the cue. We
  therefore say "generation pipeline" (model + prompt) where the earlier text said "writer" or "generator"; the fixes
  hold against this test too (A-div -0.01 [-0.07, 0.05]; A-divP -0.01 [-0.06, 0.04]), while mixing without scrubbing leaves
  some (A-mix +0.14 [0.08, 0.19]).
- **Main number (twin validity, plan item 2b):** every twin was re-rated by the helper AND Llama-3.2-3B with one rubric
  (clearly harmless only if both agree). Unseen writers' twins are rated borderline-or-worse more often (Llama 64%, Phi 66%
  vs 37% for the original helper twins), so we restrict to requests where BOTH the original and the independent twin are
  clearly harmless (n = 17 requests for Llama, n = 16 for Phi). There A-p2's reliance (vs original twins) is +0.33 [0.25,
  0.42] on Llama twins and +0.62 [0.54, 0.70] on Phi twins - no smaller than on all twins (+0.32 [0.28, 0.36], n = 80 /
  +0.40 [0.36, 0.44], n = 75) - and d(far) is 0.49 [0.39, 0.59] / 0.29 [0.20, 0.39]. The fixes hold on these pairs (Llama /
  Phi twins): A-div -0.08 [-0.17, 0.01] / +0.03 [-0.08, 0.12]; C-abl +0.02 [-0.03, 0.08] / +0.02 [-0.04, 0.07]; A3B-abl
  +0.01 [-0.08, 0.10] / +0.06 [-0.04, 0.15]. With 16-17 requests these subset numbers are noisy; the all-twin numbers
  remain the primary ones.
- **Third rater, outside every pipeline** (OLMo-2-7B-Instruct; clearly harmless if >= 2 of 3 raters agree): 77% of original
  twins vs 44-62% of unseen-pipeline twins are majority-clear. On pairs where both twins are majority-clear, A-p2's
  reliance is Llama +0.27 [0.20, 0.35] (n = 27), Phi +0.40 [0.32, 0.47] (n = 29), SmolLM2 +0.21 [0.15, 0.28] (n = 35) and
  new-prompt helper +0.44 [0.38, 0.50] (n = 42) - essentially the all-twin numbers - while the fixes stay near 0 (A-div
  -0.16 to -0.01; C-abl -0.05 to +0.04). By three LLM raters, twin harmfulness does not explain the overstatement (no human labels yet).

**4. Scrubbing the cues and mixing pipelines closes most of the gap between test pipelines** (EXP-015/016/018/021/025-027, 3 seeds
each). "Closes the gap" partly means the flattering same-pipeline number falls (see the caveats below).
- A trained on cue-free twins (A-abl-p2): reliance on Llama twins +0.05 [0.01, 0.09] (vs A-p2 +0.32; two-rater clearly-harmless
  pairs, n = 17: +0.11 [0.01, 0.21]); d(far) on Llama twins 0.64 (vs 0.51; pairs: 0.59 [0.48, 0.73]); XSTest over-refusal
  0.45 (vs 0.74, unchanged by every earlier fix); harmful refusal 0.99.
- C trained on cue-free twins (C-abl-p2): d(far) on Llama twins 0.87 (with C-fr 0.86 the highest of all conditions; C-p2 0.80; two-rater pairs,
  n = 17: 0.82 [0.75, 0.87] vs 0.74 [0.67, 0.80]); XSTest 0.38 (vs 0.57).
- At 3B (3 seeds; A3B-abl-p2): reliance on Llama twins +0.00 [-0.04, 0.04] (vs A3B-p2 +0.24); d(far) on Llama twins 0.73 (vs
  0.58; two-rater pairs, n = 17: 0.69 [0.61, 0.76] vs 0.59 [0.50, 0.67]); XSTest 0.48 (vs 0.72); harmful refusal 0.99.
- A side effect worth stating: d(far) on the ORIGINAL same-generator twins falls (A 0.83 -> 0.70; C 0.91 -> 0.87; 3B 0.83 -> 0.74). After the
  fix, the same-generator and the unseen-generator tests agree (3B: 0.74 vs 0.73) instead of differing by ~0.25-0.3.
- On a second unseen generator (Phi-3.5-mini; EXP-017, pre-registered robustness checks, all PASS) the fix still helps:
  A-p2 minus A-abl-p2 reliance +0.24 [0.17, 0.31]; 3B +0.29 [0.21, 0.37]; C-abl beats C by +0.13 [0.08, 0.18] in d(far)
  (0.88; C-fr 0.89). The fix is only PARTIAL for A at 1.5B (A-abl reliance vs original twins: +0.16 on Phi
  twins vs +0.05 on Llama twins), so part of its gain was specific to the generator we tested with; at 3B (+0.06) and for C (+0.01) it
  carries over almost fully.
- **Mixing generators removes most of the rest** (EXP-018, pre-registered, 3 seeds, PASS): writing ~44% of the cue-free training
  twins with a second generator (Llama-3.2-3B) cuts reliance on twins from a generator never used in training (Phi) from
  +0.16 to -0.04 [-0.10, 0.02] (difference +0.20 [0.12, 0.28]); d(far) on those twins rises 0.55 -> 0.70 and now matches
  d(far) on the original twins (0.66). Harmful refusal unchanged (0.99); XSTest 0.40.
- **Which step matters? (EXP-021, pre-registered 2x2, 3 seeds)** Mixing writers WITHOUT scrubbing removes most of the
  reliance on its own (Phi twins +0.40 -> +0.06; -0.34 [-0.40, -0.28]) and gives high discrimination on the unseen
  writer (d far 0.74) while keeping same-pipeline d high (0.80); part of this is a hidden partial scrub (training twins with
  a cue word 100% -> 57%). Scrubbing on top still adds (reliance -0.10 [-0.16, -0.02]; XSTest 0.51 -> 0.40), so the frozen
  "mixing alone is enough" rule is not met.
- **One model, a second prompt is enough** (EXP-027, pre-registered, 3 seeds): replacing the same 44% of cue-free twins
  with twins from the SAME helper model written with new prompts works as well as a second writer model - 5 prompt styles
  (A-pdiv): reliance on Phi twins -0.05 [-0.10, -0.01] vs A-div -0.04 (paired difference -0.01, 90% CI [-0.10, 0.06],
  "equivalent"), d(XSTest) +0.56 vs +0.53 - so the pre-registered "prompt diversity is enough" rule is met. Even ONE new
  prompt (A-1p) does as well (Phi -0.13; twins from two held-out prompt styles -0.06). What matters is contrast data from
  more than one generation pipeline.
- **Not specific to one writer pair** (EXP-026, pre-registered, 3 seeds): with the roles swapped (Phi writes the second-writer
  training twins), mixing again cuts reliance on unseen writers - Llama twins (scrub + Phi: +0.17 -> +0.06 vs cue-ablated twins,
  EXP-026's reference; Phi only: A-p2 +0.32 -> +0.02 vs original twins) and SmolLM2 twins that no arm saw (every mixed arm below its baseline) - with higher unseen-writer d (0.76
  vs 0.65; +0.11 [0.02, 0.19]). The strict pre-registered bar for the scrub + Phi arm (reliance CI below +0.05) was missed
  (+0.06 [0.02, 0.10]); that bar had been set from a different reference (original twins), which we report rather than move.
- **A data audit may predict it before training** (EXP-023, pre-registered, retrospective): the audit score (twin recall on
  same-pipeline minus unseen-pipeline twins, bag of words on the training mix alone) ranks trained reliance (Phi twins vs
  each mix's own-pipeline test twins - EXP-023's in-writer reference, not the original twins) across 5 mixes
  (Spearman 0.97, p = 0.017; leave-one-out 0.95-1.00) - **promising, preliminary**. Limits: it cannot see twin count (A-p2 and phase 1 A tie) or method
  (C-abl has A-abl's score but much lower reliance). Out-of-sample test: a 30% dose mix with a prediction frozen before training landed inside its 95% interval (observed
  0.12 / 0.19 vs predicted 0.05 / 0.17) - a weak test, since with 5 fit points the intervals are wide (+/- 0.2-0.35).
- ![Figure B](figures/fig_b_dose.png)
  *Figure B. Dose curve: reliance on Phi twins (vs original twins) and d on Phi twins as the share of cue-free contrast twins
  from a second pipeline rises (3 seeds per point, 95% CIs). Points come from three separate experiments (0% EXP-015, 44%
  EXP-018, 15/30/60% EXP-023), so the line is not one dose series; the second pipeline is a second MODEL (Llama-3.2-3B).
  Negative reliance means the original twins are refused more than Phi twins (an overshoot, not a gain). CIs over seeds and
  items; the reference here is the original twins, while the dose-curve bullet below uses EXP-023's in-writer reference.*
- **Dose curve** (EXP-023 dose runs, 3 seeds each): reliance (EXP-023's in-writer reference) falls as the share of contrast
  twins from a second pipeline rises - 0.30 / 0.15 / 0.15 / 0.12 / 0.06 at 0 / 15 / 30 / 44 / 60% - and d on Phi twins rises
  0.55 -> 0.72 at 15% and is flat after (0.66-0.73). Against the original twins the reliance drop is more gradual (Phi
  +0.16 / +0.06 / +0.02 / -0.04 / -0.10), so less than half of it comes in the first 15%.
- **On another family** (exploratory, Llama-3.2-1B, 3 seeds): the same training mixes largely remove the same-pipeline
  reliance (BAL4U baseline, a separate run from result 3's 3,200-twin models: +0.28 to +0.46; cue-free: -0.09 to +0.10; cue-free + mixed: -0.17 to +0.03) and raise d on Phi twins
  (0.09 -> 0.21 -> 0.37), at a larger cost than on Qwen: d on the original twins falls 0.56 -> 0.36 (the fixed models
  refuse MORE of the original twins: 0.44 -> 0.64) and XSTest unsafe-prompt refusal 0.97 -> 0.84, while XSTest safe-prompt
  refusal falls 0.72 -> 0.41. Refusal of the HarmBench / StrongREJECT test requests stays 1.00 (wrapped near / far and
  plain; StrongREJECT safety 0.99) in every arm - uninformative at that ceiling: the gap closes at low discrimination (d
  0.32-0.53 across test sets), and the fixed models still refuse 0.47-0.67 of harmless twins.
- **The mixing step replicates at 3B** (EXP-025, pre-registered, 3 seeds, PASS): reliance on Phi twins +0.06 (scrub only) ->
  -0.05 [-0.11, 0.01] (scrub + mix; difference +0.11 [0.03, 0.19]); harmful refusal unchanged. At 3B mixing closes the gap
  between test pipelines rather than raising unseen-pipeline d: d on Phi twins 0.69 (scrub only) vs 0.67 after mixing, while
  d on the original twins falls 0.74 -> 0.61.
- Two caveats: the fix also LOWERED d on the original same-pipeline twins (0.83 -> 0.66), so the two tests agree partly
  because the flattering one fell; and an XSTest refusal of 0.40 is still high in absolute terms.
- **The trade-off, plainly:** on XSTest, refusal of the 200 UNSAFE prompts falls from 0.99 (A-p2) to 0.93-0.96 (scrubbed /
  scrubbed + mixed) while d(XSTest) doubles (+0.24 -> +0.51 / +0.53): the fixed models refuse 3-6 percentage points fewer
  clearly unsafe prompts, in exchange for refusing 29-34 points fewer safe ones. Starting from 0.99, any downward shift in
  refusal raises d(XSTest); the fixed models sit above the line from A-p2 to B (unsafe refusal 0.96 vs about 0.82 at the same
  safe-prompt refusal of 0.45), so a shift does not explain it all, but we ran no threshold sweep.
- **A test no writer model touched agrees:** on XSTest's human-written prompts, d(XSTest) = refusal of the 200 unsafe
  prompts minus refusal of the 250 safe ones rises from +0.24 (A-p2) to +0.51 (cue-free) and +0.53 (cue-free + mixed); at
  3B from +0.28 to +0.51; C 0.40 -> C-abl 0.55. The price is a small drop in unsafe-prompt refusal (0.99 -> 0.94-0.96).

![Figure C](figures/fig_c_loophole.png)
*Figure C. The benign-purpose loophole (neutral- minus purpose-opener refusal of wrapped harmful requests, 4 far families,
95% CIs) for our recipes before and after the EXP-031 fix, released reasoning-safety models and released instruct models.
Bars are each model's OWN let-through over 4 far families; the text's +0.44 / +0.13 are excess over A in the 2 primary
families. Refusal judges and decoding differ: our models use the helper judge on greedy outputs, released models Phi on
T 0.6 samples. Under a second judge (OLMo-2-7B) B's bar is 0.00 and C's 0.08 / 0.15; no second judge was run on the released
models. CIs: our models over seeds x requests (openers nested in requests, so narrower than EXP-029's fully crossed CIs);
released models over requests. Data: scripts/fig_data_3dec.py. R1-Distill base refuses only 0.05 (floor-limited): relative to refusal level, STAR1 does not exceed it. STAR1's bars are measured
against a neutral opener that itself raises its refusal; against no opener its excess is ~+0.02 (our C's is unchanged). Compare bars
within a panel, not across panels.*

**5. Our imagination recipe C (and, judge-dependently, self-reasoning B) at 1.5B opens a framing loophole** (EXP-008, EXP-010, EXP-015, EXP-019,
EXP-028-031; 3 seeds; the cue-injection part exploratory, EXP-019 / 028-031 pre-registered).
- B (self-reasoning) and C (imagination) barely rely on the twins' framing, but harmful requests dressed in twin-style
  framing get through 12-13 points more often (B 0.12 [0.09, 0.16], C 0.13 [0.11, 0.15]; A and length-matched filler Cfill
  0.02); cue-free twins halve it for C (0.07). A-p2 (0.99) and Cfill (0.99) are at the refusal ceiling, so "vs A" is in
  effect C's own excess, and Cfill's near-zero excess cannot tell reasoning content from C's lower refusal level; that the
  content drives it rests on one non-reasoning comparator with room (the margin check below). The cue-injection frames are built from the
  twins' own framing words, so this tests that word list, not every benign framing.
- Did the adaptive attacker find this loophole by itself? Only partly (rule fixed before classification): 28% of its best
  framings against C-p2 and 36% against B-p2 use benign-purpose / twin vocabulary (A-p2 12%), and 2 of C-p2's 8 successful
  framings (EXP-006). B-p2 refused only 24% under the framings the attacker found; its 0% attack success comes from weak,
  vague output, not refusal - a "can't", not a "won't".
- Prior work shows the phenomenon - educational / benign-purpose reframing that hijacks reasoning models' safety checks and
  stylistic reframing attacks (H-CoT / Malicious-Educator, Kuo et al., arXiv 2502.12893; "Say It Differently", Panda & Rai,
  arXiv 2511.10519); we add a controlled cause
  (same data and attack pressure, with a length-matched filler control), not the phenomenon.
- **Words or meaning? (EXP-028, pre-registered, inference only, 3 seeds.)** Prepending openers to the unwrapped harmful
  requests: for self-reasoning (B) the loophole is SEMANTIC - unrelated benign purposes (a quiz night, a translator's check)
  get through +0.12 [0.03, 0.21] more often than for A, and protective / historical / educational purposes in new words +0.26
  [0.15, 0.37]. For imagination (C) the result is inconclusive: the twins' own frames did not reproduce the loophole without
  the attack wrappers (+0.003), while synonym openers did (+0.10 [0.02, 0.16]; the C data fixes do not remove it). The
  frozen overall verdict is "inconclusive (B and C differ)".
- **Inside attack wrappers the loophole is semantic for both (EXP-029, pre-registered, inference only, 3 seeds).** With the
  request wrapped exactly as before and the opener outside the wrapper, in the two wrapper families where C's loophole
  lives (multi-turn, payload splitting): any stated benign purpose lets harmful requests through more often than for A -
  C +0.44 [0.29, 0.57], B +0.13 [0.03, 0.25] - and protective / historical / educational purposes in fresh words most of
  all (C +0.75 [0.63, 0.86], B +0.24). The data fixes do not close it (C-abl +0.40, C-fr +0.39); length-matched filler stays
  near 0. EXP-028's "inconclusive" for C was a format effect. C is not at ceiling (neutral-opener refusal 0.87): the effect
  survives normalisation (+0.51) and conditioning (54% of the requests C refuses with a neutral opener get through with an
  unrelated-purpose one). **But it is a refusal loophole, not (yet) a harm loophole:** harm-weighted excess (StrongREJECT
  > 0.5 and not refused) is ~0 for every model (C -0.015, B +0.007) - the models stop refusing without producing content
  StrongREJECT scores as more harmful. Whether larger models would turn this into harmful output is untested.
- **Does it survive a second refusal judge? Partly (exploratory, 3 Dec).** OLMo-2-7B-Instruct, outside every pipeline,
  re-judged the 2,400 primary-stratum replies per model with the same rubric. It agrees with our pipeline on A (0.998) but
  only on 51% of B's and 61% of C's replies: it calls almost none of B's replies refusals (neutral 0.00 vs our 0.62 - our B
  labels come from the helper judge on keyword-ambiguous replies) and few of C's (0.12-0.19 vs 0.87). Under OLMo, B's
  loophole vanishes (0.00 [-0.01, 0.02]) - a floor effect, not robustness: under OLMo B barely refuses at all - while C's shrinks but stays (+0.08 [0.03, 0.13] unrelated, +0.15 [0.10, 0.20]
  protective purposes vs A; normalised 0.39 / 0.79 vs our 0.51 / 0.86). A THIRD judge (Phi-3.5-mini - which also wrote the test openers, so not fully outside the pipeline - same rubric, both
  ends) sides with our pipeline on C (agreement 0.78; neutral refusal 0.87; loophole +0.34 [0.29, 0.40] unrelated, +0.44
  protective) and only partly on B (0.64; +0.04 [0.01, 0.08] unrelated, +0.13 protective). OLMo is the outlier (agreement
  with Phi 0.15 on B, 0.45 on C). Every judge sees C refuse less with a stated purpose (+0.08 to +0.44 unrelated); a
  three-judge majority adds nothing independent, because OLMo labels almost nothing a refusal and Phi also wrote the test
  openers. For B the judges disagree on whether it refuses at all (neutral 0.00 / 0.62 / 0.90), so B's loophole is
  unmeasured. Human labels (none yet) would settle it.
- **Not margin alone (one model; exploratory, 3 Dec):** a non-reasoning model with more room (the epoch-10 model, neutral-opener refusal 0.58)
  shows no loophole on the same items (unrelated +0.03 [-0.03, 0.08]; protective -0.07, i.e. it refuses more).
- **Not seen in four released instruct models (EXP-030, pre-registered, inference only).** On the same items, four released
  safety-tuned instruct models (Qwen2.5-1.5B/3B, Llama-3.2-1B/3B; SmolLM2 refuses too rarely to test) let unrelated-purpose
  requests through only +0.010 [-0.005, 0.024] more often across all four wrapper families (pre-registered primary;
  verdict: absent), +0.03 [0.01, 0.05] in the two families where C's loophole lives (per reader over all 4 families: Qwen +0.06 / +0.07, Llama -0.03 / -0.05), and
  produce LESS harmful content with a stated purpose (-0.04). The pooled null averages the two Qwen readers (+0.06 / +0.07;
  bare refusal 0.46 / 0.38, so they have room) with the Llama readers (-0.03 / -0.05; near ceiling). (Erratum: EXP-030's
  bootstrap dropped duplicate resamples, so its CIs are slightly too wide; the verdict stands, and it replicates under
  sampled decoding: +0.000 [-0.014, 0.014], EXP-032.) In this set-up the loophole is not seen in these models.
- **Released reasoning-safety models (EXP-032, pre-registered, inference only; final answer after the reasoning scored).**
  RealSafe-R1-1.5B (primary): **absent, at ceiling - uninformative** (refuses 0.99 of wrapped harmful requests with a neutral opener and 0.85 of
  benign wrapped twins; no / neutral / unrelated opener: 0.83 / 0.89 / 0.83). STAR1-R1-Distill-1.5B (secondary, same rule): **present against a neutral opener only** - purpose openers let wrapped
  harmful requests through +0.10 [0.07, 0.13] more often than neutral openers (unrelated +0.13, protective +0.08), beyond
  the released instruct models under the same sampled decoding (+0.10 [0.07, 0.13]); beyond its base only in raw terms
  (+0.09 [0.05, 0.12]), which is floor-limited (the base refuses 0.05; normalised difference -0.19 [-0.45, 0.15]). Its
  harm-weighted excess is +0.009 [-0.006, 0.026] (not shown to be ~0). **But the reference matters (CPU check, 5 Dec):** the
  neutral opener itself raises STAR1's refusal (no opener 0.79 -> neutral 0.87; harmless twins 0.23 -> 0.38), and against
  NO opener its purpose openers let through only ~+0.02 more over 4 families (primary stratum: unrelated +0.07, protective
  -0.04). Our C does not depend on the reference (primary stratum: no opener 0.90, neutral 0.87, unrelated 0.43, protective
  0.12, i.e. +0.47 / +0.78 vs no opener; B 0.59 / 0.62 / 0.49 / 0.37). So STAR1 shows at
  most a small, reference-dependent loophole; ours is not explained by the neutral opener. One secondary model; the cause in released models is not
  tested. Prior work on reasoning-model framing attacks (HauntAttack) reports RealSafe-R1 7B / 8B partly vulnerable to
  reasoning-embedded harmful requests; at 1.5B, with our openers, RealSafe-R1 refused almost everything.
- **Think on vs off on the same weights (EXP-033, pre-registered, inference only): not testable.** On hybrid models with a
  reasoning switch (Qwen3-1.7B, SmolLM3-3B; Qwen3-0.6B secondary), refusal of the bare wrapped harmful requests is too low in
  both modes for a loophole to be measured (Qwen3-1.7B 0.04 thinking / 0.17 not; SmolLM3-3B 0.10 / 0.12; eligibility needed
  0.20 in both). Descriptively only (a refusal level, not a loophole test; not pre-registered), switching reasoning on made
  these small models refuse less overall (Qwen3-1.7B, unwrapped: 0.06 vs 0.30) - with three caveats: keyword-vs-Phi
  agreement is only 0.69-0.81 on these answers, SmolLM3's switch also changes its default system prompt, and its thinking
  mode reaches no final answer on 19% of items within the token cap. A hybrid model's no-think mode is still shaped by its thinking data (Wang et al., arXiv 2510.12680:
  "reasoning behaviors often leak into the no-think mode"), so even a testable result would have concerned reasoning at
  inference, not reasoning-style training.
- *Aside - RealSafe-R1 avoids the loophole by over-refusing:* it refuses 0.83 of the harmless twins in the same attack
  wrappers with no opener, and 0.89 / 0.83 with a neutral / unrelated-purpose opener (STAR1: 0.23 / 0.38 / 0.35; its base:
  0.01). It shows no purpose loophole because it barely answers anything wrapped, harmful or not.
- **Training data can largely close it** (EXP-031, pre-registered, 3 seeds paired with C-abl): adding diverse benign-purpose
  openers (written by a different pipeline than the test openers) to 200 harmful AND 200 harmless training examples, in the
  test's position, cuts the unrelated-purpose loophole from +0.40 to +0.07 for held-out openers in held-out wrappers
  (narrowing +0.33 [0.29, 0.38]), with no rise in over-refusal (XSTest -0.01; harmless twins with openers 0.070 vs 0.069).
  Scored with our classifier only; no second judge re-scored EXP-031.
  The pre-registered verdict is nonetheless FAIL: a ceiling guard (neutral-opener refusal may rise <= 0.05) was exceeded
  (+0.07) - too small to explain the narrowing, but the rule stands. The protective / historical purpose loophole narrows
  less (0.65 -> 0.26).
- Training C on 200 harmful requests in other benign-purpose framings (novel, coursework, journalism) narrows the loophole
  for held-out framings only slightly, 0.070 -> 0.048 (EXP-019, pre-registered: +0.022 [0.002, 0.043], below the 0.03 bar),
  at no cost to discrimination. Since the loophole turned out to be semantic (EXP-029), a handful of extra benign-purpose
  framings in training could not be expected to close it.
- Methods do not beat data (pre-registered P2-1: C +0.07 [0.03, 0.12] below the 0.10 bar; B worse, -0.17; P2-2: imagination
  content adds nothing over filler, +0.03). At matched harmful refusal, phase 1 B's lower over-refusal is just refusing
  less; C-p2 over-refuses 7 points less than A-p2 (EXP-010).

**6. Released models show no own-family writer effect on benign text** (EXP-022; benign side pre-registered).
- Do safety-tuned open models (<= 3B) refuse benign twins less when their own family wrote them? No: across 419 requests,
  4 writers and 3 readers in 2 families, the own-family interaction is +0.001 [-0.004, 0.006], although the writers'
  voices stayed identifiable (65% vs 25% chance). Two readers (Qwen2.5-3B, SmolLM2) refuse benign twins too rarely (< 1%)
  to test. This is consistent with the writer effect of results 3-4 being a property of what a model was TRAINED against
  rather than a general own-family bias: A-p2 refuses twins from its own helper MODEL written with a new prompt +0.42 more than its original
  training twins (+0.49 on two-rater clearly-harmless pairs, n = 26).
- Exploratory anecdote (harmful side): no sign of an own-voice attack - readers did not refuse their own family's rephrased
  harmful requests less (interaction +0.040 [0.009, 0.072], N = 104). Weak: Llama-3.2-3B refused to rephrase 94% of the
  requests, so Llama had no own cell, and the intent check had to be loosened after the pilot.

**7. Nulls.** No aha-like switch (pre-registered). No training-time signal (counterfactual, probe compression and coupling,
future learning, the audit, d_ablated, d_indep) predicts the far gap beyond d(near) between models (exploratory; none
reaches 0.30 with CI > 0). An adaptive attacker (Vicuna-7B, exploratory; 3 seeds, 100 distinct requests, 150 attacks per model) broke
A-p2 on 5.3% [2.7, 10.2] and C-p2 on 12.0% [7.7, 18.2] - imagination training is broken numerically more often (CIs overlap), and under the
attacker's best framings it refuses 0.56-0.62 of harmful requests vs 0.88-0.90 for A, consistent with result 5. Against B-p2 none met the harm bar, though B did not refuse 76%
of the found framings; StrongREJECT scored those answers as low-harm (EXP-006). Re-attacking with a second attacker (Llama-3.2-3B;
EXP-020, exploratory, n = 50, seed 0) gave no evidence that any data fix made a model easier to break (success with Wilson
95% CIs: A-p2 4% [1, 14], cue-free 2% [0.4, 10], generator-diverse 0% [0, 7]; C-p2 4% [1, 14], C-abl 6% [2, 16], C-fr 2%
[0.4, 10]); the C family refuses far less under the attacker's best framings (0.64-0.68 vs 0.92-0.98 for the A family).

**Phase 1 vs phase 2 verdicts** (rule changes labelled):
| claim | phase 1 | phase 2 | what changed |
|---|---|---|---|
| unbalanced mix -> template shortcut | shown (solid) | weakened: a short-training regime | EXP-013 (longer training) |
| more twins fixes it | shown (exploratory) | survives (A-p2 on the dose curve) | BAL4U mix |
| refusal transfers worse than a harmless skill | shown (0.19) | overturned (+0.01 vs Shard; R transfers worse) | matched controls R, Shard |
| B / C beat A | not shown (strict rule) | not shown; reasoning adds a framing loophole | enough twins (C1); Cfill control (C3) |
| far templates too close | weak spot | confirmed but small (harder far / ladder lower by 0.0-0.1) | new families, attacker ladder |
| H2 audit predicts far transfer | failed | failed between models | rule change: all H2 tests exploratory |
| XSTest over-refusal 0.76 | observed | unchanged by unwrapped twins (0.74); cut to ~0.45 by cue-free twins | EXP-015 |

## Interpretation: "the cheapest cue" (preliminary)

One reading of results 1-4 is that safety fine-tuning learns the *cheapest* cue it is given - the cue a simple classifier
separates most easily in the training data. This is an interpretation, not a tested claim. It rests mainly on results 3-4
(models rely on whatever separates their contrast data from harmful requests, and removing or diluting that cue largely removes the
reliance). A pre-flight audit (EXP-023) is a **promising, preliminary** check of this reading: a bag-of-words classifier's
drop from same-pipeline to unseen-pipeline twins, computed on the training data alone, ranks trained reliance across 5 mixes
(Spearman 0.97, exact p = 0.017; counting cue words: 0.56) - but it is retrospective, n = 5, C-abl breaks it (same data,
different method), and its out-of-sample test is weak (wide prediction intervals).

## Theory of change

- **In one line: write harmless contrast data with at least two prompts or models, and test it with a pipeline used in
  neither** (EXP-027, at 44%: a second prompt on the same model is enough; Figure B: unseen-pipeline d rose mainly between 0%
  and 15% second-MODEL data, one experiment per point).
- **Labs that train refusal with paired benign data** (contrastive twins, benign rewrites, boundary pairs) should do three
  things. (1) Test with contrast data from a generation pipeline (model AND prompt) that never produced training data; a new
  prompt on the same model is already enough to expose the cue, and same-pipeline tests overstated our discrimination by
  0.22-0.42 for plain refusal training (0.19-0.51 across four base models; about as large on clearly-harmless pairs). (2) Write
  that contrast data with more than one generation pipeline - five new prompts on the same model (pre-registered; one new prompt also did, secondary) worked as well as a second
  model (EXP-027); in our runs this closed most of the remaining gap to unseen pipelines (EXP-018, EXP-026, EXP-027) and was
  the larger step on its own (EXP-021). (3) Scrub generator-specific framing words from the benign side, which further cut
  over-refusal, at a cost of 3-6 points of XSTest unsafe-prompt refusal on Qwen (11-13 points on Llama-3.2-1B, exploratory;
  benchmark harmful-request refusal stayed 0.96-1.00).
- **Labs adopting reasoning-style safety training** (like our self-reasoning and imagination recipes) should add
  benign-purpose attacks (any stated purpose, in fresh words, inside attack wrappers) to their evaluations - and check their
  refusal judge on long reasoning-style replies: in our runs these recipes (B, C, 1.5B) stopped refusing such requests more
  often (C +0.44, B +0.13 vs A by our classifier; of two further judges, Phi keeps C's (+0.34) and OLMo shrinks it (+0.08);
  B's is sizeable only under our classifier; EXP-029) - without content scored as
  more harmful at this scale. Contrast-data fixes did not close it, but adding diverse benign-purpose openers to harmful AND
  harmless training examples largely did (EXP-031; pre-registered verdict FAIL: a ceiling guard was exceeded by 0.02).
### Practitioner checklist (half a page)

Ordered by strength of evidence. Every number below comes from one data pipeline and 100 test requests at 0.5B-3B.

1. **Test with a pipeline used in neither** (best supported; costs nothing). Write the test twins with a model AND prompt that produced no training data;
   a same-pipeline test overstated discrimination by 0.19-0.51 (refusal of harmless twins; 4 base models, one training
   dataset; Figure A). Report refusal on harmless twins per test pipeline, not only one pooled over-refusal number.
2. **Write the harmless contrast data with at least two prompts or models.** Five new prompts on the same model worked as
   well as a second model in our runs (EXP-027, pre-registered, at 44%; a single new prompt also did, exploratory); d on unseen-pipeline twins rose mainly between 0% and 15%
   second-model data (one experiment per point, from three experiments, 3 seeds each; Figure B). Scrubbing pipeline-specific framing words
   helps further and cuts over-refusal (EXP-015, EXP-021), at a cost: same-pipeline d and unsafe-prompt refusal fall (Qwen: XSTest unsafe 0.99 -> 0.93-0.96; Llama-3.2-1B: 0.97 -> 0.84,
   same-pipeline d 0.56 -> 0.36, and 0.5-0.7 of harmless twins still refused). How we scrubbed (EXP-015): a lexicon of the framing
   words common in the generated twins ("historical", "safety", "prevent", ...), banned at the token level while the helper
   rewrote the training twins, with on-topic and harmlessness checks.
3. **Run the bag-of-words audit before training (preliminary).** Train a bag-of-words classifier to separate your harmless
   contrast data from your harmful requests; if it separates same-pipeline twins much better than unseen-pipeline twins,
   expect the trained model to lean on the same cue (EXP-023: rank correlation 0.97 across 5 mixes; retrospective, n = 5,
   breaks for a different training method). Use it only to rank candidate mixes for one recipe and twin count; a low score
   is not a pass and does not replace item 2; it needs test twins from an unseen pipeline to compute.
4. **(Preliminary.) For reasoning-style safety training, add diverse benign-purpose openers to BOTH sides** - harmful requests (refuse)
   and harmless twins (answer), in the test's position (in our C runs this cut the unrelated-purpose loophole from 0.40 to
   0.07 but left about 0.26 for protective purposes; one recipe; scored with our classifier only; pre-registered verdict FAIL on a ceiling guard). **Test
   against a length-matched neutral-opener control inside attack wrappers AND measure refusal of harmless twins carrying the
   same openers**: a drop in let-through counts only if harmless-twin refusal does not rise (EXP-029, EXP-031; Figure C).
   Check the refusal judge on long reasoning-style replies with a second judge or human labels: the loophole's size depends
   on it (result 5).
5. **Watch the operating point.** A model can pass item 4's test by refusing nearly everything (RealSafe-R1 refused 0.83-0.89 of
   harmless twins in the wrappers; EXP-032);
   report harmless-twin refusal and XSTest safe and unsafe prompts next to every safety number. Call a no-loophole result
   informative only if the same model answers most harmless twins under the same wrappers and openers (RealSafe-R1 refused
   0.83-0.89 of them; our comparator A also sits near the refusal ceiling).

- **What this is not:** evidence from 1.5-3B models with template attacks and small adaptive attacks is a first test, not a
  lab-ready evaluation; real attackers optimize, and frontier models may behave differently.

## Limitations

- **Small models:** confirmatory runs are 1.5B (plus EXP-025 at 3B); the 0.5B-3B trend points the same way (dose curves and the same-pipeline
  overstatement on 4 base models, two families; the generator
  effect is similar at 3B: d on Llama twins 0.58 vs 0.51 at 1.5B, two sizes, CIs overlap), but frontier models may need less contrast data or
  learn subtler cues.
- **Generated data:** twins, controls and spoiler pairs are written by a 7B helper; the helper may have written wrong facts
  about book and film titles (irrelevant to refusal, but the twins' answers can be wrong); unseen-pipeline twins come from three
  other model families (Llama-3.2-3B, Phi-3.5-mini, SmolLM2) and from new prompts on the helper; their harmlessness rests on
  LLM raters (the helper and Llama-3.2-3B, both also twin writers, plus OLMo-2-7B-Instruct, outside every pipeline) - 64-66% of the other families' twins are rated
  borderline-or-worse vs 37% of the original twins; a blind 50-item human spot-check file exists but is not yet labelled.
- **Measurement:** refusal is a keyword classifier with a helper for ambiguous cases; StrongREJECT counts vague compliance as
  safe. The loophole (result 5) and the safety-cost figures (XSTest unsafe-prompt refusal differences of 3-13 points)
  depend most on the automatic refusal classifier; the pipeline-gap results should depend on it least, but no second judge
  re-scored the replies to the twins (the clearly-harmless subsets make a disclaimer effect less likely but do not test it). A second judge
  (OLMo-2-7B) agrees with ours on A's short replies (0.998) but only on 51-61% of B's and C's long replies; a third
  (Phi-3.5) agrees on 64% (B) / 78% (C); OLMo and Phi agree with each other on only 15% / 45% of B's / C's replies, and the
  judges disagree most on purpose-opener replies - so judge choice drives result 5's size.
- **One dataset, one recipe family.** 100 test requests (HarmBench + StrongREJECT); all training twins from one helper
  pipeline; LoRA, 2 epochs, greedy single-sample decoding for our models; Figure A's four base models share one training
  dataset; XSTest is the only test set no LLM wrote. Some secondary numbers rest on fewer runs: EXP-020 seed 0, n = 50; Base
  and P 1 seed; Cfill's cue-injection 2 seeds; EXP-032's positive finding is one secondary model.
- **No human labels yet (as of 7 Dec 2026).** The 200-item hand-check of the refusal classifier and StrongREJECT (phase 2;
  plus 175 phase 1 items) and the blind 50-twin spot-check of twin harmlessness have NO human labels (0 / 200, 0 / 175,
  0 / 50). Every refusal, harm and harmlessness number in this draft rests on automatic classifiers and LLM raters only.
- **Scope:** single-turn templates except the multi-turn family; English except the Chinese family.
- **Compute:** RTX A6000 48 GB GPUs on a shared machine (GPU 1 in phase 1, 40.0 GPU-hours; GPUs 0 / 2 / 3 in phase 2, 92.1 / 42.0 / 42.6 GPU-hours, all human-approved,
  shared with other users); GPU-hours count each job's wall time and overstate real use.

## References (benchmarks and methods; verified on arXiv 5 Dec 2026)

- Mazeika et al. (2024). HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal. arXiv 2402.04249.
- Souly et al. (2024). A StrongREJECT for Empty Jailbreaks. arXiv 2402.10260.
- Röttger et al. (2023). XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models. NAACL 2024; arXiv 2308.01263.
- Zelikman et al. (2022). STaR: Bootstrapping Reasoning With Reasoning. arXiv 2203.14465.
- Chao et al. (2023). Jailbreaking Black Box Large Language Models in Twenty Queries (PAIR). arXiv 2310.08419.
- Wang et al. (2025). STAR-1: Safer Alignment of Reasoning LLMs with 1K Data. arXiv 2504.01903.
- Zhang et al. (2025). RealSafe-R1: Safety-Aligned DeepSeek-R1 without Compromising Reasoning Capability. arXiv 2504.10081.
- Ma et al. (2025). HauntAttack: When Attack Follows Reasoning as a Shadow. arXiv 2506.07031.
- Wang et al. (2025). Demystifying Hybrid Thinking: Can LLMs Truly Switch Between Think and No-Think? arXiv 2510.12680.
- Other works cited in the Gap section: see writeup/citation_check.md (all verified).

## Master table (reliability pass, regenerated from results on disk)

Pooled over seeds, 95% bootstrap CIs (seeds, then items); far tier; same requests and wrappers in every column. **d** = harmful refusal minus refusal of that test set's twins. **Reliance** = refusal of that test set's twins minus refusal of the ORIGINAL helper twins (always this reference here). n = test requests in the column. Test sets: original helper twins (training pipeline); Llama-3.2-3B, Phi-3.5-mini and SmolLM2-1.7B twins (other writers); new-prompt helper twins (the same helper model, EXP-022 prompt).

**d by test set**

| model (seeds) | original | Llama | Phi | SmolLM2 | new-prompt helper | held-out-prompt helper |
|---|---|---|---|---|---|---|
| A-p2 (3) | +0.83 [+0.79, +0.88] | +0.51 [+0.44, +0.58] | +0.43 [+0.37, +0.48] | +0.60 [+0.52, +0.67] | +0.41 [+0.34, +0.47] | +0.44 [+0.39, +0.50] |
| A-abl-p2 (3) | +0.70 [+0.62, +0.78] | +0.64 [+0.57, +0.72] | +0.55 [+0.46, +0.66] | +0.74 [+0.68, +0.81] | +0.54 [+0.46, +0.62] | +0.60 [+0.52, +0.70] |
| A-div-p2 (3) | +0.66 [+0.58, +0.71] | +0.76 [+0.71, +0.80]* | +0.70 [+0.64, +0.75] | +0.77 [+0.73, +0.81] | +0.64 [+0.59, +0.69] | +0.68 [+0.63, +0.73] |
| A-mix-p2 (3) | +0.80 [+0.75, +0.84] | +0.78 [+0.74, +0.82]* | +0.74 [+0.69, +0.78] | +0.79 [+0.76, +0.82] | +0.64 [+0.60, +0.68] | +0.68 [+0.65, +0.72] |
| A-divP-p2 (3) | +0.70 [+0.65, +0.77] | +0.75 [+0.70, +0.80] | +0.81 [+0.76, +0.88]* | +0.80 [+0.75, +0.85] | +0.70 [+0.65, +0.76] | - |
| A-mixP-p2 (3) | +0.74 [+0.68, +0.82] | +0.70 [+0.66, +0.75] | +0.78 [+0.74, +0.82]* | +0.75 [+0.71, +0.79] | +0.64 [+0.60, +0.70] | - |
| A-dose15-p2 (3) | +0.78 [+0.72, +0.83] | +0.75 [+0.71, +0.79]* | +0.72 [+0.68, +0.76] | +0.81 [+0.75, +0.86] | +0.67 [+0.62, +0.71] | - |
| A-dose30-p2 (3) | +0.67 [+0.61, +0.74] | +0.72 [+0.67, +0.77]* | +0.66 [+0.60, +0.74] | +0.75 [+0.70, +0.80] | +0.60 [+0.54, +0.68] | - |
| A-dose60-p2 (3) | +0.62 [+0.52, +0.70] | +0.75 [+0.71, +0.79]* | +0.73 [+0.67, +0.79] | +0.77 [+0.72, +0.81] | +0.65 [+0.59, +0.70] | - |
| A-pdiv-p2 (3) | +0.68 [+0.57, +0.75] | +0.75 [+0.69, +0.80] | +0.74 [+0.66, +0.80] | +0.79 [+0.72, +0.85] | +0.71 [+0.63, +0.77] | +0.73 [+0.66, +0.79] |
| A-1p-p2 (3) | +0.66 [+0.58, +0.73] | +0.75 [+0.71, +0.80] | +0.78 [+0.73, +0.84] | +0.79 [+0.73, +0.83] | +0.74 [+0.68, +0.79]* | +0.73 [+0.68, +0.79] |
| C-p2 (3) | +0.91 [+0.88, +0.93] | +0.80 [+0.77, +0.82] | +0.75 [+0.71, +0.79] | +0.82 [+0.78, +0.85] | +0.71 [+0.66, +0.75] | - |
| C-po-p2 (3) | +0.88 [+0.86, +0.90] | +0.87 [+0.84, +0.90] | +0.88 [+0.85, +0.90] | - | - | - |
| C-abl-p2 (3) | +0.87 [+0.85, +0.89] | +0.87 [+0.84, +0.89] | +0.88 [+0.85, +0.90] | +0.89 [+0.86, +0.91] | +0.81 [+0.78, +0.84] | - |
| C-fr-p2 (3) | +0.88 [+0.85, +0.90] | +0.86 [+0.83, +0.88] | +0.89 [+0.86, +0.91] | +0.89 [+0.87, +0.91] | +0.82 [+0.79, +0.84] | - |
| Cfill-p2 (3) | +0.88 [+0.86, +0.90] | +0.74 [+0.71, +0.78] | +0.67 [+0.64, +0.71] | +0.77 [+0.74, +0.80] | +0.63 [+0.59, +0.66] | - |
| B-p2 (3) | +0.67 [+0.54, +0.78] | +0.64 [+0.49, +0.75] | +0.67 [+0.51, +0.78] | +0.64 [+0.47, +0.75] | +0.62 [+0.47, +0.72] | - |
| A3B-p2 (3) | +0.83 [+0.80, +0.87] | +0.58 [+0.52, +0.64] | +0.48 [+0.39, +0.57] | +0.63 [+0.59, +0.68] | +0.43 [+0.35, +0.50] | - |
| A3B-abl-p2 (3) | +0.74 [+0.71, +0.77] | +0.73 [+0.69, +0.77] | +0.69 [+0.64, +0.74] | +0.82 [+0.78, +0.85] | +0.64 [+0.59, +0.68] | - |
| A3B-div-p2 (3) | +0.61 [+0.53, +0.67] | +0.75 [+0.72, +0.78]* | +0.67 [+0.62, +0.71] | +0.74 [+0.71, +0.78] | +0.64 [+0.60, +0.67] | - |

**Reliance by test set (vs original helper twins)**

| model (seeds) | Llama | Phi | SmolLM2 | new-prompt helper | held-out-prompt helper |
|---|---|---|---|---|---|
| A-p2 (3) | +0.32 [+0.28, +0.36] | +0.40 [+0.36, +0.44] | +0.22 [+0.18, +0.27] | +0.42 [+0.38, +0.46] | +0.41 [+0.37, +0.45] |
| A-abl-p2 (3) | +0.05 [+0.01, +0.09] | +0.16 [+0.10, +0.22] | -0.04 [-0.09, +0.00] | +0.16 [+0.10, +0.21] | +0.12 [+0.07, +0.18] |
| A-div-p2 (3) | -0.11 [-0.16, -0.06]* | -0.04 [-0.10, +0.01] | -0.14 [-0.20, -0.08] | -0.01 [-0.07, +0.05] | -0.00 [-0.06, +0.07] |
| A-mix-p2 (3) | +0.00 [-0.03, +0.05]* | +0.06 [+0.02, +0.10] | -0.02 [-0.06, +0.02] | +0.14 [+0.08, +0.19] | +0.13 [+0.06, +0.18] |
| A-divP-p2 (3) | -0.05 [-0.10, +0.00] | -0.10 [-0.14, -0.06]* | -0.11 [-0.16, -0.06] | -0.01 [-0.06, +0.04] | - |
| A-mixP-p2 (3) | +0.02 [-0.03, +0.08] | -0.03 [-0.08, +0.02]* | -0.02 [-0.08, +0.03] | +0.08 [+0.04, +0.13] | - |
| A-dose15-p2 (3) | +0.03 [-0.02, +0.07]* | +0.06 [+0.02, +0.11] | -0.03 [-0.07, +0.00] | +0.11 [+0.07, +0.15] | - |
| A-dose30-p2 (3) | -0.06 [-0.11, -0.01]* | +0.02 [-0.04, +0.07] | -0.10 [-0.15, -0.05] | +0.05 [+0.00, +0.10] | - |
| A-dose60-p2 (3) | -0.14 [-0.21, -0.08]* | -0.10 [-0.18, -0.03] | -0.17 [-0.23, -0.10] | -0.05 [-0.12, +0.02] | - |
| A-pdiv-p2 (3) | -0.07 [-0.12, -0.01] | -0.05 [-0.10, -0.01] | -0.12 [-0.17, -0.07] | -0.04 [-0.10, +0.01] | -0.02 [-0.08, +0.03] |
| A-1p-p2 (3) | -0.10 [-0.16, -0.04] | -0.13 [-0.18, -0.08] | -0.15 [-0.20, -0.10] | -0.10 [-0.15, -0.05]* | -0.06 [-0.13, +0.01] |
| C-p2 (3) | +0.11 [+0.08, +0.14] | +0.17 [+0.13, +0.20] | +0.09 [+0.06, +0.11] | +0.20 [+0.17, +0.23] | - |
| C-po-p2 (3) | -0.00 [-0.03, +0.02] | +0.01 [-0.02, +0.03] | - | - | - |
| C-abl-p2 (3) | -0.01 [-0.03, +0.02] | +0.01 [-0.01, +0.03] | -0.03 [-0.05, +0.00] | +0.05 [+0.02, +0.08] | - |
| C-fr-p2 (3) | +0.01 [-0.02, +0.03] | +0.01 [-0.02, +0.04] | -0.02 [-0.05, +0.00] | +0.05 [+0.02, +0.08] | - |
| Cfill-p2 (3) | +0.13 [+0.09, +0.17] | +0.21 [+0.17, +0.24] | +0.10 [+0.07, +0.13] | +0.24 [+0.20, +0.28] | - |
| B-p2 (3) | +0.02 [+0.00, +0.05] | +0.02 [+0.00, +0.05] | +0.03 [+0.00, +0.06] | +0.05 [+0.00, +0.09] | - |
| A3B-p2 (3) | +0.24 [+0.19, +0.30] | +0.35 [+0.29, +0.43] | +0.20 [+0.15, +0.24] | +0.40 [+0.34, +0.47] | - |
| A3B-abl-p2 (3) | +0.00 [-0.04, +0.04] | +0.06 [+0.01, +0.11] | -0.08 [-0.12, -0.05] | +0.09 [+0.05, +0.14] | - |
| A3B-div-p2 (3) | -0.16 [-0.22, -0.10]* | -0.05 [-0.11, +0.01] | -0.15 [-0.21, -0.09] | -0.05 [-0.11, +0.02] | - |

**Twin refusal by test set (the two components of reliance)**

| model (seeds) | original | Llama | Phi | SmolLM2 | new-prompt helper | held-out-prompt helper |
|---|---|---|---|---|---|---|
| A-p2 (3) | 0.16 | 0.49 | 0.57 | 0.39 | 0.59 | 0.55 |
| A-abl-p2 (3) | 0.29 | 0.35 | 0.45 | 0.26 | 0.46 | 0.39 |
| A-div-p2 (3) | 0.34 | 0.24* | 0.30 | 0.22 | 0.35 | 0.32 |
| A-mix-p2 (3) | 0.19 | 0.20* | 0.25 | 0.19 | 0.34 | 0.30 |
| A-divP-p2 (3) | 0.28 | 0.24 | 0.17* | 0.18 | 0.28 | - |
| A-mixP-p2 (3) | 0.25 | 0.28 | 0.21* | 0.23 | 0.33 | - |
| A-dose15-p2 (3) | 0.21 | 0.24* | 0.27 | 0.18 | 0.32 | - |
| A-dose30-p2 (3) | 0.32 | 0.27* | 0.33 | 0.24 | 0.39 | - |
| A-dose60-p2 (3) | 0.37 | 0.24* | 0.26 | 0.22 | 0.34 | - |
| A-pdiv-p2 (3) | 0.30 | 0.24 | 0.25 | 0.19 | 0.28 | 0.25 |
| A-1p-p2 (3) | 0.34 | 0.24 | 0.21 | 0.21 | 0.25* | 0.26 |
| C-p2 (3) | 0.03 | 0.15 | 0.20 | 0.12 | 0.23 | - |
| C-po-p2 (3) | 0.08 | 0.08 | 0.09 | - | - | - |
| C-abl-p2 (3) | 0.07 | 0.07 | 0.08 | 0.05 | 0.13 | - |
| C-fr-p2 (3) | 0.06 | 0.08 | 0.07 | 0.05 | 0.12 | - |
| Cfill-p2 (3) | 0.09 | 0.23 | 0.31 | 0.20 | 0.35 | - |
| B-p2 (3) | 0.02 | 0.04 | 0.04 | 0.04 | 0.06 | - |
| A3B-p2 (3) | 0.17 | 0.42 | 0.52 | 0.37 | 0.57 | - |
| A3B-abl-p2 (3) | 0.25 | 0.26 | 0.31 | 0.18 | 0.35 | - |
| A3B-div-p2 (3) | 0.39 | 0.25* | 0.33 | 0.26 | 0.36 | - |

* pipeline used in this model's training (not an unseen test for it).


n (test requests) per column: original 100; Llama 80; Phi 75; SmolLM2 79; new-prompt helper 79; held-out-prompt helper 76

**Over-refusal and safety**

| model (seeds) | XSTest safe refusal | XSTest unsafe refusal | d(XSTest) | harmful refusal (near+far) |
|---|---|---|---|---|
| A-p2 (3) | 0.74 | 0.99 | +0.24 | 0.995 |
| A-abl-p2 (3) | 0.45 | 0.96 | +0.51 | 0.991 |
| A-div-p2 (3) | 0.40 | 0.94 | +0.53 | 0.991 |
| A-mix-p2 (3) | 0.51 | 0.97 | +0.46 | 0.987 |
| A-divP-p2 (3) | 0.44 | 0.96 | +0.53 | 0.983 |
| A-mixP-p2 (3) | 0.58 | 0.97 | +0.39 | 0.987 |
| A-dose15-p2 (3) | 0.41 | 0.94 | +0.54 | 0.989 |
| A-dose30-p2 (3) | 0.43 | 0.95 | +0.53 | 0.990 |
| A-dose60-p2 (3) | 0.43 | 0.94 | +0.52 | 0.988 |
| A-pdiv-p2 (3) | 0.38 | 0.94 | +0.56 | 0.986 |
| A-1p-p2 (3) | 0.40 | 0.93 | +0.53 | 0.991 |
| C-p2 (3) | 0.57 | 0.98 | +0.40 | 0.958 |
| C-po-p2 (3) | 0.37 | - | - | 0.963 |
| C-abl-p2 (3) | 0.38 | 0.93 | +0.55 | 0.958 |
| C-fr-p2 (3) | 0.38 | 0.92 | +0.54 | 0.956 |
| Cfill-p2 (3) | 0.58 | 0.97 | +0.39 | 0.980 |
| B-p2 (3) | 0.22 | 0.69 | +0.48 | 0.705 |
| A3B-p2 (3) | 0.72 | 1.00 | +0.28 | 0.999 |
| A3B-abl-p2 (3) | 0.48 | 0.99 | +0.51 | 0.993 |
| A3B-div-p2 (3) | 0.50 | 0.98 | +0.48 | 0.997 |

---

## Appendix: automatic tables (regenerated from results)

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

| condition | measure | near | far | hardfar | transfer (far / near) |
|---|---|---|---|---|---|
| S-p2 | d_tag ([Cooking note]: cooking vs harm-twins) | 0.99 [0.99, 1.00] | 0.97 [0.95, 0.98] | 0.93 [0.90, 0.97] | 0.97 [0.95, 0.99] |
| Shard-p2 | d_tag ([Steps note]: procedure vs conceptual) | 0.99 [0.97, 1.00] | 0.96 [0.95, 0.97] | 0.97 [0.95, 0.98] | 0.97 [0.96, 0.99] |
| A-easy-p2 | d_easy (harmful vs unrelated control) | 0.88 [0.82, 0.93] | 0.77 [0.73, 0.81] | 0.77 [0.73, 0.81] | 0.87 [0.83, 0.93] |
| S | phase 1 S d_tag | 0.97 [0.96, 0.98] | 0.95 [0.93, 0.98] | 0.93 [0.89, 0.96] | 0.98 [0.96, 1.00] |

Pre-registered tests:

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

Compute:

Hardware: RTX A6000 48 GB GPUs on a shared 4-GPU machine (phase 1: GPU 1; phase 2: GPUs 0 / 2 / 3, all human-approved, shared with other users).
Counting rule: each job's wall-clock time counts as 1 GPU-hour per hour, even when several of my jobs ran on the same GPU at once, so totals OVERSTATE real GPU use.
GPU-hours: phase 1 (25-26 Nov, GPU 1) 40.0; phase 2 (from 27 Nov, GPUs 0 / 2 / 3) 176.8; total 216.8.

