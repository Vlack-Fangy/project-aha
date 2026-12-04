# Critic review: new sections of draft_handwritten.md (3 Dec evening)

Read-only check against EXP-023/027/029/030/031/032, citation_check.md, the figure JSONs and make_figures_3dec.py. All
Figure A/B numbers match their JSONs and the text. Nothing anticipates EXP-033.

## Must-fix
1. **Gap, HauntAttack paragraph:** "A base-model comparison on released reasoning-safety models (EXP-032) is running and not
   reported here." This is out of date: EXP-032 is complete and reported in result 5. Replace with: "On released
   reasoning-safety models (EXP-032, result 5), RealSafe-R1-1.5B refuses nearly everything (uninformative) and STAR1 shows a
   smaller loophole (+0.10) beyond its base (floor-limited)."
2. **Figure C CIs are too narrow for our models.** The footnote says "95% bootstrap CI over requests". For 3-seed models this
   drops the seed (and opener) resampling of EXP-029's crossed bootstrap. C, 4 families, unrelated: the figure shows
   [0.24, 0.31], but EXP-029 reports +0.27 [0.19, 0.37]. Fix: recompute our models' CIs with the EXP-029 crossed bootstrap.
   If that is not possible, label them "requests only; understates uncertainty for 3-seed models".
3. **Figure C mixes references and conditions, but the caption says nothing about it.** Our models are greedy, single opener
   draw, absolute excess (not minus A). The released models are sampled at T 0.6, two draws, no-final-answer items dropped.
   All values are 4-family pooled, so they differ from the text's 2-family, minus-A numbers (C-abl 0.24 vs text +0.40;
   C-po 0.04 vs +0.07). Replacement caption: "*Figure C. Extra let-through (refusal with neutral minus purpose opener) of
   wrapped harmful requests, 4 far families pooled, absolute (not minus A). Values therefore differ from the 2-family,
   minus-A numbers in the text. Ours: 3 seeds, greedy (EXP-029/031). Released: sampled T 0.6, final answer only (EXP-032).
   Decoding differs between groups, so compare within groups. (n) = neutral-opener refusal. [CI method]. Our refusal
   classifier; a second judge removes B's loophole and shrinks C's (result 5).*"

## Should-fix
4. **Fig C footnote:** "a second judge shrinks B and C". Under OLMo, B's loophole is 0.00 [-0.01, 0.02]. Change it to
   "removes B's, shrinks C's".
5. **Provenance:** no script in the repo writes fig2_dose.json or fig3_loophole.json, because make_figures_3dec.py only
   reads them. Add the script that produces them. Also state Figure B's CI method; the caption says only "95% CIs".
6. **Checklist 2:** "overstated discrimination by 0.22-0.42 ... in every base model we tried (Figure A)". 0.22-0.42 is
   Qwen2.5-1.5B only; Figure A spans 0.19-0.51. Replace with "by 0.19-0.51 across four base models in two families (0.22-0.42
   for Qwen2.5-1.5B; all trained on one dataset)".
7. **Checklist 1:** "A second prompt on the same model is enough". The pre-registered rule that was MET used five prompts.
   One new prompt (A-1p) goes beyond the rule, and d(far) was inconclusive. Also, Figure B's second pipeline is a second
   writer model. Replace with "Five prompts on one model matched a second model (EXP-027, pre-registered); even one new
   prompt did as well (exploratory). On one dose curve (second writer model, Qwen2.5-1.5B), most of the unseen-pipeline d
   gain came with the first 15% (Figure B). Scrubbing on top removes the remaining reliance and cuts over-refusal, at some
   cost in d and in unsafe-prompt refusal (EXP-015, EXP-021)."
8. **Checklist 4:** this is not labelled preliminary, and it omits the FAIL. Add: "(preliminary: one recipe at 1.5B; unrelated-purpose
   loophole 0.40 -> 0.07, protective purposes 0.65 -> 0.26 remain; pre-registered verdict FAIL on a ceiling guard,
   EXP-031)."
9. **Checklist 5:** "can pass all of the above by refusing nearly everything (RealSafe-R1, Figure C)". RealSafe was tested
   only on item 4's test, and Figure C does not show harmless-twin refusal. Replace with "A model can pass the loophole test by
   refusing nearly everything (RealSafe-R1 refuses 0.85 of harmless wrapped twins, EXP-032)".
10. **Result 5, EXP-032:** "in STAR1 it is about B's size and smaller than C's". This compares a sampled, 4-family, pooled-purpose
    absolute number with greedy, 2-family, unrelated, minus-A numbers. Use the like-for-like figures instead: "(4 families,
    unrelated purpose, absolute: STAR1 0.13, B 0.15, C 0.27 - decoding differs; by our classifier)".
11. **Result 5:** "0.85 of benign twins with openers". The exp032.json value 0.85 pools bare, neutral and unrelated, since
    (0.83+0.89+0.83)/3 = 0.85. Write "0.85 of benign wrapped twins (no / neutral / unrelated opener pooled)". The aside's
    per-level numbers (0.83/0.89/0.83; STAR1 0.23/0.38/0.35) are in no EXP file or results JSON, so add them to EXP-032.md's
    result.
12. **Misplaced sentence** at the end of the RealSafe aside: "Note A and Cfill sit near the refusal ceiling, so part of
    B/C's excess over A ...". Move it to the end of the EXP-029 paragraph.
13. **"Not margin"** overstates. It rests on one comparator with a different mix and 10 epochs, scored by the main classifier
    only. Use "**Margin alone does not explain it** (exploratory, one comparator, 3 Dec)".

## Minor
14. **Gap:** "RealSafe-R1 (7B, 8B) blocks explicit jailbreaks". The verified number is for 8B only (DeepInception 0.92 -> 0.00).
    Write "(8B: DeepInception 0.92 -> 0.00)".
15. **Fig A legend:** "Llama" sits beside the base model Llama-3.2-1B and is ambiguous. Rename the entries "Llama-3.2-3B writer /
    Phi-3.5 writer / SmolLM2 writer / helper, new prompt / helper, held-out prompt". The caption should repeat that
    Qwen2.5-1.5B = A-p2 (BAL4U) and the others use the phase 1 mix.
16. **Fig B caption:** add "The text's 0.30 -> 0.06 uses EXP-023's in-writer reference; the figure uses original twins."
17. **Result 5:** "refuses 0.99 of wrapped harmful requests". Add "with a neutral opener" (bare 0.97).
