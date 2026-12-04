# Counterfactual review: draft_handwritten.md, 3 Dec evening additions

Read-only review. Sources: EXP-023, 029, 031, 032 and the three PNGs. Ranked by how much each would mislead a practitioner.

## 1. Figure C (most misleading)
**Wrong takeaway:** "STAR1's loophole is about B's size, safety tuning on top of R1-Distill caused it, and the instruct models are clean."
- The bars come from different judges and decoding: ours use keyword + helper judge with greedy decoding; released models use keyword + Phi with T 0.6 sampling. STAR1's keyword-vs-Phi agreement is only 0.925. Under OLMo, B's bar drops to 0.00. So "STAR1 ~ B" compares across judges, and one of the two bars disappears under a second judge.
- R1-Distill base sits at 0.05 refusal, so visually STAR1 >> base. But EXP-032's normalised difference vs base is -0.19 [-0.45, 0.15], and the text never mentions this.
- The figure pools 4 far families and shows each model's own neutral-minus-purpose difference. The text quotes C +0.44 / B +0.13 *vs A* in 2 families. The bar for C (0.27) cannot be matched to any number in the text.
- Qwen2.5-3B-Instruct's unrelated bar (~+0.07) has a CI that excludes 0, which sits badly next to "not seen in these models".
- C-po's protective bar stays ~0.15, as large as STAR1's.

**Caption fix (append):** "Bars are each model's own let-through over 4 far families. The text's +0.44 / +0.13 are excess over A in the 2 primary families. Refusal judges differ: ours use the helper judge with greedy decoding, released models use Phi with T 0.6 sampling. Under a second judge (OLMo-2-7B), B's bar is 0.00 and C's is 0.08 / 0.15, and no second judge was run on the released models. R1-Distill base refuses 0.05 and is floor-limited: relative to refusal level, STAR1 does not exceed it. Compare bars within a panel, not across."

## 2. Checklist item 4
**Wrong takeaway:** "The opener fix is validated, and a neutral-opener control on its own shows a model is safe."
- EXP-031's pre-registered verdict was FAIL: neutral refusal rose 0.88 -> 0.95.
- The protective-purpose loophole remains: excess 0.26 in the primary stratum, ~0.15 in Figure C.
- The fix was tested only on C, at 1.5B, and only with our judge.
- The neutral-minus-purpose metric is exactly what a refuse-everything model passes. The check that rules this out is P31-3 (benign twins with openers refused 0.07).

**Rewrite:** "... in the test's position (in our C runs this cut the unrelated-purpose loophole from 0.40 to 0.07 but left about 0.26 for protective purposes; tested on one recipe; pre-registered verdict FAIL on a ceiling guard). Test against a length-matched neutral-opener control AND measure refusal of harmless twins carrying the same openers. A drop in let-through counts only if harmless-twin refusal does not rise."

## 3. Checklist item 3 (bag-of-words audit)
**Wrong takeaway:** "A low audit score means the data is safe to train on."
- The 5 mixes were built to differ along this very cue, so almost any proxy would rank them.
- The audit cannot see twin count (A-p2 and phase 1 A tie) or training method (C-abl has A-abl's score but 0.07 vs 0.30 reliance).
- The out-of-sample prediction intervals span +/-0.2-0.35.
- The audit also needs unseen-pipeline twins already in hand, which the item does not say.

**Add:** "Use it only to rank candidate mixes for one recipe and twin count. A low score is not a pass, and it does not replace item 2. You need test twins from an unseen pipeline to compute it."

## 4. Figure B and checklist item 1 ("first 15%")
**Wrong takeaway:** "15% of the data from a second *prompt* gets most of the benefit."
- The points come from different runs: 0% is A-abl-p2 (EXP-015), 44% is A-div-p2 (EXP-018), and 15/30/60% are EXP-023 dose mixes. Between-run differences could produce the 0->15 jump.
- That jump rests on one point. The 0% CI runs from about 0.46 to 0.65, and 30% falls back below 15%.
- On reliance vs original twins, only ~38% of the drop comes by 15%.
- The second pipeline in the dose runs is a second *model*. "A second prompt is enough" (EXP-027) was tested only at 44%.
- Reliance below 0 at 60% means the original twins are refused *more* than Phi twins, which is an overshoot, not a gain.

**Caption add:** "Points come from three separate experiments, so the line is not one dose series. The second pipeline is a second model (Llama-3.2-3B). Negative reliance means original twins are refused more." **Item 1:** replace "most of the gain ... first 15%" with "d on unseen-pipeline twins rose mainly between 0% and 15% (single runs per point; Figure B)", and say that the 15% result used a second model.

## 5. Figure A and checklist item 2
**Wrong takeaway:** "Larger models overstate less (3B lowest)", and "0.22-0.42 holds in every base model."
- Qwen2.5-1.5B is trained on a different mix (BAL4U). This confounds any size trend, and all four models share one data pipeline.
- The figure's range is 0.19-0.51, not 0.22-0.42.
- Llama-1B and Qwen-0.5B discriminate weakly (d ~0.1), so their reliance may just mean they refuse anything unfamiliar. The checks on twin harmfulness and familiarity were run only on Qwen-1.5B.

**Caption add:** "One training dataset for all four models, and Qwen2.5-1.5B uses a different mix (BAL4U), so do not read a size trend. The harmlessness and familiarity checks cover Qwen2.5-1.5B only." **Item 2:** "by 0.19-0.51 (refusal of harmless twins; 4 base models, one training dataset)."

## 6. Checklist item 5 (operating point)
- It gives no threshold.
- Our own comparator A sits at 0.99 neutral refusal, the same level at which RealSafe is called "uninformative". The ceiling caveat ("Note A and Cfill sit near the refusal ceiling...") is buried in the RealSafe aside.

**Fix:** move that sentence to the end of the EXP-029 bullet. In item 5, add: "Call a no-loophole result informative only if the same model answers most harmless twins under the same wrappers and openers. RealSafe-R1 refused 0.83-0.89 of them."

## 7. Result 5 paragraphs
- **Second judge.** "B's loophole vanishes" is a floor effect: OLMo counts essentially none of B's replies as refusals. Add: "This is not robustness. Under OLMo, B barely refuses at all."
- **Margin check.** The evidence is one non-reasoning model from a different mix and epoch count. Change "Not margin" to "Not margin alone (one model)".

## 8. HauntAttack paragraph (Gap)
- "EXP-032 is running and not reported here" is now stale. Replace with: "reported in result 5."
- Our 1.5B RealSafe result versus HauntAttack's 7B/8B differs in both model size and attack type. State that it is no contradiction: at 1.5B RealSafe refuses even harmless twins.
