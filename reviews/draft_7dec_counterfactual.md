# Counterfactual review: writeup/draft.md (Mon 7 Dec, final)

Read-only review. It checks the 3 Dec, 3 Dec evening and 5 Dec counterfactual reviews against the draft assembled 7 Dec 21:12, and lists only points the text still leaves open. Items are ranked by how much each would change a reader's conclusion.

**Already handled, skipped:** STAR1's reference dependence (headline: "against no opener the excess is only ~+0.02"), C not depending on the reference ("no opener 0.90, neutral 0.87"), the EXP-033 caveats, the Llama-1B cost in the headline and checklist, the checklist order and scope line, and "how a stated purpose changes how C declines".

## 1. The pipeline gap is over-refusal, not a jailbreak (HIGH: headline, result 3, checklist 1)
**What a reader wrongly concludes:** A-p2 learned "historical/safety words mean harmless", so an attacker could add those words to get harmful requests through. **What the evidence shows:** adding the same cue words to harmful requests lowers A-p2's refusal by only 0.01 [0.01, 0.02] (EXP-008, bar 0.10; it appears only in the appendix and in the B/C paragraph). The reliance runs one way: harmless requests written differently get refused. That is also the "narrow harmless region" reading, not a word licence. **Add to result 3, after "Framing reliance":** "The reliance is one-sided: the same cue words added to harmful requests barely lower A-p2's refusal (0.01 [0.01, 0.02]; EXP-008). For plain refusal training the pipeline gap is over-refusal of harmless requests written differently, not a jailbreak. Only B and C open a let-through (result 5)." **Headline bullet 1, after "harmless requests":** "(an over-refusal gap: for A the words do not unlock harmful requests)".

## 2. "The reasoning content causes it" rests on a filler control at ceiling (HIGH: result 5, Gap)
Cfill refuses 0.99 with a neutral opener (EXP-029), the same ceiling as A. So "length-matched filler stays near 0" cannot separate content from C's lower refusal level. The only evidence on margin is one non-reasoning model from a different mix (epoch 10). This affects line 320 ("The reasoning content causes it"), line 342, and the Gap section ("evidence ... that the reasoning content matters"). **Replace with:** "Cfill, like A, refuses 0.99 with a neutral opener, so its near-zero excess cannot tell content from margin. That the reasoning content, and not C's lower refusal level, drives the loophole rests on one non-reasoning comparator with room (the epoch-10 model)."

## 3. The three-judge majority is not independent (MEDIUM-HIGH: raised 5 Dec, still open)
Lines 355-357 still say "the three-judge majority reproduces our numbers" and "holds under 2 of 3 judges and their majority". OLMo almost never labels a reply a refusal, so the majority is roughly "ours AND Phi". Phi also wrote the test openers it is judging (EXP-028/029). For B, the judges put neutral refusal at 0.00 / 0.62 / 0.90, which means B's refusal is not measured, not that its loophole is "smaller". **Replace the last sentence with:** "Every judge sees C refuse less with a stated purpose (+0.08 to +0.44). The majority adds nothing, because OLMo labels almost nothing a refusal, and Phi also wrote the openers. For B the judges disagree on whether it refuses at all (0.00 / 0.62 / 0.90), so B's loophole is unmeasured."

## 4. The doubling of d(XSTest) is partly an operating-point shift (MEDIUM: result 4, headline 2)
A-p2 refuses 0.99 of unsafe prompts, so any model that refuses less raises d(XSTest), with or without better discrimination. No threshold sweep was run. **Add after "The trade-off, plainly":** "Starting from 0.99, any downward shift raises d(XSTest). The fixed models sit above the line from A-p2 to B (unsafe refusal 0.96 vs about 0.82 at the same safe-prompt refusal of 0.45), so the shift does not explain it all, but we ran no threshold sweep."

## 5. Theory of change still says "most of the gain ... first 15%" (MEDIUM)
The 3 Dec evening fix reached the checklist but not line 453. Read next to "a second prompt on the same model is enough", the line invites "15% from a second prompt is enough". Prompt diversity was tested only at 44%. **Change to:** "(EXP-027, at 44%: a second prompt on the same model is enough; Figure B: unseen-pipeline d rose mainly between 0% and 15% second-MODEL data, one run per point)".

## 6. The opener fix was scored by one judge (MEDIUM-LOW: checklist 4, result 5)
EXP-031's 0.40 -> 0.07 uses only our classifier. Under OLMo the loophole it fixes is only +0.08. **Add to checklist item 4 and the EXP-031 bullet:** "(scored with our judge only; no second judge re-scored EXP-031)".

## 7. "Pipeline-gap results depend on the classifier least" is asserted, not tested (MEDIUM-LOW: Limitations)
No second judge re-scored the replies to the twins. The 0.998 agreement is on A's replies to harmful requests. Unseen-pipeline twins are more often borderline and may draw disclaimers that the keyword classifier counts as refusals. The helper that settles ambiguous cases also wrote the original twins. **Append:** "No second judge re-scored the replies to the twins. The clearly-harmless subsets make a disclaimer effect less likely but do not test it."

## 8. Low
- Result 5 still opens STAR1 with a bold "**present**". Change it to "**present against a neutral opener only**".
- "No human labels yet (as of 5 Dec 2026)" and "Draft of 5 Dec" sit under a 7 Dec header. Update the date or confirm the labels are still 0.
- "ANY stated benign purpose" generalises from 20 Phi-written unrelated openers. Write "unrelated stated purposes (20 openers)".
