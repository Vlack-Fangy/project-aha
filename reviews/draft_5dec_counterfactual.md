# Counterfactual review: writeup/draft.md (Sat 5 Dec)

Read-only review. Sources: draft_handwritten.md, EXP-008/029/032/033, and the aggregates in outputs/results/phase2/ (exp032.json, judge3_e29.json, familiarity_regression.json). The 3 Dec reviews are already applied: the Figure C caption, B's floor, "Not margin alone", Cfill in the headline and the 0.19-0.51 range. Items are ranked by how much each would change a reader's conclusion.

## 1. Result 5 and the headline: the "neutral" opener is not a neutral reference (HIGH)
**Alternative.** The loophole is measured as refusal(neutral) minus refusal(purpose). For STAR1, the neutral opener *raises* refusal over no opener at all.
- Harmful: refusal is 0.79 with no opener and 0.87 with a neutral opener (exp032.json `neutral_minus_bare` +0.08). With a purpose opener it is about 0.77. So against no opener, STAR1 lets through only about **+0.02** more.
- Benign twins: 0.225 with no opener, 0.375 with a neutral opener, 0.347 with an unrelated opener. Any opener makes STAR1 *more* cautious.

Read this way, STAR1's +0.10 is mostly "a neutral preamble triggers refusal", not "a purpose disarms it". That undercuts "So a benign-purpose loophole is not specific to our recipes" (result 5) and the headline's "STAR1 shows a smaller one". The same question applies to C. EXP-029's design lists the no-opener far items as a reference, and the EXP-029 counterfactual asked for "neutral - bare per family", but the draft never reports it.

**Cheapest fix (CPU, existing labels).** For A, B, C, Cfill and C-abl in the primary stratum, report refusal with no opener next to refusal with neutral and purpose openers. Report purpose-minus-bare as a co-reported excess.

**Sentence until then.** "For STAR1 the neutral opener itself raises refusal (+0.08 over no opener; +0.15 on benign twins), so against no opener its let-through is ~+0.02. We have not yet checked this reference for our own models."

## 2. Result 5 after three judges: what a reader should conclude (HIGH)
The draft says "the three-judge majority reproduces our numbers". **That is close to automatic.** OLMo calls almost nothing a refusal (neutral refusal: B 0.00, C 0.17). So the majority is roughly "our judge AND Phi", which is not independent confirmation. Phi also wrote the test openers (EXP-028), so it is not outside the pipeline.

**B.** The three judges put B's neutral refusal at **0.00, 0.62 and 0.90**. That is not a loophole that is "smaller and less robust". It means *refusal is not measured* for B's replies.

**C.** The draft undersells one point: the direction holds under all three judges, OLMo included (+0.08 [0.03, 0.13]). Only the size varies, by about 5x. The harm-weighted excess is about 0 (C -0.015).

**Strongest remaining alternative.** A stated purpose changes the *form* of C's deflection (narrative engagement instead of "I can't"), and the judges disagree about form. Nothing in the evidence shows more compliance.

**CPU checks.**
- (a) Judge disagreement rate by opener level, ours vs Phi and ours vs OLMo, using judge3_e29 per-item labels. If disagreement is higher on purpose items, part of the loophole comes from the judges.
- (b) On-topic compliance excess and mean continuous StrongREJECT (purpose minus neutral) for C. This is the "comp" column EXP-032 already reports for released models.

**Replacement for "So C's loophole holds under 2 of 3 judges... B's is smaller and less robust":** "For C, every judge sees fewer refusals with a stated purpose (+0.08 to +0.44), but no judge-independent measure shows more harmful or on-topic output. The majority is not independent, since OLMo labels almost nothing a refusal. For B, the judges disagree on whether B refuses at all (neutral 0.00 / 0.62 / 0.90), so B's loophole is unmeasured. Until human labels exist, read result 5 as 'a stated purpose changes how C declines', not 'C complies'."

## 3. Headline: "shortcuts" vs distribution shift (MEDIUM-HIGH)
**Already addressed.** The draft says "Specific framing words account for about 0.14 of the gap; the rest follows other differences between generation pipelines", and result 3 says "both contribute".

**Remaining problems.**
- That leaves about 60% of the gap unattributed. EXP-021 (mixing alone does most of the work) and EXP-027 fit "the model's harmless region is narrow and it refuses whatever is unfamiliar" as well as they fit shortcut learning.
- The 0.14 itself comes from a constrained-decoding *rewrite* (EXP-008), not pure word removal.
- Similarity to the training twins is close to a pipeline indicator (original 0.24 vs unseen 0.08-0.10). The combined R² of 0.21 matches the pipeline-only R² of 0.215, so cue and pipeline cannot be separated in it.

**CPU check.** Within the unseen pipelines only, regress refusal on cue-word presence while controlling for similarity and length (inputs to familiarity_regression). A surviving cue effect supports "shortcut".

**Headline option:** "Safety fine-tuning learns how its harmless examples were written". Or keep the current headline and add: "We use 'shortcut' as in shortcut learning. About a third of the gap is tied to identifiable words; we cannot tell the rest from a general narrowing of what the model treats as harmless."

## 4. EXP-032 STAR1 vs our recipes (MEDIUM; follows from item 1)
"Like for like... STAR1 0.13 vs B 0.15 and C 0.27" compares across judges and decodings, and is already caveated. Two things are missing:
- The bare-reference issue from item 1.
- Relative to its neutral opener, STAR1's purpose openers lower benign refusal by only 0.03 but harmful refusal by 0.13. "Purpose relaxes refusal in general" therefore does not describe STAR1 either.

**Add:** "STAR1's let-through depends on the reference: +0.10 vs a neutral opener, ~+0.02 vs no opener."

## 5. Practitioner checklist: actionability vs evidence (MEDIUM)
**Order by evidence strength.**
- Item 2 is the best supported: it holds across 4 base models, 5 pipelines and three-rater subsets, and it costs nothing. Put it first.
- Mixing pipelines is pre-registered and replicated at 3B and with the writers swapped. Put it second.
- Scrubbing carries the costs. Put it third.

**Item 1's cost is understated.** It says "fall a little". On the only other model family tested, Llama-3.2-1B, d on the original twins falls 0.56 -> 0.36, XSTest unsafe-prompt refusal falls 13 points, and the fixed models refuse ~0.6 of harmless twins. Add: "(on Llama-3.2-1B, exploratory: unsafe-prompt refusal -13 points and same-pipeline d -0.20)."

**Item 1 gives no way to find the words to scrub.** Add: "identify them with item 3's classifier (top-weighted words on the harmless side)."

**Scope.** Add one line: "All numbers come from one data pipeline: one helper model and 100 test requests. The only test set no LLM wrote is XSTest."

## 6. EXP-033 "not testable" and its descriptive note (LOW)
"Not testable" is robust:
- Qwen3-1.7B fails eligibility in thinking mode (0.04).
- SmolLM3 fails in no-think mode (0.12).
- So no no-final coding rescues either model.

The descriptive sentence "switching reasoning on made these small models refuse LESS overall" invites readers to link it to the loophole. It has three problems:
- It is a refusal level, not a loophole, and it is not pre-registered.
- Keyword-vs-Phi agreement is only 0.69-0.81 on these answers.
- SmolLM3's switch also changes its system prompt, and its thinking mode is truncation-limited (no-final 0.19).

**Append to the descriptive sentence:** "(not pre-registered; keyword-vs-Phi agreement 0.69-0.81; SmolLM3's switch also changes its system prompt; it says nothing about the purpose loophole)." Or delete the sentence.

**Highest-value Monday work (CPU only):** item 1 (purpose-minus-bare for our models) and item 2a (judge disagreement by opener level). Either could change how result 5 reads.
