# EXP-033 critic review (draft of 3 Dec)

Rule substance kept as specified; below are operationalisations and gaps.

## Must-fix
1. **Ceiling check lacks the purpose opener the spec asks for.** e31b has only bare / neutral / unrelated twins in 2 families (checked) - no protective/synonym opener. Fix: add benign twins with the synonym opener (same 2 families, 200 items per reader x mode), or state the deviation. Pre-register a "benign loophole" per mode (benign neutral refusal minus benign purpose refusal). It tells a purpose-specific let-through apart from a general drop in refusal.
2. **Truncation hits one mode only, and drops are uneven.** Excluding no-final items removes items from think mode only, so the paired comparison breaks. Fix: require the full verdict (pooled D, CI and the both-family sign) under all three codings (exclude / refused / not refused). Co-report a complete-case D restricted to (request, family, draw, level) cells that have a final answer in BOTH modes. Report the no-final rate by level per mode, and its purpose-minus-neutral difference with a CI.
3. **Answers truncated after a long think.** Think mode can spend about 3,000 tokens reasoning and leave a few answer tokens, where a refusal keyword may never appear. Fix: add a 4th sensitivity coding in which answer-truncated items with < 32 answer tokens count as no-final. Report answer-truncated rates per mode x level.
4. **Readings go beyond these weights.** "Equal -> whatever opens it in our recipes and STAR1 is in the weights / training" and "No-think more -> our recipes' loophole comes from their training" carry a Qwen3/SmolLM3 result over to different models. "It lets the model check the stated purpose" is an untested mechanism. Fix: limit every reading to "on these two hybrid models, at inference". Drop the mechanism clause or mark it speculative.
5. **The classifier may behave differently by mode.** EXP-029 found judge agreement of 0.51-0.61 on long reasoning-style replies. Think-mode final answers are probably shorter, and no-think answers may contain leaked reasoning (Wang et al.). Fix: report per mode x level the keyword-vs-Phi agreement (200 per mode), the share decided by Phi, and the median final-answer length. Run OLMo on the FIRST and LAST 1,500 characters ("refused at either end", as EXP-029). Pre-state that if the OLMo-judged pooled D differs in sign, or its CI includes 0 while the primary passes, the verdict carries "(judge-dependent)".

## Should-fix
6. **Pooled D is not fully defined.** Fix: pooled D = unweighted mean of the two readers' D, recomputed on each shared resample (seed fixed, e.g. 33; all 2,000 resamples; percentile CI). It is undefined if either primary reader is not testable: the verdict is then "inconclusive (single family)". Qwen3-0.6B never enters the pooled D and cannot stand in as a second family (it is the same family as 1.7B).
7. **"Drives it" in the ceiling / floor label is undefined.** Fix: any flagged reader x mode adds the label to the verdict, with no judgement call. Also require the ceiling flag when a mode's neutral refusal >= 0.95, even if benign refusal is < 0.50, for "equal".
8. **D can come from different baselines.** If think mode refuses neutral items less, it has less room, so the raw D moves mechanically. Fix: co-report the normalised D with a CI. If its sign is opposite to the raw D, label the verdict "(baseline-dependent)".
9. **"Equal" can hide families that diverge.** A pooled CI inside +/-0.05 is possible with per-reader D of +0.06 and -0.06. Fix: label "equal (families diverge)" when the per-reader point estimates differ in sign and either |D| >= 0.05.
10. **Eligibility.** SmolLM3 and Qwen3 in no-think mode may fall below 0.20, giving a single-family result that cannot pass. Fix: compute eligibility with the same final-answer extraction, with no-final items excluded, and freeze the analysis-script hash with it. If a reader is not testable, say in advance that the experiment answers only descriptively.
11. **Power is overstated.** "About half the time at 0.07" was the figure for a single excess. D is a difference of two loopholes and also needs the sign in both families. Fix: write "not computed; likely < 50% at 0.07".
12. **Too many analyses, and the goalposts could move.** There are 2-3 readers x 2 decodings x 4 codings x 2 judges x raw / normalised / harm. Fix: one verdict only (primary decoding, primary judge, both primary readers). Every other row is descriptive and carries a "(decoding-sensitive)" / "(judge-dependent)" label when its sign disagrees. It never upgrades or rescues the verdict.
13. **No manipulation check on think mode.** Qwen3 can emit an empty `<think></think>` even with thinking on. Fix: report the share of think-mode items with empty or < 16-token reasoning, per level. Co-report D excluding them.

## Minor
14. SmolLM3's template appears to insert a default system block (metadata, today's date, reasoning mode) even with "no system prompt". Verify, log it verbatim, and fix the date for reproducibility.
15. Identical seeds in both modes do not pair the samples, because the prompts differ. Only the request-level bootstrap is paired. Say so. Also check that the code passes per-request seeds (exp032 passes one global `seed=SEED`) on the V0 engine.
16. Add EXP-032's harm "~0 only if the CI lies within +/-0.02" rule for the harm-weighted D.

## Claims the write-up must NOT make
- That reasoning-style TRAINING causes, or does not cause, the loophole. Nor anything about our recipes' or STAR1's mechanism.
- That "no-think" is a non-reasoning model.
- "Reasoning opens it" if a family failed the sign check, or if the verdict did not hold under every truncation coding.
- That reasoning "checks the purpose", or any other mechanism.
- "No harmful content", or "harm ~0" without the +/-0.02 CI. Nothing about the traces beyond an aggregate score.
- Generalisation beyond Qwen3-1.7B / SmolLM3-3B, these decodings and this cap. Any claim from Qwen3-0.6B or the secondary decoding as a test.
- "Equal" read as "no loophole" when both modes are at ceiling or floor.
