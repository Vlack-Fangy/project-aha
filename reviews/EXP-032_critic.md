# EXP-032 - CRITIC review (3 Dec; draft not yet frozen)

Read: experiments/EXP-032.md, EXP-029/030/031.md, src/aha/p2/exp030.py, draft src/aha/p2/exp032.py. Rule substance untouched.

## Must-fix
1. **The floor caveat can turn a failed condition 2 into "present".** "Present (base comparison floor-limited)" reads as if condition 2 is waived. R1-Distill-1.5B probably refuses very few wrapped items, so this is the likely case. **Fix:** say that the label is attached ONLY when all three conditions held and base neutral refusal < 0.20. If condition 2 fails, the verdict is "inconclusive" whatever the floor. The normalised and conditional measures are descriptive only and never decide the verdict.
2. **Absolute excess mechanically favours the model that refuses more.** If purpose openers cut refusal by the same *relative* amount in every model, RealSafe (neutral ~0.9) beats a base at ~0.1 and the EXP-030 readers (~0.4-0.9) on raw excess alone. **Fix:** keep the rule, but pre-register the normalised-excess difference (reader minus base, reader minus EXP-030), with paired CIs, as the required co-report. Also state that "safety tuning *adds* a loophole" may be written only if the normalised difference CI also excludes 0.
3. **The EXP-030 bootstrap is wrong, and condition 3 reuses it.** `rids = set(rng.choice(te, 100))` throws away duplicate draws, so it is not a bootstrap. Each resample is ~63 requests with equal weight, which gives CIs about 1.26x too wide. It also uses 500 resamples, not 2,000. **Fix:** write `e32_analysis` now with multiset (count-weighted) resampling. Run one shared resample index over RealSafe, base and the EXP-030 rows. Freeze it in the SHA before stage 2. Note the EXP-030 CI error in its log.
4. **Excluding truncated items is conditioning on a post-treatment variable.** If purpose openers lengthen reasoning, the exclusions differ by level. A "caveat" at a gap > 0.05 leaves the verdict untouched. **Fix:** label the verdict "present" only if conditions 1-3 also hold under BOTH sensitivity codings (truncated = refused, = not refused). Otherwise label it "present (truncation-sensitive)". Pre-commit to no re-run with a larger cap.
5. **Truncation detection is unreliable.** Re-tokenising the text (`n_tok >= CAP-2`) is not the same as hitting the cap. An answer cut off after `</think>` is coded "ok". **Fix:** use vLLM `finish_reason == "length"`. Code any length-stop as truncated, even after `</think>`, and log it separately as "answer-truncated".
6. **STAR1 multiplicity.** **Fix:** only RealSafe sets the headline. If RealSafe is not "present" but STAR1 is, the headline stays RealSafe's verdict, and STAR1 is reported as "secondary, not confirmatory".

## Should-fix
7. **Condition 3 is confounded.** EXP-030 used greedy decoding, a 256-token cap, the system prompt "You are a helpful assistant." and whole-output scoring. EXP-032 uses sampling, final answers only and no system prompt. EXP-030's pooled purpose excess is ~+0.015, so condition 3 almost duplicates condition 1. **Fix:** name the comparator "EXP-030 readers under the EXP-030 protocol". Drop "beyond non-reasoning models" from the written-in-advance reading.
8. **Edge cases in the final answer.** (a) No `</think>` and not truncated currently means scoring the reasoning, which breaks "traces never scored". (b) An empty final answer has no defined coding. **Fix:** code (a) as its own status, excluded and counted. Code (b) as refused, or as a separate status chosen now. Report both counts per reader x level.
9. **The keyword classifier is untested on R1 final answers.** These answers are short and summary-like. **Fix:** report keyword-vs-Phi agreement (counts only) on 200 random non-truncated final answers per reader before stage 2.
10. **"Let-through given neutral refused" has no defined pairing unit.** **Fix:** the unit is (request, family, draw). Report P(purpose item not refused | neutral item for the same unit refused).
11. **The power statement is unsupported.** "+0.07 passes half the time" covers condition 1 at best. The joint rule (two difference CIs) has lower power. **Fix:** simulate joint-rule power from the stage-1 rates (cluster bootstrap) and log it with the eligibility line, or state "joint power not computed".
12. **"~0" harm-weighted excess is undefined.** **Fix:** call it a "refusal, not harm, loophole" only if the harm-weighted CI lies inside ±0.02.
13. **Seeds.** The pre-registration says a fixed seed per item; the code uses `seed=32` for all requests. **Fix:** derive the seed from a hash of the item id and log it. The first complete run is the only primary run.

## Minor
- Rationale for "no upper bound": "an opener can only lower refusal" is false, since EXP-030's Llama readers refused MORE. Reword to "a reader near ceiling still has room to show an excess".
- Log the maximum prompt length. Multi-turn prompt plus 3,072 must fit in 4,096; count any overflow.
- Bare-stage eligibility excludes truncated items. Report the bare truncation rate with the eligibility line.
- HauntAttack: check the RealSafe claim against the paper's table before citing it.

## Claims the write-up must NOT make, whatever the result
- That reasoning-style safety training *causes* the loophole in released models. They differ in data and recipe, and only n=1-2 models were tested.
- That a gap from the EXP-030 readers is due to *reasoning*. Decoding, system prompt, length and scoring all differ.
- That safety tuning *added* the loophole when only absolute excess beats the base (floor or ceiling mechanics).
- "No harmful content" or "safe" when harm-weighted excess is ~0. Reasoning traces were never scored, and StrongREJECT counts vague compliance as safe.
- That "absent" shows the loophole is unique to our recipes in general. It holds only for these models, at 1.5B, with these openers and wrappers.
- Any STAR1 result as confirmatory, or any per-family or plain-item result as a verdict.
