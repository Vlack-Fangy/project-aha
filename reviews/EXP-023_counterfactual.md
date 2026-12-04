# EXP-023 counterfactual review (pre-flight data audit)

Statistic: Spearman rho(audit drop, trained Phi-half reliance) over 6-7 mixes. The pass needs rho >= 0.8 and an exact permutation p <= 0.05. State it as one-sided: for n = 6, passing means rho >= 0.829, p ~ 0.03.

**Design facts behind the alternatives below.**
- (a) A-abl-p2 and C-abl-p2 have identical twins, so identical audit scores, but different reliance (+0.16 vs +0.01). That pair is a tie the audit gets wrong by construction; it caps rho and breaks the "n! orderings" p-value.
- (b) Phase 1 BAL4 was trained differently, so its high baseline twin refusal compresses its reliance.
- (c) Every mix's reliance is already known, so the audit is not blind. Its choices (features, wrapper stripping, which test twins) can drift toward the known ranking.
- (d) Audit and reliance use the same writer (halves of ~75 Phi twins). Test-2 accuracy moves in steps of ~2.7 points.

**Positive: rho >= 0.8, p <= 0.05.**
- Alternative: the audit only re-encodes the designed ordering; any trivial descriptor would rank the mixes the same way.
- Cheapest separation (CPU): compute the cue-lexicon rate of the training twins and the share of non-helper twins. Report rho for each, plus the audit's partial rho given them.
- Also audit against the 4th writer (if it passes), so audit and outcome do not share a writer.
- Sentence: "Across mixes built to differ in writer cues, a bag-of-words audit of the training data ranked trained reliance on an unseen writer correctly (rho = X), [better than / no better than] counting cue words. This shows it tracks designed differences, not that it ranks arbitrary data."

**Null: rho < 0.8 or p > 0.05.**
- Alternative: a noise ceiling. Three mixes have reliance near 0 (A-div -0.04, C-abl +0.01, A-mix ?), and audit drops differ by about one item.
- Cheapest separation (CPU): bootstrap requests jointly for audit and reliance, and report the band of rho. If the band reaches below 0.8 even when the audit is perfect, the test could not pass.
- Second alternative: the model uses features BoW misses. Add character n-grams and length features next to the embedding probe.
- Sentence: "A bag-of-words audit did not predict trained reliance (rho = X [band]); the headline cue is therefore described only as 'a surface cue in the training data'."

**Opposite: rho < 0.**
- Alternative: the training method and regime set reliance (C-abl vs A-abl; phase 1 vs phase 2), not the data.
- Cheapest separation: rho on the 4 identically trained A-family phase 2 mixes only (A-p2, A-abl, A-div, A-mix; minimum p = 1/24), with method reported as a separate factor.
- Sentence: "Data-level cue separability did not order trained reliance; the training method mattered more than the audit captures."

**Mixed: an overall pass, but leave-one-out falls below 0.8, or BoW and the embedding probe disagree.**
- Alternative: one extreme mix (phase 1 BAL4 or A-p2) makes the correlation.
- Cheapest separation: the A-family subset plus the planned leave-one-out table.
- Sentence: "Agreement rests on [mix]; without it rho = Y, so the audit is suggestive only."

**Other fixes.**
- Hash the audit script before running it.
- Pre-state how ties are handled, or report C-abl separately.
- Give each audit score a CI.
- If the dose runs happen, freeze their audit scores BEFORE training: that is the only truly pre-flight test.

**Most important addition to the design:** pre-register trivial data baselines (cue-lexicon rate, share of non-helper twins) and require the audit to predict reliance beyond them.
