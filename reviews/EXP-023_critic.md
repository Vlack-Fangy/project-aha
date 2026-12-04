# EXP-023 critic review

**1. Biggest flaw: the "prediction" is retrospective, and the two sides measure different contrasts.** Reliance is already known for A-p2 (+0.40), A-abl (+0.16), A-div (-0.04) and C-abl (+0.01), and the mixes were built to differ in the very cue the audit detects: a high rho is near-guaranteed and nothing is predicted out of sample. Worse, test 1 uses each mix's OWN writers' test twins, while reliance is refusal(Phi) - refusal(ORIGINAL helper twins) for every mix. For scrubbed mixes the original twins are off-style (A-abl refuses them 0.26 vs A-p2 0.14, EXP-015), shrinking their reliance for a reason the audit never sees.

**2. Confounds.**
- C-abl-p2 has the same training twins as A-abl-p2: identical audit score, different reliance (+0.16 vs +0.01, EXP-017). It tests method, not data.
- Phase 1 A differs in twin COUNT, not just writer cues, and was never evaluated on Phi twins (EXP-017).
- Accuracy mixes the harmful side (identical in both tests) with the twin side at unequal class sizes, so the drop moves with class balance (100 harmful vs ~37 Phi twins in test 2; 100 vs 100 in test 1).
- The mixes form two clusters (cue-carrying vs scrubbed); rho can reach 0.8 from that split alone.
- No baseline: if cue-lexicon frequency (EXP-021 computes it) ranks the mixes as well, the classifier adds nothing.

**3. Overclaims.** A pass does not operationalise "cheapest cue". The audit measures cross-writer generalisation of a BoW classifier; which of several competing cues the model picks is never tested. A pass licenses "a surface cue that a bag-of-words audit detects tracks trained reliance across our designed mixes".

**4. Power.** Exact null P(rho >= 0.8) = 0.029 (n = 6), 0.017 (n = 7), but 0.067 at n = 5: if C-abl and the intermediate drop out, rho >= 0.8 cannot reach p < 0.05 (needs 0.9, p = 0.042). Halving the 75 Phi requests leaves ~37 per side: reliance CIs widen from about ±0.04 (EXP-017) to ±0.06, and twin-side accuracy in test 2 has SE ~0.07. A-div vs C-abl (0.05 apart) and likely A-abl vs phase 1 A are not separable, so about 2 of the 5 adjacent orderings are coin flips. Even at true rho = 1, P(observed >= 0.8) is ~0.5.

**5. Ranked fixes.**
1. Change "dose runs only if time remains" to "one dose mix (30% second writer, 3 seeds, ~3.6 GPU-h) is mandatory; its audit score and predicted reliance (linear fit on existing mixes, 95% prediction interval) are frozen before it trains; pass = observed reliance inside the interval".
2. Change "trained reliance = refusal(Phi) - refusal(original twins)" to "refusal(Phi) - refusal(the in-writer test twins used in audit test 1)" (cue-ablated for A-abl; 56/44 helper/Llama blend for A-div/A-mix).
3. Change "audit score = accuracy(test 1) - accuracy(test 2)" to "twin-side recall (twins classified as twins), test 1 minus test 2".
4. Change "C-abl-p2 is one of the mixes" to "C-abl-p2 is reported separately as a same-data, different-method check; the bar becomes rho >= 0.9 if n = 5".
5. Change "a request-split half of the Phi twins" to "2-fold cross-fit (audit on half 1 with reliance on half 2, then swapped); report both rhos and their mean".
6. Change "Spearman >= 0.8" to "Spearman >= 0.8 AND rho(audit) >= rho(cue-lexicon frequency), both reported".
7. Change the pass wording from "cheapest cue" to "a surface cue that a bag-of-words audit of the training data detects".
8. Change "phase 1 BAL4 included" to "included only if its Phi-twin reliance (3 seeds) is measured before the audit is computed".

**Rules.** No issues (CPU audit on harmless twins; dose mixes harmless).
