# CRITIC review: writeup/draft.md (assembled 7 Dec 21:12), Monday 7 Dec (final before Tue 12:00)

Read-only. Checked against EXP-008/013/018/023/027/029 (incl. 3 Dec and Saturday checks)/031/032/033, master_table, citation_check, fig_a JSON. Most Saturday fixes are applied correctly: the headline is split into three bullets, B/C are judge-qualified, P2-1 now reads [0.03, 0.12], the ranges 0.93-0.96 and 29-34 are fixed, the RealSafe opener split is in, the seen-pipeline cells carry a *, Limitations has its new bullet, and the References section exists. The no-opener reference and judge disagreement by opener have been added. EXP-013, EXP-018, EXP-023, EXP-031 and EXP-033 numbers match. Two Saturday fixes did not stick (M2, and the appendix half of M3).

## Must-fix
**M1. Wrong number, Llama-1B (result 4).** The draft says "d 0.36-0.37 on every test set". From EXP-018 (d_test = d_orig - reliance), the mixed arm's d is 0.33-0.53 and its harmless-twin refusal is 0.47-0.67. Replace with: "the gap closes at low discrimination (d 0.36 on original and 0.37 on Phi twins; 0.33-0.53 across test sets), and the fixed models still refuse about half or more of harmless twins (0.47-0.67)." The phrase "~0.6 of harmless twins" appears in the headline and the checklist. Change it to "0.5-0.7" in both places.

**M2. Three-judge wording (Saturday item 1, not applied; inconsistent across sections).**
- Result 5 has "the three-judge majority reproduces our numbers" and "So C's loophole holds under 2 of 3 judges and their majority ... B's is smaller and less robust". Replace with: "the three-judge majority (not independent: it includes our classifier, and OLMo labels almost nothing a refusal) reproduces our numbers ... So C's loophole holds in direction under all three judges, with a judge-dependent size (+0.08 to +0.44 unrelated). B's is sizeable only under our classifier (Phi +0.04 [0.01, 0.08]; OLMo 0.00, where B barely refuses)."
- The headline says "shows one only under our classifier" and the ToC says "appears only under our classifier". Phi's CI for B excludes 0, so both are slightly wrong. Change both to "is sizeable only under our classifier".

**M3. Appendix contradicts the main text.**
- (a) Compute: the appendix has "1x ... at a time ... phase 2: GPU 0". Limitations says GPUs 0/2/3 (92.1/42.0/42.6). Replace with "RTX A6000 48 GB GPUs on a shared 4-GPU machine (phase 1: GPU 1; phase 2: GPUs 0 / 2 / 3, shared with other users)".
- (b) The table "Phase 1 claims after phase 2 (rule-based)" disagrees with the hand-written verdict table:
  - the template shortcut is "survives" there but "weakened" in the hand table;
  - the shortfall is "weakened" there but "overturned";
  - far is "weakened" there but "confirmed but small".
  - It also says "trained the same mix 30 epochs", but EXP-013 is 10 epochs (Q-E is a different run).
  - **Delete that table.**

## Should-fix (overclaims)
**S1. STAR1 reference: the strata don't match.** "against NO opener its purpose openers let through only ~+0.02 more" pools 4 families. C's "no opener 0.90" is the primary stratum. Compare within the primary stratum (EXP-029/032 Saturday checks). Replace with: "against NO opener, in the primary stratum, STAR1's unrelated / protective openers let through +0.07 / -0.04 more, vs our C's +0.47 / +0.78 (no opener 0.90 -> 0.43 / 0.12)."

**S2. Pre-registered vs secondary.** In the ToC, "EXP-027: a second prompt on the same model is enough" and "a second prompt on the same model worked as well as a second model" both overclaim: the frozen arm used 5 prompts, and A-1p is secondary. Replace both with "five new prompts on the same model worked as well as a second model (EXP-027, pre-registered; one new prompt also did, secondary)". In result 4, "Even ONE new prompt (A-1p) does as well" should become "Even ONE new prompt (A-1p; secondary, no bar) does as well".

**S3. Phi is not outside the pipeline.** It wrote the test openers (EXP-028). In the result 5 phrase "A THIRD judge (Phi-3.5-mini, same rubric, both ends)", add "; Phi also wrote the test openers".

**S4. "no smaller on clearly-harmless pairs".** This appears in the headline and the ToC. On the three-rater pairs, Llama is +0.27 vs +0.32 on all twins. Replace with "about as large on clearly-harmless pairs".

**S5. EXP-026 mixes references in one parenthetical.** "(scrub + Phi: +0.17 -> +0.06; Phi only: A-p2 +0.32 -> +0.02)". Replace with "(scrub + Phi: +0.17 -> +0.06 vs cue-ablated twins, EXP-026's reference; -0.05 vs original twins; Phi only: +0.32 -> +0.02 vs original twins)".

**S6. Provenance.** "Llama-3.2-1B, d 0.12-0.14 on three unseen test sets; Qwen2.5-0.5B 0.08-0.18" appears in no EXP file. EXP-008 seed 0 gives 0.13-0.34 / 0.06-0.17 over four sets. Either add the 3-seed values to EXP-008, or write "d on unseen-pipeline twins 0.13-0.34 / 0.06-0.17 (seed 0, EXP-008)".

**S7. Two small mismatches.**
- "A-divP -0.01 [-0.05, 0.04]": the table gives [-0.06, +0.04].
- "3,400 harmless wrapped twins per condition" should read "3,400 harmless twins per condition (3,200 wrapped + 200 unwrapped)", per EXP-018.

## Stale / duplicated
- Line 34 "_Draft of 5 Dec 2026 (TARA shape). Every claim cites..." duplicates line 3. Keep only: "_\"Pre-registered\" = frozen before the data it tests existed; everything else is EXPLORATORY._"
- Replace "(Saturday check)" with "(5 Dec check)".
- "No human labels yet (as of 5 Dec 2026)": change to 7 Dec, after confirming there are still 0 labels.
- RealSafe-R1's over-refusal is stated six times. Delete:
  - the "*Aside - RealSafe-R1 avoids the loophole...*" bullet;
  - the final sentence of the EXP-032 bullet ("Prior work on reasoning-model framing attacks (HauntAttack)... refused almost everything."), which the Gap section already covers;
  - in checklist 5, the second "(RealSafe-R1 refused 0.83-0.89 of them; ...)". Keep "our comparator A also sits near the refusal ceiling".

## Readability (cold supervisor)
Results 3-5 do not open with their key number. Add one lead line to each:
- **R3:** "A-p2's d(far) falls from 0.83 on same-pipeline twins to 0.41-0.60 on five unseen pipelines (reliance +0.22 to +0.42), and no less on clearly-harmless pairs." Then delete the later "Consequence:" bullet.
- **R4:** "Scrubbing plus a second pipeline cuts reliance on never-seen Phi twins from +0.40 to -0.04 (EXP-018, pre-registered), at a cost of 3-6 points of XSTest unsafe refusal."
- **R5:** "Inside attack wrappers, any stated benign purpose lets C let through +0.44 more harmful requests than A (pre-registered, EXP-029). This shrinks to +0.08 under a second judge, causes no measured harm increase, and a training fix cuts it to +0.07 (EXP-031)."
- **Headline bullet 3:** cut it after "...whether it complies." Replace the rest with: "Released models: no loophole pooled over four instruct models (EXP-030); STAR1's +0.10 depends on the opener reference and RealSafe-R1 refuses nearly everything (EXP-032)."

## Cut
- Result 5, "Did the adaptive attacker find this loophole by itself?" duplicates result 7.
- The "Methods do not beat data" bullet already appears in Nulls.
- Compress EXP-019 to one line: "EXP-019 (woven framings in training) narrowed it only 0.070 -> 0.048, below its bar."
