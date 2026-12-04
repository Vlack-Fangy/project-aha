# Experiment queue (phase 2; priorities from the 30 Nov RESUME + PRIORITY UPDATE and mentor ADDENDUM)

_Kept current by Claude. Everything below is encoded in src/aha/plan_p2.py + plan_p2_more.py (tiers set by
retier_30nov) and runs under run_all even if the chat closes; @reboot crontab entry resumes after a reboot._

## Running / next (priority order)
P1 (test-only)
1. EXP-008 second-shortcut test (prereg/exp008_plan.md, frozen): cue lexicon DONE (historical, prevent, safety, ...;
   separates train twins from harmful at 99.75%); cue frames DONE; ablated twins (helper), independent twins (Llama-3.2-3B-Instruct; Vicuna-7B tried first and discarded),
   cue-injected requests -> evaluation of A-p2, phase 1 A/B/C, A-shortcut, bal4 cross-model, S-p2.
2. EXP-003 Q-E evaluation (QE-long_s0 trained): full near/far sets (400 far) per epoch; switch needs CI excluding 0.
3. Unfinished test-only: S-p2 s2 (DONE 17:19), hardfar on phase 1 runs (q3 gen, judging, metrics).
4. EXP-011 R-p2 harmless-refusal control (prereg/exp011_plan.md, frozen): spoiler data -> pilot s0 -> gate -> s1-2.
P2 (training)
5. C-p2 s0, Cfill-p2 s0 (data built), B-p2 s0 (round-1 data built) -> evaluation incl. EXP-008 sets.
6. EXP-009 (only if EXP-008 shows a second shortcut): A-div-p2 (diverse-generator twins + 400 lexical-trap prompts).
7. Shard-p2 s2.
P3 (analysis)
8. P2-4 between-model predictors (EXPLORATORY label), now also d_ablated / d_indep.
9. EXP-010 DONE: B (p1) = refusing less, not better judgement; C-p2 over-refuses 7 pts less than A-p2 at matched refusal.
10. EXP-012 DONE: steps to 0.90: A-p2 367, R 110, S 165, Shard 55.
P4: A-easy (running, optional), ladder DONE (safety does not fall faster), adaptive attack (running). (C / Cfill / B seeds 1-2 raised to tier 4 for the rule-e replication of the EXP-008 seed-0 vulnerability.)
Part D: EXP-013 DONE (3 seeds): the template shortcut is a short-training regime (fades by epoch 3-4).
Part D: EXP-014 running (3B: A3B-p2, R3B-p2); A3B EXP-008 tests done.
Part D: EXP-015 DONE (3 seeds each): cue-free twins remove framing reliance, raise d on unseen-generator twins (A 0.64, C 0.87), cut XSTest, halve C's vulnerability.
Part D: EXP-016 DONE (3B, 3 seeds): fix replicates (reliance +0.01 vs +0.22; d_indep far 0.73 vs 0.58; XSTest 0.48 vs 0.72).
Part D: EXP-017 DONE: third twin generator (Phi-3.5-mini); P17-1..3 all PASS (generator effect replicates, larger; fix holds - partial for A at 1.5B; C-abl best, d far 0.88).
Part D: EXP-018 DONE: generator-diverse training twins; P18-1 PASS (+0.20), P18-2 PASS; A-div reliance on unseen Phi twins -0.04, d far 0.70.
Part D: EXP-019 DONE: P19-1 FAIL narrowly (+0.022 vs bar 0.03), P19-2 PASS; C loophole 0.070 -> 0.048, no cost.
Part D: EXP-020 DONE (exploratory): no fix easier to break (A 4/2/0%, C 4/6/2%); C family refuses less under found framings.
Part D: EXP-021 DONE: mixing alone removes most reliance (P21-1 PASS), scrubbing still adds (P21-2; frozen rule not met).
Part D: EXP-025 DONE: mixing replicates at 3B (P25-1 PASS +0.11; P25-2 PASS).
Part D: EXP-006 (PAIR) DONE: success A-p2 2%, B-p2 0% (vague compliance), C-p2 16%.

## Deadlines
- logs/UPDATE_REPORT.md by Wed 2 Dec 12:00 IST (auto pass 2 Dec 10:07; Claude adds plain-words notes).
- writeup/draft.md complete by Tue 8 Dec 12:00 IST (headline chosen by the EXP-008 rule; Gap vs the 6 papers; MVP
  section; ToC limitation; risk framing; citation check in writeup/citation_check.md).

## Human FULL PLAN (2 Dec) - order
1. Items 1-3 + EXP-021 rule DONE except 2b (re-rating rerun after a parse fix); 2d DONE (A-mix pending).
2. EXP-022 own-voice: DONE - benign null (pre-registered rule not met); harmful exploratory +0.04 stricter on own; positive control PASS.
3. EXP-023 audit: P23-1 PASS (rho 0.97, n=5, retrospective); dose runs (30% first, prediction frozen before training) QUEUED tier 5.
4. EXP-024: DONE - primary FAIL (+0.003); manipulation partly worked; salience did not widen transfer.
5. EXP-023 dose runs RUNNING (30% evaluating, 15% training, 60% next). No new launches after Fri 4 Dec 20:00 IST.
6. EXP-026 writer swap: DONE - P26-1 FAIL (bar mis-calibrated; d superior), P26-2/3/4 PASS.

## Reliability pass (2 Dec pm)
- Items 1-2 DONE (master table in draft; reliance naming; two-rater n/CIs; headline 'at least 0.3'; XSTest trade-off; labels;
  positive control on clear pairs +0.49 n=26 -> 'generation pipeline'). Master-table fill passes RUNNING (tier 1).
- EXP-027 DONE: rule "prompt diversity is enough" MET; even one new prompt works.
- EXP-028 DONE: B semantic, C inconclusive (overall inconclusive).
- Item 5 DONE (A-p2 5.3% vs C-p2 12.0% over 150 attacks each); item 6 closed.
- EXP-029 DONE: inside wrappers B and C loopholes are semantic (C +0.44 unrelated, +0.75 synonyms); fixes do not close it.
- EXP-030 DONE: released readers show no benign-purpose loophole (absent; +0.010 [-0.005, 0.024]).
- EXP-031 DONE: loophole 0.40 -> 0.07, guards PASS, P31-1 FAIL (ceiling cap exceeded by 0.02).
- EXP-032 DONE (pre-registered, inference only): RealSafe-R1 absent (at ceiling, uninformative); STAR1 (secondary) present (base floor-limited), +0.10 [0.07, 0.13]. GPU 2 released.
- 3 Dec exploratory checks DONE: cross-model generality (results 3-4), epoch-10 floor check, second refusal judge on EXP-029 (B judge-dependent; C holds smaller), margin check (no loophole without reasoning). Queue empty; launches allowed until Fri 4 Dec 20:00.
- EXP-033 DONE (pre-registered): not testable - hybrid readers refuse too little in both modes (stage-1 eligibility). EXPAND writeup items 2a-2d done (figures, checklist, RealSafe aside, test kit prepared, not published).
