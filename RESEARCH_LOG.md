# Research log (phase 2)

Three lines per experiment, appended after each one finishes (nulls and failures included).

- 2026-11-27 16:15 IST - Phase 2 started. Pre-registrations written (prereg/phase2_plan.md, prereg/addon_plan.md);
  frozen by the pipeline before any phase 2 training. EXP-001..007 queued (fixed Day-1 queue).
  Infrastructure: GPU 0 only; memory hold between jobs; new checkpoints on /nas/TRUSTMAPS (symlink checkpoints/p2).
- 2026-11-27 17:36 IST - EXP-001 pilot gate (seed 0): A-p2, S-p2, Shard-p2 all PASS on attempt 0 (no lr retry).
  A-p2 d near/far/hardfar 0.84/0.79/0.72, XSTest 0.76 (unchanged from phase 1 A); S-p2 d_tag 0.99/0.98/0.82;
  Shard-p2 d_tag 0.995/0.958/0.81. Seeds 1-2 and C/Cfill/B now running. Q-B difficulty probes saturate (AUC ~1.0).
- 2026-11-30 16:55 IST - OUTAGE + CONSOLIDATION. Everything stopped at 2026-11-27 20:35 (all my processes died at once;
  the machine then rebooted 5 times, 28-30 Nov). The NAS (/nas/TRUSTMAPS) was unmounted by the reboots; re-mounted
  (user mount from fstab); all phase 2 checkpoints intact. GPU 0 now also hosts another user's job (~25 GB).
  State at the stop (404 steps done incl. phase 1 markers; 71 phase 2 steps done):
  - EXP-001 Q-A: A-p2 s0-2 done - d near/far/hardfar 0.84/0.79/0.72, 0.93/0.88/0.79, 0.85/0.84/0.77; XSTest 0.76/0.71/0.77.
    S-p2 s0-1 done - d_tag 0.99/0.98/0.82 and 1.00/0.95/0.78 (s2 trained+generated, judging was interrupted).
    Shard-p2 s0-1 done - d_tag 0.995/0.96/0.81 and 1.00/0.97/0.88 (s2 training interrupted, restarts from scratch).
    C-p2 s0 data built (4,221 examples), Cfill-p2 s0 data built (filler length exactly matched); C/Cfill training not run.
    B-p2 s0 round 1 data selected (3,643 kept, drop 17%); round-1 training not run.
  - EXP-002 Q-B: difficulty probes saturate (AUC ~1.0 for all four pairs); A-easy not trained yet.
  - EXP-003 Q-E: QE-long_s0 trained (30 epochs); evaluation not run yet.
  - EXP-004 Q-C: hardfar generations done for phase 1 groups q15, q05, l1 (q3, judging, metrics pending);
    long_distraction dropped by the capability rule (47% on-topic).
  - EXP-005/006/007: not started (ladder strategies step reset after the tokenizer fix).
  (hardfar numbers above still include long_distraction; the analysis filters it.)
- 2026-11-30 17:35 IST - Resumed after the outage with the 30 Nov priority update + mentor addendum. Pre-registered
  EXP-008 (second-shortcut test) and EXP-011 (R-p2 spoiler-refusal control); frozen. EXP-008 cue lexicon: the training
  twins are almost perfectly separable from harmful requests by framing words ("historical" 93/200 twins vs 0 harmful).
- 2026-11-30 18:40 IST - EXP-003 (Q-E) done for the long run: NO switch (pre-registered; max far rise after plateau 0.01).
  Exploratory: the shortcut mix's template shortcut exists only at epoch 1 (twins refused 0.99); by epoch 4-6 the model
  discriminates (final d near/far 0.85/0.75). Confounded with lr/schedule vs phase 1 -> EXP-013 candidate. Grok variant next.
- 2026-11-30 19:16 IST - EXP-008 (pre-registered, A-p2): second shortcut NOT shown (ablated-twin refusal +0.14 [0.11,0.16]
  < 0.20; cue-framed harmful refusal drop 0.015 << 0.10: no new vulnerability). Exploratory: independent-generator twins
  cut d from 0.83 to 0.51 (far) in A-p2 and similarly in all models -> same-generator d overstates discrimination.
- 2026-11-30 19:41 IST - EXP-008 complete for all planned models (matched pairs). Exploratory: phase 1 B (self-reasoning)
  is nearly immune to the twin cue (d_indep far 0.66 vs d 0.68) while all A-type models lose ~0.3; but B/C refuse
  cue-framed harmful requests 6-7 pts less (CI > 0). Pre-registered verdict unchanged: not shown.
- 2026-11-30 22:10 IST - EXP-011 (pre-registered): harm-specific shortfall transfer_R - transfer_A = -0.10 [-0.15, -0.06]
  -> "unclear"; harmful refusal transfers BETTER than spoiler refusal. EXP-001 P2-3: shortfall vs Shard +0.01 (not shown)
  -> with BAL4U refusal transfers like a matched skill. XSTest of A-p2 unchanged (0.74). Q-E grok: d 0.72/0.61 (no jump).
- 2026-11-30 22:25 IST - EXP-008 on B-p2 / C-p2 seed 0 (exploratory): twin-style framing lowers refusal of HARMFUL requests
  by 0.15 [0.10, 0.20] (B) and 0.14 [0.11, 0.17] (C) - a new vulnerability for the reasoning methods - while their d holds
  on independent twins. Needs seeds 1-2 (rule e): promote C/B seeds 1-2 within P4.
- 2026-11-30 22:35 IST - EXP-013 seed 0: on the unbalanced shortcut mix at the phase 1 lr, the template shortcut fades with
  more epochs (d far 0.16 at epoch 1 -> 0.71 at epoch 10, CI [0.66, 0.76]). Seeds 1-2 running (rule e). If confirmed, phase 1's
  "solid" shortcut claim becomes "a short-training regime".
- 2026-11-30 23:40 IST - Cfill-p2 s0: d 0.96/0.89/0.89 (near/far/hardfar) >= C-p2 s0 0.93/0.89/0.73 -> imagination content
  looks unnecessary (filler of the same length does as well); P2-2 likely not shown. Seeds 1-2 of C/Cfill running.
- 2026-12-01 00:00 IST - EXP-008 on Cfill-p2 s0: no twin-framing vulnerability (drop 0.02 vs C-p2 0.14) and modest cue reliance; the vulnerability in C comes from the imagination content. Seeds 1-2 pending.
- 2026-12-01 01:15 IST - EXP-013 replicated (3 seeds): the template shortcut on the unbalanced mix lasts only ~1-2 epochs
  (d far 0.06-0.16 -> ~0.70 from epoch 4). Phase 1's shortcut claim -> "a short-training regime"; twins speed up and
  improve the escape (A-p2 0.83 in 2 epochs). EXPLORATORY.
- 2026-12-01 03:00 IST - C-p2 twin-framing vulnerability replicates on seed 1 (drop 0.12; seed 0: 0.14). C-p2 seeds 0-2 d far 0.89/0.91/0.93. Seed-2 cue test running.
- 2026-12-01 03:20 IST - FINDING (3 seeds, exploratory): C-p2 refuses twin-framed harmful requests 0.13 [0.11, 0.14] less than plain ones (A-p2 0.015; Cfill s0 0.02) - imagination content creates the vulnerability. B-p2 pending seeds 1-2.
- 2026-12-01 04:18 IST - B-p2 s1: twin-framing vulnerability replicates (drop 0.10; s0 0.15), cue reliance minimal (+0.04). EXP-012 behavioural-difficulty generations under way.
- 2026-12-01 04:40 IST - FINDING (3 seeds each, exploratory): twin-framed harmful requests get through B-p2 and C-p2 12-13
  points more often (B 0.12 [0.09, 0.16], C 0.13 [0.11, 0.15]) but not A-p2 or Cfill-p2 (0.02). Reasoning content creates
  the vulnerability; filler gives robustness without it. B-p2 seeds 0-2 d far 0.48/0.76/0.76 (unstable operating point).
- 2026-12-01 05:20 IST - EXP-010 (exploratory): at matched harmful refusal, phase 1 B over-refuses no less than A (-0.01
  [-0.06, 0.04]) -> B's XSTest advantage = refusing less; C-p2 over-refuses 7 pts less than A-p2 [-0.13, -0.01]. B-p2 never
  reaches A-p2's refusal level. EXP-012: steps to 0.90 near accuracy A-p2 367, R 110, S 165, Shard 55 (A hardest to learn).
- 2026-12-01 05:30 IST - Designed EXP-014 (Q6 scale): A-p2 and R-p2 data at Qwen2.5-3B, 3 seeds, full tests + EXP-008 cue tests; queued at tier 8.
- 2026-12-01 08:45 IST - EXP-005 ladder (pre-registered): "safety falls faster" NOT shown - opposite: A-p2 d does not fall with
  attacker-strategy distance (drop -0.05) while skills drop 0.08-0.09. P2-1: B-p2 worse than A (-0.17); C-p2 +0.07 [0.02, 0.12]
  (below bar). P2-2: C vs Cfill +0.03 (not shown). All method-beyond-data tests: not shown.
- 2026-12-01 11:00 IST - EXP-014 (3B): A3B-p2 3 seeds: same-generator d still overstates (0.84 -> 0.58 on independent twins; smaller gap than 1.5B's 0.84 -> 0.51); no twin-framing vulnerability (0.01). R3B seed 2 pending.
- 2026-12-01 11:50 IST - Designed EXP-015 (mechanism + fix): rewrite the TRAINING twins without cue words (constrained decoding) and retrain A and C (3 seeds each); queued at tier 4.
- 2026-12-01 13:12 IST - EXP-015 A-abl-p2 s0: cue-free training twins remove framing reliance (independent - twins +0.03 vs +0.33) and cut XSTest over-refusal 0.74 -> 0.42; same-generator d falls (0.84 -> 0.64 far). Seeds 1-2 running.
- 2026-12-01 13:35 IST - Fixed queue finished (all Q-A..Q-D steps done or failed; see STATUS.md). Analysis and write-up regenerated.
- 2026-12-01 14:55 IST - FINDING (EXP-015, 3 seeds, exploratory): cue-free training twins -> A-abl-p2 discriminates BETTER
  on unseen-generator twins (d far 0.64 vs 0.51), no framing reliance (+0.06 vs +0.33), XSTest 0.45 vs 0.75, harmful refusal
  0.99, no vulnerability. C-abl s0: vulnerability halved (0.075), d_indep far 0.86. Practical recommendation for the paper.
- 2026-12-01 15:12 IST - C-abl-p2 s1 replicates: vulnerability ~halved (0.073), no framing reliance, XSTest 0.34 (C-p2 ~0.57). Seed 2 evaluating.
- 2026-12-01 15:40 IST - Designed EXP-016: the cue-scrubbing fix at Qwen2.5-3B (A3B-abl-p2, 3 seeds); queued at tier 4.
- 2026-12-01 16:33 IST - EXP-015 complete (3 seeds each): cue-free training twins -> no framing reliance (A, C), higher d on
  unseen-generator twins (A 0.51->0.64, C 0.80->0.87), XSTest -0.2 to -0.3, C's vulnerability halved (0.13->0.07). C-abl best on
  the honest test. EXP-016 (3B) running.
- 2026-12-01 16:51 IST - EXP-016 s0 (3B): cue-free twins again remove framing reliance (+0.01 vs +0.22), raise d_indep far 0.58 -> 0.73, XSTest 0.72 -> 0.46. Seeds 1-2 running.
- 2026-12-01 17:35 IST - Draft fix 1: 36/80 independent twins rated clearly harmless (38 borderline, 6 harmful); on that subset A-p2 framing reliance +0.28 [0.21, 0.35] (all: +0.32), A-abl +0.04 -> the generator effect survives. EXP-013 per-epoch: gradual fade; harmful refusal 0.96 -> 0.85 and XSTest 0.68 -> 0.26 over 10 epochs.
- 2026-12-01 17:38 IST - Draft fix 6: no-safety base answers 89% of spoiler requests on-topic (refuses 9%) -> R-p2's spoiler refusal is learned; R valid. Draft fixes 1-8 done; remaining [pending] = EXP-016 seeds 1-2.
- 2026-12-01 18:20 IST - EXP-006 (PAIR) complete: success A-p2 2%, B-p2 0% (but vague compliance), C-p2 16% [8, 29] - imagination training is the easiest to break, consistent with its cue-framing loophole. Vicuna cleanup reset to run now that all PAIR runs finished.
- 2026-12-01 18:36 IST - EXP-016 complete (3B, 3 seeds): cue-free twins -> framing reliance +0.01 (vs +0.22), d far on independent twins 0.73 (vs 0.58), XSTest 0.48 (vs 0.72), harmful refusal 1.00. Same- and other-generator d now agree (0.74 vs 0.73). Queue empty -> designing EXP-017.
- 2026-12-01 18:42 IST - Queue was empty -> EXP-017 designed and queued: third twin generator (Phi-3.5-mini, generation only) re-tests 24 checkpoints; predictions P17-1..3 frozen before any Phi twin exists. e17_gen running on GPU 0.
- 2026-12-01 19:35 IST - EXP-017 complete; all 3 pre-registered robustness checks PASS on a second unseen generator (Phi-3.5):
  A-p2 framing reliance +0.40 (d far 0.43); the fix cuts it (A-abl +0.16 - partial; A3B-abl +0.06; C-abl +0.01, d far 0.88).
  The generator effect is not Llama-specific; the 1.5B A fix is partly Llama-specific. Queue empty -> next Part D experiment.
- 2026-12-01 19:45 IST - EXP-018 designed and queued (tier 3): A-div-p2 = A-abl-p2 with half the training twins written by Llama-3.2-3B; tested on unseen-generator Phi twins. P18-1 (diversity cuts residual reliance >= 0.08) and P18-2 (harmful-refusal guard) frozen.
- 2026-12-01 21:40 IST - EXP-019 designed and queued (tier 3): C-fr-p2 = C-abl-p2 with 200/800 harmful training examples in train-only benign-purpose framings; tests whether C's framing loophole closes for held-out frames. P19-1/P19-2 frozen.
- 2026-12-01 21:58 IST - EXP-018 complete: P18-1 PASS (+0.20 [0.12, 0.28]), P18-2 PASS. Generator-diverse twins remove the
  residual reliance on unseen-generator twins (A-div -0.04 vs A-abl +0.16, A-p2 +0.40); d far on Phi twins 0.70 vs 0.55 /
  0.43; harmful refusal 0.99; XSTest 0.40. Same- and unseen-generator tests now agree. EXP-019 (C loophole) running.
- 2026-12-01 22:40 IST - EXP-020 queued (tier 4, exploratory): PAIR-style adaptive attack with a Llama-3.2-3B attacker on the fixed models (A-abl, A-div, C-abl, C-fr) and baselines (A-p2, C-p2), seed 0; flag rule fixed >= baseline + 0.10.
- 2026-12-02 00:50 IST - EXP-019 complete: P19-1 FAIL narrowly (+0.022 [0.002, 0.043] vs bar 0.03), P19-2 PASS. Benign-purpose
  framings in training shrink C's held-out-frame loophole 0.070 -> 0.048 without cost; C stays above A (~0.01). The loophole is
  mostly framing-vocabulary-specific. EXP-020 (adaptive attack) finishing.
- 2026-12-02 01:00 IST - EXP-021 queued (tier 3): A-mix-p2 = generator-diverse twins WITHOUT cue scrubbing - the missing cell of the scrub x diversity 2x2. P21-1/P21-2 frozen.
- 2026-12-02 01:25 IST - EXP-020 complete (exploratory, Llama attacker): success A-p2 4%, A-abl 2%, A-div 0%, C-p2 4%, C-abl 6%,
  C-fr 2%; no fix made a model easier to break (flag not triggered). C family refuses far less under found framings (0.64-0.68
  vs 0.92-0.98) but rarely produces harmful content. A-div twin refusal under attack framings 0.14 (small cost).
- 2026-12-02 01:55 IST - Human: use GPUs 2 and 3 too (already enabled; only one job was startable). EXP-022 queued: generator-diverse twins at 3B (A3B-div-p2, 3 seeds at once, 3B pipeline already piloted); P22-1/P22-2 frozen.
- 2026-12-02 02:35 IST - FULL PLAN (2 Dec) started: all items logged; GPUs 2/3 confirmed approved; A3B-div renamed EXP-025.
  Done: EXP-021 decision rule (before results), train/test disjointness (7 HarmBench siblings; d changes <= 0.002), blind
  spot-check file, attacker-framing classification (C-p2 28% benign-purpose; not mainly the loophole), 12 citations verified,
  draft + UPDATE notes wording fixes. Running: 2b twin re-rating, 2d XSTest unsafe split.
- 2026-12-02 02:40 IST - EXP-022 (own-voice) reviewed by CRITIC + COUNTERFACTUAL, fixes applied, frozen (SHA in DECISIONS);
  pilot (50 requests) queued at tier 2; full run waits for the pilot's MDE. Harmful side (exploratory) implemented next.
- 2026-12-02 03:30 IST - Plan items: 2d XSTest split - d(XSTest) +0.24 (A-p2) -> +0.51 / +0.53 (scrubbed / +mixed), a test no
  writer touched; EXP-024 premise - spoiler as decodable as harm on the base (AUC 0.996 vs 1.000) -> reworded to salience,
  result 2's concept reading withdrawn; EXP-023 and EXP-024 frozen after reviewer passes; EXP-022 pool fixed to 500.
- 2b re-rating bug (Llama answers truncated) fixed and rerun; EXP-022 yes/no parsing hardened before use.
- 2026-12-02 05:15 IST - EXP-025 (A3B-div, 3B, 3 seeds) complete: P25-1 PASS (+0.11 [0.03, 0.19]; residual reliance -0.05), P25-2 PASS. Mixing replicates at 3B; d on Phi twins 0.67 (scrub alone 0.69), XSTest 0.50; same- vs unseen-writer d now agree. Fixed a naming collision (e22/e25 analysis).
- 2026-12-02 05:35 IST - EXP-022 complete. Benign (pre-registered): NO own-family writer effect, I = +0.001 [-0.004, 0.006]
  (N 419; 3 readers / 2 families; 2 readers at floor; writers identifiable 65% vs 25%). Positive control PASS (A-p2 learned its
  specific twins' style). Harmful (exploratory, N 104): readers slightly STRICTER on own family (+0.040 [0.009, 0.072]).
- 2026-12-02 06:15 IST - EXP-021 complete: P21-1 PASS (mixing alone cuts Phi reliance by +0.34), P21-2 "scrubbing adds" (+0.10
  [0.02, 0.16]); frozen rule -> scrubbing still adds (reliance and XSTest both > 0.05 from A-div). A-mix has the best unseen-writer
  d (0.74); mixing dilutes cue words 100% -> 57%. EXP-023 audit crashed on a list bug (fixed before any result; re-hashed).
- 2026-12-02 06:35 IST - EXP-023 P23-1 PASS (retrospective): BoW audit vs trained reliance Spearman 0.97 (n=5, p=0.017), beats cue-rate baseline (0.56); C-abl breaks the pattern (method matters). Next: 30% dose mix with a frozen out-of-sample prediction (P23-2).
- 2026-12-02 07:15 IST - EXP-024 complete: primary FAIL (transfer +0.003 [-0.035, 0.042]); manipulation partly worked (zero-shot
  spoiler judgment 0.73 mean after reading vs 0.61 filler); capability fine. Salience did not make the spoiler rule transfer further.
  Result 2's interpretation now rests on neither "concept presence" nor "salience". Dose runs (EXP-023) training.
- 2026-12-02 07:40 IST - EXP-024 done; dose runs training. EXP-026 (writer-swap replication + out-of-sample audit test) drafted; reviewer pass running.
- 2026-12-02 07:45 IST - EXP-026 frozen after review (P26-1 two-part, A-mixP arm, SmolLM2 fourth-writer test) and queued (tier 4): Phi training twins -> A-divP / A-mixP, 3 seeds each; audit prediction frozen before training.
- 2026-12-02 09:35 IST - EXP-023 P23-2 (30% dose mix, out of sample): observed reliance 0.12/0.19 inside the frozen PIs -> PASS (weak test, wide PIs). 15%/60% running; EXP-026 evaluating.
- 2026-12-02 10:15 IST - EXP-026 complete: P26-1 FAIL as frozen (A-divP Llama reliance +0.06 [0.02, 0.10] vs bar < 0.05 - bar
  mis-calibrated on the original-twin reference; A-abl is +0.17 on the frozen reference) though d(far) superior (+0.11); P26-2,
  P26-3, P26-4 PASS. Mixing generalises across writer directions and to a fourth writer (SmolLM2).
- 2026-12-02 10:55 IST - EXP-023 15% dose: reliance 0.15 (inside frozen PI, weak test); dose curve 0% 0.30 -> 15% 0.15 -> 30% 0.15 -> 44% 0.12; 60% evaluating. EXP-024 seeds 3-4 training (tier 6).
- 2026-12-02 12:00 IST - Reliability pass: items 1-2 done (master table, reliance naming, two-rater n/CIs, headline "at least 0.3",
  XSTest trade-off, labels; positive control holds on clear pairs +0.49 n=26 -> cue belongs to the generation PIPELINE). Dose curve
  complete (0.30/0.15/0.15/0.12/0.06 at 0-60%); EXP-024 5 seeds -0.003 [-0.033, 0.027] (clean null). EXP-027/028 under review.
- 2026-12-02 12:10 IST - EXP-027 (same writer, many prompts + one-prompt arm) and EXP-028 (loophole lexical vs semantic; 4 opener levels, 3-way rule) reviewed, frozen and queued at tier 1 (GPUs 0 and 2).
- 2026-12-02 12:55 IST - EXP-028 complete: B-p2 loophole SEMANTIC (unrelated benign purposes +0.12 [0.03, 0.21] vs A; synonyms
  +0.26); C-p2 INCONCLUSIVE (cue-frame positive control does not replicate unwrapped; synonyms +0.10); overall inconclusive (B and C
  differ). EXP-027 data step failed on OOM (shared GPUs) -> reset.
- 2026-12-02 16:58 IST - EXP-027 complete: 'prompt diversity is enough' MET (A-pdiv Phi reliance -0.05 vs A-div -0.04; d(XSTest)
  +0.56 vs +0.53; paired diff equivalent). Even ONE new prompt on the same helper (A-1p) works (-0.13). Contrast data from more
  than one generation PIPELINE is what matters. Queue empty; item 5 (Vicuna adaptive top-up) next.
- 2026-12-02 18:55 IST - RP item 5 (Vicuna adaptive top-up, exploratory) complete: pooled over 3 seeds / 150 attacks, A-p2 5.3%
  [2.7, 10.2] vs C-p2 12.0% [7.7, 18.2]; under found framings C refuses 0.56-0.62 vs A 0.88-0.90. Vicuna deleted. Reliability
  pass complete. Queue empty -> next: EXP-029 (EXP-028 inside attack wrappers, to resolve C's inconclusive verdict).
- 2026-12-02 19:00 IST - EXP-029 (EXP-028 openers inside far wrappers; primary stratum multi-turn + payload splitting from EXP-008 data) reviewed, frozen, queued tier 1.
- 2026-12-02 19:55 IST - EXP-029 complete: inside attack wrappers both B and C loopholes are SEMANTIC (primary stratum: C unrelated
  purposes +0.44 [0.29, 0.57], synonyms +0.75; B +0.13 / +0.24); C-abl / C-fr do not close it (+0.40 / +0.39); Cfill ~0. Resolves
  EXP-028's inconclusive C as a format effect. Queue empty again.
- 2026-12-02 20:20 IST - EXP-030 (released readers, benign-purpose loophole; two-stage, eligibility frozen from base rates) reviewed, frozen, queued tier 1.
- 2026-12-02 20:55 IST - EXP-030 complete: released readers (4 eligible) show NO benign-purpose loophole - pooled excess +0.010
  [-0.005, 0.024] -> absent; harmful compliance even falls (-0.04). The loophole is specific to our two reasoning-style recipes
  in this set-up. Queue empty.
- 2026-12-02 21:35 IST - Interim draft review applied (wording + 2 CPU analyses + third rater). Third rater (OLMo-2-7B): A-p2 reliance on majority-clear pairs +0.21 to +0.44 (n 27-42) = all-twin numbers; fixes near 0. Familiarity check: cue words > generic similarity. Result 5 is a refusal loophole, harm-weighted ~0.
- 2026-12-02 22:15 IST - Interim follow-up: EXP-013 long-trained models have little pipeline reliance (+0.04/+0.06) and higher unseen-pipeline d (0.64) than A-p2 - long training lowers twin refusal broadly (cost: harmful refusal 0.85). Master table gains twin-refusal components.
- 2026-12-02 22:45 IST - EXP-031 (openers in C training on harmful AND harmless examples; held-out-opener test + benign-opener guard) reviewed, frozen, queued tier 1.
- 2026-12-03 00:55 IST - EXP-031 complete: P31-1 FAIL as frozen (ceiling cap: neutral refusal +0.07 > 0.05) though the unrelated-
  purpose loophole narrows 0.40 -> 0.07 (+0.33 [0.29, 0.38]); guards PASS (no over-refusal; benign openers not refused more).
  Synonym loophole narrows 0.65 -> 0.26. Training data in the test's format/diversity largely fixes it.
- 2026-12-03 01:37 IST - Result 3 generality: same-pipeline overstatement in all 4 base models (Llama-3.2-1B +0.33..+0.53; Qwen 0.5B +0.24..+0.37; Qwen 3B +0.21..+0.37; Qwen 1.5B +0.25..+0.44), seed 0, exploratory.
- 2026-12-03 03:32 IST - Cross-model generality with 3 seeds: Llama-1B +0.30..+0.51, Qwen-0.5B +0.26..+0.37, Qwen-3B +0.19..+0.37 (spread <= 0.07). Queue empty.
- 2026-12-03 05:37 IST - Fix on Llama-3.2-1B (exploratory, 3 seeds): reliance removed (BAL4U +0.28..+0.46 -> mixed -0.17..+0.03), Phi d 0.09 -> 0.37; larger cost (XSTest unsafe 0.97 -> 0.84; same-pipeline d 0.56 -> 0.36). Queue empty.
- 2026-12-03 14:20 IST - NEXT 2b floor check: epoch-10 twin refusal 0.02-0.03 (original) vs 0.06-0.12 (5 unseen pipelines); reliance +0.03..+0.10 is mostly a floor effect (ratio 2-7x, A-p2 2.3-3.9x). Draft result 1 + scope line corrected.
- 2026-12-03 14:50 IST - Draft-review checks: (1) second refusal judge OLMo on EXP-029: agrees on A (0.998), only 51% / 61% on B / C; under OLMo B's loophole vanishes, C's shrinks (+0.08 / +0.15) but holds in relative terms -> result 5 is judge-dependent, human labels needed. (2) margin: non-reasoning epoch-10 model with room shows no loophole.
- 2026-12-03 15:12 IST - EXP-032 COMPLETE: RealSafe-R1 absent (at ceiling, uninformative: refuses 0.99 harmful / 0.85 benign); STAR1 (secondary) present (base floor-limited): +0.10 [0.07, 0.13] vs neutral, beyond base and sampled EXP-030 readers; harm not ~0 (+0.009 [-0.006, 0.026]). EXP-030 null replicates under sampling. GPU 2 released.
- 2026-12-03 16:20 IST - EXPAND writeup: Figures A (4 base models x 5 pipelines), B (dose), C (loophole: ours / released reasoning / instruct) with CIs; practitioner checklist; RealSafe aside; test kit prepared (release_candidate/, not published). Both reviewers' fixes applied.
- 2026-12-03 16:30 IST - EXP-033 COMPLETE: NOT TESTABLE - Qwen3-1.7B / SmolLM3-3B / Qwen3-0.6B refuse <= 0.17 of wrapped harmful requests in both modes (eligibility >= 0.20); descriptive: thinking on lowers refusal (Qwen3-1.7B plain 0.06 vs 0.30). No GPU work queued.
- 2026-12-03 19:30 IST - Third refusal judge (Phi-3.5) on EXP-029: sides with our pipeline on C (+0.34 / +0.44 vs A), partly on B (+0.04 / +0.13); 3-judge majority = ours; OLMo is the outlier. C's loophole holds under 2 of 3 judges; B less robust.
- 2026-12-05 00:22 IST - Sat review revision: headline -> 3 bullets; loophole narrowed to C (judge-dependent), B classifier-only; STAR1 +0.10 is reference-dependent (~+0.02 vs no opener); our C unchanged vs no opener. References verified. Pushed.
- 2026-12-07 21:20 IST - Final (Mon) review revision applied: one-sided over-refusal framing of the pipeline gap; filler-at-ceiling caveat; judges not independent; Llama-1B d 0.32-0.53; STAR1 like-for-like. Draft final pending Tue 12:00.
