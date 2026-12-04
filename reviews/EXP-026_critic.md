# EXP-026 - Critic (2 Dec 2026)

**Biggest flaw: P26-1 cannot fail meaningfully.** Branch 1 needs a reliance drop >= 0.05 with the CI excluding 0. Comparable
3-seed differences have CI half-widths of 0.06-0.08 (EXP-018, -021, -025), so excluding 0 needs a drop of ~0.07 (A-divP
<= -0.02). The largest realistic drop (A-abl +0.05 to an A-div-like -0.04) is 0.09: power ~0.3-0.5 even if mixing works.
Branch 2 passes on absence of evidence: an A-divP identical to A-abl often has a CI touching 0, and "d >= 0.64" has no CI,
so it passes ~50% on noise. Wider CIs pass more easily. P26-3 shares the defect: the frozen P23-2 intervals are
[-0.17, 0.28] and [-0.18, 0.52], and the audit is saturated (every mixed-writer mix scores ~0.00), so almost anything passes.

**Confounds**
1. Selection rule: EXP-018 kept the shortest-lexicon candidate (a partial scrub); the draft draws at random.
2. Dose: Phi passed 75/100 test requests vs Llama 80, so the second-writer share may fall below 44%.
3. Reference shift: reliance is a difference. In EXP-018/025 mixing lowered it partly by raising refusal of the reference
   twins (d original 0.70 -> 0.66; 3B 0.74 -> 0.61 while d on the unseen writer stayed 0.69 -> 0.67).
4. Ceiling and asymmetry: A-abl was piloted on Llama twins and is already near-invariant to them (EXP-017). The swap tests
   mixing where scrubbing already did the work.
5. Undefined reference: original twins (EXP-017) or in-writer cue-ablated test twins (EXP-023 primary)?

**Overclaim:** "the fix replicates with roles swapped" is not licensed by a non-difference near the ceiling.

**Ranked fixes (each < 1 day, one 48 GB GPU)**
1. Change P26-1 to two required parts: (a) A-divP's reliance on Llama twins (vs cue-ablated test twins, far) has a 95% CI
   upper bound < +0.05 (an A-abl-like model fails, a working fix passes); (b) d(far) on Llama twins, A-divP minus A-abl,
   95% CI lower bound > -0.05. Claim superiority only if (b)'s CI lies above 0; state the MDE (~0.10) in advance.
2. Change the design to add A-mixP-p2 (original helper twins + Phi twins; 3 seeds, ~4 GPU-h) with P26-1c: A-p2 minus
   A-mixP reliance on Llama twins >= 0.10, CI excluding 0 (room +0.32; A-mix gave 0.34 on Phi).
3. Change "one passing candidate drawn at random" to "shortest-lexicon candidate kept, ties broken with seed 26".
4. Change "requests without a passing Phi twin keep the cue-free twin" to "draw up to 16 Phi samples for those; report the
   Phi copy count; label the run dose-confounded if < 1,300 of 3,200 (EXP-018: 1,416)".
5. Change P26-3's pass rule from "inside the 95% PI" to "|observed - predicted| <= 0.10 in both halves AND smaller error
   than a constant predictor (mean of the 5 main mixes)"; label it uninformative if the PI half-width > 0.15.
6. Change the reporting to give, per arm, refusal on Llama twins and on the reference twins separately.
7. Change the bootstrap to paired seeds (A-divP seed k with A-abl seed k).
