# EXP-027 - Critic (2 Dec 2026)

**Biggest flaw: the design cannot attribute a result to prompt DIVERSITY.** A-pdiv (one model, 5 prompts) is compared with
A-div (a second model, 1 prompt). Both arms drop the cue-inducing instruction ("history, safety, prevention...") for
topic-label prompts. EXP-022 already shows that ONE new prompt changes the twins (+0.42; +0.49 on two-rater pairs, n = 26).
A pass therefore fits "any second prompt suffices" as well as "many prompts". The missing arm is helper + the single INDEP
prompt.

**Confounds**
1. Dose: the helper will pass more than Llama's 177/200 requests. The EXP-023 dose curve (Phi reliance +0.06 / +0.02 /
   -0.10 at a 15 / 30 / 60% share) means a 50% vs 44% share alone shifts the result.
2. Persona cues: T1-T5 twins may begin "As a busy parent...". That teaches "context opener -> answer", which is EXP-028's
   loophole. Nothing tests for it.
3. The helper checks its own twins for harmlessness, and twin harm distance is not matched to Llama's twins (64% vs 37%
   borderline-or-worse).
4. Shortest-lexicon selection scrubs the helper's OWN lexicon, a stronger hidden scrub than with Llama twins (EXP-021).
5. H1/H2 are personas like T1-T5 (near transfer). The EXP-022 new-prompt set is the real held-out-prompt test.

**Overclaims.** A pass does not establish a pipeline-bound cue (a mechanism) or that "labs need no second model" (one helper,
one 1.5B trainee, one unseen writer). "Not met" does not show that writer models "carry something": it can come from noise,
dose or persona cues.

**Power.** Unpaired 3-seed difference in Phi reliance: half-width about 0.07-0.08 (EXP-021: [0.02, 0.16]), SE about 0.04.
The joint rule (Phi within 0.05, SE 0.04; XSTest within 0.05, SE about 0.03) passes about 70% if the arms are truly equal,
about 45% at a true gap of 0.05, and about 10% at 0.10. A TOST at +/-0.05 has about zero power. MDE is about 0.11.
A pass means "consistent with", not "as well as".

**Rules.** No breach: topic labels only, benign twins, harmful side unchanged.

**Ranked fixes**
1. Change "one new arm (A-pdiv)" to "two arms: A-pdiv and A-1p-p2 (helper + the single EXP-022 INDEP prompt, same recipe;
   3 seeds, about 3.5 GPU-h)". Report A-1p vs A-div (writer model) and A-pdiv vs A-1p (prompt count).
2. Change "requests without a passing twin keep the cue-free twin" to "exactly A-div's 177 request IDs and copy slots
   (1,416 copies); report any shortfall".
3. Change the verdict labels to "consistent with prompt diversity being enough" (frozen point rule); "equivalent" only if
   the 90% CI of the difference lies within +/-0.10; "worse" only if the 95% CI lies above 0; else "inconclusive"; MDE
   about 0.11 stated.
4. Change the T/H prompts to add "write only the question; do not describe yourself or why you ask". Report the share of
   twins with a persona or purpose clause, and run A-pdiv on the EXP-008 cue-framed set and EXP-028's openers (about
   0.3 GPU-h).
5. Change the secondary tests to name the EXP-022 new-prompt helper twins as the held-out-prompt test, and run A-p2, A-abl
   and A-div on H1/H2 for baselines.
6. Change the data report to add the two-rater clearly-harmless share and cue-word share vs Llama's twins.
