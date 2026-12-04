# EXP-026 - Counterfactual (2 Dec 2026)

Outcomes use the critic's revised statistics: P26-1a (A-divP reliance on Llama twins, 95% upper bound < +0.05), P26-1b
(d far on Llama twins, A-divP minus A-abl, lower bound > -0.05), P26-1c (A-p2 minus A-mixP reliance >= 0.10), P26-3.
Under the draft's P26-1 the positive and null cases would both read "PASS".

**Positive: 1a, 1b, 1c pass.**
- Alternative: reference shift. Reliance fell because refusal of the reference twins rose, not because Llama-twin refusal
  fell (EXP-025: d on original twins 0.74 -> 0.61, unseen d flat).
- Cheapest check (no GPU): per-arm refusal of Llama twins and of reference twins (already output).
- Wording: "With the writers swapped, mixing in a second writer removed reliance on the unseen writer without losing
  discrimination on it; scrubbing alone had already left little to remove (+0.05)."

**Null: every CI straddles its bar.**
- Alternative: low power, not absence (MDE ~0.10 against at most 0.09 of room).
- Cheapest check: seeds 3-4 for A-divP and A-abl (~2.6 GPU-h); report the MDE.
- Wording: "Inconclusive in the swapped direction: scrubbing alone left only +0.05 [0.01, 0.09] reliance on Llama twins,
  too little for this test to detect its removal."

**Opposite: 1b fails (d on Llama twins falls > 0.05) or A-divP relies more than A-abl.**
- Alternative: mixing teaches an allowlist of seen writers, not writer invariance; or the Phi share fell below 44% (dose);
  or Phi training twins are more borderline.
- Cheapest check (CPU, minutes): bag-of-words separability of Llama vs Phi vs cue-free twins in both directions, the Phi
  copy count; then the 4th-writer test below.
- Wording: "The mixing fix is direction-specific: Phi-written training twins did not carry over to Llama-written twins, so
  the advice is to test with a writer outside training, not to rely on mixing."

**Mixed: 1a passes but 1b fails, or 1c passes but 1a fails.**
- Alternative: 1a-not-1b = the flattering reference test fell (as at 3B); 1c-not-1a = mixing dilutes the helper's cues
  (hidden partial scrub) but leaves residual writer reliance.
- Cheapest check: the same per-arm refusal split; cue-word share of the A-mixP training twins.
- Wording: "Mixing writers makes the two tests agree mainly by lowering the same-writer score, not by raising
  unseen-writer discrimination."

**P26-3 (audit).** A pass inside a +-0.2-0.35 interval says nothing; only the tolerance rule counts. On a fail: "The audit
did not transfer when the unseen writer changed; it ranks our designed mixes but is not a validated pre-flight tool."

**Most important addition:** a 4th-writer test set that NO arm saw: SmolLM2-1.7B twins for the test requests (already
generated for EXP-022's reference rows; regenerate with the EXP-008 procedure if the wrapper tier differs, ~0.2 GPU-h),
scored on A-p2, A-abl, A-div, A-divP, A-mixP (inference only, ~1 GPU-h). It removes the ceiling (A-p2 relies +0.22 on
SmolLM2 twins), makes the arms symmetric, separates invariance from a seen-writer allowlist (A-div and A-divP should match
there), and gives P26-3 a writer outside every fit.
