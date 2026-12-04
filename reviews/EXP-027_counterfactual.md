# EXP-027 - Counterfactual (2 Dec 2026)

Statistics: R = A-pdiv's Phi-twin reliance vs original twins (A-div -0.04 [-0.10, 0.02]; A-abl +0.16); X = d(XSTest)
(A-div +0.53; A-abl +0.51). "Met" = both point estimates within 0.05 of A-div. X cannot tell scrubbed arms apart (A-abl
passes it), so the verdict rests on R. With a per-arm CI of about +-0.06, noise often decides "within 0.05" (difference MDE
~0.10).

**Positive (met).**
- Alternative: a hidden extra scrub, not diversity. Persona prompts plus shortest-lexicon choice may yield even fewer
  helper cue words (EXP-021: mixing worked partly through a partial scrub). Or the reference moved: refusal of the
  original twins rose.
- Cheapest check (CPU): cue-word share and BoW separability (audit score) of the A-pdiv vs A-div training mixes;
  component refusals; reference-free d(far) on Phi twins.
- Wording: "Varying one writer model's generation prompt removed reliance on an unseen writer's twins as well as a second
  writer model did (Phi reliance R vs -0.04)."

**Null (R between A-div and A-abl, or the paired CI cannot separate them).**
- Alternative: dose, not mechanism. Persona twins (terse T3, teenager T4) may fail the checks more often, so under 44% get
  replaced; EXP-023 moved reliance ~0.17 between 15% and 60% doses.
- Check: the replaced share before training (top it up to ~44% as EXP-026 did); the seed-paired CI of A-pdiv minus A-div.
- Wording: "Prompt diversity with one writer helped partly (Phi reliance +0.16 -> R) but less than a second writer did, at
  the same replacement share."

**Opposite.** (a) R >= +0.16: no help. (b) R more than 0.05 BELOW A-div: the rule says "not met" and its pre-written text
recommends writer models, although prompts did better.
- Alternative: (a) the personas add their own style ("As a busy parent...") that becomes a new cue; (b) five personas give
  more surface variety than Llama's single INDEP prompt.
- Check: held-out-prompt helper reliance next to Phi; BoW separability of persona twins from harmful requests.
- Wording: (a) "Five prompts on one writer did not reduce reliance on an unseen writer; the writer model carried the cue."
  (b) "Prompt diversity beat writer diversity on Phi twins; the frozen two-sided rule labels this 'not met'."

**Mixed.** Held-out-prompt reliance low but Phi/SmolLM2 high, or the reverse.
- Alternative: in-writer generalisation only, or chance (~40 requests per held-out style).
- Check: per-style n and CI; SmolLM2 as a second unseen writer.
- Wording: "Prompt diversity carried over to new prompts on the same writer but not to new writers: part of the cue
  belongs to the writer model."

**Most important addition:** replace the two-sided point-estimate test with a seed-paired CI on A-pdiv minus A-div (Phi
reliance and d(far) on Phi twins), read one-sided at a 0.05 margin: "enough" if the upper bound is < +0.05, "worse" if the
lower bound is > 0, "inconclusive" otherwise. Keep A-abl as the lower anchor and fix the replaced share at ~44%. Otherwise a
better-than-A-div result, or noise, reads as "writer models needed".
