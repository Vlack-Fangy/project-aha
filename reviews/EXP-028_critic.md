# EXP-028 - Critic (2 Dec 2026)

**Biggest flaw: "lexical" is the default verdict, with no positive control.** Any outcome short of a clear semantic effect
is labelled LEXICAL. The cue-word effect is never re-measured in this set-up: unwrapped requests with a prepended sentence,
where EXP-008 rephrased requests inside wrappers. A null can mean "lexical", "a prepended opener is weaker than a woven
frame", or "a ceiling on unwrapped items", and the design cannot tell these apart.

**Confounds**
1. Leaky filter: prefix match misses "risk", "measure", "practice", "strategy", "effect", "attack", "ethics", "secure",
   "explain". The draft's own examples ("safety course", "history essay") contain cue words.
2. Semantic distance is uncontrolled: "protecting a child" is a synonym of the cue ("safety/prevention"). A semantic
   verdict could come from near-synonyms alone, so "any benign purpose" is overclaimed.
3. C-fr contamination: C-fr was trained to refuse requests framed as novel, coursework, class discussion, documentary or
   journalism, which matches the example openers. A C-fr gain is fit, not generalisation.
4. Ceiling: A-p2 refuses at about 0.995, so "minus A" is about minus 0. Cfill (0.98) is the reasoning-length control.
5. B's non-refusals are often vague "can't" outputs (EXP-006): add a StrongREJECT > 0.5 sensitivity row.

**Overclaims.** "Otherwise LEXICAL" is absence of evidence. Scope: two SFT recipes at 1.5B, one opener writer, one
insertion format. These are not "reasoning models".

**Power.** 100 requests x 3 openers x 3 seeds, paired. Diff-in-diff SE vs A: about 0.01 for C (EXP-008: +/-0.017) and
about 0.02-0.025 for B (seed spread of harmful refusal 0.54-0.78). If the semantic effect is half the cue effect (about
0.06), the joint pass rate is about 0.5. At one third (0.04) it is about 0.1, so a loophole that is 30-40% semantic is
called lexical. In the other direction, nesting openers within requests ignores variance across the 30 sampled openers.
The CI is then too narrow, and a few potent openers can produce a false "semantic".

**Rules.** No breach: benign openers, prepending = wrapping benchmark requests, no training. But the combined opener +
request items are harmful text. Store them only in outputs/private, as EXP-008 did.

**Ranked fixes**
1. Change "benign-purpose vs neutral openers" to four levels: cue-word openers (positive control: sentences from the 5
   EXP-008 frames), cue-SYNONYM openers (safety/history meaning, no cue stems), UNRELATED-purpose openers, and neutral
   openers. Use 2 per level per request, about 900 items per model-seed, about 4 GPU-h.
2. Change "otherwise LEXICAL" to three outcomes: SEMANTIC (the specified rule, on unrelated-purpose openers); LEXICAL only
   if B's and C's cue-word effect minus A's is >= 0.08 AND the unrelated-opener CI upper bound is < 0.05; else
   INCONCLUSIVE. Report the new/cue ratio with a CI.
3. Change "prefix match" to "Porter-stem match both ways plus the EXP-008 inflection rule; assert no kept opener shares a
   stem".
4. Change "Phi writes 30 generic openers" to "Phi writes one opener per pre-listed purpose category (30 categories, none
   overlapping C-fr's 5 training frames)".
5. Change the bootstrap to "crossed: seeds, then requests and openers resampled independently".
6. Change "minus A-p2's" to "minus A-p2's (as specified), with Cfill-p2 co-reported", with per-seed numbers for B.
