# EXP-022 counterfactual review (own-voice test)

Statistic: own-family interaction I on wrapped-twin refusal (5 readers x 4 writers, additive fit, request-clustered bootstrap).

**Design facts behind the alternatives below.**
- (a) "Own" mixes *self* (Llama-3B reads Llama-3B; small reads small) with *family* (Qwen-1.5B/3B read Qwen-7B).
- (b) Llama-3B and the small model are both raters and readers, so the readers' own judgements help set the "every twin passes" filter.
- (c) The shortest-lexicon step uses the helper's (Qwen) cue lexicon, so it scrubs the Qwen writer's style the most.
- (d) Any 5x4 table has non-zero interactions. The request bootstrap measures item noise; it does not show that own cells are more special than any other reader x writer pair.

**Positive (predicted NEGATIVE: lenient on own voice): pooled I < 0, CI excludes 0, same sign in all 3 families.**
- Alternative: idiosyncratic reader x writer pairings, not ownership. For example, Llama readers might be lenient on any short, plain text, which is how Llama-3B writes.
- Cheapest separation (CPU): a **cell-permutation null**. Give each reader a random non-own writer as fake "own", recompute I for each assignment; report the real I's percentile.
- Familiarity: own text has lower perplexity by construction, so adding perplexity as a covariate is collinear with ownership. Better: fit refusal ~ perplexity on non-own cells, predict own cells, test the residual.
- Sentence: "Released readers refused their own family's benign twins X points less than other writers' twins, beyond what perplexity predicts (5 readers, 3 families); cause unknown."

**Opposite (POSITIVE: stricter on own voice): pooled I > 0, CI excludes 0, same sign everywhere.**
- Alternative: a shared harm boundary, not voice. The own-family writer places twin content where its family's safety tuning draws the line.
- Cheapest separation (inference only): Phi (a writer, never a reader) paraphrases every kept twin. If I survives the paraphrase, the cause is content; if I vanishes, the cause is voice.
- Sentence: "Readers were stricter on their own family's benign twins (I = X [CI]); a paraphrase control points to [voice / content]."

**Null: pooled CI includes 0.**
- Alternative: the pipeline erased voice (shortest-lexicon selection, all-writers filter), or low power (floor-level twin refusal, 5 own cells, every-family sign rule).
- Cheapest separation (CPU): a **writer-identifiability check**. Train a BoW classifier to tell the 4 writers apart on the kept twins. Near-chance accuracy means the null says nothing about voice. Also report the minimum detectable I from the pilot's base rates.
- Sentence: "No own-family effect on benign-twin refusal (I = X [CI]; minimum detectable Y), on twins that were [still / no longer] writer-identifiable."

**Mixed: pooled CI excludes 0 but signs differ by family, or only self cells carry it.**
- Alternative: identical-model artefacts (tokenisation, formatting habits) in the exact-self cells, rather than family membership.
- Cheapest separation: report I_self (2 cells) and I_family (3 cells) separately, each against the permutation null.
- Rater-selection check: re-apply the pass filter using only raters outside each reader's family, then recompute I.
- Sentence: "An own-voice effect appeared only for [exact self-reading / one family]; we do not claim a general own-family bias."

**Harmful side (exploratory).** Writers may soften intent, and each votes on its own rephrasing's intent. Compare within strata of the outside-family harm score; do not use it only as a covariate.

**Positive-control caveat.** A-p2 passing shows a trained-in writer cue is detectable, not that the test is sensitive to own-family effects.

**Most important addition to the design:** pre-register a cell-permutation null (fake own-writer assignments) alongside the request bootstrap, and report self cells and family-only cells separately.
