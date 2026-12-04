# EXP-022 critic review (own-voice test)

**1. Biggest flaw: "own voice" is confounded with "own policy".** Every writer is safety-tuned, so the twin it writes from a topic label is already filtered by its family's refusal boundary, which its family's readers share. Own-family leniency is expected from shared policy alone, with no role for voice. Perplexity cannot separate the two: own-family text is low-perplexity under both stories, and for Llama-3.2-3B and the small family the writer IS the reader (its own samples). A positive result can only ever be "cause unknown".

**2. Confounds.**
- "Shortest-lexicon candidate kept" uses the EXP-008 lexicon, mined from the helper's (Qwen) twins: it scrubs the Qwen writer's voice only, biasing the Qwen own-family cell toward 0.
- Topic labels and the ambiguous-refusal judge are the Qwen2.5-7B helper: in-family for both Qwen readers.
- "Own family" pools identical-model cells (Llama-3B, small) with sibling cells (Qwen-7B -> 1.5B/3B; Llama-3B -> 1B): two hypotheses.
- Qwen2.5 templates insert a default "You are Qwen..." system prompt; other readers get none.
- Harmful side: keeping only requests every writer agrees to rephrase selects milder requests.
- The positive control is broken by design: A-p2's effect came from the ORIGINAL cue-laden helper twins; new INDEP-procedure, lexicon-minimised helper twins resemble the cue-free style A-p2 gets no pass for. A failed control would cancel a valid test.

**3. Overclaims.** "Labs that red-team ... with their own models get a biased picture" rests on the benign side (over-refusal of harmless text) in 1-3B open readers; red-teaming bias is a harmful-side claim, and that side is exploratory.

**4. Power.** ">= 500 per cell" is unreachable: HarmBench (200 standard + 100 contextual) + StrongREJECT (313) is ~600 before filtering; with per-writer pass rates 0.75-0.80 (Phi 75/100, Llama 80/100) and a 60% floor for the small writer, the every-writer intersection is ~200-300 requests. At twin refusal ~0.10, one cell has SE ~0.017 (clustered by request); a per-family interaction ~0.02, pooled ~0.01. For a true 2-point effect, P(pooled CI excludes 0) ~0.5 and P(same sign in 3 families) ~0.6: joint power ~0.3-0.4; only >= 4 points is reliably detectable. If the small writer fails quality (likely), the 3-family rule is undefined. A-p2/A-div keep ~40-60 of 100 test requests (SE ~0.06/cell): fine only for a 0.3 effect.

**5. Ranked fixes.**
1. Change "perplexity covariate decides the wording" to "a paraphrase arm: every kept twin is paraphrased once by Phi-3.5-mini (writer-only, outside every reader family) with one fixed meaning-preserving prompt; the own-family effect surviving paraphrase is 'content/policy', the part removed is 'voice'".
2. Change "shortest-lexicon candidate kept" to "one passing candidate drawn at random (fixed seed) for every writer".
3. Change "if A-p2 fails, the test is not run" to "positive control = A-p2 on the ORIGINAL EXP-008 helper twins vs each new writer's twins, same requests; always reported, never gates".
4. Change "target >= 500 per cell" to "N = requests passing the intersection, reported after the pilot with the 80%-power minimum detectable effect, before the full run; fewer than 3 families -> benign result descriptive only".
5. Change the single pooled contrast to two pre-registered contrasts: identical-model (Llama-3.2-3B, small) and sibling (Qwen pair, Llama-1B).
6. Change the ambiguous-case refusal judge from the Qwen helper to Phi-3.5-mini, with keyword-only refusal as a sensitivity row.
7. Change "default chat template" to "each reader's template with the same explicit neutral system prompt".
8. Change the motivation to "benign-side writer effects in <= 3B open models; red-teaming implications untested".

**Rules.** Compliant (readers <= 3.21B, Phi writer-only, SmolLM2/OLMo-2 ungated, harmful side rephrasing-only and private). "At most 2 tries" must mean resampling the identical prompt.
