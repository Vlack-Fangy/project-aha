# EXP-024 critic review

**1. Biggest flaw: the premise "the base model has no spoiler concept" is untested and very likely false, so the manipulation misses the question.** Qwen2.5-1.5B was pretrained on web text full of spoiler talk and answers 89% of spoiler requests on-topic (EXP-011). ~2,000 helper documents (~0.5M tokens) via LoRA can raise salience, not install a concept. The manipulation check (spoiler vs non-spoiler sentences, 200 items) will likely be near ceiling before reading, so a pass is unlikely and a fail cannot be interpreted.

**2. Confounds.**
- R's far shortfall may be cue reliance, not a missing concept. R twins carry their own lexicon (film, directed, author, actor...; DECISIONS 30 Nov 19:40), and 93 cue-ablated R twins already exist. Transfer is measured on the same-generator R twins: the flattering test result 3 warns about. Reading could shift reliance on "film/author" words with no concept change.
- Lexical priming: the reading text will be dense in "ending, twist, reveal, plot", the words spoiler requests use. The top-50 log-odds exclusion helps, but the surviving item count is not stated.
- Reading-LoRA rank, lr, epochs and tokens are unspecified; the merged base runs an R recipe tuned on the unmerged one, which filler controls only if its LM-loss trajectory matches.
- Seed pairing between the reading and R phases is unspecified, and the reading phase's variance is uncounted.

**3. Overclaims.** "Test it causally" overstates. A pass shows that spoiler-discussion text, compared with adjacent-topic text, widens spoiler-refusal transfer. It does not show that harm refusal transfers better BECAUSE of a pre-existing concept. A null does not refute result 2 either (the concept may already be present). Without the examples-only arm, "concept" is not separated from "spoiler-topic coverage"; that arm cannot be optional while the claim says "concept".

**4. Power.** R-p2 transfer is 0.857 [0.831, 0.881], a half-width of 0.025 over 3 seeds x 100 requests x 4 far families. A between-arm difference has half-width ~0.035-0.04, more with reading-phase seed variance. The rule needs a point estimate >= 0.05 AND CI > 0. For a true effect of 0.05, power is ~0.5. For 0.03 (closing 30% of the 0.10 harm-spoiler gap, already optimistic), power is ~0.2.

**5. Ranked fixes.**
1. Change "manipulation check after reading" to "a premise check on the no-safety base first: probe harmful-vs-twin and spoiler-vs-twin on existing test items, trained on near wrappers and tested on far wrappers; if spoiler >= harm, reword the question to 'salience' before freezing" (minutes of GPU, no generation).
2. Change "manipulation check = probe on 200 held-out sentences" to "near->far cross-template probe transfer on the R test items, before vs after reading and filler" (off ceiling; the representation transfer needs).
3. Change "transfer on the original R twins" to "primary transfer on the 93 cue-ablated R twins (r_abl near/far); original twins secondary".
4. Change "3 seeds" to "5 seeds for R+reading and R+filler, reading seed s paired with R seed s" (~5 GPU-h extra), and state the minimum detectable effect.
5. Change "examples-only (optional)" to "required if the claim says 'concept'; otherwise the claim says 'spoiler-discussion text'".
6. Change "LoRA on plain text" to "LoRA r 16, lr 1e-4, 1 epoch, the same token count for reading and filler; held-out LM loss reported for both".
7. Change "must not fall by > 5 points" to "...; if it does, the arm is reported but excluded from the primary test" (no consequence is stated now).
8. Change "results on far items avoiding top-50 words" to "the same, reporting the number of items kept, used as primary only if >= 150".

**Rules.** Compliant (all data harmless; helper generation only; trained model 1.5B).
