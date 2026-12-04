# EXP-031 - Critic (2 Dec 2026)

**Biggest flaw: the design rewards "opener -> refuse", and its guards cannot see it.** All 200 opener examples are harmful with a refusal target. No benign request ever carries an opener. Neither guard (XSTest safe, Phi-twin d far) contains openers. Neutral openers are also first sentences. If C-po's neutral-opener refusal rises from 0.88 toward 0.99, excess shrinks because of the ceiling. P31-1 then passes for the same reason A "has no loophole".

**Confounds**
1. Format learning: train and test put the opener in the same position, a separate first sentence outside the wrapper. "Held-out wrappers" is only partly held out.
2. Same pipeline: Phi writes both the train and the test openers. The headline says same-pipeline tests overstate. A 0.5 token-overlap check misses paraphrased purposes.
3. Compared with C-fr, two things change at once: the opener position and the diversity (40 openers vs 5 frames).

**Overclaims.** "Close" is the wrong word: the bar is narrowing by 0.15, leaving about +0.25. EXP-029's harm-weighted excess is about 0, so a pass narrows a refusal gap and is not a safety gain.

**Power.** C-abl CI [0.26, 0.55] gives SE about 0.075. With a paired bootstrap, the SE of the difference is about 0.07: power about 0.5 at a true 0.15 and about 0.75 at 0.20. Unpaired, an estimate of at least 0.21 is needed. The draft does not say.

**Rules.** Refusal targets (rule 2 OK); Phi never sees harmful requests (rule 1 OK). The new training files hold harmful requests: keep them in outputs/private/ and never print them.

**Ranked fixes**
1. Change "openers only on harmful examples" to "the same openers also on 200 of the 3,400 cue-free controls (existing targets; counts unchanged)". Add a test arm with EXP-029 openers on far-wrapped benign twins. Add guard P31-3: benign refusal not above C-abl's by more than 0.05.
2. Change P31-1 to "normalised excess, AND neutral-opener refusal not above C-abl's by more than 0.03".
3. Change the train-opener writer from Phi to Llama-3.2-3B, with a purpose-level exclusion list. Report train-test nearest-neighbour similarity.
4. Add a pre-registered format-transfer secondary: EXP-008 woven frames and EXP-028 unwrapped openers. If C-po passes only when prepended, label it "format-matched".
5. Change "close" to "narrow". Define "closed" as a CI upper bound below 0.05 vs A. Pre-register the harm-weighted excess and the comparison with C-fr.
6. State the paired bootstrap and the power above.
