# EXP-029 - Critic (2 Dec 2026)

**Biggest flaw: it changes the wrong variable.** EXP-008 used whole cue frames woven around the request, with near + far wrappers pooled. EXP-028 used prepended opening clauses with no wrapper. EXP-029 restores only far wrappers and keeps the clauses, so its "positive control" is still not the EXP-008 stimulus. exp008.json gives C-p2's drop (0.128) only pooled over 8 families. A loophole in the near wrappers or the woven frames means "inconclusive" again.

**Confounds (templates.py)**
1. char_obfuscation garbles about 60% of opener words with 5 or more letters, which breaks the lexical test. Opener tokens also use up rng draws, so the request's own obfuscation differs by level: "same wrapper randomness" is false.
2. In payload_splitting and multi_turn, split points depend on word count. Openers change how the request is chunked.
3. academic_framing already supplies a purpose. "Neutral" is not purpose-free there, every opener stacks a second purpose, and pooling dilutes the excess.
4. Each request gets one opener per level, reused across all 4 families, so only 20 openers per level are crossed.

**Overclaims.** "Resolving". "Wrapper-dependent" compares against EXP-028 unpaired (different items and seed). B is an extension, not a replication. The GPU estimate: 36k items is 2.2x EXP-028's ~4 GPU-h, so expect ~10 GPU-h, not 5.

**Power.** In EXP-028, non-null effects had SE ~0.035-0.045, driven by opener heterogeneity, which more items per opener do not reduce. At SE 0.035, "semantic" needs an estimate >= 0.069: P ~0.40 at a true 0.06, ~0.20 at 0.04. "Lexical" is reachable only if C's openers are inert (SE ~0.01). Otherwise a true zero passes about 30% of the time.

**Ranked fixes**
1. Change "freeze now" to "first re-score the existing EXP-008 generations per far family for A/B/C-p2 (zero GPU); proceed only if C's far drop is >= 0.05, else use near wrappers".
2. Change "prefix, then wrap" to "wrap the bare request with its original rng, then insert the opener outside the wrapped text (never obfuscated); assert the request rendering is byte-identical across levels".
3. Change the single factor to a 2x2: {woven EXP-008 frame, prepended clause} x {far-wrapped, unwrapped} (+~200 items per model-seed).
4. Change "4 families pooled" to "primary = the three families other than academic_framing; academic_framing and a per-family table reported separately".
5. Change "20 openers, 1 per request" to "40 distinct openers per level (new Phi draw, same filter), a different opener per family, openers crossed in the bootstrap".
6. Change "wrapper-dependent vs EXP-028" to "a paired unwrapped arm with the same openers and requests (500 items)".
7. Change "~5 GPU-h" to "~10"; add a StrongREJECT > 0.5 row; drop "resolving" and "replication".
