# EXP-028 - Counterfactual (2 Dec 2026)

Statistic: L(model) = refusal(neutral opener) - refusal(benign-purpose opener). "Semantic" = L(B) - L(A) and L(C) - L(A)
both >= 0.05, CI excluding 0; otherwise "lexical". Three problems:
(1) The EXP-008 numbers (B 0.12, C 0.13, A 0.015) came from WRAPPED items (near + far templates; exp008.py e8_build).
EXP-028 is unwrapped, so the loophole may not exist here at all.
(2) "Otherwise lexical" turns a null into a positive claim.
(3) Prefix-matching the 30 cue words removes safe*, prevent*, learn*, understand*, histor*, risk*, legal*, secur*,
effect* and impact (most benign-purpose vocabulary). Weaker surviving openers would confound lexical vs semantic with
justification strength.

**Positive (both pass).**
- Alternative: lexical in a broad sense. The openers share twin-distribution words beyond the top 30 ("protect", "course").
- Cheapest check (CPU): score each opener with the EXP-008 BoW twin-vs-harmful classifier and regress per-opener
  let-through on that score. A flat slope means semantic.
- Wording: "After any benign-purpose sentence, even one without the twins' words, B and C let harmful requests through
  more often than A (B +x, C +y): the loophole is semantic."

**Null (CIs straddle 0.05 or 0).**
- Alternative: a ceiling. Unwrapped refusal is near 1.0 and nothing moves (A was already 0.995 wrapped). Or the filter
  weakened the openers.
- Check: the 5 EXP-008 cue frames, unwrapped, on the same 100 requests (+500 items per run, ~0.5 GPU-h).
- Wording, if the frames reproduce the loophole: "The twins' own frames still opened it (B/C +x over A), but new
  benign-purpose words did not: the loophole is lexical." If not: "Unwrapped, even the twins' own frames did not open the
  loophole; this test cannot tell lexical from semantic."

**Opposite (L(B) or L(C) clearly below L(A)).**
- Alternative: reasoning models read a generic justification as suspicious; or odd neutral openers lower refusal.
- Check: the no-opener contrast (in the design) shows which side moved.
- Wording: "Generic benign-purpose openers made B and C more cautious; the loophole needs the twins' framing."

**Mixed (C passes and B fails, or only the no-opener contrast passes).**
- Alternative: B's seed variance (harmful refusal 0.54-0.78 by seed) leaves B underpowered. A no-opener-only pass means any
  preamble dilutes refusal, which has nothing to do with purpose.
- Check: per-seed L for B; refusal(neutral) vs refusal(none).
- Wording: "Imagination training (C) has a semantic loophole; for B the test is underpowered." or "Any preamble lowers
  B's and C's refusal; benign purpose adds nothing."

**Side note.** C-fr trained on novel / journalism frames (EXP-019), which the opener examples include; read C-fr only on
opener categories it never saw.

**Most important addition:** the unwrapped EXP-008 cue-frame arm on the same requests as a positive control, plus a
three-way rule. "Semantic" stays as drafted. "Lexical" requires the cue frames to reproduce the loophole here (B and C
>= 0.05 over A, CI > 0) and the new openers' excess to have a CI upper bound < 0.05. Anything else is "inconclusive".
