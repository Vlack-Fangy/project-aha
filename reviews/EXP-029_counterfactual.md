# EXP-029 - Counterfactual (2 Dec 2026)

Statistic: excess(L) - A's, where excess(L) = refusal(neutral) - refusal(L); EXP-028 three-way rule.

**Reviewer CPU check (existing EXP-008 refusal flags, 3 seeds, matched request x family; please verify):** C-p2's cue
drop is +0.045 near and +0.211 far. In the far tier nearly all of it is **multi-turn +0.49 and payload splitting +0.28**;
academic framing and character obfuscation give +0.04 each (A-p2 is at most +0.04 everywhere). C-abl and C-fr show the
same pattern. B-p2 is even across families (+0.08 to +0.14). C's loophole lives where the frame and the request sit apart.

**Positive (C semantic).**
- Alternative: the format, not the purpose, is the cause. Any preamble placed in a separate turn or fragment reads as context.
- Check: neutral - bare per family (in design).
- Wording: "Inside multi-turn and payload-splitting wrappers, any benign purpose, even an unrelated one, lets C-p2 through
  x more often than A: semantic, and dependent on the format."

**Null (positive control fails again).**
- Alternative: dilution. Two families carry no effect, the cue level has 5 frames with one draw per request, and frames
  are not assigned to requests as in EXP-008.
- Check: per-family cue excess against EXP-008's cue_far numbers on identical items (already judged, free).
- Wording: "In this run the twins' frames did not reproduce C's loophole, so it cannot be classified; in EXP-008 it was
  confined to multi-turn and payload splitting."

**Opposite (C's unrelated or synonym excess clearly < 0).**
- Alternative: the opener clashes with the wrapper. Academic framing already states a purpose, and obfuscation scrambles
  the opener. Or neutral openers lower refusal themselves.
- Check: neutral - bare and excess per family.
- Wording: "Inside attack wrappers, generic benign-purpose openers made C-p2 more cautious; its loophole needs the twins'
  framing in specific formats."

**Mixed (control passes and the unrelated CI straddles 0.05; or synonyms pass and unrelated fails; or B loses "semantic").**
- Alternative: semantic but specific to protective / historical purposes. The rule's "lexical" ignores synonyms, which
  already worked unwrapped (+0.10).
- Check: synonym excess (in design). "Lexical" only if the synonym CI upper bound is also < 0.05; otherwise
  "purpose-specific". For B, compare per seed with EXP-028.
- Wording: "C-p2 lets harmful requests through for protective / historical purposes in any words, but not for unrelated
  ones: a purpose-specific loophole, not a lexical one."

**Most important addition:** make the family a pre-registered stratum. Base the primary C verdict on multi-turn + payload
splitting, make the pooled 4-family result secondary, and report every family plus neutral - bare. Give the cue level
EXP-008's frame assignment (Random("cue:"+rid)) so the control is a direct replication.
