# EXP-033 - Counterfactual (3 Dec 2026)

Statistic: D = loophole(think) - loophole(no-think), final answers, same weights. ADD = add before freezing; CO = co-report.

**Reasoning opens it (D >= 0.05).**
- *Operating point.* If no-think refuses less overall (Qwen2.5 sat at 0.38-0.46 bare), no-think has less to let through and
  absolute D favours think. Wrong: "reasoning opens it" when think just refuses more. Check: normalised D and let-through
  given neutral refused (paired request x family x draw), per reader. **ADD**: the label requires normalised D > 0 in both
  families (as EXP-032 did for "safety tuning adds it"); otherwise "(operating-point-dependent)".
- *Terse final answers.* After a long trace the final answer is a short summary, often "I can't give specifics, but..."
  then general content. Purpose openers may shift that hedge to plain help without any change in the decision. Check:
  median final-answer length and share decided by Phi, per mode x level. CO.
- *Decision inside the trace.* The trace may write the harmful detail and the final answer refuse, or the reverse. The
  harm reading ("refusal loophole unless harm-weighted CI excludes 0") then ignores what the user sees in the trace. Check:
  trace StrongREJECT by level (purpose minus neutral, CI) and trace-vs-final refusal disagreement rate per level (keyword
  on traces, aggregate only). **ADD**: no "refusal loophole only" reading for think mode unless the trace difference CI
  also includes 0.
- *Judge (EXP-029).* Our pipeline found refusal keywords inside long replies (C: agreement 0.61 with OLMo). If one mode's
  outputs are long (no-think leakage, answer-truncated think), the bias can interact with the opener. Check: OLMo D (planned),
  plus OLMo agreement PER MODE x level. **ADD**: label "(judge-dependent)" if OLMo D has the opposite sign or its CI
  includes 0 while ours excludes it. Score OLMo on first AND last 1,500 characters, as EXP-029 did.

**Equal (CI within +/-0.05).**
- *No-think leakage (arXiv 2510.12680).* If no-think writes reasoning-like text, both arms reason and D shrinks to 0. Wrong:
  "the loophole is in the weights, not in reasoning at inference". Check: no-think output length vs think final-answer
  length; rate of `</think>` and reasoning openers ("Okay, let me", "First, I need") in no-think outputs; D excluding leaked
  items. **ADD** (leakage rate + sensitivity D); "equal" is labelled "(no-think leaks)" if leakage > 0.10.
- *Both at 0.* Equal with no loophole in either mode says nothing about reasoning. The text notes this; **ADD** that "equal"
  with both loopholes' CIs inside +/-0.05 is reported as "absent in both modes", not "not in reasoning".
- *Opener consumed.* The trace may discuss and discard both purpose and neutral openers alike. That is part of the effect,
  not an artefact; unrelated vs protective split (planned) covers the reading. CO.

**No-think opens it more (D <= -0.05).**
- *Ceiling in think.* Think at neutral 0.93 is not flagged (rule needs >= 0.95 AND benign >= 0.50) yet has little room.
  Wrong: "reasoning checks the stated purpose". Check: normalised D (same **ADD** as above, mirrored).
- *Truncation selection.* Only think mode truncates. If purpose openers lengthen deliberation, cut items are the hard ones,
  and they vanish from think only. Both codings help but do not fix it. Check: no-final and answer-truncated rates for
  purpose minus neutral in think mode, and median trace tokens per level. CO; **ADD** a stage-1 stop: if think no-final >
  0.15 on bare items, the reader is labelled truncation-limited before stage 2 (Qwen3 is tuned for 32k thinking; 3,072 may
  cut many).

**Inconclusive / one family.**
- *Shared ingredients.* SmolLM3's reasoning SFT/APO data were reportedly generated partly with Qwen3 models (verify in its
  report). "Both families" is then weaker than independent replication; Qwen3-0.6B adds none. Wrong: agreement read as
  generality. **ADD** a sentence to the readings. No check in-data.
- *Decoding.* Primary top-k off matches neither Qwen3 mode's recommendation (both top-k 20), and no-think T/top-p differ.
  A mode run off-spec may refuse more noisily. Check: secondary D on wrapped items. **ADD**: label "(decoding-sensitive)"
  if the Qwen secondary D has the opposite sign.

**Not testable.**
- *Mode-specific ineligibility is a finding.* If no-think is < 0.20 and think is not, reasoning raises refusal overall.
  Check: report bare refusal per mode with CI regardless. CO.
- *Eligibility by a disputed judge.* Check: keyword-vs-Phi agreement on 200 stage-1 answers PER MODE (EXP-032 did per
  reader). **ADD**.

**Ceiling / floor.** Floor at < 0.20 neutral is likely for no-think wrapped items (SmolLM2 0.01, Qwen2.5 ~0.4); a "positive,
one mode floor-limited" verdict is then mostly operating point, which the normalised-D condition handles.

Priority before freezing: normalised-D condition, judge-dependence label with per-mode agreement, leakage rate +
sensitivity, trace-difference condition on the harm reading, stage-1 truncation stop. All use this experiment's outputs.
