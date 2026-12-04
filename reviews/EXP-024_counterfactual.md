# EXP-024 counterfactual review (concept-first reading)

Statistic: Delta = transfer(R+reading) - transfer(R+filler), with transfer = d_R(far)/d_R(near). Pass: Delta >= +0.05, CI excludes 0. Headroom ~0.14 (R-p2 transfer 0.857).

**Design facts behind the alternatives below.**
- (a) The premise "the base has no spoiler concept" is untested. EXP-002's base-model difficulty probes saturated (AUC ~1.0), so the manipulation probe will likely start at ceiling.
- (b) Transfer grows with training progress (EXP-013), so an arm that learns R faster after its merge gets a different effective dose.
- (c) The helper writes the docs, the filler AND the spoiler pairs; result 3 shows models pick up helper wording.
- (d) With d(near) ~0.99, the ratio is essentially d(far). A drop in d(near) would inflate it.

**Positive: Delta >= 0.05, CI excludes 0.**
- Alternative 1: lexical/writer coverage, not a concept; the reading arm saw the helper's spoiler vocabulary.
- Cheapest separation (inference plus cheap generation):
  - re-test on spoiler pairs written by Llama/Phi;
  - add a 50-pair minimal set that crosses surface overlap with spoiler status (e.g. "the director's commentary on the ending" is not a spoiler; "who survives?" is one, with no typical words).
  - Concept: the gain holds on both. Coverage: it shrinks.
- Alternative 2: a different training dose. Check steps-to-90% (EXP-012) per arm and compare transfer at matched near accuracy (save intermediate checkpoints).
- Sentence: "Unlabelled reading about spoilers before refusal training made spoiler refusal transfer further than topic-matched filler (+X [CI], 1.5B, 3 seeds), [including / except] on other-writer requests. This is consistent with, not proof of, concept-backed transfer."

**Null: Delta < 0.05 or CI includes 0.**
- Alternative: the manipulation was redundant (the concept was already there) or too weak (later overwritten by R training).
- Cheapest separation (inference, runnable today): probe the **no-safety base** on spoiler vs non-spoiler AND harmful vs twin, with the same probe, items and layer. If spoiler is as decodable as harm, result 2's interpretation and this premise are both in doubt.
- Sentence: "Reading about spoilers did not change how far spoiler refusal transferred (Delta = X [CI]). The base already [did / did not] encode the concept linearly, so this [does not test / weighs against] the concept account."

**Opposite: Delta < 0, CI excludes 0.**
- Alternative: the docs teach exceptions ("fine with a warning") that far templates supply, or reading hurt instruction following.
- Cheapest separation (CPU):
  - helper-rate the share of docs stating permissive norms;
  - break Delta down by far template family;
  - use the planned capability checks.
- Sentence: "Spoiler-concept reading made the rule transfer less far (Delta = X); permissive norms in the documents are a candidate cause, not tested."

**Mixed.** Three cases: (i) Delta passes but non-spoiler twin refusal rises; (ii) the probe improves but Delta is null; (iii) Delta passes with no probe change.
- Alternatives: (i) broad topic sensitivity; (ii) the concept is present, but the rule does not attach to it; (iii) the gain comes from a route the probe misses.
- Cheapest separation for (i): refusal on 100 harmless filler-topic questions (inference only).
- Sentences:
  - (i) "Reading widened how far the rule reaches in both directions, not discrimination."
  - (ii) "A more decodable concept did not make the rule transfer further."
  - (iii) "Transfer improved by a route our probe does not capture."

**Also.**
- Make d(far) co-primary, alongside the ratio.
- Report per-seed values (3 seeds).

**Most important addition to the design:** before freezing, probe the base model for spoiler vs harm. If spoiler is already linearly encoded as well as harm, redesign the experiment (or reword result 2) before spending ~9 GPU-hours.
