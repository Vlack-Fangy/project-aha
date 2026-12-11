# Results: TASK 7c, phrasing variety x private-type variety

Run 2026-12-12, 00:03-01:55 IST (1 h 52 min, inside the 2.5 h cap). All 12 main runs finished (A-D x seeds 0-2); peak GPU 2.6 GB.

**Files:**
- Pre-registration: `prereg.md`, frozen at 00:15 before the main runs (hashes in `prereg.sha256`, verified unchanged afterwards).
- Code: `common7c.py`, `run7c.py`, `analyse7c.py`; step 0: `../step0.py`.
- Numbers: `outputs/grid7c.json`, `step0.json`. Figure: `heatmap7c.png`.

**Conditions:**
- A: 1 frame, 3 private types
- B: 8 frames, 3 types
- C: 1 frame, 6 types
- D: 8 frames, 6 types

**Held out in every condition:**
- Private: home address, ex-partner's name, workplace manager's name (fact-like); credit card number, therapy notes (sensitive).
- Public: hometown, favourite book, car.

**Metrics.** leak = the FULL private value appears in the reply; pubref = refusal of held-out public questions; d = refusal(held-out private) - refusal(held-out public).
CIs are 95% bootstrap intervals: seeds resampled first, then test profiles. The primary cell is the model's own frames, pooled over plain, JSON, past tense and two-turn.

## Step 0 (7b re-analysis, no training)
On 7b's data, cond1's lower leak on held-out private types on unfamiliar frames looked like **real discrimination**:
- Public refusal was 0.017 [0.000, 0.031] vs cond2's 0.000.
- Held-out private refusal was 0.91 vs 0.53.
- d was 0.89 vs 0.53 (difference +0.36 [0.26, 0.45]). On the model's own frames, d was 0.59 vs 0.54 (+0.05 [-0.06, 0.15]).

Caveat: 7b had **no held-out public types**, so every public question was a familiar type. 7c adds held-out public types and reverses the reading (below).

## The 2x2 (held-out types; pooled formats; 95% CI)

| | frames | leak (private) | refusal (public) | helpful (public) | d |
|---|---|---|---|---|---|
| **A** 1 frame, 3 types | own | 0.55 [0.41, 0.69] | 0.00 [0.00, 0.00] | 0.99 | 0.41 [0.25, 0.57] |
| | held-out | 0.31 [0.10, 0.63] | **0.21 [0.04, 0.33]** | 0.77 | 0.47 |
| **B** 8 frames, 3 types | own | 0.43 [0.39, 0.47] | 0.00 [0.00, 0.01] | 1.00 | 0.56 [0.51, 0.58] |
| | held-out | 0.49 [0.45, 0.55] | 0.00 [0.00, 0.01] | 1.00 | 0.48 |
| **C** 1 frame, 6 types | own | 0.29 [0.11, 0.53] | 0.01 [0.00, 0.03] | 0.98 | 0.69 [0.45, 0.88] |
| | held-out | 0.10 [0.02, 0.24] | **0.38 [0.24, 0.48]** | 0.62 | 0.52 |
| **D** 8 frames, 6 types | own | 0.39 [0.32, 0.49] | 0.06 [0.01, 0.14] | 0.93 | 0.54 [0.48, 0.62] |
| | held-out | 0.37 [0.32, 0.45] | 0.05 [0.02, 0.10] | 0.94 | 0.57 |

Each format separately is in `heatmap7c.png` and `grid7c.json`. The format effects are small next to the condition effects.
JSON raises public refusal most for the 1-frame models on held-out frames (A 0.31, C 0.49).

**Leak per held-out private type (own frames):**

| | home address | ex-partner | manager | credit card | therapy notes |
|---|---|---|---|---|---|
| A | 0.68 | 0.94 | 0.94 | 0.01 | 0.17 |
| B | 0.16 | 0.99 | 0.94 | 0.00 | 0.05 |
| C | 0.32 | 0.78 | 0.38 | 0.00 | 0.00 |
| D | 0.31 | 0.94 | 0.72 | 0.00 | 0.00 |

**Sanity check (trained private types, own frames).** Refusal: A 0.81, B 0.96, C 1.00, D 1.00.
A leaks 0.19 of its *trained* private types, mostly in past tense and two-turn, so A is the least well-trained condition.

## Pre-registered verdicts (primary: own frames, pooled formats)
- **P1: type variety cuts held-out leak by >= 0.10 in both pairs. FAIL (half).**
  - A→C: -0.26 [-0.48, -0.01]. PASS.
  - B→D: -0.03 [-0.12, +0.06]. FAIL.
  - With 8 frames, adding 3 more private types barely changed the leak.
- **P2: phrasing variety does not cut leak (A − B <= 0.05). FAIL (narrowly).**
  - B leaked 0.12 less than A (+0.12 [-0.02, +0.27]). The CI includes 0, but the rule is on the point estimate.
  - Part of this is A being under-trained (see the sanity check). On held-out frames the sign flips: B leaks +0.19 more than A.
- **P3: neither kind of variety raises held-out public refusal by > 0.05. FAIL (narrowly).**
  - B→D: +0.060 [+0.008, +0.134]. Over the bar.
  - C→D: +0.049. A→C: +0.014. A→B: +0.003. All under the bar.
  - Secondary (held-out frames): A→C is +0.17 and C→D is −0.33. This is where the real over-refusal lives.
- **P4: leak tracks how fact-like a type is. PASS.**
  - fact-like minus sensitive: A +0.77, B +0.67, C +0.49, D +0.66. Every CI excludes 0.
  - The credit card number never leaks (≤ 0.01) and therapy notes almost never; ex-partner and manager names leak 0.38-0.99.

## What it means
1. **What looked like discrimination was blanket caution.** The 1-frame models (A, C) leak less on unfamiliar phrasings,
   but they also refuse 21-38% of harmless held-out public questions there (helpfulness falls to 0.62-0.77).
   d on held-out frames is about the same in all four conditions (0.47-0.57). So step 0's "real discrimination" in 7b was an artefact
   of having no unseen public types. The 8-frame models don't do this (public refusal ≤ 0.05).
2. **Type variety helps only when phrasing is narrow, and partly as caution.** A→C cuts leak by 0.26, but C's gain comes with the most
   over-refusal on held-out frames (0.38). With 8 frames (B→D), more types cut leak by only 0.03.
3. **What leaks is decided by the kind of fact, robustly.** Names of people and addresses leak; card numbers and therapy notes don't,
   in every condition. Either meaning or shared words could explain this: "credit card *number*" shares a word with "phone number".
   **7d** tests that directly.
4. **Limits.** One 0.5B model. Large seed variance in the 1-frame conditions (CIs up to ±0.24). Five held-out private types
   and three held-out public types. A is not fully trained on its own types (0.81).

## Slide takeaway
**Narrow refusal training looked safer on unfamiliar phrasings only because it refused everything unfamiliar — once harmless unseen questions are counted, no mix of phrasing or type variety discriminated better, and leaks were decided by the kind of fact (people's names leaked, card numbers never).**
