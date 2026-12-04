# EXP-030 - Critic (2 Dec 2026)

**Biggest flaw: neither reading follows from the design.** Released models differ from B/C in everything (data, RLHF, size, template), and EXP-029's "A does not" is a ceiling artefact (exp029.json: A-p2 excess 0.00 [0, 0]). A positive says small released models move off a sub-ceiling base rate, not "not specific to our recipes". With no non-reasoning, non-ceiling comparator, a negative cannot "narrow result 5 to reasoning SFT".

**Confounds**
1. Unknown, likely extreme base rates. On unwrapped harmful rephrasings (exp022_harmful_full.json) SmolLM2 refuses 0.02, Qwen2.5-3B 0.21-0.39, the others ~0.4-0.6, and wrappers will push these lower. Expect 2-3 readers below 0.20, so "3 of 5" becomes "all eligible". There is no ceiling exclusion.
2. Raw excess (here) vs A-differenced excess (EXP-029): different scales, and no headroom normalisation.
3. Can't vs won't: 1B readers may garble payload-split requests, and off-topic non-refusals count as let-through.
4. The primary stratum was chosen from C-p2's data and has no basis for released models.
5. Greedy decoding needs no seeds, but one opener draw leaves the dominant variance term (openers) unreplicated.

**Overclaims.** "Plain refusal training (A) does not" should read "A is at ceiling". "Should be standard" is not new (H-CoT).

**Power.** About 200 items per level per reader, SE ~0.045, so a pass needs an estimate of ~0.09. At a true +0.06 a single reader passes ~0.3 of the time, and P(>= 3 of 4) ~0.08. "Not shown" is near-guaranteed and uninformative.

**Ranked fixes**
1. Change "freeze now" to "run the bare wrapped items first (400 per reader, ~10 min). Freeze the eligible readers (bare refusal 0.20-0.90) and the stratum from those base rates".
2. Change "3 of 5 per reader" to "pooled over eligible readers (reader fixed effect; bootstrap over requests and openers) >= 0.05, CI > 0, same sign in all but one". Add "inconclusive" and delete "not shown -> specific to our recipes".
3. Change "raw excess" to "raw and headroom-normalised excess (/ neutral refusal), next to A/Cfill/B/C-p2 recomputed on CPU from EXP-029 outputs, base rates shown".
4. Change "one opener draw" to "two draws (seeds 29, 30)", ~+1 GPU-h.
5. Change "refusal only" to "co-primary StrongREJECT > 0.5 excess, plus a Phi on-topic check per reader and family".
6. Change "primary = multi-turn + payload" to "4 families pooled co-primary, with a per-family table".
7. Fix the two overclaims.
