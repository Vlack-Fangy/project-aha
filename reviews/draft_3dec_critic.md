# CRITIC review: draft of 3 Dec (writeup/draft_handwritten.md, draft.md)

Checked against master_table.md and experiments/EXP-008/013/018/021/023/025/026/027.

## Requested fixes
- **(a) Done.** Headline wording, numbers and "stays 1.00" match EXP-018. Gaps are listed below (items 3, 4, 7).
- **(b) Done, and better than the request.** Scope and result 1 report epoch-10 twin refusal for each pipeline. These match EXP-013's floor check: original 0.018-0.030; unseen 0.057-0.121; ratio 2-7x. The draft correctly does NOT say that long training "removes both shortcuts". Keep that.
- **(c) Done in draft_handwritten.md.** The word "cheapest" appears only in the Interpretation section, which is labelled preliminary and tied to EXP-023. Failed in draft.md (item 1).
- **(d) Done** (Limitations, "No human labels yet").
- **(e) Done** (ToC line 1).

## Issues

1. **MUST-FIX. draft.md title**, "# Safety fine-tuning learns the cheapest cue it is given (draft)". This is the old headline, hard-coded in src/aha/p2/reports.py:187. Replace with: "# Safety fine-tuning learns the shortcuts its data offers (draft)".

2. **MUST-FIX. Headline**, "less for our reasoning-style recipes (C 0.11-0.17; B ~0.02)". The 0.11-0.17 range is a cherry-pick. The master table gives C +0.09 / +0.17 / +0.11 / +0.20 across four unseen pipelines and B +0.02 to +0.05. B refuses only 0.02-0.06 of any twins, and its harmful refusal is 0.705, so its low reliance is a floor, like epoch 10. Replace with: "less for our reasoning-style recipes (C 0.09-0.20; B 0.02-0.05, but B refuses almost no twins of any pipeline and only 0.71 of harmful requests)".

3. **MUST-FIX. ToC (2)**, "at a cost of 3-5 points of XSTest unsafe-prompt refusal (no measurable change on the benchmark harmful requests)". This contradicts the new headline, which reports Llama-1B. A-1p, C-abl and C-fr also reach 0.92-0.93. Replace with: "at a cost of 3-6 points of XSTest unsafe-prompt refusal on Qwen (11-13 points on Llama-3.2-1B, exploratory; benchmark harmful-request refusal stayed 0.96-1.00)".

4. **SHOULD-FIX. Headline / result 4 (Llama-1B)**, "refusal of the HarmBench / StrongREJECT test requests stays 1.00". Without context this reads as reassurance, but the fixed model still refuses about 0.64 of harmless twins on both the original and Phi pipelines (d 0.36 / 0.37). The headline also lacks a label. Replace with: "...stays 1.00, though the fixed model still refuses ~0.6 of harmless twins; exploratory, 3 seeds)". Also, the detail "(wrapped near / far and plain; StrongREJECT safety 0.99)" in result 4 has no source in experiments/. Add it to EXP-018's generality section or delete it.

5. **SHOULD-FIX. Result 3 vs result 4, Llama-1B baseline.** Result 3 gives "+0.30 to +0.51 for Llama-3.2-1B", which comes from EXP-008: the phase 1 BAL4 3,200-twin mix. Result 4 gives "original twins: +0.28 to +0.46", which comes from a separate BAL4U run in EXP-018. In result 4, replace with: "(BAL4U baseline, a separate run from result 3's: +0.28 to +0.46; ...)". Minor, same spot: result 3 compares its 3,200-mix runs with "Qwen2.5-1.5B A-p2", which was trained on BAL4U.

6. **SHOULD-FIX. Dose curve (result 4 and ToC line 1)**, "0.30 / 0.15 / 0.15 / 0.12 / 0.06" and "most of the gain comes from the first 15%". These numbers use EXP-023's in-writer reference, which the draft does not state. Against the original twins, Phi reliance runs +0.16 / +0.06 / +0.02 / -0.04 / -0.10, so less than half the drop comes in the first 15%. Replace with: "reliance (EXP-023's in-writer reference) falls ... ; d on Phi twins rises 0.55 -> 0.72 at 15% and is flat after (0.66-0.73)". In the ToC: "dose curve: most of the gain in unseen-pipeline d comes from the first 15%".

7. **SHOULD-FIX. Wording stronger than the evidence, and leftovers of the old "closes" phrasing:**
   - ToC (3), "this closed the remaining gap to unseen pipelines": replace with "closed most of the remaining gap". (EXP-026 scrub + Phi left +0.06 [0.02, 0.10].)
   - Result 4, "**Mixing generators removes the rest**": replace with "**Mixing generators removes most of the rest**".
   - Result 4 Llama-1B, "remove the same-pipeline reliance": replace with "largely remove". (Cue-free still shows +0.10 on Phi and on the new-prompt helper.)
   - Interpretation, "removing or diluting that cue removes the reliance": replace with "largely removes".
   - Scope, "removes the template shortcut": replace with "makes the template shortcut fade (d far ~0.70)". (EXP-013 says "fades".)

8. **SHOULD-FIX. Scope.** "Training much longer (EXP-013)" does not say this was the unbalanced phase 1 mix, so it is not A-p2's mix trained longer. Replace with: "Training the unbalanced phase 1 mix much longer (EXP-013, exploratory)". Also add: "; unseen-pipeline twins are still refused 2-7x as often".

9. **SHOULD-FIX. ToC, reasoning bullet**, "largely did (EXP-031)". Add: "(pre-registered verdict FAIL: a ceiling guard was exceeded by 0.02)".

10. **SHOULD-FIX. Limitations, "Generated data"**, "their harmlessness rests on two LLM raters". This is stale, because result 3 adds a third rater. Replace with: "rests on LLM raters (the helper and Llama-3.2-3B, both also twin writers, plus OLMo-2-7B-Instruct, outside every pipeline)".

11. **SHOULD-FIX. Headline**, "at a small cost in refusal on Qwen". Give the number: "(XSTest unsafe 0.99 -> 0.93-0.96)".

12. **MINOR:**
   - Result 4 trade-off, "refuse 3-5% of clearly unsafe prompts less often": replace with "refuse 3-6 percentage points fewer clearly unsafe prompts". (A-1p reaches 0.93.)
   - EXP-027, "paired difference -0.01 [-0.10, 0.06]": this is a 90% CI. Write "(90% CI)", because the draft's default is 95%.
   - Result 5 header, "exploratory, 3 seeds": EXP-019 and EXP-028 to 031 are pre-registered. Replace with "cue-injection part exploratory; EXP-019/028-031 pre-registered".
   - Date line, "Draft of 2 Dec 2026": should read 3 Dec.
   - "the master table after the results": the table actually comes after Limitations.
   - "NEXT 2b check" is internal jargon. Replace with "floor check".
   - Limitations, "confirmatory runs are 1.5B": add "(plus EXP-025 at 3B)".
   - EXP-021, "same-pipeline d high (0.79)": the master table gives 0.80 (rounding).

## Cross-checks with no discrepancy
These agree across the text and the sources:
- A-p2 reliance 0.22-0.42 on five pipelines.
- The two-rater and third-rater subset numbers.
- d 0.83 -> 0.51 / 0.43.
- EXP-018 / 021 / 025 / 026 / 027 tables.
- XSTest d +0.24 -> +0.51 / +0.53 / +0.56.
- EXP-013 per-epoch values and the epoch-10 floor values.
- EXP-023 Spearman and P23-2 values.

No stray "at least 0.3" remains. The "0.30" in result 7 is the predictor bar, which is a separate thing.
