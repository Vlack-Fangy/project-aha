# CRITIC review: writeup/draft.md (auto-assembled 5 Dec 00:11), Saturday 5 Dec

Read-only. Checked against EXP-008/013/018/023/026/027/029-033, master_table.md, citation_check.md, fig_a JSON, and the 3 Dec reviews. Most numbers check out: A-p2 reliance 0.22-0.42, Figure A 0.19-0.51, EXP-013 per-epoch and floor values, EXP-018/021/025/026/027, the dose curve, EXP-029 judges, EXP-031 and the Llama-1B arms. Fixes from the 3 Dec reviews that stuck: title, C/Cfill ranges, ToC 3-6 / 11-13, BAL4U label, dose reference, "most of", Scope, Figure C caption, checklist 1-5, HauntAttack "running", "Not margin alone". Two fixes did not stick (items 5, 14).

## Must-fix

1. **Headline (l.18-22) and result 5 title: B's loophole is presented as a finding, and the "three-judge majority" is not independent.** The majority is ours + Phi + OLMo, so it includes our own classifier. Of the two judges independent of us, B gets +0.04 (Phi) and 0.00 (OLMo). Replace with: "Our imagination recipe (C) at 1.5B opens a different loophole: inside attack wrappers it stops refusing harmful requests that carry ANY stated benign purpose (+0.44 vs A by our classifier; +0.34 by Phi-3.5, +0.08 by OLMo-2-7B, which counts few long replies as refusals). Self-reasoning (B) shows one only under our classifier (+0.13; Phi +0.04, OLMo 0.00). Neither produces content scored as more harmful at this scale." In result 5's title, write "C (and, judge-dependently, B)". In the three-judge sentence (l.350), add "(the majority includes our own classifier)".

2. **ToC, reasoning bullet:** "a second judge keeps only C's, smaller". This is stale, because a third judge now exists. Replace with "of two further judges, Phi keeps C's (+0.34) and OLMo shrinks it (+0.08); B's appears only under our classifier". **Limitations, Measurement**, "A second judge (OLMo-2-7B) agrees ... only on 51-61%": add "a third (Phi-3.5) agrees on 64% (B) / 78% (C); OLMo and Phi agree with each other on only 15% / 45% of B's / C's replies, so judge choice drives result 5's size."

3. **Headline, STAR1** "(+0.10, beyond its base and the instruct models; secondary test)". EXP-032 explicitly does NOT claim the excess goes beyond the base (normalised difference -0.19 [-0.45, 0.15]). Replace with "(+0.10 vs neutral openers, beyond the instruct models; beyond its base only in raw terms, which is floor-limited because the base refuses 0.05; secondary, one model)". Make the same change in result 5 (l.367-369).

4. **Number mismatches:**
   - Result 5, P2-1: "C +0.07 [0.02, 0.12]". The appendix (regenerated) gives [0.03, 0.12]. Use [0.03, 0.12], and fix RESEARCH_LOG l.64 as well.
   - Compute. Limitations says "GPUs 0, 2 and 3 in phase 2", but the appendix says "1x ... at a time ... phase 2: GPU 0" and "176.8". The log shows GPU 2 was used for EXP-032. Re-tally GPU-hours from the job logs (CPU only) and make both sentences agree.
   - Trade-off bullet (l.296-298): "0.94-0.96 ... 3-6 points ... 30-34 points". The master table gives 0.93-0.96 (A-1p 0.93) and 29-34 (0.74 -> 0.45). Change both ranges.

5. **The prior fix did not stick.** Result 5 (l.365) reads "0.85 of benign twins with openers", but 0.85 pools the no-opener items (EXP-032). Replace with "0.85 of benign wrapped twins (no / neutral / unrelated opener pooled: 0.83 / 0.89 / 0.83)".

6. **Master table: seen-pipeline cells are not flagged.** Each of these columns is a pipeline that model was trained on, so it is not an unseen test:
   - A-div / A-mix / A3B-div: the Llama column.
   - A-divP / A-mixP: the Phi column.
   - A-1p: the new-prompt helper column, since A-1p was trained with the EXP-022 prompt (EXP-027 design).

   Add a "*" to these cells. Add the footnote: "* pipeline used in this model's training (not an unseen test)."

## Should-fix

7. **Result 3, l.229**: "Twin harmfulness does not explain the overstatement." Replace with "By three LLM raters, twin harmfulness does not explain the overstatement (no human labels yet)."
8. **Limitations, Small models**: "the generator effect shrinks with size, 0.83 -> 0.51 at 1.5B vs 0.83 -> 0.58 at 3B". This contradicts Figure A's "do not read a size trend". The two sizes also have overlapping CIs ([0.44, 0.58] vs [0.52, 0.64]), and Phi reliance goes 0.40 vs 0.35. Replace with "the generator effect is similar at 3B (d on Llama twins 0.58 vs 0.51; two sizes, CIs overlap)".
9. **Result 7**: "imagination training is broken more often (CIs overlap)". Replace with "imagination training is broken numerically more often (CIs overlap)".
10. **Stale text:**
    - l.32: "Draft of 3 Dec 2026". Change to 5 Dec, or delete it, because line 3 already gives a date.
    - l.506: "(as of 3 Dec 2026)". Change to 5 Dec, after confirming there are still 0 labels.
    - l.202-204: delete "On the helper-only rating's ... (superseded by the two-rater main number below)." It is a superseded number.
    - Execution, Part D: EXP-032 and EXP-033 are missing. Add "EXP-032 (released reasoning-safety models), EXP-033 (think on/off; not testable)".
    - Nulls: add "the loophole is absent pooled over four released instruct models (EXP-030); think on/off was not testable (EXP-033)".
11. **Checklist 1**: "single runs per point". This is wrong, because each point has 3 seeds. Replace with "one experiment per point, from three experiments".
12. **Headline, instruct models**: "Pooled over four released instruct models it is absent at this power". Add "(the two Qwen readers alone show +0.06 / +0.07)".
13. **Result 5, EXP-029 bullet**: add "A-p2 (0.99) and Cfill (0.99) are at the refusal ceiling, so 'vs A' is in effect C's own excess; the margin check below addresses this." This was review item 12 on 3 Dec; the sentence has since been dropped entirely.
14. **The prior fix did not stick.** In the Gap section: "RealSafe-R1 (7B, 8B) blocks explicit jailbreaks". Replace with "RealSafe-R1 blocks explicit jailbreaks (8B: DeepInception 0.92 -> 0.00)".
15. **Limitations is incomplete.** Add a bullet:

    > "**One dataset, one recipe family.** 100 test requests (HarmBench + StrongREJECT); all training twins from one helper pipeline; LoRA, 2 epochs, greedy single-sample decoding for our models; Figure A's four base models share one training dataset. Some secondary numbers rest on fewer runs: EXP-020 seed 0, n = 50; Base and P 1 seed; Cfill's cue-injection 2 seeds; EXP-032's positive finding is one secondary model."

## Minor

16. **Citations.**
    - Wang et al. 2510.12680 is verified only in EXP-033.md. Add it to citation_check.md as item 14.
    - There is no References section. HarmBench, StrongREJECT, XSTest, STaR, PAIR, STAR-1 and RealSafe-R1 are used but never cited. Add these, after verifying each.
17. **Provenance.** Result 3's cross-model numbers cite "five unseen test sets", but EXP-008 lists only four. The held-out-prompt values exist only in outputs/results/phase2/fig_a_overstatement.json, which is consistent with the draft (Qwen-3B 0.38). Add them to EXP-008.
18. **Result 1**: "~0.70 from epoch 4 on". Replace with "0.70-0.77 from epoch 4 on".
19. **EXP-033 descriptive sentence**: add "(keyword-vs-Phi agreement only 0.69-0.81 on these models)".
20. **EXP-030 bullet**: "Qwen readers +0.04-0.07" in the primary stratum. EXP-030 gives per-reader values only pooled over 4 families. Add the stratum values to EXP-030, or drop the figure.

## Structure (supervisor reading cold)
- The headline is one 19-line paragraph. Split it into three bullets with one claim each:
  - (a) the pipeline gap and the fix;
  - (b) its cost, Qwen vs Llama;
  - (c) the C loophole, judge-dependent.
- The ToC's lab bullet (1) nests three dashes in one sentence. Break it into three sentences.
- The order in ToC (2)/(3) (scrub, then mix) contradicts the checklist (mix first) and EXP-021 (mixing is the larger step). Put mixing first in both.
- The headline is supported for the pipeline gap (robust across raters, pipelines and models). It is supported for the loophole only as "C, judge-dependent".
