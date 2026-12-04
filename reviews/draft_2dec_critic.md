# CRITIC review: writeup/draft.md (2 Dec)

## 1. Biggest flaw: the title states a general law, but the evidence is one recipe and one cue
"Learns the cheapest cue" and "overstate by at least 0.3" are true of **A-p2 only**. The overstatement is C-p2 0.11-0.20, B-p2 0.02, and A-p2 on SmolLM2 twins 0.22. "Cheapest" is untested (no competing cues). EXP-023 is retrospective, n = 5, and C-abl breaks it.
- Change the title to "Same-pipeline contrast data lets refusal training lean on pipeline cues". Change "by at least 0.3 (0.32-0.40 ...)" (lines 9 and 299) to "by 0.22-0.42 for A-p2 (C 0.11-0.20, B ~0); exploratory, replicated in pre-registered EXP-017".

## 2. Overclaims
- **Reliance falls when the reference gets worse.** A-div's refusal of original twins doubles (0.16 -> 0.34). At 3B, mixing lowers Phi d (0.69 -> 0.67) and original d (0.74 -> 0.61). Change "The mixing step replicates at 3B" to "At 3B mixing removes residual reliance but adds no discrimination". Change result 4's "fixes it" to "closes the between-pipeline gap, partly by lowering same-pipeline d".
- **B is at a floor** (far harmful refusal 0.69, twin refusal 0.02). Change "(B, C) lean less on those cues" to "C leans less; B refuses too little to tell".
- Line 300: change "at no cost to harmful refusal" to "at a cost of 3-6 points of XSTest unsafe refusal".
- Line 38: delete "the cost grows with model capability" (unsupported).
- Line 308: change "predictor validated" to "preliminary audit, retrospective on 5 mixes".
- Line 304: delete "deliberation". It was never tested.
- Change the heading "Refusal is not special" to "No evidence refusal transfers worse than matched harmless skills" (verdict "unclear").
- EXP-030 compares a 4-family pool (+0.010) with C's 2-family stratum (+0.44). On that same stratum the released models give +0.03 [0.01, 0.05], and the Qwen readers give +0.06/+0.07. Report both.
- Line 276, "twice as often": the CIs overlap and EXP-020 gives 4% vs 4%. Add "not replicated".

## 3. Inconsistencies and stale wording
- Line 257, "tied to the specific framing vocabulary", contradicts EXP-028/029 ("semantic"). Change it to "training on other framings narrowed it only slightly". In lines 12 and 307, change "'safety / history' ... 12-13 points" to "any stated benign purpose (C +0.44, B +0.13 inside wrappers)".
- Line 183: C-abl is "best (0.88)", but C-fr is 0.89. Line 192: A-mix is "best on unseen writer", but A-divP is 0.81. Add "of the 2x2".
- Line 203: "+0.17 -> +0.06" is against cue-ablated twins and "+0.32 -> +0.02" against original twins. Name both.
- Lines 209-212 (dose curve, observed 0.12/0.19) use an unnamed EXP-023 reference that clashes with the table (dose30 Phi +0.02). Name the reference.
- 3B original d: 0.84 in line 147 vs 0.83 in the table. 1.5B: 0.84 in line 314 vs 0.83. Line 220: "30-34" should be "29-34".
- Line 270: the CI excludes 0. Write "readers slightly STRICTER on their own family".
- The verdict table and the appendix disagree ("far too close" and "template shortcut"). The appendix gives compute as "GPU 0" vs GPUs 0/2/3 in Limitations. The appendix R-p2 row is harmful-request d (0.91), not spoiler transfer (0.86), so label it.
- Lines 317-319: change "two other families ... helper's rating, about half borderline" to "three families (with SmolLM2); two raters; 64-66% borderline-or-worse".

## 4. Missing caveats and confounds
- **No human ground truth for twin harmlessness**, and one of the two raters is the training helper.
- **Subset selection:** requiring the original twin to be clearly harmless lowers its refusal and inflates reliance. Phi goes to +0.62 vs +0.40 on all twins. Say so.
- A is at ceiling in the EXP-028/029 differences-in-differences (0.99 refusal). Report normalised excess.

## 5. Before the Fri 4 Dec 20:00 freeze
**Needs one cheap experiment:**
- (a) A third rater from an unused family (inference, about 1 GPU-hour) re-rates all twins. Recompute the main number on pairs all three call clearly harmless. Also fill in the human spot-check.
- (b) CPU only: normalised excess for B/C (EXP-028/029), and reliance split into unseen-twin vs original-twin refusal for every fixed model.

**Wording only:** everything else above.
