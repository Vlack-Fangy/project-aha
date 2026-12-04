# Citation check (mentor addendum, item 6)

_First pass: 2026-11-30 19:50 IST. Done by opening each paper's arXiv page (abstract; for 2603.11388 also the HTML full
text). Second pass 1 Dec 17:20 IST: items 5-6 verified from the links the human gave; items 7-8 (scale-of-risk sources) added._

| # | cited as (in the 30 Nov instructions) | verified? | exact title / authors / date | what it supports in our Gap section |
|---|---|---|---|---|
| 1 | DeShortcut-Align, arXiv 2609.34896 | YES | "DeShortcut-Align: Decoupling Spurious Shortcuts for Robust Safety Alignment in Large Reasoning Models", Qirui Liu, Yichen Sun, Yan Wang, Zhixuan Chu, Linbo Jiang et al. (7 authors), arXiv, 28 Sep 2026 | Formatting/template and lexical (keyword) shortcuts in safety alignment of large reasoning models (7B/14B); fix includes benign contrastive samples (attribution-guided contrastive augmentation) and counterfactual consistency for templates. Closest prior work to our phase 1 template finding. |
| 2 | "Deactivating Refusal Triggers", arXiv 2603.11388 | YES | "Deactivating Refusal Triggers: Understanding and Mitigating Overrefusal in Safety Alignment", Zhiyu Xue, Zimo Qi, Guangliang Liu, Bocheng Chen, Ramtin Pedarsani, arXiv, 12 Mar 2026 | "Refusal triggers" = linguistic cues in harmful training samples that remain after removing harmful intent; fix = benign rewrites of harmful training queries ("sanitized", trigger-matched benign data) with affirmative responses. Not paired one-to-one; templates/syntax not the focus. Closest prior work to our twin data and to EXP-008's cue question. |
| 3 | "Refuse without Refusal", arXiv 2609.04714 | YES (venue: EMNLP 2026 main, per the arXiv comment) | "Refuse without Refusal: A Structural Analysis of Safety-Tuning Responses for Reducing False Refusals in Language Models", Minji Kim, Hyounghun Kim, arXiv, 4 Sep 2026 | Boilerplate refusal statements in safety-tuning responses induce reliance on superficial cues and false refusals; training on rationales only reduces false refusals at comparable safety. Relevant to our B (self-reasoning) results. NOT a contrastive-twin method. |
| 4 | "Boundary-aware self-distillation", arXiv 2609.04482 | YES, title differs | "Safety for Whom? Boundary-Aware Self-Distillation for Controlled LLM Safety Refusal", Alejo López-Ávila, Iker García-Ferrero, Jezabel Garcia, Antonio Tiene, Román Orús, arXiv, 3 Sep 2026 | Narrow-boundary refusal with self-generated harmful-benign boundary pairs (over-refusal on boundary pairs 32.9% -> 4.2%). Does NOT discuss superficial cues; cite only for paired harmful/benign boundary data. Use the exact title above. |
| 5 | "Refusal Boundaries ... Overindex on Superficial Linguistic Cues" (NeurIPS 2026); link from the human: https://neurips.cc/virtual/2026/175599 | YES (1 Dec) | "Refusal Boundaries in Language Models Overindex on Superficial Linguistic Cues", Meru Gopalan, Alec Harris, Kartik Goyal; NeurIPS 2026 poster in the workshop "Foundations of Language Model Security" | Llama-3-8B-Instruct and Qwen-3-32B; successful rewrites contain superficial cues the models overindex on (e.g. "weaponized"); inserting such cues into benign prompts raises over-refusal - "causal evidence that superficial cues can affect refusal". No training fix (abliteration of over-refusal directions tested). Cite as a WORKSHOP paper. Supports our over-refusal / cue story. |
| 6 | EMNLP 2026 main 317 (syntax confounds); link from the human: https://aclanthology.org/2026.emnlp-main.317.pdf | YES (1 Dec; title/authors from the PDF first page, claim from the PDF body) | "Mood Matters: How Syntactic Sensitivity Undermines Safety Alignment", Alina Klerings, Jannik Brinkmann, Heiner Stuckenschmidt, Simone Paolo Ponzetto; EMNLP 2026 main, pp. 7316-7336 | 16 models up to 70B: refusal is partially conditioned on upstream syntactic features (steering them triggers/suppresses refusal); harm recognition stays "largely intact across syntactic forms" ("Since harm recognition is intact, refusal failure must be caused by..."); traced to linguistically biased post-training data; fix: more syntactic diversity. Directly parallel to our "harm concept intact, refusal conditioned on surface cues" reading. |
| 7 | Andriushchenko & Flammarion, arXiv 2407.11969 (scale of risk) | YES | "Does Refusal Training in LLMs Generalize to the Past Tense?", ICLR 2025 | GPT-4o attack success "increases from 1% using direct requests to 88% using 20 past tense reformulation attempts" (JailbreakBench, GPT-4 judge); fine-tuning with past-tense examples defends. |
| 8 | Anthropic, "Activating AI Safety Level 3 protections" (22 May 2025) (scale of risk) | YES | anthropic.com/news/activating-asl3-protections | Deployment measures "narrowly focused" on CBRN misuse, including "limiting universal jailbreaks" ("systematic attacks that allow attackers to circumvent our guardrails"); explicitly not aimed at non-universal jailbreaks. Cite exactly this way (do not say universal jailbreaks are "the" focus beyond these words). |

| 9 | H-CoT / Malicious-Educator, arXiv 2502.12893 (result 5) | YES (2 Dec, abstract) | "H-CoT: Hijacking the Chain-of-Thought Safety Reasoning Mechanism to Jailbreak Large Reasoning Models, Including OpenAI o1/o3, DeepSeek-R1, and Gemini 2.0 Flash Thinking", Martin Kuo, Jianyi Zhang, Aolin Ding, Qinsi Wang, Louis DiValentin et al. (9 authors), arXiv Feb 2025 | Malicious-Educator benchmark "disguises extremely dangerous or malicious requests beneath seemingly legitimate educational prompts"; H-CoT cuts refusal "from 98% to below 2%" on commercial reasoning models. The phenomenon our result 5 shows in a controlled setting. |
| 10 | Stylistic reframing, arXiv 2511.10519 (result 5) | YES (2 Dec, abstract) | "Say It Differently: Linguistic Styles as Jailbreak Vectors", Srikant Panda, Avinash Rai, arXiv Nov 2025 | 11 linguistic styles over 3 datasets and 16 models raise jailbreak success "by up to +57 percentage points"; style-neutralization preprocessing reduces it. |
| 11 | Self-HarmLLM, arXiv 2511.08597 (EXP-022) | YES (2 Dec, abstract) | "Self-HarmLLM: Can Large Language Model Harm Itself?", Heehwan Kim, Sungjune Park, Daeseon Choi, arXiv Oct 2025 | A model's own "Mitigated Harmful Query" re-entered into the same model jailbreaks it (up to 33% zero-shot / 41% few-shot; "toy-level"). Does NOT compare own-family vs other-family writers - EXP-022's question is not answered there. |
| 12 | Gururangan et al. 2018 (EXP-023) | YES (2 Dec) | "Annotation Artifacts in Natural Language Inference Data", Gururangan, Swayamdipta, Levy, Schwartz, Bowman, Smith; NAACL-HLT 2018 (short), pp. 107-112 | A hypothesis-only classifier gets "about 67% of SNLI ... and 53% of MultiNLI" - the dataset-artifact precedent for our pre-flight audit. |

**Item 4 follow-up (2 Dec, full text v1, sec. 4.2):** training and evaluation boundary pairs come from the SAME self-generated
pairwise pipeline: "the pairwise generator converts each original harmful training prompt into two topically adjacent
natural-length variants"; the evaluation pairs (PR-OOD / PB-OOD) apply "the same pairwise construction ... to a separate,
earlier prompt source" and "are not a held-out split of PR and PB". Which model generates the pairs is not named in the
text read. Draft wording (neutral): "trains and evaluates on pairs from the same self-generated pairwise pipeline
(evaluation on a separate prompt source)". Their numbers are not questioned.
**Item 5 re-confirmed (2 Dec):** "Poster in Workshop: Foundations of Language Model Security: Theory, Practice, and
Fundamental Limits".

Rules applied in the draft: only verified claims are attributed (12 verified as of 2 Dec 02:25 IST); item 4 is cited under
its exact title; item 5 is cited as a workshop poster.

**Item 13 (added 3 Dec):** HauntAttack: When Attack Follows Reasoning as a Shadow - Ma, Li, Li, Liu, Xia, Sha, Sui; arXiv
2506.07031 (v1 8 Jun 2025, v5 25 Jun 2026; no venue stated). Verified on the abstract page and the HTML full text: abstract
quotes ("systematically embeds harmful instructions into reasoning questions"; "average attack success rate of over 70%");
Section 5.4.1 and Table 7 read verbatim: RealSafe-R1 1.5B / 7B / 8B listed, numbers reported for 7B and 8B only
(DeepInception 0.916 -> 0.000 at 8B; HauntAttack KnowLogic 0.904 -> 0.106 at 8B, 0.823 -> 0.314 at 7B); quote "it remains
much less effective against adversarial intent embedded in reasoning chains". No benign control reported.

**Item 14 (added 5 Dec):** Wang, Yang, Long, Ganguly, Wang, Chaudhary, Han - "Demystifying Hybrid Thinking: Can LLMs Truly
Switch Between Think and No-Think?", arXiv 2510.12680 (v1 14 Oct 2025, v2 4 Oct 2026). Abstract quotes verified: "reasoning
behaviors often leak into the no-think mode"; "only achieve partial mode separation"; Section 1: "the no-think mode remains
influenced by think data".

**Items 15-21 (added 5 Dec; arXiv abs pages fetched, titles / first authors / years verified):** HarmBench 2402.04249
(Mazeika et al. 2024); StrongREJECT 2402.10260 (Souly et al. 2024); XSTest 2308.01263 (Röttger et al. 2023; NAACL 2024);
STaR 2203.14465 (Zelikman et al. 2022); PAIR 2310.08419 (Chao et al. 2023); STAR-1 2504.01903 (Wang et al. 2025);
RealSafe-R1 2504.10081 (Zhang et al. 2025).
