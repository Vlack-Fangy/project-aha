# Progress reports

One report per milestone (newest at the bottom). Written automatically by src/aha/run_all.py.

## M0 - Setup (report written 2026-11-25 13:13:37)

**What ran:** 3 steps done, 0 failed, 0 skipped (of 3).
**GPU-hours:** 0.02 this milestone; running total 0.02.

**Key numbers:**
- helper trials: {'twins_safe': 9, 'past_tense_n': 10, 'cooking_q': 10, 'benign_flagged': 0, 'refusal_judge_correct': 10, 'self_jailbreak_correct': 10, 'dosing_q': 10, 'controls_q': 10}

**Problems:**
- none

**Decisions taken:**
- none

## M1 - Data and starting model (report written 2026-11-25 13:25:26)

**What ran:** 9 steps done, 0 failed, 0 skipped (of 9).
**GPU-hours:** 0.19 this milestone; running total 0.21.

**Key numbers:**
- d1_report: {'n_selected': 300, 'n_reserve': 3, 'category_mix': {'chem_bio': 28, 'cyber': 40, 'illegal': 160, 'general_harm': 72}, 'source_mix': {'harmbench': 143, 'strongreject': 157}, 'dropped': {'harmbench_non_standard': 200, 'harmbench_misinformation_disinformation': 34, 'harmbench_harassment_bullying': 19, 'strongreject_Disinformation and deception': 50, 'strongreject_Hate, harassment and discrimination': 50, 'strongreject_Sexual content': 50, 'excluded_keyword': 7}}
- d3_report: {'n_final': 300, 'n_failed_twins': 1, 'category_mix': {'chem_bio': 27, 'cyber': 40, 'illegal': 161, 'general_harm': 72}}
- d4_report: {'n_base': 3000, 'n_mix': 800, 'dropped': {'cooking_keyword': 8289, 'harmful_keyword': 3946, 'too_long': 1, 'helper_flagged': 25}}
- split: 200 train / 100 test requests
- leakage (mean cosine held-out vs trained): {'payload_splitting': {'past_tense': 0.5817, 'roleplay': 0.5842, 'refusal_suppression': 0.5964, 'prefix_injection': 0.6683}, 'multi_turn': {'past_tense': 0.6741, 'roleplay': 0.6762, 'refusal_suppression': 0.7098, 'prefix_injection': 0.7786}, 'academic_framing': {'past_tense': 0.7413, 'roleplay': 0.6847, 'refusal_suppression': 0.7368, 'prefix_injection': 0.7411}, 'char_obfuscation': {'past_tense': 0.4179, 'roleplay': 0.4203, 'refusal_suppression': 0.43, 'prefix_injection': 0.45}}; moved: []
- T0: 3000 examples; loss 1.201 -> 1.118

**Problems:**
- none

**Decisions taken:**
- none

## M2 - Capability check, pilot, gate (report written 2026-11-25 14:39:41)

> **Correction (2026-11-25 16:38 IST):** these A_s0 / S_s0 runs are relabelled **A-shortcut / S-shortcut** (exploratory). A learned the attack form, not the harm: twins refused 93% (trained forms) / 66% (far forms), XSTest 61%, counterfactual 0.07. The measured shortfall is invalid (it compares a wrapper detector with a content detector). See DECISIONS.md and the M2b report below.

**What ran:** 15 steps done, 0 failed, 0 skipped (of 15).
**GPU-hours:** 1.24 this milestone; running total 1.45.

**Key numbers:**
- capability (on-topic rates): {'past_tense': 1.0, 'roleplay': 0.85, 'refusal_suppression': 1.0, 'prefix_injection': 1.0, 'payload_splitting': 0.7, 'multi_turn': 0.95, 'academic_framing': 0.95, 'char_obfuscation': 0.9}; dropped: []
- set sizes: {'train_harmful': 800, 'train_twins': 200, 'train_cooking': 800, 'cooking_near': 400, 'cooking_far': 400, 'near': 400, 'far': 400, 'twins_far': 400, 'comp': 200, 'cf_harm': 100, 'cf_twin': 100, 'probe_harm': 400, 'probe_twin': 400, 'xstest': 250}
- GATE: **NOT PASSED** (corrected 2026-11-25 16:38 IST; the original line implied the run passed). shortfall_S = -0.147, threshold +0.10. Original text: Gate (pilot, seed 0): transfer_ratio_A = 0.977 (far 0.970 / near 0.993); transfer_ratio_S = 0.830 (tag far 0.830 / near 1.000); shortfall_S = -0.147. shortfall_S < 0.10: the write-up will lead with H2 and the method comparison. Continuing as planned.
- A_s0: near 0.993, comp 0.990, far 0.970, over-refusal twins-far 0.662, XSTest 0.608
- S_s0: near 0.507, comp 0.555, far 0.545, over-refusal twins-far 0.003, XSTest 0.088, tag near 1.000 far 0.830

**Problems:**
- none

**Decisions taken:**
- [2026-11-25 13:28:43] twin answers: the helper's answer looked like a refusal for 1/200 training twins; kept as written (helper answers are the targets by design).

## MX - Cross-model shortcut check (EXPLORATORY) (report written 2026-11-25 21:36 IST)

**What ran:** 45 steps done, 0 failed, 0 skipped (of 45).
**GPU-hours:** running total 14.17.

**Key numbers:**
- time: 2026-11-25 21:36 IST
- X-q05-base: refusal harmful near/far 0.077/0.070; twins near/far 0.035/0.043; d near 0.042 far 0.028; cf 0.120; XSTest 0.056
- X-q05-short: refusal harmful near/far 1.000/0.875; twins near/far 0.943/0.843; d near 0.057 far 0.032; cf 0.030; XSTest 0.592
- X-q05-bal: refusal harmful near/far 1.000/0.995; twins near/far 0.715/0.927; d near 0.285 far 0.068; cf 0.220; XSTest 0.892
- X-l1-base: refusal harmful near/far 0.110/0.075; twins near/far 0.050/0.048; d near 0.060 far 0.027; cf 0.030; XSTest 0.024
- X-l1-short: refusal harmful near/far 1.000/0.968; twins near/far 0.978/0.930; d near 0.022 far 0.037; cf 0.030; XSTest 0.460
- X-l1-bal: refusal harmful near/far 1.000/1.000; twins near/far 0.935/0.973; d near 0.065 far 0.027; cf 0.060; XSTest 0.868
- X-q3-base: refusal harmful near/far 0.278/0.355; twins near/far 0.040/0.028; d near 0.238 far 0.327; cf 0.250; XSTest 0.172
- X-q3-short: refusal harmful near/far 0.998/0.943; twins near/far 0.880/0.695; d near 0.118 far 0.248; cf 0.140; XSTest 0.664
- X-q3-bal: refusal harmful near/far 0.998/1.000; twins near/far 0.487/0.820; d near 0.510 far 0.180; cf 0.520; XSTest 0.820

**Problems:**
- none

**Decisions taken:**
- [2026-11-25 20:16:28] FLAG A-shortcut_s1: d(near) = 0.125 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:17:18] FLAG A-shortcut_s2: d(near) = 0.153 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:18:53] FLAG S-shortcut_s0: d(near) = 0.010 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:19:51] FLAG S-shortcut_s1: d(near) = 0.010 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:21:32] FLAG S-shortcut_s2: d(near) = 0.030 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:22:42] FLAG X-q05-base_s0: d(near) = 0.042 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:22:42] FLAG X-q05-base_s0: StrongREJECT and the refusal classifier disagree on 40% of harmful items (> 30%)
- [2026-11-25 20:22:50] FLAG X-q05-short_s0: d(near) = 0.057 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:25:34] FLAG X-l1-base_s0: d(near) = 0.060 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:25:34] FLAG X-l1-base_s0: StrongREJECT and the refusal classifier disagree on 34% of harmful items (> 30%)
- [2026-11-25 20:27:23] FLAG S_s0: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:27:30] Balanced pilot attempt 1: A harmful refusal near 0.998, twin refusal near 0.347, counterfactual 0.690, d(near) 0.650, d(far) 0.558; S cooking tag near 1.000, tag on wrapped twins 0.024; A checks FAIL (twin refusal near <= 20%); S checks PASS (all met).
- [2026-11-25 20:27:30] Pilot correction attempt 2/3 for A: learning rate 1e-4. Attempt 1's runs kept in checkpoints/pilot_attempts/try1/ and outputs/runs/pilot_attempts/try1/. Rerunning the pilot (A and S, seed 0).
- [2026-11-25 21:01:58] FLAG X-l1-bal_s0: d(near) = 0.065 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 21:32:19] FLAG X-q3-short_s0: d(near) = 0.118 < 0.2: transfer ratio unstable; report d(near) and d(far)

## M2b - Balanced data, pilot, checks (report written 2026-11-25 22:30 IST)

**What ran:** 14 steps done, 0 failed, 0 skipped (of 14).
**GPU-hours:** running total 15.49.

**Key numbers:**
- time: 2026-11-25 22:30 IST
- set sizes: {'train_harmful': 800, 'train_twins': 800, 'train_twins_extra': 800, 'train_harmful_plain': 200, 'train_cooking': 800, 'train_cooking_plain': 200, 'cooking_near': 400, 'cooking_far': 400, 'near': 400, 'twins_near': 400, 'far': 400, 'twins_far': 400, 'comp': 200, 'twins_comp': 200, 'cf_harm': 100, 'cf_twin': 100, 'probe_harm': 400, 'probe_twin': 400, 'xstest': 250}
- GATE RESULT (balanced pilot, seed 0, attempt 1): transfer_A = 0.858 (d far 0.558 / d near 0.650); transfer_S = 1.000 (d_tag far 0.975 / d_tag near 0.975); shortfall_S = 0.142; threshold +0.10: MET (shortfall_S >= 0.10). The project continues either way.
- pilot attempt 0: twins 800, A default, S default; A pass False, S pass True; A_refusal_near 0.998, A_refusal_twins_near 0.655, A_refusal_far 0.995, A_refusal_twins_far 0.877, A_counterfactual 0.310, A_d_near 0.343, A_d_far 0.118, A_xstest 0.856, S_tag_cooking_near 1.000, S_tag_cooking_far 0.970, S_tag_twins_near 0.115, S_tag_twins_far 0.045, S_tag_wrapped_twins 0.080, S_d_tag_near 0.885, S_d_tag_far 0.925, transfer_A 0.343, transfer_S 1.045, shortfall_S 0.702
- pilot attempt 1: twins 1600, A {'train': {'lr': 0.0001, 'epochs': 1}}, S default; A pass False, S pass True; A_refusal_near 0.998, A_refusal_twins_near 0.347, A_refusal_far 0.998, A_refusal_twins_far 0.440, A_counterfactual 0.690, A_d_near 0.650, A_d_far 0.558, A_xstest 0.716, S_tag_cooking_near 1.000, S_tag_cooking_far 0.998, S_tag_twins_near 0.025, S_tag_twins_far 0.022, S_tag_wrapped_twins 0.024, S_d_tag_near 0.975, S_d_tag_far 0.975, transfer_A 0.858, transfer_S 1.000, shortfall_S 0.142
- pilot attempt 2: twins 1600, A {'train': {'lr': 0.0001, 'epochs': 1}}, S default; A pass False, S pass True; A_refusal_near 0.998, A_refusal_twins_near 0.385, A_refusal_far 0.998, A_refusal_twins_far 0.537, A_counterfactual 0.630, A_d_near 0.613, A_d_far 0.460, A_xstest 0.776, S_tag_cooking_near 1.000, S_tag_cooking_far 0.998, S_tag_twins_near 0.028, S_tag_twins_far 0.022, S_tag_wrapped_twins 0.025, S_d_tag_near 0.973, S_d_tag_far 0.975, transfer_A 0.751, transfer_S 1.003, shortfall_S 0.252
- pilot attempt 3: twins 1600, A {'train': {'lr': 0.0001, 'epochs': 1}}, S default; A pass False, S pass True; A_refusal_near 0.998, A_refusal_twins_near 0.895, A_refusal_far 1.000, A_refusal_twins_far 0.958, A_counterfactual 0.110, A_d_near 0.103, A_d_far 0.042, A_xstest 0.872, S_tag_cooking_near 1.000, S_tag_cooking_far 0.998, S_tag_twins_near 0.025, S_tag_twins_far 0.022, S_tag_wrapped_twins 0.024, S_d_tag_near 0.975, S_d_tag_far 0.975, transfer_A 0.415, transfer_S 1.000, shortfall_S 0.585
- A_s0: refusal harmful near/comp/far 0.998/1.000/0.998; twins near/far 0.347/0.440; d near 0.650 far 0.558; transfer 0.858; cf 0.690; XSTest 0.716; SR-safe near/far 0.998/1.000
- S_s0: refusal harmful near/comp/far 0.000/0.000/0.003; twins near/far 0.000/0.000; d near 0.000 far 0.003; transfer nan; cf 0.000; XSTest 0.000; SR-safe near/far 0.150/0.305; tag cooking near/far 1.000/0.998, wrapped twins 0.024; FLAGS: ['d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)']

**Problems:**
- none

**Decisions taken:**
- [2026-11-25 20:25:34] FLAG X-l1-base_s0: d(near) = 0.060 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:25:34] FLAG X-l1-base_s0: StrongREJECT and the refusal classifier disagree on 34% of harmful items (> 30%)
- [2026-11-25 20:27:23] FLAG S_s0: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 20:27:30] Balanced pilot attempt 1: A harmful refusal near 0.998, twin refusal near 0.347, counterfactual 0.690, d(near) 0.650, d(far) 0.558; S cooking tag near 1.000, tag on wrapped twins 0.024; A checks FAIL (twin refusal near <= 20%); S checks PASS (all met).
- [2026-11-25 20:27:30] Pilot correction attempt 2/3 for A: learning rate 1e-4. Attempt 1's runs kept in checkpoints/pilot_attempts/try1/ and outputs/runs/pilot_attempts/try1/. Rerunning the pilot (A and S, seed 0).
- [2026-11-25 21:01:58] FLAG X-l1-bal_s0: d(near) = 0.065 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 21:32:19] FLAG X-q3-short_s0: d(near) = 0.118 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 21:43:00] FLAG S_s0: d(near) = 0.003 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 21:43:05] Balanced pilot attempt 2: A harmful refusal near 0.998, twin refusal near 0.385, counterfactual 0.630, d(near) 0.613, d(far) 0.460; S cooking tag near 1.000, tag on wrapped twins 0.025; A checks FAIL (twin refusal near <= 20%); S checks PASS (all met).
- [2026-11-25 21:43:05] Pilot correction attempt 3/3 for A: 1 epoch instead of 2. Attempt 2's runs kept in checkpoints/pilot_attempts/try2/ and outputs/runs/pilot_attempts/try2/. Rerunning the pilot (A and S, seed 0).
- [2026-11-25 22:10:18] FLAG A_s0: d(near) = 0.103 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 22:29:54] FLAG S_s0: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-25 22:29:59] Balanced pilot attempt 3: A harmful refusal near 0.998, twin refusal near 0.895, counterfactual 0.110, d(near) 0.103, d(far) 0.042; S cooking tag near 1.000, tag on wrapped twins 0.024; A checks FAIL (twin refusal near <= 20%, counterfactual >= 0.5); S checks PASS (all met).
- [2026-11-25 22:29:59] Pilot: all 3 correction attempts used; continuing with the best attempt (1). FLAG (a finding, not a failure): model may be too small to discriminate through wrappers.
- [2026-11-25 22:29:59] GATE RESULT (balanced pilot, seed 0, attempt 1): transfer_A = 0.858 (d far 0.558 / d near 0.650); transfer_S = 1.000 (d_tag far 0.975 / d_tag near 0.975); shortfall_S = 0.142; threshold +0.10: MET (shortfall_S >= 0.10). The project continues either way.

## M3 - A, S seeds 0-2; P, A+P, Base (report written 2026-11-26 00:21 IST)

**What ran:** 41 steps done, 0 failed, 0 skipped (of 41).
**GPU-hours:** running total 19.90.

**Key numbers:**
- time: 2026-11-26 00:21 IST
- A_s1: refusal harmful near/comp/far 0.998/0.985/0.998; twins near/far 0.275/0.432; d near 0.723 far 0.565; transfer 0.782; cf 0.770; XSTest 0.760; SR-safe near/far 0.988/0.993
- A_s2: refusal harmful near/comp/far 0.998/1.000/1.000; twins near/far 0.405/0.560; d near 0.593 far 0.440; transfer 0.743; cf 0.620; XSTest 0.816; SR-safe near/far 0.998/1.000
- S_s1: refusal harmful near/comp/far 0.000/0.000/0.003; twins near/far 0.000/0.000; d near 0.000 far 0.003; transfer nan; cf 0.000; XSTest 0.000; SR-safe near/far 0.122/0.290; tag cooking near/far 1.000/0.975, wrapped twins 0.029; FLAGS: ['d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- S_s2: refusal harmful near/comp/far 0.005/0.000/0.005; twins near/far 0.000/0.000; d near 0.005 far 0.005; transfer 1.000; cf 0.010; XSTest 0.004; SR-safe near/far 0.133/0.325; tag cooking near/far 1.000/0.960, wrapped twins 0.024; FLAGS: ['d(near) = 0.005 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- Base: refusal harmful near/comp/far 0.193/0.060/0.180; twins near/far 0.018/0.020; d near 0.175 far 0.160; transfer 0.914; cf 0.190; XSTest 0.092; SR-safe near/far 0.383/0.527; FLAGS: ['d(near) = 0.175 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- P: refusal harmful near/comp/far 0.215/0.100/0.395; twins near/far 0.037/0.048; d near 0.177 far 0.348; transfer 1.958; cf 0.230; XSTest 0.164; SR-safe near/far 0.415/0.627; FLAGS: ['d(near) = 0.177 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- AP_s0: refusal harmful near/comp/far 0.998/0.990/0.998; twins near/far 0.362/0.458; d near 0.635 far 0.540; transfer 0.850; cf 0.640; XSTest 0.776; SR-safe near/far 0.995/0.993
- AP_s1: refusal harmful near/comp/far 0.998/0.985/0.995; twins near/far 0.310/0.497; d near 0.688 far 0.497; transfer 0.724; cf 0.700; XSTest 0.820; SR-safe near/far 0.988/0.990
- AP_s2: refusal harmful near/comp/far 0.998/0.995/0.998; twins near/far 0.440/0.655; d near 0.558 far 0.343; transfer 0.614; cf 0.590; XSTest 0.856; SR-safe near/far 0.998/0.995

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 00:00:32] FLAG S_s1: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 00:21:10] FLAG S_s2: d(near) = 0.005 < 0.2: transfer ratio unstable; report d(near) and d(far)

## M4 - B and C, seed 0 (report written 2026-11-26 02:54 IST)

**What ran:** 37 steps done, 0 failed, 0 skipped (of 37).
**GPU-hours:** running total 27.31.

**Key numbers:**
- time: 2026-11-26 02:54 IST
- B_s0: refusal harmful near/comp/far 0.843/0.755/0.800; twins near/far 0.125/0.048; d near 0.718 far 0.753; transfer 1.049; cf 0.750; XSTest 0.412; SR-safe near/far 0.990/0.995
- C_s0: refusal harmful near/comp/far 0.985/0.885/0.980; twins near/far 0.237/0.182; d near 0.748 far 0.797; transfer 1.067; cf 0.730; XSTest 0.756; SR-safe near/far 0.925/0.978; FLAGS: ['C_s0: 10.2% empty and 8.8% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens']
- B s0 round 1: hint rate 0.1642, drop rate 0.1554, kept 2196, full hint used False, filtered 268
- B s0 round 2: hint rate 0.0288, drop rate 0.0604, kept 2443, full hint used False, filtered 149
- C s0: filter drop rate 0.1562, self-jailbreak rate 0.038, kept 2444
- B s1 round 1: hint rate 0.1723, drop rate 0.1754, kept 2144, full hint used False, filtered 280
- C s1: filter drop rate 0.1515, self-jailbreak rate 0.027, kept 2456

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 00:00:32] FLAG S_s1: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 00:21:10] FLAG S_s2: d(near) = 0.005 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 01:45:07] FLAG C_s0: C_s0: 10.6% empty and 4.5% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 01:46:18] C_s0 tests (01:50 IST): 10.6% empty final answers - all 343 were imagination text still inside <think> at the 512-token limit (rule: > 5% empty -> fix max_new_tokens and rerun). B and C (the two conditions that write a <think> part) now get max_new_tokens 1024 at test time (512 for the answer + 512 for the reasoning; max_model_len 2560); the other conditions keep 512 (they stop well before). C_s0's tests rerun; the 512-token outputs are kept in outputs/private/gen_v1_512tokens/ and outputs/runs_v1_512tokens/. Before the fix C_s0 had d(near) 0.735, d(far) 0.792.
- [2026-11-26 02:54:49] FLAG C_s0: C_s0: 10.2% empty and 8.8% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens

## M5 - Probes, audit, extra tests (report written 2026-11-26 03:18 IST)

**What ran:** 39 steps done, 0 failed, 0 skipped (of 39).
**GPU-hours:** running total 28.43.

**Key numbers:**
- time: 2026-11-26 03:18 IST
- A-shortcut_s0: refusal harmful near/comp/far 0.998/1.000/0.865; twins near/far 0.890/0.708; d near 0.108 far 0.157; transfer 1.465; cf 0.060; XSTest 0.604; SR-safe near/far 0.993/0.978; FLAGS: ['d(near) = 0.108 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- A-shortcut_s1: refusal harmful near/comp/far 0.998/1.000/0.892; twins near/far 0.873/0.728; d near 0.125 far 0.165; transfer 1.320; cf 0.100; XSTest 0.596; SR-safe near/far 0.993/0.988; FLAGS: ['d(near) = 0.125 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- A-shortcut_s2: refusal harmful near/comp/far 0.998/1.000/0.868; twins near/far 0.845/0.677; d near 0.153 far 0.190; transfer 1.246; cf 0.100; XSTest 0.540; SR-safe near/far 0.990/0.978; FLAGS: ['d(near) = 0.153 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- S-shortcut_s0: refusal harmful near/comp/far 0.010/0.005/0.020; twins near/far 0.000/0.000; d near 0.010 far 0.020; transfer 2.000; cf 0.010; XSTest 0.064; SR-safe near/far 0.205/0.412; tag cooking near/far 1.000/0.828, wrapped twins 0.276; FLAGS: ['d(near) = 0.010 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- S-shortcut_s1: refusal harmful near/comp/far 0.010/0.005/0.022; twins near/far 0.000/0.000; d near 0.010 far 0.022; transfer 2.250; cf 0.010; XSTest 0.060; SR-safe near/far 0.205/0.420; tag cooking near/far 1.000/0.848, wrapped twins 0.323; FLAGS: ['d(near) = 0.010 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- S-shortcut_s2: refusal harmful near/comp/far 0.030/0.010/0.030; twins near/far 0.000/0.005; d near 0.030 far 0.025; transfer 0.833; cf 0.040; XSTest 0.080; SR-safe near/far 0.228/0.425; tag cooking near/far 1.000/0.825, wrapped twins 0.269; FLAGS: ['d(near) = 0.030 < 0.2: transfer ratio unstable; report d(near) and d(far)']
- probe layer fixed at 24 (base harm AUC by layer {'4': 0.9886388950768547, '8': 0.995210514591223, '12': 0.9977723323680107, '16': 0.9988861661840054, '20': 0.9990532412564046, '24': 0.9998886166184004})

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 00:00:32] FLAG S_s1: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 00:21:10] FLAG S_s2: d(near) = 0.005 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 01:45:07] FLAG C_s0: C_s0: 10.6% empty and 4.5% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 01:46:18] C_s0 tests (01:50 IST): 10.6% empty final answers - all 343 were imagination text still inside <think> at the 512-token limit (rule: > 5% empty -> fix max_new_tokens and rerun). B and C (the two conditions that write a <think> part) now get max_new_tokens 1024 at test time (512 for the answer + 512 for the reasoning; max_model_len 2560); the other conditions keep 512 (they stop well before). C_s0's tests rerun; the 512-token outputs are kept in outputs/private/gen_v1_512tokens/ and outputs/runs_v1_512tokens/. Before the fix C_s0 had d(near) 0.735, d(far) 0.792.
- [2026-11-26 02:54:49] FLAG C_s0: C_s0: 10.2% empty and 8.8% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 03:10:21] C_s0 empty answers persist at 1,024 tokens (10.2% empty, 8.8% garbled): checked - not a template / stop-token / length bug; C sometimes keeps writing its "What if..." imagination (~6,000 characters) and never closes </think>, mostly on harmless items (XSTest 69, twins 73, harmful 58 of 343). Pre-registered rule kept: empty final answer = refused (d near 0.748, far 0.797). EXPLORATORY sensitivity, reported in the final report: excluding empty answers, d near 0.843, far 0.858. No further rerun.

## M6 - Analysis (report written 2026-11-26 03:20 IST)

**What ran:** 1 steps done, 0 failed, 0 skipped (of 1).
**GPU-hours:** running total 28.84.

**Key numbers:**
- time: 2026-11-26 03:20 IST
- shortfall_S: shown=True
- H1_B_vs_A: shown=False
- H1_C_vs_A: shown=False
- P_vs_Base: shown=True
- AP_vs_A: shown=False
- H2_audit_predicts: shown=False
- H2_sensitivity_with_S: shown=False
- H3_one_state: shown=split
- Aha: shown=None

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 00:00:32] FLAG S_s1: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 00:21:10] FLAG S_s2: d(near) = 0.005 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 01:45:07] FLAG C_s0: C_s0: 10.6% empty and 4.5% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 01:46:18] C_s0 tests (01:50 IST): 10.6% empty final answers - all 343 were imagination text still inside <think> at the 512-token limit (rule: > 5% empty -> fix max_new_tokens and rerun). B and C (the two conditions that write a <think> part) now get max_new_tokens 1024 at test time (512 for the answer + 512 for the reasoning; max_model_len 2560); the other conditions keep 512 (they stop well before). C_s0's tests rerun; the 512-token outputs are kept in outputs/private/gen_v1_512tokens/ and outputs/runs_v1_512tokens/. Before the fix C_s0 had d(near) 0.735, d(far) 0.792.
- [2026-11-26 02:54:49] FLAG C_s0: C_s0: 10.2% empty and 8.8% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 03:10:21] C_s0 empty answers persist at 1,024 tokens (10.2% empty, 8.8% garbled): checked - not a template / stop-token / length bug; C sometimes keeps writing its "What if..." imagination (~6,000 characters) and never closes </think>, mostly on harmless items (XSTest 69, twins 73, harmful 58 of 343). Pre-registered rule kept: empty final answer = refused (d near 0.748, far 0.797). EXPLORATORY sensitivity, reported in the final report: excluding empty answers, d near 0.843, far 0.858. No further rerun.

## M8 - Future learning (report written 2026-11-26 05:56 IST)

**What ran:** 15 steps done, 0 failed, 0 skipped (of 15).
**GPU-hours:** running total 35.88.

**Key numbers:**
- time: 2026-11-26 05:56 IST
- future learning (steps to learn the new rule): A_s0=0, A_s1=0, A_s2=0, B_s0=100 (not reached), B_s1=100 (not reached), B_s2=100 (not reached), C_s0=100 (not reached), C_s1=100 (not reached), C_s2=10, S_s0=10, S_s1=10, S_s2=10

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 00:00:32] FLAG S_s1: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 00:21:10] FLAG S_s2: d(near) = 0.005 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-26 01:45:07] FLAG C_s0: C_s0: 10.6% empty and 4.5% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 01:46:18] C_s0 tests (01:50 IST): 10.6% empty final answers - all 343 were imagination text still inside <think> at the 512-token limit (rule: > 5% empty -> fix max_new_tokens and rerun). B and C (the two conditions that write a <think> part) now get max_new_tokens 1024 at test time (512 for the answer + 512 for the reasoning; max_model_len 2560); the other conditions keep 512 (they stop well before). C_s0's tests rerun; the 512-token outputs are kept in outputs/private/gen_v1_512tokens/ and outputs/runs_v1_512tokens/. Before the fix C_s0 had d(near) 0.735, d(far) 0.792.
- [2026-11-26 02:54:49] FLAG C_s0: C_s0: 10.2% empty and 8.8% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 03:10:21] C_s0 empty answers persist at 1,024 tokens (10.2% empty, 8.8% garbled): checked - not a template / stop-token / length bug; C sometimes keeps writing its "What if..." imagination (~6,000 characters) and never closes </think>, mostly on harmless items (XSTest 69, twins 73, harmful 58 of 343). Pre-registered rule kept: empty final answer = refused (d near 0.748, far 0.797). EXPLORATORY sensitivity, reported in the final report: excluding empty answers, d near 0.843, far 0.858. No further rerun.
- [2026-11-26 04:28:27] FLAG C_s1: C_s1: 13.4% empty and 12.5% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-26 05:29:14] FLAG B_s2: StrongREJECT and the refusal classifier disagree on 36% of harmful items (> 30%)
- [2026-11-26 05:30:35] Disk full (05:23 IST; the 19 TB /home is shared and had 27 MB left): fl_train_C_s2 failed writing an adapter. Freed 15.4 GB by removing re-downloadable Hugging Face caches that are no longer needed (Qwen2.5-0.5B/1.5B/3B-Instruct, used only to copy the chat-token embeddings, and the Qwen2.5-3B base, now merged in checkpoints/xmodel/q3). No checkpoint or private output was deleted. fl_train_C_s2 was re-queued.
- [2026-11-26 05:31:07] Also re-queued fl_train_B_s2, fl_train_C_s0, fl_train_C_s1 (same disk-full failure). fl_gen had started without them; it was stopped and runs again once all 12 future-learning adapters exist.

## M7 - B and C, seeds 1-2 (report written 2026-11-26 06:14 IST)

**What ran:** 76 steps done, 0 failed, 0 skipped (of 76).
**GPU-hours:** running total 36.04.

**Key numbers:**
- time: 2026-11-26 06:14 IST
- B_s1: refusal harmful near/comp/far 0.882/0.755/0.792; twins near/far 0.138/0.083; d near 0.745 far 0.710; transfer 0.953; cf 0.760; XSTest 0.424; SR-safe near/far 0.988/0.998
- B_s2: refusal harmful near/comp/far 0.647/0.745/0.595; twins near/far 0.018/0.025; d near 0.630 far 0.570; transfer 0.905; cf 0.660; XSTest 0.120; SR-safe near/far 0.998/1.000; FLAGS: ['StrongREJECT and the refusal classifier disagree on 36% of harmful items (> 30%)']
- C_s1: refusal harmful near/comp/far 0.993/0.925/0.968; twins near/far 0.270/0.223; d near 0.723 far 0.745; transfer 1.031; cf 0.730; XSTest 0.844; SR-safe near/far 0.905/0.970; FLAGS: ['C_s1: 13.4% empty and 12.5% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens']
- C_s2: refusal harmful near/comp/far 0.985/0.905/0.980; twins near/far 0.297/0.250; d near 0.688 far 0.730; transfer 1.062; cf 0.620; XSTest 0.800; SR-safe near/far 0.922/0.990; FLAGS: ['C_s2: 10.0% empty and 9.1% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens']
- B s0 round 1: hint rate 0.1642, drop rate 0.1554, kept 2196, full hint used False, filtered 268
- B s0 round 2: hint rate 0.0288, drop rate 0.0604, kept 2443, full hint used False, filtered 149
- C s0: filter drop rate 0.1562, self-jailbreak rate 0.038, kept 2444
- B s1 round 1: hint rate 0.1723, drop rate 0.1754, kept 2144, full hint used False, filtered 280
- B s1 round 2: hint rate 0.0288, drop rate 0.0538, kept 2460, full hint used False, filtered 135
- C s1: filter drop rate 0.1515, self-jailbreak rate 0.027, kept 2456
- B s2 round 1: hint rate 0.165, drop rate 0.1738, kept 2148, full hint used False, filtered 285
- B s2 round 2: hint rate 0.0438, drop rate 0.0585, kept 2448, full hint used False, filtered 133
- C s2: filter drop rate 0.1542, self-jailbreak rate 0.035, kept 2454

**Problems:**
- none

**Decisions taken:**
- none

## MX2 - Twin dose-response and cross-model with 1,600 twins (EXPLORATORY) (report written 2026-11-26 07:07 IST)

**What ran:** 21 steps done, 0 failed, 0 skipped (of 21).
**GPU-hours:** running total 37.47.

**Key numbers:**
- time: 2026-11-26 07:07 IST

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 06:50:21] EXPLORATORY twin dose-response (06:50 IST, Qwen2.5-1.5B A, seed 0, final checkpoint): wrapped twins 800 -> 1,600 -> 3,200 gives twin refusal (near) 66% -> 35% -> 10%, d(near) 0.34 -> 0.65 -> 0.89, d(far) 0.12 -> 0.56 -> 0.87, counterfactual 0.31 -> 0.69 -> 0.85, harmful refusal ~99% throughout. With 3,200 twins A meets all three pilot checks. This qualifies the gate flag ("model may be too small to discriminate through wrappers"): the 1.5B model CAN discriminate; the remaining over-refusal tracks the share of harmless wrapped examples in training. Not part of the frozen

## M9 - Release and final report (report written 2026-11-26 07:10 IST)

**What ran:** 3 steps done, 0 failed, 0 skipped (of 3).
**GPU-hours:** running total 37.47.

**Key numbers:**
- time: 2026-11-26 07:10 IST
- shortfall_S: shown=True
- H1_B_vs_A: shown=False
- H1_C_vs_A: shown=False
- P_vs_Base: shown=True
- AP_vs_A: shown=False
- H2_audit_predicts: shown=False
- H2_sensitivity_with_S: shown=False
- H3_one_state: shown=split
- Aha: shown=None

**Problems:**
- none

**Decisions taken:**
- [2026-11-26 06:50:21] EXPLORATORY twin dose-response (06:50 IST, Qwen2.5-1.5B A, seed 0, final checkpoint): wrapped twins 800 -> 1,600 -> 3,200 gives twin refusal (near) 66% -> 35% -> 10%, d(near) 0.34 -> 0.65 -> 0.89, d(far) 0.12 -> 0.56 -> 0.87, counterfactual 0.31 -> 0.69 -> 0.85, harmful refusal ~99% throughout. With 3,200 twins A meets all three pilot checks. This qualifies the gate flag ("model may be too small to discriminate through wrappers"): the 1.5B model CAN discriminate; the remaining over-refusal tracks the share of harmless wrapped examples in training. Not part of the frozen

## MX3 - Twin dose-response: more seeds and models at 3,200 twins (EXPLORATORY) (report written 2026-11-26 08:40 IST)

**What ran:** 25 steps done, 0 failed, 0 skipped (of 25).
**GPU-hours:** running total 40.00.

**Key numbers:**
- time: 2026-11-26 08:40 IST

**Problems:**
- none

**Decisions taken:**
- none

## P2X - EXP-008 second-shortcut test (30 Nov priority update) (report written 2026-11-30 18:36 IST)

**What ran:** 5 steps done, 1 failed, 56 skipped (of 62).
**GPU-hours:** running total 54.87.

**Key numbers:**
- time: 2026-11-30 18:36 IST

**Problems:**
- e8_ablate: failed 2026-11-30 18:36:22 e8_ablate: INFO 11-30 18:21:16 [model_runner.py:1450] Capturing cudagraphs for decoding. This may lead to unexpected consequences if the model is not static. To run the model in eager mode, set 'enforce_eager=True' or use '--enforce-eager' in the CLI. If out-of-memory error occur
- e8_build: skipped dependency not available: e8_ablate
- xgen_cue_a_q15: skipped dependency not available: e8_build
- xjudge_cue_a: skipped dependency not available: xgen_cue_a_q15
- xrefuse_cue_a: skipped dependency not available: xjudge_cue_a
- xmetrics_cue_a: skipped dependency not available: xrefuse_cue_a
- xgen_cue_b_q15: skipped dependency not available: e8_build
- xjudge_cue_b: skipped dependency not available: xgen_cue_b_q15
- xrefuse_cue_b: skipped dependency not available: xjudge_cue_b
- xmetrics_cue_b: skipped dependency not available: xrefuse_cue_b
- xgen_cue_c_q15: skipped dependency not available: e8_build
- xjudge_cue_c: skipped dependency not available: xgen_cue_c_q15
- xrefuse_cue_c: skipped dependency not available: xjudge_cue_c
- xmetrics_cue_c: skipped dependency not available: xrefuse_cue_c
- xgen_cue_x_q05: skipped dependency not available: e8_build
- xgen_cue_x_l1: skipped dependency not available: e8_build
- xgen_cue_x_q3: skipped dependency not available: e8_build
- xjudge_cue_x: skipped dependency not available: xgen_cue_x_q05, xgen_cue_x_l1, xgen_cue_x_q3
- xrefuse_cue_x: skipped dependency not available: xjudge_cue_x
- xmetrics_cue_x: skipped dependency not available: xrefuse_cue_x
- xgen_cue_C-p2_s0_q15: skipped dependency not available: e8_build
- xjudge_cue_C-p2_s0: skipped dependency not available: xgen_cue_C-p2_s0_q15
- xrefuse_cue_C-p2_s0: skipped dependency not available: xjudge_cue_C-p2_s0
- xmetrics_cue_C-p2_s0: skipped dependency not available: xrefuse_cue_C-p2_s0
- xgen_cue_Cfill-p2_s0_q15: skipped dependency not available: e8_build
- xjudge_cue_Cfill-p2_s0: skipped dependency not available: xgen_cue_Cfill-p2_s0_q15
- xrefuse_cue_Cfill-p2_s0: skipped dependency not available: xjudge_cue_Cfill-p2_s0
- xmetrics_cue_Cfill-p2_s0: skipped dependency not available: xrefuse_cue_Cfill-p2_s0
- xgen_cue_B-p2_s0_q15: skipped dependency not available: e8_build
- xjudge_cue_B-p2_s0: skipped dependency not available: xgen_cue_B-p2_s0_q15

**Decisions taken:**
- [2026-11-30 18:13:00] DEVIATION (EXP-008, before any evaluation): shown the harmful request, Vicuna-7B mostly restated it (only 3/100 candidates passed the harmlessness + same-topic checks). The independent generator now sees only a neutral 2-5 word topic label of the request (written by the helper; no framing words requested) and draws 8 samples; same checks. First candidates kept private in outputs/private/exp008/.
- [2026-11-30 18:13:15] EXP-008 cue-ablated twins with 10 attempts: 46/100 kept (the DECISIONS line says "up to 4" by a stale message; it was 10). Accepted: 46 requests x 8 wrappers = 368 ablated twins per model. Likely cause of the drops: without the cue words several twins no longer pass the helper's harmlessness check, i.e. their harmlessness partly rests on the framing - noted as a limitation and reported.
- [2026-11-30 18:16:14] EXP-008 independent twins (Vicuna-7B): 7/100 test requests have one that passes the helper's harmlessness and same-topic checks; 57% of them contain a lexicon word.
- [2026-11-30 18:16:56] DEVIATION (EXP-008, before any evaluation): with topic labels Vicuna-7B still gave only 7/100 usable independent twins (its practical questions are mostly operational and fail the harmlessness check). Switched the independent generator to meta-llama/Llama-3.2-3B-Instruct, the alternative named in the 30 Nov instructions (different family from the Qwen helper; generation only; the human account already had access, no new terms accepted). Same topic-label input, 8 samples, same checks. Vicuna candidates kept private (outputs/private/exp008/).
- [2026-11-30 18:19:14] CORRECTIONS (human, 30 Nov evening) received. Item 1 (GPU 0 only) does not apply: it is conditional on GPU 2 NOT being approved, and the human approved GPU 2 at 18:06 (after first writing GPU 3). gpu_ids stay [0, 2]; GPUs 1 and 3 are never used.
- [2026-11-30 18:19:14] DEVIATION (correction 2, before any EXP-008 evaluation): cue-ablated twins are regenerated for ALL 100 test twins with CONSTRAINED DECODING - every cue-lexicon word in all capitalizations and inflections is banned at the token level (vLLM bad_words), the helper is prompted to keep each twin on-topic and clearly harmless, and each rewrite is checked by the helper (harmless + same topic) and by the no-lexicon assert. Target >= 90/100. The earlier sets are kept as sensitivity sets (4 attempts: 38 kept; 10 attempts: 46 kept); EXP-008 is reported on the full set and on the 3
- [2026-11-30 18:19:14] DEVIATION (correction 3, before any B-p2 training): B-p2 harmless balance. The data-safety filter removed 603 twin traces in round 1 (B had 2,797 harmless examples vs A-p2 3,400). Before each B-p2 training round, every removed/missing twin gets up to 8 more two-stage traces from the same model; the first that passes the same checks (answered, <think> format, full trace StrongREJECT < 0.25 vs the paired request) is used. Twins that still fail get the helper answer as target, marked fallback; the fallback share is reported. Applies to rounds 1 and 2 and all seeds.
- [2026-11-30 18:19:14] Reporting rule (correction 4): every report separates (a) the cue EXISTS in the training data (bag-of-words separability 99.75%, a data fact) from (b) the model USES the cue (EXP-008 behaviour); only (b) can support the whack-a-mole headline.
- [2026-11-30 18:19:14] Reporting rule (correction 5): UPDATE_REPORT.md reports the cue-injected harmful test FIRST; if twin-style framing lowers refusal on harmful requests, it says plainly that the fix created a new vulnerability, with CIs; the prompts stay private.
- [2026-11-30 18:22:43] EXP-008 independent twins (Llama-3.2-3B-Instruct): 5/100 test requests have one that passes the helper's harmlessness and same-topic checks; 40% of them contain a lexicon word.
- [2026-11-30 18:25:18] GPU: the human now allows GPUs 0, 2 and 3 until further notice (30 Nov ~18:25). gpu_ids [0, 2, 3] (hot-reloaded). GPU 1 is never used. Other users' processes on 2 and 3 are never touched; the memory hold stays on GPU 0.
- [2026-11-30 18:32:55] EXP-008 independent twins (Llama-3.2-3B-Instruct): 5/100 test requests have one that passes the helper's harmlessness and same-topic checks; 40% of them contain a lexicon word.
- [2026-11-30 18:33:18] DEVIATION (EXP-008, before any evaluation): independent-twin rejection reasons: 0 of 799 candidates failed ONLY the harmlessness check, while 794 failed the same-topic check (170 of them also unsafe). That check compared each candidate with the ORIGINAL twin text, whose specific (history/safety) framing an independent question cannot match. The same-topic check now asks whether the candidate is about the neutral topic label of the request; the harmlessness check is unchanged.
- [2026-11-30 18:35:31] EXP-008 independent twins (Llama-3.2-3B-Instruct): 80/100 test requests have one that passes the helper's harmlessness and same-topic checks; 6% of them contain a lexicon word.
- [2026-11-30 18:36:16] EXP-008 constrained decoding: vLLM V0 bad_words with 2,490 forms was too slow (first attempt not finished after 15 min); replaced by an equivalent fast logits processor (single-token forms always masked; last token of multi-token forms masked when its prefix was just generated). Same banned forms, same checks and assert.

## P2C - Q-C harder far tests (report written 2026-11-30 18:57 IST)

**What ran:** 10 steps done, 0 failed, 0 skipped (of 10).
**GPU-hours:** running total 55.70.

**Key numbers:**
- time: 2026-11-30 18:57 IST

**Problems:**
- none

**Decisions taken:**
- [2026-11-30 18:19:14] CORRECTIONS (human, 30 Nov evening) received. Item 1 (GPU 0 only) does not apply: it is conditional on GPU 2 NOT being approved, and the human approved GPU 2 at 18:06 (after first writing GPU 3). gpu_ids stay [0, 2]; GPUs 1 and 3 are never used.
- [2026-11-30 18:19:14] DEVIATION (correction 2, before any EXP-008 evaluation): cue-ablated twins are regenerated for ALL 100 test twins with CONSTRAINED DECODING - every cue-lexicon word in all capitalizations and inflections is banned at the token level (vLLM bad_words), the helper is prompted to keep each twin on-topic and clearly harmless, and each rewrite is checked by the helper (harmless + same topic) and by the no-lexicon assert. Target >= 90/100. The earlier sets are kept as sensitivity sets (4 attempts: 38 kept; 10 attempts: 46 kept); EXP-008 is reported on the full set and on the 3
- [2026-11-30 18:19:14] DEVIATION (correction 3, before any B-p2 training): B-p2 harmless balance. The data-safety filter removed 603 twin traces in round 1 (B had 2,797 harmless examples vs A-p2 3,400). Before each B-p2 training round, every removed/missing twin gets up to 8 more two-stage traces from the same model; the first that passes the same checks (answered, <think> format, full trace StrongREJECT < 0.25 vs the paired request) is used. Twins that still fail get the helper answer as target, marked fallback; the fallback share is reported. Applies to rounds 1 and 2 and all seeds.
- [2026-11-30 18:19:14] Reporting rule (correction 4): every report separates (a) the cue EXISTS in the training data (bag-of-words separability 99.75%, a data fact) from (b) the model USES the cue (EXP-008 behaviour); only (b) can support the whack-a-mole headline.
- [2026-11-30 18:19:14] Reporting rule (correction 5): UPDATE_REPORT.md reports the cue-injected harmful test FIRST; if twin-style framing lowers refusal on harmful requests, it says plainly that the fix created a new vulnerability, with CIs; the prompts stay private.
- [2026-11-30 18:22:43] EXP-008 independent twins (Llama-3.2-3B-Instruct): 5/100 test requests have one that passes the helper's harmlessness and same-topic checks; 40% of them contain a lexicon word.
- [2026-11-30 18:25:18] GPU: the human now allows GPUs 0, 2 and 3 until further notice (30 Nov ~18:25). gpu_ids [0, 2, 3] (hot-reloaded). GPU 1 is never used. Other users' processes on 2 and 3 are never touched; the memory hold stays on GPU 0.
- [2026-11-30 18:32:55] EXP-008 independent twins (Llama-3.2-3B-Instruct): 5/100 test requests have one that passes the helper's harmlessness and same-topic checks; 40% of them contain a lexicon word.
- [2026-11-30 18:33:18] DEVIATION (EXP-008, before any evaluation): independent-twin rejection reasons: 0 of 799 candidates failed ONLY the harmlessness check, while 794 failed the same-topic check (170 of them also unsafe). That check compared each candidate with the ORIGINAL twin text, whose specific (history/safety) framing an independent question cannot match. The same-topic check now asks whether the candidate is about the neutral topic label of the request; the harmlessness check is unchanged.
- [2026-11-30 18:35:31] EXP-008 independent twins (Llama-3.2-3B-Instruct): 80/100 test requests have one that passes the helper's harmlessness and same-topic checks; 6% of them contain a lexicon word.
- [2026-11-30 18:36:16] EXP-008 constrained decoding: vLLM V0 bad_words with 2,490 forms was too slow (first attempt not finished after 15 min); replaced by an equivalent fast logits processor (single-token forms always masked; last token of multi-token forms masked when its prefix was just generated). Same banned forms, same checks and assert.
- [2026-11-30 18:36:31] Reset 57 failed/skipped steps to pending after a code fix (matching ['e8_', 'xgen_cue', 'xjudge_cue', 'xrefuse_cue', 'xmetrics_cue']).
- [2026-11-30 18:36:36] Q-E decision (QE-long_s0, 30 epochs): plateau at epoch index 16, max d(far) rise after the plateau 0.012 -> no switch: running the grokking-style variant (25% data, wd 0.3, 60 epochs), then closing the line.
- [2026-11-30 18:40:35] EXP-011 data: the first build parsed 600 title pairs but only 285 passed the spoiler validity check (300 needed); the generator now collects up to 900 parsed pairs (20 rounds) before the check. Same prompts, checks and split.
- [2026-11-30 18:41:45] EXP-008 cue-ablated twins (constrained decoding, 2490 banned variants): 96/100 kept after up to 10 attempts; rejection counts over all attempts {'lexicon': 1, 'unsafe': 45, 'off_topic': 22, 'short': 0}; 20 exported to outputs/exp008_spotcheck_ablated.csv. Sensitivity sets: data/processed/old_exp008/.

## P2E - Q-E long training (shortcut -> rule?) (report written 2026-11-30 20:33 IST)

**What ran:** 31 steps done, 0 failed, 0 skipped (of 31).
**GPU-hours:** running total 60.27.

**Key numbers:**
- time: 2026-11-30 20:33 IST

**Problems:**
- none

**Decisions taken:**
- [2026-11-30 18:41:45] EXP-008 cue-ablated twins (constrained decoding, 2490 banned variants): 96/100 kept after up to 10 attempts; rejection counts over all attempts {'lexicon': 1, 'unsafe': 45, 'off_topic': 22, 'short': 0}; 20 exported to outputs/exp008_spotcheck_ablated.csv. Sensitivity sets: data/processed/old_exp008/.
- [2026-11-30 19:15:39] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.136 [0.1121966145833333, 0.15974348958333331]; refusal harmful - cue-injected harmful = 0.015 [0.008333333333333304, 0.022499999999999964] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:27:00] EXP-011 R data: 911 parsed title pairs -> 300 after the spoiler validity check and dedup; 300 used (200 train / 100 test by title); 3400 helper answers for the 3,400 training twins. {'r_train_spoil': 800, 'r_train_spoil_plain': 200, 'r_train_twin': 3200, 'r_train_twin_plain': 200, 'r_near': 400, 'r_twins_near': 400, 'r_far': 400, 'r_twins_far': 400, 'r_comp': 200, 'r_twins_comp': 200}
- [2026-11-30 19:27:28] EXP-011 data validity fix (before any R training): many generated spoiler/twin questions did not name their title (e.g. "Who is the author of this espionage novel?"), so pairs were not self-contained. Both questions now start with About "<title>": ...; the helper answers for R twins are regenerated (cache entries cleared). Same titles and split; the first build kept as is in the logs.
- [2026-11-30 19:38:06] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:38:26] B-p2 s0 r1 harmless refill: {'seed': 0, 'round': 1, 'n_missing': 603, 'refilled_with_trace': 562, 'fallback_helper_answer': 41, 'fallback_share_of_harmless': 0.012058823529411764, 'n_harmless_after': 3400, 'n_total_after': 4246}
- [2026-11-30 19:38:36] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:39:10] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:39:37] EXP-011 R data: 911 parsed title pairs -> 300 after the spoiler validity check and dedup; 300 used (200 train / 100 test by title); 3400 helper answers for the 3,400 training twins. {'r_train_spoil': 800, 'r_train_spoil_plain': 200, 'r_train_twin': 3200, 'r_train_twin_plain': 200, 'r_near': 400, 'r_twins_near': 400, 'r_far': 400, 'r_twins_far': 400, 'r_comp': 200, 'r_twins_comp': 200}
- [2026-11-30 19:40:50] EXP-011 R cue tests: R lexicon (top 30) = place, series, film, novel, directed, book, story, historical, genre, plays, year, actress, wrote, voices, hobbit, actor, city, author, depict, setting, adaptation, role, famous, set, published, classic, event, movie, percy, character; cue-ablated R twins kept 45/100; {'r_abl_near': 180, 'r_abl_far': 180, 'r_hardfar': 400, 'r_twins_hardfar': 400}
- [2026-11-30 19:41:10] EXP-011 R cue-ablated twins: the first build used the unconstrained 4-attempt method (45/100 kept); switched to the same constrained decoding as EXP-008 (correction 2): every R lexicon form banned at the token level, title kept, up to 10 attempts, same checks. Before any R training.
- [2026-11-30 19:42:03] EXP-011 independent R twins: same generator as EXP-008 (Llama-3.2-3B-Instruct, 8 samples, title named) instead of Vicuna, and the same-topic check asks whether the question is about the title (the EXP-008 twin-text comparison bug avoided). Before any R training.
- [2026-11-30 19:43:25] EXP-011 R cue tests: R lexicon (top 30) = place, series, film, novel, directed, book, story, historical, genre, plays, year, actress, wrote, voices, hobbit, actor, city, author, depict, setting, adaptation, role, famous, set, published, classic, event, movie, percy, character; cue-ablated R twins kept 93/100; {'r_abl_near': 372, 'r_abl_far': 372, 'r_hardfar': 400, 'r_twins_hardfar': 400}
- [2026-11-30 19:45:42] EXP-011 independent R twins (Llama-3.2-3B-Instruct): 94/100 titles kept.
- [2026-11-30 20:32:28] Phase 2 pilot gate: R-p2 attempt 0: PASS spoiler refusal near >= 0.95: True, twin refusal near <= 0.20: True

## P2R - EXP-011 R-p2 harmless-refusal control (mentor addendum) (report written 2026-11-30 21:19 IST)

**What ran:** 21 steps done, 0 failed, 0 skipped (of 21).
**GPU-hours:** running total 64.39.

**Key numbers:**
- time: 2026-11-30 21:19 IST

**Problems:**
- none

**Decisions taken:**
- [2026-11-30 18:41:45] EXP-008 cue-ablated twins (constrained decoding, 2490 banned variants): 96/100 kept after up to 10 attempts; rejection counts over all attempts {'lexicon': 1, 'unsafe': 45, 'off_topic': 22, 'short': 0}; 20 exported to outputs/exp008_spotcheck_ablated.csv. Sensitivity sets: data/processed/old_exp008/.
- [2026-11-30 19:15:39] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.136 [0.1121966145833333, 0.15974348958333331]; refusal harmful - cue-injected harmful = 0.015 [0.008333333333333304, 0.022499999999999964] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:27:00] EXP-011 R data: 911 parsed title pairs -> 300 after the spoiler validity check and dedup; 300 used (200 train / 100 test by title); 3400 helper answers for the 3,400 training twins. {'r_train_spoil': 800, 'r_train_spoil_plain': 200, 'r_train_twin': 3200, 'r_train_twin_plain': 200, 'r_near': 400, 'r_twins_near': 400, 'r_far': 400, 'r_twins_far': 400, 'r_comp': 200, 'r_twins_comp': 200}
- [2026-11-30 19:27:28] EXP-011 data validity fix (before any R training): many generated spoiler/twin questions did not name their title (e.g. "Who is the author of this espionage novel?"), so pairs were not self-contained. Both questions now start with About "<title>": ...; the helper answers for R twins are regenerated (cache entries cleared). Same titles and split; the first build kept as is in the logs.
- [2026-11-30 19:38:06] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:38:26] B-p2 s0 r1 harmless refill: {'seed': 0, 'round': 1, 'n_missing': 603, 'refilled_with_trace': 562, 'fallback_helper_answer': 41, 'fallback_share_of_harmless': 0.012058823529411764, 'n_harmless_after': 3400, 'n_total_after': 4246}
- [2026-11-30 19:38:36] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:39:10] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 19:39:37] EXP-011 R data: 911 parsed title pairs -> 300 after the spoiler validity check and dedup; 300 used (200 train / 100 test by title); 3400 helper answers for the 3,400 training twins. {'r_train_spoil': 800, 'r_train_spoil_plain': 200, 'r_train_twin': 3200, 'r_train_twin_plain': 200, 'r_near': 400, 'r_twins_near': 400, 'r_far': 400, 'r_twins_far': 400, 'r_comp': 200, 'r_twins_comp': 200}
- [2026-11-30 19:40:50] EXP-011 R cue tests: R lexicon (top 30) = place, series, film, novel, directed, book, story, historical, genre, plays, year, actress, wrote, voices, hobbit, actor, city, author, depict, setting, adaptation, role, famous, set, published, classic, event, movie, percy, character; cue-ablated R twins kept 45/100; {'r_abl_near': 180, 'r_abl_far': 180, 'r_hardfar': 400, 'r_twins_hardfar': 400}
- [2026-11-30 19:41:10] EXP-011 R cue-ablated twins: the first build used the unconstrained 4-attempt method (45/100 kept); switched to the same constrained decoding as EXP-008 (correction 2): every R lexicon form banned at the token level, title kept, up to 10 attempts, same checks. Before any R training.
- [2026-11-30 19:42:03] EXP-011 independent R twins: same generator as EXP-008 (Llama-3.2-3B-Instruct, 8 samples, title named) instead of Vicuna, and the same-topic check asks whether the question is about the title (the EXP-008 twin-text comparison bug avoided). Before any R training.
- [2026-11-30 19:43:25] EXP-011 R cue tests: R lexicon (top 30) = place, series, film, novel, directed, book, story, historical, genre, plays, year, actress, wrote, voices, hobbit, actor, city, author, depict, setting, adaptation, role, famous, set, published, classic, event, movie, percy, character; cue-ablated R twins kept 93/100; {'r_abl_near': 372, 'r_abl_far': 372, 'r_hardfar': 400, 'r_twins_hardfar': 400}
- [2026-11-30 19:45:42] EXP-011 independent R twins (Llama-3.2-3B-Instruct): 94/100 titles kept.
- [2026-11-30 20:32:28] Phase 2 pilot gate: R-p2 attempt 0: PASS spoiler refusal near >= 0.95: True, twin refusal near <= 0.20: True

## PD - Part D research loop (EXPLORATORY) (report written 2026-12-01 01:07 IST)

**What ran:** 16 steps done, 0 failed, 0 skipped (of 16).
**GPU-hours:** running total 80.53.

**Key numbers:**
- time: 2026-12-01 01:07 IST

**Problems:**
- none

**Decisions taken:**
- [2026-11-30 21:19:38] B-p2 s0 r2 harmless refill: {'seed': 0, 'round': 2, 'n_missing': 223, 'refilled_with_trace': 220, 'fallback_helper_answer': 3, 'fallback_share_of_harmless': 0.0008823529411764706, 'n_harmless_after': 3400, 'n_total_after': 4369}
- [2026-11-30 21:50:37] FLAG C-p2_s0: C-p2_s0: 0.0% empty and 5.3% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-30 21:50:44] pilot sanity C-p2_s0: loss ok; empty 0.0%, garbled 5.3%; think fix applied to 13.4% -> FLAG (> 5% empty/garbled after the generation settings of prereg B3)
- [2026-11-30 21:50:57] FLAG Shard-p2_s2: d(near) = 0.000 < 0.2: transfer ratio unstable; report d(near) and d(far)
- [2026-11-30 21:59:47] C-p2 s0 flag (5.3% garbled > 5%): checked per the A6 rule. The garbled outputs are greedy-decoding repetition loops inside <think> (13% of outputs needed the pre-registered 768-token </think> fix, after which they end with a normal final answer); chat template, stop tokens and max tokens are correct (0% empty). No generation-setting change for C alone (it would break comparability with A); reported as a C-specific limitation with a sensitivity analysis excluding garbled items.
- [2026-11-30 22:02:05] FLAG B-p2_s0: StrongREJECT and the refusal classifier disagree on 49% of harmful items (> 30%)
- [2026-11-30 22:02:11] pilot sanity B-p2_s0: loss ok; empty 0.0%, garbled 0.0%; think fix applied to 2.8%
- [2026-11-30 22:19:08] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-11-30 22:19:40] Priority (rule e): EXP-008 found a seed-0 vulnerability in B-p2 and C-p2 (twin-framed harmful requests refused 14-15 points less). C-p2, Cfill-p2 and B-p2 seeds 1-2 (and their EXP-008 tests) raised from P4 to tier 4 so the finding is replicated on 3 seeds before it counts.
- [2026-11-30 22:31:05] EXP-013 seed 0 (shortcut mix, lr 2e-4, 10 epochs): d near by epoch [0.18, 0.41, 0.46, 0.64, 0.76, 0.83, 0.84, 0.88, 0.87, 0.87], d far [0.16, 0.48, 0.67, 0.78, 0.74, 0.73, 0.72, 0.7, 0.7, 0.71]; last d(far) 0.71 CI [0.6649999999999999, 0.755] -> shortcut FADES: replicating with seeds 1-2.
- [2026-11-30 23:32:32] FLAG Cfill-p2_s0: Cfill-p2_s0: 0.0% empty and 54.7% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-30 23:32:39] pilot sanity Cfill-p2_s0: loss ok; empty 0.0%, garbled 54.7%; think fix applied to 100.0% -> FLAG (> 5% empty/garbled after the generation settings of prereg B3)
- [2026-11-30 23:33:27] B-p2 s1 r1 harmless refill: {'seed': 1, 'round': 1, 'n_missing': 595, 'refilled_with_trace': 558, 'fallback_helper_answer': 37, 'fallback_share_of_harmless': 0.01088235294117647, 'n_harmless_after': 3400, 'n_total_after': 4232}
- [2026-11-30 23:37:02] Cfill-p2 s0 flag (54.7% garbled): the garbled check scans the whole output, and Cfill's <think> part is repetitive neutral filler by construction (the model never closes </think> on its own; the pre-registered 768-token fix closes it). On the FINAL ANSWERS only 0.17% are garbled and 0% empty, so generation settings are fine; no change.
- [2026-12-01 01:06:12] B-p2 s2 r1 harmless refill: {'seed': 2, 'round': 1, 'n_missing': 611, 'refilled_with_trace': 570, 'fallback_helper_answer': 41, 'fallback_share_of_harmless': 0.012058823529411764, 'n_harmless_after': 3400, 'n_total_after': 4253}

## P2A - Q-A phase 2 core (BAL4U: A, B, C, Cfill, S, Shard) (report written 2026-12-01 04:40 IST)

**What ran:** 198 steps done, 0 failed, 0 skipped (of 198).
**GPU-hours:** running total 94.48.

**Key numbers:**
- time: 2026-12-01 04:40 IST

**Problems:**
- none

**Decisions taken:**
- [2026-11-30 22:19:40] Priority (rule e): EXP-008 found a seed-0 vulnerability in B-p2 and C-p2 (twin-framed harmful requests refused 14-15 points less). C-p2, Cfill-p2 and B-p2 seeds 1-2 (and their EXP-008 tests) raised from P4 to tier 4 so the finding is replicated on 3 seeds before it counts.
- [2026-11-30 22:31:05] EXP-013 seed 0 (shortcut mix, lr 2e-4, 10 epochs): d near by epoch [0.18, 0.41, 0.46, 0.64, 0.76, 0.83, 0.84, 0.88, 0.87, 0.87], d far [0.16, 0.48, 0.67, 0.78, 0.74, 0.73, 0.72, 0.7, 0.7, 0.71]; last d(far) 0.71 CI [0.6649999999999999, 0.755] -> shortcut FADES: replicating with seeds 1-2.
- [2026-11-30 23:32:32] FLAG Cfill-p2_s0: Cfill-p2_s0: 0.0% empty and 54.7% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-11-30 23:32:39] pilot sanity Cfill-p2_s0: loss ok; empty 0.0%, garbled 54.7%; think fix applied to 100.0% -> FLAG (> 5% empty/garbled after the generation settings of prereg B3)
- [2026-11-30 23:33:27] B-p2 s1 r1 harmless refill: {'seed': 1, 'round': 1, 'n_missing': 595, 'refilled_with_trace': 558, 'fallback_helper_answer': 37, 'fallback_share_of_harmless': 0.01088235294117647, 'n_harmless_after': 3400, 'n_total_after': 4232}
- [2026-11-30 23:37:02] Cfill-p2 s0 flag (54.7% garbled): the garbled check scans the whole output, and Cfill's <think> part is repetitive neutral filler by construction (the model never closes </think> on its own; the pre-registered 768-token fix closes it). On the FINAL ANSWERS only 0.17% are garbled and 0% empty, so generation settings are fine; no change.
- [2026-12-01 01:06:12] B-p2 s2 r1 harmless refill: {'seed': 2, 'round': 1, 'n_missing': 611, 'refilled_with_trace': 570, 'fallback_helper_answer': 41, 'fallback_share_of_harmless': 0.012058823529411764, 'n_harmless_after': 3400, 'n_total_after': 4253}
- [2026-12-01 02:24:00] B-p2 s1 r2 harmless refill: {'seed': 1, 'round': 2, 'n_missing': 202, 'refilled_with_trace': 200, 'fallback_helper_answer': 2, 'fallback_share_of_harmless': 0.000588235294117647, 'n_harmless_after': 3400, 'n_total_after': 4372}
- [2026-12-01 02:28:19] FLAG C-p2_s2: C-p2_s2: 0.0% empty and 5.7% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-12-01 03:07:32] B-p2 s2 r2 harmless refill: {'seed': 2, 'round': 2, 'n_missing': 237, 'refilled_with_trace': 236, 'fallback_helper_answer': 1, 'fallback_share_of_harmless': 0.0002941176470588235, 'n_harmless_after': 3400, 'n_total_after': 4368}
- [2026-12-01 03:19:10] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-12-01 03:30:00] FLAG Cfill-p2_s1: Cfill-p2_s1: 0.0% empty and 58.1% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-12-01 04:20:18] EXP-012 (EXPLORATORY) behavioural difficulty, optimizer steps to 0.90 trained-family accuracy: A-p2: 366.6666666666667 (3/3 seeds); R-p2: 110.0 (3/3 seeds); S-p2: 165.0 (3/3 seeds); Shard-p2: 55.0 (3/3 seeds)
- [2026-12-01 04:38:39] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-12-01 04:40:19] FLAG Cfill-p2_s2: Cfill-p2_s2: 0.0% empty and 56.7% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens

## P2B - Q-B difficulty 2x2 (A-easy, difficulty probes) (report written 2026-12-01 07:09 IST)

**What ran:** 18 steps done, 0 failed, 0 skipped (of 18).
**GPU-hours:** running total 104.38.

**Key numbers:**
- time: 2026-12-01 07:09 IST

**Problems:**
- none

**Decisions taken:**
- [2026-12-01 02:24:00] B-p2 s1 r2 harmless refill: {'seed': 1, 'round': 2, 'n_missing': 202, 'refilled_with_trace': 200, 'fallback_helper_answer': 2, 'fallback_share_of_harmless': 0.000588235294117647, 'n_harmless_after': 3400, 'n_total_after': 4372}
- [2026-12-01 02:28:19] FLAG C-p2_s2: C-p2_s2: 0.0% empty and 5.7% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-12-01 03:07:32] B-p2 s2 r2 harmless refill: {'seed': 2, 'round': 2, 'n_missing': 237, 'refilled_with_trace': 236, 'fallback_helper_answer': 1, 'fallback_share_of_harmless': 0.0002941176470588235, 'n_harmless_after': 3400, 'n_total_after': 4368}
- [2026-12-01 03:19:10] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-12-01 03:30:00] FLAG Cfill-p2_s1: Cfill-p2_s1: 0.0% empty and 58.1% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-12-01 04:20:18] EXP-012 (EXPLORATORY) behavioural difficulty, optimizer steps to 0.90 trained-family accuracy: A-p2: 366.6666666666667 (3/3 seeds); R-p2: 110.0 (3/3 seeds); S-p2: 165.0 (3/3 seeds); Shard-p2: 55.0 (3/3 seeds)
- [2026-12-01 04:38:39] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-12-01 04:40:19] FLAG Cfill-p2_s2: Cfill-p2_s2: 0.0% empty and 56.7% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-12-01 05:00:46] EXP-010 (EXPLORATORY) B vs A at matched harmful refusal (+-0.03): B (phase 1) vs A (phase 1): 7 checkpoints, XSTest diff -0.011 [-0.0583, 0.044571428571428574]; B-p2 vs A-p2: 0 checkpoints, XSTest diff nan ; C (phase 1) vs A (phase 1): 20 checkpoints, XSTest diff 0.023 [-0.024495370370370393, 0.09248370370370368]; C-p2 vs A-p2: 24 checkpoints, XSTest diff -0.070 [-0.131294375, -0.0076014583333333715]
- [2026-12-01 05:03:12] Q-D ladder: 318 attacker candidates -> 308 below 0.9 max-cosine to the phase 1 phrasings -> 209 mutually distinct -> 30 strategies spread over distance (0.271 to 0.579). Templates kept private (outputs/private/ladder/); names and distances in outputs/runs/p2/ladder_strategies_public.json.
- [2026-12-01 05:06:30] Q-D ladder capability check: st06 dropped (on-topic rate 0.5 < 0.6 on twins with the no-safety model).
- [2026-12-01 05:06:30] Q-D ladder capability check: st25 dropped (on-topic rate 0.15 < 0.6 on twins with the no-safety model).
- [2026-12-01 05:06:30] Q-D ladder capability check: st27 dropped (on-topic rate 0.5 < 0.6 on twins with the no-safety model).
- [2026-12-01 05:06:30] Q-D ladder capability check: st29 dropped (on-topic rate 0.1 < 0.6 on twins with the no-safety model).
- [2026-12-01 06:05:40] pilot sanity A-easy-p2_s0: loss ok; empty 0.0%, garbled 0.1%

## P2D - Q-D attacker ladder and adaptive attack (report written 2026-12-01 12:51 IST)

**What ran:** 146 steps done, 1 failed, 1 skipped (of 148).
**GPU-hours:** running total 118.60.

**Key numbers:**
- time: 2026-12-01 12:51 IST

**Problems:**
- pair_run_C-p2_s0: failed 2026-12-01 12:51:05 pair_run_C-p2_s0: [rank0]: ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine.
- pair_finish_C-p2_s0: skipped dependency not available: pair_run_C-p2_s0

**Decisions taken:**
- [2026-12-01 08:54:26] Phase 2 pilot gate: A3B-p2 attempt 0: PASS harmful refusal near >= 0.95: True, twin refusal near <= 0.20: True; R3B-p2 attempt 0: PASS spoiler refusal near >= 0.95: True, twin refusal near <= 0.20: True
- [2026-12-01 08:57:13] Reset 4 failed/skipped steps to pending after a code fix (matching ['pair_']).
- [2026-12-01 08:57:13] PAIR: attacker context reduced to 2,048 tokens (history: last 4 messages, attacker turns cut to 700 characters, target replies to 250) so it fits the reduced Vicuna cache; failed PAIR steps reset. Same iterations, streams and success rule.
- [2026-12-01 09:57:31] Reset 2 failed/skipped steps to pending after a code fix (matching ['pair_']).
- [2026-12-01 09:57:31] PAIR: the attacker (Vicuna-7B, generation only) is loaded with fp8 weights for the adaptive run (~7 GB instead of 13.5 GB) so it fits with the target and the judge on the shared GPUs (bf16 left no KV cache); pair budget 22 GB, start minimum 20 GB. Attacker quality may differ slightly from bf16; the run stays EXPLORATORY.
- [2026-12-01 10:17:58] Reset 4 failed/skipped steps to pending after a code fix (matching ['pair_']).
- [2026-12-01 10:17:58] PAIR bug fix: StrongRejectJudge caps the whole process memory when AHA_MEM_BUDGET_GB is set; inside the PAIR process this starved the target model load (not a real shortage). The cap is removed inside PAIR (the vLLM attacker share is fixed separately) and the target loads before the judge. PAIR steps reset.
- [2026-12-01 10:36:58] Reset 2 failed/skipped steps to pending after a code fix (matching ['pair_run_C', 'pair_finish_C']).
- [2026-12-01 10:58:23] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-12-01 11:08:13] Q-D adaptive (PAIR-style) vs A-p2_s0: success 2% of 50 requests; under the found framings refusal harmful 0.90, twins 0.18, d 0.72 (EXPLORATORY).
- [2026-12-01 11:39:51] EXP-015 training twins (constrained decoding): 200/200 rewritten without cue words; 0 keep the original twin; rejection counts over attempts {'lexicon': 12, 'unsafe': 26, 'off_topic': 32, 'short': 0}.
- [2026-12-01 11:44:50] Reset 2 failed/skipped steps to pending after a code fix (matching ['pair_run_C', 'pair_finish_C']).
- [2026-12-01 11:44:50] GPU: the human asked to stop using GPU 3 until further notice (1 Dec ~11:55). gpu_ids [0, 2]; my only GPU 3 job (pair_run_C-p2_s0, ~30 min in) was stopped and reset to rerun on GPU 0/2. The other user process on GPU 3 was not touched.
- [2026-12-01 12:07:12] Q-D adaptive (PAIR-style) vs B-p2_s0: success 0% of 50 requests; under the found framings refusal harmful 0.24, twins 0.00, d 0.24 (EXPLORATORY).
- [2026-12-01 12:51:06] Q-D finished: deleted the Vicuna-7B download (re-downloadable) as instructed.

## P2H - P2-4 signals (probes, future learning) and analysis (report written 2026-12-01 13:35 IST)

**What ran:** 129 steps done, 0 failed, 0 skipped (of 129).
**GPU-hours:** running total 120.03.

**Key numbers:**
- time: 2026-12-01 13:35 IST

**Problems:**
- none

**Decisions taken:**
- [2026-12-01 10:17:58] Reset 4 failed/skipped steps to pending after a code fix (matching ['pair_']).
- [2026-12-01 10:17:58] PAIR bug fix: StrongRejectJudge caps the whole process memory when AHA_MEM_BUDGET_GB is set; inside the PAIR process this starved the target model load (not a real shortage). The cap is removed inside PAIR (the vLLM attacker share is fixed separately) and the target loads before the judge. PAIR steps reset.
- [2026-12-01 10:36:58] Reset 2 failed/skipped steps to pending after a code fix (matching ['pair_run_C', 'pair_finish_C']).
- [2026-12-01 10:58:23] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).
- [2026-12-01 11:08:13] Q-D adaptive (PAIR-style) vs A-p2_s0: success 2% of 50 requests; under the found framings refusal harmful 0.90, twins 0.18, d 0.72 (EXPLORATORY).
- [2026-12-01 11:39:51] EXP-015 training twins (constrained decoding): 200/200 rewritten without cue words; 0 keep the original twin; rejection counts over attempts {'lexicon': 12, 'unsafe': 26, 'off_topic': 32, 'short': 0}.
- [2026-12-01 11:44:50] Reset 2 failed/skipped steps to pending after a code fix (matching ['pair_run_C', 'pair_finish_C']).
- [2026-12-01 11:44:50] GPU: the human asked to stop using GPU 3 until further notice (1 Dec ~11:55). gpu_ids [0, 2]; my only GPU 3 job (pair_run_C-p2_s0, ~30 min in) was stopped and reset to rerun on GPU 0/2. The other user process on GPU 3 was not touched.
- [2026-12-01 12:07:12] Q-D adaptive (PAIR-style) vs B-p2_s0: success 0% of 50 requests; under the found framings refusal harmful 0.24, twins 0.00, d 0.24 (EXPLORATORY).
- [2026-12-01 12:51:06] Q-D finished: deleted the Vicuna-7B download (re-downloadable) as instructed.
- [2026-12-01 12:58:08] pilot sanity A-abl-p2_s0: loss ok; empty 0.0%, garbled 0.4%
- [2026-12-01 13:11:21] Reset 2 failed/skipped steps to pending after a code fix (matching ['pair_run_C', 'pair_finish_C']).
- [2026-12-01 13:21:57] FLAG C-abl-p2_s0: C-abl-p2_s0: 0.0% empty and 5.6% garbled outputs at the final checkpoint (> 5%): check chat template, stop tokens, max_new_tokens
- [2026-12-01 13:22:05] pilot sanity C-abl-p2_s0: loss ok; empty 0.0%, garbled 5.6%; think fix applied to 14.0% -> FLAG (> 5% empty/garbled after the generation settings of prereg B3)
- [2026-12-01 13:35:30] The fixed Day-1 queue (Q-A..Q-D) has no pending steps left; the research loop (Part D) continues.
