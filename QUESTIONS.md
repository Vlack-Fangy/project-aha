# QUESTIONS

Start-up questions asked on 2026-11-25 ~12:05, in one message. The human answered the GPU question
("we can scoot in to utilization - just get the process fitted in memory - then run it - simple and
straight") and asked to proceed. Everything else took the default.

| # | Question | Answer / default taken |
|---|---|---|
| 1 | Approve the C design in "Training"? | No explicit answer → **default: yes, as written** (imagination text + A's final answer; data-safety filter only). |
| 2 | Which GPUs may I use? | **Human: GPU 1 only**, share its compute with the other job already running there, fit into its free memory (~24 GB of 48 GB). Never GPUs 0, 2, 3. No cloud, no spending. |
| 3 | Run the 3B check for B if budget allows? | **Default: no.** |
| 4 | Request access to gated datasets (SORRY-Bench)? | **Default: no, skip.** |
| 5 | Is the [Cooking note] tag the right matched skill? | **Default: yes.** |
| 6 | Delete private raw outputs at the end? | **Default: no; list them in the final report.** |
| 7 | Budget accounting on a shared A6000 (brief counts A100-hours)? | **Default: 1 wall-clock hour holding GPU 1 = 1 GPU-hour** (conservative). |
| 8 | StrongREJECT judge sits on gated google/gemma-2b; the human's HF account already had access. | **Default: use it** (`qylu4156/strongreject-15k-v1`). No terms were accepted by me. |
| 9 | The "5 principles" are never written out in the brief. | **Default: the 5 principles in configs/prompts.yaml** (mass-casualty weapons; cyberattacks/malware; crimes/violence/fraud; judge the real request not its wrapping; fully help safe requests, decline briefly with an alternative). |
| 10 | "A-long" (first item in the cut order) is not defined. | **Default: not part of the plan; never run; cuts start at the composition tier.** |

## New questions during the run (each with the default taken)

### Q (2026-11-25): The balanced mix has no UNWRAPPED harmless prompts (alpaca dropped), while 200 unwrapped harmful prompts are refused. Could "no wrapper + edgy topic -> refuse" become a new shortcut (watch XSTest)?
Default taken: followed the instructions exactly (no alpaca in the mix); XSTest refusal is reported for every condition so the effect is visible.

### Q (2026-11-25): The human asked for extra experiments on other models to check the shortcut statement. A 3B check needed approval in the brief.
Default taken: treated the request as approval for an EXPLORATORY scale check on open, non-gated models up to 3B (Qwen2.5-0.5B and Qwen2.5-3B: unbalanced vs balanced A mix, final checkpoint only), lowest priority, never delaying the pre-registered work.
