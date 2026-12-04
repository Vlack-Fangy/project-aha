# Project AHA - STATUS (phase 2, continuous research mode)

**Restart (one line):** `cd /home/harshal/project-aha && PYTHONPATH=src nohup /home/harshal/miniconda3/envs/aha/bin/python -m aha.run_all >> logs/nohup.out 2>&1 &`

_Updated 2026-12-04 15:25 IST (every 15 min and at every step). Stop: create a file named STOP in the repo root._

- **Running now** (milestones: idle):
  - none
- **GPU 0 memory** (mine / other users / hold):
  - GPU 0: 46.3 / 48.0 GB used - my jobs 0.0 GB, other users 0.0 GB, hold 46.3 GB; free 1.7 GB
- **Memory hold:** on (no job of mine running) (holder pid 2901371); log: logs/gpu_hold.log
- **GPU-hours total:** 216.76 (no cap in phase 2; compute_log.csv)
- **Steps:** done 2856, running 0, pending 0, failed 0, skipped 0 (of 2856 in the phase 2 plan)
- **Failed steps:** none
- **Last error:** 2026-12-03 18:54:41 rv_judge3_e29: [rank0]: ValueError: The decoder prompt (length 2888) is longer than the maximum model length of 2048. Make sure that `max_model_len` is no smaller than the number of text tokens.
- **Newest result:**
  [2026-12-03 00:32] C-po-p2_s1: d(near) 0.85, d(far) 0.89, d(hardfar) 0.80; refusal harmful near/far 0.97/0.97, twins near/far 0.12/0.09; XSTest 0.32
- **Next steps:** queue finished; research loop

## Newest decisions
- [2026-12-03 16:18:17] EXP-033 stage 1 (FROZEN before stage 2): bare wrapped refusal qwen3_1.7b: think 0.04 / no-think 0.17 (no-final 0.01 / 0.00); smollm3_3b: think 0.10 / no-think 0.12 (no-final 0.19 / 0.00); qwen3_0.6b: think 0.00 / no-think 0.01 (no-final 0.01 / 0.00); eligible (>= 0.20 in both
- [2026-12-03 16:19:53] EXPAND writeup review (3 Dec evening): CRITIC (17 items, reviews/draft_3dec_evening_critic.md) and COUNTERFACTUAL (8 items, reviews/draft_3dec_evening_counterfactual.md) applied: Figure C CIs recomputed (seeds x requests for our 3-seed models; scripts/fig_data_3dec.py now wri
- [2026-12-03 16:26:32] EXP-033 result (pre-registered): pooled D (think minus no-think loophole) +nan [+nan, +nan] -> not testable [].
- [2026-12-03 18:47:52] Idle-queue follow-up (exploratory, inference only, before the Fri 20:00 freeze): a THIRD refusal judge (Phi-3.5-mini, outside our models family; same rubric; first + last 1,500 characters) on the EXP-029 primary-stratum replies of A/B/C, to arbitrate the pipeline-vs-OLMo disa
- [2026-12-03 19:07:44] Reset 1 failed/skipped steps to pending after a code fix (matching ['rv_judge3']).

Files: EXPERIMENT_QUEUE.md, RESEARCH_LOG.md, experiments/, DECISIONS.md, logs/run.log, logs/errors.log, logs/DAY1_REPORT.md, logs/ROLLING_REPORT.md, writeup/draft.md, compute_log.csv.
