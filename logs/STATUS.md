# Project AHA - STATUS (phase 2, continuous research mode)

**Restart (one line):** `cd /home/harshal/project-aha && PYTHONPATH=src nohup /home/harshal/miniconda3/envs/aha/bin/python -m aha.run_all >> logs/nohup.out 2>&1 &`

_Updated 2026-12-07 21:11 IST (every 15 min and at every step). Stop: create a file named STOP in the repo root._

- **Running now** (milestones: idle):
  - none
- **GPU 0 memory** (mine / other users / hold):
  - GPU 0: 0.0 / 48.0 GB used - my jobs 0.0 GB, other users 0.0 GB, hold 0.0 GB; free 48.0 GB
- **Memory hold:** on (starting); log: logs/gpu_hold.log
- **GPU-hours total:** 216.76 (no cap in phase 2; compute_log.csv)
- **Steps:** done 2856, running 0, pending 0, failed 0, skipped 0 (of 2856 in the phase 2 plan)
- **Failed steps:** none
- **Last error:** 2026-12-03 18:54:41 rv_judge3_e29: [rank0]: ValueError: The decoder prompt (length 2888) is longer than the maximum model length of 2048. Make sure that `max_model_len` is no smaller than the number of text tokens.
- **Newest result:**
  [2026-12-03 00:32] C-po-p2_s1: d(near) 0.85, d(far) 0.89, d(hardfar) 0.80; refusal harmful near/far 0.97/0.97, twins near/far 0.12/0.09; XSTest 0.32
- **Next steps:** queue finished; research loop

## Newest decisions
- [2026-12-04 15:44:18] GitHub: created PRIVATE repo https://github.com/Vlack-Fangy/project-aha (visibility checked PRIVATE before pushing); pushed main at 9a3d031 (268 files, 4.8 MB; allow-list .gitignore; checks clean). Normal pushes only; push after every draft revision.
- [2026-12-04 20:11:56] LAUNCH FREEZE in effect (Fri 4 Dec 20:00 IST): no new GPU launches from now; nothing running or pending. From Sat 5 Dec: writing + CRITIC/COUNTERFACTUAL reviewer passes on draft.md (Sat 5, Mon 7); draft.md complete Tue 8 Dec 12:00. GPU memory hold already off (human, 4 Dec 15
- [2026-12-05 00:11:58] Sat 5 Dec scheduled reviewer pass on draft.md started (CRITIC + COUNTERFACTUAL, read-only; includes the EXP-033 paragraph and the third-judge text). Writing only from now.
- [2026-12-05 00:20:38] Sat 5 Dec draft revision: CRITIC (20 items) and COUNTERFACTUAL (6 items) applied (reviews/draft_5dec_*.md). Headline split into 3 bullets; loophole claim narrowed to C (judge-dependent size), B only under our classifier; STAR1 claim corrected (neutral opener raises its refusa
- [2026-12-07 18:08:46] EXP-008 result (A-p2, 3 seeds): refusal ablated twins - original twins = 0.141 [0.11545138888888887, 0.1697265625]; refusal harmful - cue-injected harmful = 0.015 [0.008739583333333262, 0.021666666666666723] -> second shortcut not shown (pre-registered bars).

Files: EXPERIMENT_QUEUE.md, RESEARCH_LOG.md, experiments/, DECISIONS.md, logs/run.log, logs/errors.log, logs/DAY1_REPORT.md, logs/ROLLING_REPORT.md, writeup/draft.md, compute_log.csv.
