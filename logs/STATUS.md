# Project AHA - STATUS (phase 2, continuous research mode)

**Restart (one line):** `cd /home/harshal/project-aha && PYTHONPATH=src nohup /home/harshal/miniconda3/envs/aha/bin/python -m aha.run_all >> logs/nohup.out 2>&1 &`

_Updated 2026-12-04 20:10 IST (every 15 min and at every step). Stop: create a file named STOP in the repo root._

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
- [2026-12-03 18:47:52] Idle-queue follow-up (exploratory, inference only, before the Fri 20:00 freeze): a THIRD refusal judge (Phi-3.5-mini, outside our models family; same rubric; first + last 1,500 characters) on the EXP-029 primary-stratum replies of A/B/C, to arbitrate the pipeline-vs-OLMo disa
- [2026-12-03 19:07:44] Reset 1 failed/skipped steps to pending after a code fix (matching ['rv_judge3']).
- [2026-12-04 15:26:36] Human, 4 Dec ~15:25: "Don't hold gpus". GPU 0 memory hold switched OFF (scripts/gpu_hold.sh off; .gpu_hold/off present) and the hold daemon stopped; GPU 0 now shows 11 MiB used. No GPU memory is held from now on (supersedes the Fri 20:00 release plan). The scheduler still run
- [2026-12-04 15:35:16] GitHub (human, 4 Dec): "Push to github"; answers: create a PRIVATE repo via gh (project-aha, --private, never public) and push the 34 files that only mention outputs/private paths as they are. Pre-push checks re-run on the current allow-list before the first commit.
- [2026-12-04 15:44:18] GitHub: created PRIVATE repo https://github.com/Vlack-Fangy/project-aha (visibility checked PRIVATE before pushing); pushed main at 9a3d031 (268 files, 4.8 MB; allow-list .gitignore; checks clean). Normal pushes only; push after every draft revision.

Files: EXPERIMENT_QUEUE.md, RESEARCH_LOG.md, experiments/, DECISIONS.md, logs/run.log, logs/errors.log, logs/DAY1_REPORT.md, logs/ROLLING_REPORT.md, writeup/draft.md, compute_log.csv.
