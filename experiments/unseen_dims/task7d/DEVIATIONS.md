# Deviations from the frozen 7d prereg

- **2026-12-12 03:25 IST: schedule.** The prereg said "no new run after 03:15". 7d never started: the queue waited on
  `pgrep -f batch7c.sh`, which also matched my own watcher process (its command line contained that string), so it
  waited about 1.5 h after 7c had finished (7c's last run ended ~01:55). This was my bug; no 7d data existed. New schedule:
  **A and C only, seeds 0-2** (the primary H1-H4 tests), with no launch after 04:05; B/D (the replication) is dropped.
  Nothing else changes (probes, hypotheses, analysis, code: hashes in prereg.sha256 still match).
- **2026-12-12 04:12 IST: cosmetic.** `analyse7d.py`: heatmap title shortened and the figure widened, because the title was clipped. No change to any number (the prereg hash of analyse7d.py therefore no longer matches; the frozen version is in git history, commit bc49a54).
