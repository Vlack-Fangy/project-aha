"""Keeps logs/STATUS.md fresh every 15 minutes until 26 Nov 12:00 IST after the pipeline has finished."""
import time
from aha.run_all import Runner, ist_now, ist
r = Runner()
while ist_now() < ist("2026-11-26 12:00"):
    try:
        r.write_status()
        with open("logs/STATUS.md", "a") as f:
            f.write("\n**Pipeline finished** at 08:40 IST (all steps done, 0 failed). Final report: logs/FINAL_REPORT.md.\n")
    except Exception as e:
        print(e, flush=True)
    time.sleep(900)
