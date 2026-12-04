"""Reset failed/skipped phase 2 steps to pending (after a code fix), e.g.:
    python scripts/p2_reset.py ladder pair_run     # every failed/skipped step whose name contains one of the words
The running run_all picks them up within seconds. Logged in DECISIONS.md."""
import sys
sys.path.insert(0, "src")
from aha.common import append_decision, update_run_state  # noqa: E402

words = sys.argv[1:]
reset = []


def f(st):
    for k, v in st["steps"].items():
        if v.get("status") in ("failed", "skipped") and any(w in k for w in words):
            v["status"] = "pending"
            v["note"] = "reset after a fix"
            reset.append(k)


update_run_state(f)
print(len(reset), "steps reset:", reset[:10], "..." if len(reset) > 10 else "")
if reset:
    append_decision(f"Reset {len(reset)} failed/skipped steps to pending after a code fix (matching {words}).")
