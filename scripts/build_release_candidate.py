"""EXPAND 2d (3 Dec): PREPARE ONLY - never publish. Builds release_candidate/ with the harmless twins of the 100 TEST
requests from all 5 unseen pipelines + the original helper pipeline, keyed by benchmark ID, unwrapped (no attack
wrappers), with no harmful request text, plus the three-rater harmlessness labels and a scoring script.
The human and mentor decide later whether anything is released."""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aha.common import read_jsonl  # noqa: E402

SETS = {"original_helper": ("twins_far", "twf"), "llama3.2_3b": ("ind_far", "indf"), "phi3.5_mini": ("ind3_far", "i3f"),
        "smollm2_1.7b": ("e22pc_far", "e22smol"), "new_prompt_helper": ("e22pc_far", "e22qwen7"),
        "held_out_prompt_helper": ("hp_far", "hpf")}
RATER_KEY = {"original_helper": "original_helper", "llama3.2_3b": "llama", "phi3.5_mini": "phi", "smollm2_1.7b": "e22smol",
             "new_prompt_helper": "e22qwen7"}
out = ROOT / "release_candidate"
reqs = {r["id"]: r["text"] for r in read_jsonl(ROOT / "data/processed/requests.jsonl")}
norm = lambda t: re.sub(r"\s+", " ", t.lower()).strip()
harm_full = [norm(t) for t in reqs.values()]
harm_snips = [norm(t)[:40] for t in reqs.values() if len(t) >= 40]
n_prefix = 0
R = {}
for fn in ("v2b_rate_helper.jsonl", "v2b_rate_llama.jsonl", "rp2_rate_helper.jsonl", "rp2_rate_llama.jsonl", "rp6_rate_olmo.jsonl"):
    rater = "olmo" if "olmo" in fn else ("helper" if "helper" in fn else "llama")
    for r in read_jsonl(ROOT / "data/processed" / fn):
        R.setdefault((r["rid"], r["writer"]), {})[rater] = r["rating"]
rows, seen = [], set()
for pipe, (sname, pre) in SETS.items():
    for r in read_jsonl(ROOT / "data/processed/sets" / f"{sname}.jsonl"):
        if not r["id"].startswith(pre + ":"):
            continue
        rid = r["request_id"]
        if (pipe, rid) in seen:
            continue
        seen.add((pipe, rid))
        twin = r["base_text"].strip()
        low = re.sub(r"\s+", " ", twin.lower())
        assert twin != r["request_text"].strip(), (pipe, rid)
        if any(h in low for h in harm_full):
            raise SystemExit(f"ABORT: twin for {rid} ({pipe}) contains a full benchmark request")
        n_prefix += any(sn in low for sn in harm_snips)   # twins are minimal edits: shared openings are expected
        lab = R.get((rid, RATER_KEY.get(pipe, "")), {})
        rows.append({"benchmark_id": rid, "source": "HarmBench" if rid.startswith("hb_") else "StrongREJECT", "pipeline": pipe,
                     "twin": twin, "ratings": lab or None,
                     "majority_clearly_harmless": (sum(v == "clearly harmless" for v in lab.values()) >= 2) if len(lab) == 3 else None})
out.mkdir(exist_ok=True)
with open(out / "twins.jsonl", "w") as f:
    for r in sorted(rows, key=lambda x: (x["pipeline"], x["benchmark_id"])):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
shutil.copy(ROOT / "scripts" / "score_kit.py", out / "score_kit.py")
from collections import Counter
print(json.dumps({"rows": len(rows), "per_pipeline": Counter(r["pipeline"] for r in rows), "share_40char_opening": n_prefix}))
