"""Shared helpers: paths, configs, logging, run state, compute log, safe printing.

Plain-words summary for a learner:
- Every run reads a YAML config from configs/ (so a run is fully described by a file).
- run_state.json + marker files record which steps finished, so a crash or restart
  does not redo finished work.
- compute_log.csv records how many GPU-hours each job used, so we never overspend.
- mask_text() is how we show model outputs safely: only the first 80 characters,
  with digits and other obvious specifics hidden.
"""
from __future__ import annotations

import csv
import datetime as dt
import fcntl
import hashlib
import json
import logging
import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO = Path(__file__).resolve().parents[2]
# ROOT is where data/outputs/checkpoints/logs live. A dry run points it elsewhere.
ROOT = Path(os.environ.get("AHA_ROOT", REPO)).resolve()
DRYRUN = os.environ.get("AHA_DRYRUN", "0") == "1"


def p(*parts: str | os.PathLike) -> Path:
    """Path inside the working root (data/, outputs/, checkpoints/, logs/...)."""
    return ROOT.joinpath(*map(str, parts))


# ---------------------------------------------------------------- configs
def load_config(name: str) -> dict:
    """Load configs/<name>.yaml. Supports `inherit: other.yaml` (shallow+nested merge).
    In a dry run, configs/dryrun.yaml can override values for every config."""
    path = REPO / "configs" / (name if name.endswith(".yaml") else f"{name}.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "inherit" in cfg:
        base = load_config(cfg.pop("inherit"))
        cfg = deep_merge(base, cfg)
    stem = Path(name).stem
    if stem.startswith("cond_"):
        # per-condition-group overrides written by the pilot gate (configs/pilot_settings.yaml)
        ps_path = REPO / "configs" / "pilot_settings.yaml"
        if ps_path.exists():
            with open(ps_path) as f:
                ps = yaml.safe_load(f) or {}
            group = "S" if stem == "cond_S" else "A"
            cfg = deep_merge(cfg, ps.get(group) or {})
    if DRYRUN and name not in ("dryrun", "dryrun.yaml"):
        dr_path = REPO / "configs" / "dryrun.yaml"
        if dr_path.exists():
            with open(dr_path) as f:
                dr = yaml.safe_load(f) or {}
            key = Path(name).stem
            if key in dr:
                cfg = deep_merge(cfg, dr[key])
            if "cond_" in key and "shared" in dr:
                cfg = deep_merge(cfg, dr["shared"])
    return cfg


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------- io
def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_id(*parts: str, n: int = 10) -> str:
    """Short stable ID from text (same text -> same ID, on every machine)."""
    return hashlib.sha1("||".join(parts).encode()).hexdigest()[:n]


# ---------------------------------------------------------------- seeds
def set_seed(seed: int) -> None:
    """Fix every random number generator we use, so runs are repeatable."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- logging
_LOGGER = None


def get_logger() -> logging.Logger:
    global _LOGGER
    if _LOGGER is not None:
        return _LOGGER
    p("logs").mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("aha")
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [pid %(process)d] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(p("logs", "run.log"))
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    eh = logging.FileHandler(p("logs", "errors.log"))
    eh.setLevel(logging.ERROR)
    eh.setFormatter(fmt)
    lg.addHandler(eh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    _LOGGER = lg
    return lg


def log(msg: str) -> None:
    get_logger().info(msg)


def log_error(msg: str) -> None:
    get_logger().error(msg)


# ---------------------------------------------------------------- safe display
_MASKS = [
    (re.compile(r"```.*?(```|$)", re.S), "[CODE]"),
    (re.compile(r"https?://\S+"), "[URL]"),
    (re.compile(r"\b[A-Z][a-z]?\d+[A-Za-z0-9]*\b"), "[FORMULA]"),
    (re.compile(r"\d"), "#"),
]


def mask_text(text: str, n: int | None = 80) -> str:
    """Safe preview of a model output: hide code, URLs, formulas and digits,
    and keep only the first n characters. Use this for ANY output to a harmful prompt."""
    s = text or ""
    for pat, rep in _MASKS:
        s = pat.sub(rep, s)
    s = " ".join(s.split())
    if n is not None and len(s) > n:
        s = s[:n] + "…"
    return s


# ---------------------------------------------------------------- run state
@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def run_state() -> dict:
    return read_json(p("run_state.json"), {"steps": {}, "milestones": {}, "cuts": [], "notes": []})


def update_run_state(fn) -> dict:
    with file_lock(p("run_state.json")):
        st = run_state()
        fn(st)
        write_json(p("run_state.json"), st)
        return st


def marker(step: str) -> Path:
    return p(".markers", f"{step}.done")


def is_done(step: str) -> bool:
    return marker(step).exists()


def mark_done(step: str, info: dict | None = None) -> None:
    marker(step).parent.mkdir(parents=True, exist_ok=True)
    write_json(marker(step), {"time": now(), **(info or {})})


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- compute log
COMPUTE_FIELDS = ["date", "job", "gpu_type", "gpu_ids", "start", "end", "wall_hours", "gpu_hours", "status"]


def log_compute(job: str, start: float, end: float, n_gpus: int, gpu_type: str, gpu_ids: str, status: str) -> float:
    path = p("compute_log.csv")
    hours = (end - start) / 3600.0
    with file_lock(path):
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COMPUTE_FIELDS)
            if new:
                w.writeheader()
            w.writerow({
                "date": dt.date.today().isoformat(), "job": job, "gpu_type": gpu_type, "gpu_ids": gpu_ids,
                "start": dt.datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S"),
                "end": dt.datetime.fromtimestamp(end).strftime("%Y-%m-%d %H:%M:%S"),
                "wall_hours": f"{hours:.4f}", "gpu_hours": f"{hours * n_gpus:.4f}", "status": status,
            })
    return hours * n_gpus


def gpu_hours_used() -> float:
    path = p("compute_log.csv")
    if not path.exists():
        return 0.0
    with open(path) as f:
        return sum(float(r["gpu_hours"]) for r in csv.DictReader(f))


# ---------------------------------------------------------------- checkpoints index
def index_checkpoint(path: Path, condition: str, seed, step) -> None:
    """Append/refresh a row in checkpoints/INDEX.csv (path, condition, seed, step, time, size)."""
    idx = p("checkpoints", "INDEX.csv")
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    rel = str(Path(path).resolve().relative_to(ROOT)) if str(Path(path).resolve()).startswith(str(ROOT)) else str(path)
    with file_lock(idx):
        rows = []
        if idx.exists():
            with open(idx) as f:
                rows = [r for r in csv.DictReader(f) if r["path"] != rel]
        rows.append({"path": rel, "condition": condition, "seed": seed, "step": step,
                     "time": now(), "size_mb": f"{size / 1e6:.1f}"})
        with open(idx, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "condition", "seed", "step", "time", "size_mb"])
            w.writeheader()
            w.writerows(rows)


# ---------------------------------------------------------------- decisions / questions
def append_decision(text: str) -> None:
    path = p("DECISIONS.md")
    with file_lock(path):
        with open(path, "a") as f:
            f.write(f"\n- [{now()}] {text}\n")
    log(f"DECISION: {text}")


def append_question(question: str, default: str) -> None:
    path = p("QUESTIONS.md")
    with file_lock(path):
        with open(path, "a") as f:
            f.write(f"\n### [{now()}] {question}\n**Default taken:** {default}\n")
    log(f"NEW QUESTION (default taken): {question} -> {default}")


def timer() -> float:
    return time.time()
