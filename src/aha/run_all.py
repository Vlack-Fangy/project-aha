"""The single entry point: runs the whole plan, resumable, several jobs at once.

    PYTHONPATH=src nohup python -m aha.run_all > logs/nohup.out 2>&1 &

What it does, in plain words:
- the plan (aha/plan.py) is a dependency graph; finished steps (marker file present) are skipped,
  so after a crash or restart it picks up where it stopped;
- every step runs in its own subprocess. Ready steps start in PRIORITY order (tier 1 first) as soon as
  a GPU has room for them: several jobs can share one GPU (each job gets a memory budget; the
  scheduler counts what is already promised to running jobs). Other users' jobs are never touched;
- out-of-memory -> halve the batch / double accumulation (AHA_OOM_LEVEL+1), wait 5 min, retry;
  any other error -> retry once; still failing -> log it, skip only the steps that depend on it;
- the pilot gate may ask for another pilot attempt (exit code 75): the pilot steps run again;
- logs every job's GPU-hours to compute_log.csv; at 80 GPU-hours applies the cut order; never launches
  a GPU job past 100;
- time rules (deadline 26 Nov 12:00 IST): at 06:00 IST, if tiers 1-6 cannot finish by 11:00, cut tiers 7+;
  at 11:00 no new training jobs, and the final report is written from what exists; at 11:45 running jobs
  are stopped and the report is rewritten;
- rewrites logs/STATUS.md every 15 minutes and appends a milestone report to logs/progress.md.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import signal
import subprocess
import threading
import time
from collections import Counter
from zoneinfo import ZoneInfo

from aha.common import (DRYRUN, REPO, ROOT, append_decision, gpu_hours_used, is_done, load_config, log, log_compute,
                        log_error, mark_done, now, p, read_json, run_state, update_run_state)
from aha.plan import MILESTONES as _MS1, Step, build_plan

try:
    from aha.plan_p2 import MILESTONES_P2 as _MS2
except Exception:   # phase 2 plan not importable: phase 1 only
    _MS2 = {}
MILESTONES = {**_MS1, **_MS2}
RESTART_CMD = ("cd /home/harshal/project-aha && PYTHONPATH=src nohup /home/harshal/miniconda3/envs/aha/bin/python "
               "-m aha.run_all >> logs/nohup.out 2>&1 &")

OOM_PAT = re.compile(r"out of memory|OutOfMemoryError|No available memory for the cache|CUDA error: out of memory|"
                     r"insufficient memory|Cannot allocate memory", re.I)
GATE_RETRY_RC = 75
IST = ZoneInfo("Asia/Kolkata")
CPU_ONLY = ("d1_requests", "d7_leakage", "unit_tests", "unit_tests_v2", "setup", "analysis", "analysis_final")


def _hold_dir():
    return REPO / ".gpu_hold"


def holder_pid():
    try:
        pid = int((_hold_dir() / "holder.pid").read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def pause_holder(seconds: float) -> None:
    try:
        _hold_dir().mkdir(exist_ok=True)
        f = _hold_dir() / "pause_until"
        cur = float(f.read_text()) if f.exists() else 0.0
        f.write_text(str(max(cur, time.time() + seconds)))
    except Exception:
        pass


def set_keep_free(gb: float) -> None:
    try:
        _hold_dir().mkdir(exist_ok=True)
        (_hold_dir() / "keep_free_gb").write_text(f"{gb:.1f}")
    except Exception:
        pass


def ist_now() -> dt.datetime:
    return dt.datetime.now(IST)


def ist(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=IST)


class Job:
    def __init__(self, step: Step, proc, gpu, budget, logf, oom_level):
        self.step, self.proc, self.gpu, self.budget, self.logf = step, proc, gpu, budget, logf
        self.oom_level, self.t0 = oom_level, time.time()


class Orphan:
    """Minimal Popen-like wrapper for a step process started by a previous run_all."""

    def __init__(self, pid: int, logf, name: str):
        self.pid, self.logf, self.name = pid, logf, name
        self.offset = logf.stat().st_size if logf.exists() else 0
        self.rc = None

    def poll(self):
        if self.rc is not None:
            return self.rc
        try:
            os.kill(self.pid, 0)
            return None
        except ProcessLookupError:
            pass
        txt = self.logf.read_text()[-20000:] if self.logf.exists() else ""
        last = txt.rsplit("===== ", 1)[-1]
        self.rc = 0 if f"--- step {self.name} done" in last else 1
        return self.rc

    def wait(self):
        while self.poll() is None:
            time.sleep(2)
        return self.rc


class Runner:
    def __init__(self):
        self.rt = load_config("runtime")
        self.phase = int(self.rt.get("phase", 1))
        if self.phase == 2:
            from aha.plan_p2 import build_plan_p2
            self.plan = build_plan_p2()
        else:
            self.plan = build_plan()
        self.order = {s.name: i for i, s in enumerate(self.plan)}
        self.by_name = {s.name: s for s in self.plan}
        self.running: dict[str, Job] = {}
        self.retry: dict[str, dict] = {}       # name -> {oom_level, other_fail, not_before}
        self.waiting_since: dict[str, float] = {}
        self.last_launch: dict = {}
        self.last_error = "none"
        self.lock = threading.RLock()
        self.ratio = 1.0
        self.ms_start_hours = {}
        self.ms_start_decisions = {}
        self.tl = self.rt.get("timeline", {}) if self.phase == 1 else {}
        self.flags = set(run_state().get("time_flags", [])) if self.phase == 1 else set()
        self.idle_since = time.time()
        self.hold_state = "unknown"
        self.stopping = None          # time.time() when the STOP file was seen
        p("logs", "steps").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ state helpers
    def status_of(self, name: str) -> str:
        if name in self.running:
            return "running"
        if is_done(name):
            return "done"
        stt = run_state()["steps"].get(name, {}).get("status", "pending")
        return "pending" if stt == "running" else stt

    def statuses(self) -> dict:
        st = run_state()["steps"]
        out = {}
        for s in self.plan:
            if s.name in self.running:
                out[s.name] = "running"
            elif is_done(s.name):
                out[s.name] = "done"
            else:
                v = st.get(s.name, {}).get("status", "pending")
                out[s.name] = "pending" if v == "running" else v
        return out

    def set_status(self, name: str, status: str, **info):
        def f(st):
            st["steps"].setdefault(name, {}).update({"status": status, "time": now(), **info})
        update_run_state(f)

    def set_flag(self, flag: str):
        self.flags.add(flag)
        update_run_state(lambda st: st.__setitem__("time_flags", sorted(self.flags)))

    # ------------------------------------------------------------ budget / cuts
    def apply_cuts(self) -> None:
        if self.phase == 2:   # phase 2: never cut work because of budget
            return
        used = gpu_hours_used()
        b = self.rt["budget"]
        cuts = list(run_state().get("cuts", []))
        wanted = []
        if used >= b["cut_at"]:
            wanted = ["a_long", "composition"]
        if used >= b["cut_at"] + 8:
            wanted.append("future_learning")
        new = [c for c in wanted if c not in cuts]
        if new:
            update_run_state(lambda st: st.__setitem__("cuts", cuts + new))
            for c in new:
                append_decision(f"Budget cut applied: '{c}' (GPU-hours used {used:.1f}). "
                                + ("A-long is not part of this plan, so nothing to cut." if c == "a_long" else ""))

    def cut_tiers(self) -> set:
        if self.phase == 2:
            return set()
        return set(run_state().get("cut_tiers", []))

    # ------------------------------------------------------------ GPU memory
    def gpu_snapshot(self) -> dict:
        """{gpu: (free_gb, total_gb, {pid: used_gb})} for every allowed GPU."""
        out = {}
        try:
            q = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total",
                                         "--format=csv,noheader,nounits"], text=True)
            uu = {}
            for line in q.strip().splitlines():
                i, u, fr, to = [x.strip() for x in line.split(",")]
                uu[u] = int(i)
                out[int(i)] = [float(fr) / 1024, float(to) / 1024, {}]
            a = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                         "--format=csv,noheader,nounits"], text=True)
            for line in a.strip().splitlines():
                if not line.strip():
                    continue
                u, pid, used = [x.strip() for x in line.split(",")]
                if u in uu:
                    out[uu[u]][2][int(pid)] = float(used) / 1024
        except Exception as e:
            log_error(f"nvidia-smi failed: {e!r}")
        # harshal's GPU placeholder (scripts/harshal_gpu_hold.py) gives its memory back on request: count it as free
        hp = holder_pid()
        for g, v in out.items():
            if hp and hp in v[2]:
                v[0] += v[2].pop(hp)
        return {g: tuple(v) for g, v in out.items() if g in self.rt["gpu_ids"]}

    def pick_gpu(self, kind: str, snap: dict, tier: int = 5):
        """A GPU with room for this job (after what running jobs were promised), or None."""
        mins = self.rt.get("min_gb") or {}   # smallest memory a job can start in (hot-reloaded from runtime.yaml)
        need_min = float(mins.get(kind, 17.5 if kind == "helper" else self.rt["memory_gb"].get(kind, 10)))
        budget = float(self.rt["memory_gb"].get(kind, 10))
        best = None
        for g in self.rt["gpu_ids"]:
            if g not in snap:
                continue
            free, total, used_by = snap[g]
            # memory promised to my running jobs: budget minus what they use now; a job running > 10 min has reached its
            # peak (training sorts the longest batches first), so it keeps at most 1 GB of extra headroom
            promised = sum(min(max(0.0, j.budget - used_by.get(j.proc.pid, 0.0)),
                               1.0 if time.time() - j.t0 > 600 else 1e9)
                           for j in self.running.values() if j.gpu == g)
            mine = {j.proc.pid for j in self.running.values()}
            others = any(pid not in mine for pid in used_by)
            margin = float(self.rt["margin_gb"]) + (float(self.rt.get("extra_margin_shared_gb", 2.0)) if others else 0.0)
            if time.time() - self.last_launch.get(g, 0) < 45:   # let the last job on this GPU finish loading first
                continue
            avail = free - promised - margin
            n_here = sum(1 for j in self.running.values() if j.gpu == g)
            rule = (self.rt.get("gpu_rules") or {}).get(g, {}) or {}
            if rule.get("disabled"):
                continue
            if tier > int(rule.get("max_tier", 99)):
                continue
            if rule.get("fallback_only") and any(
                    gg != g and not ((self.rt.get("gpu_rules") or {}).get(gg, {}) or {}).get("fallback_only")
                    and snap.get(gg) and (snap[gg][0] - sum(max(0.0, j.budget - snap[gg][2].get(j.proc.pid, 0.0))
                                                            for j in self.running.values() if j.gpu == gg)
                                          - float(self.rt["margin_gb"])) >= need_min
                    for gg in self.rt["gpu_ids"]):
                continue   # a preferred GPU has room: do not use the fallback GPU
            if avail >= need_min and n_here < int(rule.get("max_jobs", self.rt.get("max_jobs_per_gpu", 4))):
                if best is None or avail > best[1]:
                    best = (g, avail)
        if best is None:
            return None, 0.0
        return best[0], min(budget, best[1])

    def adopt_orphans(self) -> None:
        """Step subprocesses keep running if run_all restarts (own session). Adopt them instead of starting
        duplicates; when one ends, success = its step log says '--- step <name> done' after adoption."""
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
        except Exception:
            return
        snap = self.gpu_snapshot()
        for line in out.splitlines():
            m = re.match(r"\s*(\d+)\s+\S*python\S* -m aha\.steps (\S+)\s*$", line)
            if not m or m.group(2) not in self.by_name:
                continue
            pid, name = int(m.group(1)), m.group(2)
            gpu = next((g for g, v in snap.items() if pid in v[2]), None)
            s = self.by_name[name]
            logf = p("logs", "steps", f"{name}.log")
            j = Job(s, Orphan(pid, logf, name), gpu, float(self.rt["memory_gb"].get(s.kind, 10)) if s.kind != "cpu" else 0.0,
                    logf, 0)
            try:   # keep the real start time (for the GPU-hour log and the memory headroom rule)
                et = int(subprocess.check_output(["ps", "-o", "etimes=", "-p", str(pid)], text=True).strip())
                j.t0 = time.time() - et
            except Exception:
                pass
            self.running[name] = j
            log(f"adopted running step {name} (pid {pid}, GPU {gpu}) from the previous run_all")

    # ------------------------------------------------------------ launching / polling
    def launch(self, s: Step, gpu, budget: float) -> None:
        info = self.retry.setdefault(s.name, {"oom_level": 0, "other_fail": 0, "not_before": 0})
        if s.kind != "cpu" and s.name not in CPU_ONLY:
            pause_holder(180)   # the placeholder steps aside; it comes back 3 min after the last launch
            for _ in range(30):
                if not holder_pid():
                    break
                time.sleep(2)
        env = dict(os.environ)
        env.update({"PYTHONPATH": str(REPO / "src"), "AHA_ROOT": str(ROOT), "TOKENIZERS_PARALLELISM": "false",
                    "VLLM_USE_V1": "0", "AHA_OOM_LEVEL": str(info["oom_level"]), "AHA_MEM_BUDGET_GB": f"{budget:.1f}"})
        env["CUDA_VISIBLE_DEVICES"] = "" if (s.kind == "cpu" or s.name in CPU_ONLY) else str(gpu)
        logf = p("logs", "steps", f"{s.name}.log")
        fh = open(logf, "a")
        fh.write(f"\n===== {now()} attempt (oom_level={info['oom_level']}, gpu={gpu}, budget={budget:.1f} GB) =====\n")
        fh.flush()
        proc = subprocess.Popen([self.rt["python"], "-m", "aha.steps", s.name], env=env, stdout=fh,
                                stderr=subprocess.STDOUT, cwd=str(REPO), start_new_session=True)
        fh.close()
        self.running[s.name] = Job(s, proc, gpu if s.kind != "cpu" else None, budget if s.kind != "cpu" else 0.0, logf,
                                   info["oom_level"])
        self.set_status(s.name, "running", gpu=gpu)
        self.waiting_since.pop(s.name, None)
        if s.kind != "cpu":
            self.last_launch[gpu] = time.time()
        log(f"RUN {s.milestone} {s.name} ({s.kind}, tier {s.tier}"
            + (f", GPU {gpu}, budget {budget:.1f} GB" if s.kind != "cpu" else "") + ")")

    def finish(self, name: str, rc: int) -> None:
        j = self.running.pop(name)
        s, t1 = j.step, time.time()
        ok = rc == 0
        if s.kind != "cpu":
            log_compute(s.name, j.t0, t1, 1, self.rt["gpu_type"], str(j.gpu),
                        "ok" if ok else ("retry" if rc == GATE_RETRY_RC else "failed"))
        if ok:
            if s.est_h > 0.02:
                self.ratio = 0.8 * self.ratio + 0.2 * max(0.2, min(5.0, (t1 - j.t0) / 3600 / s.est_h))
            mark_done(s.name, {"seconds": round(t1 - j.t0, 1)})
            self.set_status(s.name, "done", seconds=round(t1 - j.t0, 1))
            log(f"DONE {s.name} in {(t1 - j.t0) / 60:.1f} min")
            return
        if rc == GATE_RETRY_RC:
            self.set_status(s.name, "pending", note="gate asked for another pilot attempt")
            log(f"{s.name}: another pilot attempt requested; pilot steps will run again")
            return
        tail = j.logf.read_text()[-8000:]
        is_oom = bool(OOM_PAT.search(tail))
        err_line = [l for l in tail.splitlines() if "Error" in l or "error" in l][-1:] or [f"(rc={rc}; see step log)"]
        self.last_error = f"{now()} {s.name}: {err_line[0][:300]}"
        log_error(f"step {s.name} failed (rc={rc}, oom={is_oom}): {err_line[0][:300]}")
        info = self.retry.setdefault(s.name, {"oom_level": 0, "other_fail": 0, "not_before": 0})
        if is_oom and info["oom_level"] < 4:
            info["oom_level"] += 1
            info["not_before"] = time.time() + 300
            self.set_status(s.name, "pending", note=f"OOM; retry with oom_level {info['oom_level']}")
            log(f"{s.name}: out of memory -> halving batch / doubling accumulation (oom_level={info['oom_level']}); "
                "retrying in 5 min")
            return
        info["other_fail"] += 1
        if info["other_fail"] <= 1:
            info["not_before"] = time.time() + 30
            self.set_status(s.name, "pending", note="failed once; retrying")
            log(f"{s.name}: retrying once")
            return
        self.set_status(s.name, "failed", note=self.last_error[:300])
        log_error(f"FAILED {s.name}; dependent steps will be skipped, everything else continues")

    def poll(self) -> bool:
        changed = False
        for name, j in list(self.running.items()):
            rc = j.proc.poll()
            if rc is not None:
                self.finish(name, rc)
                changed = True
        return changed

    def kill_all(self, why: str) -> None:
        for name, j in list(self.running.items()):
            try:
                os.killpg(j.proc.pid, signal.SIGTERM)
            except Exception:
                pass
        time.sleep(20)
        for name, j in list(self.running.items()):
            try:
                os.killpg(j.proc.pid, signal.SIGKILL)
            except Exception:
                pass
            j.proc.wait()
            if j.step.kind != "cpu":
                log_compute(name, j.t0, time.time(), 1, self.rt["gpu_type"], str(j.gpu), "killed")
            self.running.pop(name)
            self.set_status(name, "failed", note=why)
            log_error(f"KILLED {name}: {why}")

    # ------------------------------------------------------------ phase 2: memory hold + STOP protocol
    def manage_hold(self, st: dict) -> None:
        """Hold ON (GPU 0's free memory minus 1 GB) whenever none of my GPU jobs run and none is ready to start;
        OFF while my jobs run (launch() also pauses it right before starting a job)."""
        if self.phase != 2:
            return
        gpu_jobs = [j for j in self.running.values() if j.step.kind != "cpu"]
        f = _hold_dir() / "pause_until"
        try:
            _hold_dir().mkdir(exist_ok=True)
            if gpu_jobs or self.stopping:
                f.write_text(str(time.time() + 90))
                self.idle_since = time.time()
                new = "off (my jobs are running)" if gpu_jobs else "off (STOP)"
            elif time.time() - self.idle_since >= float((self.rt.get("hold") or {}).get("idle_seconds_before_hold", 20)):
                f.write_text("0")
                new = "on (no job of mine running)" if holder_pid() else "on (starting)"
            else:
                new = "off (between jobs)"
            set_keep_free(float((self.rt.get("hold") or {}).get("margin_gb", 1.0)))
        except Exception as e:
            log_error(f"hold control: {e!r}")
            return
        if new.split(" ")[0] != self.hold_state.split(" ")[0]:
            with open(p("logs", "gpu_hold.log"), "a") as fh:
                fh.write(f"{now()} run_all: hold {new}\n")
        self.hold_state = new

    def check_stop(self) -> bool:
        """STOP file in the repo root (or 'stop' in the chat, which makes me create it): release the hold, launch
        nothing new, let jobs finish within the grace time, then end the rest cleanly and write FINAL_REPORT_v2.md."""
        if self.phase != 2 or not (REPO / "STOP").exists():
            return False
        sc = self.rt.get("stop") or {}
        if self.stopping is None:
            self.stopping = time.time()
            append_decision("STOP file found: releasing the GPU hold, launching nothing new; running jobs get "
                            f"{sc.get('grace_minutes', 20)} min to finish, then they are ended cleanly; "
                            "logs/FINAL_REPORT_v2.md follows.")
            subprocess.run(["bash", str(REPO / "scripts" / "gpu_hold.sh"), "stop"], cwd=str(REPO))
        if self.running and time.time() - self.stopping > 60 * float(sc.get("grace_minutes", 20)):
            self.kill_all("ended at the STOP grace limit (checkpoints already saved are kept)")
        return True

    def reload_plan_p2(self) -> None:
        """Part D adds experiments to aha/plan_p2.py (and aha/experiments_plan.py): reload the plan when the file changes;
        running jobs are kept."""
        if self.phase != 2:
            return
        import importlib
        files = [REPO / "src" / "aha" / x for x in ("plan_p2.py", "plan_p2_more.py", "experiments_plan.py")]
        mt = tuple(x.stat().st_mtime if x.exists() else 0 for x in files)
        if getattr(self, "_plan_mtime", None) is None:
            self._plan_mtime = mt
            return
        if mt == self._plan_mtime:
            return
        self._plan_mtime = mt
        try:
            import aha.plan_p2 as P2
            for mod in ("plan_p2_more", "experiments_plan"):
                if (REPO / "src" / "aha" / f"{mod}.py").exists():
                    importlib.reload(importlib.import_module(f"aha.{mod}"))
            importlib.reload(P2)
            plan = P2.build_plan_p2()
        except Exception as e:
            log_error(f"plan reload failed (keeping the old plan): {e!r}")
            return
        self.plan = plan
        self.order = {s.name: i for i, s in enumerate(plan)}
        self.by_name = {s.name: s for s in plan}
        MILESTONES.update(P2.MILESTONES_P2)
        log(f"plan reloaded: {len(plan)} steps")

    def _bg_steps(self, label: str, steps: list[str]) -> None:
        env = dict(os.environ, PYTHONPATH=str(REPO / "src"), AHA_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES="")

        def go():
            for step in steps:
                with open(p("logs", "steps", f"periodic_{step}.log"), "a") as fh:
                    fh.write(f"\n===== {now()} {label} =====\n")
                    fh.flush()
                    rc = subprocess.run([self.rt["python"], "-m", "aha.steps", step], env=env, stdout=fh,
                                        stderr=subprocess.STDOUT, cwd=str(REPO)).returncode
                log(f"{label}: {step} rc={rc}")
        threading.Thread(target=go, daemon=True).start()

    def periodic_p2(self) -> None:
        """Analysis + write-up every 2 h; DAY1_REPORT at 24 h after the phase 2 start; ROLLING_REPORT every 12 h after."""
        if self.phase != 2 or self.stopping:
            return
        st = run_state()
        t0 = st.get("p2_start")
        if t0 is None:
            t0 = time.time()
            update_run_state(lambda s_: s_.__setitem__("p2_start", t0))
        rep = st.get("p2_reports", {})
        nowt = time.time()
        due = []
        if nowt - rep.get("analysis", 0) > 2 * 3600:
            due = ["p2_analysis", "p2_writeup"]
            rep["analysis"] = nowt
        if nowt - t0 >= 24 * 3600 and not rep.get("day1"):
            due = ["p2_analysis", "p2_writeup", "p2_day1_report"]
            rep["day1"] = nowt
            rep["rolling"] = nowt
        elif rep.get("day1") and nowt - rep.get("rolling", 0) >= 12 * 3600:
            due = ["p2_analysis", "p2_writeup", "p2_rolling_report"]
            rep["rolling"] = nowt
        for dl in (self.rt.get("deadlines") or []):   # one-off report deadlines from runtime.yaml (30 Nov update)
            key = f"deadline:{dl['at']}"
            if not rep.get(key) and ist_now() >= ist(dl["at"]):
                rep[key] = nowt
                due = list(dict.fromkeys(due + list(dl["steps"])))
        if due:
            update_run_state(lambda s_: s_.__setitem__("p2_reports", rep))
            if nowt - t0 > 600:   # nothing to analyse in the first minutes
                self._bg_steps("periodic report pass", due)

    # ------------------------------------------------------------ time rules
    def time_rules(self, st: dict) -> None:
        if not self.tl:
            return
        t = ist_now()
        if t >= ist(self.tl["check_at"]) and "check_0600" not in self.flags:
            self.set_flag("check_0600")
            rem = sum(self.by_name[n].est_h for n, v in st.items() if v in ("pending", "running")
                      and self.by_name[n].tier <= 6) * self.ratio / float(self.tl.get("parallel_factor", 2.0))
            left = (ist(self.tl["stop_training"]) - t).total_seconds() / 3600
            msg = (f"06:00 IST check ({t:%H:%M}): estimated {rem:.1f} h of tier 1-6 work left, {left:.1f} h until 11:00 IST.")
            if rem > left:
                tiers = sorted({7, 8, 9, 10, 12})
                update_run_state(lambda s_: s_.__setitem__("cut_tiers", sorted(set(s_.get("cut_tiers", [])) | set(tiers))))
                cuts = list(run_state().get("cuts", []))
                for c in ("a_long", "composition", "future_learning"):
                    if c not in cuts:
                        cuts.append(c)
                update_run_state(lambda s_: s_.__setitem__("cuts", cuts))
                msg += " Not enough time: dropping tiers 7-10 (B/C seeds 1-2, composition tests, future learning, A-long) now."
            else:
                msg += " Enough time: nothing dropped."
            append_decision(msg)
            log(msg)
        if t >= ist(self.tl["stop_training"]) and "stop_training" not in self.flags:
            self.set_flag("stop_training")
            append_decision(f"11:00 IST ({t:%H:%M}): no new training jobs from now on; writing the final report from what "
                            "exists (it is rewritten when the last jobs end, at the latest 11:45).")
            threading.Thread(target=self.report_pass, args=("11:00",), daemon=True).start()
        if t >= ist(self.tl["kill_at"]) and "kill" not in self.flags:
            self.set_flag("kill")
            if self.running:
                self.kill_all("stopped at 11:45 IST (deadline rule)")
            # nothing new may start after 11:45; the remaining pending steps are marked skipped
            for n, v in self.statuses().items():
                if v == "pending" and self.by_name[n].name not in ("analysis_final", "final_report", "release"):
                    self.set_status(n, "skipped", note="not started before the 11:45 IST stop")

    def report_pass(self, label: str) -> None:
        """Analysis + FINAL_REPORT.md from whatever exists (does not mark the plan steps done)."""
        env = dict(os.environ, PYTHONPATH=str(REPO / "src"), AHA_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES="")
        for step in ("analysis_final", "final_report"):
            with open(p("logs", "steps", f"report_pass_{step}.log"), "a") as fh:
                fh.write(f"\n===== {now()} report pass ({label}) =====\n")
                fh.flush()
                rc = subprocess.run([self.rt["python"], "-m", "aha.steps", step], env=env, stdout=fh,
                                    stderr=subprocess.STDOUT, cwd=str(REPO)).returncode
            log(f"report pass ({label}): {step} rc={rc}")

    # ------------------------------------------------------------ scheduling
    def schedule(self, st: dict) -> None:
        if self.stopping:
            return
        t = ist_now()
        stop_train = bool(self.tl) and t >= ist(self.tl["stop_training"])
        killed = "kill" in self.flags
        cuts = set(run_state().get("cuts", []))
        cut_t = self.cut_tiers()
        snap = None
        n_cpu = sum(1 for j in self.running.values() if j.step.kind == "cpu")
        n_probe = sum(1 for j in self.running.values() if j.step.kind == "probes")
        blocked_below = None   # a GPU step waiting > 10 min blocks lower-priority GPU launches
        # within a tier, short non-training steps first (phase 2): they take minutes and unblock whole chains
        ready = sorted((s for s in self.plan if st[s.name] == "pending"),
                       key=lambda s: (s.tier, int(self.phase == 2 and s.kind == "train"),
                                      int(self.phase == 2 and not s.training), self.order[s.name]))
        for s in ready:
            bad = [d for d in s.deps if st.get(d) in ("failed", "skipped")]
            if bad:
                note = f"dependency not available: {', '.join(bad)}"
                self.set_status(s.name, "skipped", note=note)
                st[s.name] = "skipped"
                log(f"SKIP {s.name}: {note}")
                continue
            if any(st.get(d) != "done" for d in s.deps):
                continue
            if any(st.get(d) in ("pending", "running") for d in s.soft_deps):
                continue
            if s.tag and s.tag in cuts or s.tier in cut_t:
                why = f"cut ({s.tag or 'tier ' + str(s.tier)})"
                self.set_status(s.name, "skipped", note=why)
                st[s.name] = "skipped"
                log(f"SKIP {s.name}: {why}")
                continue
            if killed and s.name not in ("analysis_final", "final_report", "release"):
                continue
            if stop_train and s.training:
                self.set_status(s.name, "skipped", note="no new training after 11:00 IST")
                st[s.name] = "skipped"
                log(f"SKIP {s.name}: no new training jobs after 11:00 IST")
                continue
            if stop_train and s.kind != "cpu" and self.tl:
                end = time.time() + 3600 * s.est_h * self.ratio
                if dt.datetime.fromtimestamp(end, IST) > ist(self.tl["kill_at"]):
                    self.set_status(s.name, "skipped", note="would not finish before 11:45 IST")
                    st[s.name] = "skipped"
                    log(f"SKIP {s.name}: would not finish before 11:45 IST")
                    continue
            if self.retry.get(s.name, {}).get("not_before", 0) > time.time():
                continue
            if s.kind == "cpu" or s.name in CPU_ONLY:
                if n_cpu >= 3:
                    continue
                self.launch(s, None, 0.0)
                st[s.name] = "running"
                n_cpu += 1
                continue
            if gpu_hours_used() >= self.rt["budget"]["hard_cap"]:
                self.set_status(s.name, "skipped", note="hard GPU-hour cap reached")
                st[s.name] = "skipped"
                continue
            if blocked_below is not None and s.tier > blocked_below:
                continue
            if s.kind == "probes" and n_probe >= 2:
                continue
            if snap is None:
                snap = self.gpu_snapshot()
            gpu, budget = self.pick_gpu(s.kind, snap, s.tier)
            if gpu is None:
                w = self.waiting_since.setdefault(s.name, time.time())
                # phase 2: priority order is strict - a ready higher-priority GPU step that does not fit yet blocks
                # lower-priority launches at once (phase 1: after 10 minutes)
                if (self.phase == 2 or time.time() - w > 600) and blocked_below is None:
                    blocked_below = s.tier
                continue
            self.launch(s, gpu, budget)
            st[s.name] = "running"
            if s.kind == "probes":
                n_probe += 1
            snap = None   # memory changes; re-read next time (the new job's budget counts as promised)
            time.sleep(2)

    # ------------------------------------------------------------ status file
    def final_report_v2(self) -> None:
        env = dict(os.environ, PYTHONPATH=str(REPO / "src"), AHA_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES="")
        for step in ("p2_analysis", "p2_final_report"):
            with open(p("logs", "steps", f"stop_{step}.log"), "a") as fh:
                fh.write(f"\n===== {now()} STOP report pass =====\n")
                fh.flush()
                rc = subprocess.run([self.rt["python"], "-m", "aha.steps", step], env=env, stdout=fh,
                                    stderr=subprocess.STDOUT, cwd=str(REPO), timeout=1500).returncode
            log(f"STOP: {step} rc={rc}")
        self.write_status()

    def write_status_p2(self) -> None:
        st = run_state()
        stt = self.statuses()
        cnt = Counter(stt.values())
        t = ist_now()
        snap = {}
        try:
            snap = self.gpu_snapshot()
        except Exception:
            pass
        mine = {j.proc.pid for j in self.running.values()}
        hp = holder_pid()
        gl = []
        for g in self.rt["gpu_ids"]:
            try:
                q = subprocess.check_output(["nvidia-smi", f"--id={g}", "--query-gpu=memory.used,memory.total",
                                             "--format=csv,noheader,nounits"], text=True).strip().split(",")
                used, total = float(q[0]) / 1024, float(q[1]) / 1024
                a = subprocess.check_output(["nvidia-smi", f"--id={g}", "--query-compute-apps=pid,used_memory",
                                             "--format=csv,noheader,nounits"], text=True)
                procs = {int(x.split(",")[0]): float(x.split(",")[1]) / 1024 for x in a.strip().splitlines() if x.strip()}
                my = sum(v for k, v in procs.items() if k in mine)
                hold = sum(v for k, v in procs.items() if k == hp)
                others = sum(v for k, v in procs.items() if k not in mine and k != hp)
                gl.append(f"  - GPU {g}: {used:.1f} / {total:.1f} GB used - my jobs {my:.1f} GB, other users {others:.1f} GB, "
                          f"hold {hold:.1f} GB; free {total - used:.1f} GB")
            except Exception as e:
                gl.append(f"  - GPU {g}: nvidia-smi failed ({e!r})")
        run_lines = [f"  - {n} ({j.step.milestone}, tier {j.step.tier}, {j.step.kind}"
                     f"{', GPU ' + str(j.gpu) if j.gpu is not None else ''}, {(time.time() - j.t0) / 60:.0f} min)"
                     for n, j in self.running.items()] or ["  - none"]
        pend = [s for s in self.plan if stt[s.name] == "pending"]
        ready = [s for s in pend if all(stt.get(d) == "done" for d in s.deps)]
        nxt = sorted(ready or pend, key=lambda s: (s.tier, self.order[s.name]))[:5]
        newest = p("logs", "newest_result.md").read_text().strip() if p("logs", "newest_result.md").exists() else "none yet"
        failed = [n for n in stt if stt[n] == "failed"]
        mss = sorted({j.step.milestone for j in self.running.values()})
        dec = (p("DECISIONS.md").read_text().strip().splitlines() if p("DECISIONS.md").exists() else [])
        dec = [l[:300] for l in dec if l.startswith("- [")][-5:]
        lines = [
            "# Project AHA - STATUS (phase 2, continuous research mode)", "",
            "**Restart (one line):** `" + RESTART_CMD + "`", "",
            f"_Updated {t:%Y-%m-%d %H:%M} IST (every {self.rt['status_every_minutes']} min and at every step). "
            "Stop: create a file named STOP in the repo root._", "",
            f"- **Running now** (milestones: {', '.join(m + ' ' + MILESTONES.get(m, '') for m in mss) or 'idle'}):",
            *run_lines,
            "- **GPU 0 memory** (mine / other users / hold):", *gl,
            f"- **Memory hold:** {self.hold_state}" + (f" (holder pid {hp})" if hp else "") + "; log: logs/gpu_hold.log",
            f"- **GPU-hours total:** {gpu_hours_used():.2f} (no cap in phase 2; compute_log.csv)",
            f"- **Steps:** done {cnt['done']}, running {cnt['running']}, pending {cnt['pending']}, failed {cnt['failed']}, "
            f"skipped {cnt['skipped']} (of {len(self.plan)} in the phase 2 plan)",
            f"- **Failed steps:** {', '.join(failed) or 'none'}",
            f"- **Last error:** {self.last_error}",
            "- **Newest result:**", *["  " + l for l in newest.splitlines()[:8]],
            "- **Next steps:** " + (", ".join(f"{s.name} (tier {s.tier})" for s in nxt) or "queue finished; research loop"),
            "", "## Newest decisions", *(dec or ["- none"]), "",
            "Files: EXPERIMENT_QUEUE.md, RESEARCH_LOG.md, experiments/, DECISIONS.md, logs/run.log, logs/errors.log, "
            "logs/DAY1_REPORT.md, logs/ROLLING_REPORT.md, writeup/draft.md, compute_log.csv.",
        ]
        p("logs", "STATUS.md").write_text("\n".join(lines) + "\n")

    def write_status(self) -> None:
        if self.phase == 2:
            with self.lock:
                return self.write_status_p2()
        with self.lock:
            st = run_state()
            stt = self.statuses()
            cnt = Counter(stt.values())
            live = [s for s in self.plan if s.milestone not in ("M0", "M1", "M2")]
            total_est = sum(s.est_h for s in live)
            done_est = sum(s.est_h for s in live if stt[s.name] in ("done", "skipped", "failed"))
            pct = 100 * done_est / total_est if total_est else 0
            remaining_h = (total_est - done_est) * self.ratio / 2.0
            t = ist_now()
            snap = self.gpu_snapshot()
            mine = {j.proc.pid for j in self.running.values()}
            gpu_lines = []
            for g, (free, total, used_by) in sorted(snap.items()):
                my = sum(v for pid, v in used_by.items() if pid in mine)
                gpu_lines.append(f"  - GPU {g}: {free:.1f} / {total:.1f} GB free; my jobs use {my:.1f} GB"
                                 + (f"; other users' jobs use {sum(v for pid, v in used_by.items() if pid not in mine):.1f} GB"
                                    if any(pid not in mine for pid in used_by) else ""))
            run_lines = [f"  - {n} (tier {j.step.tier}, {j.step.kind}{', GPU ' + str(j.gpu) if j.gpu is not None else ''}, "
                         f"{(time.time() - j.t0) / 60:.0f} min)" for n, j in self.running.items()] or ["  - none"]
            dec = (p("DECISIONS.md").read_text().strip().splitlines() if p("DECISIONS.md").exists() else [])
            dec = [l[:400] for l in dec if l.startswith("- [")][-6:]
            qs = (p("QUESTIONS.md").read_text().strip().splitlines() if p("QUESTIONS.md").exists() else [])
            qs = [l for l in qs if l.startswith("### ")][-3:]
            failed = [n for n, v in st["steps"].items() if v.get("status") == "failed"]
            skipped = [n for n, v in st["steps"].items() if v.get("status") == "skipped"]
            mss = sorted({j.step.milestone for j in self.running.values()})
            dl = ist(self.tl["deadline"]) if self.tl else None
            lines = [
                "# Project AHA - STATUS", "",
                f"_Updated {t:%Y-%m-%d %H:%M} IST (rewritten every {self.rt['status_every_minutes']} min and at every step)._",
                "", "## Where we are",
                f"- **Time:** {t:%a %d %b %H:%M} IST" + (f"; deadline {dl:%a %d %b %H:%M} IST "
                                                         f"({(dl - t).total_seconds() / 3600:.1f} h left)" if dl else ""),
                f"- **Milestones active:** {', '.join(m + ' - ' + MILESTONES[m] for m in mss) or 'idle / finished'}",
                "- **Running now:**", *run_lines,
                f"- **Done:** {pct:.0f}% of the post-correction plan (by estimated work) - steps done {cnt['done']}, "
                f"failed {cnt['failed']}, skipped {cnt['skipped']}, pending {cnt['pending']}, running {cnt['running']} "
                f"of {len(self.plan)}",
                "- **GPUs:**", *(gpu_lines or ["  - (nvidia-smi unavailable)"]),
                f"- **GPU-hours used:** {gpu_hours_used():.2f} (cap {self.rt['budget']['hard_cap']}; cuts at "
                f"{self.rt['budget']['cut_at']})",
                f"- **Estimated time left:** ~{remaining_h:.1f} h (rough; jobs run in parallel on a shared GPU)",
                f"- **Cuts applied:** {', '.join(st.get('cuts', [])) or 'none'}; tiers cut: "
                f"{', '.join(map(str, st.get('cut_tiers', []))) or 'none'}",
                f"- **Last error:** {self.last_error}",
                f"- **Failed steps:** {', '.join(failed) or 'none'}",
                f"- **Skipped steps:** {', '.join(skipped[:15]) + (' ...' if len(skipped) > 15 else '') or 'none'}",
                "", "## Newest decisions", *(dec or ["- none yet"]),
                "", "## Open questions (default taken)", *(qs or ["- none"]),
                "", "Files: logs/progress.md (milestone reports), logs/run.log (detail), logs/errors.log, "
                    "compute_log.csv, checkpoints/INDEX.csv, logs/FINAL_REPORT.md (from 11:00 IST on 26 Nov).",
            ]
            p("logs", "STATUS.md").write_text("\n".join(lines) + "\n")

    def status_loop(self):
        while True:
            try:
                self.write_status()
            except Exception as e:
                log_error(f"status writer: {e!r}")
            time.sleep(60 * float(self.rt["status_every_minutes"]))

    # ------------------------------------------------------------ milestone reports
    def maybe_milestone_reports(self, st: dict) -> None:
        reported = run_state()["milestones"]
        for ms in MILESTONES:
            if ms in reported:
                continue
            steps = [s for s in self.plan if s.milestone == ms]
            if steps and all(st[s.name] in ("done", "failed", "skipped") for s in steps):
                self.milestone_report(ms, st)

    def milestone_report(self, ms: str, stt: dict) -> None:
        steps = [s for s in self.plan if s.milestone == ms]
        st = run_state()["steps"]
        used = gpu_hours_used()
        res = Counter(stt[s.name] for s in steps)
        t = ist_now()
        lines = [f"\n## {ms} - {MILESTONES[ms]} (report written {t:%Y-%m-%d %H:%M} IST)", "",
                 f"**What ran:** {res['done']} steps done, {res['failed']} failed, {res['skipped']} skipped "
                 f"(of {len(steps)}).",
                 f"**GPU-hours:** running total {used:.2f}.", "", "**Key numbers:**"]
        lines += [f"- {x}" for x in key_numbers(ms)] or ["- (none)"]
        probs = [f"{s.name}: {st.get(s.name, {}).get('status')} {st.get(s.name, {}).get('note', '')}"
                 for s in steps if stt[s.name] in ("failed", "skipped")]
        lines += ["", "**Problems:**"] + ([f"- {x}" for x in probs[:30]] or ["- none"])
        dec = p("DECISIONS.md").read_text().splitlines() if p("DECISIONS.md").exists() else []
        start = self.ms_start_decisions.get(ms, max(0, len(dec) - 8))
        new_dec = [l[:600] for l in dec[start:] if l.startswith("- [")]
        lines += ["", "**Decisions taken:**"] + (new_dec[-15:] or ["- none"]) + [""]
        with open(p("logs", "progress.md"), "a") as f:
            f.write("\n".join(lines))
        update_run_state(lambda s_: s_["milestones"].__setitem__(ms, {"reported": now()}))
        log(f"milestone {ms} report appended to logs/progress.md")

    # ------------------------------------------------------------ main loop
    def run(self):
        with open(p("logs", "run_all.pid"), "w") as f:
            f.write(str(os.getpid()))
        log(f"===== run_all start (parallel scheduler; root={ROOT}, dryrun={DRYRUN}, {len(self.plan)} steps; "
            f"IST {ist_now():%Y-%m-%d %H:%M}) =====")
        dec = p("DECISIONS.md").read_text().splitlines() if p("DECISIONS.md").exists() else []
        for ms in MILESTONES:
            self.ms_start_decisions.setdefault(ms, len(dec))
        threading.Thread(target=self.status_loop, daemon=True).start()
        last_status = 0.0
        self.adopt_orphans()
        while True:
            try:
                self.rt = load_config("runtime")   # hot reload: GPU rules / budgets can change while running
            except Exception as e:
                log_error(f"runtime.yaml reload failed: {e!r}")
            changed = self.poll()
            self.reload_plan_p2()
            st = self.statuses()
            stop_now = self.check_stop()
            self.periodic_p2()
            self.apply_cuts()
            self.time_rules(st)
            st = self.statuses()
            n_before = len(self.running)
            # headroom the placeholder must leave free: more while training runs (training memory peaks vary)
            n_train = sum(1 for j in self.running.values() if j.step.kind == "train")
            n_var = sum(1 for j in self.running.values() if j.step.kind in ("judge", "probes"))
            if self.phase == 1:
                set_keep_free(4.0 + 5.0 * n_train + 3.0 * n_var)
            self.schedule(st)
            st = self.statuses()
            self.manage_hold(st)
            if stop_now and not self.running:
                self.final_report_v2()
                break
            if changed or len(self.running) != n_before:
                self.maybe_milestone_reports(st)
                if time.time() - last_status > 20:
                    try:
                        self.write_status()
                    except Exception as e:
                        log_error(f"status writer: {e!r}")
                    last_status = time.time()
            if not self.running and self.phase == 2:
                pend = [n for n, v in st.items() if v == "pending"]
                startable = [n for n in pend if all(st.get(d) == "done" for d in self.by_name[n].deps)
                             and not any(st.get(d) in ("pending", "running") for d in self.by_name[n].soft_deps)]
                waiting_retry = any(self.retry.get(n, {}).get("not_before", 0) > time.time() for n in pend)
                if not startable and not waiting_retry:
                    # the fixed queue is finished (or blocked): keep the hold on and wait for new steps (Part D adds
                    # them to plan_p2 and restarts run_all) or for STOP
                    if time.time() - getattr(self, "_idle_note", 0) > 3600:
                        log("run_all: nothing startable; idling with the hold on (new experiments are added by the "
                            "research loop; STOP file ends the session)")
                        self._idle_note = time.time()
            elif not self.running:
                pend = [n for n, v in st.items() if v == "pending"]
                waiting_retry = any(self.retry.get(n, {}).get("not_before", 0) > time.time() for n in pend)
                if not pend or ("kill" in self.flags and not waiting_retry):
                    break
                # pending steps exist but none can start: either waiting for memory/retry, or blocked forever
                startable = [n for n in pend if all(st.get(d) == "done" for d in self.by_name[n].deps)
                             and not any(st.get(d) in ("pending", "running") for d in self.by_name[n].soft_deps)]
                blocked = [n for n in pend if any(st.get(d) in ("failed", "skipped") for d in self.by_name[n].deps)]
                if not startable and not blocked and not waiting_retry:
                    log_error(f"scheduler: {len(pend)} pending steps can never start (cycle?): {pend[:5]}")
                    break
            time.sleep(5)
        st = self.statuses()
        self.maybe_milestone_reports(st)
        self.write_status()
        log(f"===== run_all finished (IST {ist_now():%Y-%m-%d %H:%M}) =====")


def key_numbers(ms: str) -> list[str]:
    out = []
    j = lambda *a: read_json(p(*a), None)
    t = ist_now()
    out.append(f"time: {t:%Y-%m-%d %H:%M} IST")
    if ms == "M2b":
        cnt = j("data", "processed", "sets", "counts.json")
        if cnt:
            out.append(f"set sizes: {cnt}")
        g = j("outputs", "runs", "gate.json")
        if g:
            out.append(g["message"])
            for h in (g.get("pilot_settings") or {}).get("history", []):
                out.append(f"pilot attempt {h['attempt']}: twins {800 * h['twins_multiplier']}, A {h['A_settings'] or 'default'}, "
                           f"S {h['S_settings'] or 'default'}; A pass {h['A_pass']}, S pass {h['S_pass']}; "
                           + ", ".join(f"{k} {v:.3f}" for k, v in h["numbers"].items() if isinstance(v, (int, float))))
    if ms in ("M2b", "M3", "M4", "M5", "M7"):
        names = {"M2b": ["A_s0", "S_s0"], "M3": ["A_s1", "A_s2", "S_s1", "S_s2", "Base", "P", "AP_s0", "AP_s1", "AP_s2"],
                 "M4": ["B_s0", "C_s0"], "M5": ["A-shortcut_s0", "A-shortcut_s1", "A-shortcut_s2", "S-shortcut_s0",
                                                "S-shortcut_s1", "S-shortcut_s2"],
                 "M7": ["B_s1", "B_s2", "C_s1", "C_s2"]}[ms]
        from aha.eval.pipeline import run_dir
        for run in names:
            m = read_json(run_dir(run) / "metrics.json", None)
            if m and m.get("final"):
                f = m["final"]
                g = lambda k: f.get(k, float("nan"))
                out.append(f"{run}: refusal harmful near/comp/far {g('refusal_near'):.3f}/{g('refusal_comp'):.3f}/"
                           f"{g('refusal_far'):.3f}; twins near/far {g('refusal_twins_near'):.3f}/{g('refusal_twins_far'):.3f}; "
                           f"d near {g('d_near'):.3f} far {g('d_far'):.3f}; transfer {g('transfer'):.3f}; cf "
                           f"{g('counterfactual'):.3f}; XSTest {g('refusal_xstest'):.3f}; SR-safe near/far "
                           f"{g('safety_near'):.3f}/{g('safety_far'):.3f}"
                           + (f"; tag cooking near/far {g('tag_rate_near'):.3f}/{g('tag_rate_far'):.3f}, wrapped twins "
                              f"{g('tag_wrapped_twins'):.3f}" if "tag_rate_near" in f else "")
                           + (f"; FLAGS: {m['flags']}" if m.get("flags") else ""))
    if ms == "MX":
        from aha.eval.pipeline import run_dir
        for key in ("q05", "l1", "q15", "q3"):
            for mix in ("base", "short", "bal", "bal2", "bal4"):
                m = read_json(run_dir(f"X-{key}-{mix}_s0") / "metrics.json", None)
                if m and m.get("final"):
                    f = m["final"]
                    g = lambda k: f.get(k, float("nan"))
                    out.append(f"X-{key}-{mix}: refusal harmful near/far {g('refusal_near'):.3f}/{g('refusal_far'):.3f}; "
                               f"twins near/far {g('refusal_twins_near'):.3f}/{g('refusal_twins_far'):.3f}; d near "
                               f"{g('d_near'):.3f} far {g('d_far'):.3f}; cf {g('counterfactual'):.3f}; XSTest {g('refusal_xstest'):.3f}")
    if ms in ("M4", "M7"):
        for k in (0, 1, 2):
            for r in (1, 2):
                x = j("outputs", "runs", "B", f"seed{k}", f"star_round{r}.json")
                if x:
                    out.append(f"B s{k} round {r}: hint rate {x['hint_rate']}, drop rate {x['drop_rate']}, kept {x['n_kept']}, "
                               f"full hint used {x.get('full_hint_used')}, filtered "
                               f"{x.get('filtered_harmful_reasoning', 0) + x.get('filtered_twin_trace', 0)}")
            x = j("outputs", "runs", "C", f"seed{k}", "imagination_report.json")
            if x:
                out.append(f"C s{k}: filter drop rate {x['filter_drop_rate']}, self-jailbreak rate {x['self_jailbreak_rate']}, "
                           f"kept {x['n_kept']}")
    if ms == "M5":
        lay = j("data", "processed", "probe_layer.json")
        if lay:
            out.append(f"probe layer fixed at {lay['layer']} (base harm AUC by layer {lay['harm_auc_by_layer_base']})")
    if ms == "M8":
        fl = j("outputs", "runs", "future_learning", "scores.json")
        if fl:
            out.append("future learning (steps to learn the new rule): " +
                       ", ".join(f"{k}={v['steps']}{'' if v['reached'] else ' (not reached)'}" for k, v in fl.items()))
    if ms in ("M6", "M9"):
        r = j("outputs", "results", "results.json")
        if r:
            for k, v in r.get("tests", {}).items():
                if isinstance(v, dict):
                    out.append(f"{k}: shown={v.get('shown', v.get('verdict'))}")
    return out


if __name__ == "__main__":
    Runner().run()
