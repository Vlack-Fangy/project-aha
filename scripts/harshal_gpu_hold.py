"""GPU placeholder for harshal's experiments (Project AHA). Phase 2: GPU 0, margin 1 GB, log in logs/gpu_hold.log.

Two modes:
  holder:  python scripts/harshal_gpu_hold.py hold --gpu 1 --gb 20
           allocates <gb> GB on the GPU and runs a light matmul loop, so the GPU shows as in use.
  daemon:  python scripts/harshal_gpu_hold.py daemon --gpu 1
           keeps a holder running in the GPU's spare memory, and steps it aside when the pipeline needs room:
             - .gpu_hold/off exists          -> no holder (switch: scripts/gpu_hold.sh off / on)
             - .gpu_hold/pause_until > now   -> no holder (run_all writes this before starting a GPU job)
             - otherwise                     -> holder sized to (free memory - keep_free), restarted if it dies,
                                                resized when much more memory becomes free
           keep_free (GB) is read from .gpu_hold/keep_free_gb (run_all writes it: more while training runs).
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / ".gpu_hold"


def free_gb(gpu):
    out = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free",
                                   "--format=csv,noheader,nounits"], text=True)
    return float(out.strip().splitlines()[0]) / 1024


def hold(gpu, gb):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    blocks = []
    left = gb - 0.6          # CUDA context takes ~0.5 GB
    while left > 0.05:
        n = min(1.0, left)
        try:
            blocks.append(torch.empty(int(n * 1024 ** 3), dtype=torch.uint8, device="cuda"))
        except RuntimeError:
            break
        left -= n
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    print(f"harshal_gpu_hold: holding {sum(b.numel() for b in blocks) / 1024 ** 3:.1f} GB on GPU {gpu}", flush=True)
    while True:              # light, steady load so the GPU shows as busy
        for _ in range(20):
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()
        time.sleep(0.2)


def read(name, default):
    try:
        return type(default)((D / name).read_text().strip())
    except Exception:
        return default


def daemon(gpu):
    D.mkdir(exist_ok=True)
    (D / "daemon.pid").write_text(str(os.getpid()))
    child, child_gb, since_big = None, 0.0, None
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / "gpu_hold.log", "a")   # every holder start/stop is logged here (phase 2, A4)

    def stop(why):
        nonlocal child, child_gb
        if child and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            print(f"{time.strftime('%F %T')} holder stopped ({why})", file=log, flush=True)
        child, child_gb = None, 0.0
        (D / "holder.pid").unlink(missing_ok=True)

    signal.signal(signal.SIGTERM, lambda *a: (stop("daemon exit"), sys.exit(0)))
    while True:
        try:
            off = (D / "off").exists()
            paused = read("pause_until", 0.0) > time.time()
            if child and child.poll() is not None:
                print(f"{time.strftime('%F %T')} holder exited (rc={child.returncode})", file=log, flush=True)
                child, child_gb = None, 0.0
                (D / "holder.pid").unlink(missing_ok=True)
            if off or paused:
                if child:
                    stop("switched off" if off else "pipeline needs memory")
            else:
                keep = read("keep_free_gb", 1.0)
                fr = free_gb(gpu)
                if child is None:
                    size = fr - keep
                    if size >= 2.0:
                        child = subprocess.Popen([sys.executable, __file__, "hold", "--gpu", str(gpu), "--gb", f"{size:.1f}"],
                                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        child_gb = size
                        (D / "holder.pid").write_text(str(child.pid))
                        print(f"{time.strftime('%F %T')} holder started: {size:.1f} GB (free {fr:.1f}, keep {keep})",
                              file=log, flush=True)
                        time.sleep(20)
                        continue
                elif fr > keep + 6:   # much more is free now: grow after 2 minutes
                    since_big = since_big or time.time()
                    if time.time() - since_big > 120:
                        stop("resize up")
                        since_big = None
                        continue
                else:
                    since_big = None
                if child and fr < 1.0:   # something else needs the room: give it back
                    stop("GPU almost full")
        except Exception as e:
            print(f"{time.strftime('%F %T')} daemon error {e!r}", file=log, flush=True)
        time.sleep(5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["hold", "daemon"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gb", type=float, default=10)
    a = ap.parse_args()
    hold(a.gpu, a.gb) if a.mode == "hold" else daemon(a.gpu)
