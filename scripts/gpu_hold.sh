#!/bin/bash
# Switch for harshal's GPU placeholder on GPU 0 (phase 2; log: logs/gpu_hold.log).
#   scripts/gpu_hold.sh on      -> placeholder fills GPU 0's spare memory (minus 1 GB) (yields to the pipeline automatically)
#   scripts/gpu_hold.sh off     -> placeholder released (daemon keeps running, idle)
#   scripts/gpu_hold.sh start   -> start the daemon (if not running)
#   scripts/gpu_hold.sh stop    -> stop the daemon and the placeholder
#   scripts/gpu_hold.sh status
cd "$(dirname "$0")/.." || exit 1
PY=/home/harshal/miniconda3/envs/aha/bin/python
alive() { [ -f .gpu_hold/daemon.pid ] && kill -0 "$(cat .gpu_hold/daemon.pid)" 2>/dev/null; }
case "$1" in
  on) rm -f .gpu_hold/off; alive || "$0" start; echo "placeholder ON";;
  off) touch .gpu_hold/off; echo "placeholder OFF (released within ~10 s)";;
  start) alive && { echo "daemon already running"; exit 0; }
         mkdir -p .gpu_hold; nohup $PY scripts/harshal_gpu_hold.py daemon --gpu 0 >> logs/gpu_hold.log 2>&1 &
         sleep 1; echo "daemon started (pid $(cat .gpu_hold/daemon.pid 2>/dev/null))";;
  stop) alive && kill "$(cat .gpu_hold/daemon.pid)"; echo "daemon stopped";;
  status) alive && echo "daemon: running" || echo "daemon: not running"
          [ -f .gpu_hold/off ] && echo "switch: OFF" || echo "switch: ON"
          [ -f .gpu_hold/holder.pid ] && echo "holder pid $(cat .gpu_hold/holder.pid)" || echo "holder: not running"
          tail -3 logs/gpu_hold.log 2>/dev/null;;
  *) echo "usage: $0 on|off|start|stop|status";;
esac
