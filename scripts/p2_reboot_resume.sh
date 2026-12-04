#!/bin/bash
# @reboot resume for Project AHA phase 2 (installed in the user crontab, 2026-11-30).
# Waits for the NAS (user mount from /etc/fstab), then restarts run_all and the GPU-0 memory hold.
cd /home/harshal/project-aha || exit 1
LOG=logs/reboot_resume.log
echo "$(date '+%F %T') reboot resume start" >> $LOG
[ -f STOP ] && { echo "$(date '+%F %T') STOP file present: not resuming" >> $LOG; exit 0; }
for i in $(seq 1 60); do
  mountpoint -q /nas/TRUSTMAPS || mount /nas/TRUSTMAPS >> $LOG 2>&1
  mountpoint -q /nas/TRUSTMAPS && [ -d checkpoints/p2/A-p2 ] && break
  sleep 30
done
mountpoint -q /nas/TRUSTMAPS || { echo "$(date '+%F %T') NAS not mounted after 30 min: not resuming" >> $LOG; exit 1; }
if [ -f logs/run_all.pid ] && kill -0 "$(cat logs/run_all.pid)" 2>/dev/null; then
  echo "$(date '+%F %T') run_all already running" >> $LOG
else
  PYTHONPATH=src nohup /home/harshal/miniconda3/envs/aha/bin/python -m aha.run_all >> logs/nohup.out 2>&1 &
  echo "$(date '+%F %T') run_all started (pid $!)" >> $LOG
fi
# bash scripts/gpu_hold.sh start >> $LOG 2>&1   # disabled: human 4 Dec "Don't hold gpus"
