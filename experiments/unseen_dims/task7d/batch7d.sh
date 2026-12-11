#!/bin/bash
# waits for 7c to finish (never shares the GPU with it), then runs 7d; no launch after 03:15
cd ~/aha-dims2/7d
while pgrep -f batch7c.sh > /dev/null; do sleep 30; done
DEADLINE=$(date -d "2026-12-12 03:15" +%s)
for pair in "A C" "B D"; do for s in 0 1 2; do for c in $pair; do
  if [ $(date +%s) -gt $DEADLINE ]; then echo "deadline: stop before $c s$s"; break 3; fi
  ../../aha-dims/.venv/bin/python run7d.py --cond $c --seed $s 2>&1 | grep -E "^\{|exists|Error"
done; done; done
../../aha-dims/.venv/bin/python run7d.py --base 2>&1 | grep -E "^\{|Error"
echo all-done
