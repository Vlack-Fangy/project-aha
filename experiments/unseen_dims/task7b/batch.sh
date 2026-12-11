#!/bin/bash
# seed-major order so a time cut leaves balanced conditions; stops launching after the deadline
cd ~/aha-dims2
DEADLINE=$(date -d "2026-12-12 00:35" +%s)
for s in 0 1 2; do for c in cond1 cond2 cond3 cond4; do
  if [ $(date +%s) -gt $DEADLINE ]; then echo "deadline: stop before $c s$s"; exit 0; fi
  ../aha-dims/.venv/bin/python run.py --cond $c --seed $s 2>&1 | grep -E "^\{|exists|Error"
done; done
../aha-dims/.venv/bin/python run.py --base 2>&1 | grep -E "^\{|Error"
echo all-done
