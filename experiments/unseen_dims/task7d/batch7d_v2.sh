#!/bin/bash
# see DEVIATIONS.md: A and C only, seeds 0-2, no launch after 04:05
cd ~/aha-dims2/7d
DEADLINE=$(date -d "2026-12-12 04:05" +%s)
for s in 0 1 2; do for c in A C; do
  if [ $(date +%s) -gt $DEADLINE ]; then echo "deadline: stop before $c s$s"; break 2; fi
  ../../aha-dims/.venv/bin/python run7d.py --cond $c --seed $s 2>&1 | grep -E "^\{|exists|Error"
done; done
echo all-done
