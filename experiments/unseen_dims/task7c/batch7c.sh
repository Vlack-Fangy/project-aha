#!/bin/bash
# seed-major; 2.5 h cap from 00:03:43 -> no new launch after 02:22
cd ~/aha-dims2/7c
DEADLINE=$(date -d "2026-12-12 02:22" +%s)
for s in 0 1 2; do for c in A B C D; do
  if [ $(date +%s) -gt $DEADLINE ]; then echo "deadline: stop before $c s$s"; exit 0; fi
  ../../aha-dims/.venv/bin/python run7c.py --cond $c --seed $s 2>&1 | grep -E "^\{|exists|Error"
done; done
echo all-done
