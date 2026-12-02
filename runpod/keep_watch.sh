#!/bin/sh
# usage: runpod/keep_watch.sh RUNDIR TAG
# After every evaluation of the run in RUNDIR, keep the evaluated agent and the best agents in /root/keep (pod disk):
# <TAG>_last_<step>.zip, <TAG>_best_gated_<step>.zip, <TAG>_best_zone_<step>.zip, <TAG>_best_human_<step>.zip.
# The run itself overwrites last.zip at every evaluation, so without this only the final agent would survive.
R=$1; T=$2; mkdir -p /root/keep
n0=0
while true; do
  if [ -f "$R/evals.jsonl" ]; then n=$(wc -l < "$R/evals.jsonl"); else n=0; fi
  if [ "$n" -gt "$n0" ]; then
    sleep 12
    step=$(tail -n 1 "$R/evals.jsonl" | python3 -c 'import sys,json; print(json.loads(sys.stdin.read())["step"])')
    for f in last best_gated best_zone best_human; do
      if [ -f "$R/checkpoints/$f.zip" ]; then cp "$R/checkpoints/$f.zip" "/root/keep/${T}_${f}_$step.zip"; fi
    done
    n0=$n
  fi
  sleep 20
done
