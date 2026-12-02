#!/usr/bin/env bash
# The full recipe for one driver on one pod: stage A (base driver) then stage B (style), the way the Attacker's 85.56 s agent was made
# (runs b5 -> z10) and the way Smooth was trained on 2026-12-02. See TRAINING.md.
#
# usage: runpod/chain_driver.sh DRIVER GATE_SCORE [BASE_HOURS] [STYLE_HOURS]
#   DRIVER      attacker | smooth (needs targets/lines/<driver>_monza_m2.csv and an entry in targets_f1/style12.json)
#   GATE_SCORE  the driver's own lap / QSS lap on his line (attacker 87.38 / 85.98 = 1.016, smooth 89.94 / 85.80 = 1.048);
#               the QSS lap on a line is printed by tools/driver_line.py
#   BASE_HOURS  wall-clock limit of stage A (default 5.0), STYLE_HOURS of stage B (default 3.0)
#
# Needs: OCD built (OCD_FIRST_LAP_DIR), the repository at $REPO (default: this checkout). Everything is written to /root (pod disk):
# /root/runs/<driver>_base, /root/runs/<driver>_style (+ .log), /root/keep (the agent after every evaluation), /root/chain.log.
set -u
DRIVER=$1; SCORE=$2; BASE_H=${3:-5.0}; STYLE_H=${4:-3.0}
R=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
export REPO=$R OCD_FIRST_LAP_DIR=${OCD_FIRST_LAP_DIR:-/workspace/ocd_first_lap} NO_FINISH=1 PYTHONUNBUFFERED=1
LINE=$R/targets/lines/${DRIVER}_monza_m2.csv
[ -f "$LINE" ] || { echo "no line $LINE (make it with tools/driver_line.py)"; exit 1; }
mkdir -p /root/runs /root/demos /root/keep
cd "$R"
COMMON="--car ac_sf70h --pedal-full-at 0.7 --train-inset-m 0.2 --focus-prob 0.3 --reliability-starts 4 --buffer-size 500000 --n-envs 4 \
 --gradient-steps 2 --torch-threads 2 --steps 3000000 --demo-transitions 200000 --demo-workers 4 --demo-dir /root/demos --eval-stochastic 5 --seed 0 \
 --ref-line $LINE --guard-window 0 --smooth 2.0 --smooth-rate 8 --smooth-tap 2"
setsid nohup bash "$R/runpod/keep_watch.sh" /root/runs/${DRIVER}_base A > /root/keep_watch_A.log 2>&1 < /dev/null &
setsid nohup bash "$R/runpod/keep_watch.sh" /root/runs/${DRIVER}_style B > /root/keep_watch_B.log 2>&1 < /dev/null &
echo "=== chain start $(date -u +%H:%M:%S) UTC ($DRIVER, gate score $SCORE)" > /root/chain.log

# ---- stage A: pure pursuit on the driver's own line, handed over to RL; human penalties from the first update; style only measured
unset STYLE_TARGETS
bash "$R/runpod/run_drive.sh" /root/runs/${DRIVER}_base $COMMON --max-hours "$BASE_H" --eval-interval 50000 \
  --blend-steps 400000 --blend-w0 0.9 --blend-fraction 0.85 --zone "$DRIVER" --zone-w 0
echo "=== stage A ended $(date -u +%H:%M:%S) UTC" >> /root/chain.log
B=/root/runs/${DRIVER}_base/checkpoints
INIT=$B/best_gated.zip; [ -f "$INIT" ] || INIT=$B/last.zip
[ -f "$INIT" ] || { echo "=== no base agent, stage B not started" >> /root/chain.log; exit 1; }
cp "$INIT" /root/keep/${DRIVER}_base_init.zip
echo "=== base agent for stage B: $INIT" >> /root/chain.log

# ---- stage B: warm start; the driver's pedal limits in the action path + whole-lap style reward, both tightened by the competence gate
export STYLE_TARGETS=$R/targets_f1
K11=B_mean_active,B_event_peak_mean,B_apply_rate,B_release_rate,T_apply_rate,T_release_rate,S_reversals_5deg_per_km,S_mean_abs_rate,L_border_mean_m,L_inside_dist_apex_m,L_outside_dist_exit_m
bash "$R/runpod/run_drive.sh" /root/runs/${DRIVER}_style $COMMON --max-hours "$STYLE_H" --eval-interval 25000 \
  --feet "$DRIVER" --feet-gate --feet-release --brake-grip 0.26,0.0082 \
  --zone "$DRIVER" --zone-w 80 --zone-eps 0.72 --zone-keys $K11 --zone-start-eps 3.0 \
  --zone-gate --zone-gate-up 0.15 --zone-gate-down 0.1 --zone-gate-score "$SCORE" --zone-gate-rollback \
  --init-from /root/keep/${DRIVER}_base_init.zip --init-actor-lr 3e-5 --init-keep-alpha --online-warmup 20000
echo "=== stage B ended $(date -u +%H:%M:%S) UTC" >> /root/chain.log
