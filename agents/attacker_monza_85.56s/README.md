# Driver agent: the Attacker on Monza, 85.56 s, inside his style zone

`z10_agent_200k.zip` is a Stable-Baselines3 SAC agent (policy, critics, entropy coefficient; 7.8 MB, md5 `bbc19acd978446d81fbe5e45d3eacdc1`). It is the run z10 at step 200,000.

## What it does
Flying lap 85.56 s on Monza in the Assetto Corsa SF70H replica (OCD, 25 Hz). The driver it imitates (the artificial "Attacker") has a median lap of 87.38 s. In its own tests: clean from 16 of 16 other start positions and 20 of 20 laps with exploration noise, style distance 0.49 (zone limit 0.72), nearest driver the Attacker, steering inside the human range.

## What the weights do not contain (it must be the same environment)
- the Attacker's pedal limits at the 75 % level: `--feet attacker --feet-gate --feet-release --feet-pmax 0.75` (throttle rise limit 2.74/s, brake rise limit 11.37/s, brake floor 0.54);
- brake as a share of the braking limit: `--brake-grip 0.26,0.0082`;
- reference line `targets/lines/attacker_monza_m2.csv`, targets in `targets_f1/` (`STYLE_TARGETS=targets_f1`), car preset `ac_sf70h` (`data/ac_sf70h/`, not in git).

If the car or setup changes (your work), the agent still drives, but its lap and its style numbers change; the style zone is the check to run again after every change.

## Re-test (pod or Linux machine with OCD built)
```
STYLE_TARGETS=targets_f1 python3 scripts/drive_train.py --out /root/eval_thorough --car ac_sf70h --pedal-full-at 0.7 --train-inset-m 0.2 --reliability-starts 16 --n-envs 1 --torch-threads 1 --buffer-size 2000 --steps 50 --eval-interval 100000 --eval-stochastic 20 --guard-window 0 --smooth 2.0 --smooth-rate 8 --smooth-tap 2 --ref-line targets/lines/attacker_monza_m2.csv --feet attacker --feet-gate --feet-release --feet-pmax 0.75 --brake-grip 0.26,0.0082 --zone attacker --zone-w 80 --zone-eps 0.72 --zone-keys B_apply_rate,B_release_rate,T_apply_rate,S_reversals_5deg_per_km,S_mean_abs_rate,L_outside_dist_exit_m --zone-start-eps 3.0 --zone-gate --zone-gate-score 1.016 --zone-gate-p0 1.0 --init-from agents/attacker_monza_85.56s/z10_agent_200k.zip --init-actor-lr 3e-6 --init-keep-alpha --online-warmup 20000
```
The first test line printed is the result (85.56 s). To keep training the agent with a changed car or setup, use the same command with a larger `--steps` and a higher `--init-actor-lr` (for example 3e-5).

## Also saved
The 275k agent at the exact (full) limits, 87.28 s, is on the author's laptop and can be added on request.

Not done: export of the agent with its pedal-limit stage for deployment in Assetto Corsa (`style_rl/drive/portable.py`).
