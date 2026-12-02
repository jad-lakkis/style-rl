# How a personal driver is trained: fast first, then human, then the driver's style

This is the recipe that produced the Attacker's agent in `agents/attacker_monza_85.56s/` (85.56 s on Monza, 1.82 s faster than the Attacker's own
87.38 s, inside his style zone, clean from 16 of 16 other start positions and 20 of 20 laps with exploration noise). It runs in two training runs on
one machine with OCD; `runpod/chain_driver.sh` does both in a row.

The order matters. Each step starts from a driver that already works and adds one requirement; a requirement that is added too early stops the
agent from learning to drive at all.

| Step | What is added | Why at this point | Code |
|---|---|---|---|
| 1. Pure pursuit | A scripted driver follows the driver's own line and records 200,000 demonstrations | Gives clean laps from the first minute | `style_rl/drive/demos.py`, `demo.py` |
| 2. Copy and warm-up | The network copies the scripted driver (behaviour cloning); the copy must drive a clean lap; the critics learn the reward with the actor frozen | The RL agent starts from a driver that finishes laps instead of from noise | `bc.py`, `train.py` |
| 3. Hand-over to RL | Executed command = (1 - w) x agent + w x scripted driver, with w falling from 0.9 to 0 over 400,000 steps | The agent takes over gradually; evaluation always uses the agent alone | `env.py` (`set_blend`) |
| 4. Human penalties | From the first update: steering flicks, steering on straights, abrupt pedal changes, pedal taps and (largest weight) steering-wheel speed | Without them the fast agent saws at the wheel (90 deg/s against a human's 15-37 deg/s) | `env.py`, `--smooth*` flags |
| 5. The driver's feet | His pedal style as hard limits between the policy and the car: throttle and brake application rates, brake release rate, a brake floor at his mean brake level | A style penalty in the reward alone never moved the pedals; limits hold by construction | `body.py` (`feet_from_targets`, `feet_at`) |
| 6. Style reward | Whole-lap style excess over the zone (distance to his profile minus the radius) for what the limits cannot do: steering corrections, wheel speed, line | Paid once per lap, so it only fine-tunes what the limits leave free | `zone.py` (`RunningZone`, `ZoneSpec`) |
| 7. Competence gate | A level p in [0, 1] tightens limits, radius and style weight together: +0.15 after a clean, reliable test faster than the driver, -0.1 when laps are lost; rollback of the actor to the last good snapshot after two lost tests | The style tightens only while the agent stays competent and faster than the driver | `zone.py` (`ZoneGate`), `train.py` (`FeetCallback`, `GateRollback`) |
| 8. Selection and re-test | Every test is kept (`runpod/keep_watch.sh`); the fastest reliable test inside the zone is re-tested in a fresh environment at its own gate level | A lap counts only if it is clean from other starts and inside the zone | `evaluate.py`, the re-test command of the agent's README |

Steps 1-4 are stage A (the base driver), steps 5-7 are stage B (the style), step 8 picks the result.

## Stage A: a fast, human base driver

```
STYLE_TARGETS unset (targets/)
python3 scripts/drive_train.py --out runs/<driver>_base --car ac_sf70h --pedal-full-at 0.7 --train-inset-m 0.2 --focus-prob 0.3 \
  --reliability-starts 4 --buffer-size 500000 --n-envs 4 --gradient-steps 2 --torch-threads 2 --steps 3000000 \
  --demo-transitions 200000 --demo-workers 4 --eval-interval 50000 --eval-stochastic 5 --seed 0 \
  --ref-line targets/lines/<driver>_monza_m2.csv --blend-steps 400000 --blend-w0 0.9 --blend-fraction 0.85 \
  --guard-window 0 --smooth 2.0 --smooth-rate 8 --smooth-tap 2 --zone <driver> --zone-w 0 --max-hours 5
```

`--zone-w 0`: the style is only measured here. The result is `checkpoints/best_gated.zip`.

What it gave for the Attacker (run b5, 4 vCPU, about 70-80 steps/s): the copied scripted driver lapped in 160.6 s; every test was lost while the
hand-over ran (50k-300k); the first RL laps were 94.7 s (350k), then 89.7 s (650k), 86.7 s (750k) and finally **84.98 s**, all with steering in the
human range, but far from the Attacker's style (distance 1.58, nearest driver Real C). Expect long stretches of lost tests; the best agent is kept.

## Stage B: the driver's style, introduced gradually

```
export STYLE_TARGETS=targets_f1
python3 scripts/drive_train.py --out runs/<driver>_style <the same car and training flags as stage A> --eval-interval 25000 \
  --feet <driver> --feet-gate --feet-release --brake-grip 0.26,0.0082 \
  --zone <driver> --zone-w 80 --zone-eps 0.72 --zone-keys <the 11 car-independent numbers> --zone-start-eps 3.0 \
  --zone-gate --zone-gate-up 0.15 --zone-gate-down 0.1 --zone-gate-score <his lap / QSS lap> --zone-gate-rollback \
  --init-from runs/<driver>_base/checkpoints/best_gated.zip --init-actor-lr 3e-5 --init-keep-alpha --online-warmup 20000 --max-hours 3
```

- `--zone-gate-score` = the driver's own lap divided by the QSS lap of the car on his line (`tools/driver_line.py` prints it): Attacker
  87.38 / 85.98 = 1.016, Smooth 89.94 / 85.80 = 1.048. The gate tightens only while the agent is faster than that.
- `--brake-grip 0.26,0.0082` converts the driver's brake numbers (a share of the braking limit) into this car's pedal. It belongs to the car:
  the in-game-calibrated car of the setup repository needs 0.64,0.007.
- `--online-warmup 20000`: the critics learn the new reward for 20,000 steps before the actor moves.

What it gave for the Attacker (run z10):

| test | pedal limits in force | lap | style distance (6 numbers) | |
|---|---|---|---|---|
| start | free | 84.98 s | 1.58 | the base driver |
| 75k-175k | 0-60 % | 85.3-85.7 s | 1.15 -> 0.76 | approaching the zone |
| **200k** | **75 %** | **85.56 s** | **0.49** | inside, nearest driver the Attacker: the saved agent |
| 225k | 90 % | 86.52 s | 0.31 | inside |
| 275k | 100 % | 87.28 s | 0.37 | inside, 0.10 s faster than him |
| 300k-350k | 100 % | lost | | training at the exact limits becomes unstable |

The style costs lap time only as the limits approach the driver's exact rates. The zone is a region, so the agent can sit inside it without
copying him exactly; the best compromise was the 75 % level.

## Re-test of the selected agent

The command is in `agents/attacker_monza_85.56s/README.md` (`--steps 50 --reliability-starts 16 --eval-stochastic 20 --feet-pmax 0.75`,
gate level fixed with `--zone-gate-p0 1.0`). Its first test line is the result.

## Things that did not work (so they are not repeated)

- **Style only in the reward** (all 12 or a few numbers, fixed or learned weights): the agent stayed fast but far from the driver
  (closest reliable lap at distance 1.96 on the 12-number measure, against 1.14 with the pedal limits).
- **Pedal limits from a pure-pursuit start without a fast base driver** (run f2): never through the chicanes.
- **Training at the driver's exact limits for long**: laps start to be lost; keep the best snapshot.
- **A replay buffer of 2,000** (the re-test command's value) for training: the agent forgets each corner; train with 500,000 or more.
- **Brake numbers in pedal units instead of a share of the braking limit**: the brake floor locked the wheels in slow corners (fixed by
  `--brake-grip`).

## Running it

On a pod with OCD built (`runpod/setup_ocdlap.sh`, `/workspace/setup_drive.sh`):

```
git clone -b smooth-controls https://github.com/jad-lakkis/style-rl.git /root/style-rl-share
REPO=/root/style-rl-share bash /root/style-rl-share/runpod/chain_driver.sh attacker 1.016      # or: smooth 1.048
```

It runs stage A (up to 5 h) and stage B (up to 3 h) and keeps every tested agent in `/root/keep`. On 4 vCPUs the whole chain takes about 8 hours.
Smooth was trained this way on 2026-12-02 (base driver 88.81 s, 1.1 s faster than Smooth's own lap; the style stage was running at the time of writing).
