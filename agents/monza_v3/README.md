# Monza, car v3: drivers that keep their style, in OCD and in Assetto Corsa

Three drivers on Monza with car v3 (the AC SF70H replica, version 3):
- **A**: Attacker (artificial).
- **D**: Wide (artificial).
- **E**: Real A (from a real driver's laps).

Each policy is trained in OCD. Its weights then go into Assetto Corsa (AC) unchanged, on the default car setup. Results are as of 11 Dec 2026.

## Result

All three drivers drive AC with the OCD weights unchanged and no fine-tuning in AC. Each one:
- finishes 9/9 starts clean;
- is faster than his own lap;
- stays inside his style zone, with every start nearest to himself.

| Driver | Own lap | OCD lap (8 starts) | OCD style | AC lap (9 starts) | AC style | Nearest driver in AC |
|---|---|---|---|---|---|---|
| A Attacker | 93.92 s | 89.01 s | 0.69 | **89.50 s** | 0.64 | A on 9/9 |
| D Wide | 94.52 s | 91.02 s | 0.33 | **91.19 s** | 0.51 | D on 9/9 |
| E Real A | ≈94.2 s (estimated) | 87.36 s | 0.50 | **88.43 s** | 0.57 | E on 9/9 |

- **Gain over the driver's own lap:** in OCD, A −4.9 s, D −3.5 s, E −6.8 s. In AC, A −4.4 s, D −3.3 s, E −5.8 s.
- **OCD to AC, same weights:** laps are 0.2–1.1 s slower in AC, and the style distance changes by −0.05 to +0.18.
- **Fine-tuning in AC:** it improves A to **89.20 s, style 0.62, 9/9**. It gave E nothing better, and D was not fine-tuned.

**Style distance:** the mean over six numbers of |lap value − driver's target| / spread. The six numbers are brake apply rate, brake release rate, throttle apply rate, steering reversals per km, mean steering rate, and distance outside at corner exit. Targets and spreads are in [targets_f1v3/style12.json](../../targets_f1v3/style12.json).

**Pass rule (in both simulators):**
- The standard lap is inside the zone (style distance ≤ 0.72) and nearer to the driver's own target than to any of the six drivers' targets.
- Every other start is clean and still nearest to the driver.

![laps per start](results/fig1_ac_laps_per_start.png)

## Style numbers: target, OCD, AC (standard lap)

**A Attacker** (first export, then AC fine-tuned r1):

| Number | Target | OCD | AC | AC fine-tuned |
|---|---|---|---|---|
| brake apply rate (/s) | 8.88 | 3.61 | 4.75 | 4.97 |
| brake release rate (/s) | 1.23 | 1.43 | 1.42 | 1.36 |
| throttle apply rate (/s) | 0.92 | 1.28 | 1.21 | 1.27 |
| steering reversals (/km) | 16.77 | 13.73 | 15.12 | 15.64 |
| mean steering rate (deg/s) | 29.55 | 38.65 | 41.28 | 39.96 |
| outside at exit (m) | 4.04 | 4.03 | 3.92 | 3.89 |
| **style distance** | 0 | **0.69** | **0.64** | **0.62** |

**D Wide** (throttle 0.95, release 0.9):

| Number | Target | OCD | AC |
|---|---|---|---|
| brake apply rate (/s) | 3.88 | 3.82 | 3.04 |
| brake release rate (/s) | 0.80 | 0.91 | 0.94 |
| throttle apply rate (/s) | 0.52 | 0.70 | 0.69 |
| steering reversals (/km) | 8.34 | 10.25 | 13.90 |
| mean steering rate (deg/s) | 24.14 | 30.68 | 32.37 |
| outside at exit (m) | 3.98 | 4.23 | 4.25 |
| **style distance** | 0 | **0.33** | **0.51** |

**E Real A** (pedal limits 0.75):

| Number | Target | OCD | AC |
|---|---|---|---|
| brake apply rate (/s) | 5.98 | 5.51 | 5.34 |
| brake release rate (/s) | 1.76 | 1.87 | 1.90 |
| throttle apply rate (/s) | 0.88 | 1.67 | 1.60 |
| steering reversals (/km) | 8.17 | 8.69 | 7.99 |
| mean steering rate (deg/s) | 22.38 | 28.66 | 32.07 |
| outside at exit (m) | 3.78 | 3.79 | 3.67 |
| **style distance** | 0 | **0.50** | **0.57** |

**Next-nearest driver** (style distance, standard lap):

| Policy | In OCD | In AC |
|---|---|---|
| A | E at 0.86 | E at 0.85 |
| D | B at 0.63, A at 0.64 | A at 0.61 |
| E | F at 0.57 | F at 0.60 |

In AC the steering gets busier: more reversals, a higher mean rate. This moves every lap toward the Attacker.

![style per start](results/fig2_ac_style_per_start.png)

## How each policy was made

All three use the driver's pedal limits as hard action limits:
- **throttle:** rise rate;
- **brake:** rise rate, floor and release rate.

These come from the driver's own numbers (`--feet DRIVER`). A level p in [0, 1] sets how far they are tightened toward his numbers.

- **A Attacker** ([ocd_attacker_v3_style_best_gated.zip](attacker/ocd_attacker_v3_style_best_gated.zip)): the style-phase policy. SAC was trained while a competence gate tightened the pedal limits and the style-zone reward was on. It was selected at pedal level 0.75.
- **D Wide** ([ocd_wide_v3_base_init.zip](wide/ocd_wide_v3_base_init.zip)) and **E Real A** ([ocd_real_a_v3_base_bestzone_1550k.zip](real_a/ocd_real_a_v3_base_bestzone_1550k.zip)): the lap-time policy from the base phase, driven inside the pedal limits at fixed levels, with no style training.
  - E uses level 0.75.
  - D uses brakes 0.5, throttle 0.95 and brake release 0.9.
  - Every SAC update from these checkpoints under the limits made the car leave the track (all 9 runs tried, actor learning rate 3e-6 to 3e-5). So the levels were chosen by step-0 tests.
- **Code:** two options in `scripts/drive_train.py` give the throttle and the brake release their own level:
  - `--feet-throttle-p` (throttle rise limit);
  - `--feet-brake-down-p` (brake release limit).

  Without them, both follow the brake level. D needs them: at one common level D is as near to the Attacker as to himself, because his gentle throttle is the number that separates him.

**Pedal limits in effect** (action units/s; floor in pedal share):

| Level | Throttle rise | Brake rise | Brake floor | Brake release |
|---|---|---|---|---|
| 0.5 | 4.36 | 10.79 | 0.28 | 4.90 |
| 0.9 | 1.08 | 5.51 | 0.50 | 1.33 |
| 0.95 | 0.90 | 5.07 | 0.52 | 1.13 |
| 1.0 (D's own) | 0.76 | 4.66 | 0.55 | 0.96 |

### Pedal levels tried in OCD (step-0 tests of the same weights)

**E** (one level for all pedals):

| Level | Lap | Style | Nearest | Verdict |
|---|---|---|---|---|
| 0.5 | 87.04 s | 1.00 | F | out of zone |
| **0.75** | **87.32 s** | **0.53** | **E** | **kept** (8-start check 87.36 s, 0.50) |
| 1.0 | 89.12 s | 0.35 | – | random-noise laps clean only 2/5 |

**D** (levels for brakes / throttle / brake release):

| Brakes | Throttle | Release | Lap | Style | Nearest | Verdict |
|---|---|---|---|---|---|---|
| 0.75 | 0.75 | 0.75 | 88.44 s | 0.56 | D = A (tie) | 8-start check failed (6/8) |
| 0.8 | 0.8 | 0.8 | 89.02 s | 0.53 | A | wrong driver |
| 0.5 | 0.9 | 0.5 | 89.61 s | 0.49 | D | 8-start check 89.58 s; nearest E in AC |
| 0.5 | 1.0 | 0.5 | 91.09 s | 0.44 | D | 8-start check 91.12 s; **passes in AC** |
| 0.5 | 0.9 | 0.9 | 90.33 s | 0.39 | D | nearest A in AC |
| 0.5 | 0.9 | 0.8 | 89.44 s | 0.42 | D | nearest A in AC |
| **0.5** | **0.95** | **0.9** | **91.04 s** | **0.37** | **D** | 8-start check 91.02 s; **passes in AC, best D** |

Other combinations (not tested in AC):

| Brakes | Throttle | Release | Lap | Style | Nearest |
|---|---|---|---|---|---|
| 0.5 | 1.0 | 0.9 | 91.76 s | 0.32 | D |
| 0.5 | 1.0 | 0.8 | 91.10 s | 0.37 | D |
| 0.5 | 0.95 | 0.8 | 90.34 s | 0.35 | D |
| 0.75 | 1.0 | 0.75 | 91.59 s | 0.38 | D |
| 0.6 | 1.0 | 0.6 | 91.18 s | 0.42 | D |
| 0.4 | 1.0 | 0.4 | 91.02 s | 0.45 | – |
| 0.3 | 1.0 | 0.3 | 90.91 s | 0.51 | – (one other start off track) |
| 0.5 | 0.9 | 0.75 | 89.32 s | 0.45 | – (one other start off track) |
| 0.5 | 0.9 | 1.0 | off track | – | – |

## The AC test

**Setup:**
- Monza, default setup, grip 100 %, no wind, air 12 °C, road 17 °C.
- Frozen actor (`actor/actor.npz`), checked against its weight hash.
- 25 Hz steps, with the same gear rule as OCD.

**Procedure:**
- 9 starts: the standard start plus 8 other starts around the lap.
- Lap 2 is timed (a flying lap).
- The same pass rule as above.

**All ten OCD policies tried in AC.** 4 pass, and 8 of 10 drive every start clean. The two that crash are A's later checkpoints (steps 575k and 525k). The other four fail on style: in AC they look like another driver.

| Policy | OCD lap | AC lap | AC result |
|---|---|---|---|
| A, first export | 89.01 s | 89.50 s | **pass**: 9/9, style 0.64, all A |
| A, step 575k | 88.80 s | 90.25 s | 7/9 clean (off track) |
| A, step 525k | 88.30 s | – | 0/9 clean (off track) |
| E, style phase | 87.67 s | 88.10 s | 9/9 clean; style 0.75 (outside), 4 starts nearest F |
| E, pedal limits 0.75 | 87.36 s | 88.43 s | **pass**: 9/9, style 0.57, all E |
| D, throttle 0.9 | 89.58 s | 89.85 s | 9/9 clean; standard lap nearest E (5 starts A, 4 E) |
| D, throttle 1.0 | 91.12 s | 91.42 s | **pass**: 9/9 (2 starts re-run after a game stall), style 0.72, all D |
| D, throttle 0.9, release 0.9 | 90.33 s | 91.00 s | 8/8 clean (+1 game stall); standard lap nearest A |
| D, throttle 0.9, release 0.8 | 89.44 s | 90.28 s | 9/9 clean; all 9 nearest A |
| **D, throttle 0.95, release 0.9** | 91.02 s | **91.19 s** | **pass**: 9/9, style 0.51, all D |

![all OCD policies in AC](results/fig3_ac_all_ocd_policies.png)

### Fine-tuning in AC

- **A, round 1 (accepted):**
  - Data: 45 laps driven in AC with noise on the actor (176,643 transitions).
  - SAC: 20k critic steps with the actor frozen, then 4k actor steps anchored to the start policy (actor lr 5e-6, anchor 200).
  - The policy moved about 0.006 per action channel.
  - Result: 89.50 → **89.20 s**, style 0.645 → **0.618**, 9/9. Files: [attacker_v3_r1](attacker/attacker_v3_r1/), [ac_finetuned_attacker_v3_r1_model.zip](attacker/ac_finetuned_attacker_v3_r1_model.zip).
- **A, later rounds (rejected):** they gave faster laps, 88.44–89.07 s, but each failed the rule.
  - 88.75 s, 8/9.
  - 88.44 s, 8/9.
  - 88.48 s, style 0.725.
  - 89.07 s, style 0.752.

  The AC reward has no style term, so the style drifts out.
- **E, two rounds (rejected):**
  - 88.25 s, but 8/9.
  - 88.49 s, 9/9, but slower than 88.43 s.

## Files

```
attacker/  ocd_attacker_v3_style_best_gated.zip    OCD weights (SB3 SAC) of the first export
           ac_finetuned_attacker_v3_r1_model.zip   the same after the AC fine-tune (round 1)
           attacker_v3/, attacker_v3_r1/           AC driver of each (below)
wide/      ocd_wide_v3_base_init.zip               OCD weights (lap-time policy)
           wide_v3_pb05t095r09_s0k/                AC driver at brakes 0.5, throttle 0.95, release 0.9 (best D)
           wide_v3_pb05t10_s0k/                    AC driver at brakes 0.5, throttle 1.0
real_a/    ocd_real_a_v3_base_bestzone_1550k.zip   OCD weights (lap-time policy, step 1550k)
           real_a_v3_probe075_s0k/                 AC driver at pedal level 0.75
results/   fig1-3, ac_tests_2026-12-11.json (all 23 game tests, every start; OCD 8-start checks), plot_ac_transfer.py
```

Each AC driver folder holds:

| File | Contents |
|---|---|
| `actor/actor.npz` + `manifest.json` | the frozen actor in the style_rl portable format: 159 inputs, 3 outputs, 256-256-256 ReLU |
| `driver.json` | the observation settings, line and pedal limits the AC runner applies |
| `driver_config.json` | the `drive_train.py` flags the policy was tested with in OCD (`env_flags`) |
| `ocd_label_result.json` | the OCD 8-start check |
| `game_test/label.json` | the AC 9-start test, with per-start lap times, all style numbers and distances to all six drivers |

The weights do not contain the pedal limits, line or style zone, so a run in OCD needs `env_flags`. The car preset `ac_sf70h_v3` is not part of this repo.
