# Monza, car v3: driver variants for the setup search (OCD and Assetto Corsa)

Three drivers on Monza with car v3, the AC SF70H replica (version 3):
- **A**: Attacker (artificial).
- **D**: Wide (artificial).
- **E**: Real A (from a real driver's laps).

Every driver comes in several variants: different weights, or the same weights under different pedal limits. Each variant gives a different lap time and a different style distance.

Each variant has:
- **OCD weights:** an SB3 SAC zip.
- **A config:** the `drive_train.py` env flags, i.e. pedal limits, line and style zone.
- **Its OCD result.**
- **For the variants driven in Assetto Corsa (AC):** the frozen actor used in the game and the full AC test.

Everything is listed in [catalog.json](catalog.json) and [catalog.csv](catalog.csv). Results are as of 11 Dec 2026.

## Which variants to use

All of the variants below are validated on the default setup only. A setup search should re-check each setup: clean laps, style inside the zone, nearest driver.

| Driver | Validated in OCD and AC (default setup) | Faster or deeper-style options (OCD only) |
|---|---|---|
| A Attacker | `attacker_v3`: OCD 89.01 s, AC 89.50 s<br>`attacker_v3_r1` (AC fine-tuned): AC 89.20 s | – |
| D Wide | `wide_v3_pb05t095r09_s0k`: OCD 91.02 s, AC 91.19 s, style 0.51<br>`wide_v3_pb05t10_s0k`: AC 91.42 s | `wide_v3_pb04t10`: 91.02 s, style 0.45, all tests clean |
| E Real A | `real_a_v3_probe075_s0k`: OCD 87.36 s, AC 88.43 s<br>`real_a_v3_probe075_s0k_r2` (AC fine-tuned): AC 88.49 s | `real_a_v3_nolimits`: 87.13 s, style 0.67, OCD only<br>`real_a_v3_probe10`: 89.12 s, style 0.35 |

**Drivers' own laps** on car v3: A 93.92 s, D 94.52 s, E ≈94.2 s (estimated).

**Using a variant:**
- **In OCD:** load `weights` and run with the config's `env_flags`. The pedal limits, line and style zone are not inside the weights. The car preset `ac_sf70h_v3` is not part of this repo.
- **In AC:** use the `ac/<variant>/` folder.
  - `actor/actor.npz` + `manifest.json`: the frozen actor in the style_rl portable format.
  - `driver.json`: the observation settings, line and pedal limits the AC runner applies.

## Definitions

- **Style:** the style distance. It is the mean over six numbers of |lap value − driver's target| / spread. The six numbers are brake apply rate, brake release rate, throttle apply rate, steering reversals per km, mean steering rate, and distance outside at corner exit. Targets are in [targets_f1v3/style12.json](../../targets_f1v3/style12.json).
- **Zone:** style ≤ 0.72 and nearest to the driver's own target among the six drivers. The drivers are A Attacker, B Precise, C Smooth, D Wide, E Real A and F Real C.
- **OCD 8-start check:** 8 starts around the lap. Each must be clean and nearest to the driver.
- **OCD test (training eval):**
  - 1 standard lap.
  - 5 laps with random action noise ("noisy").
  - 4 other starts.
- **AC test:**
  - 9 starts (standard + 8), lap 2 timed.
  - It passes if the standard lap is inside the zone and nearest the driver, and the 8 other starts are clean and nearest the driver.
  - Conditions: default setup, grip 100 %, no wind.
- **Pedal levels:** the driver's pedal limits are hard action limits. A level p in [0, 1] tightens them from loose (0) to his own numbers (1).
  - throttle: rise rate;
  - brake: rise rate, floor and release rate.

  `--feet-throttle-p` and `--feet-brake-down-p` give the throttle and the brake release their own level. "= brakes" means they follow the brake level (`--feet-pmax`).

## A Attacker (own lap 93.92 s)

| Variant (config) | Pedal levels brakes / throttle / release | OCD lap · style · nearest | OCD robustness | AC lap · clean · style · nearest | Status | Weights |
|---|---|---|---|---|---|---|
| [attacker_v3_r1](attacker/configs/attacker_v3_r1.json) | 0.75 / = brakes / = brakes | – | – | 89.20 s · 9/9 · 0.62 · A | AC pass (AC fine-tuned, accepted); trained in AC; not tested in OCD | [attacker_v3_r1_ac_finetuned.zip](attacker/weights/attacker_v3_r1_ac_finetuned.zip) |
| [attacker_v3](attacker/configs/attacker_v3.json) | 0.75 / = brakes / = brakes | 89.01 s · 0.69 · A | 8-start check passed | 89.50 s · 9/9 · 0.64 · A | AC pass | [attacker_v3_style_best_gated.zip](attacker/weights/attacker_v3_style_best_gated.zip) |
| [attacker_v3_s600k](attacker/configs/attacker_v3_s600k.json) | 1.00 / = brakes / = brakes | 90.54 s · 0.63 · A | noisy 2/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 2/5 (deterministic laps unaffected) | [attacker_v3_style_600k.zip](attacker/weights/attacker_v3_style_600k.zip) |
| [attacker_v3_s800k](attacker/configs/attacker_v3_s800k.json) | 1.00 / = brakes / = brakes | 92.04 s · 0.28 · A | noisy 4/5, other 3/4 | – | OCD in style, not tested in AC; other starts clean 3/4 | [attacker_v3_style_800k.zip](attacker/weights/attacker_v3_style_800k.zip) |
| [attacker_v3_z525](attacker/configs/attacker_v3_z525.json) | 0.75 / = brakes / = brakes | 88.30 s · 0.65 · A | 8-start check passed | 0/9 clean | AC 0/9 (off track) | [attacker_v3_style_525k.zip](attacker/weights/attacker_v3_style_525k.zip) |
| [attacker_v3_r3](attacker/configs/attacker_v3_r3.json) | 0.75 / = brakes / = brakes | – | – | 88.44 s · 8/9 · 0.62 · A | AC 8/9 (one crash), style inside; trained in AC; not tested in OCD | [attacker_v3_r3_ac_finetuned.zip](attacker/weights/attacker_v3_r3_ac_finetuned.zip) |
| [attacker_v3_r4](attacker/configs/attacker_v3_r4.json) | 0.75 / = brakes / = brakes | – | – | 88.48 s · 9/9 · 0.725 · A | AC 9/9, style just outside (0.725); trained in AC; not tested in OCD | [attacker_v3_r4_ac_finetuned.zip](attacker/weights/attacker_v3_r4_ac_finetuned.zip) |
| [attacker_v3_r2](attacker/configs/attacker_v3_r2.json) | 0.75 / = brakes / = brakes | – | – | 88.75 s · 8/9 · 0.69 · A | AC 8/9 (one crash), style inside; trained in AC; not tested in OCD | [attacker_v3_r2_ac_finetuned.zip](attacker/weights/attacker_v3_r2_ac_finetuned.zip) |
| [attacker_v3_r1c_r1](attacker/configs/attacker_v3_r1c_r1.json) | 0.75 / = brakes / = brakes | – | – | 89.07 s · 9/9 · 0.75 · A | AC 9/9, style outside (0.752); trained in AC; not tested in OCD | [attacker_v3_r1c_r1_ac_finetuned.zip](attacker/weights/attacker_v3_r1c_r1_ac_finetuned.zip) |
| [attacker_v3_a2](attacker/configs/attacker_v3_a2.json) | 1.00 / = brakes / = brakes | 88.80 s · 0.35 · A | 8-start check passed | 90.25 s · 7/9 · 0.41 · A | AC 7/9 (two crashes), style inside | [attacker_v3_style_575k.zip](attacker/weights/attacker_v3_style_575k.zip) |
| [attacker_v3_nolimits](attacker/configs/attacker_v3_nolimits.json) | none | 86.95 s · 1.26 · E | noisy 5/5, other 4/4 | – | reference: fastest, outside style | [attacker_v3_base_1350k.zip](attacker/weights/attacker_v3_base_1350k.zip) |

- **Style-phase weights:** trained with the pedal limits tightened by a competence gate and the style-zone reward.
- **`_ac_finetuned` weights:** SAC fine-tunes on laps driven in AC (critic first, then a small actor step anchored to the start policy).

## D Wide (own lap 94.52 s)

One set of weights, the lap-time policy at step 700k. The variants differ only in the pedal levels.

| Variant (config) | Pedal levels brakes / throttle / release | OCD lap · style · nearest | OCD robustness | AC lap · clean · style · nearest | Status | Weights |
|---|---|---|---|---|---|---|
| [wide_v3_pb05t095r09_s0k](wide/configs/wide_v3_pb05t095r09_s0k.json) | 0.50 / 0.95 / 0.90 | 91.02 s · 0.33 · D | 8-start check passed | 91.19 s · 9/9 · 0.51 · D | AC pass | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t10_s0k](wide/configs/wide_v3_pb05t10_s0k.json) | 0.50 / 1.00 / = brakes | 91.12 s · 0.43 · D | 8-start check passed | 91.42 s · 9/9 · 0.720 · D | AC pass (2 starts re-run after a game stall) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_probe075](wide/configs/wide_v3_probe075.json) | 0.75 / = brakes / = brakes | 88.44 s · 0.56 · D | noisy 0/5, other 4/4 | – | OCD in style in one test, but the 8-start check failed (one start nearest A); laps with random action noise clean 0/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t09r075](wide/configs/wide_v3_pb05t09r075.json) | 0.50 / 0.90 / 0.75 | 89.32 s · 0.45 · D | noisy 0/5, other 3/4 | – | OCD in style, not tested in AC; laps with random action noise clean 0/5 (deterministic laps unaffected); other starts clean 3/4 | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t095r08](wide/configs/wide_v3_pb05t095r08.json) | 0.50 / 0.95 / 0.80 | 90.34 s · 0.35 · D | noisy 0/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 0/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb03t10](wide/configs/wide_v3_pb03t10.json) | 0.30 / 1.00 / = brakes | 90.91 s · 0.51 · D | noisy 5/5, other 3/4 | – | OCD in style, not tested in AC; other starts clean 3/4 | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb04t10](wide/configs/wide_v3_pb04t10.json) | 0.40 / 1.00 / = brakes | 91.02 s · 0.45 · D | noisy 5/5, other 4/4 | – | OCD in style, not tested in AC | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t10r08](wide/configs/wide_v3_pb05t10r08.json) | 0.50 / 1.00 / 0.80 | 91.10 s · 0.37 · D | noisy 0/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 0/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb06t10](wide/configs/wide_v3_pb06t10.json) | 0.60 / 1.00 / = brakes | 91.18 s · 0.42 · D | noisy 3/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 3/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb075t10](wide/configs/wide_v3_pb075t10.json) | 0.75 / 1.00 / = brakes | 91.59 s · 0.38 · D | noisy 0/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 0/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t10r09](wide/configs/wide_v3_pb05t10r09.json) | 0.50 / 1.00 / 0.90 | 91.76 s · 0.32 · D | noisy 0/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 0/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t09_s0k](wide/configs/wide_v3_pb05t09_s0k.json) | 0.50 / 0.90 / = brakes | 89.58 s · 0.49 · D | 8-start check passed | 89.85 s · 9/9 · 0.68 · E | AC 9/9 clean, style 0.68 but nearest E (starts: 5 A, 4 E) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t09r08_s0k](wide/configs/wide_v3_pb05t09r08_s0k.json) | 0.50 / 0.90 / 0.80 | 89.44 s · 0.45 · D | 8-start check passed | 90.28 s · 9/9 · 0.65 · A | AC 9/9 clean, but all 9 starts nearest A | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_pb05t09r09_s0k](wide/configs/wide_v3_pb05t09r09_s0k.json) | 0.50 / 0.90 / 0.90 | 90.33 s · 0.43 · D | 8-start check passed | 91.00 s · 8/8 · 0.58 · A | AC 8/8 clean (+1 game stall), standard lap nearest A | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_nolimits](wide/configs/wide_v3_nolimits.json) | none | 87.25 s · 1.30 · E | noisy 5/5, other 4/4 | – | reference: fastest, outside style | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_probe06](wide/configs/wide_v3_probe06.json) | 0.60 / = brakes / = brakes | 87.63 s · 0.88 · F | noisy 4/5, other 4/4 | – | OCD outside style / other driver | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_probe065](wide/configs/wide_v3_probe065.json) | 0.65 / = brakes / = brakes | 87.88 s · 0.78 · F | noisy 4/5, other 4/4 | – | OCD outside style / other driver | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_probe07](wide/configs/wide_v3_probe07.json) | 0.70 / = brakes / = brakes | 88.09 s · 0.723 · A | noisy 3/5, other 4/4 | – | OCD outside style / other driver; laps with random action noise clean 3/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |
| [wide_v3_probe08](wide/configs/wide_v3_probe08.json) | 0.80 / = brakes / = brakes | 89.02 s · 0.53 · A | noisy 0/5, other 4/4 | – | OCD outside style / other driver; laps with random action noise clean 0/5 (deterministic laps unaffected) | [wide_v3_base_700k.zip](wide/weights/wide_v3_base_700k.zip) |

- **Why fixed levels without training:** training from this checkpoint under the limits made the car leave the track in every run.
- **Robustness to noise:** with a brake-release limit, the laps with random action noise fail (random brake taps cannot be released fast enough). The deterministic laps are clean.

## E Real A (own lap ≈94.2 s)

The lap-time policy at step 1550k, under different pedal levels. Also included: the AC fine-tunes, and the style-phase policy that failed in AC.

| Variant (config) | Pedal levels brakes / throttle / release | OCD lap · style · nearest | OCD robustness | AC lap · clean · style · nearest | Status | Weights |
|---|---|---|---|---|---|---|
| [real_a_v3_probe075_s0k](real_a/configs/real_a_v3_probe075_s0k.json) | 0.75 / = brakes / = brakes | 87.36 s · 0.50 · E | 8-start check passed | 88.43 s · 9/9 · 0.57 · E | AC pass | [real_a_v3_base_1550k.zip](real_a/weights/real_a_v3_base_1550k.zip) |
| [real_a_v3_probe075_s0k_r2](real_a/configs/real_a_v3_probe075_s0k_r2.json) | 0.75 / = brakes / = brakes | – | – | 88.49 s · 9/9 · 0.57 · E | AC pass (AC fine-tuned; slower than the original); trained in AC; not tested in OCD | [real_a_v3_probe075_s0k_r2_ac_finetuned.zip](real_a/weights/real_a_v3_probe075_s0k_r2_ac_finetuned.zip) |
| [real_a_v3_nolimits](real_a/configs/real_a_v3_nolimits.json) | none | 87.13 s · 0.67 · E | noisy 5/5, other 4/4 | – | OCD in style without pedal limits, not exportable to AC as is; the AC export applies the pedal limits; this one drives without them | [real_a_v3_base_1550k.zip](real_a/weights/real_a_v3_base_1550k.zip) |
| [real_a_v3_probe10](real_a/configs/real_a_v3_probe10.json) | 1.00 / = brakes / = brakes | 89.12 s · 0.35 · E | noisy 2/5, other 4/4 | – | OCD in style, not tested in AC; laps with random action noise clean 2/5 (deterministic laps unaffected) | [real_a_v3_base_1550k.zip](real_a/weights/real_a_v3_base_1550k.zip) |
| [real_a_v3](real_a/configs/real_a_v3.json) | 0.60 / = brakes / = brakes | 87.67 s · 0.64 · E | 8-start check failed | 88.10 s · 9/9 · 0.75 · E | AC 9/9 but style outside (0.75, 4 starts nearest F) | [real_a_v3_style_step0.zip](real_a/weights/real_a_v3_style_step0.zip) |
| [real_a_v3_probe075_s0k_r1](real_a/configs/real_a_v3_probe075_s0k_r1.json) | 0.75 / = brakes / = brakes | – | – | 88.25 s · 8/9 · 0.58 · E | AC 8/9 (one crash), style inside; trained in AC; not tested in OCD | [real_a_v3_probe075_s0k_r1_ac_finetuned.zip](real_a/weights/real_a_v3_probe075_s0k_r1_ac_finetuned.zip) |
| [real_a_v3_nolimits_1350k](real_a/configs/real_a_v3_nolimits_1350k.json) | none | 86.76 s · 0.80 · E | noisy 3/5, other 4/4 | – | reference: fastest, outside style; laps with random action noise clean 3/5 (deterministic laps unaffected) | [real_a_v3_base_1350k.zip](real_a/weights/real_a_v3_base_1350k.zip) |
| [real_a_v3_probe05](real_a/configs/real_a_v3_probe05.json) | 0.50 / = brakes / = brakes | 87.04 s · 1.00 · F | noisy 5/5, other 4/4 | – | OCD outside style / other driver | [real_a_v3_base_1550k.zip](real_a/weights/real_a_v3_base_1550k.zip) |

## OCD to AC, same weights

All three drivers drive AC with the OCD weights unchanged:
- 9/9 starts clean;
- faster than their own lap;
- inside the zone.

Of the 10 OCD variants driven in AC, 4 pass and 8 drive every start clean. The others fail on style: AC makes the steering busier, which pulls laps toward the Attacker.

![laps per start](results/fig1_ac_laps_per_start.png)
![style per start](results/fig2_ac_style_per_start.png)
![all OCD variants in AC](results/fig3_ac_all_ocd_policies.png)

## Files

```
catalog.json / catalog.csv        every variant: weights, config, pedal levels, OCD result, AC result, status
<driver>/weights/*.zip            OCD weights (SB3 SAC); *_ac_finetuned.zip = after the AC fine-tune
<driver>/configs/<variant>.json   drive_train env_flags of each variant (source_agent = its weights)
<driver>/ac/<variant>/            AC driver: actor/actor.npz + manifest.json, driver.json, ocd_label_result.json (OCD 8-start check),
                                  game_test/label.json (AC test: every start, all style numbers, distances to all six drivers)
runs/<run>/                       config.json, evals.jsonl, events.jsonl of every v3 training / probe run (all OCD tests)
results/                          figures, ac_tests_2026-12-11.json (all AC tests), plot_ac_transfer.py
```

`targets_f1v3/` (repo root) holds the style targets and lines of car v3. Paths of the training PC are shown as `<pipeline>` / `<work>`.
