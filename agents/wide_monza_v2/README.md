# Wide on Monza, v2 car

The artificial driver Wide (uses the full track width, smooth hands, moderate pedals), as an RL driver on the **v2 car**: the AC Ferrari SF70H with in-game-calibrated brakes and power (7,800 N m, about 531 kW) and the 15 setup parameters live (style-rl car preset name `ac_sf70h_v2`, brake grip 0.64, 0.007).

Agent: `wide_v2_225k.zip` (md5 `a1ce06aadcf13029eed3bf1ecda73cf9`), the style stage's test at step 225k. Flags: `driver_config.json`.

## Result (test during training; the full re-test with 16 starts and 20 noisy laps follows)

| | |
|---|---|
| Lap (Monza, v2) | **92.17 s** |
| His own lap on v2 | 93.38 s (**1.21 s faster**) |
| Clean from other starts | 4/4 (92.05 to 92.34 s) |
| Clean laps with exploration noise | 4/5 |
| Style distance to him, six numbers | **0.54** (zone radius 0.72): **inside** |
| Nearest of the 7 drivers | **Wide** (next: Attacker 0.62) |
| Steering in the human range | yes (steering ratio 1.40, limit 1.75) |
| Pedal-limit level | 0.75 |

| | brake apply | brake release | throttle apply | steering reversals /km | hand speed deg/s | exit distance m |
|---|---|---|---|---|---|---|
| him (targets_f1v2) | 4.40 | 0.84 | 0.54 | 8.69 | 24.2 | 3.98 |
| this lap | 2.50 | 1.09 | 1.06 | 11.47 | 28.5 | 4.03 |

## Use

- style-rl at `ded41ef` or later (branch `smooth-controls`), `STYLE_TARGETS=targets_f1v2`.
- The flags of `driver_config.json` (`env_flags`, `train_flags`) on every run; the weights do not contain the pedal limits, the line or the style zone.
- A lap counts when it is clean, clean from at least 7 of 8 other starts, its style distance over the six numbers is at most 0.72 and Wide is the nearest of the 7 drivers.

## How it was trained (6 Dec 2026)

On the v2 car: stage A from pure pursuit on his own v2 line (`targets_f1v2/lines/wide_monza_m2.csv`, QSS 91.52 s) with the human penalties, 7 h in one go; stage B (his pedal limits and the style reward on the six numbers with `--zone-identity 0.05`, tightened by the competence gate, gate score 1.0203), from the stage A agent at 750k (92.56 s). Every test was kept; the selected one is the fastest that is reliable, faster than him and inside his zone.
