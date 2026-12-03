# Attacker on Monza, v2 car

The artificial driver Attacker (late hard braking, abrupt release, early throttle, busy hands), as an RL driver on the **v2 car**: the AC Ferrari SF70H with in-game-calibrated brakes and power (7,800 N m, about 531 kW) and the 15 setup parameters live (style-rl car preset name `ac_sf70h_v2`, brake grip 0.64, 0.007).

Agent: `attacker_v2_250k.zip` (md5 `d4531a4823f1c9175fe0373788e36c08`), the style stage's test at step 250k. Flags: `driver_config.json`.

## Result (re-test: fresh environment, 16 other start positions, 20 laps with exploration noise, pedal limits at 75 % of his)

| | |
|---|---|
| Lap (Monza, v2) | **90.64 s** |
| His own lap on v2 | 92.90 s (**2.26 s faster**) |
| Clean from other starts | 16/16 |
| Clean laps with exploration noise | 19/20 |
| Style distance to him, six numbers | **0.70** (zone radius 0.72): **inside** |
| Nearest of the 7 drivers | **Attacker** (next: Real A 0.79) |
| Paper's 7-driver clustering | Attacker (all 5 nearest laps the Attacker's) |
| Steering in the human range | yes |

In training the same test gave 90.64 s, other starts 4/4, noisy 4/5.

| | brake apply | brake release | throttle apply | steering reversals /km | hand speed deg/s | exit distance m |
|---|---|---|---|---|---|---|
| him (targets_f1v2) | 9.05 | 1.22 | 0.91 | 16.94 | 29.8 | 4.04 |
| this lap | 5.06 | 1.47 | 1.45 | 12.86 | 32.9 | 4.20 |

## Use

- style-rl at `b4a8656` or later (branch `smooth-controls`), `STYLE_TARGETS=targets_f1v2`.
- The flags of `driver_config.json` (`env_flags`, `train_flags`) on every run; the weights do not contain the pedal limits, the line or the style zone.
- A lap counts when it is clean, clean from at least 7 of 8 other starts, its style distance over the six numbers is at most 0.72 and Attacker is the nearest of the 7 drivers.

## How it was trained (3 Dec 2026)

`TRAINING.md` on the v2 car: stage A from pure pursuit on his own v2 line (`targets_f1v2/lines/attacker_monza_m2.csv`, QSS 91.60 s) with the human penalties, about 7 h; stage B (his pedal limits and the style reward on the six numbers with `--zone-identity 0.05`, tightened by the competence gate, gate score 1.014), about 3 h. Every test was kept; the selected one is the fastest that is reliable, faster than him and inside his zone.
