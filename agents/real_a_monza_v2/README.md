# Real A on Monza, v2 car

Real A (KC), a real driver of the Assetto Corsa Gym data: style from his own F3 laps, as an RL driver on the **v2 car**: the AC Ferrari SF70H with in-game-calibrated brakes and power (7,800 N m, about 531 kW) and the 15 setup parameters live (style-rl car preset name `ac_sf70h_v2`, brake grip 0.64, 0.007).

Agent: `real_a_v2_275k.zip` (md5 `b7a97994f0dfe03f6c7acd375f1334a2`), the style stage's test at step 275k. Flags: `driver_config.json`.

## Result (re-test: fresh environment, 16 other start positions, 20 laps with exploration noise, pedal limits at 60 % of his)

| | |
|---|---|
| Lap (Monza, v2) | **90.48 s** |
| His own lap on v2 | 93.33 s (**2.85 s faster**) |
| Clean from other starts | 15/16 |
| Clean laps with exploration noise | 19/20 |
| Style distance to him, six numbers | **0.55** (zone radius 0.72): **inside** |
| Nearest of the 7 drivers | **Real A** (next: Real C 0.62) |
| Paper's 7-driver clustering | Real C's group (the lap sits between Real A and Real C; Real A's own laps are the loosest group, 9 of his 15 in it) |
| Steering in the human range | yes |

In training the same test gave 90.48 s, other starts 4/4, noisy 4/5.

| | brake apply | brake release | throttle apply | steering reversals /km | hand speed deg/s | exit distance m |
|---|---|---|---|---|---|---|
| him (targets_f1v2) | 5.98 | 1.76 | 0.88 | 8.17 | 22.4 | 3.78 |
| this lap | 6.70 | 1.87 | 1.67 | 8.69 | 26.6 | 4.08 |

## Use

- style-rl at `b4a8656` or later (branch `smooth-controls`), `STYLE_TARGETS=targets_f1v2`.
- The flags of `driver_config.json` (`env_flags`, `train_flags`) on every run; the weights do not contain the pedal limits, the line or the style zone.
- A lap counts when it is clean, clean from at least 7 of 8 other starts, its style distance over the six numbers is at most 0.72 and Real A is the nearest of the 7 drivers.

## How it was trained (3 Dec 2026)

`TRAINING.md` on the v2 car: stage A from pure pursuit on his own v2 line (`targets_f1v2/lines/real_a_monza_m2.csv`, QSS 90.55 s) with the human penalties, about 7 h; stage B (his pedal limits and the style reward on the six numbers with `--zone-identity 0.05`, tightened by the competence gate, gate score 1.031), about 3 h. Every test was kept; the selected one is the fastest that is reliable, faster than him and inside his zone.
