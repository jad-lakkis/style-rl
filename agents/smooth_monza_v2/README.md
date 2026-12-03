# Smooth on Monza, v2 car

The artificial driver Smooth (gentle, early braking, slow release, gradual throttle, few steering corrections) as an RL driver on the **v2 car**: the AC Ferrari SF70H with in-game-calibrated brakes and power (7,800 N m, about 531 kW) and the 15 setup parameters live (style-rl car preset name `ac_sf70h_v2`, brake grip 0.64, 0.007).

**Status (3 Dec 2026, evening):** no agent yet. On the v2 car Smooth reached a reliable 100.83 s lap inside his style zone (distance 0.50), 6 s slower than his own 94.88 s, and further training collapsed (braking too late for the v2 brakes at the first chicane). A new run with the collapse guard on is planned. The two v2 drivers ready now are `agents/attacker_monza_v2/` and `agents/real_a_monza_v2/`.

## Use

- style-rl at `b4a8656` or later (branch `smooth-controls`): it has `targets_f1v2/` (the style targets and lines on v2) and `--zone-identity`.
- `STYLE_TARGETS=targets_f1v2`. `targets_f1` holds the v1 numbers.
- The flags are in `driver_config.json` (`env_flags`, `train_flags`). The agent's weights do not contain the pedal limits, the line or the style zone, so every run must pass them.

## Numbers on v2

| | |
|---|---|
| Smooth's own lap (Monza) | 94.88 s |
| QSS of the car on his line | 91.25 s |
| Gate score | 94.88 / 91.25 = 1.040 |
| Line | `targets_f1v2/lines/smooth_monza_m2.csv` |
| Style zone | radius 0.72 on the six numbers, and Smooth must be the nearest of the 7 drivers |
| Pedal limits | his numbers in `targets_f1v2/style12.json`, brake floor 0.45 of the braking limit |

The six numbers: brake apply 2.69, brake release 0.51, throttle apply 0.42, steering reversals 3.30 per km, hand speed 21.7 deg/s, exit distance 3.90 m. The nearest other drivers are Wide (0.43), Real B (0.50) and Precise (0.53). Because Wide is that close, training uses the identity term (`--zone-identity 0.05`).

The style is car-independent: re-driven on v2, Smooth's six numbers moved by 0.08 from v1, and all 7 drivers kept their identity on all 3 tracks.

## Which laps count

A lap counts when all of these hold:
- the standard lap is clean;
- the lap is clean from at least 7 of 8 other starts;
- its style distance to Smooth over the six numbers is at most 0.72;
- Smooth is the nearest of the 7 drivers.

## How it was trained

The recipe of `TRAINING.md` on the v2 car, with the `n_envs`, `torch_threads` and `--init-keep-alpha` of `train_flags`:
- stage A: pure pursuit on his line, handed over to RL, human penalties (4 h);
- stage B: his pedal limits and the style reward on the six numbers plus the identity term, tightened by the competence gate (3 h).

## On a Linux pod with system-wide Python packages

If subprocess workers that load a custom backend from a `.pth` hook fail with `No module named 'numpy'`, add the system package folders before launching:

```
export PYTHONPATH=$PYTHONPATH:/usr/local/lib/python3.10/dist-packages:/usr/lib/python3/dist-packages
```

## Next

Real A (KC) is trained the same way on v2. It goes in `agents/real_a_monza_v2/` with line `targets_f1v2/lines/real_a_monza_m2.csv`, his pace on v2 93.33 s, QSS 90.55 s and gate score 1.031.
