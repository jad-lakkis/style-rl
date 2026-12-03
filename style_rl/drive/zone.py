"""The style zone of a driver, and its whole-lap measurement inside the driving environment.

A ZONE is the region of the 12-number style space (style_rl/dstyle, the project's driver style) around a target driver in which a lap counts as that driver's. It has two parts,
both in the spread units of targets/style12.json (1 = as far apart as two typical real driver-track cells):
  ball   the mean over the 12 numbers of |lap - target| / spread must be at most eps (the project's style distance D, with the peak-steering-angle number replaced by its ratio term, see below)
  box    every number must be within scale x cap of the target, scale = eps / reference_eps, cap per number = how far a human driver's own laps stray (targets/style_zone.json)
Peak steering angle in corners is car-dependent (wheelbase, tyre slip), so inside the zone it is judged as the RATIO of the commanded peak angle to the angle the corner geometrically needs
(atan(wheelbase x yaw rate / speed), steering ratio 13.4): a one-sided hinge above the human range (ratio_cap). The degrees stay reported.
The EXCESS E = max(D - eps, 0) + the mean over the 12 numbers of the box excess; E = 0 means the lap is inside the zone. design: results2/style_zone_design_2026-11-25/ZONE_DESIGN.md.

Whole-lap, not per piece: RunningZone collects the pedals, the steering and the position step by step and, every `zone_every` decisions, measures the 12 numbers of the lap driven so far; the estimate moves
from the target (no evidence yet) to the measured values as the lap advances, estimate = target + f x (measured - target), f = distance driven / lap length, so the excess of the estimate starts
at 0. The environment pays -zone_w x (change of E): the payments add up to -zone_w x E of the estimate at the end of the episode (the style of the whole stretch driven, as the lap-level quantity).
Brake units (2026-12-01): with brake_grip (the car's grip-limited brake pedal p0 + p1 x speed, body.grip_pedal) the brake signal is measured as a SHARE of the braking limit at the current
speed, the units of the driver model that produced the targets (environment/synthetic_driver.py: pedal = needed deceleration / full deceleration). Without it the raw pedal is measured (runs
before 2026-12-01): on the SF70H replica that reads the agent's braking about 25-30 % lower than the same braking by the driver model.
Units: the steering command is turned into steering wheel degrees with the car's OWN steering lock (EnvConfig.steer_lock_rad: 0.314 rad for the SF70H replica), not the 0.15 rad of the old wrapper in
style_rl/style12.py (that constant would make every steering number 2x too small here).
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from style_rl.drive.body import grip_pedal
from style_rl.dstyle.features import KEYS, style_vector
from style_rl.dstyle.track import Track

ROOT = Path(__file__).resolve().parents[2]
STEER_RATIO = 13.4
DEG_PER_RAD = 57.2957795 * STEER_RATIO               # road-wheel angle [rad] -> steering wheel degrees
ANGLE = KEYS.index("S_corner_peak_angle")
REVERSALS = KEYS.index("S_reversals_5deg_per_km")
MIN_SAMPLES = 50
ENTRY_M, EXIT_M = 100.0, 80.0                         # the corner window of dstyle/features.py: apex -100 m .. +80 m
NEED_FLOOR_DEG = 10.0                                 # a corner window whose path needs less than this is not divided by (a straight is no corner)
MIN_COVER = 0.5                                       # a corner window counts once this share of it has been driven


class ZoneSpec:
    """Target numbers, spreads and the shape of the zone around one driver of targets/style12.json."""

    def __init__(self, name="attacker", targets_dir=None, keys=None):
        """keys: the numbers that make up the zone (a core subset of KEYS, e.g. one per category); None or empty = all 12. The excess, D and 'inside' are then taken over that subset only."""
        tdir = Path(targets_dir or os.environ.get("STYLE_TARGETS") or ROOT / "targets")
        d = json.load(open(tdir / "style12.json"))
        z = json.load(open(tdir / "style_zone.json"))
        assert d["keys"] == KEYS
        self.name = name
        self.target = np.array([d["drivers"][name][k] for k in KEYS], float)
        self.others = {n: np.array([v[k] for k in KEYS], float) for n, v in d["drivers"].items() if n not in (name, "neutral")}      # the other drivers of the set (identity rule)
        self.spread = np.array([d["spread"][k] for k in KEYS], float)
        self.cap_box = np.array([0.0 if z["cap"][k] is None else float(z["cap"][k]) for k in KEYS], float)       # 0 for the angle number: its hinge is its own excess
        self.ref_eps = float(z["reference_eps"])
        self.ratio_cap, self.ratio_unit = float(z["ratio"]["cap"]), float(z["ratio"]["unit"])
        unknown = [k for k in (keys or ()) if k not in KEYS]
        if unknown:
            raise ValueError(f"unknown style numbers {unknown}; known: {KEYS}")
        self.keys = tuple(keys) if keys else tuple(KEYS)
        self.mask = np.array([k in self.keys for k in KEYS])
        self.ALL = np.ones(len(KEYS), bool)

    def scale(self, eps):
        return float(eps) / self.ref_eps

    def excess(self, x, ratio, eps, mask=None):
        """Zone excess of a set of 12 numbers (nan = not measured = on target) and the angle ratio (nan = none yet) at radius eps, over the zone's numbers (self.mask) or over `mask` (self.ALL = all 12).
        'e' always holds all 12 per-number distances."""
        mk = self.mask if mask is None else np.asarray(mask, bool)
        x = np.where(np.isfinite(x), np.asarray(x, float), self.target)
        e = np.abs(x - self.target) / self.spread
        e[ANGLE] = 0.0 if not math.isfinite(ratio) else max(float(ratio) - self.ratio_cap, 0.0) / self.ratio_unit
        D = float(e[mk].mean())
        over = np.maximum(e - self.scale(eps) * self.cap_box, 0.0)
        e_ball, e_box = max(D - float(eps), 0.0), float(over[mk].mean())
        return {"E": e_ball + e_box, "E_ball": e_ball, "E_box": e_box, "D": D, "e": e, "inside": (e_ball + e_box) <= 1e-9}

    def nearest(self, x, mask=None):
        """The driver of the targets file whose numbers are nearest to x in the plain style distance over the zone's numbers (or mask), and that distance;
        the paper's identity rule: a lap counts as this driver's only if he is the nearest."""
        mk = self.mask if mask is None else np.asarray(mask, bool)
        x = np.asarray(x, float)
        dist = {n: float(np.mean(np.abs(x - v)[mk] / self.spread[mk])) for n, v in {self.name: self.target, **self.others}.items()}
        best = min(dist, key=dist.get)
        return best, dist

    def identity_excess(self, x, margin, mask=None):
        """Identity term of the zone: max(D to the own target - D to the nearest other driver + margin, 0), plain style distance over the zone's numbers (or mask), nan = on target.
        0 once the own driver is the nearest by at least `margin` (the paper's identity rule with a safety margin)."""
        mk = self.mask if mask is None else np.asarray(mask, bool)
        x = np.where(np.isfinite(x), np.asarray(x, float), self.target)
        d_own = float(np.mean(np.abs(x - self.target)[mk] / self.spread[mk]))
        d_oth = min(float(np.mean(np.abs(x - v)[mk] / self.spread[mk])) for v in self.others.values())
        return max(d_own - d_oth + float(margin), 0.0)

    def project_distance(self, x):
        """The project's plain style distance D (absolute degrees for the peak angle) of a lap to the target, for comparison with the earlier numbers."""
        return float(np.mean(np.abs(np.asarray(x, float) - self.target) / self.spread))


def angle_ratio(steer_deg, need_deg, station_m, corners, length_m, min_cover=MIN_COVER):
    """Ratio of the mean over the corners of the peak |steering wheel angle| to the mean of the peak |angle the path geometrically needs| in the same corner windows (nan if no corner has been
    driven by `min_cover` of its window)."""
    pk, nd = [], []
    for c in corners.itertuples():
        ds = ((station_m - c.s_apex + length_m / 2) % length_m) - length_m / 2
        w = (ds >= -ENTRY_M) & (ds <= EXIT_M)
        if not w.any() or (ds[w].max() - ds[w].min()) < min_cover * (ENTRY_M + EXIT_M):
            continue
        pk.append(float(np.max(np.abs(steer_deg[w]))))
        nd.append(max(float(np.max(np.abs(need_deg[w]))), NEED_FLOOR_DEG))
    return float(np.mean(pk) / np.mean(nd)) if pk else float("nan")


def lap_numbers(time_s, throttle, brake, steer_deg, need_deg, q, track, corners, covered_m=None):
    """The 12 numbers and the angle ratio of a stretch of driving. q: dict of arrays progress_m, lateral_m, left_width_m, right_width_m. covered_m: distance driven (the steering corrections per km
    are scaled from per km of the whole lap to per km driven)."""
    lap = pd.DataFrame({"time_s": time_s, "throttle": throttle, "brake": brake, "steer_deg": steer_deg})
    m = style_vector(lap, track, corners=corners, q=q)
    x = np.array([m[k] for k in KEYS], float)
    L = float(track.length_m)
    if covered_m is not None and covered_m > 50.0:
        x[REVERSALS] *= L / covered_m
    return x, angle_ratio(np.asarray(steer_deg, float), np.asarray(need_deg, float), np.asarray(q["progress_m"], float), corners, L)


class RunningZone:
    """The running 12 numbers of the lap driven so far, in one environment."""

    def __init__(self, spec, track_csv, wheelbase_m, steer_lock_rad, brake_grip=None):
        """brake_grip: (p0, p1) of the car's grip-limited brake pedal: the brake is recorded as a share of the braking limit (brake / grip pedal at the speed); None = raw pedal."""
        self.spec = spec
        self.brake_grip = None if not brake_grip else (float(brake_grip[0]), float(brake_grip[1]))
        self.track = Track(track_csv)
        self.corners = self.track.find_corners()
        self.L = float(self.track.length_m)
        self.wheelbase = float(wheelbase_m)
        self.deg_per_unit = float(steer_lock_rad) * DEG_PER_RAD          # steering command 1.0 = steer_lock_rad at the road wheels
        self.reset()

    def reset(self):
        self.t, self.thr, self.brk, self.steer, self.need, self.s, self.lat, self.lw, self.rw = ([] for _ in range(9))

    def need_deg(self, yaw_rate, speed):
        return math.atan(self.wheelbase * float(yaw_rate) / max(float(speed), 8.0)) * DEG_PER_RAD

    def add(self, time_s, throttle, brake, steer_unit, progress_m, lateral_m, left_w, right_w, yaw_rate, speed):
        b = float(brake) / float(grip_pedal(self.brake_grip, speed)) if self.brake_grip else float(brake)
        self.t.append(float(time_s)); self.thr.append(float(throttle)); self.brk.append(b); self.steer.append(float(steer_unit) * self.deg_per_unit)
        self.need.append(self.need_deg(yaw_rate, speed)); self.s.append(float(progress_m)); self.lat.append(float(lateral_m)); self.lw.append(float(left_w)); self.rw.append(float(right_w))

    def measure(self, covered_m):
        if len(self.t) < MIN_SAMPLES:
            return np.full(len(KEYS), np.nan), float("nan")
        q = {"progress_m": np.asarray(self.s), "lateral_m": np.asarray(self.lat), "left_width_m": np.asarray(self.lw), "right_width_m": np.asarray(self.rw)}
        return lap_numbers(self.t, self.thr, self.brk, self.steer, self.need, q, self.track, self.corners, covered_m)

    def estimate(self, covered_m):
        """(estimate of the 12 numbers, estimate of the angle ratio, measured numbers, measured ratio): the estimate is the target plus f x (measured - target), f = distance driven / lap length."""
        x, ratio = self.measure(covered_m)
        f = float(np.clip(covered_m / self.L, 0.0, 1.0))
        tgt = self.spec.target
        xm = np.where(np.isfinite(x), x, tgt)
        r_est = self.spec.ratio_cap + f * (ratio - self.spec.ratio_cap) if math.isfinite(ratio) else self.spec.ratio_cap
        return tgt + f * (xm - tgt), r_est, x, ratio


class ZoneGate:
    """Lap first, constraints after: the strength of the style zone follows how well the agent finishes laps, not the number of steps.

    p in [0, 1] is the constraint level. The radius of the zone is start + p x (target - start) and the weight of the zone penalty is p x zone_w (so at p = 0 the reward is the one without the zone).
    After every test (agent alone, noise-free flying lap + other starts + noisy laps):
      competent  the deterministic lap is clean AND reliable (also clean from the other start points) AND its lap time is within the budget (lap 2 / limit lap <= score_max, "a decent time")
                 -> p rises by `up`
      holding    a clean lap that is not reliable or too slow, or at least 3 of 5 noisy laps clean -> p stays
      failing    no clean deterministic lap and at most 1 of 5 noisy laps clean -> p falls by `down`
    The agent is therefore asked for the style only as far as it keeps finishing laps in a decent time, and the constraint backs off when the laps are lost."""

    def __init__(self, start_eps, target_eps, up=0.2, down=0.1, score_max=1.06, p=0.0):
        self.start_eps, self.target_eps, self.up, self.down, self.score_max = float(start_eps), float(target_eps), float(up), float(down), float(score_max)
        self.p = float(p)

    def eps(self):
        return self.start_eps + self.p * (self.target_eps - self.start_eps)

    def scale(self):
        return self.p

    def update(self, rec):
        """rec: one evals.jsonl record (step, det_clean, gated, score, sto_clean, sto_laps). Returns the verdict ('competent', 'holding' or 'failing')."""
        sto = float(rec.get("sto_clean") or 0) / max(int(rec.get("sto_laps") or 1), 1)
        score = rec.get("score")
        if rec.get("det_clean") and rec.get("gated") and score is not None and float(score) <= self.score_max:
            self.p, verdict = min(self.p + self.up, 1.0), "competent"
        elif rec.get("det_clean") or sto >= 0.6:
            verdict = "holding"
        elif sto <= 0.2:
            self.p, verdict = max(self.p - self.down, 0.0), "failing"
        else:
            verdict = "holding"
        return verdict


class GateRollback:
    """The ratchet of the gate (pure logic; the caller keeps the copy of the policy): the policy of the last COMPETENT test is kept together with the level p at which it was competent (the level
    before the test raised it). When `after` tests in a row have no clean deterministic lap the policy is restored, the level goes back to where it was competent and the actor learning rate
    is multiplied by `lr_factor` (not below `lr_floor`): the laps are never lost for long, and every competent test becomes the new save point. At most `max_rollbacks` restores per run.

    Why: the clean laps of these agents sit on the edge of the track limit; a few learning steps flip them (the night runs and the warm starts alternate between clean and off-track tests), and the gate
    alone only lowers the constraint when that happens, it cannot give the laps back."""

    def __init__(self, after=2, lr_factor=0.5, lr_floor=3e-6, max_rollbacks=6):
        self.after, self.lr_factor, self.lr_floor, self.max_rollbacks = max(int(after), 1), float(lr_factor), float(lr_floor), int(max_rollbacks)
        self.has_snapshot, self.p_level, self.step = False, 0.0, None
        self.bad, self.rollbacks = 0, 0

    def observe(self, verdict, det_clean, p_before, step):
        """After a test. verdict: the gate's verdict on it; det_clean: its noise-free lap was clean; p_before: the gate level BEFORE the test updated it.
        Returns 'snapshot' (the tested policy is competent at level p_before: keep it), 'restore' (go back to the kept policy and level) or None."""
        if verdict == "competent":
            self.has_snapshot, self.p_level, self.step, self.bad = True, float(p_before), int(step), 0
            return "snapshot"
        self.bad = 0 if det_clean else self.bad + 1
        if self.has_snapshot and self.bad >= self.after and self.rollbacks < self.max_rollbacks:
            self.bad, self.rollbacks = 0, self.rollbacks + 1
            return "restore"
        return None

    def next_lr(self, lr):
        return max(float(lr) * self.lr_factor, self.lr_floor)


def eps_schedule(n, start, target, release_step, anneal_steps):
    """Radius of the zone after n training steps: `start` until the actor is released, then linearly down to `target` over anneal_steps steps (start <= target or anneal_steps <= 0: the target)."""
    if start <= target or anneal_steps <= 0:
        return float(target)
    f = min(max((n - release_step) / float(anneal_steps), 0.0), 1.0)
    return float(start + f * (target - start))
