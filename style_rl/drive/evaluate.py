"""Evaluation of a SAC model on the driving environment: the flying lap (reported lap time) and the probe episodes (collapse guard)."""
from dataclasses import dataclass, field

import numpy as np
import torch as th


@dataclass
class LapReport:
    clean: bool                     # all timed laps finished, no failure, no truncation
    lap_times_s: list
    termination: str
    truncation: str
    decisions: int
    trace: dict = field(repr=False, default_factory=dict)
    crossings: list = field(default_factory=list)       # the times [s, evaluation clock] at which the car crossed the line (the first at the start of timed lap 1): the trace of lap 2 is [crossings[1], crossings[2]]

    @property
    def lap2_s(self):
        return self.lap_times_s[1] if len(self.lap_times_s) >= 2 else None


def flying_lap(model, env, *, deterministic, seed=0, trace=False, start_s=None, start_speed=None):
    """One evaluation episode (evaluation mode: run-in, then eval_laps timed laps; lap 2 is the flying lap). start_s / start_speed: another start station (m) and speed (m/s) than the standard
    run-in 200 m before the line (the car then drives on to the line, and the two timed laps follow)."""
    e = env.unwrapped
    if not deterministic:
        th.manual_seed(int(seed))
    options = {"evaluation": True}
    if start_s is not None:
        options["start_s"] = float(start_s)
    if start_speed is not None:
        options["start_speed"] = float(start_speed)
    obs, _ = env.reset(seed=int(seed), options=options)
    rec = {k: [] for k in ("station_m", "x", "y", "speed", "e", "steer", "throttle", "brake", "time_s", "yaw_rate")} if trace else {}
    n = 0
    while True:
        a, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(a)
        n += 1
        if trace:
            ex = info.get("executed_total", a)                  # with a style twin the car got twin + residual, not the policy's action alone
            for k, v in (("station_m", info["station_m"]), ("x", e.state["x"]), ("y", e.state["y"]), ("speed", info["speed"]), ("e", info["e_ref"]), ("steer", float(ex[0])),
                         ("throttle", e._pedal(ex[1])), ("brake", e._pedal(ex[2])), ("time_s", info["time_s"]), ("yaw_rate", e.state["yaw_rate"])):
                rec[k].append(v)
        if term or trunc:
            break
    times = list(info.get("lap_times_s", []))
    clean = info["termination"] == "lap_complete" and len(times) == e.cfg.eval_laps
    return LapReport(clean, times, str(info["termination"]), str(info["truncation"]), n, {k: np.asarray(v) for k, v in rec.items()}, list(info.get("line_crossings_s", [])))


def zone_report(rep, env):
    """The style zone (zone.py) of a test lap: the 12 numbers of lap 2 (the flying lap), the angle ratio, the project distance D to the target, the zone distance D (peak angle as its ratio hinge),
    the excess E at the target radius and whether the lap is inside the zone. None if the environment has no zone, the lap is not clean or the trace has no yaw rate (laps saved before the zone existed)."""
    e = env.unwrapped
    if e.zone is None or not rep.clean or "yaw_rate" not in rep.trace or len(rep.crossings) < 3:
        return None
    from .zone import KEYS, lap_numbers
    z, tr = e.zone, rep.trace
    t = np.asarray(tr["time_s"], float)
    m = (t >= rep.crossings[1]) & (t <= rep.crossings[2])
    if m.sum() < 50:
        return None
    qs = [e.course.match_centre(float(x), float(y)) for x, y in zip(np.asarray(tr["x"])[m], np.asarray(tr["y"])[m])]
    q = {k: np.array([p[k] for p in qs], float) for k in ("progress_m", "lateral_m", "left_width_m", "right_width_m")}
    steer = np.asarray(tr["steer"], float)[m] * z.deg_per_unit
    need = np.array([z.need_deg(r, v) for r, v in zip(np.asarray(tr["yaw_rate"])[m], np.asarray(tr["speed"])[m])])
    brake = np.asarray(tr["brake"], float)[m]
    if getattr(z, "brake_grip", None):                                         # shares of the braking limit, the units of the targets (zone.py, body.grip_pedal)
        from .body import grip_pedal
        brake = brake / grip_pedal(z.brake_grip, np.asarray(tr["speed"], float)[m])
    x, ratio = lap_numbers(t[m], np.asarray(tr["throttle"], float)[m], brake, steer, need, q, z.track, z.corners)
    ex = z.spec.excess(x, ratio, e.cfg.reward.zone_eps)
    ea = z.spec.excess(x, ratio, e.cfg.reward.zone_eps, mask=z.spec.ALL)          # all 12 numbers, whatever the charged set is
    near, dist = z.spec.nearest(x)
    ratio_ok = (not np.isfinite(ratio)) or ratio <= z.spec.ratio_cap
    inside_paper = bool(ex["inside"]) and near == z.spec.name and ratio_ok                     # radius on the zone numbers + nearest driver + steering ratio
    return {"keys": list(z.spec.keys), "D_zone_all": ea["D"], "E_all": ea["E"], "inside_all": bool(ea["inside"]),"numbers": {k: float(v) for k, v in zip(KEYS, x)}, "angle_ratio": None if not np.isfinite(ratio) else float(ratio), "D_project": z.spec.project_distance(x), "D_zone": ex["D"],
            "E": ex["E"], "E_ball": ex["E_ball"], "E_box": ex["E_box"], "inside": bool(ex["inside"]), "nearest": near, "D_to_drivers": {k: round(v, 4) for k, v in dist.items()}, "ratio_ok": bool(ratio_ok), "inside_paper": inside_paper, "eps": float(e.cfg.reward.zone_eps), "e": {k: float(v) for k, v in zip(KEYS, ex["e"])},
            "brake_units": "share of the braking limit" if getattr(z, "brake_grip", None) else "pedal"}


def smoothness(trace, env):
    """How busy the hands and feet are on a test lap (the whole evaluation trace: run-in and both timed laps), per decision of 0.04 s: steering change (mean |a(t) - a(t-1)|, in units of full lock),
    steering jerk (mean |second difference|), the same two on the straights only (straightness > 0.5), mean |steering| on the straights, pedal jerk (throttle + brake pedal) and the share of time
    with both pedals above 0.2. A calm driver is below 0.01 on the steering change; run a2's best lap had 0.15 (0.26 steering jerk)."""
    e = env.unwrapped
    st, th, br, s = (np.asarray(trace[k], float) for k in ("steer", "throttle", "brake", "station_m"))
    if len(st) < 4:
        return None
    d1, d2 = np.abs(np.diff(st)), np.abs(np.diff(st, 2))
    straight = e._straight[(s[1:-1] / e._straight_ds).astype(int) % len(e._straight)] > 0.5
    pick = lambda a, m: float(a[m].mean()) if m.any() else None
    return {"steer_change": float(d1.mean()), "steer_jerk": float(d2.mean()), "steer_change_straight": pick(d1[:-1], straight[: len(d1) - 1]), "steer_jerk_straight": pick(d2, straight),
            "steer_abs_straight": pick(np.abs(st[1:-1]), straight), "pedal_jerk": float(np.abs(np.diff(th, 2)).mean() + np.abs(np.diff(br, 2)).mean()),
            "both_pedals": float((np.minimum(th, br) > 0.2).mean())}


def varied_starts(length_m, n, offset_fraction=0.5):
    """n start stations spread evenly around the lap, the first at `offset_fraction` of a spacing (never at the line itself, which the standard evaluation start is near)."""
    return [((k + offset_fraction) * length_m / n) % length_m for k in range(n)]


def reliability(model, env, n_starts, seed=0):
    """Deterministic flying laps (two timed laps each) from n_starts different stations around the lap. A start whose settle phase leaves the track by the scripted driver's fault is skipped.
    Returns {"of": starts used, "clean": clean ones, "lap2_s": [lap 2 of the clean ones], "ends": [how each ended], "starts_m": [...]}."""
    e = env.unwrapped
    out = {"of": 0, "clean": 0, "lap2_s": [], "ends": [], "starts_m": []}
    for k, s0 in enumerate(varied_starts(float(e.course.L), n_starts)):
        try:
            rep = flying_lap(model, env, deterministic=True, seed=int(seed) + 100 + k, start_s=s0)
        except RuntimeError:
            continue
        out["of"] += 1
        out["starts_m"].append(round(s0, 1))
        out["ends"].append(rep.termination)
        if rep.clean:
            out["clean"] += 1
            out["lap2_s"].append(rep.lap2_s)
    return out


def make_probe_starts(env, n_starts=8, offset_m=37.0, shift_m=50.0, max_shifts=10, seed_base=1000):
    """Evenly spaced starts around the lap; a start whose settle phase fails is shifted."""
    L = float(env.unwrapped.course.L)
    starts = []
    for k in range(n_starts):
        s = k * L / n_starts + offset_m
        for shift in range(max_shifts + 1):
            try:
                env.reset(seed=seed_base + k, options={"start_s": s % L})
                break
            except RuntimeError:
                s += shift_m
        else:
            raise RuntimeError(f"probe start {k}: no start that settles on the track")
        starts.append({"k": k, "s": float(s % L), "seed": seed_base + k})
    return starts


def probe(model, env, starts):
    """Deterministic probe episodes (env in training mode, short max_episode_s) from `starts`: progress driven [m] and the end cause of each."""
    progress, causes = [], []
    for st in starts:
        obs, _ = env.reset(seed=st["seed"], options={"start_s": st["s"]})
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        progress.append(float(info["progress_m"]))
        causes.append(info["termination"] or info["truncation"])
    return {"progress_m": progress, "causes": causes, "mean_progress_m": float(np.mean(progress))}
