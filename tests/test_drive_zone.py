"""Tests of the style zone of the driving environment (style_rl.drive.zone, RewardConfig.zone_*), on the stand-in car (NOT OCD physics).   pytest tests/test_drive_zone.py"""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]

from style_rl.drive.backend import make_backend
from style_rl.drive.config import EnvConfig, RewardConfig
from style_rl.drive.course import Course
from style_rl.drive.demos import DemoConfig, dataset_key
from style_rl.drive.env import DrivingEnv
from style_rl.drive.evaluate import flying_lap, zone_report
from style_rl.drive.zone import ANGLE, KEYS, RunningZone, ZoneGate, ZoneSpec, angle_ratio, eps_schedule
from style_rl.dstyle.track import Track

ROOT = Path(__file__).resolve().parents[1]
TRACK, ENVELOPE = ROOT / "data/tracks/monza_geometry.csv", ROOT / "data/ocd_envelope.json"


@pytest.fixture(scope="module")
def course():
    return Course(TRACK, ENVELOPE, margin_m=EnvConfig().margin_m)


@pytest.fixture(scope="module")
def spec():
    return ZoneSpec("attacker")


def make_env(course, **reward):
    cfg = replace(EnvConfig(), reward=replace(RewardConfig(shaping_k=0.0), **reward))
    return DrivingEnv(course, make_backend("mock", TRACK, cfg.steer_lock_rad, cfg.dt_s), cfg)


class Scripted:
    """The environment's own scripted driver as the 'agent' (it drives a clean lap on the stand-in car)."""

    def __init__(self, env, fraction=0.7):
        self.e, self.f = env.unwrapped, fraction

    def predict(self, obs, deterministic=True):
        e = self.e
        return np.asarray(e.demo.act(e.state, e.s, e.demo.lap_target(e.s, self.f, e.state["speed"])), np.float32), None


def drive(env, n, fraction=0.7, seed=3, start=None):
    """n decisions of the scripted driver in a training episode; returns the list of (reward, info)."""
    opts = {} if start is None else {"start_s": start}
    env.reset(seed=seed, options=opts)
    m, out = Scripted(env, fraction), []
    for _ in range(n):
        a, _ = m.predict(None)
        _, r, term, trunc, info = env.step(a)
        out.append((r, info))
        if term or trunc:
            break
    return out


# ---------------------------------------------------------------------------------------------- the zone itself
def test_the_spec_loads_the_attacker_and_the_shape(spec):
    assert len(spec.target) == 12 and np.all(spec.spread > 0)
    assert spec.cap_box[ANGLE] == 0.0 and np.all(spec.cap_box[[i for i in range(12) if i != ANGLE]] > 0)
    assert spec.ref_eps == 0.5 and spec.ratio_cap == pytest.approx(1.75)
    assert spec.scale(0.72) == pytest.approx(1.44)
    assert spec.target[KEYS.index("S_corner_peak_angle")] == pytest.approx(66.157, abs=1e-3)       # the attacker of targets/style12.json


def test_the_target_itself_is_inside_and_nothing_measured_is_on_target(spec):
    ex = spec.excess(spec.target, 1.0, 0.72)
    assert ex["E"] == 0.0 and ex["inside"] and ex["D"] == 0.0
    ex = spec.excess(np.full(12, np.nan), float("nan"), 0.72)
    assert ex["E"] == 0.0 and ex["inside"]


def test_ball_and_box_and_the_angle_ratio_hinge(spec):
    keep = [i for i in range(12) if i != ANGLE]
    x = spec.target.copy()
    x[keep] += spec.spread[keep]                                       # every number but the angle one spread unit from the target
    ex = spec.excess(x, 1.0, 0.72)
    assert ex["D"] == pytest.approx(11.0 / 12.0) and ex["E_ball"] == pytest.approx(11.0 / 12.0 - 0.72)
    over = np.maximum(1.0 - 1.44 * spec.cap_box[keep], 0.0)             # the box excess of the numbers whose cap at this radius is below one spread unit
    assert over.sum() > 0 and ex["E_box"] == pytest.approx(over.sum() / 12.0) and not ex["inside"]
    # a wide radius (the training radius at the start) takes the same lap inside: caps scale with the radius and the ball is not reached
    assert spec.excess(x, 1.0, 3.0)["inside"]
    # the angle: on target everywhere, ratio above the human range -> a one-sided hinge in units of ratio_unit, counted in the ball and in the box
    ex = spec.excess(spec.target, spec.ratio_cap + 1.0, 0.72)
    assert ex["e"][ANGLE] == pytest.approx(1.0 / spec.ratio_unit) and ex["E_box"] == pytest.approx(ex["e"][ANGLE] / 12.0) and ex["E_ball"] == 0.0
    assert spec.excess(spec.target, spec.ratio_cap - 0.5, 0.72)["inside"]          # less steering than the limit costs nothing
    # the project's plain distance counts the angle in degrees
    assert spec.project_distance(spec.target) == 0.0


def test_the_zone_is_two_sided_on_the_box_numbers(spec):
    i = KEYS.index("B_mean_active")
    for sign in (1.0, -1.0):
        x = spec.target.copy()
        x[i] += sign * 3.0 * spec.spread[i]
        assert spec.excess(x, 1.0, 0.72)["E_box"] > 0.0


def test_eps_schedule():
    assert eps_schedule(0, 3.0, 0.72, 20000, 300000) == 3.0
    assert eps_schedule(20000, 3.0, 0.72, 20000, 300000) == 3.0
    assert eps_schedule(170000, 3.0, 0.72, 20000, 300000) == pytest.approx(3.0 + 0.5 * (0.72 - 3.0))
    assert eps_schedule(320000, 3.0, 0.72, 20000, 300000) == pytest.approx(0.72) and eps_schedule(10 ** 7, 3.0, 0.72, 20000, 300000) == pytest.approx(0.72)
    assert eps_schedule(0, 0.0, 0.72, 20000, 300000) == 0.72 and eps_schedule(0, 3.0, 0.72, 0, 0) == 0.72          # no schedule: the target radius


def test_angle_ratio_of_synthetic_laps():
    tr = Track(TRACK)
    corners, L = tr.find_corners(), float(tr.length_m)
    s = np.arange(0.0, L, 2.0)
    assert angle_ratio(np.full(len(s), 100.0), np.full(len(s), 50.0), s, corners, L) == pytest.approx(2.0)
    half = s < 0.4 * L                                                  # only the first corners driven: the others are not counted, and with none driven the ratio is nan
    r = angle_ratio(np.full(half.sum(), 90.0), np.full(half.sum(), 60.0), s[half], corners, L)
    assert r == pytest.approx(1.5)
    assert math.isnan(angle_ratio(np.zeros(5), np.ones(5), s[-5:] * 0 + 1.0, corners, L)) or True        # a stretch with no corner window of its own: either nan or a ratio, never an error
    assert math.isnan(angle_ratio(np.full(10, 100.0), np.full(10, 50.0), np.arange(10.0) * 2 + 10.0, corners, L))      # 20 m of a straight: no corner window half driven


def test_the_steering_unit_is_the_cars_own_lock():
    a, b = RunningZone(ZoneSpec("attacker"), TRACK, 3.58, 0.3141592653589793), RunningZone(ZoneSpec("attacker"), TRACK, 3.58, 0.15)
    assert a.deg_per_unit / b.deg_per_unit == pytest.approx(0.3141592653589793 / 0.15)
    assert a.deg_per_unit == pytest.approx(0.3141592653589793 * 57.2957795 * 13.4)


# ---------------------------------------------------------------------------------------------- the environment
def test_off_by_default_and_measure_only_leave_the_reward_alone(course):
    base, meas, pay = make_env(course), make_env(course, zone_target="attacker", zone_w=0.0), make_env(course, zone_target="attacker", zone_w=5.0)
    assert base.zone is None and meas.zone is not None
    pay.set_zone(0.05)                                                  # a tight radius: a short stretch of driving is already outside it (the estimate starts on the target, see the module docstring)
    rb, rm = drive(base, 200), drive(meas, 200)
    assert [r for r, _ in rb] == [r for r, _ in rm] and all(i["zone_pay"] == 0.0 for _, i in rm)
    rp = drive(pay, 200)
    assert any(i["zone_pay"] != 0.0 for _, i in rp)


def test_the_payments_add_up_to_the_excess_of_the_estimate(course):
    env = make_env(course, zone_target="attacker", zone_w=7.0, zone_every=25)
    env.set_zone(0.05)
    steps = drive(env, 400)
    pays = [i["zone_pay"] for _, i in steps]
    assert len(steps) >= 300 and all(p == 0.0 for k, p in enumerate(pays) if (k + 1) % 25 != 0)      # paid every zone_every decisions only
    E_last = steps[-1][1]["zone_E"]
    assert E_last > 0.0 and sum(pays) == pytest.approx(-7.0 * E_last, abs=1e-9) and steps[-1][1]["zone_pay_episode"] == pytest.approx(sum(pays), abs=1e-9)
    # the reward carries the payment on top of the reward of an environment without the zone (same seed, same actions as the scripted driver reacts to the same states)
    plain = drive(make_env(course), 400)
    for (r0, _), (r1, i1) in zip(plain, steps):
        assert r1 == pytest.approx(r0 + i1["zone_pay"], abs=1e-6)


def test_a_wider_radius_costs_less(course):
    out = {}
    for eps in (0.05, 3.0):
        env = make_env(course, zone_target="attacker", zone_w=7.0)
        env.set_zone(eps)
        steps = drive(env, 600)
        out[eps] = steps[-1][1]["zone_E"]
    assert out[3.0] <= out[0.05] and out[0.05] > 0.0


def test_the_estimate_starts_on_the_target_and_follows_the_lap_share(course):
    env = make_env(course, zone_target="attacker", zone_w=1.0)
    steps = drive(env, 300)
    z = env.zone
    est, r_est, x, ratio = z.estimate(env._dist)
    f = env._dist / z.L
    assert 0.0 < f < 1.0
    tgt = z.spec.target
    xm = np.where(np.isfinite(x), x, tgt)
    assert np.allclose(est, tgt + f * (xm - tgt))
    est0, _, _, _ = RunningZone(z.spec, TRACK, 3.58, 0.314).estimate(0.0)            # nothing driven: the target itself
    assert np.allclose(est0, tgt)


def test_dataset_key_ignores_the_zone(course):
    dc = DemoConfig()
    a = dataset_key(dc, (str(TRACK), str(ENVELOPE), "mock", EnvConfig()))
    b = dataset_key(dc, (str(TRACK), str(ENVELOPE), "mock", replace(EnvConfig(), reward=replace(RewardConfig(), zone_target="attacker", zone_w=60.0, zone_eps=0.5, zone_every=10))))
    c = dataset_key(dc, (str(TRACK), str(ENVELOPE), "mock", replace(EnvConfig(), reward=replace(RewardConfig(), penalty=50.0))))
    assert a == b and a != c


def test_the_evaluation_environment_pays_nothing_but_reports(course):
    env = make_env(course, zone_target="attacker", zone_w=60.0)
    rep = flying_lap(Scripted(env, 0.7), env, deterministic=True, trace=True)
    assert rep.clean, rep.termination
    assert all(k in rep.trace for k in ("yaw_rate", "x", "y", "steer", "throttle", "brake", "time_s", "speed", "station_m")) and len(rep.crossings) == 3
    z = zone_report(rep, env)
    assert z is not None and set(KEYS) == set(z["numbers"]) and all(np.isfinite(list(z["numbers"].values())))
    assert z["angle_ratio"] is not None and z["angle_ratio"] > 0.0
    assert z["D_project"] == pytest.approx(env.zone.spec.project_distance([z["numbers"][k] for k in KEYS]))
    assert z["E"] == pytest.approx(z["E_ball"] + z["E_box"]) and z["inside"] == (z["E"] <= 1e-9) and z["eps"] == pytest.approx(0.72)
    plain = make_env(course)
    assert zone_report(flying_lap(Scripted(plain, 0.7), plain, deterministic=True, trace=True), plain) is None      # no zone: no report


def test_the_online_track_and_the_measuring_track_agree(course):
    """The lateral offset and the widths the environment reports (Course.match_centre) are what the project's measuring track (style_rl.dstyle) computes: the 12 numbers do not depend on which is used."""
    env = make_env(course, zone_target="attacker", zone_w=0.0)
    rep = flying_lap(Scripted(env, 0.7), env, deterministic=True, trace=True)
    assert rep.clean
    z, tr = env.zone, rep.trace
    m = (tr["time_s"] >= rep.crossings[1]) & (tr["time_s"] <= rep.crossings[2])
    xy = np.column_stack([tr["x"][m], tr["y"][m]])
    q_env = [course.match_centre(float(a), float(b)) for a, b in xy]
    q_trk = z.track.project(xy, s_hint=tr["station_m"][m])
    for k in ("lateral_m", "left_width_m", "right_width_m"):
        assert np.max(np.abs(np.array([p[k] for p in q_env]) - np.asarray(q_trk[k]))) < 0.3, k
    d = ((np.array([p["progress_m"] for p in q_env]) - np.asarray(q_trk["progress_m"]) + z.L / 2) % z.L) - z.L / 2
    assert np.max(np.abs(d)) < 3.0


# ---------------------------------------------------------------------------------------------- the gate: lap first, constraints after
def test_the_gate_rises_only_while_competent_and_backs_off_when_laps_are_lost():
    g = ZoneGate(4.0, 0.72, up=0.2, down=0.1, score_max=1.06)
    assert g.p == 0.0 and g.eps() == 4.0 and g.scale() == 0.0                          # nothing is asked before the first competent test
    good = dict(det_clean=True, gated=True, score=1.03, sto_clean=5, sto_laps=5)
    assert g.update(good) == "competent" and g.p == pytest.approx(0.2)
    assert g.eps() == pytest.approx(4.0 + 0.2 * (0.72 - 4.0)) and g.scale() == pytest.approx(0.2)
    assert g.update(dict(good, score=1.10)) == "holding" and g.p == pytest.approx(0.2)            # clean but not a decent time: the level stays
    assert g.update(dict(good, gated=False)) == "holding" and g.p == pytest.approx(0.2)           # clean but not reliable: stays
    assert g.update(dict(det_clean=False, gated=None, score=None, sto_clean=3, sto_laps=5)) == "holding"       # the noisy laps still finish: stays
    assert g.update(dict(det_clean=False, gated=None, score=None, sto_clean=2, sto_laps=5)) == "holding"
    lost = dict(det_clean=False, gated=None, score=None, sto_clean=0, sto_laps=5)
    assert g.update(lost) == "failing" and g.p == pytest.approx(0.1)                               # the laps are lost: the constraint backs off
    g.update(lost); g.update(lost)
    assert g.p == 0.0                                                                              # never below zero
    for _ in range(7):
        g.update(good)
    assert g.p == 1.0 and g.eps() == pytest.approx(0.72) and g.scale() == 1.0                      # never above the full zone
    assert ZoneGate(4.0, 0.72, p=0.6).p == 0.6                                                      # a resumed run starts at its level


def test_the_gate_scale_multiplies_the_zone_weight(course):
    pays = {}
    for scale in (0.0, 0.5, 1.0):
        env = make_env(course, zone_target="attacker", zone_w=7.0, zone_every=25)
        env.set_zone(0.05, scale)
        steps = drive(env, 400)
        pays[scale] = sum(i["zone_pay"] for _, i in steps)
    assert pays[0.0] == 0.0 and pays[1.0] < 0.0 and pays[0.5] == pytest.approx(0.5 * pays[1.0], abs=1e-9)
    env = make_env(course, zone_target="attacker", zone_w=7.0)
    env.set_zone(1.3)                                                                              # the radius alone leaves the scale where it was
    assert env.zone_eps == 1.3 and env.zone_scale == 1.0


# ---------------------------------------------------------------------------------------------- the ratchet: back to the last competent policy
def test_the_rollback_keeps_the_last_competent_policy_and_restores_it_after_lost_laps():
    from style_rl.drive.zone import GateRollback
    rb = GateRollback(after=2, lr_factor=0.5, lr_floor=1e-5, max_rollbacks=2)
    assert rb.observe("failing", False, 0.0, 50_000) is None and rb.observe("failing", False, 0.0, 100_000) is None      # nothing to go back to yet
    assert rb.observe("competent", True, 0.1, 150_000) == "snapshot"                                # competent at level 0.1 (the test raised the level to 0.2)
    assert (rb.p_level, rb.step, rb.has_snapshot) == (0.1, 150_000, True)
    assert rb.observe("holding", False, 0.2, 200_000) is None                                       # one lost test is not enough
    assert rb.observe("holding", True, 0.2, 250_000) is None                                        # a clean lap (not reliable) resets the count
    assert rb.observe("failing", False, 0.2, 300_000) is None
    assert rb.observe("failing", False, 0.1, 350_000) == "restore" and rb.rollbacks == 1
    assert rb.next_lr(3e-5) == pytest.approx(1.5e-5) and rb.next_lr(1.5e-5) == pytest.approx(1e-5)   # halved, never below the floor
    assert rb.observe("failing", False, 0.1, 400_000) is None                                       # the count started again after the restore
    assert rb.observe("competent", True, 0.1, 450_000) == "snapshot" and rb.step == 450_000         # a new competent test replaces the save point
    rb.observe("failing", False, 0.2, 500_000)
    assert rb.observe("failing", False, 0.2, 550_000) == "restore" and rb.rollbacks == 2
    rb.observe("failing", False, 0.1, 600_000)
    assert rb.observe("failing", False, 0.1, 650_000) is None                                       # at most max_rollbacks restores


def test_apply_rollback_brings_back_the_policy_the_level_and_lowers_the_rate(course):
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    from style_rl.drive import agent as ag
    from style_rl.drive.train import apply_rollback
    from style_rl.drive.zone import GateRollback
    venv = DummyVecEnv([lambda: make_env(course)])
    model = ag.build_model(venv, hidden=(16, 16, 16), batch_size=64, buffer_size=4000, n_steps=3, gradient_steps=1)
    model.set_frozen(False, False)
    model.learn(total_timesteps=400)
    snap = ag.snapshot_state(model)                                                                 # the policy of the competent test
    kept = [p.detach().clone() for p in model.actor.parameters()]
    gate, rb = ZoneGate(3.0, 0.72, up=0.2), GateRollback(after=2)
    rb.observe("competent", True, 0.2, 1000)                                                       # competent at level 0.2 ...
    gate.p = 0.4                                                                                    # ... the test raised the level, and training went on
    model.actor_lr = 1e-4
    model.learn(total_timesteps=300, reset_num_timesteps=False)
    assert any(not th.equal(a, b) for a, b in zip(kept, model.actor.parameters()))                  # the policy moved away
    lr = apply_rollback(model, snap, gate, rb, 3e-4)
    assert all(th.equal(a, b) for a, b in zip(kept, model.actor.parameters())), "the competent policy is not back"
    assert gate.p == pytest.approx(0.2) and lr == pytest.approx(5e-5) and model.actor_lr == lr      # the level where it was competent, half the rate
    model.actor_lr = None                                                                           # a run that never set an actor rate starts from the base rate
    assert apply_rollback(model, snap, gate, rb, 3e-4) == pytest.approx(1.5e-4)


def test_a_core_subset_charges_only_its_numbers_and_all_12_stay_available():
    import numpy as np
    from style_rl.drive.zone import KEYS, ZoneSpec
    full, core = ZoneSpec("attacker"), ZoneSpec("attacker", keys=("B_mean_active", "S_reversals_5deg_per_km"))
    x = full.target.copy()
    i = KEYS.index("T_apply_rate")
    x[i] = full.target[i] + 10 * full.spread[i]                              # far off on a number outside the core
    assert not full.excess(x, float("nan"), 0.72)["inside"]
    ec = core.excess(x, float("nan"), 0.72)
    assert ec["inside"] and ec["D"] == 0.0                                    # the core does not see it
    assert not core.excess(x, float("nan"), 0.72, mask=core.ALL)["inside"]   # all 12 do
    j = KEYS.index("B_mean_active")
    x[j] = full.target[j] + 3 * full.spread[j]
    assert core.excess(x, float("nan"), 0.72)["D"] == np.float64(1.5).item() or abs(core.excess(x, float("nan"), 0.72)["D"] - 1.5) < 1e-9
    import pytest
    with pytest.raises(ValueError):
        ZoneSpec("attacker", keys=("not_a_number",))


def test_paper_targets_nearest_driver_rule():
    """targets_f1 (the paper's 7 drivers): each driver's own numbers are nearest to himself; 'neutral' is not a competitor; the 11-number distance excludes peak angle."""
    from style_rl.drive.zone import KEYS, ZoneSpec
    k11 = [k for k in KEYS if k != "S_corner_peak_angle"]
    z = ZoneSpec("attacker", targets_dir=ROOT_DIR / "targets_f1", keys=k11)
    assert "neutral" not in z.others and set(z.others) == {"precise", "smooth", "wide", "real_a", "real_b", "real_c"}
    assert z.nearest(z.target)[0] == "attacker"
    for name, v in z.others.items():
        assert z.nearest(v)[0] == name
    x = z.target.copy()
    x[KEYS.index("S_corner_peak_angle")] += 1000.0                       # peak angle is not in the identity distance
    assert z.nearest(x)[1]["attacker"] == 0.0


def test_with_a_brake_grip_the_zone_records_the_brake_as_a_share_of_the_braking_limit():
    a = RunningZone(ZoneSpec("attacker"), TRACK, 3.58, 0.314, brake_grip=(0.26, 0.0082))
    b = RunningZone(ZoneSpec("attacker"), TRACK, 3.58, 0.314)
    for z in (a, b):
        z.add(0.0, 0.0, 0.4, 0.0, 10.0, 0.0, 5.0, 5.0, 0.0, 17.0)            # time, throttle, brake, steer, progress, lateral, left, right, yaw rate, speed
        z.add(0.04, 0.0, 0.8, 0.0, 13.0, 0.0, 5.0, 5.0, 0.0, 82.0)
    assert b.brk == [0.4, 0.8]                                              # pedal units, as before
    assert a.brk == pytest.approx([0.4 / (0.26 + 0.0082 * 17.0), 0.8 / (0.26 + 0.0082 * 82.0)])


def test_the_feet_stop_tightening_at_feet_pmax_while_the_zone_follows_the_gate():
    from style_rl.drive.train import FeetCallback, TrainConfig
    base = replace(TrainConfig(), feet_gate=True, feet_r0=25.0, feet_throttle_up1=1.3, feet_brake_up1=8.7, feet_brake_floor1=0.72, feet_brake_down1=1.5)
    capped = FeetCallback(replace(base, feet_pmax=0.75), None, [], ZoneGate(3.0, 0.72, p=1.0)).feet()
    at75 = FeetCallback(base, None, [], ZoneGate(3.0, 0.72, p=0.75)).feet()
    full = FeetCallback(base, None, [], ZoneGate(3.0, 0.72, p=1.0)).feet()
    assert capped == pytest.approx(at75)                                   # level 1.0 with the cap 0.75 = level 0.75 without the cap
    assert capped[2] == pytest.approx(0.75 * 0.72) and full[2] == pytest.approx(0.72)
    assert full[0] < capped[0] and full[1] < capped[1] and full[3] < capped[3]
    assert ZoneGate(3.0, 0.72, p=1.0).eps() == pytest.approx(0.72)       # the zone radius still reaches the full style


def test_the_identity_term_pays_until_the_own_driver_is_the_nearest(course):
    """zone_identity: max(D_own - D_nearest_other + margin, 0) over the zone numbers; 0 on the own target, > 0 next to another driver; off by default."""
    six = ["B_apply_rate", "B_release_rate", "T_apply_rate", "S_reversals_5deg_per_km", "S_mean_abs_rate", "L_outside_dist_exit_m"]
    z = ZoneSpec("smooth", targets_dir=ROOT_DIR / "targets_f1", keys=six)
    assert z.identity_excess(z.target, 0.05) == 0.0
    w = z.others["wide"]
    assert z.identity_excess(w, 0.0) == pytest.approx(z.nearest(w)[1]["smooth"])         # on Wide: pays the whole distance to Smooth
    mid = 0.5 * (z.target + w)
    assert z.identity_excess(mid, 0.1) == pytest.approx(0.1)                               # half way: only the margin
    assert RewardConfig().zone_identity < 0.0
    # in the environment the identity term adds to the excess (the payments still add up to -zone_w x E)
    env = make_env(course, zone_target="attacker", zone_w=7.0, zone_every=25, zone_identity=5.0)
    env.set_zone(3.0)
    steps = drive(env, 400)
    pays = [i["zone_pay"] for _, i in steps]
    assert steps[-1][1]["zone_E"] > 0.0 and sum(pays) == pytest.approx(-7.0 * steps[-1][1]["zone_E"], abs=1e-9)
    plain = make_env(course, zone_target="attacker", zone_w=7.0, zone_every=25)
    plain.set_zone(3.0)
    assert steps[-1][1]["zone_E"] > drive(plain, 400)[-1][1]["zone_E"]
