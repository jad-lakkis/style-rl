"""Tests of the style twin (style_rl.drive.twin) and of the residual mode of the driving environment, on the stand-in car (NOT OCD physics).   pytest tests/test_drive_twin.py"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from style_rl.drive.backend import make_backend
from style_rl.drive.config import EnvConfig
from style_rl.drive.course import Course
from style_rl.drive.env import DrivingEnv
from style_rl.drive.evaluate import flying_lap
from style_rl.drive.twin import StyleTwin, TwinKnobs

ROOT = Path(__file__).resolve().parents[1]
TRACK, ENVELOPE = ROOT / "data/tracks/monza_geometry.csv", ROOT / "data/ocd_envelope.json"
GENTLE = TwinKnobs(brake_use=0.6, lat_use=0.85)               # completes a lap on the stand-in car; aggressive settings need the real car's physics


@pytest.fixture(scope="module")
def course():
    return Course(TRACK, ENVELOPE, margin_m=EnvConfig().margin_m)


def make_env(course, knobs=GENTLE, rho=(0.0, 0.0, 0.0), **kw):
    cfg = replace(EnvConfig(), twin=knobs.to_json(), twin_rho=tuple(rho), **kw)
    return DrivingEnv(course, make_backend("mock", TRACK, cfg.steer_lock_rad, cfg.dt_s), cfg)


class Zero:
    def predict(self, obs, deterministic=True):
        return np.zeros(3, np.float32), None


def drive(env, n, action=(0.0, 0.0, 0.0), seed=3, start=None):
    opts = {} if start is None else {"start_s": start}
    env.reset(seed=seed, options=opts)
    out = []
    for _ in range(n):
        _, r, term, trunc, info = env.step(np.asarray(action, np.float32))
        out.append(info)
        if term or trunc:
            break
    return out


# ---------------------------------------------------------------------------------------------- knobs
def test_knobs_load_from_json_dict_and_file_and_reject_unknown_keys(tmp_path):
    k = TwinKnobs(brake_use=0.7, brake_attack=9.0)
    assert TwinKnobs.load(k.to_json(driver="x")) == k                          # extra keys 'driver' and 'note' are allowed
    assert TwinKnobs.load({"brake_use": 0.7, "brake_attack": 9.0}) == replace(TwinKnobs(), brake_use=0.7, brake_attack=9.0)
    p = tmp_path / "k.json"
    p.write_text(k.to_json())
    assert TwinKnobs.load(str(p)) == k and TwinKnobs.load(k) is k
    with pytest.raises(ValueError):
        TwinKnobs.load({"brake_usse": 0.7})


# ---------------------------------------------------------------------------------------------- the profile and the pedals
def test_a_profile_with_scaled_limits_is_slower_and_unit_limits_give_the_qss_profile(course):
    v1, t1 = course.profile(1.0, 1.0, 1.0)
    assert t1 == pytest.approx(course.qss_lap_time_s, rel=1e-6) and np.allclose(v1, course.v_qss)
    assert course.profile(1.0, 0.6, 1.0)[1] > t1 and course.profile(0.85, 1.0, 1.0)[1] > t1 and course.profile(1.0, 1.0, 0.8)[1] > t1


def test_the_brake_pedal_limit_rises_with_speed_and_scales_with_brake_use(course):
    cfg = EnvConfig()
    full, half = StyleTwin(course, cfg, TwinKnobs(brake_use=1.0)), StyleTwin(course, cfg, TwinKnobs(brake_use=0.5))
    lim = [full.brake_pedal_limit(v) for v in (10.0, 20.0, 40.0, 60.0, 80.0, 95.0)]
    assert all(b >= a for a, b in zip(lim, lim[1:])) and lim[-1] <= 1.0 and lim[0] >= 0.15
    assert full.brake_pedal_limit(80.0) == pytest.approx(0.26 + 0.0082 * 80.0)           # the replica's grip limit (twin.py)
    assert half.brake_pedal_limit(80.0) == pytest.approx(0.5 * full.brake_pedal_limit(80.0))


def test_the_pedal_rates_respect_the_limits(course):
    k = TwinKnobs(brake_use=0.6, lat_use=0.85, brake_attack=4.0, brake_release=1.5, throttle_attack=2.0, throttle_release=3.0)
    env = make_env(course, k)
    infos = drive(env, 1500, start=700.0)
    assert len(infos) > 500
    cfg = env.cfg
    pedal = lambda a: np.array([cfg and env._pedal(x) for x in a])
    thr = np.array([env._pedal(i["twin_action"][1]) for i in infos])
    brk = np.array([env._pedal(i["twin_action"][2]) for i in infos])
    dt = cfg.dt_s
    assert brk.max() > 0.1 and thr.max() > 0.5                                 # it does brake and accelerate in this stretch
    db, dtr = np.diff(brk), np.diff(thr)
    assert db.max() <= k.brake_attack * dt + 1e-6 and -db.min() <= k.brake_release * dt + 1e-6
    assert dtr.max() <= k.throttle_attack * dt + 1e-6
    lifts = dtr[(dtr < 0) & (brk[1:] == 0.0)]                                  # lifting without braking is rate limited; the cut for the brake is immediate
    assert lifts.size == 0 or -lifts.min() <= k.throttle_release * dt + 1e-6


def test_full_throttle_whenever_the_aimed_speed_is_not_below_the_speed(course):
    cfg = EnvConfig()
    state = {"x": float(course.ref_xy[0][0]), "y": float(course.ref_xy[0][1]), "yaw": float(course.ref_heading[0]), "speed": 40.0, "slip_rl": 0.0, "slip_rr": 0.0}
    for ft, expect in ((True, 1.0), (False, None)):
        tw = StyleTwin(course, cfg, TwinKnobs(full_throttle=ft, throttle_attack=50.0))
        for _ in range(5):
            a = tw.act(state, 0.0, v_target=40.3)                              # 0.3 m/s below the target: the speed controller alone would give 0.12 + integral
        thr = (a[1] + 0.5) / (cfg.pedal_full_at + 0.5)
        if expect is not None:
            assert thr == pytest.approx(expect, abs=1e-6)
        else:
            assert thr < 0.6
    tw = StyleTwin(course, cfg, TwinKnobs(full_throttle=True, throttle_attack=50.0))
    for _ in range(5):
        a = tw.act(state, 0.0, v_target=35.0)                                  # the aimed speed 5 m/s below the speed: no throttle
    assert a[1] <= -0.5 + 1e-6 or (a[1] + 0.5) / (cfg.pedal_full_at + 0.5) < 0.01


def test_the_twin_drives_a_clean_lap_close_to_its_own_profile(course):
    env = make_env(course)
    rep = flying_lap(Zero(), env, deterministic=True, seed=0, trace=True)
    assert rep.clean, rep.termination
    assert rep.lap2_s == pytest.approx(env.twin.profile_lap_s, rel=0.03)       # the profile and the pedals are consistent: it neither runs away from nor lags its own aim
    assert rep.lap2_s > course.qss_lap_time_s                                  # a driver who uses less than the limits is slower than the ceiling


# ---------------------------------------------------------------------------------------------- the residual
def test_a_zero_residual_is_the_twin_and_the_residual_is_bounded(course):
    rho = (0.1, 0.2, 0.3)
    env = make_env(course, rho=rho)
    base = drive(make_env(course, rho=(0.0, 0.0, 0.0)), 200)
    zero = drive(env, 200)
    assert all(np.allclose(a["executed_total"], b["executed_total"]) for a, b in zip(base, zero))
    env2 = make_env(course, rho=rho)
    for act in ((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0), (0.3, -0.7, 0.5)):
        for info in drive(env2, 60, action=act, seed=5, start=1500.0):
            diff = np.abs(info["executed_total"] - info["twin_action"])
            assert np.all(diff <= np.asarray(rho) + 1e-6)                       # never further from the twin than rho (the clip at +-1 can only shrink it)
    assert np.allclose(drive(env2, 5, action=(0.5, -0.5, 0.25))[2]["executed_action"], [0.5, -0.5, 0.25])      # the replay buffer stores the policy's own action


def test_the_authority_can_be_changed_and_evaluation_uses_the_same_structure(course):
    env = make_env(course, rho=(0.0, 0.0, 0.0))
    env.set_residual(0.25)
    assert np.allclose(env.res_rho, 0.25)
    env.set_residual((0.1, 0.2, 5.0))
    assert np.allclose(env.res_rho, (0.1, 0.2, 1.0))                            # at most the whole action range
    env.reset(seed=1, options={"evaluation": True})
    _, _, _, _, info = env.step(np.ones(3, np.float32))
    assert "twin_action" in info and not np.allclose(info["executed_total"], info["twin_action"])
    plain = DrivingEnv(course, make_backend("mock", TRACK, EnvConfig().steer_lock_rad, EnvConfig().dt_s), EnvConfig())
    with pytest.raises(RuntimeError):
        plain.set_residual(0.1)


def test_the_test_lap_trace_records_what_the_car_got(course):
    env = make_env(course, rho=(0.2, 0.2, 0.2))
    class Push:
        def predict(self, obs, deterministic=True):
            return np.array([0.0, 1.0, 0.0], np.float32), None
    rep = flying_lap(Push(), env, deterministic=True, seed=0, trace=True)
    # a policy that only asks for 'more throttle' (action 1.0 = full pedal) must show up as throttle >= the twin's alone on the stretches where the twin is not already at full throttle
    base = flying_lap(Zero(), make_env(course), deterministic=True, seed=0, trace=True)
    n = min(len(rep.trace["throttle"]), len(base.trace["throttle"]), 400)
    assert rep.trace["throttle"][:n].mean() >= base.trace["throttle"][:n].mean() - 1e-9


# ---------------------------------------------------------------------------------------------- the fit (scripts/twin_fit.py)
def _fit_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("twin_fit", ROOT / "scripts" / "twin_fit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_evolution_strategy_finds_a_known_minimum():
    tf = _fit_module()
    target = np.array([0.7, 0.3, 0.55, 0.9])
    f = lambda x: float(((x - target) ** 2).sum())
    best_c, best_x = tf.evolve(f, np.full(4, 0.2), 0.25, 160, 10, 1, lambda *a: None)
    assert best_c < 0.01 and np.allclose(best_x, target, atol=0.1)


def test_knob_vectors_round_trip_and_the_cost_counts_what_fails():
    tf = _fit_module()
    names = ["brake_use", "brake_attack", "steer_wobble"]
    k = TwinKnobs(brake_use=0.7, brake_attack=3.0, steer_wobble=0.04)
    x = tf.unit_from(k, names)
    assert np.all((x >= 0) & (x <= 1)) and tf.knobs_from(x, names, TwinKnobs()).brake_attack == pytest.approx(3.0)
    assert tf.knobs_from(np.array([2.0, -1.0, 0.5]), names, TwinKnobs()).brake_use == pytest.approx(1.0)           # outside the unit cube is clipped to the range
    target, spread, w = np.zeros(12), np.ones(12), np.ones(12)
    assert tf.cost_of({"clean": False}, target, spread, w)[0] >= 9.0
    z = {"numbers": {k_: 1.0 for k_ in tf.KEYS}}
    assert tf.cost_of({"clean": True, "zone": z}, target, spread, w)[0] == pytest.approx(1.0)
    w2 = np.ones(12)
    w2[0] = 3.0
    z2 = {"numbers": {k_: (3.0 if k_ == tf.KEYS[0] else 0.0) for k_ in tf.KEYS}}
    assert tf.cost_of({"clean": True, "zone": z2}, target, spread, w2)[0] == pytest.approx(9.0 / 14.0)             # the core number counts three times


def test_set_twin_replaces_the_knobs(course):
    env = make_env(course)
    t0 = env.twin
    env.set_twin(TwinKnobs(brake_use=0.4))
    assert env.twin is not t0 and env.twin.k.brake_use == 0.4


def test_the_authority_schedule_follows_the_gate_level_or_the_ramp():
    from types import SimpleNamespace
    from style_rl.drive.train import ResidualCallback
    from style_rl.drive.zone import ZoneGate
    cfg = SimpleNamespace(twin_rho0=(0.05, 0.10, 0.10), twin_rho1=(0.25, 0.60, 0.60), twin_ramp_steps=1000)
    cb = ResidualCallback(cfg, None, [], gate=None)
    p, rho = cb.rho(0)
    assert p == 0.0 and np.allclose(rho, (0.05, 0.10, 0.10))
    p, rho = cb.rho(500)
    assert p == pytest.approx(0.5) and np.allclose(rho, (0.15, 0.35, 0.35))
    assert cb.rho(5000)[0] == 1.0                                                  # the ramp ends at the full authority
    gate = ZoneGate(3.0, 0.72, up=0.4)
    cb = ResidualCallback(cfg, None, [], gate=gate)
    assert cb.rho(10**6)[0] == 0.0                                                  # with a gate the level decides, not the step
    gate.update(dict(det_clean=True, gated=True, score=1.02, sto_clean=5, sto_laps=5))
    p, rho = cb.rho(10**6)
    assert p == pytest.approx(0.4) and np.allclose(rho, (0.05 + 0.4 * 0.2, 0.10 + 0.4 * 0.5, 0.10 + 0.4 * 0.5))


def test_the_demonstration_key_ignores_the_twin():
    from style_rl.drive.demos import DemoConfig, dataset_key
    dc = DemoConfig()
    a = dataset_key(dc, (str(TRACK), str(ENVELOPE), "mock", EnvConfig()))
    b = dataset_key(dc, (str(TRACK), str(ENVELOPE), "mock", replace(EnvConfig(), twin=GENTLE.to_json(), twin_rho=(0.3, 0.3, 0.3))))
    assert a == b                                      # cached demonstrations of earlier runs keep their key


def test_the_fit_output_file_loads_back(tmp_path):
    """scripts/twin_fit.py writes best_knobs.json with the labels driver, fitted_cost and car; the file must load as knobs again (--twin best_knobs.json, a continued fit)."""
    k = TwinKnobs(lat_use=0.83, brake_use=0.7)
    f = tmp_path / "best_knobs.json"
    f.write_text(k.to_json(driver="attacker", fitted_cost=1.234, car="ac_sf70h"))
    assert TwinKnobs.load(str(f)) == k
    with pytest.raises(ValueError):
        TwinKnobs.load({"lat_use": 0.8, "not_a_knob": 1})
