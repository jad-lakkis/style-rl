"""Tests of the driver's body (style_rl/drive/body.py): the steering filter, the pedal limits, the environment hook, the gate's cut-off and the portable actor's copy of the stage (the Assetto Corsa
runner applies the same stage).  On the stand-in car (NOT OCD physics).   pytest tests/test_drive_body.py"""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from style_rl.drive.backend import make_backend
from style_rl.drive.body import Body, TAU_K, steer_hz_at
from style_rl.drive.config import EnvConfig
from style_rl.drive.course import Course
from style_rl.drive.env import DrivingEnv

ROOT = Path(__file__).resolve().parents[1]
TRACK, ENVELOPE = ROOT / "data/tracks/monza_geometry.csv", ROOT / "data/ocd_envelope.json"
DT = 0.04


@pytest.fixture(scope="module")
def course():
    return Course(TRACK, ENVELOPE, margin_m=EnvConfig().margin_m)


def make_env(course, **body):
    cfg = replace(EnvConfig(), **body)
    return DrivingEnv(course, make_backend("mock", TRACK, cfg.steer_lock_rad, cfg.dt_s), cfg)


def run_sine(body, hz, seconds=20.0):
    """Steady-state amplitude of the steering output for a unit sine at `hz` (the first 5 seconds are skipped)."""
    n = int(seconds / DT)
    t = np.arange(n) * DT
    body.reset([0.0, -1.0, -1.0])
    y = np.array([body.step([math.sin(2 * math.pi * hz * ti), -1.0, -1.0])[0] for ti in t])
    return float(np.abs(y[int(5.0 / DT):]).max())


def test_a_body_with_nothing_set_is_inactive_and_passes_everything_through():
    b = Body(DT)
    assert not b.active
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.uniform(-1, 1, 3)
        assert np.allclose(b.step(a), a, atol=1e-6)


def test_the_steering_filter_is_minus_3_db_at_its_cutoff():
    for fc in (1.0, 1.5):                                                    # (a 3 Hz cut-off at 25 Hz sampling is close to the sampling limit: its sampled gain is 0.74, not used for the human range)
        assert run_sine(Body(DT, steer_hz=fc), fc) == pytest.approx(1 / math.sqrt(2), abs=0.05)
        assert run_sine(Body(DT, steer_hz=fc), 0.2 * fc) > 0.93              # slow inputs go through
        assert run_sine(Body(DT, steer_hz=fc), 4.0 * fc) < 0.17              # chatter does not (analytic 0.13 at 4 x the cut-off; the sampled filter 0.14-0.16)


def test_the_step_response_does_not_overshoot_and_a_ramp_is_delayed_by_two_time_constants_minus_a_step():
    b = Body(DT, steer_hz=1.5)
    b.reset([0.0, -1.0, -1.0])
    y = np.array([b.step([1.0, -1.0, -1.0])[0] for _ in range(200)])
    assert (np.diff(y) >= -1e-9).all() and y.max() <= 1.0 + 1e-9 and y[-1] > 0.999
    tau = TAU_K / 1.5
    b.reset([0.0, -1.0, -1.0])
    slope = 0.2                                                              # action units per second
    out = [b.step([min(slope * k * DT, 1.0), -1.0, -1.0])[0] for k in range(150)]
    k = 100
    lag = slope * k * DT - out[k]
    assert lag == pytest.approx(slope * (2 * tau - DT), rel=0.1)             # a steady ramp is delayed by 2 tau - one decision = 0.205 / fc - 0.04 s (0.10 s at 1.5 Hz)


def test_reset_leaves_no_transient_and_the_cutoff_can_change_on_the_fly():
    b = Body(DT, steer_hz=1.0)
    b.reset([0.4, -1.0, -1.0])
    assert all(abs(b.step([0.4, -1.0, -1.0])[0] - 0.4) < 1e-6 for _ in range(20))
    b.set_steer_hz(3.0)                                                      # the state stays, no jump
    assert abs(b.step([0.4, -1.0, -1.0])[0] - 0.4) < 1e-6
    b.set_steer_hz(0.0)
    assert b.step([0.1, -1.0, -1.0])[0] == pytest.approx(0.1, abs=1e-6)      # no filter: straight through
    b.set_steer_hz(11.5)                                                     # above 0.45 x the decision rate: no filter either
    assert b.steer_hz == 0.0


def test_rate_limit_slew_limits_and_brake_cap():
    b = Body(DT, steer_rate=1.0, throttle_rate=(5.0, 0.0), brake_rate=(0.0, 2.0), brake_cap=0.4)
    b.reset([0.0, -1.0, 0.4])
    o = b.step([1.0, 1.0, 1.0])
    assert o[0] == pytest.approx(0.04, abs=1e-6)                             # 1 action unit per second x 0.04 s
    assert o[1] == pytest.approx(-1.0 + 5.0 * DT, abs=1e-6)                  # the throttle may rise 0.2 per decision
    assert o[2] == pytest.approx(0.4, abs=1e-6)                              # the brake never goes above its cap
    o = b.step([0.0, -1.0, -1.0])
    assert o[1] == pytest.approx(-1.0, abs=1e-6)                             # no limit on the way down
    assert o[2] == pytest.approx(0.4 - 2.0 * DT, abs=1e-6)                   # the brake may fall 0.08 per decision


def test_the_body_travels_as_a_dict():
    b = Body(DT, steer_hz=1.7, steer_rate=3.0, throttle_rate=(4.0, 6.0), brake_rate=(5.0, 7.0), brake_cap=0.8)
    c = Body.from_dict(b.to_dict())
    rng = np.random.default_rng(1)
    b.reset([0, -1, -1])
    c.reset([0, -1, -1])
    for _ in range(100):
        a = rng.uniform(-1, 1, 3)
        assert np.allclose(b.step(a), c.step(a), atol=1e-7)


def test_cutoff_at_the_gate_level_goes_from_loose_to_tight_in_equal_log_steps():
    assert steer_hz_at(0.0, 4.0, 1.0) == pytest.approx(4.0)
    assert steer_hz_at(1.0, 4.0, 1.0) == pytest.approx(1.0)
    assert steer_hz_at(0.5, 4.0, 1.0) == pytest.approx(2.0)
    assert steer_hz_at(-3.0, 4.0, 1.0) == pytest.approx(4.0) and steer_hz_at(9.0, 4.0, 1.0) == pytest.approx(1.0)


def test_the_environment_applies_the_body_and_the_buffer_keeps_the_policys_action(course):
    env = make_env(course, body_steer_hz=1.5)
    assert env.body is not None
    obs, _ = env.reset(seed=3)
    ref = Body(DT, steer_hz=1.5)
    ref.reset(env.last_action)                                               # the hand-over command of the settle phase
    rng = np.random.default_rng(2)
    for _ in range(60):
        a = rng.uniform(-1, 1, 3).astype(np.float32)
        a[1], a[2] = -0.6, -0.6                                              # no pedals: stay on the stand-in car's track for long
        obs, r, term, trunc, info = env.step(a)
        assert np.allclose(info["executed_total"], ref.step(a), atol=1e-6)   # what the car got
        assert np.allclose(info["executed_action"], a)                       # what the replay buffer stores
        assert np.allclose(env.last_action, info["executed_total"])          # what the next observation shows as the last action
        if term or trunc:
            break


def test_without_a_body_nothing_changes_and_set_body_says_so(course):
    env = make_env(course)
    assert env.body is None
    with pytest.raises(RuntimeError):
        env.set_body(1.5)
    env = make_env(course, body_steer_hz=2.0)
    env.set_body(0.0)
    env.reset(seed=1)
    a = np.array([0.7, -0.6, -0.6], np.float32)
    _, _, _, _, info = env.step(a)
    assert np.allclose(info["executed_total"], a)


def test_the_smoothness_terms_see_the_command_after_the_body(course):
    cfg = replace(EnvConfig(), body_steer_hz=1.0, reward=replace(EnvConfig().reward, smooth_w=1.0, smooth_steer=0.0, smooth_straight=0.0, smooth_pedal=0.0, smooth_rate=1.0))
    env = DrivingEnv(course, make_backend("mock", TRACK, cfg.steer_lock_rad, cfg.dt_s), cfg)
    env.reset(seed=4)
    for _ in range(2):                                                       # the first two decisions of an episode are never charged
        env.step(np.array([0.0, -0.6, -0.6], np.float32))
    before = float(env.last_action[0])
    _, _, _, _, info = env.step(np.array([1.0, -0.6, -0.6], np.float32))
    step_after_body = abs(float(info["executed_total"][0]) - before)
    assert step_after_body < 0.15 < 1.0 - before                             # the filter turned a full-lock jump into a small step
    assert info["smooth_pen"] == pytest.approx(step_after_body, rel=1e-4)    # and the fine is charged on that step


def test_the_portable_actor_carries_the_body_and_the_runner_reproduces_the_command(course, tmp_path):
    """The AC runner's loop (actor -> body -> controls, last action fed back) gives the same command as the training environment."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    from style_rl.drive import agent as ag
    from style_rl.drive.portable import PortableActor, export_actor
    kw = dict(body_steer_hz=1.5, body_throttle_rate=(6.0, 0.0), body_brake_cap=0.9)
    venv = DummyVecEnv([lambda: make_env(course, **kw)])
    model = ag.build_model(venv, buffer_size=1000, batch_size=64)
    env = make_env(course, **kw)
    bundle = export_actor(model, tmp_path / "bundle", env_cfg=env.cfg, course=course, body=env.body)
    actor = PortableActor(bundle)
    body = actor.body()
    assert body is not None and body.steer_hz == pytest.approx(1.5) and body.brake_cap == pytest.approx(0.9)
    obs, _ = env.reset(seed=5)
    body.reset(env.last_action)
    for _ in range(80):
        a = actor.predict(obs, deterministic=True)
        cmd = body.step(a)                                                    # the runner's stage
        obs, _, term, trunc, info = env.step(a)
        assert np.allclose(info["executed_total"], cmd, atol=1e-5)
        steer_rad, throttle, brake = actor.controls(cmd)
        assert abs(steer_rad) <= actor.steer_lock_rad + 1e-9 and 0.0 <= throttle <= 1.0 and 0.0 <= brake <= 1.0
        if term or trunc:
            break
    plain = export_actor(model, tmp_path / "plain", env_cfg=make_env(course).cfg, course=course)
    assert PortableActor(plain).body() is None                               # an actor trained without a body says so


def test_the_body_callback_sets_the_cutoff_from_the_gate_level_on_training_and_test_environments(course):
    """train.BodyCallback: cut-off = steer_hz_at(gate.p, hz0, hz1) on the vector environments and on the test environments."""
    from types import SimpleNamespace
    from stable_baselines3.common.vec_env import DummyVecEnv
    from style_rl.drive.train import BodyCallback, TrainConfig
    venv = DummyVecEnv([lambda: make_env(course, body_steer_hz=4.0), lambda: make_env(course, body_steer_hz=4.0)])
    tests = [make_env(course, body_steer_hz=4.0)]
    gate = SimpleNamespace(p=0.0)
    cb = BodyCallback(TrainConfig(body_gate=True, body_hz0=4.0, body_hz1=1.0), None, tests, gate)
    cb.init_callback(SimpleNamespace(get_env=lambda: venv, logger=SimpleNamespace(record=lambda *a, **k: None), num_timesteps=0))
    cb._set()
    assert [e.body.steer_hz for e in venv.envs] == [pytest.approx(4.0)] * 2 and tests[0].body.steer_hz == pytest.approx(4.0)
    gate.p = 0.5
    cb._set()
    assert [e.body.steer_hz for e in venv.envs] == [pytest.approx(2.0)] * 2 and tests[0].body.steer_hz == pytest.approx(2.0)
    gate.p = 1.0
    cb._set()
    assert tests[0].body.steer_hz == pytest.approx(1.0)


def test_a_rising_pedal_starts_from_the_dead_zone_edge():
    b = Body(DT, throttle_rate=(1.0, 0.0), pedal_zero=-0.5)
    b.reset([0.0, -1.0, -1.0])
    o = b.step([0.0, 1.0, -1.0])
    assert o[1] == pytest.approx(-0.5 + 1.0 * DT, abs=1e-6)                  # jumps to the edge, then 1 action unit per second
    o = b.step([0.0, -1.0, -1.0])
    assert o[1] == pytest.approx(-1.0, abs=1e-6)                             # release is free
    assert Body.from_dict(b.to_dict()).pedal_zero == -0.5


# ---------------------------------------------------------------------------------------------- brake numbers as shares of the braking limit (brake_grip, 2026-12-01)
GRIP = (0.26, 0.0082)                                                        # SF70H replica: the pedal at which the tyres reach their grip limit = 0.26 + 0.0082 x speed (m/s)


@pytest.mark.parametrize("v", [17.0, 48.0, 82.0])
def test_with_a_brake_grip_the_floor_is_a_share_of_the_braking_limit_at_the_speed(v):
    k = 0.26 + 0.0082 * v
    b = Body(DT, pedal_zero=-0.5, pedal_span=1.2, brake_floor=0.7, brake_grip=GRIP)
    b.reset([0.0, -1.0, -1.0])
    o = b.step([0.0, -1.0, -0.45], speed=v)                                  # a light press
    assert o[2] == pytest.approx(-0.5 + 1.2 * 0.7 * k, abs=1e-6)             # is raised to 0.7 of the grip-limited pedal at this speed, never above what the tyres can take


@pytest.mark.parametrize("v", [17.0, 82.0])
def test_with_a_brake_grip_the_brake_rates_follow_the_speed_and_the_throttle_does_not(v):
    k = 0.26 + 0.0082 * v
    b = Body(DT, throttle_rate=(2.0, 0.0), brake_rate=(10.0, 5.0), pedal_zero=-0.5, pedal_span=1.2, brake_grip=GRIP)
    b.reset([0.0, -1.0, -1.0])
    o = b.step([0.0, 1.0, 1.0], speed=v)
    assert o[1] == pytest.approx(-0.5 + 2.0 * DT, abs=1e-6)                  # throttle: action units, as before
    assert o[2] == pytest.approx(-0.5 + 10.0 * k * DT, abs=1e-6)             # brake: the share rate times the grip-limited pedal
    b.reset([0.0, -1.0, 0.9])
    o = b.step([0.0, -1.0, -1.0], speed=v)
    assert o[2] == pytest.approx(0.9 - 5.0 * k * DT, abs=1e-6)               # the release limit too


def test_a_body_with_a_brake_grip_needs_the_speed_and_travels_with_it():
    b = Body(DT, brake_rate=(10.0, 0.0), pedal_zero=-0.5, pedal_span=1.2, brake_floor=0.5, brake_grip=GRIP)
    b.reset([0.0, -1.0, -1.0])
    with pytest.raises(ValueError):
        b.step([0.0, -1.0, 1.0])
    c = Body.from_dict(b.to_dict())
    assert c.brake_grip == GRIP
    rng = np.random.default_rng(2)
    b.reset([0, -1, -1])
    c.reset([0, -1, -1])
    for _ in range(100):
        a, v = rng.uniform(-1, 1, 3), rng.uniform(10, 95)
        assert np.allclose(b.step(a, speed=v), c.step(a, speed=v), atol=1e-7)
    with pytest.raises(ValueError):
        Body(DT, brake_grip=(0.0, 0.01))


def test_without_a_brake_grip_the_body_is_unchanged():
    b = Body(DT, brake_rate=(10.0, 5.0), pedal_zero=-0.5, pedal_span=1.2, brake_floor=0.6)
    assert b.brake_grip is None and b.grip_pedal(20.0) == 1.0 and b.to_dict()["brake_grip"] is None
    b.reset([0.0, -1.0, -1.0])
    o = b.step([0.0, -1.0, -0.45])
    assert o[2] == pytest.approx(-0.1, abs=1e-6)                             # from the dead-zone edge at 10/s towards the floor 0.6 (action 0.22): -0.5 + 0.4


def test_the_environment_passes_the_speed_to_a_body_with_a_brake_grip(course):
    env = make_env(course, body_brake_floor=0.5, body_brake_rate=(10.0, 0.0), brake_grip=GRIP)
    assert env.body is not None and env.body.brake_grip == GRIP
    env.reset(seed=1)
    env.body.reset([0.0, -1.0, -1.0])                                        # pedals released before the press
    v = float(env.state["speed"])
    env.step(np.array([0.0, -1.0, 1.0], np.float32))
    assert float(env.last_action[2]) == pytest.approx(-0.5 + 10.0 * (0.26 + 0.0082 * v) * DT, abs=1e-5)    # the brake rises at the share rate x the grip-limited pedal at the car's speed
    with pytest.raises(ValueError):
        EnvConfig(brake_grip=(0.0, 0.01))
