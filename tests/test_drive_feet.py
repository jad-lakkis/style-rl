"""Tests of the driver's feet (brake floor, gated pedal limits), the style gap in the observation and the warm start into a wider network. On the stand-in car (NOT OCD physics).
   pytest tests/test_drive_feet.py"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from style_rl.drive.backend import make_backend
from style_rl.drive.body import Body, feet_at, feet_from_targets
from style_rl.drive.config import OBS_DIM, STYLE_OBS_DIM, EnvConfig, RewardConfig
from style_rl.drive.course import Course
from style_rl.drive.env import DrivingEnv

ROOT = Path(__file__).resolve().parents[1]
TRACK, ENVELOPE = ROOT / "data/tracks/monza_geometry.csv", ROOT / "data/ocd_envelope.json"
DT = 0.04


@pytest.fixture(scope="module")
def course():
    return Course(TRACK, ENVELOPE, margin_m=EnvConfig().margin_m)


def make_env(course, evaluation=False, **kw):
    reward = kw.pop("reward", {})
    cfg = replace(EnvConfig(), reward=replace(RewardConfig(), **reward), **kw)
    return DrivingEnv(course, make_backend("mock", TRACK, cfg.steer_lock_rad, cfg.dt_s), cfg, evaluation=evaluation)


def test_a_pressed_brake_is_pressed_at_least_to_the_floor_and_rises_at_the_brake_limit():
    b = Body(DT, brake_rate=(5.0, 0.0), pedal_zero=-0.5, brake_floor=0.6, pedal_span=1.2)
    floor_action = -0.5 + 1.2 * 0.6
    b.reset([0.0, -1.0, -1.0])
    out = [b.step([0.0, -1.0, -0.45])[2] for _ in range(12)]               # a light press (pedal 0.04) ...
    assert out[0] == pytest.approx(-0.5 + 5.0 * DT, abs=1e-6)               # ... starts at the dead-zone edge and rises at 5 action units per second
    assert max(out) == pytest.approx(floor_action, abs=1e-6)               # ... up to the floor, not to the light press
    assert b.step([0.0, -1.0, -1.0])[2] == pytest.approx(-1.0, abs=1e-6)    # release is free
    b.reset([0.0, -1.0, -1.0])
    assert b.step([0.0, -1.0, -0.8])[2] == pytest.approx(-0.8, abs=1e-6)    # not pressed (inside the dead zone): no floor
    hard = Body(DT, pedal_zero=-0.5, brake_floor=0.6, pedal_span=1.2)
    hard.reset([0.0, -1.0, -1.0])
    assert hard.step([0.0, -1.0, 0.6])[2] == pytest.approx(0.6, abs=1e-6)   # pressing harder than the floor is allowed


def test_set_feet_and_the_gate_levels():
    b = Body(DT, throttle_rate=(25.0, 0.0), brake_rate=(25.0, 3.0), pedal_zero=-0.5, pedal_span=1.2)
    b.set_feet(1.1, 6.0, 0.7)
    assert b.rates[1] == (1.1, 0.0) and b.rates[2] == (6.0, 3.0) and b.brake_floor == 0.7      # the release limit stays
    assert feet_at(0.0, 25.0, 1.1, 6.0, 0.7) == pytest.approx((25.0, 25.0, 0.0, 0.0))
    assert feet_at(1.0, 25.0, 1.1, 6.0, 0.7) == pytest.approx((1.1, 6.0, 0.7, 0.0))
    assert feet_at(1.0, 25.0, 1.1, 6.0, 0.7, 0.8) == pytest.approx((1.1, 6.0, 0.7, 0.8))
    assert feet_at(0.0, 25.0, 1.1, 6.0, 0.7, 0.8)[3] == pytest.approx(25.0)
    t, br, fl, _ = feet_at(0.5, 25.0, 1.1, 6.0, 0.7)
    assert t == pytest.approx((25.0 * 1.1) ** 0.5) and br == pytest.approx((25.0 * 6.0) ** 0.5) and fl == pytest.approx(0.35)
    c = Body.from_dict(b.to_dict())
    assert c.brake_floor == 0.7 and c.pedal_span == 1.2


def test_feet_from_the_attackers_numbers():
    import json
    nums = json.loads((ROOT / "targets/style12.json").read_text())["drivers"]["attacker"]
    t, br, fl, dn = feet_from_targets(nums, 1.2)
    assert t == pytest.approx(1.2 * nums["T_apply_rate"] / 0.83)
    assert br == pytest.approx(1.2 * nums["B_apply_rate"]) and fl == pytest.approx(nums["B_mean_active"]) and dn == pytest.approx(1.2 * nums["B_release_rate"])
    assert feet_from_targets(nums, 1.2, floor="B_event_peak_mean")[2] == pytest.approx(nums["B_event_peak_mean"])


def test_the_environment_builds_the_floor_with_its_pedal_mapping(course):
    env = make_env(course, body_brake_floor=0.5, pedal_full_at=0.7)
    assert env.body is not None and env.body.brake_floor == 0.5 and env.body.pedal_span == pytest.approx(1.2)
    env.reset(seed=1)
    for _ in range(3):
        _, _, _, _, info = env.step(np.array([0.0, -0.6, -0.45], np.float32))
    assert env._pedal(info["executed_total"][2]) == pytest.approx(0.5, abs=1e-5)    # a light press became the floor pressure
    env.set_feet(25.0, 25.0, 0.0)
    assert env.body.brake_floor == 0.0


def test_the_style_gap_is_observed_in_training_and_in_test_laps(course):
    zone = {"zone_target": "attacker", "zone_w": 0.0, "zone_every": 25}
    env = make_env(course, style_obs=True, reward=zone)
    assert env.observation_space.shape == (OBS_DIM + STYLE_OBS_DIM,)
    obs, _ = env.reset(seed=2)
    assert obs.shape == (OBS_DIM + STYLE_OBS_DIM,) and np.all(obs[OBS_DIM:] == 0.0)        # no evidence yet: on the target, nothing driven
    seen = []
    for k in range(200):
        a = env.demo.act(env.state, env.s, env.demo.lap_target(env.s, 0.6, env.state["speed"]))
        obs, _, term, trunc, _ = env.step(a)
        seen.append(obs[OBS_DIM:].copy())
        if term or trunc:
            break
    seen = np.array(seen)
    assert len(seen) > 100
    assert seen[-1, -1] > 0.0 and np.all(np.diff(seen[:, -1]) >= -1e-6)                    # the share of the lap driven grows
    assert np.any(np.abs(seen[-1, :-1]) > 0.0) and np.all(np.abs(seen[:, :-1]) <= 5.0)      # the gap moved off zero, clipped
    assert env._zone_pay_on is False                                                      # observed, not paid (zone_w 0)
    ev = make_env(course, evaluation=True, style_obs=True, reward=zone)
    obs, _ = ev.reset(seed=0)
    assert ev._zone_track and obs.shape == (OBS_DIM + STYLE_OBS_DIM,)
    with pytest.raises(ValueError):
        make_env(course, style_obs=True)                                                  # needs a target driver


def test_a_warm_start_into_the_wider_network_drives_and_values_exactly_as_before(course, tmp_path):
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    from style_rl.drive import agent as ag
    old = ag.build_model(DummyVecEnv([lambda: make_env(course)]), buffer_size=1000, batch_size=64, hidden=(32, 32))
    with th.no_grad():                                                                    # some non-trivial weights
        for p in old.policy.parameters():
            p.add_(0.05 * th.randn_like(p))
        old.log_ent_coef.fill_(-1.7)
    old.save(tmp_path / "old.zip")
    zone = {"zone_target": "attacker", "zone_w": 0.0}
    new = ag.build_model(DummyVecEnv([lambda: make_env(course, style_obs=True, reward=zone)]), buffer_size=1000, batch_size=64, hidden=(32, 32))
    new = ag.load_widened(tmp_path / "old.zip", new)
    rng = np.random.default_rng(0)
    for _ in range(5):
        o = rng.uniform(-2, 2, OBS_DIM).astype(np.float32)
        o_wide = np.concatenate([o, rng.uniform(-5, 5, STYLE_OBS_DIM).astype(np.float32)])           # whatever the style gap says
        assert np.allclose(old.predict(o, deterministic=True)[0], new.predict(o_wide, deterministic=True)[0], atol=1e-6)
        a = th.as_tensor(rng.uniform(-1, 1, (1, 3)), dtype=th.float32)
        with th.no_grad():
            q_old = [q.item() for q in old.critic(th.as_tensor(o[None]), a)]
            q_new = [q.item() for q in new.critic(th.as_tensor(o_wide[None]), a)]
            qt_old = [q.item() for q in old.critic_target(th.as_tensor(o[None]), a)]
            qt_new = [q.item() for q in new.critic_target(th.as_tensor(o_wide[None]), a)]
        assert np.allclose(q_old, q_new, atol=1e-5) and np.allclose(qt_old, qt_new, atol=1e-5)
    assert new.log_ent_coef.item() == pytest.approx(-1.7)


def test_the_feet_callback_follows_the_gate_on_training_and_test_environments(course):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from style_rl.drive.train import FeetCallback, TrainConfig
    kw = dict(body_throttle_rate=(25.0, 0.0), body_brake_rate=(25.0, 0.0))
    venv = DummyVecEnv([lambda: make_env(course, **kw), lambda: make_env(course, **kw)])
    tests = [make_env(course, **kw)]
    gate = SimpleNamespace(p=0.0)
    cb = FeetCallback(TrainConfig(feet_gate=True, feet_r0=25.0, feet_throttle_up1=1.1, feet_brake_up1=6.0, feet_brake_floor1=0.7, feet_brake_down1=0.8), None, tests, gate)
    cb.init_callback(SimpleNamespace(get_env=lambda: venv, logger=SimpleNamespace(record=lambda *a, **k: None), num_timesteps=0))
    cb._set()
    assert tests[0].body.rates[1][0] == pytest.approx(25.0) and tests[0].body.brake_floor == 0.0
    gate.p = 1.0
    cb._set()
    for e in [*venv.envs, tests[0]]:
        assert e.body.rates[1][0] == pytest.approx(1.1) and e.body.rates[2] == pytest.approx((6.0, 0.8)) and e.body.brake_floor == pytest.approx(0.7)


def test_with_a_release_limit_a_floored_brake_comes_back_slowly_and_cannot_be_pumped():
    b = Body(DT, brake_rate=(25.0, 0.0), pedal_zero=-0.5, brake_floor=0.7, pedal_span=1.2)
    b.set_feet(25.0, 25.0, 0.7, 0.8)                                            # release 0.8 action units per second
    b.reset([0.0, -1.0, -1.0])
    for _ in range(5):
        b.step([0.0, -1.0, -0.45])                                              # a light press: up to the floor
    top = b._out[2]
    assert top == pytest.approx(-0.5 + 1.2 * 0.7, abs=1e-6)
    out = [b.step([0.0, -1.0, -1.0])[2] for _ in range(10)]                    # let go
    assert out[0] == pytest.approx(top - 0.8 * DT, abs=1e-6) and out[-1] == pytest.approx(top - 10 * 0.8 * DT, abs=1e-6)     # it comes back at his release rate
    again = b.step([0.0, -1.0, -0.45])[2]                                       # pressing again during the release goes back up to the floor (no stab from zero)
    assert again > out[-1]
