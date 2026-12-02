"""Tests of the human-limit terms of the reward (hand speed, pedal taps, the gate's scale) on the stand-in car (NOT OCD physics).   pytest tests/test_drive_human.py"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from style_rl.drive.backend import make_backend
from style_rl.drive.config import EnvConfig, RewardConfig
from style_rl.drive.course import Course
from style_rl.drive.env import DrivingEnv
from style_rl.drive.train import human_scale

ROOT = Path(__file__).resolve().parents[1]
TRACK, ENVELOPE = ROOT / "data/tracks/monza_geometry.csv", ROOT / "data/ocd_envelope.json"


@pytest.fixture(scope="module")
def course():
    return Course(TRACK, ENVELOPE, margin_m=EnvConfig().margin_m)


def make_env(course, **reward):
    cfg = replace(EnvConfig(), reward=replace(RewardConfig(), **reward))
    env = DrivingEnv(course, make_backend("mock", TRACK, cfg.steer_lock_rad, cfg.dt_s), cfg)
    env._k = 5                                                    # past the first two decisions, which are never charged
    env.s = 100.0                                                 # a station on the track (set by reset in a real episode)
    return env


def act(steer=0.0, throttle_pedal=0.0, brake_pedal=0.0):
    """The env action for pedal values (pedal_full_at 1.0: pedal = (a + 0.5) / 1.5)."""
    return np.array([steer, throttle_pedal * 1.5 - 0.5, brake_pedal * 1.5 - 0.5], np.float32)


ONLY_RATE = dict(smooth_w=1.0, smooth_steer=0.0, smooth_straight=0.0, smooth_pedal=0.0, smooth_rate=1.0)
ONLY_TAP = dict(smooth_w=1.0, smooth_steer=0.0, smooth_straight=0.0, smooth_pedal=0.0, smooth_tap=1.0)


def test_rate_term_is_the_steering_step(course):
    env = make_env(course, **ONLY_RATE)
    assert env.smoothness_penalty(act(0.30), act(0.10), act(0.10)) == pytest.approx(0.20)
    assert env.smoothness_penalty(act(-0.30), act(0.10), act(0.10)) == pytest.approx(0.40)
    assert env.smoothness_penalty(act(0.10), act(0.10), act(0.10)) == 0.0                        # a held wheel costs nothing, a steady ramp costs its rate
    assert make_env(course, **{**ONLY_RATE, "smooth_rate": 3.0}).smoothness_penalty(act(0.30), act(0.10), act(0.10)) == pytest.approx(0.60)


def test_tap_term_charges_a_reversal_and_not_a_ramp_or_a_hold(course):
    env = make_env(course, **ONLY_TAP)
    pen = lambda p2, p1, p0, pedal=1: env.smoothness_penalty(*(act(**{("throttle_pedal" if pedal == 1 else "brake_pedal"): v}) for v in (p2, p1, p0)))
    assert pen(0.1, 0.8, 0.0) == pytest.approx(0.7)              # up then down: the smaller of the two steps (0.8 up, 0.7 down)
    assert pen(0.8, 0.2, 0.8) == pytest.approx(0.6)              # down then up (a pump)
    assert pen(0.8, 0.4, 0.0) == 0.0                             # a ramp
    assert pen(0.8, 0.8, 0.8) == 0.0                             # a hold
    assert pen(0.8, 0.8, 0.0) == 0.0                             # ramp then hold: the pedal did not turn round
    assert pen(0.1, 0.8, 0.0, pedal=2) == pytest.approx(0.7)     # the brake counts the same
    assert pen(0.52, 0.5, 0.52) == pytest.approx(0.02)           # a flutter is cheap, a tap is dear


def test_old_terms_are_unchanged_when_the_new_weights_are_zero(course):
    env = make_env(course, smooth_w=0.4)
    ex, p1, p2 = act(0.30, 0.9, 0.0), act(0.10, 0.5, 0.0), act(0.0, 0.1, 0.4)
    sg = float(env._straight[int(env.s / env._straight_ds) % len(env._straight)])
    jerk_s = abs(0.30 - 2 * 0.10 + 0.0)
    jerk_p = abs(0.9 - 2 * 0.5 + 0.1) + abs(0.0 - 0.0 + 0.4)
    assert env.smoothness_penalty(ex, p1, p2) == pytest.approx(0.4 * (1.0 * jerk_s + 0.5 * sg * 0.30 + 0.25 * jerk_p), rel=1e-5)


def test_scale_multiplies_the_whole_penalty_and_zero_switches_it_off(course):
    env = make_env(course, **ONLY_RATE)
    full = env.smoothness_penalty(act(0.30), act(0.10), act(0.10))
    env.set_smooth_scale(0.25)
    assert env.smoothness_penalty(act(0.30), act(0.10), act(0.10)) == pytest.approx(0.25 * full)
    env.set_smooth_scale(0.0)
    assert env.smoothness_penalty(act(0.30), act(0.10), act(0.10)) == 0.0
    env.set_smooth_scale(-1.0)
    assert env.smooth_scale == 0.0


def test_first_two_decisions_are_not_charged(course):
    env = make_env(course, **ONLY_RATE)
    env._k = 1
    assert env.smoothness_penalty(act(0.30), act(0.10), act(0.10)) == 0.0


def test_steering_in_human_range_needs_both_numbers_inside():
    from style_rl.drive.train import steering_in_human_range
    lim = (37.1, 22.0)
    z = lambda hs, rv: {"numbers": {"S_mean_abs_rate": hs, "S_reversals_5deg_per_km": rv}}
    assert steering_in_human_range(z(30.0, 15.0), lim) is True
    assert steering_in_human_range(z(37.1, 22.0), lim) is True            # the edge counts as inside
    assert steering_in_human_range(z(40.0, 15.0), lim) is False
    assert steering_in_human_range(z(30.0, 41.0), lim) is False
    assert steering_in_human_range(None, lim) is None and steering_in_human_range({}, lim) is None
    assert steering_in_human_range(z(30.0, 15.0), None) is None


def test_human_scale_runs_from_scale0_to_one():
    assert human_scale(0.0, 0.25) == 0.25 and human_scale(1.0, 0.25) == 1.0
    assert human_scale(0.5, 0.25) == pytest.approx(0.625)
    assert human_scale(-0.3, 0.25) == 0.25 and human_scale(1.7, 0.25) == 1.0


def test_penalty_reaches_the_reward_of_a_step(course):
    """End to end on the stand-in car: the same drive costs more reward with the human-limit terms on, and info['smooth_pen'] carries the difference."""
    def total(**reward):
        env = make_env(course, **reward)
        env.reset(seed=3)
        r_sum, pen = 0.0, 0.0
        for k in range(40):
            _, r, term, trunc, info = env.step(np.array([0.2 * (-1) ** k, 0.3, -1.0], np.float32))        # a zig-zag on the steering
            r_sum, pen = r_sum + r, pen + info["smooth_pen"]
            if term or trunc:
                break
        return r_sum, pen
    r0, p0 = total(smooth_w=1.0, smooth_steer=0.0, smooth_straight=0.0, smooth_pedal=0.0)
    r1, p1 = total(**ONLY_RATE)
    assert p0 == 0.0 and p1 > 5.0 and r1 < r0 - 4.0
