"""The style twin: a rule-based driver whose STYLE is a handful of knobs, the same knobs for every driver. It is the base of the policy (the RL only nudges its commands, see DrivingEnv.set_residual)
and the teacher; its knobs are fitted so that its 12 style numbers match a driver's (scripts/twin_fit.py).

Knobs (TwinKnobs). Car independent, as fractions of what the car can do:
  lat_use, brake_use, accel_use   how much of the car's cornering, braking and acceleration limits the driver uses. The speed the twin aims at is the car's QSS profile recomputed with the limits
                                  scaled by these fractions (Course.profile), so a driver who brakes lighter also brakes earlier. brake_use also scales the brake PEDAL: the twin never presses harder
                                  than brake_use x the pedal at which the tyres reach their grip limit at the present speed (pedal_max(v) = brake_p0 + brake_p1 v, fitted on the replica's laps).
  speed_fraction                  a last scale on the aimed speed.
How the pedals and the wheel are worked (these set the rate numbers of the style by construction):
  brake_attack / brake_release / throttle_attack / throttle_release   pedal per second (rate limits on the pedals; lifting the throttle for the brake is immediate)
  full_throttle                   the throttle is fully pressed whenever the aimed speed is not below the speed (on straights it never modulates)
  look0, look_gain, steer_rate    pure-pursuit look-ahead (m, and per m/s) and the steering rate limit (action units per second)
  steer_wobble, wobble_tau        slow correlated steering noise (action units, seconds): the "busy hands" of a driver, which pure pursuit does not have
  kp, ki                          the speed controller
The line is not a knob here: it is the course's reference line (EnvConfig.margin_m / ref_line), part of the environment.

Measured on the replica (laps of runs z1..w5, 28 867 braking samples, speed bands 10-95 m/s): the deceleration rises linearly with the brake pedal up to the grip limit, about 2.0 g at 17 m/s (pedal 0.4),
2.5 g at 32 m/s, 3.5 g at 48 m/s, 4.4 g at 62 m/s and 5.2 g at 82 m/s (pedal 0.9), so brake_p0 0.26 + brake_p1 0.0082 v is the pedal at the limit.
"""
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .demo import DemoDriver, pedal_to_action


@dataclass(frozen=True)
class TwinKnobs:
    lat_use: float = 0.95
    brake_use: float = 0.90
    accel_use: float = 1.0
    speed_fraction: float = 1.0
    brake_attack: float = 6.0
    brake_release: float = 2.0
    throttle_attack: float = 3.0
    throttle_release: float = 5.0
    full_throttle: bool = True
    look0: float = 3.0
    look_gain: float = 0.35
    steer_rate: float = 2.0
    steer_wobble: float = 0.0
    wobble_tau: float = 0.5
    kp: float = 0.4
    ki: float = 0.2
    brake_p0: float = 0.26
    brake_p1: float = 0.0082
    brake_pmin: float = 0.15

    @staticmethod
    def load(spec):
        """TwinKnobs from a dict, a JSON text or the path of a JSON file (unknown keys are an error)."""
        if isinstance(spec, TwinKnobs):
            return spec
        if isinstance(spec, dict):
            d = spec
        else:
            text = str(spec).strip()
            d = json.loads(text) if text.startswith("{") else json.loads(Path(text).read_text())
        names = {f.name for f in fields(TwinKnobs)}
        bad = set(d) - names - {"driver", "note", "fitted_cost", "car"}          # the labels scripts/twin_fit.py writes into best_knobs.json
        if bad:
            raise ValueError(f"unknown twin knobs: {sorted(bad)}")
        return TwinKnobs(**{k: v for k, v in d.items() if k in names})

    def to_json(self, **extra):
        return json.dumps({**extra, **asdict(self)}, indent=1)


# the knobs the fit moves, with their search ranges (lower, upper); the others stay at the defaults or at the value given
FIT_RANGES = {"lat_use": (0.74, 0.82), "brake_use": (0.40, 1.00), "accel_use": (0.70, 1.00), "brake_attack": (0.5, 12.0), "brake_release": (0.3, 8.0), "throttle_attack": (0.3, 8.0),
              "throttle_release": (0.5, 12.0), "look0": (1.5, 8.0), "look_gain": (0.15, 0.7), "steer_rate": (0.3, 4.0), "steer_wobble": (0.0, 0.08)}


class StyleTwin(DemoDriver):
    """Pure pursuit on the reference line, a speed controller on the pedals, traction control, and the style knobs. Stateful (pedal and wheel positions): call reset() or sync() at the start of an episode."""

    def __init__(self, course, cfg, knobs=TwinKnobs(), seed=0):
        k = knobs
        super().__init__(course, cfg, kp=k.kp, ki=k.ki, brake_cap=1.0, look0=k.look0, look_gain=k.look_gain)
        self.k = k
        v, self.profile_lap_s = course.profile(k.lat_use, k.brake_use, k.accel_use)
        self._v = np.asarray(v, float) * k.speed_fraction
        self._seed = int(seed)
        self.reset()

    def reset(self):
        super().reset()
        self._steer = self._thr = self._brk = 0.0
        self._ou = 0.0
        self._rng = np.random.default_rng(self._seed)

    def sync(self, last_action):
        """Continue from the commands of the last decision (the settle phase of an episode is driven by the plain scripted driver)."""
        cfg = self.cfg
        self._steer = float(last_action[0])
        full = cfg.pedal_full_at

        def pedal(a):
            return min(max((float(a) + 0.5) / (full + 0.5), 0.0), 1.0) if cfg.pedal_deadzone else (float(a) + 1.0) / 2.0
        self._thr, self._brk = pedal(last_action[1]), pedal(last_action[2])
        self.integral = 0.0
        self._ou = 0.0

    def aimed_speed(self, station, v):
        """The speed the twin aims at half a second ahead (m/s)."""
        return float(self.course._interp(self._v[:, None], station + 0.5 * v)[..., 0])

    def brake_pedal_limit(self, v):
        k = self.k
        return float(min(max(k.brake_use * (k.brake_p0 + k.brake_p1 * v), k.brake_pmin), 1.0))

    def act(self, state, station, v_target=None):
        k, cfg = self.k, self.cfg
        dt = float(cfg.dt_s)
        v = float(state["speed"])
        look = self.look0 + self.look_gain * v
        tx, ty = self.course.ref_point(station + look)
        dx, dy = tx - state["x"], ty - state["y"]
        c, s = np.cos(state["yaw"]), np.sin(state["yaw"])
        alpha = np.arctan2(-s * dx + c * dy, c * dx + s * dy)
        delta = np.arctan2(2.0 * self.wb * np.sin(alpha), max(np.hypot(dx, dy), 1.0))
        steer_raw = float(np.clip(delta / cfg.steer_lock_rad, -1.0, 1.0))
        if k.steer_wobble > 0.0:
            a = float(np.exp(-dt / max(k.wobble_tau, 1e-3)))
            self._ou = a * self._ou + k.steer_wobble * float(np.sqrt(1.0 - a * a)) * float(self._rng.standard_normal())
            steer_raw = float(np.clip(steer_raw + self._ou, -1.0, 1.0))
        self._steer += float(np.clip(steer_raw - self._steer, -k.steer_rate * dt, k.steer_rate * dt))
        vt = self.aimed_speed(station, v) if v_target is None else float(v_target)
        err = vt - v
        self.integral = float(np.clip(self.integral + err * dt, -self.i_lim, self.i_lim))
        u = self.kp * err + self.ki * self.integral
        if k.full_throttle and err > -0.5:
            u = max(u, 1.0)
        thr_t, brk_t = float(np.clip(u, 0.0, 1.0)), float(np.clip(-u, 0.0, self.brake_pedal_limit(v)))
        if self.tc and thr_t > 0.0:
            slip = max(abs(state.get("slip_rl", 0.0)), abs(state.get("slip_rr", 0.0)))
            thr_t *= max(0.0, 1.0 - (slip - self.tc_start) / self.tc_span)
        thr_t = min(self.pedal_for_torque(min(thr_t, 1.0)), 1.0)     # (the factor of the traction control is above 1 at low slip; the plain driver relies on the action clip, the twin's pedal state must not)
        self._thr += float(np.clip(thr_t - self._thr, -k.throttle_release * dt, k.throttle_attack * dt))
        self._brk += float(np.clip(brk_t - self._brk, -k.brake_release * dt, k.brake_attack * dt))
        if brk_t > 0.0:
            self._thr = 0.0                                    # the foot goes from the throttle to the brake at once
        dz, full = cfg.pedal_deadzone, cfg.pedal_full_at
        return np.array([self._steer, pedal_to_action(self._thr, dz, full_at=full), pedal_to_action(self._brk, dz, full_at=full)], dtype=np.float32)
