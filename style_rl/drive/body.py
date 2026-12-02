"""The driver's body: what stands between the policy's command and the car.

A human cannot move the wheel faster than the hands allow and cannot chatter with the pedals. Instead of fining the policy for it (a price the policy pays when speed is worth more), the body makes it
impossible: the policy's command passes through this stage before the car gets it, in training (DrivingEnv) and on the road (the Assetto Corsa runner applies the SAME stage to the actor's output).

    steering   a second-order low-pass (two equal first-order stages, -3 dB at `steer_hz`), optionally a rate limit (action units per second)
    pedals     slew-rate limits up / down in action units per second (0 = no limit) and a cap on the brake action

Brake units (brake_grip, 2026-12-01): the driver's brake numbers come from the driver model, whose brake pedal is a SHARE of the car's braking limit at the current speed
(environment/synthetic_driver.py: pedal = needed deceleration / full deceleration). The car's pedal is brake pressure: the tyres reach their grip limit at about 0.40 pedal at 17 m/s and
0.93 at 82 m/s on the SF70H replica. With brake_grip = (p0, p1), the grip-limited pedal p0 + p1 x speed, the brake floor and the brake rates are shares of that limit and step() needs the
speed: a floor of 0.72 then never presses harder than the tyres can take in a slow corner. Without it: pedal units, as in every run before 2026-12-01.

Simulator independent: NumPy only, no OCD, no torch, no gym. It runs at the decision rate `dt` (0.04 s = 25 Hz in this project; pass the runner's own step if it differs: the stage is built from dt).
The observation's "last action" blocks hold what the car was given (the output of this stage), which is what the runner knows too.

    body = Body(dt=0.04, steer_hz=1.5)
    body.reset(first_command)             # at the start of an episode / lap: no transient
    command = body.step(policy_action)    # every decision; body.set_steer_hz(2.0) changes the cut-off on the fly (the training gate)
    Body.from_dict(body.to_dict())        # travels in the portable actor's manifest (portable.py)

Delay: two cascaded first-order stages delay a steady ramp by 2 x tau - one decision = 0.205 / steer_hz - 0.04 s (0.10 s at 1.5 Hz, 0.16 s at 1 Hz, 0.01 s at 4 Hz); the policy sees the effect in its
own driving.
"""
import math

import numpy as np

# two equal first-order stages with time constant tau have |H| = 1 / (1 + (w tau)^2): -3 dB where (w tau)^2 = sqrt(2) - 1, so tau = TAU_K / steer_hz
TAU_K = math.sqrt(math.sqrt(2.0) - 1.0) / (2.0 * math.pi)
MAX_HZ = 0.45                                                         # (cut-off) / (decision rate) above this is no filter at all (0.45 x 25 Hz = 11 Hz)


class Body:
    def __init__(self, dt=0.04, steer_hz=0.0, steer_rate=0.0, throttle_rate=(0.0, 0.0), brake_rate=(0.0, 0.0), brake_cap=1.0, pedal_zero=None, brake_floor=0.0, pedal_span=None, brake_grip=None):
        """pedal_zero: the action at which a pedal starts to move (the dead-zone edge, -0.5 for the environment's mapping); a rising pedal below it jumps there first, so the slew limit acts on pedal
        travel and not on the dead zone. None = no dead zone (the slew acts on the raw action).
        brake_floor: the driver's brake pressure (pedal 0..1): whenever the brake is pressed at all, it is pressed at least this hard (a driver who never brakes softly); 0 = none. The pedal still rises
        at the brake slew limit. pedal_span: action units from pedal 0 to pedal 1 (pedal_full_at + 0.5 = 1.2 in the environment); default 1.5 with a dead zone, 2.0 without.
        brake_grip: (p0, p1), the car's grip-limited brake pedal p0 + p1 x speed (m/s): the brake floor and the brake rates become shares of the braking limit and are multiplied by the
        grip-limited pedal at the speed given to step(); None = pedal units."""
        if not dt > 0.0:
            raise ValueError("dt must be positive")
        if brake_grip is not None and (len(brake_grip) != 2 or not float(brake_grip[0]) > 0.0):
            raise ValueError("brake_grip is (p0, p1) with p0 > 0")
        self.brake_grip = None if brake_grip is None else (float(brake_grip[0]), float(brake_grip[1]))
        self.dt = float(dt)
        self.steer_rate = float(steer_rate)
        self.rates = {1: tuple(float(x) for x in throttle_rate), 2: tuple(float(x) for x in brake_rate)}
        self.brake_cap = float(brake_cap)
        self.pedal_zero = None if pedal_zero is None else float(pedal_zero)
        self.pedal_span = float(pedal_span) if pedal_span is not None else (1.5 if self.pedal_zero is not None else 2.0)
        self.brake_floor = 0.0
        self.set_brake_floor(brake_floor)
        if not -1.0 <= self.brake_cap <= 1.0:
            raise ValueError("brake_cap must be an action in [-1, 1]")
        self.steer_hz = 0.0
        self.set_steer_hz(steer_hz)
        self._y1 = self._y2 = 0.0
        self._out = np.array([0.0, -1.0, -1.0])

    # --- settings ------------------------------------------------------------------------------------------
    def set_steer_hz(self, hz):
        """Cut-off of the steering filter in Hz; 0 (or a cut-off above 0.45 x the decision rate) = no filter."""
        hz = float(hz)
        if hz < 0.0 or not math.isfinite(hz):
            raise ValueError("steer_hz must be >= 0")
        self.steer_hz = 0.0 if hz > MAX_HZ / self.dt else hz
        self._alpha = 1.0 - math.exp(-self.dt * self.steer_hz / TAU_K) if self.steer_hz > 0.0 else 1.0

    def set_brake_floor(self, floor):
        floor = float(floor)
        if not 0.0 <= floor <= 1.0:
            raise ValueError("brake_floor is a pedal value in [0, 1]")
        self.brake_floor = floor
        self._edge = self.pedal_zero if self.pedal_zero is not None else -1.0

    def grip_pedal(self, speed):
        """The brake pedal at which the tyres reach their grip limit at this speed (m/s); 1.0 without a brake_grip (pedal units)."""
        return 1.0 if self.brake_grip is None else float(grip_pedal(self.brake_grip, speed))

    def set_feet(self, throttle_up, brake_up, brake_floor, brake_down=None):
        """The driver's feet (the gate tightens them, train.FeetCallback): throttle and brake rise limits in action units per second (0 = none), the brake floor, and optionally the brake release
        limit (None = the release stays as it is). With a floor the release limit matters: without it a pressed brake can only drop from the floor to zero at once (the agent then pumps the brake)."""
        self.rates[1] = (float(throttle_up), self.rates[1][1])
        self.rates[2] = (float(brake_up), self.rates[2][1] if brake_down is None else float(brake_down))
        self.set_brake_floor(brake_floor)

    @property
    def active(self):
        return bool(self.steer_hz > 0.0 or self.steer_rate > 0.0 or any(x > 0.0 for r in self.rates.values() for x in r) or self.brake_cap < 1.0 or self.brake_floor > 0.0)

    # --- running ----------------------------------------------------------------------------------------------
    def reset(self, command):
        """Start from the command the car already has (the last decision before the hand-over): the filters are at rest on it, so there is no transient."""
        c = np.asarray(command, float).reshape(3)
        self._y1 = self._y2 = float(c[0])
        self._out = c.copy()

    def step(self, action, speed=None):
        """The command the car gets for the policy's action: (steering, throttle, brake) in [-1, 1], float32. speed (m/s): needed when the body has a brake_grip (brake floor and rates are
        shares of the braking limit at this speed)."""
        a = np.asarray(action, float).reshape(3)
        k = 1.0
        if self.brake_grip is not None:
            if speed is None:
                raise ValueError("this body's brake limits are shares of the braking limit: step() needs the speed")
            k = self.grip_pedal(speed)
        out = np.empty(3)
        self._y1 += self._alpha * (a[0] - self._y1)
        self._y2 += self._alpha * (self._y1 - self._y2)
        s = self._y2
        if self.steer_rate > 0.0:
            lim = self.steer_rate * self.dt
            s = self._out[0] + min(max(s - self._out[0], -lim), lim)
        out[0] = min(max(s, -1.0), 1.0)
        for i in (1, 2):
            x = a[i]
            if i == 2:
                x = min(x, self.brake_cap)
                if self.brake_floor > 0.0 and x > self._edge:
                    x = max(x, self._edge + self.pedal_span * self.brake_floor * k)       # pressed at all = pressed at least this hard (k: the grip-limited pedal at this speed)
            up, down = self.rates[i]
            if i == 2:
                up, down = up * k, down * k
            prev = self._out[i]
            if self.pedal_zero is not None and x > self.pedal_zero and prev < self.pedal_zero:
                prev = self.pedal_zero                                  # pressing starts at the dead-zone edge
            d = x - prev
            if up > 0.0:
                d = min(d, up * self.dt)
            if down > 0.0:
                d = max(d, -down * self.dt)
            out[i] = min(max(prev + d, -1.0), 1.0)
        self._out = out.copy()
        return out.astype(np.float32)

    # --- travelling --------------------------------------------------------------------------------------------
    def to_dict(self):
        return {"dt": self.dt, "steer_hz": self.steer_hz, "steer_rate": self.steer_rate, "throttle_rate": list(self.rates[1]), "brake_rate": list(self.rates[2]), "brake_cap": self.brake_cap, "pedal_zero": self.pedal_zero, "brake_floor": self.brake_floor, "pedal_span": self.pedal_span,
                "brake_grip": None if self.brake_grip is None else list(self.brake_grip),
                "stage": "steering: two equal first-order low-pass stages, -3 dB at steer_hz, then an optional rate limit; pedals: slew limits (up, down) in action units per second, brake action cap; "
                         "with brake_grip (p0, p1) the brake floor and brake rates are multiplied by the grip-limited pedal p0 + p1 x speed (m/s, clipped to 0.05..1): call step(action, speed=...); "
                         "applied to the actor's output before the car (and before the last-action blocks of the next observation); reset() on the last command of the hand-over"}

    @classmethod
    def from_dict(cls, d):
        return cls(dt=d["dt"], steer_hz=d.get("steer_hz", 0.0), steer_rate=d.get("steer_rate", 0.0), throttle_rate=tuple(d.get("throttle_rate", (0.0, 0.0))),
                   brake_rate=tuple(d.get("brake_rate", (0.0, 0.0))), brake_cap=d.get("brake_cap", 1.0), pedal_zero=d.get("pedal_zero"),
                   brake_floor=d.get("brake_floor", 0.0), pedal_span=d.get("pedal_span"), brake_grip=d.get("brake_grip"))


def grip_pedal(brake_grip, speed):
    """The car's grip-limited brake pedal at these speeds (m/s): p0 + p1 x speed, clipped to 0.05..1 (brake_grip = (p0, p1); SF70H replica (0.26, 0.0082), measured 2026-11-26 from
    28,867 braking samples of RL test laps: about 0.40 at 17 m/s, 0.65 at 48, 0.93 at 82)."""
    p0, p1 = brake_grip
    return np.clip(p0 + p1 * np.asarray(speed, float), 0.05, 1.0)


def steer_hz_at(p, hz0, hz1):
    """Cut-off at gate level p: hz0 at p = 0 (loose) to hz1 at p = 1 (tight), equal steps in log-frequency (the filter's effect is about the ratio of the frequencies)."""
    p = min(max(float(p), 0.0), 1.0)
    return float(hz0 * (hz1 / hz0) ** p)


# The driver's feet from his style numbers (targets/style12.json). Calibration: with a throttle rise cap of c pedal/s the measured throttle attack (T_apply_rate, the mean pedal speed over the
# fast-opening moments of a smoothed trace) came out at 0.71 for c = 0.85 (run c1_att_core, 2026-11-29), i.e. about 0.83 x c.
THROTTLE_MEASURED_PER_CAP = 0.83


def feet_from_targets(numbers, pedal_span, floor="B_mean_active"):
    """(throttle rise limit, brake rise limit) in action units per second, the brake floor (pedal) and the brake release limit (action units per second) that give a driver's throttle attack,
    brake attack, brake pressure (or, floor="B_event_peak_mean", his peak pressure) and brake release."""
    return (pedal_span * float(numbers["T_apply_rate"]) / THROTTLE_MEASURED_PER_CAP, pedal_span * float(numbers["B_apply_rate"]), float(numbers[floor]),
            pedal_span * float(numbers["B_release_rate"]))


def feet_at(p, r0, throttle_up1, brake_up1, floor1, brake_down1=0.0):
    """The feet at gate level p: the rate limits go from r0 (about free: 25 action units/s = a full pedal in 2 decisions) to the driver's in equal steps of log-rate, the floor from 0 to his pressure.
    Returns (throttle rise, brake rise, brake floor, brake release); brake release 0 (no limit) when brake_down1 <= 0."""
    p = min(max(float(p), 0.0), 1.0)
    down = float(r0 * (brake_down1 / r0) ** p) if brake_down1 > 0.0 else 0.0
    return float(r0 * (throttle_up1 / r0) ** p), float(r0 * (brake_up1 / r0) ** p), float(p * floor1), down
