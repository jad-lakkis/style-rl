"""Training pipeline of the RL-only driver (style_rl.drive).

    scripted teacher -> demonstrations -> behaviour cloning (the network copies the teacher) -> gate (the copy must finish a clean lap)
    -> critic warm-up on the demonstrations with the actor frozen -> online SAC with the actor still frozen for `online_warmup_steps` -> the actor is released
    -> a collapse guard probes the policy every `guard_interval` steps for `guard_window` steps and rolls back to the last good state if driving collapses.

After the release only the network drives. Steps are transitions summed over the parallel environments. Run folder `out/`:
  config.json, status.json, events.jsonl, evals.jsonl, progress.csv (SB3 logger), bc/report.json, checkpoints/{last,best,step_N}.zip, replay_buffer.pkl, laps/eval_step_N.npz
Resume with `resume=True`: the last checkpoint and replay buffer are loaded and the staged start is skipped.
"""
import json
import os
import signal
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure

from . import agent as ag
from .bc import train_bc
from .body import feet_at, steer_hz_at
from .config import EnvConfig
from .demos import DemoConfig, ensure_demos, prefill_replay_buffer
from .evaluate import flying_lap, make_probe_starts, probe, reliability, smoothness, zone_report
from .vec import DEFAULT_START_METHOD, build_vec_env, make_env
from .zone import GateRollback, ZoneGate, eps_schedule


@dataclass
class TrainConfig:
    out: str = "runs/drive/run"
    track_csv: str = "data/tracks/monza_geometry.csv"
    tracks: tuple = ()                       # several track files: environment i drives track i % n, one policy learns them all; empty = track_csv only
    envelope_json: str = "data/ocd_envelope.json"
    backend: str = "ocd"
    seed: int = 0
    n_envs: int = 4
    gradient_steps: int = 2                  # per vector step: n_envs 4, gradient_steps 2 = updates per environment step 0.5
    torch_threads: int = 1
    device: str = "cpu"
    total_steps: int = 2_000_000
    max_hours: float = None
    hidden: tuple = (256, 256, 256)
    lr: float = 3e-4
    batch_size: int = 512
    buffer_size: int = 1_000_000
    n_steps: int = 3
    ent_init: float = 0.1
    demo: DemoConfig = field(default_factory=DemoConfig)
    bc_epochs: int = 30
    gate_required: bool = True
    offline_blocks: int = 20
    offline_steps_per_block: int = 1000
    online_warmup_steps: int = 20_000
    guard_n_starts: int = 8
    guard_probe_s: float = 30.0
    guard_interval: int = 10_000
    guard_window: int = 200_000
    guard_threshold: float = 0.5
    guard_rollback_lr: float = 1e-4
    guard_max_rollbacks: int = 1
    init_mode: str = "bc"                    # "bc": copy the scripted driver first (staged start) | "bias": no demonstrations, the network starts from its output bias, nothing frozen
    blend_steps: int = 0                     # > 0: the scripted driver assists the executed action with weight w(t) = blend_w0 * (1 - t / blend_steps): pure pursuit at the start, the agent alone at blend_steps
    blend_w0: float = 0.9
    blend_fraction: float = 0.85             # the assisting driver aims at this fraction of the QSS ceiling
    blend_update: int = 1000
    eval_interval: int = 50_000
    eval_stochastic_laps: int = 5
    eval_seed: int = 0
    reliability_starts: int = 0              # > 0: after a clean deterministic flying lap, this many more from other start stations; a checkpoint that finishes them all is "gated", best_gated.zip = the fastest gated one
    focus_prob: float = 0.0                  # > 0: this share of the training episodes starts 150-600 m before the places where training episodes ended in a failure (FocusCallback)
    focus_bin_m: float = 25.0
    focus_decay: float = 0.97                # forgetting of the failure counts, per focus_interval steps
    focus_interval: int = 2000
    focus_min_failures: float = 4.0          # no focus until this many (decayed) failures are on record
    checkpoint_interval: int = 100_000
    zone_start_eps: float = 0.0              # > env.reward.zone_eps: the training radius of the style zone starts here when the actor is released and falls linearly to zone_eps over zone_anneal_steps
    zone_anneal_steps: int = 300_000         # (an unreachable fixed radius from the start saturates the multiplier in the earlier whole-lap style runs; the radius follows the agent instead)
    zone_update: int = 1000
    zone_gate: bool = False                  # lap first, constraints after (zone.ZoneGate): the zone's radius and weight follow a constraint level p that rises only while the tests are competent (clean, reliable,
    zone_gate_up: float = 0.2                # lap 2 / limit lap <= zone_gate_score), p += up per competent test, p -= down when the laps are lost; radius = zone_start_eps -> zone_eps with p, weight = p x zone_w
    zone_gate_down: float = 0.1
    zone_gate_score: float = 1.06            # a decent time: lap 2 within 6 % of the limit lap (90.0 s on the replica at Monza)
    zone_gate_rollback: bool = False         # the ratchet (zone.GateRollback): keep the policy of the last competent test; after zone_gate_rollback_after tests in a row without a clean noise-free lap
    zone_gate_rollback_after: int = 2        # restore it, put the level back to where it was competent and multiply the actor learning rate by zone_gate_rollback_lr (at most zone_gate_rollback_max times)
    zone_gate_rollback_lr: float = 0.5
    zone_gate_rollback_max: int = 6
    init_from: str = ""                      # warm start: a trained agent (policy, critics, entropy coefficient) of an earlier run, e.g. its best_gated.zip; no demonstrations, no behaviour cloning, no blend.
    init_actor_lr: float = 1e-4              # The critics first learn the (new) reward from the agent's own driving while the actor is frozen (online_warmup_steps), then the actor is released with this
    init_learning_starts: int = 2000         # learning rate (lower than the 3e-4 of a fresh start: the agent is already good) and no update before this many steps are in the (empty) replay buffer
    init_keep_alpha: bool = False            # warm start: after the release the entropy coefficient stays at the loaded agent's value (the first warm starts raised it from 0.08 to 0.14 within 30k steps)
    twin_rho0: tuple = (0.05, 0.10, 0.10)    # style twin (EnvConfig.twin): the policy's authority over the twin's commands (steering, throttle, brake, action units): rho0 at the start, rho1 at gate level 1
    twin_rho1: tuple = (0.25, 0.60, 0.60)    # (the gate widens it while the laps stay reliable; without a gate it ramps linearly over twin_ramp_steps)
    twin_ramp_steps: int = 300_000
    twin_init_log_std: float = -2.0          # sigma of the residual policy at the start (action units; the executed noise is rho times this)
    human_gate: bool = False                 # the human-limit penalties (the whole smoothness reward, RewardConfig.smooth_*) tighten with the gate's level p: scale = human_scale0 + p (1 - human_scale0).
    human_scale0: float = 0.25               # p rises only while the tests are competent (zone_gate_* settings; this flag also creates the gate when no style zone is set), so the lap stays first
    human_limits: tuple = (37.1, 22.0)       # the human range of the two steering numbers (max over 4 real drivers x 3 tracks: hand speed deg/s, reversals per km); best_human.zip = the fastest gated lap inside it
    body_gate: bool = False                  # the driver's hands (body.py): the steering low-pass cut-off goes from body_hz0 (loose) at gate level 0 to body_hz1 (tight) at level 1, in equal steps of log-frequency; the level rises
    body_hz0: float = 4.0                    # only while the tests are competent (zone_gate_* settings; the flag creates the gate when there is no style zone), so the lap stays first.
    body_hz1: float = 1.0                    # The test laps run through the same filter, so a test lap is what the training policy drives (env.body_steer_hz must be > 0: drive_train.py sets it to body_hz0)
    feet_gate: bool = False                  # the driver's feet (body.py): pedal rise limits from feet_r0 (about free) to the driver's (feet_throttle_up1, feet_brake_up1, action units/s) in equal log steps and the
    feet_r0: float = 25.0                    # brake floor from 0 to feet_brake_floor1 (pedal), with the gate level p; p rises only while the tests are competent (zone_gate_* settings; the flag creates the gate).
    feet_throttle_up1: float = 0.0           # Test laps use the same feet. drive_train.py --feet DRIVER fills the three limits from that driver's numbers (body.feet_from_targets)
    feet_brake_up1: float = 0.0
    feet_brake_floor1: float = 0.0
    feet_brake_down1: float = 0.0            # > 0: the driver's brake release limit at gate level 1 (action units/s); 0 = the release stays free (runs f1-f3)
    feet_pmax: float = 1.0                   # the feet follow min(gate level, feet_pmax): the pedal limits stop tightening at this share of the way to the driver's own numbers (the style zone is a region, not a point:
                                             # at 0.75 the agent drove 85.56 s inside the zone, at full limits 87.28 s), while the zone radius and the style weight keep following the gate level to the full style
    feet_throttle_p: float = None            # optional own level for the throttle rise limit (None = the same level as the brakes)
    feet_brake_down_p: float = None          # optional own level for the brake release limit (None = the same level as the brakes)
    zone_gate_p0: float = 0.0                # the gate's level at the start of a new run (a warm start from an agent that already drives with tighter feet need not loosen them first)
    demo_dir: str = "data/demos"
    env: EnvConfig = field(default_factory=EnvConfig)


# ------------------------------------------------------------------ small helpers
def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def save_atomic(model, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.zip")
    model.save(str(tmp))
    os.replace(tmp, path)


def save_buffer_atomic(model, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    model.save_replay_buffer(str(tmp))
    os.replace(tmp, path)


class Run:
    def __init__(self, out):
        self.out = Path(out)
        self.t0 = time.time()

    def hours(self):
        return (time.time() - self.t0) / 3600.0

    def event(self, name, **kw):
        rec = {"event": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "hours": round(self.hours(), 4), **kw}
        append_jsonl(self.out / "events.jsonl", rec)
        print(f"[{time.strftime('%H:%M:%S')}] {name} " + " ".join(f"{k}={v}" for k, v in kw.items() if not isinstance(v, (list, dict))), flush=True)

    def status(self, **kw):
        p = self.out / "status.json"
        cur = json.loads(p.read_text()) if p.exists() else {}
        cur.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        p.write_text(json.dumps(cur, indent=1, default=float))


# ------------------------------------------------------------------ callbacks
class PhaseCallback(BaseCallback):
    """Releases the actor (and, unless `keep_alpha`, the entropy coefficient) at `unfreeze_step`."""

    def __init__(self, unfreeze_step, run, keep_alpha=False):
        super().__init__()
        self.unfreeze_step, self.run, self.keep_alpha = unfreeze_step, run, bool(keep_alpha)

    def _on_step(self):
        if self.model.freeze_actor and self.model.num_timesteps >= self.unfreeze_step:
            self.model.set_frozen(False, self.keep_alpha)                # keep_alpha: the entropy coefficient stays at the loaded agent's value (it rises after every release otherwise)
            self.run.event("unfreeze", step=self.model.num_timesteps, keep_alpha=self.keep_alpha)
        return True


class CollapseGuard(BaseCallback):
    """From the release to release + window, every `interval` steps: probe progress >= threshold x baseline keeps a snapshot of the model; below, the last snapshot is restored with a lower
    actor learning rate (a rollback). After `max_rollbacks` rollbacks the next collapse stops the run."""

    def __init__(self, probe_fn, baseline, cfg, run):
        super().__init__()
        self.probe_fn, self.baseline, self.cfg, self.run = probe_fn, float(baseline), cfg, run
        self.snapshot = self.start = self.next_probe = None
        self.rollbacks = 0
        self.collapsed = False

    def _arm(self, n):
        self.start, self.snapshot = n, ag.snapshot_state(self.model)
        self.next_probe = n + self.cfg.guard_interval

    def _on_step(self):
        n, m = self.model.num_timesteps, self.model
        if self.snapshot is None:
            if not m.freeze_actor:
                self._arm(n)
            return True
        if n >= self.start + self.cfg.guard_window or n < self.next_probe:
            return True
        while self.next_probe <= n:
            self.next_probe += self.cfg.guard_interval
        progress = float(self.probe_fn(m))
        ok = progress >= self.cfg.guard_threshold * self.baseline
        self.logger.record("guard/probe_progress_m", progress)
        append_jsonl(self.run.out / "guard.jsonl", {"step": n, "mean_progress_m": progress, "baseline_m": self.baseline, "ok": ok})
        if ok:
            self.snapshot = ag.snapshot_state(m)
            return True
        if self.rollbacks >= self.cfg.guard_max_rollbacks:
            self.collapsed = True
            self.run.event("collapsed", step=n, progress_m=progress, baseline_m=self.baseline)
            self.run.status(state="collapsed")
            return False
        ag.restore_state(m, self.snapshot)
        m.actor_lr = self.cfg.guard_rollback_lr
        self.rollbacks += 1
        self.run.event("rollback", step=n, progress_m=progress, baseline_m=self.baseline, rollbacks=self.rollbacks)
        return True


def apply_rollback(model, snapshot, gate, rollback, base_lr):
    """Go back to the policy of the last competent test (ag.snapshot_state): restore its ACTOR (the critics keep learning the current reward), put the gate's level back to where it was
    competent and lower the actor learning rate. Returns the new rate."""
    ag.restore_actor(model, snapshot)
    gate.p = rollback.p_level
    model.actor_lr = rollback.next_lr(model.actor_lr if model.actor_lr is not None else base_lr)
    return model.actor_lr


class EvalCallback(BaseCallback):
    """Every `eval_interval` steps (and before the first online step): deterministic flying lap + stochastic laps; saves last.zip and the replay buffer; best.zip for the best clean
    deterministic lap 2; step_N.zip every `checkpoint_interval`."""

    def __init__(self, cfg, eval_envs, run, gate=None):
        super().__init__()
        self.cfg, self.eval_envs, self.run, self.gate = cfg, eval_envs, run, gate          # eval_envs: {track name: DrivingEnv}; gate: the style zone's ZoneGate (or None)
        st = json.loads((run.out / "status.json").read_text()) if (run.out / "status.json").exists() else {}
        self.best = float(st.get("best_score_lap2_over_qss") or float("inf"))                 # a resumed run keeps the best of its earlier sessions
        self.best_gated = float(st.get("best_gated_score_lap2_over_qss") or float("inf"))
        self.best_zone = float(st.get("best_zone_score_lap2_over_qss") or float("inf"))       # the fastest gated lap that is also inside the style zone: the valid lap
        self.best_human = float(st.get("best_human_score_lap2_over_qss") or float("inf"))     # the fastest gated lap whose steering is inside the human range (cfg.human_limits)
        self.next_eval = 0
        self.next_ckpt = cfg.checkpoint_interval
        self.rollback = GateRollback(cfg.zone_gate_rollback_after, cfg.zone_gate_rollback_lr, max_rollbacks=cfg.zone_gate_rollback_max) if (gate is not None and cfg.zone_gate_rollback) else None
        self.snapshot = None                                                                  # the policy of the last competent test (in memory only: a resumed run starts a new one)

    def _on_step(self):
        n = self.model.num_timesteps
        if n >= self.next_eval:
            self.evaluate(n)
            self.next_eval = (n // self.cfg.eval_interval + 1) * self.cfg.eval_interval
        if n >= self.next_ckpt:
            save_atomic(self.model, self.run.out / "checkpoints" / f"step_{n}.zip")
            self.next_ckpt = (n // self.cfg.checkpoint_interval + 1) * self.cfg.checkpoint_interval
        return True

    def evaluate(self, n):
        t = time.time()
        names = list(self.eval_envs)
        dets = {k: flying_lap(self.model, e, deterministic=True, seed=self.cfg.eval_seed, trace=True) for k, e in self.eval_envs.items()}
        det = dets[names[0]]                                                # the first track is the primary one (the top-level fields)
        sto = [flying_lap(self.model, self.eval_envs[names[k % len(names)]], deterministic=False, seed=self.cfg.eval_seed + k) for k in range(self.cfg.eval_stochastic_laps)]
        clean_sto = [r for r in sto if r.clean]
        score = float(np.mean([d.lap2_s / self.eval_envs[k].course.qss_lap_time_s for k, d in dets.items()])) if all(d.clean for d in dets.values()) else float("inf")   # lap 2 over the QSS ceiling, mean over tracks
        rel = None
        if self.cfg.reliability_starts > 0 and all(d.clean for d in dets.values()):          # only a checkpoint that finished its own test laps is worth the extra laps
            rel = {k: reliability(self.model, e, self.cfg.reliability_starts, seed=self.cfg.eval_seed) for k, e in self.eval_envs.items()}
        gated = rel is not None and all(r["of"] > 0 and r["clean"] == r["of"] for r in rel.values())
        rec = {"step": n, "hours": round(self.run.hours(), 4), "det_clean": det.clean, "det_end": det.termination, "det_lap1_s": det.lap_times_s[0] if det.lap_times_s else None,
               "det_lap2_s": det.lap2_s, "sto_clean": len(clean_sto), "sto_laps": len(sto), "sto_lap2_mean_s": float(np.mean([r.lap2_s for r in clean_sto])) if clean_sto else None,
               "tracks": {k: {"clean": d.clean, "lap2_s": d.lap2_s, "end": d.termination} for k, d in dets.items()}, "score": None if score == float("inf") else score,
               "alpha": self.model.alpha, "eval_wall_s": round(time.time() - t, 1)}
        body = self.eval_envs[names[0]].unwrapped.body
        if body is not None:
            rec["body"] = {"steer_hz": body.steer_hz, "steer_rate": body.steer_rate, "brake_cap": body.brake_cap, "throttle_up": body.rates[1][0], "brake_up": body.rates[2][0],
                           "brake_floor": body.brake_floor, "brake_down": body.rates[2][1], "brake_grip": body.brake_grip}           # the hands and feet these test laps were driven with (brake_grip set: brake floor and rates are shares of the braking limit)
        if det.trace:
            rec["smooth"] = smoothness(det.trace, self.eval_envs[names[0]])
            rec["zone"] = zone_report(det, self.eval_envs[names[0]])
            rec["human_steering"] = steering_in_human_range(rec["zone"], self.cfg.human_limits)       # needs the 12 numbers: a zone target, zone_w 0 = measure only
        if rel is not None:
            rec["reliability"] = {k: {"clean": r["clean"], "of": r["of"], "lap2_s": r["lap2_s"], "ends": r["ends"]} for k, r in rel.items()}
            rec["gated"] = gated
        if self.gate is not None:                                                  # the constraint level follows how well the agent finishes laps (the verdict is on this test)
            p_before = self.gate.p
            verdict = self.gate.update(rec)
            rec["zone_gate"] = {"verdict": verdict, "p": self.gate.p, "eps": self.gate.eps(), "weight_scale": self.gate.scale()}
        append_jsonl(self.run.out / "evals.jsonl", rec)
        (self.run.out / "laps").mkdir(exist_ok=True)
        for k, d in dets.items():
            tag = f"eval_step_{n}.npz" if len(dets) == 1 else f"eval_step_{n}_{k}.npz"
            np.savez_compressed(self.run.out / "laps" / tag, **d.trace, lap_times_s=np.asarray(d.lap_times_s), clean=d.clean)
        save_atomic(self.model, self.run.out / "checkpoints" / "last.zip")
        save_buffer_atomic(self.model, self.run.out / "replay_buffer.pkl")
        new = ""
        if score < self.best:
            self.best = score
            save_atomic(self.model, self.run.out / "checkpoints" / "best.zip")
            new = " NEW BEST"
        if gated and score < self.best_gated:
            self.best_gated = score
            save_atomic(self.model, self.run.out / "checkpoints" / "best_gated.zip")
            new += " NEW BEST GATED"
        zn = rec.get("zone")
        if gated and zn is not None and zn.get("inside_paper", zn["inside"]) and score < self.best_zone:
            self.best_zone = score
            save_atomic(self.model, self.run.out / "checkpoints" / "best_zone.zip")
            new += " NEW BEST VALID (inside the style zone)"
        human = rec.get("human_steering")
        if gated and human and score < self.best_human:
            self.best_human = score
            save_atomic(self.model, self.run.out / "checkpoints" / "best_human.zip")
            new += " NEW BEST HUMAN (steering inside the human range)"
        self.run.status(state="running", step=n, best_score_lap2_over_qss=None if self.best == float("inf") else self.best,
                        best_gated_score_lap2_over_qss=None if self.best_gated == float("inf") else self.best_gated,
                        best_zone_score_lap2_over_qss=None if self.best_zone == float("inf") else self.best_zone,
                        best_human_score_lap2_over_qss=None if self.best_human == float("inf") else self.best_human, **({"zone_gate_p": self.gate.p} if self.gate is not None else {}))
        per = ", ".join(f"{k} {d.lap2_s if d.clean else d.termination}" for k, d in dets.items())
        relx = "" if rel is None else ", other starts clean " + ", ".join(f"{r['clean']}/{r['of']}" for r in rel.values())
        zx = "" if zn is None else f", zone D {zn['D_zone']:.2f} E {zn['E']:.2f} angle ratio {zn['angle_ratio']:.2f}" + (f" nearest {zn.get('nearest', '?')}") + (" INSIDE" if zn.get("inside_paper", zn["inside"]) else "")
        zg = rec.get("zone_gate")
        zx += "" if zg is None else f", zone gate {zg['verdict']} p {zg['p']:.2f} (radius {zg['eps']:.2f})"
        zx += "" if body is None or body.steer_hz <= 0.0 else f", hands {body.steer_hz:.2f} Hz"
        zx += "" if body is None or body.brake_floor <= 0.0 and body.rates[1][0] <= 0.0 else f", feet: throttle up {body.rates[1][0]:.2f}/s, brake up {body.rates[2][0]:.2f}/s, brake floor {body.brake_floor:.2f}"
        print(f"  EVAL step {n}: det lap2 [{per}], stochastic clean {len(clean_sto)}/{len(sto)}{relx}{zx}, {rec['eval_wall_s']:.0f} s{new}", flush=True)
        if self.rollback is not None and det.clean and not self.rollback.has_snapshot and self.cfg.init_from and n <= 4:
            self.snapshot = ag.snapshot_state(self.model)                         # a warm start: the loaded agent's clean first lap is the first save point, even if not yet reliable
            self.rollback.has_snapshot, self.rollback.p_level, self.rollback.step = True, float(p_before), int(n)
            self.run.event("gate_snapshot_start", step=n, p=float(p_before))
        if self.rollback is not None:                                              # after everything of this test is saved: keep the competent policy or go back to it
            act = self.rollback.observe(verdict, det.clean, p_before, n)
            if act == "snapshot":
                self.snapshot = ag.snapshot_state(self.model)
            elif act == "restore":
                lr = apply_rollback(self.model, self.snapshot, self.gate, self.rollback, self.cfg.lr)
                self.run.event("gate_rollback", step=n, to_step=self.rollback.step, p=self.gate.p, actor_lr=lr, rollbacks=self.rollback.rollbacks)
                self.run.status(gate_rollbacks=self.rollback.rollbacks, zone_gate_p=self.gate.p)


class FocusCallback(BaseCallback):
    """Failure-focused training starts: counts where training episodes ended in a failure (off the track, wrong way) per bin of `focus_bin_m` around the lap, with exponential forgetting, and every
    `focus_interval` steps tells the environments to start `focus_prob` of their episodes 150-600 m before those places (DrivingEnv.set_focus)."""

    def __init__(self, cfg, length_m, run):
        super().__init__()
        self.cfg, self.run, self.length = cfg, run, float(length_m)
        self.n_bins = max(int(round(self.length / cfg.focus_bin_m)), 1)
        self.counts = np.zeros(self.n_bins)
        self.next, self.active = 0, False

    def weights(self):
        """Smoothed failure density over +-2 bins around the lap, with a small floor; None while fewer than focus_min_failures are on record."""
        total = float(self.counts.sum())
        if total < self.cfg.focus_min_failures:
            return None
        padded = np.concatenate([self.counts[-2:], self.counts, self.counts[:2]])
        return np.convolve(padded, np.ones(5) / 5.0, mode="valid") + 0.02 * total / self.n_bins

    def _on_step(self):
        for info in self.locals.get("infos", ()):
            if info.get("termination") in ("off_track", "wrong_way") and "station_m" in info:
                self.counts[int(float(info["station_m"]) / self.length * self.n_bins) % self.n_bins] += 1.0
        n = self.model.num_timesteps
        if n >= self.next:
            self.next = n + self.cfg.focus_interval
            self.counts *= self.cfg.focus_decay
            w = self.weights()
            if w is not None:
                self.training_env.env_method("set_focus", w, self.cfg.focus_prob)
                top = int(np.argmax(self.counts))                      # the log line names the bin with the most failures (the weights themselves are smoothed over +-2 bins)
                self.logger.record("focus/failures_on_record", float(self.counts.sum()))
                self.logger.record("focus/top_station_m", (top + 0.5) * self.length / self.n_bins)
                if not self.active:
                    self.active = True
                    self.run.event("focus_on", step=n, top_station_m=round((top + 0.5) * self.length / self.n_bins), failures=round(float(self.counts.sum()), 1))
        return True


class BlendCallback(BaseCallback):
    """Anneals the scripted driver's weight in the executed action from blend_w0 to 0 over blend_steps steps (all environments)."""

    def __init__(self, cfg, run):
        super().__init__()
        self.cfg, self.run, self.next, self.last_w = cfg, run, 0, None

    def weight(self, n):
        return max(0.0, self.cfg.blend_w0 * (1.0 - n / self.cfg.blend_steps))

    def _set(self, n):
        w = self.weight(n)
        self.training_env.env_method("set_blend", w, self.cfg.blend_fraction)
        self.logger.record("blend/teacher_weight", w)
        if self.last_w is None or (w == 0.0 and self.last_w > 0.0):
            self.run.event("blend", step=n, teacher_weight=round(w, 4))
        self.last_w = w

    def _on_training_start(self):
        self._set(self.model.num_timesteps)

    def _on_step(self):
        n = self.model.num_timesteps
        if n >= self.next:
            self._set(n)
            self.next = n + self.cfg.blend_update
        return True


class ZoneCallback(BaseCallback):
    """Style zone: sets the radius of the zone in the training reward (zone.eps_schedule: zone_start_eps from the release of the actor, falling linearly to the target radius over zone_anneal_steps)
    and logs how far outside the zone the training episodes end (mean excess and mean payment of the last 100 episodes)."""

    def __init__(self, cfg, run, gate=None):
        super().__init__()
        self.cfg, self.run, self.gate, self.next, self.E, self.pay = cfg, run, gate, 0, [], []

    def eps(self, n):
        return eps_schedule(n, self.cfg.zone_start_eps, self.cfg.env.reward.zone_eps, self.cfg.online_warmup_steps, self.cfg.zone_anneal_steps)

    def _set(self, n):
        if self.gate is not None:                                      # the constraint level of the gate (it changes at the tests)
            e, s = self.gate.eps(), self.gate.scale()
            self.training_env.env_method("set_zone", e, s)
            self.logger.record("zone/gate_p", self.gate.p)
        else:
            e = self.eps(n)
            self.training_env.env_method("set_zone", e)
        self.logger.record("zone/eps", e)

    def _on_training_start(self):
        self._set(self.model.num_timesteps)

    def _on_step(self):
        for info in self.locals.get("infos", ()):
            if "episode" in info and "zone_E" in info:
                self.E.append(float(info["zone_E"]))
                self.pay.append(float(info.get("zone_pay_episode", 0.0)))
        n = self.model.num_timesteps
        if n >= self.next:
            self.next = n + self.cfg.zone_update
            self._set(n)
            if self.E:
                self.logger.record("zone/E_end_mean100", float(np.mean(self.E[-100:])))
                self.logger.record("zone/pay_episode_mean100", float(np.mean(self.pay[-100:])))
                self.E, self.pay = self.E[-200:], self.pay[-200:]
        return True


class ResidualCallback(BaseCallback):
    """Style twin + residual: sets the policy's authority over the twin, rho = rho0 + p x (rho1 - rho0) per channel, where p is the gate's level (it rises while the tests are clean, reliable and in time,
    zone.ZoneGate) or, without a gate, the share of twin_ramp_steps done. The test environments get the same authority, so the test laps are the laps the training policy drives."""

    def __init__(self, cfg, run, test_envs, gate=None):
        super().__init__()
        self.cfg, self.run, self.test_envs, self.gate, self.next = cfg, run, list(test_envs), gate, 0

    def rho(self, n):
        p = self.gate.p if self.gate is not None else min(max(n / max(self.cfg.twin_ramp_steps, 1), 0.0), 1.0)
        r0, r1 = np.asarray(self.cfg.twin_rho0, float), np.asarray(self.cfg.twin_rho1, float)
        return p, r0 + p * (r1 - r0)

    def _set(self, n):
        p, rho = self.rho(n)
        self.training_env.env_method("set_residual", rho)
        for e in self.test_envs:
            e.unwrapped.set_residual(rho)
        for name, v in zip(("steer", "throttle", "brake"), rho):
            self.logger.record(f"residual/rho_{name}", float(v))
        self.logger.record("residual/level", float(p))

    def _on_training_start(self):
        self._set(self.model.num_timesteps)

    def _on_step(self):
        n = self.model.num_timesteps
        if n >= self.next:
            self.next = n + self.cfg.zone_update
            self._set(n)
        return True


def steering_in_human_range(zone, limits):
    """True / False: the two steering numbers of a test lap (evaluate.zone_report's 'numbers': hand speed in deg/s, reversals per km) are inside the human range (limits = max hand speed, max reversals);
    None when they were not measured (no clean lap, or no zone target) or there are no limits."""
    nums = (zone or {}).get("numbers")
    if not limits or not nums:
        return None
    return bool(nums["S_mean_abs_rate"] <= limits[0] and nums["S_reversals_5deg_per_km"] <= limits[1])


def human_scale(p, scale0):
    """Strength of the human-limit penalties at gate level p: scale0 at p = 0 (the laps come first) up to 1 at p = 1."""
    return float(scale0 + min(max(p, 0.0), 1.0) * (1.0 - scale0))


class HumanLimitCallback(BaseCallback):
    """Human limits, tightened by the gate: the whole smoothness reward (hand speed, jerk, taps; RewardConfig.smooth_*) is multiplied by human_scale(p, human_scale0), where p is the gate's level
    (it rises while the tests are clean, reliable and in time, zone.ZoneGate): fast first, then tighten, as long as the laps stay."""

    def __init__(self, cfg, run, gate):
        super().__init__()
        self.cfg, self.run, self.gate, self.next = cfg, run, gate, 0

    def _set(self):
        s = human_scale(self.gate.p, self.cfg.human_scale0)
        self.training_env.env_method("set_smooth_scale", s)
        self.logger.record("human/scale", s)
        self.logger.record("human/level", float(self.gate.p))

    def _on_training_start(self):
        self._set()

    def _on_step(self):
        n = self.model.num_timesteps
        if n >= self.next:
            self.next = n + self.cfg.zone_update
            self._set()
        return True


class BodyCallback(BaseCallback):
    """The driver's hands, tightened by the gate: the steering low-pass cut-off is steer_hz_at(p, body_hz0, body_hz1) with p the gate's level (it rises while the tests are clean, reliable and in time,
    zone.ZoneGate and falls when the laps are lost). The test environments get the same cut-off, so the test laps are the laps the training policy drives. Fast first, then human, as long as the laps stay."""

    def __init__(self, cfg, run, test_envs, gate):
        super().__init__()
        self.cfg, self.run, self.test_envs, self.gate, self.next = cfg, run, list(test_envs), gate, 0

    def _set(self):
        hz = steer_hz_at(self.gate.p, self.cfg.body_hz0, self.cfg.body_hz1)
        self.training_env.env_method("set_body", hz)
        for e in self.test_envs:
            e.unwrapped.set_body(hz)
        self.logger.record("body/steer_hz", float(hz))
        self.logger.record("body/level", float(self.gate.p))

    def _on_training_start(self):
        self._set()

    def _on_step(self):
        n = self.model.num_timesteps
        if n >= self.next:
            self.next = n + self.cfg.zone_update
            self._set()
        return True


class FeetCallback(BaseCallback):
    """The driver's feet, tightened by the gate: pedal rise limits and brake floor = body.feet_at(p, ...) with p the gate's level (it rises while the tests are clean, reliable and in time and falls
    when the laps are lost). The test environments get the same feet, so a test lap is what the training policy drives."""

    def __init__(self, cfg, run, test_envs, gate):
        super().__init__()
        self.cfg, self.run, self.test_envs, self.gate, self.next = cfg, run, list(test_envs), gate, 0

    def feet(self):
        c = self.cfg
        out = feet_at(min(self.gate.p, c.feet_pmax), c.feet_r0, c.feet_throttle_up1, c.feet_brake_up1, c.feet_brake_floor1, c.feet_brake_down1)
        if c.feet_throttle_p is not None:      # the throttle at its own level, the brakes as above
            out = (feet_at(c.feet_throttle_p, c.feet_r0, c.feet_throttle_up1, c.feet_brake_up1, c.feet_brake_floor1, c.feet_brake_down1)[0],) + tuple(out[1:])
        if c.feet_brake_down_p is not None:    # the brake release at its own level
            out = tuple(out[:3]) + (feet_at(c.feet_brake_down_p, c.feet_r0, c.feet_throttle_up1, c.feet_brake_up1, c.feet_brake_floor1, c.feet_brake_down1)[3],)
        return out

    def _set(self):
        f = self.feet()
        self.training_env.env_method("set_feet", *f)
        for e in self.test_envs:
            e.unwrapped.set_feet(*f)
        for k, v in zip(("throttle_up", "brake_up", "brake_floor", "brake_down"), f):
            self.logger.record(f"feet/{k}", v)
        self.logger.record("feet/level", float(self.gate.p))

    def _on_training_start(self):
        self._set()

    def _on_step(self):
        n = self.model.num_timesteps
        if n >= self.next:
            self.next = n + self.cfg.zone_update
            self._set()
        return True


class WallClock(BaseCallback):
    """Ends the training cleanly (the run saves everything and exits with code 0) after `hours`, or as soon as the file out/STOP exists."""

    def __init__(self, hours, run):
        super().__init__()
        self.hours, self.run, self.k = hours, run, 0

    def _on_step(self):
        self.k += 1
        if self.hours is not None and self.run.hours() >= self.hours:
            self.run.event("wall_clock_limit", hours=self.hours)
            return False
        if self.k % 50 == 0 and (self.run.out / "STOP").exists():
            self.run.event("stop_file")
            return False
        return True


# ------------------------------------------------------------------ the pipeline
def run(cfg, resume=False, log=print):
    out = Path(cfg.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    th.set_num_threads(cfg.torch_threads)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1, default=str))
    r = Run(out)
    (out / "STOP").unlink(missing_ok=True)                       # a stop file of an earlier session must not stop this one
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))     # a terminate signal ends the run through the `finally` below, which saves the model and the buffer
    tracks = list(cfg.tracks) or [cfg.track_csv]
    env_args = (tracks, cfg.envelope_json, cfg.backend, cfg.env)
    vec = build_vec_env(cfg.n_envs, tracks, cfg.envelope_json, cfg.backend, cfg.env, subprocess=cfg.n_envs > 1)
    eval_envs = {}
    for t in tracks:
        e = make_env(0, t, cfg.envelope_json, cfg.backend, cfg.env)
        eval_envs[e.course.name] = e
    probe_env = make_env(0, tracks[0], cfg.envelope_json, cfg.backend, replace(cfg.env, max_episode_s=cfg.guard_probe_s))
    model = ag.build_model(vec, hidden=cfg.hidden, lr=cfg.lr, batch_size=cfg.batch_size, buffer_size=cfg.buffer_size, gamma=cfg.env.reward.gamma, n_steps=cfg.n_steps,
                           gradient_steps=cfg.gradient_steps, ent_init=cfg.ent_init, seed=cfg.seed, device=cfg.device)
    model.set_logger(configure(str(out), ["csv"]))
    starts = make_probe_starts(probe_env, cfg.guard_n_starts)
    last = out / "checkpoints" / "last.zip"
    resumed = bool(resume and last.exists())                   # a fresh run (also under run_drive.sh, which always passes --resume) has no last checkpoint yet
    if resume and last.exists():
        model = ag.StagedSAC.load(str(last), env=vec, device=cfg.device)
        model.set_logger(configure(str(out), ["csv"]))
        if (out / "replay_buffer.pkl").exists():
            model.load_replay_buffer(str(out / "replay_buffer.pkl"))
        baseline = float(json.loads((out / "status.json").read_text()).get("bc_baseline_m", 1000.0))
        r.event("resume", step=model.num_timesteps, frozen=model.freeze_actor)
    elif cfg.init_from:                                                  # warm start from a trained agent
        try:
            model = ag.StagedSAC.load(cfg.init_from, env=vec, device=cfg.device)
        except ValueError as err:                                        # the observation grew (style_obs): the loaded agent's inputs are copied into a wider network, the new inputs start at weight 0
            if "Observation spaces do not match" not in str(err):
                raise
            model = ag.load_widened(cfg.init_from, model, device=cfg.device)
            r.event("warm_start_widened", path=str(cfg.init_from), obs_dim=int(vec.observation_space.shape[0]))
        model.set_logger(configure(str(out), ["csv"]))
        model.num_timesteps = 0                                          # a new run: the schedules (release of the actor, radius) count from here
        model.learning_starts = cfg.init_learning_starts
        model.actor_lr = cfg.init_actor_lr
        model.set_frozen(True, True)                                     # the critics learn the new reward from the agent's own driving before the actor moves (PhaseCallback releases it)
        baseline = probe(model, probe_env, starts)["mean_progress_m"]
        r.status(state="running", init_mode="warm_start", init_from=str(cfg.init_from), bc_baseline_m=baseline)
        r.event("warm_start", path=str(cfg.init_from), baseline_m=baseline, actor_lr=cfg.init_actor_lr, release_step=cfg.online_warmup_steps)
    elif cfg.env.twin:                                                   # style twin + residual: the policy starts as 'no correction' = the pure twin, nothing to copy
        ag.zero_init_actor(model.actor, log_std=cfg.twin_init_log_std)
        model.learning_starts = cfg.init_learning_starts
        model.set_frozen(True, True)                                     # the critics learn the value of the twin's driving before the actor moves (PhaseCallback releases it)
        baseline = probe(model, probe_env, starts)["mean_progress_m"]
        r.status(state="running", init_mode="twin", bc_baseline_m=baseline)
        r.event("twin_start", baseline_m=baseline, rho0=list(cfg.twin_rho0), rho1=list(cfg.twin_rho1), release_step=cfg.online_warmup_steps)
    elif cfg.init_mode == "bias":
        ag.init_output_bias(model.actor)
        baseline = probe(model, probe_env, starts)["mean_progress_m"]
        r.status(state="running", init_mode="bias", bc_baseline_m=baseline)
        r.event("init_bias_only", baseline_m=baseline)
    else:
        ag.init_output_bias(model.actor)
        demos, summary = ensure_demos(cfg.demo, env_args, cfg.demo_dir, start_method=DEFAULT_START_METHOD, log=log)
        r.status(state="bc", demos=summary)
        report = train_bc(model.actor, demos, seed=cfg.seed, max_epochs=cfg.bc_epochs, log=log)
        (out / "bc").mkdir(exist_ok=True)
        (out / "bc" / "report.json").write_text(json.dumps(report, indent=1))
        names = list(eval_envs)
        gates = {k: flying_lap(model, e, deterministic=True, seed=cfg.eval_seed) for k, e in eval_envs.items()}
        sto = [flying_lap(model, eval_envs[names[k % len(names)]], deterministic=False, seed=cfg.eval_seed + k) for k in range(3)]
        gate_ok = all(g.clean for g in gates.values())
        r.event("bc_gate", clean=gate_ok, per_track={k: (g.lap2_s if g.clean else g.termination) for k, g in gates.items()}, stochastic_clean=sum(x.clean for x in sto))
        if not gate_ok and cfg.gate_required:
            r.status(state="bc_gate_failed")
            return model
        baseline = probe(model, probe_env, starts)["mean_progress_m"]
        r.status(state="warmup", bc_baseline_m=baseline)
        model.set_frozen(True, True)
        info = prefill_replay_buffer(model.replay_buffer, demos)
        r.event("prefill", **info)
        for b in range(cfg.offline_blocks):
            model.train(cfg.offline_steps_per_block, cfg.batch_size)
            cl = model.logger.name_to_value.get("train/critic_loss")
            append_jsonl(out / "warmup.jsonl", {"block": b, "critic_loss": cl})
        r.event("offline_critic_done", blocks=cfg.offline_blocks, critic_loss=model.logger.name_to_value.get("train/critic_loss"))
    gate = None
    if (cfg.zone_gate and cfg.env.reward.zone_target and (cfg.env.reward.zone_w > 0.0 or cfg.env.twin)) or cfg.human_gate or cfg.body_gate or cfg.feet_gate:       # with a twin the gate also widens the policy's authority; with human_gate it tightens the human limits; with body_gate the hands
        p0 = float(json.loads((out / "status.json").read_text()).get("zone_gate_p") or 0.0) if (resumed and (out / "status.json").exists()) else cfg.zone_gate_p0       # a resumed run keeps its level
        gate = ZoneGate(cfg.zone_start_eps, cfg.env.reward.zone_eps, up=cfg.zone_gate_up, down=cfg.zone_gate_down, score_max=cfg.zone_gate_score, p=p0)
        r.event("zone_gate", p=p0, start_eps=cfg.zone_start_eps, target_eps=cfg.env.reward.zone_eps, up=cfg.zone_gate_up, down=cfg.zone_gate_down, score_max=cfg.zone_gate_score)
    r.status(state="running")
    cbs = [PhaseCallback(cfg.online_warmup_steps, r, keep_alpha=(bool(cfg.init_from) or bool(cfg.env.twin)) and cfg.init_keep_alpha), CollapseGuard(lambda m: probe(m, probe_env, starts)["mean_progress_m"], baseline, cfg, r), EvalCallback(cfg, eval_envs, r, gate),
           WallClock(cfg.max_hours, r)]
    if cfg.blend_steps > 0:
        cbs.append(BlendCallback(cfg, r))
    if cfg.env.reward.zone_target and cfg.env.reward.zone_w > 0.0:
        cbs.append(ZoneCallback(cfg, r, gate))
    if cfg.env.twin:
        cbs.append(ResidualCallback(cfg, r, list(eval_envs.values()) + [probe_env], gate))
    if cfg.human_gate:
        cbs.append(HumanLimitCallback(cfg, r, gate))
    if cfg.body_gate:
        cbs.append(BodyCallback(cfg, r, list(eval_envs.values()) + [probe_env], gate))
    if cfg.feet_gate:
        cbs.append(FeetCallback(cfg, r, list(eval_envs.values()) + [probe_env], gate))
    if cfg.focus_prob > 0.0:
        cbs.append(FocusCallback(cfg, next(iter(eval_envs.values())).course.L, r))
    try:
        model.learn(total_timesteps=max(cfg.total_steps - model.num_timesteps, 1), callback=CallbackList(cbs), reset_num_timesteps=False, log_interval=50)
    finally:
        save_atomic(model, last)
        save_buffer_atomic(model, out / "replay_buffer.pkl")
    if json.loads((out / "status.json").read_text()).get("state") != "collapsed":
        r.status(state="done")
    return model
