"""Train the RL-only driver (style_rl.drive):

    python scripts/drive_train.py --backend ocd --out runs/drive/monza_a --max-hours 5
    python scripts/drive_train.py --backend mock --smoke --out /tmp/drive_smoke        # a few minutes on any machine; NOT OCD physics

Resume a stopped run with the same command plus --resume."""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from style_rl.drive.cars import PRESETS, apply_preset  # noqa: E402
from style_rl.drive.config import EnvConfig  # noqa: E402
from style_rl.drive.demos import DemoConfig  # noqa: E402
from style_rl.drive.randomize import RandomizeConfig  # noqa: E402
from style_rl.drive.train import TrainConfig, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--car", default="f317", choices=sorted(PRESETS), help="f317: Dallara F317 in OCD (run a1); sf70h_f1: the F1 car of ocd_lap (needs OCD_FIRST_LAP_DIR, data/f1/ocd_envelope_sf70h_f1.json). Sets the simulator, "
                    "the limits file, the scripted driver's wheelbase and traction control, the wheel positions and the demonstration speed")
    ap.add_argument("--backend", default=None, help="ocd, mock (a kinematic stand-in, NOT OCD physics) or ocdlap:<car>; default: the car's")
    ap.add_argument("--track", default=str(ROOT / "data/tracks/monza_geometry.csv"))
    ap.add_argument("--tracks", default="", help="comma-separated track names (data/tracks/<name>_geometry.csv): one policy trained on all of them, e.g. monza,barcelona,red_bull_ring,silverstone")
    ap.add_argument("--envelope", default=None, help="the car's limits (json from scripts/measure_ocd_envelope.py); default: the car's")
    ap.add_argument("--pedal-full-at", type=float, default=None, help="the action at which a pedal is fully pressed (default 1.0 = the original mapping, run a1; 0.7 = full pedal for every action >= 0.7)")
    ap.add_argument("--ref-line", default=None, help="csv of the reference line (s_m, offset_m; tools/optimise_line.py) instead of the minimum-curvature line; the line the policy is pulled towards and the QSS speeds are computed on")
    ap.add_argument("--reliability-starts", type=int, default=None, help="after a clean deterministic flying lap, this many more from other start stations; best_gated.zip = the fastest checkpoint that finished all of them")
    ap.add_argument("--focus-prob", type=float, default=None, help="share of the training episodes that start 150-600 m before the places where training episodes ended in a failure (0 = off)")
    ap.add_argument("--train-inset-m", type=float, default=None, help="training only: the track counts this much narrower on both sides for the off-track test (a safety buffer); evaluation uses the true edges")
    ap.add_argument("--smooth", type=float, default=None, help="weight of the smoothness controls in the reward (0 = off = runs a1, a2): steering jerk, steering away from straight on the straights, pedal jerk; "
                    "see config.RewardConfig. About 0.1 / 0.4 / 1.6 cost 1 / 5 / 20 % of the reward per decision at the steering chatter of run a2")
    ap.add_argument("--smooth-steer", type=float, default=None, help="relative weight of the steering jerk (default 1.0)")
    ap.add_argument("--smooth-straight", type=float, default=None, help="relative weight of the steering away from straight on the straights (default 0.5)")
    ap.add_argument("--smooth-pedal", type=float, default=None, help="relative weight of the pedal jerk (default 0.25)")
    ap.add_argument("--smooth-rate", type=float, default=None, help="relative weight of the steering RATE |a(t) - a(t-1)| = the hand speed itself (default 0 = off; a human wheel moves 15-37 deg/s on average, our RL laps 70-200)")
    ap.add_argument("--smooth-tap", type=float, default=None, help="relative weight of the pedal taps: a throttle or brake pedal that goes up and then down (or down and then up) costs min(step before, step after) (default 0 = off)")
    ap.add_argument("--human-gate", action="store_true", help="human limits tightened by the gate (fast first, then tighten): the whole smoothness reward is multiplied by --human-scale0 + p (1 - --human-scale0), p = the "
                    "gate level (rises only while the tests are competent, --zone-gate-up/-down/-score); needs --smooth > 0. Also creates the gate when no style zone is set")
    ap.add_argument("--human-scale0", type=float, default=0.25, help="strength of the human limits at gate level 0 (default 0.25)")
    ap.add_argument("--human-limits", default=None, help="hand speed (deg/s) and steering reversals per km of the human range: best_human.zip = the fastest gated lap inside it (default 37.1,22.0; needs --zone ... --zone-w 0 to measure the 12 numbers)")
    ap.add_argument("--body-gate", action="store_true", help="the driver's hands (style_rl/drive/body.py): the steering command goes through a low-pass filter that tightens with the gate level p from --body-hz0 (loose) "
                    "to --body-hz1 (tight), equal steps in log-frequency; p rises only while the tests are competent (--zone-gate-up/-down/-score). Test laps use the same filter. The same stage runs in the AC runner")
    ap.add_argument("--body-hz0", type=float, default=4.0, help="steering filter cut-off at gate level 0 [Hz] (4 Hz = almost no effect on a fast lap)")
    ap.add_argument("--body-hz1", type=float, default=1.0, help="steering filter cut-off at gate level 1 [Hz] (1.5 Hz brought the fastest lap's hand speed and corrections into the human range offline)")
    ap.add_argument("--body-hz", type=float, default=None, help="a fixed steering filter cut-off [Hz], no gate (tests; 0 = none)")
    ap.add_argument("--body-steer-rate", type=float, default=None, help="steering rate limit of the body, action units per second (0 = none)")
    ap.add_argument("--body-throttle-rate", default=None, help="throttle slew limits of the body 'up,down' in action units per second (0 = none)")
    ap.add_argument("--body-brake-rate", default=None, help="brake slew limits of the body 'up,down' in action units per second (0 = none)")
    ap.add_argument("--body-brake-cap", type=float, default=None, help="the brake action never goes above this (1.0 = none)")
    ap.add_argument("--body-brake-floor", type=float, default=None, help="a pressed brake is pressed at least this hard (pedal 0..1; 0 = none)")
    ap.add_argument("--feet", default=None, choices=["attacker", "precise", "smooth", "wide", "real_a", "real_b", "real_c", "neutral"], help="the driver's feet from his numbers in targets/style12.json (body.feet_from_targets): throttle and brake rise "
                    "limits that give his throttle and brake attack, and a brake floor at his brake pressure. With --feet-gate they tighten with the gate level (from --feet-r0 = about free, floor 0); "
                    "without, they hold from the start")
    ap.add_argument("--feet-gate", action="store_true", help="tighten the --feet limits with the gate level (rises only while the tests are competent, --zone-gate-up/-down/-score)")
    ap.add_argument("--feet-release", action="store_true", help="the --feet also limit how fast the brake comes back (his brake release rate): no pumping of a floored brake")
    ap.add_argument("--feet-floor", default="B_mean_active", choices=["B_mean_active", "B_event_peak_mean"], help="which of his brake numbers sets the floor (his mean or his peak pressure)")
    ap.add_argument("--feet-throttle-p", type=float, default=None, help="own level for the throttle rise limit (default: the brake level)")
    ap.add_argument("--feet-brake-down-p", type=float, default=None, help="own level for the brake release limit (default: the brake level)")
    ap.add_argument("--feet-pmax", type=float, default=1.0, help="the --feet limits follow min(gate level, this): 1.0 = they tighten all the way to the driver's own numbers (default), 0.75 = they stop at "
                    "75% of the way (log-rate scale), while the zone radius and the style weight keep following the gate level to the full style")
    ap.add_argument("--brake-grip", default=None, help="P0,P1: the car's grip-limited brake pedal = P0 + P1 x speed (m/s). With it the driver's brake numbers are shares of the braking limit, the "
                    "units of the driver model: the zone measures brake / grip pedal, and the feet's brake floor and brake rates follow the speed. SF70H replica: 0.26,0.0082. Default: pedal units "
                    "(runs before 2026-12-01)")
    ap.add_argument("--zone-gate-p0", type=float, default=0.0, help="gate level at the start of a new run (default 0)")
    ap.add_argument("--feet-r0", type=float, default=25.0, help="pedal rise limit at gate level 0, action units per second (25 = a full pedal in 2 decisions = about free)")
    ap.add_argument("--style-obs", action="store_true", help="append the running gap of the 12 style numbers to the chosen driver (--zone) to the observation (13 more inputs; a warm start copies the agent "
                    "into the wider network with the new inputs at weight 0)")
    ap.add_argument("--zone", default=None, choices=["attacker", "precise", "smooth", "wide", "real_a", "real_b", "real_c", "neutral"], help="style zone around this driver of targets/style12.json (style_rl/drive/zone.py): the reward pays for the 12 style numbers "
                    "of the lap driven so far leaving the zone, and every test lap logs its zone numbers; the fastest valid (gated, inside the zone) checkpoint is saved as best_zone.zip")
    ap.add_argument("--zone-w", type=float, default=None, help="reward per spread unit of zone excess (default 60 with --zone; 0 = measure and log only, the reward is unchanged)")
    ap.add_argument("--zone-identity", type=float, default=None, help="identity term of the zone: the excess also pays max(D_own - D_nearest_other + this margin, 0) over the zone numbers, so the lap moves until its own driver is the nearest (paper rule); default off")
    ap.add_argument("--zone-eps", type=float, default=0.72, help="radius of the zone, spread units (0.72 = half the distance between the attacker and the smooth target)")
    ap.add_argument("--zone-start-eps", type=float, default=3.0, help="training radius when the actor is released; it falls linearly to --zone-eps over --zone-anneal steps (0 = fixed radius)")
    ap.add_argument("--zone-anneal", type=int, default=300_000)
    ap.add_argument("--zone-keys", default="", help="comma-separated style numbers the zone penalty charges (a core, e.g. B_mean_active,S_reversals_5deg_per_km,L_border_mean_m); default all 12. Test laps report the core and all 12")
    ap.add_argument("--zone-every", type=int, default=None, help="decisions between two measurements of the lap so far (default 25)")
    ap.add_argument("--zone-gate", action="store_true", help="lap first, constraints after: the zone's radius (from --zone-start-eps to --zone-eps) and weight (0 to --zone-w) follow a level that rises only while the tests "
                    "are competent (clean, reliable, lap 2 / limit lap <= --zone-gate-score) and falls when the laps are lost; replaces the fixed schedule of --zone-anneal")
    ap.add_argument("--zone-gate-up", type=float, default=0.2, help="level gained per competent test (a test every --eval-interval steps; default 0.2 = five competent tests to the full zone)")
    ap.add_argument("--zone-gate-down", type=float, default=0.1, help="level lost per test in which the laps are lost (no clean deterministic lap and at most 1 of 5 noisy laps clean)")
    ap.add_argument("--zone-gate-score", type=float, default=1.06, help="the lap time that counts as decent: lap 2 / limit lap (1.06 = 90.0 s on the replica at Monza)")
    ap.add_argument("--zone-gate-rollback", action="store_true", help="the ratchet: keep the policy of the last competent test; after --zone-gate-rollback-after tests in a row without a clean noise-free lap restore it, "
                    "put the gate level back to where it was competent and multiply the actor learning rate by --zone-gate-rollback-lr")
    ap.add_argument("--zone-gate-rollback-after", type=int, default=2)
    ap.add_argument("--zone-gate-rollback-lr", type=float, default=0.5)
    ap.add_argument("--zone-gate-rollback-max", type=int, default=6, help="at most this many restores per run")
    ap.add_argument("--init-from", default="", help="warm start from a trained agent of an earlier run (its best_gated.zip): no demonstrations, no behaviour cloning; the critics learn the new reward with the actor frozen for "
                    "--online-warmup steps, then the actor is released at --init-actor-lr")
    ap.add_argument("--init-actor-lr", type=float, default=1e-4, help="actor learning rate after the release in a warm start (default 1e-4)")
    ap.add_argument("--twin", default="", help="style twin (style_rl/drive/twin.py): a JSON file or text with its knobs. The policy then only NUDGES the twin's commands (executed = twin + rho x action), starts as 'no "
                    "correction' (the pure twin) and needs no demonstrations or behaviour cloning; its authority rho widens with the gate level (--zone-gate) or over --twin-ramp-steps")
    ap.add_argument("--twin-rho0", default=None, help="authority over the twin at the start: steering,throttle,brake in action units (default 0.05,0.10,0.10)")
    ap.add_argument("--twin-rho1", default=None, help="authority at gate level 1 (default 0.25,0.60,0.60)")
    ap.add_argument("--twin-ramp-steps", type=int, default=None, help="without a gate: steps over which the authority goes from rho0 to rho1 (default 300000)")
    ap.add_argument("--twin-init-log-std", type=float, default=None, help="log sigma of the residual policy at the start (default -2)")
    ap.add_argument("--init-keep-alpha", action="store_true", help="warm start: the entropy coefficient stays at the loaded agent's value after the release (default: it is released with the actor)")
    ap.add_argument("--guard-window", type=int, default=None, help="steps after the release of the actor during which the collapse guard probes the agent ALONE (default 200000; 0 = guard off: with --blend-steps the "
                    "scripted driver assists in training, and a probe of the agent without its assistant would raise false alarms)")
    ap.add_argument("--offline-blocks", type=int, default=None, help="critic warm-up blocks of 1000 updates on the demonstrations (default 20; fewer for a quick test)")
    ap.add_argument("--online-warmup", type=int, default=None, help="online steps with the actor frozen after the warm-up (default 20000; fewer for a quick test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--gradient-steps", type=int, default=None, help="per vector step; default n_envs / 2 (updates per environment step 0.5)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--torch-threads", type=int, default=1, help="CPU threads of the learner (1 is the replica; 2-3 is a little faster on a machine with spare cores)")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--buffer-size", type=int, default=1_000_000, help="replay buffer (transitions); 1M is ~1.3 GB in memory and on disk at every save, use ~200000 on a small machine")
    ap.add_argument("--demo-transitions", type=int, default=200_000)
    ap.add_argument("--demo-workers", type=int, default=4)
    ap.add_argument("--demo-dir", default=str(ROOT / "data/demos"))
    ap.add_argument("--eval-interval", type=int, default=50_000)
    ap.add_argument("--eval-stochastic", type=int, default=5)
    ap.add_argument("--init", default="bc", choices=["bc", "bias"], help="bc: copy the scripted driver first; bias: no demonstrations")
    ap.add_argument("--blend-steps", type=int, default=0, help="> 0: the scripted driver assists the executed action, its weight falling linearly from --blend-w0 to 0 over this many steps")
    ap.add_argument("--blend-w0", type=float, default=0.9)
    ap.add_argument("--blend-fraction", type=float, default=0.85)
    ap.add_argument("--randomize", action="store_true", help="domain randomisation of the car and the sensors in every training episode (for the transfer to Assetto Corsa)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny settings to test the pipeline")
    ap.add_argument("--no-gate", action="store_true", help="continue even if the behaviour-cloned copy cannot finish a clean lap (tests only)")
    a = ap.parse_args()
    tracks = tuple(str(ROOT / f"data/tracks/{t.strip()}_geometry.csv") for t in a.tracks.split(",") if t.strip())
    preset = PRESETS[a.car]
    env = apply_preset(a.car, EnvConfig())
    if a.pedal_full_at is not None:
        env = replace(env, pedal_full_at=a.pedal_full_at)
    if a.train_inset_m is not None:
        env = replace(env, train_inset_m=a.train_inset_m)
    if a.ref_line:
        env = replace(env, ref_line=str(Path(a.ref_line).resolve()))
    sm = {k: v for k, v in (("smooth_w", a.smooth), ("smooth_steer", a.smooth_steer), ("smooth_straight", a.smooth_straight), ("smooth_pedal", a.smooth_pedal), ("smooth_rate", a.smooth_rate),
                            ("smooth_tap", a.smooth_tap)) if v is not None}
    if sm:
        env = replace(env, reward=replace(env.reward, **sm))
    if a.zone:
        zn = {"zone_target": a.zone, "zone_w": 60.0 if a.zone_w is None else a.zone_w, "zone_eps": a.zone_eps}
        if a.zone_every:
            zn["zone_every"] = a.zone_every
        if a.zone_identity is not None:
            zn["zone_identity"] = float(a.zone_identity)
        if a.zone_keys:
            zn["zone_keys"] = tuple(k.strip() for k in a.zone_keys.split(",") if k.strip())
        env = replace(env, reward=replace(env.reward, **zn))
    cfg = TrainConfig(out=a.out, track_csv=a.track, tracks=tracks, envelope_json=a.envelope or str(ROOT / preset.envelope), backend=a.backend or preset.backend, seed=a.seed, n_envs=a.n_envs,
                      gradient_steps=a.gradient_steps or max(a.n_envs // 2, 1), device=a.device, torch_threads=a.torch_threads, total_steps=a.steps, buffer_size=a.buffer_size, max_hours=a.max_hours,
                      eval_interval=a.eval_interval, eval_stochastic_laps=a.eval_stochastic, demo_dir=a.demo_dir,
                      demo=DemoConfig(n_transitions=a.demo_transitions, workers=a.demo_workers, fraction_range=preset.demo_fraction), init_mode=a.init, blend_steps=a.blend_steps, blend_w0=a.blend_w0,
                      blend_fraction=a.blend_fraction, env=env)
    if preset.train:
        cfg = replace(cfg, **preset.train)
    if a.reliability_starts is not None:
        cfg = replace(cfg, reliability_starts=a.reliability_starts)
    if a.focus_prob is not None:
        cfg = replace(cfg, focus_prob=a.focus_prob)
    body = {k: v for k, v in (("body_steer_hz", a.body_hz), ("body_steer_rate", a.body_steer_rate), ("body_brake_cap", a.body_brake_cap), ("body_brake_floor", a.body_brake_floor)) if v is not None}
    for k, v in (("body_throttle_rate", a.body_throttle_rate), ("body_brake_rate", a.body_brake_rate)):
        if v:
            body[k] = tuple(float(x) for x in v.split(","))
    if a.body_gate:
        body["body_steer_hz"] = a.body_hz0                                   # the environments start with the loose filter; the gate tightens it
    feet = None
    if a.feet:
        import json as _json
        from style_rl.drive.body import feet_from_targets
        nums = _json.loads((Path(os.environ.get("STYLE_TARGETS") or ROOT / "targets") / "style12.json").read_text())["drivers"][a.feet]      # same targets as the zone
        feet = feet_from_targets(nums, cfg.env.pedal_full_at + 0.5, floor=a.feet_floor)
        if not a.feet_release:
            feet = (*feet[:3], 0.0)
        if a.feet_gate:                                                  # start about free, the gate tightens them
            body.update(body_throttle_rate=(a.feet_r0, 0.0), body_brake_rate=(a.feet_r0, 0.0), body_brake_floor=0.0)
        else:
            body.update(body_throttle_rate=(feet[0], 0.0), body_brake_rate=(feet[1], feet[3]), body_brake_floor=feet[2])
        print(f"feet of {a.feet}: throttle up {feet[0]:.2f}/s, brake up {feet[1]:.2f}/s, brake release {feet[3]:.2f}/s (action units; 0 = free), brake floor {feet[2]:.2f} ({a.feet_floor}; "
              + ("brake numbers are shares of the braking limit, multiplied by the grip-limited pedal at each speed" if a.brake_grip else "pedal units") + ")"
              + (" (tightened by the gate)" if a.feet_gate else ""))
    if body:
        cfg = replace(cfg, env=replace(cfg.env, **body))
    if a.brake_grip:
        cfg = replace(cfg, env=replace(cfg.env, brake_grip=tuple(float(x) for x in a.brake_grip.split(","))))
    if a.style_obs:
        if not a.zone:
            ap.error("--style-obs needs --zone DRIVER")
        cfg = replace(cfg, env=replace(cfg.env, style_obs=True))
    if a.feet_gate:
        if feet is None:
            ap.error("--feet-gate needs --feet DRIVER")
        cfg = replace(cfg, feet_gate=True, feet_r0=a.feet_r0, feet_throttle_up1=feet[0], feet_brake_up1=feet[1], feet_brake_floor1=feet[2], feet_brake_down1=feet[3], feet_pmax=a.feet_pmax,
                      feet_throttle_p=a.feet_throttle_p, feet_brake_down_p=a.feet_brake_down_p)
    if a.body_gate:
        if not a.body_hz0 > a.body_hz1 > 0.0:
            ap.error("--body-gate needs --body-hz0 > --body-hz1 > 0")
        cfg = replace(cfg, body_gate=True, body_hz0=a.body_hz0, body_hz1=a.body_hz1)
    if a.zone or a.human_gate or a.body_gate or a.feet_gate:
        cfg = replace(cfg, zone_gate_p0=a.zone_gate_p0, zone_start_eps=a.zone_start_eps, zone_anneal_steps=a.zone_anneal, zone_gate=a.zone_gate, zone_gate_up=a.zone_gate_up, zone_gate_down=a.zone_gate_down,
                      zone_gate_score=a.zone_gate_score, zone_gate_rollback=a.zone_gate_rollback, zone_gate_rollback_after=a.zone_gate_rollback_after, zone_gate_rollback_lr=a.zone_gate_rollback_lr,
                      zone_gate_rollback_max=a.zone_gate_rollback_max)
    if a.human_gate:
        if not (cfg.env.reward.smooth_w > 0.0):
            ap.error("--human-gate needs --smooth > 0 (the human limits are terms of the smoothness reward)")
        cfg = replace(cfg, human_gate=True, human_scale0=a.human_scale0)
    if a.human_limits:
        hs, rv = (float(x) for x in a.human_limits.split(","))
        cfg = replace(cfg, human_limits=(hs, rv))
    if a.init_from:
        cfg = replace(cfg, init_from=str(Path(a.init_from).resolve()), init_actor_lr=a.init_actor_lr, init_keep_alpha=a.init_keep_alpha)
    if a.twin:
        from style_rl.drive.twin import TwinKnobs
        cfg = replace(cfg, env=replace(cfg.env, twin=TwinKnobs.load(a.twin).to_json()), init_keep_alpha=a.init_keep_alpha)              # the knobs travel inside the config (a pod needs no file)
        tw = {k: v for k, v in (("twin_rho0", a.twin_rho0), ("twin_rho1", a.twin_rho1)) if v}
        cfg = replace(cfg, **{k: tuple(float(x) for x in v.split(",")) for k, v in tw.items()})
        if a.twin_ramp_steps is not None:
            cfg = replace(cfg, twin_ramp_steps=a.twin_ramp_steps)
        if a.twin_init_log_std is not None:
            cfg = replace(cfg, twin_init_log_std=a.twin_init_log_std)
    if a.guard_window is not None:
        cfg = replace(cfg, guard_window=a.guard_window)
    if a.offline_blocks is not None:
        cfg = replace(cfg, offline_blocks=a.offline_blocks)
    if a.online_warmup is not None:
        cfg = replace(cfg, online_warmup_steps=a.online_warmup)
    if a.smoke:
        cfg = replace(cfg, total_steps=6000, demo=DemoConfig(n_transitions=4000, workers=1), bc_epochs=3, offline_blocks=2, offline_steps_per_block=200, online_warmup_steps=2000,
                      guard_interval=2000, guard_window=4000, guard_n_starts=3, guard_probe_s=10.0, eval_interval=3000, eval_stochastic_laps=1, checkpoint_interval=3000,
                      buffer_size=50_000, batch_size=128, hidden=(64, 64, 64))
    if a.randomize:
        cfg = replace(cfg, env=replace(cfg.env, randomize=RandomizeConfig(enabled=True)))
    if a.no_gate:
        cfg = replace(cfg, gate_required=False)
    run(cfg, resume=a.resume)


if __name__ == "__main__":
    main()
