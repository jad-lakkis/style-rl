"""Drive the style twin alone (no residual) for one flying lap and measure it: lap time against the QSS ceiling, how the pedals are used, the 12 style numbers and their distance to a driver.

    python scripts/twin_measure.py --twin targets/twins/attacker_replica.json --zone attacker [--car ac_sf70h] [--backend mock] [--out result.json]

On the real car this needs OCD (Linux, a pod); with --backend mock it runs on any machine (NOT OCD physics: only for testing the script). The knobs file is a JSON dict of twin.TwinKnobs fields.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from style_rl.drive.cars import PRESETS, apply_preset  # noqa: E402
from style_rl.drive.config import EnvConfig  # noqa: E402
from style_rl.drive.evaluate import flying_lap, zone_report  # noqa: E402
from style_rl.drive.twin import TwinKnobs  # noqa: E402
from style_rl.drive.vec import make_env  # noqa: E402


class Zero:
    def predict(self, obs, deterministic=True):
        return np.zeros(3, np.float32), None


def build_env(car, backend, track, knobs, zone, margin_m=None, pedal_full_at=0.7, smooth=0.0, ref_line=None):
    preset = PRESETS[car]
    cfg = apply_preset(car, EnvConfig())
    cfg = replace(cfg, pedal_full_at=pedal_full_at, twin=knobs.to_json(), twin_rho=(0.0, 0.0, 0.0))
    if margin_m is not None:
        cfg = replace(cfg, margin_m=margin_m)
    if ref_line:                                                  # the line the driver drives (tools/driver_line.py) instead of the minimum-curvature line
        cfg = replace(cfg, ref_line=str(Path(ref_line).resolve()))
    if zone:
        cfg = replace(cfg, reward=replace(cfg.reward, zone_target=zone, zone_w=0.0, smooth_w=smooth))
    return make_env(0, str(track), str(ROOT / preset.envelope), backend or preset.backend, cfg)


def measure(env, seed=0):
    rep = flying_lap(Zero(), env, deterministic=True, seed=seed, trace=True)
    out = {"clean": bool(rep.clean), "end": rep.termination, "lap_times_s": [float(x) for x in rep.lap_times_s], "qss_lap_s": float(env.course.qss_lap_time_s),
           "twin_profile_lap_s": float(env.twin.profile_lap_s)}
    if rep.clean:
        tr = rep.trace
        br, th_ = np.asarray(tr["brake"]), np.asarray(tr["throttle"])
        on = br > 0.02
        out["pedals"] = {"brake_max": float(br.max()), "brake_mean_while_braking": float(br[on].mean()) if on.any() else 0.0, "throttle_full_share": float((th_ >= 0.99).mean()),
                         "brake_share": float(on.mean())}
        zr = zone_report(rep, env)
        if zr is not None:
            out["zone"] = zr
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", required=True, help="JSON file or text of the twin's knobs")
    ap.add_argument("--zone", default="attacker", help="driver of targets/style12.json whose zone numbers are reported ('' = none)")
    ap.add_argument("--car", default="ac_sf70h", choices=sorted(PRESETS))
    ap.add_argument("--backend", default=None)
    ap.add_argument("--track", default=str(ROOT / "data/tracks/monza_geometry.csv"))
    ap.add_argument("--margin-m", type=float, default=None, help="reference-line margin to the borders (the line style; default the car's)")
    ap.add_argument("--ref-line", default=None, help="csv of the line the driver drives (tools/driver_line.py) instead of the minimum-curvature line")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    knobs = TwinKnobs.load(a.twin)
    env = build_env(a.car, a.backend, a.track, knobs, a.zone, a.margin_m, ref_line=a.ref_line)
    res = measure(env)
    res["knobs"] = json.loads(knobs.to_json())
    print(json.dumps({k: v for k, v in res.items() if k != "zone"}, indent=1))
    if "zone" in res:
        z = res["zone"]
        print("12 numbers:", {k: round(v, 3) for k, v in z["numbers"].items()})
        print("distance to", a.zone, ": D_project %.2f  D_zone %.2f  E %.2f  angle ratio %.2f" % (z["D_project"], z["D_zone"], z["E"], z["angle_ratio"]))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
