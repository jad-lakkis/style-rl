"""Fit the style twin's knobs to a driver's 12 style numbers: system identification with the simulator in the loop (the same procedure for every driver).

    python scripts/twin_fit.py --zone attacker --out runs/twin_attacker [--twin start.json] [--evals 240] [--car ac_sf70h] [--backend mock]

Each evaluation drives one flying lap with candidate knobs and measures the 12 numbers (zone_report). The cost is the weighted mean of |number - target| / spread over the 12 numbers (spread units,
targets/style12.json); a twin that does not finish its laps costs 6 to 10 (the earlier it fails the more). The search is a plain evolution strategy in the unit cube of the knob ranges (twin.FIT_RANGES;
no extra packages): mean of the best half, step size grown after a generation that improved on the mean and shrunk after one that did not. Output in --out: best_knobs.json, history.jsonl (every evaluation:
knobs, cost, numbers), report.md (target, twin, excess per number: which numbers the twin cannot reach on this car). A run can be continued with the same command (--resume).
Needs OCD (Linux, a pod) for the real car; --backend mock tests the loop only.  About 5 s per evaluation on OCD: 240 evaluations = 20 minutes on one core.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from style_rl.drive.twin import FIT_RANGES, TwinKnobs  # noqa: E402
from twin_measure import build_env, measure  # noqa: E402

KEYS = ["B_mean_active", "B_event_peak_mean", "B_apply_rate", "B_release_rate", "T_apply_rate", "T_release_rate", "S_reversals_5deg_per_km", "S_mean_abs_rate", "S_corner_peak_angle",
        "L_border_mean_m", "L_inside_dist_apex_m", "L_outside_dist_exit_m"]


def knobs_from(x, names, base):
    d = {n: float(lo + float(np.clip(v, 0.0, 1.0)) * (hi - lo)) for v, n, (lo, hi) in zip(x, names, (FIT_RANGES[n] for n in names))}
    return replace(base, **d)


def unit_from(knobs, names):
    return np.array([(getattr(knobs, n) - FIT_RANGES[n][0]) / (FIT_RANGES[n][1] - FIT_RANGES[n][0]) for n in names])


def cost_of(res, target, spread, weights):
    if not res["clean"]:
        return 10.0, None
    z = res.get("zone")
    if z is None:
        return 9.0, None
    x = np.array([z["numbers"][k] for k in KEYS], float)
    e = np.abs(x - target) / spread
    return float((weights * e).sum() / weights.sum()), e


def evolve(f, x0, sigma, evals, lam, seed, on_eval):
    rng = np.random.default_rng(seed)
    d = len(x0)
    mu = max(lam // 2, 1)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    m, n = np.array(x0, float), 1
    best = (f(m), m.copy())
    on_eval(0, m, best[0])
    while n < evals:
        pop = np.clip(m + sigma * rng.standard_normal((lam, d)), 0.0, 1.0)
        fs = []
        for x in pop:
            fs.append(f(x))
            n += 1
            on_eval(n, x, fs[-1])
        fs = np.array(fs)
        order = np.argsort(fs)
        if fs[order[0]] < best[0]:                                   # success: move to the weighted mean of the better half, widen the search a little
            best = (float(fs[order[0]]), pop[order[0]].copy())
            m, sigma = (w[:, None] * pop[order[:mu]]).sum(0), sigma * 1.12
        else:                                                        # failure: go back to the best point and narrow the search
            m, sigma = best[1].copy(), sigma * 0.75
        sigma = float(np.clip(sigma, 0.01, 0.5))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", required=True, help="driver of targets/style12.json (attacker, smooth, neutral)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--twin", default=None, help="starting knobs (JSON file or text); default the defaults of TwinKnobs")
    ap.add_argument("--knobs", default=None, help="comma-separated knobs to fit (default all in twin.FIT_RANGES)")
    ap.add_argument("--core", default="", help="comma-separated style numbers that count --core-weight times as much in the cost (the few enforced numbers)")
    ap.add_argument("--core-weight", type=float, default=3.0)
    ap.add_argument("--evals", type=int, default=240)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--car", default="ac_sf70h")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--track", default=str(ROOT / "data/tracks/monza_geometry.csv"))
    ap.add_argument("--margin-m", type=float, default=None)
    ap.add_argument("--ref-line", default=None, help="csv of the line the driver drives (tools/driver_line.py) instead of the minimum-curvature line")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    J = json.loads((ROOT / "targets" / "style12.json").read_text())
    target = np.array([float(J["drivers"][a.zone][k]) for k in KEYS])
    spread = np.array([float(J["spread"][k]) for k in KEYS])
    weights = np.ones(len(KEYS))
    for k in [s for s in a.core.split(",") if s]:
        weights[KEYS.index(k)] = a.core_weight
    names = [n for n in (a.knobs.split(",") if a.knobs else FIT_RANGES) if n in FIT_RANGES]
    base = TwinKnobs.load(a.twin) if a.twin else TwinKnobs()
    env = build_env(a.car, a.backend, a.track, base, a.zone, a.margin_m, ref_line=a.ref_line)
    hist = out / "history.jsonl"
    state = {"best": (1e9, None)}
    if hist.exists() and (out / "best_knobs.json").exists():                       # continue: start from the best so far
        base = TwinKnobs.load(str(out / "best_knobs.json"))

    def f(x):
        k = knobs_from(x, names, base)
        env.set_twin(k)
        res = measure(env)
        c, e = cost_of(res, target, spread, weights)
        z = res.get("zone")
        rec = {"cost": c, "clean": res["clean"], "lap_s": res["lap_times_s"][1] if len(res["lap_times_s"]) > 1 else None, "knobs": json.loads(k.to_json()),
               "numbers": None if z is None else z["numbers"], "excess": None if e is None else [round(float(v), 3) for v in e]}
        with open(hist, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        if c < state["best"][0]:
            state["best"] = (c, k, res)
            (out / "best_knobs.json").write_text(k.to_json(driver=a.zone, fitted_cost=round(c, 3), car=a.car))
        return c

    def on_eval(n, x, c):
        print(f"eval {n:4d}  cost {c:6.3f}   best {state['best'][0]:6.3f}", flush=True)

    best_c, best_x = evolve(f, unit_from(base, names), a.sigma, a.evals, a.pop, a.seed, on_eval)
    c, k, res = state["best"]
    z = res.get("zone") if res else None
    lines = [f"# Twin fit for {a.zone} on {a.car}\n", f"cost {c:.3f} (mean excess in spread units over the 12 numbers, weights {weights.tolist()})\n", "| number | target | twin | excess (spread units) |", "|---|---:|---:|---:|"]
    if z:
        for key, t, s in zip(KEYS, target, spread):
            x = z["numbers"][key]
            lines.append(f"| {key} | {t:.3f} | {x:.3f} | {abs(x - t) / s:.2f} |")
    lines.append("\nknobs: " + k.to_json())
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
