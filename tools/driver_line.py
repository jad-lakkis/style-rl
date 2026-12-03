"""The line a driver drives, as a reference-line csv for the replica car (EnvConfig.ref_line / drive_train.py --ref-line).

    python tools/driver_line.py attacker [--margin 2.0] [--out targets/lines/attacker_monza_m2.0.csv] [--envelope data/ac_sf70h/ocd_envelope.json]

The driver is one of the artificial drivers of targets/<name>_monza.npz (s, n = lateral offset in metres, + = left of the centre line, on the track's 2 m grid). They run as close as 1.0 m to the border;
the replica cannot follow a line closer than about 2.0 m (its wheels are 0.95 m from the car's centre and the pure pursuit has a tracking error: car preset margin_m 2.0), so the line is kept `margin`
metres inside both borders: clipped, smoothed over a few metres so that the curvature stays meaningful, clipped again (repeated until it holds). Everywhere else it is the driver's own line.
Prints how much of the lap had to move and the QSS lap time of the car on this line next to the minimum-curvature line of the same margin.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from style_rl.drive.course import Course, GridTrack  # noqa: E402


def keep_inside(n, lo, hi, smooth_pts=3.0, rounds=6):
    """Clip n to [lo, hi], smooth it (Gaussian, sigma in grid points, wrap-around), clip again: the result stays inside and has no kinks at the clipped places."""
    m = np.clip(n, lo, hi)
    for _ in range(rounds):
        m = np.clip(gaussian_filter1d(m, smooth_pts, mode="wrap"), lo, hi)
    return m


def driver_line(name, track, margin, targets_dir=None):
    z = np.load(Path(targets_dir or ROOT / "targets") / f"{name}_monza.npz")
    if len(z["s"]) != len(track.s) or not np.allclose(z["s"], track.s, atol=1e-2):
        raise ValueError("the target is not on the 2 m grid of this track")
    left = np.linalg.norm(track.left_grid - track.center_grid, axis=1)           # half widths: + n goes left
    right = np.linalg.norm(track.right_grid - track.center_grid, axis=1)
    lo, hi = -(right - margin), left - margin
    n = keep_inside(z["n"], lo, hi)
    return z["n"], n, lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("driver", choices=["attacker", "precise", "smooth", "wide", "real_a", "real_b", "real_c", "neutral"])
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--targets-dir", default=None, help="folder of <driver>_monza.npz (default targets/; e.g. targets_f1 = the drivers of the F1 dataset)")
    ap.add_argument("--track", default=str(ROOT / "data/tracks/monza_geometry.csv"))
    ap.add_argument("--envelope", default=str(ROOT / "data/ac_sf70h/ocd_envelope.json"))
    a = ap.parse_args()
    track = GridTrack(a.track)
    raw, n, lo, hi = driver_line(a.driver, track, a.margin, a.targets_dir)
    out = a.out or ROOT / "targets" / "lines" / f"{a.driver}_monza_m{a.margin:g}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"s_m": track.s, "offset_m": n}).to_csv(out, index=False, float_format="%.4f")
    moved = np.abs(n - raw)
    edge_raw = np.minimum(hi + a.margin - raw, raw - lo + a.margin)                # distance to the nearest border
    edge_new = np.minimum(hi + a.margin - n, n - lo + a.margin)
    print(f"{a.driver}: line written to {out}")
    print(f"  distance to the nearest border: driver {edge_raw.mean():.2f} m on average (min {edge_raw.min():.2f}) -> kept line {edge_new.mean():.2f} m (min {edge_new.min():.2f})")
    print(f"  stations moved by more than 0.1 m: {(moved > 0.1).mean() * 100:.0f} % of the lap; mean move {moved.mean():.2f} m, largest {moved.max():.2f} m")
    for label, line in (("this driver's kept line", str(out)), ("minimum-curvature line, same margin", None)):
        c = Course(a.track, a.envelope, margin_m=a.margin, line_csv=line)
        print(f"  QSS lap time of the replica on the {label}: {c.qss_lap_time_s:.2f} s")


if __name__ == "__main__":
    main()
