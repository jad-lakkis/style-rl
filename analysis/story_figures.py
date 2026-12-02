"""Figures for the full story of the run (style definition, the two drivers, their lines, the RL agents' lines/actions/deviations).

    python analysis/story_figures.py --runs <FINAL/runs/v2> --out <FULL_SUMMARY/figures>

One idea per figure. Colours: attacker = orange, smooth = blue (the two drivers); for the RL variants: bc2 = blue-ish, bc3 = vermillion (as in analyze_runs.py).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from style_rl.reference import Reference  # noqa: E402
from style_rl.style import FEATURES, PRE, POST, SCALE, corner_features  # noqa: E402

DRV = {"attacker": "#E8710A", "smooth": "#1F77B4"}
SPEC = {"pure_bc2": "#0072B2", "pure_bc3": "#D55E00", "residual": "#7F7F7F"}
SPECLAB = {"pure_bc2": "RL pure, anchored (bc2)", "pure_bc3": "RL pure, anchored, 5x progress reward (bc3)", "residual": "RL residual"}
FEATCOL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#009E73"]
FEATLAB = ["brake start", "brake end", "peak brake", "mean brake", "throttle point"]
UNIT = ["m before apex", "m before apex", "pedal 0-1", "pedal 0-1", "m after apex"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110, "savefig.bbox": "tight"})


def load_agent(runs, drv, spec):
    d = runs / f"{drv}_{spec}"
    e = pd.read_csv(d / "eval.csv")
    e["ok"] = (e.end == "lap") & (e.off_track_share < 0.01)
    b = json.loads((runs / f"{drv}_residual" / "baseline.json").read_text())
    rec = pd.read_csv(d / "records.csv") if (d / "records.csv").is_file() else None
    return dict(dir=d, ev=e, base=b, rec=rec, name=f"{drv}_{spec}")


def deviations(df, ref):
    """Scaled absolute deviation of the five corner numbers from the reference, per corner (array corners x 5), and in natural units."""
    rows = []
    for c, f_ref in ref.corner_ref.items():
        apex = float(ref.corners[ref.corners.corner == c].s_apex.iloc[0])
        f = corner_features(df.progress.values, df.brake.values, df.throttle.values, apex, ref.length)
        rows.append(f - f_ref)
    return np.array(rows)                                       # signed, natural units


def ref_of(drv):
    return Reference(drv)


# ---------------------------------------------------------------- N1
def fig_definition(out):
    c = 1
    fig, axs = plt.subplots(2, 2, figsize=(13, 6.2), sharex=True, sharey="row")
    for j, drv in enumerate(("attacker", "smooth")):
        r = ref_of(drv)
        apex = float(r.corners[r.corners.corner == c].s_apex.iloc[0])
        x = (r.s - apex + r.length / 2) % r.length - r.length / 2
        m = (x > -PRE) & (x < POST)
        o = np.argsort(x[m])
        xs, b, t = x[m][o], r.brk[m][o], r.thr[m][o]
        f = corner_features(r.s, r.brk, r.thr, apex, r.length)
        for ax, y, lab in ((axs[0][j], b, "brake pedal"), (axs[1][j], t, "throttle pedal")):
            ax.plot(xs, y, color=DRV[drv], lw=2)
            ax.axvline(0, color="k", lw=0.8)
            ax.set_ylabel(lab)
            ax.set_ylim(-0.05, 1.08)
        ax = axs[0][j]
        ax.axvline(-f[0], color="#444", ls="--", lw=1)
        ax.axvline(-f[1], color="#444", ls="--", lw=1)
        ax.annotate("1 brake start\n%.0f m before apex" % f[0], (-f[0], 0.12), xytext=(-f[0] + 10, 0.07), ha="left", fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.annotate("2 brake end\n%.0f m before apex" % abs(f[1]), (-f[1], 0.12), xytext=(60, 0.42 if f[2] > 0.7 else 0.84), ha="left", fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.axhline(f[2], color="#444", ls=":", lw=1)
        ax.text(60, f[2] + 0.03, "3 peak brake %.2f" % f[2], fontsize=9)
        ax.axhline(f[3], color="#888", ls=":", lw=1)
        ax.text(60, f[3] - 0.1, "4 mean brake while braking %.2f" % f[3], fontsize=9, color="#555")
        ax.set_title(f"{drv} (reference lap on the OCD car), Monza corner 1 (first chicane)")
        ax = axs[1][j]
        ax.axhline(0.5, color="#888", ls=":", lw=1)
        ax.axvline(f[4], color="#444", ls="--", lw=1)
        ax.annotate(f"5 throttle point: throttle passes 50 percent\n{f[4]:.0f} m after the apex", (f[4], 0.5), xytext=(f[4] + 15, 0.12), fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.set_xlabel("metres from the apex of the corner (0 = apex)")
    fig.suptitle("The style of a corner = five numbers read from the pedals, from 330 m before to 250 m after the apex", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "N1_the_five_corner_numbers.png")
    plt.close(fig)


# ---------------------------------------------------------------- N2
def fig_knobs(out):
    man = json.loads((REPO / "targets" / "manifest.json").read_text())
    knobs = list(man["attacker"]["knobs"].keys())
    lab = {"brake_intensity": "brake intensity\n(gentle <-> hard)", "trail_release": "trail release\n(abrupt <-> progressive)", "throttle_pickup": "throttle pick-up\n(patient <-> abrupt)", "steer_activity": "steering activity\n(calm <-> busy)",
           "apex_timing": "apex timing\n(early <-> late)", "width_use": "width use\n(central <-> full width)", "rotation": "rotation\n(understeer <-> oversteer)"}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 1]})
    y = np.arange(len(knobs))
    for k, drv in enumerate(("attacker", "smooth")):
        axs[0].barh(y + (k - 0.5) * 0.38, [man[drv]["knobs"][n] for n in knobs], 0.36, color=DRV[drv], label=drv)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([lab[n] for n in knobs], fontsize=9)
    axs[0].invert_yaxis()
    axs[0].axvline(0, color="k", lw=0.8)
    axs[0].set_xlim(-1.05, 1.05)
    axs[0].set_xlabel("setting of the driver model, -1 ... +1")
    axs[0].set_title("The seven style settings: the two drivers are opposite on all of them")
    axs[0].legend(loc="lower right")
    axs[1].bar(["attacker", "smooth"], [man["attacker"]["skill"], man["smooth"]["skill"]], color=[DRV["attacker"], DRV["smooth"]])
    axs[1].set_ylim(0, 1.05)
    axs[1].set_title("skill (grip use, consistency)")
    fig.tight_layout()
    fig.savefig(out / "N2_the_two_drivers_settings.png")
    plt.close(fig)


# ---------------------------------------------------------------- N3
def fig_reference_laps(out):
    fig, axs = plt.subplots(3, 1, figsize=(13, 8.4), sharex=True)
    for drv in ("attacker", "smooth"):
        r = ref_of(drv)
        axs[0].plot(r.s, r.v * 3.6, color=DRV[drv], lw=1.3, label=f"{drv} (lap {r.lap_time:.2f} s)")
        axs[1].plot(r.s, r.brk, color=DRV[drv], lw=1.0)
        axs[2].plot(r.s, r.thr, color=DRV[drv], lw=1.0)
    r = ref_of("attacker")
    for c in r.corners.itertuples():
        for ax in axs:
            ax.axvline(c.s_apex, color="#bbb", lw=0.6)
        axs[0].text(c.s_apex, 262, str(int(c.corner)), ha="center", fontsize=8, color="#555")
    axs[0].set_ylim(30, 275)
    axs[0].set_ylabel("speed (km/h)")
    axs[1].set_ylabel("brake pedal")
    axs[2].set_ylabel("throttle pedal")
    axs[2].set_xlabel("distance along the lap (m)   (grey lines = apexes of the corners, numbered)")
    axs[0].legend(loc="lower right")
    axs[0].set_title("The two reference laps (driver model on the measured OCD car): same lap time within 0.2 s, opposite pedals")
    fig.tight_layout()
    fig.savefig(out / "N3_the_two_reference_laps.png")
    plt.close(fig)


# ---------------------------------------------------------------- N4
def fig_reference_lines(out):
    geo = pd.read_csv(REPO / "data" / "tracks" / "monza_geometry.csv")
    refs = {d: ref_of(d) for d in DRV}
    r = refs["attacker"]
    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.6], height_ratios=[1.5, 1.0])
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax0.plot(geo.x_left, geo.y_left, color="#999", lw=0.8)
    ax0.plot(geo.x_right, geo.y_right, color="#999", lw=0.8)
    for d, rr in refs.items():
        ax0.plot(rr.xy[:, 0], rr.xy[:, 1], color=DRV[d], lw=1.2, label=d)
    for c in r.corners.itertuples():
        k = int(np.argmin(np.abs(r.s - c.s_apex)))
        ax0.text(r.xy[k, 0], r.xy[k, 1], str(int(c.corner)), fontsize=8, ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#888", lw=0.5))
    ax0.set_aspect("equal", adjustable="datalim")
    ax0.grid(False)
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_title("Monza with the two lines (they overlap at this scale; corner numbers of our detector)")
    ax0.legend(loc="lower left", fontsize=8)
    wl = np.interp(r.s, geo.s_geom, geo.width_left)
    wr = np.interp(r.s, geo.s_geom, geo.width_right)
    ax1.fill_between(r.s, -wr, wl, color="#eee", label="track width")
    for d, rr in refs.items():
        ax1.plot(rr.s, rr.n, color=DRV[d], lw=1.2, label=d)
    ax1.set_ylabel("metres from the centre line (+ left)")
    ax1.set_title("Where on the road each driver is, along the lap")
    ax1.legend(fontsize=8, loc="lower left")
    diff = refs["attacker"].n - refs["smooth"].n
    ax2.axhline(0, color="k", lw=0.8)
    ax2.fill_between(r.s, 0, diff, color="#bbbbbb", alpha=0.7)
    ax2.plot(r.s, diff, color="k", lw=0.9)
    for c in r.corners.itertuples():
        for ax in (ax1, ax2):
            ax.axvline(c.s_apex, color="#ccc", lw=0.6)
    ax2.set_ylabel("attacker minus smooth (m)")
    ax2.set_xlabel("distance along the lap (m)   (grey lines = apexes)")
    ax2.set_title("How far apart the two lines are (largest gaps: the start straight and the approach to the last corner, up to about 2 m)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "N4_the_two_reference_lines.png")
    plt.close(fig)
    pd.DataFrame(dict(s=r.s, attacker=refs["attacker"].n, smooth=refs["smooth"].n, difference=diff)).to_csv(out.parent / "reference_lines_lateral_position.csv", index=False)
    print("reference lines: mean |attacker - smooth| = %.2f m, max %.2f m" % (np.abs(diff).mean(), np.abs(diff).max()))


# ---------------------------------------------------------------- N5
def lap_of(a, step):
    return pd.read_csv(a["dir"] / "laps" / f"step_{int(step)}.csv")


def best_row(a):
    ok = a["ev"][a["ev"].ok]
    return ok.loc[ok.lap_time.idxmin()]


LINE_STATS = []


def fig_rl_lines(runs, out):
    fig, axs = plt.subplots(2, 2, figsize=(14, 7.4), sharex=True)
    for j, drv in enumerate(("attacker", "smooth")):
        r = ref_of(drv)
        A = {s: load_agent(runs, drv, s) for s in ("pure_bc2", "pure_bc3")}
        base = pd.read_csv(A["pure_bc2"]["dir"] / "laps" / "base_driver.csv")
        grid = np.arange(0, r.length, 5.0)
        lat0 = np.interp(grid, base.progress, base.lateral)
        axs[0][j].plot(r.s, r.n, color="#999", lw=1.0, ls=":", label="reference line (driver model)")
        axs[0][j].plot(grid, lat0, color="k", lw=1.2, label="original driver in OCD")
        for s, a in A.items():
            br = best_row(a)
            last = a["ev"][a["ev"].ok].iloc[-1]
            for df, lab, ls, lw in ((lap_of(a, br.step), f"{SPECLAB[s]}: best lap (step {int(br.step / 1000)}k)", "-", 1.1), (lap_of(a, last.step), f"{SPECLAB[s]}: last lap (step {int(last.step / 1000)}k)", "--", 1.0)):
                lat = np.interp(grid, df.progress, df.lateral)
                axs[0][j].plot(grid, lat, color=SPEC[s], ls=ls, lw=lw, alpha=0.9, label=lab)
                axs[1][j].plot(grid, lat - lat0, color=SPEC[s], ls=ls, lw=lw, alpha=0.9)
                dd = np.abs(lat - lat0)
                LINE_STATS.append(dict(driver=drv, agent=s, lap=lab.split(": ")[1], mean_abs_difference_m=float(dd.mean()), p95_m=float(np.percentile(dd, 95)), max_m=float(dd.max())))
        axs[0][j].set_title(f"{drv}: position across the track")
        axs[0][j].set_ylabel("metres from the centre line (+ left)")
        axs[1][j].axhline(0, color="k", lw=0.8)
        axs[1][j].set_ylabel("agent minus original driver (m)")
        axs[1][j].set_xlabel("distance along the lap (m)")
        axs[1][j].set_ylim(-4, 4)
    axs[0][0].legend(fontsize=7, loc="lower left", ncol=1)
    fig.suptitle("The lines the agents took, against the original driver's line: the best laps stay close to it, the last laps wander more (numbers in line_deviation_table.csv)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "N5_lines_taken_by_the_agents.png")
    plt.close(fig)
    pd.DataFrame(LINE_STATS).to_csv(out.parent / "line_deviation_table.csv", index=False)


# ---------------------------------------------------------------- N6
def base_stats(df):
    return dict(steer_activity=float(np.abs(np.diff(df.steer)).mean()), mean_brake=float(df.brake.mean()), brake_share=float((df.brake > 0.05).mean()), full_throttle_share=float((df.throttle > 0.95).mean()))


def fig_actions(runs, out):
    metrics = [("steer_activity", "steering activity (mean |change| per step)"), ("mean_brake", "mean brake pedal over the lap"), ("brake_share", "share of the lap with the brake on"), ("full_throttle_share", "share of the lap at full throttle")]
    fig, axs = plt.subplots(4, 2, figsize=(13, 11), sharex="col")
    for j, drv in enumerate(("attacker", "smooth")):
        for s in ("pure_bc2", "pure_bc3", "residual"):
            a = load_agent(runs, drv, s)
            e = a["ev"][a["ev"].ok]
            for i, (m, lab) in enumerate(metrics):
                axs[i][j].plot(e.step / 1000, e[m], "-o", ms=3, lw=1.1, color=SPEC[s], label=SPECLAB[s] if i == 0 else None)
        base = base_stats(pd.read_csv(runs / f"{drv}_pure_bc2" / "laps" / "base_driver.csv"))
        for i, (m, lab) in enumerate(metrics):
            axs[i][j].axhline(base[m], color="k", ls="--", lw=1.1, label="original driver in OCD" if i == 0 else None)
            axs[i][j].set_ylabel(lab, fontsize=8)
        axs[0][j].set_title(f"{drv}")
        axs[3][j].set_xlabel("training steps (thousands)")
    axs[0][0].legend(fontsize=7)
    fig.suptitle("Actions (steering, throttle, brake) summarised per lap: the agents keep the original driver's pedal use early, then the steering gets busier and the throttle stops reaching 100%", y=1.0, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "N6_action_statistics_over_training.png")
    plt.close(fig)


# ---------------------------------------------------------------- N7 / N8
def agent_deviation_series(a, ref):
    rows = []
    cdir = a["dir"] / "corners"
    for step in a["ev"][a["ev"].ok].step:
        f = cdir / f"step_{int(step)}.csv"
        if not f.is_file():
            continue
        c = pd.read_csv(f)
        M = np.array([[(c[(c.corner == k) & (c.feature == fe)].agent.iloc[0] - c[(c.corner == k) & (c.feature == fe)].reference.iloc[0]) for fe in FEATURES] for k in sorted(c.corner.unique())])
        rows.append((int(step), M))
    return rows


def fig_metric_deviation(runs, out):
    fig, axs = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)
    summary = []
    for i, drv in enumerate(("attacker", "smooth")):
        r = ref_of(drv)
        base = pd.read_csv(runs / f"{drv}_pure_bc2" / "laps" / "base_driver.csv")
        Mb = deviations(base, r)
        dev0 = np.abs(Mb).mean(axis=0) / SCALE
        for j, s in enumerate(("pure_bc2", "pure_bc3")):
            a = load_agent(runs, drv, s)
            ser = agent_deviation_series(a, r)
            steps = np.array([x[0] for x in ser])
            D = np.array([np.abs(x[1]).mean(axis=0) / SCALE for x in ser])           # steps x 5
            ax = axs[i][j]
            for k in range(5):
                ax.plot(steps / 1000, D[:, k], color=FEATCOL[k], lw=1.3, label=FEATLAB[k])
                ax.axhline(dev0[k], color=FEATCOL[k], ls=":", lw=0.9, alpha=0.8)
            ax.plot(steps / 1000, D.sum(axis=1), color="k", lw=1.8, label="style error (sum of the five)")
            ax.axhline(dev0.sum(), color="k", ls="--", lw=1.1, label="original driver (dotted = per number)")
            ax.set_title(f"{drv}, {SPECLAB[s]}")
            ax.set_ylim(0, 8)
            for step, Mx in ser:
                summary.append(dict(agent=a["name"], step=step, **{f"dev_{FEATURES[k]}_scaled": float(np.abs(Mx).mean(axis=0)[k] / SCALE[k]) for k in range(5)}, **{f"dev_{FEATURES[k]}_natural": float(np.abs(Mx).mean(axis=0)[k]) for k in range(5)},
                                    **{f"signed_{FEATURES[k]}_natural": float(Mx.mean(axis=0)[k]) for k in range(5)}))
    axs[0][0].legend(fontsize=7, ncol=2, loc="upper left")
    for ax in axs[1]:
        ax.set_xlabel("training steps (thousands)")
    for ax in axs[:, 0]:
        ax.set_ylabel("deviation from the driver style\n(1 = 20 m, or 0.25 / 0.20 of pedal)")
    fig.suptitle("How far each run is from the driver's style, metric by metric, over training (solid) and for the original driver in OCD (dotted/dashed)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "N7_deviation_from_the_style_per_metric_over_training.png")
    plt.close(fig)
    S = pd.DataFrame(summary)
    S.to_csv(out.parent / "style_deviation_per_evaluation.csv", index=False)
    return S


def fig_metric_summary(runs, S, out):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    table = []
    for ax, drv in zip(axs, ("attacker", "smooth")):
        r = ref_of(drv)
        base = pd.read_csv(runs / f"{drv}_pure_bc2" / "laps" / "base_driver.csv")
        Mb = deviations(base, r)
        d0 = np.abs(Mb).mean(axis=0)
        bars = [("original driver in OCD", d0, "k")]
        for s in ("pure_bc2", "pure_bc3"):
            a = load_agent(runs, drv, s)
            sub = S[S.agent == a["name"]]
            e = a["ev"][a["ev"].ok]
            if a["rec"] is not None and len(a["rec"]):
                step = int(a["rec"].loc[a["rec"].lap_time.idxmin()].step)
                tag = "best record"
            else:
                step = int(e.loc[e.style_error.idxmin()].step)
                tag = "lowest style error"
            best = sub[sub.step == step]
            bars.append((f"{SPECLAB[s]}: {tag} (step {step // 1000}k)", np.array([float(best[f"dev_{f}_natural"].iloc[0]) for f in FEATURES]), SPEC[s]))
            late = sub[sub.step > 300_000]
            bars.append((f"{SPECLAB[s]}: mean after 300k steps", np.array([float(late[f"dev_{f}_natural"].mean()) for f in FEATURES]), SPEC[s]))
        w = 0.8 / len(bars)
        for i, (lab, v, c) in enumerate(bars):
            ax.bar(np.arange(5) + (i - len(bars) / 2 + 0.5) * w, v / SCALE, w * 0.95, color=c, alpha=1.0 if "after 300k" not in lab and i > 0 else (0.45 if i > 0 else 1.0), label=lab)
            for k in range(5):
                table.append(dict(driver=drv, run=lab, metric=FEATURES[k], unit=UNIT[k], mean_abs_deviation=float(v[k]), scaled=float(v[k] / SCALE[k])))
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"{FEATLAB[k]}\n(1 = {SCALE[k]:g} {'m' if k in (0, 1, 4) else 'pedal'})" for k in range(5)], fontsize=8)
        ax.set_title(f"{drv}: average distance to the driver's style, per metric")
        ax.legend(fontsize=7, loc="upper left")
    axs[0].set_ylabel("mean absolute deviation over the corners (scaled units)")
    fig.suptitle("Per metric: the best checkpoints sit at the original driver's level; after 300k steps brake start, mean brake and throttle point drift furthest (smooth's peak brake moves closer to the reference)", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "N8_deviation_from_the_style_per_metric_summary.png")
    plt.close(fig)
    pd.DataFrame(table).to_csv(out.parent / "style_deviation_summary_table.csv", index=False)


# ---------------------------------------------------------------- N9
def fig_compare_two(runs, out):
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
    names = ("attacker", "smooth")
    w = 0.36
    for k, s in enumerate(("pure_bc2", "pure_bc3")):
        best, early, late, estyle, lstyle, recs = [], [], [], [], [], []
        for drv in names:
            a = load_agent(runs, drv, s)
            e = a["ev"][a["ev"].ok].copy()
            e["delta"] = e.lap_time - a["base"]["lap_time"]
            best.append(e.delta.min())
            early.append(e[e.step <= 300_000].delta.mean())
            late.append(e[e.step > 300_000].delta.mean())
            estyle.append(e[e.step <= 300_000].style_error.mean())
            lstyle.append(e[e.step > 300_000].style_error.mean())
            recs.append(0 if a["rec"] is None else len(a["rec"]))
        x = np.arange(2) + (k - 0.5) * w
        axs[0].bar(x, best, w * 0.95, color=SPEC[s], label=SPECLAB[s])
        for ax, e_, l_ in ((axs[1], early, late), (axs[2], estyle, lstyle)):
            ax.bar(x - w * 0.25, e_, w * 0.46, color=SPEC[s])
            ax.bar(x + w * 0.25, l_, w * 0.46, color=SPEC[s], alpha=0.4, hatch="//")
        axs[3].bar(x, recs, w * 0.95, color=SPEC[s])
    for ax, t in zip(axs, ("best lap against the original driver (s)\n(negative = faster)", "mean lap against the original driver (s)\nsolid: up to 300k steps, hatched: after", "mean style error\nsolid: up to 300k steps, hatched: after", "number of records\n(faster than the original, style kept)")):
        ax.set_xticks(range(2))
        ax.set_xticklabels(names)
        ax.set_title(t, fontsize=9)
        ax.axhline(0, color="k", lw=0.8)
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("The two RL variants head to head on each driver (one seed each): alike while anchored; after the pull faded the 5x-progress variant (bc3) degraded less, and the attacker bc3 found more records", y=1.03, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "N9_the_two_RL_variants_compared.png")
    plt.close(fig)


# ---------------------------------------------------------------- N10
def best_step(a):
    e = a["ev"][a["ev"].ok]
    if a["rec"] is not None and len(a["rec"]):
        return int(a["rec"].loc[a["rec"].lap_time.idxmin()].step)
    return int(e.loc[e.style_error.idxmin()].step)


def fig_two_drivers_stay_different(runs, out):
    """Do the two drivers' styles stay different in what the agents do? Mean over the corners of each number: references and the best RL checkpoints."""
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.9))
    rows = []
    for drv in ("attacker", "smooth"):
        r = ref_of(drv)
        ref_mean = np.mean([f for f in r.corner_ref.values()], axis=0)
        base = pd.read_csv(runs / f"{drv}_pure_bc2" / "laps" / "base_driver.csv")
        orig = np.mean([corner_features(base.progress.values, base.brake.values, base.throttle.values, float(r.corners[r.corners.corner == c].s_apex.iloc[0]), r.length) for c in r.corner_ref], axis=0)
        vals = [("reference", ref_mean, "#888888"), ("original driver in OCD", orig, "k")]
        for s in ("pure_bc2", "pure_bc3"):
            a = load_agent(runs, drv, s)
            st = best_step(a)
            c = pd.read_csv(a["dir"] / "corners" / f"step_{st}.csv")
            v = np.array([c[c.feature == f].agent.mean() for f in FEATURES])
            vals.append((f"{SPECLAB[s]} (step {st // 1000}k)", v, SPEC[s]))
        for k in range(5):
            for i, (lab, v, col) in enumerate(vals):
                axs[k].scatter(i + (0 if drv == "attacker" else 6), v[k], color=col, s=55, marker="o" if drv == "attacker" else "s", zorder=3)
        for lab, v, col in vals:
            rows.append(dict(driver=drv, run=lab, **{FEATURES[k]: float(v[k]) for k in range(5)}))
    for k in range(5):
        axs[k].set_title(f"{FEATLAB[k]} ({UNIT[k]})", fontsize=9)
        axs[k].set_xticks([2, 8])
        axs[k].set_xticklabels(["attacker", "smooth"])
        axs[k].axvline(5, color="#ccc", lw=0.8)
    axs[0].scatter([], [], color="#888888", label="reference lap")
    axs[0].scatter([], [], color="k", label="original driver in OCD")
    axs[0].scatter([], [], color=SPEC["pure_bc2"], label="RL bc2, best checkpoint")
    axs[0].scatter([], [], color=SPEC["pure_bc3"], label="RL bc3, best checkpoint")
    axs[0].legend(fontsize=7, loc="best")
    fig.suptitle("The two drivers stay different in the RL outputs: each number averaged over the corners, attacker (left of each panel) against smooth (right)", y=1.03, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "N10_the_two_drivers_stay_different.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out.parent / "style_numbers_of_the_best_checkpoints.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_definition(args.out)
    fig_knobs(args.out)
    fig_reference_laps(args.out)
    fig_reference_lines(args.out)
    fig_rl_lines(args.runs, args.out)
    fig_actions(args.runs, args.out)
    S = fig_metric_deviation(args.runs, args.out)
    fig_metric_summary(args.runs, S, args.out)
    fig_compare_two(args.runs, args.out)
    fig_two_drivers_stay_different(args.runs, args.out)
    print("done:", sorted(p.name for p in args.out.glob("N*.png")))


if __name__ == "__main__":
    main()
