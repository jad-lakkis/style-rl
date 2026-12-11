"""Assetto Corsa (AC) results of car v3 on Monza, up to 11 Dec 2026: does a driver trained in OCD drive in AC unchanged?
Input: ac_tests_2026-12-11.json (all game tests and the OCD label job of each exported policy, collected on the training PC). Output: PNG + PDF next to this file.
usage: python plot_ac_transfer.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.load(open(HERE / "ac_tests_2026-12-11.json"))
G, O = DATA["game"], DATA["ocd"]
EPS = 0.72
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
COL = {"attacker": "#0072B2", "wide": "#E69F00", "real_a": "#009E73"}
MRK = {"attacker": "o", "wide": "s", "real_a": "D"}
NAME = {"attacker": "A (Attacker)", "wide": "D (Wide)", "real_a": "E (Real A)"}
LETTER = {"attacker": "A", "wide": "D", "real_a": "E", "real_c": "F", "precise": "B", "smooth": "C"}
OWN = {"attacker": 93.92, "wide": 94.52, "real_a": 94.2}

# the policies taken from OCD and put in AC unchanged, in test order; label, driver, passed in AC
ZERO = [("attacker_v3", "A · first export", "attacker", True),
        ("attacker_v3_a2", "A · step 575k", "attacker", False),
        ("attacker_v3_z525", "A · step 525k", "attacker", False),
        ("real_a_v3", "E · style phase", "real_a", False),
        ("real_a_v3_probe075_s0k", "E · pedal limits 0.75", "real_a", True),
        ("wide_v3_pb05t09_s0k", "D · throttle 0.9", "wide", False),
        ("wide_v3_pb05t10_s0k", "D · throttle 1.0", "wide", True),
        ("wide_v3_pb05t09r09_s0k", "D · thr 0.9, release 0.9", "wide", False),
        ("wide_v3_pb05t09r08_s0k", "D · thr 0.9, release 0.8", "wide", False),
        ("wide_v3_pb05t095r09_s0k", "D · thr 0.95, release 0.9", "wide", True)]
BEST = {"attacker": "attacker_v3", "real_a": "real_a_v3_probe075_s0k", "wide": "wide_v3_pb05t095r09_s0k"}
TUNED = {"attacker": "attacker_v3_r1b"}           # the one AC fine-tune that was accepted

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 200})


def starts(name):
    """AC starts of a test; the two starts of 'D throttle 1.0' lost to a game stall come from its re-run."""
    s = [dict(x) for x in G[name]["starts"]]
    if name == "wide_v3_pb05t10_s0k":
        re = {x["tag"]: x for x in G[name + "_re"]["starts"]}
        s = [re[x["tag"]] if x["end"] == "runtime_error" and x["tag"] in re else x for x in s]
    return s


def other(x, drv):
    to = {k: v for k, v in (x.get("to") or {}).items() if k != drv}
    k = min(to, key=to.get)
    return to[k], k


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 1: lap 2 per start, OCD vs AC, for the three passing policies
fig, axs = plt.subplots(3, 1, figsize=(7.6, 4.6), sharex=True)
rng = np.random.default_rng(1)
for ax, drv in zip(axs, ("attacker", "wide", "real_a")):
    rows = [("OCD", [v for v, c in zip(O[BEST[drv]]["starts_lap2"], [s["clean"] for s in O[BEST[drv]]["starts"]]) if c and v], "open"),
            ("AC, unchanged", [s["lap2"] for s in starts(BEST[drv]) if s["clean"]], "fill")]
    if drv in TUNED:
        rows.append(("AC, fine-tuned", [s["lap2"] for s in starts(TUNED[drv]) if s["clean"]], "tuned"))
    for i, (lab, laps, kind) in enumerate(rows):
        y = -i + rng.uniform(-0.12, 0.12, len(laps))
        if kind == "open":
            ax.scatter(laps, y, s=26, marker=MRK[drv], facecolor="white", edgecolor=COL[drv], lw=1.2, zorder=3)
        elif kind == "fill":
            ax.scatter(laps, y, s=26, marker=MRK[drv], color=COL[drv], edgecolor="white", lw=0.6, zorder=3)
        else:
            ax.scatter(laps, y, s=30, marker="*", color=COL[drv], edgecolor="white", lw=0.4, zorder=3)
        ax.text(np.mean(laps) - 0.25, -i, "%s  %.2f s" % (lab, np.mean(laps)), ha="right", va="center", color=INK, fontsize=8)
    ax.axvline(OWN[drv], color=INK, lw=1.2)
    ax.text(OWN[drv] - 0.08, 0.35, "own lap\n%.2f s" % OWN[drv], ha="right", va="top", color=INK, fontsize=8)
    ax.set_yticks([]); ax.set_ylim(-len(rows) + 0.45, 0.5)
    ax.set_title(NAME[drv], loc="left", fontsize=9, color=INK, pad=2)
    ax.grid(axis="y", visible=False)
axs[-1].set_xlim(84.6, 95.0)
axs[-1].set_xlabel("lap 2 time (s), one dot per start")
fig.suptitle("Same weights in OCD and in AC: every start, default car", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "fig1_ac_laps_per_start")

# ---------------------------------------------------------------- figure 2: style per start, OCD vs AC
fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.0), sharex=True, sharey=True)
for ax, where in zip(axs, ("OCD", "AC")):
    t = np.linspace(0, 1.3, 2)
    ax.fill_between([0, EPS], [0, EPS], [1.3, 1.3], color="#0072B2", alpha=0.06, lw=0)
    ax.plot(t, t, color=MUTED, lw=0.8, ls=":")
    ax.axvline(EPS, color=MUTED, lw=1, ls="--")
    ax.text(0.23, 1.27, "passes: inside the zone and\nclosest to his own style", va="top", color=MUTED, fontsize=7.5)
    ax.text(1.0, 0.93, "closer to\nanother driver", ha="center", va="top", color=MUTED, fontsize=7.5, rotation=0)
    for name, lab, drv, ok in ZERO:
        src = O[name]["starts"] if where == "OCD" else starts(name)
        pts = [(x["D"], other(x, drv)[0]) for x in src if x.get("clean") and x.get("D") is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        if ok:
            ax.scatter(xs, ys, s=24, marker=MRK[drv], color=COL[drv], edgecolor="white", lw=0.5, zorder=3)
        else:
            ax.scatter(xs, ys, s=22, marker=MRK[drv], facecolor="white", edgecolor=COL[drv], lw=1.0, zorder=2)
    ax.set_xlim(0.2, 1.05); ax.set_ylim(0.2, 1.3)
    ax.set_title(where, loc="left", fontsize=9, color=INK)
    ax.set_xlabel("style distance to his own target")
axs[0].set_ylabel("style distance to the closest other driver")
h = [plt.Line2D([], [], ls="", marker=MRK[d], color=COL[d], label=NAME[d]) for d in ("attacker", "wide", "real_a")]
h += [plt.Line2D([], [], ls="", marker="o", color=MUTED, label="policy that passed in AC"),
      plt.Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=MUTED, label="policy that failed in AC")]
fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Style of every clean start, same weights in both simulators (zone radius 0.72)", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "fig2_ac_style_per_start")

# ---------------------------------------------------------------- figure 3: all ten policies taken from OCD, OCD lap -> AC lap and the verdict
order = [z for d in ("attacker", "wide", "real_a") for z in ZERO if z[2] == d]
fig, ax = plt.subplots(figsize=(9.0, 4.6))
ys = []
y = 0
prev = None
for name, lab, drv, ok in order:
    if prev and drv != prev:
        y -= 0.6
    prev = drv
    ys.append(y)
    o = O[name]
    ocd = np.mean([v for v, s in zip(o["starts_lap2"], o["starts"]) if s["clean"] and v])
    st = starts(name)
    clean = [s for s in st if s["clean"]]
    stalls = sum(s["end"] == "runtime_error" for s in st)
    ac = np.mean([s["lap2"] for s in clean]) if clean else None
    ax.scatter([ocd], [y], s=34, marker=MRK[drv], facecolor="white", edgecolor=COL[drv], lw=1.3, zorder=3)
    if ac is not None:
        ax.plot([ocd, ac], [y, y], color=COL[drv], lw=1.5, alpha=0.6, zorder=2)
        ax.scatter([ac], [y], s=34, marker=MRK[drv], color=COL[drv], edgecolor="white", lw=0.6, zorder=4)
    ax.scatter([OWN[drv]], [y], s=40, marker="|", color=INK, lw=1.4, zorder=3)
    ax.text(84.9, y, lab, ha="right", va="center", color=INK, fontsize=8)
    std = st[0]
    near = {}
    for s in clean:
        near[s["nearest"]] = near.get(s["nearest"], 0) + 1
    n_ok, n = len(clean), len(st) - stalls          # a start lost to a game stall is not counted
    tail = " (+1 game stall)" if stalls else ""
    if not clean:
        verdict = "fail  0/9 clean (off track)"
    elif ok:
        verdict = "PASS  %d/%d clean, style %.2f, all %s" % (n_ok, n, std["D"], LETTER[drv])
    elif n_ok < n:
        verdict = "fail  %d/%d clean (off track)" % (n_ok, n)
    else:
        others = ", ".join("%d %s" % (v, LETTER[k]) for k, v in sorted(near.items(), key=lambda kv: -kv[1]) if k != drv)
        verdict = "fail  %d/%d clean, style %.2f, looks like %s%s" % (n_ok, n, std["D"], others, tail)
    ax.text(95.15, y, verdict, ha="left", va="center", color=INK if ok else MUTED, fontsize=8, fontweight="bold" if ok else "normal")
    y -= 1
ax.set_yticks([]); ax.set_xlim(85.0, 95.1); ax.set_ylim(y + 0.4, 0.6)
ax.grid(axis="y", visible=False)
ax.set_xlabel("lap 2 time (s), mean over clean starts")
h = [plt.Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=MUTED, label="OCD (8 starts)"),
     plt.Line2D([], [], ls="", marker="o", color=MUTED, label="AC, weights unchanged (9 starts)"),
     plt.Line2D([], [], ls="", marker="|", color=INK, markersize=9, label="driver's own lap")]
ax.legend(handles=h, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.2))
ax.set_title("All ten OCD policies put in AC without any change", loc="left", fontsize=10, color=INK)
save(fig, "fig3_ac_all_ocd_policies")
print("written fig1-3 to", HERE)
