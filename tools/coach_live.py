"""Live coach: one short radio message for every place of the lap (each corner and each straight), written by an LLM and shown by the replay page when the driver's car gets there.

    python tools/coach_live.py DATA OUT --driver attacker [--provider openai --model gpt-6-luna] [--reference style|human|fast] [--who "..."] [--only T3 S1] [--dry-run]

DATA is the folder of tools/lap_compare.py (DATA/<driver>/lap_driver.csv, lap_keep.csv ...), OUT the folder of tools/lap_report.py (it reads OUT/coaching/coach_live_<driver>.json and shows each message when the
driver's car reaches its place).

How a message is made (prompt version live-4): coaching a DRIVER, not an engineer, so the data is first boiled down by fixed rules to a CARD per place: the ONE thing to change there (brake earlier or later, carry more
speed, back on the throttle sooner, stay flat out, keep the wheel still, or: keep it), at most one number (a distance in metres, and only when braking or throttle is the main point), and why it helps, in plain words.
The LLM only turns the card into one or two spoken sentences. Nothing else is shown to it: it cannot flood the driver with speeds, percentages and pedal values, and it cannot invent a number.
The check before a message is kept: no digit may appear in it except the number of the card (and the place name), and it must be short; a message that fails is asked for again (at most twice, with the reason).
The key stays in the environment (OPENAI_API_KEY or ANTHROPIC_API_KEY) and is never written anywhere.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import coach_brief as cb  # noqa: E402
import coach_llm as cl  # noqa: E402
from lap_compare import sectors  # noqa: E402
from lap_report import load, sector_table  # noqa: E402

PROMPT_VERSION = "live-4"
CORNER_NAMES = {1: "Rettifilo chicane", 2: "Rettifilo chicane", 3: "Roggia chicane", 4: "Roggia chicane", 5: "Lesmo 1", 6: "Lesmo 2", 7: "Ascari chicane", 8: "Ascari chicane", 9: "Ascari chicane",
                10: "Parabolica"}
STRAIGHT_NAMES = {"S0": "Main straight", "S1": "Curva Grande", "S2": "Straight to Ascari", "S3": "Back straight", "S4": "Run to the line"}
ZONE_NAMES = {"C1": "the Rettifilo chicane", "C2": "Roggia and the two Lesmos", "C3": "the Ascari chicane", "C4": "the Parabolica"}
MAX_WORDS = {"place": 32, "briefing": 50, "debrief": 70}

LIVE_SYSTEM = """You are the driving coach of {who}. You talk to him on the radio while he drives. He is a driver, not an engineer: speak the way a good coach speaks to a driver in the car.
{style}
For every place he reaches you get a CARD: what the data says he should change there. Turn the card into the radio message. The card is all you know about this place.

HOW YOU SPEAK
- At most {words} words, one or two short sentences. One main thing only.
- Plain driver words: brake, lift, throttle, flat out, carry speed, turn in, apex, exit, smooth, patient, brave. Start with the place ("Roggia:", "Lesmo:") or with the action. Talk to him: "you".
- Say what to do first, then why it helps him, using the plain-words reasons of the card ("so you carry more speed through the middle", "so you are on the power sooner").
- The card may have one number (a distance in metres). Say it once, exactly as written, with "metres". If the card has no number, use no number at all: no digits anywhere (no speeds, no seconds, no percentages, no pedal values).
- If the card says KEEP: tell him he is already quick here and to keep doing exactly that. One short sentence.
- If the card says what not to copy, tell him plainly to stay calm and smooth there.
- If the card says the place is "big", you may say this is where the lap is won; if "small", keep it short and light.
- Never mention anything that is not on the card: no other corners, no causes, no numbers. No lists, no headings, no emojis, no exclamation marks, no praise filler. Calm, direct, positive.

ANSWER FORMAT
Reply with one JSON object and nothing else: {{"headline": "<2 to 4 words that name the thing to do, such as 'Brake later' or 'Keep it'>", "say": "<the radio message>"}}"""

MAX_WORDS_DETAIL = {"place": 120, "briefing": 90, "debrief": 130}
LIVE_SYSTEM_DETAIL = """You are the driving coach of {who}. You talk to him on the radio while he drives. He is a driver who wants exact numbers: give him every number on the card.
{style}
For every place he reaches you get a CARD: the time he loses there, the ONE main thing to change, and the measured numbers of the place for his lap ("you") and for the faster reference lap ("reference"), with the difference. The card is all you know about this place.

HOW YOU SPEAK
- At most {words} words, three to five short sentences. Start with the place ("Roggia:", "Lesmo 1:"). Every "difference" on the card is what the REFERENCE does compared with him; turn it into what HE should do (reference brakes 65 metres later = "brake 65 metres later").
- First the main thing with its numbers: what he does now, what the reference does, and the difference (for example "brake at 121 metres before the apex instead of 186, that is 65 metres later").
- Then the other numbers of the card that differ, each with its unit: braking distance, peak brake pedal in %, speed at the braking point, minimum speed, where he is back on the throttle, exit speed, distance to the inside at the apex, and the time he loses here in seconds.
- Use only numbers written on the card, exactly as written (no rounding, no new numbers, no conversions), always with the unit (metres, km/h, %, seconds).
- If the card says KEEP, tell him he is quick here, give the card's numbers that show it, and tell him to keep it.
- If a number is "the same", you may leave it out. No lists, no headings, no emojis, no exclamation marks. Calm, direct, precise.

ANSWER FORMAT
Reply with one JSON object and nothing else: {{"headline": "<2 to 4 words that name the main thing, such as 'Brake later' or 'Keep it'>", "say": "<the radio message>"}}"""

MAX_WORDS_FORMAL = {"place": 75, "briefing": 70, "debrief": 100}
LIVE_SYSTEM_FORMAL = """You are the performance coach of {who}. You address the driver during the lap, in a formal and precise register suitable for a written report.
{style}
For every place he reaches you get a CARD: the time lost there, the ONE main change, and the measured numbers of the place for his lap ("you") and for the faster reference lap that stays inside his driving style ("reference"), with the difference. The card is all you know about this place.

REGISTER
- At most {words} words, two to four complete sentences. Begin with the place as the card names it ("Turn 1, Rettifilo chicane:", "Curva Grande:"); never use codes such as T1 or S1, never mention "the card".
- First the main change, stated as an instruction with its numbers: his value, the reference value and the difference ("Initiate braking 121 m before the apex instead of 186 m, i.e. 65 m later."). Every "difference" on the card is what the REFERENCE does compared with him; state it as what HE should do.
- Then the time lost at this place and at most two further numbers from the card that support the change (for example minimum speed or exit speed).
- Use only numbers written on the card, exactly as written, always with the unit (m, km/h, %, s). No rounding, no new numbers, no conversions.
- Technical but plain terms: braking point, braking distance, minimum speed, throttle application, exit speed, apex. No colloquialisms, no exclamation marks, no emojis, no lists, no praise.
- If the card says KEEP, state that his execution here matches or exceeds the reference, give the card's supporting numbers, and advise him to maintain it.

ANSWER FORMAT
Reply with one JSON object and nothing else: {{"headline": "<2 to 5 words naming the main change, such as 'Later braking point' or 'Maintain execution'>", "say": "<the message>"}}"""

TASKS = {"place": "Here is the card for the place he is at now. Write the radio message.",
         "briefing": "The lap is about to start. Here is the card for the briefing. Write what you tell him before he goes: where the time is and how you will work, in at most {words} words.",
         "debrief": "The lap is over. Here is the card for the debrief. Write what you tell him now: the things to work on next lap, in order, at most {words} words."}


# ---------------------------------------------------------------------------------------------------- places
def build_places(corners, segs, cf, L):
    """The places in lap order with the stations a..b where each message is shown. A corner from the start of its braking zone (the earlier of the two laps, plus 20 m; at least 100 m before the apex, 170 m when
    the data has no braking for it) to the start of the next place; a straight from the start of its sector to the start of the next place."""
    starts, prev_apex = [], -1e9
    for c in corners.itertuples():
        n, apex = int(c.corner), float(c.s_apex)
        leads = [cf[k][n]["brake_start_m"] for k in ("driver", "keep")]
        leads = [x for x in leads if not np.isnan(x)]
        lead = max(max(leads) + 20.0, 100.0) if leads else 170.0
        starts.append((max(apex - lead, prev_apex + 15.0), "corner", f"T{n}", n))
        prev_apex = apex
    for nm, kind, lo, hi in segs:
        if kind == "straight":
            starts.append((float(lo), "straight", nm, nm))
    starts.sort(key=lambda x: x[0])
    zones = [(nm, lo, hi) for nm, kind, lo, hi in segs if kind == "corners"]
    places = []
    for i, (a, kind, pid, ref) in enumerate(starts):
        b = starts[i + 1][0] if i + 1 < len(starts) else L
        pl = {"id": pid, "kind": kind, "a": round(a), "b": round(b)}
        if kind == "corner":
            apex = float(corners.loc[corners.corner == ref, "s_apex"].iloc[0])
            z = next((nm for nm, lo, hi in zones if lo - 150 <= apex <= hi), "")
            pl.update(label=f"T{ref} {CORNER_NAMES.get(ref, '')}".strip(), zone=z, corner=ref, apex=round(apex), name=CORNER_NAMES.get(ref, ""))
        else:
            nxt = starts[i + 1] if i + 1 < len(starts) else None
            pl.update(label=f"Straight {pid}", zone=pid, next_corner=nxt[3] if nxt and nxt[1] == "corner" else None, name="")
        places.append(pl)
    return places


# ---------------------------------------------------------------------------------------------------- the cards: what matters at a place, by fixed rules
def importance(share):
    return "big" if share >= 0.25 else "medium" if share >= 0.10 else "small"


def finish_card(card, acts):
    """acts: (rank, code, plain text, number or None, text with the number). The first one is the main thing (with its number); up to two more follow without numbers."""
    acts = sorted(acts, key=lambda a: a[0])
    if not acts:
        card.update(keep=True, main=None, number=None, also=[])
        return card
    main = acts[0]
    card.update(keep=False, main=main[4] if main[3] else main[2], number=main[3], also=[a[2] for a in acts[1:3]])
    return card


def corner_card(pl, f0, f1, share):
    """The driver (f0) against the reference (f1) at one corner."""
    acts, why = [], []
    s0, s1 = f0["brake_start_m"], f1["brake_start_m"]
    b0, b1 = not np.isnan(s0), not np.isnan(s1)
    if b0 and b1 and abs(s1 - s0) >= 8:
        d = int(round(abs(s1 - s0)))
        word = "earlier" if s1 > s0 else "later"
        acts.append((1, "brake_point", f"brake {word}", str(d), f"brake {d} metres {word}"))
    elif b1 and not b0:
        acts.append((1, "brake_needed", "use the brake for this corner", None, None))
    elif b0 and not b1:
        acts.append((1, "lift_only", "no brake needed here, just lift", None, None))
    if b0 and b1 and abs(f1["brake_peak"] - f0["brake_peak"]) >= 0.15:
        acts.append((3, "pressure", "brake harder" if f1["brake_peak"] > f0["brake_peak"] else "brake more gently", None, None))
    dv = f1["min_speed_ms"] - f0["min_speed_ms"]
    de = f1["exit_speed_ms"] - f0["exit_speed_ms"]
    if dv >= 1.5:
        acts.append((2, "speed", "carry more speed through the middle of the corner", None, None))
        why.append("you carry more speed through the middle")
    elif dv <= -1.5 and de >= 1.5:
        acts.append((2, "exit", "give up a little speed in the middle to get a better exit", None, None))
    t0, t1 = f0["throttle_back_m"], f1["throttle_back_m"]
    if not (np.isnan(t0) or np.isnan(t1)):
        dt = t0 - t1
        if dt >= 15:
            n = int(round(dt))
            acts.append((4, "throttle", "be back on the throttle sooner", str(n), f"be back on the throttle {n} metres sooner"))
            why.append("you are on the power sooner")
        elif dt <= -15:
            acts.append((4, "patient", "be patient with the throttle", None, None))
    if de >= 1.5:
        why.append("you are faster onto the next straight")
    dl = f1["line_to_inside_m"] - f0["line_to_inside_m"]
    if abs(dl) >= 0.4:
        acts.append((5, "line", "take the apex closer to the inside" if dl > 0 else "take the apex a little wider", None, None))
    card = {"place": pl["id"], "name": pl.get("name", ""), "type": "corner", "importance": importance(share), "so_that": why[:2]}
    return finish_card(card, acts)


def straight_card(pl, f0, f1, share):
    acts, avoid, why = [], None, []
    if f0 and f1:
        if f1["full_share"] - f0["full_share"] >= 0.15:
            acts.append((1, "flat", "stay flat out for more of the straight", None, None))
            why.append("you carry more speed down the straight")
        if f1["v_in"] - f0["v_in"] >= 2.0:
            acts.append((2, "exit_speed", "carry more speed out of the last corner onto the straight", None, None))
        if f1["v_top"] - f0["v_top"] >= 1.5:
            acts.append((3, "top", "keep it flat to the very end of the straight", None, None))
        if f0["steer_moves_per_km"] - f1["steer_moves_per_km"] >= 8:
            acts.append((4, "wheel", "keep the wheel still on the straight", None, None))
        elif f1["steer_moves_per_km"] - f0["steer_moves_per_km"] >= 8:
            avoid = "the reference moves the wheel a lot here: do not copy that, stay calm and smooth"
    card = {"place": pl["id"], "name": pl.get("name", ""), "type": "straight", "importance": importance(share), "so_that": why[:1]}
    card = finish_card(card, acts)
    if avoid:
        card["do_not_copy"] = avoid
    return card


# ---------------------------------------------------------------------------------------------------- detailed cards (--detail): every measured number of the place, for both laps
def _fmt(x, nd=0):
    return f"{x:.{nd}f}" if nd else str(int(round(x)))


def _diff(you, ref, more="more", less="less", nd=0, verb=""):
    """The difference as the reference's side of it, from the rounded numbers (so the numbers add up): 'reference 10 more'."""
    ry, rr = round(you, nd), round(ref, nd)
    d = round(rr - ry, nd)
    if d == 0:
        return "the same"
    return f"reference {verb + ' ' if verb else ''}{_fmt(abs(d), nd)} {more if d > 0 else less}"


def place_time_lost(laps, a, b):
    """Seconds the driver loses (+) or gains (-) against the reference between stations a and b."""
    def t_at(df, s):
        return float(np.interp(s, df.progress.to_numpy(float), df.t.to_numpy(float)))
    return (t_at(laps["driver"], b) - t_at(laps["driver"], a)) - (t_at(laps["keep"], b) - t_at(laps["keep"], a))


def detail_corner(pl, f0, f1, laps):
    """All numbers of a corner for the driver ('you') and the reference: braking point, peak brake pedal, speed when the brake goes on, braking distance,
    minimum speed, back on the throttle, exit speed, distance to the inside at the apex. Speeds in km/h, pedal in %, distances in metres; every difference is
    written from the reference's side and computed from the rounded numbers."""
    apex = float(pl["apex"])
    v_at = lambda df, s: 3.6 * float(np.interp(s, df.progress.to_numpy(float), df.speed.to_numpy(float)))      # noqa: E731
    n = {}
    s0, s1 = f0["brake_start_m"], f1["brake_start_m"]
    if not (np.isnan(s0) and np.isnan(s1)):
        if np.isnan(s1):
            dtxt = "reference does not brake here"
        elif np.isnan(s0):
            dtxt = "reference brakes here, you do not"
        else:
            dtxt = _diff(s0, s1, "metres earlier", "metres later", verb="brakes")
        n["braking point, metres before the apex"] = {"you": "no braking" if np.isnan(s0) else _fmt(s0), "reference": "no braking" if np.isnan(s1) else _fmt(s1), "difference": dtxt}
        b0, b1 = (0.0 if np.isnan(x) else 100 * x for x in (f0["brake_peak"], f1["brake_peak"]))
        n["peak brake pedal, %"] = {"you": _fmt(b0), "reference": _fmt(b1), "difference": _diff(b0, b1, "% more", "% less")}
        if not np.isnan(s0) and not np.isnan(s1):
            v0, v1 = v_at(laps["driver"], apex - s0), v_at(laps["keep"], apex - s1)
            n["speed when the brake goes on, km/h"] = {"you": _fmt(v0), "reference": _fmt(v1), "difference": _diff(v0, v1, "km/h faster", "km/h slower")}
            n["braking distance, metres"] = {"you": _fmt(f0["brake_length_m"]), "reference": _fmt(f1["brake_length_m"]),
                                             "difference": _diff(f0["brake_length_m"], f1["brake_length_m"], "metres longer", "metres shorter")}
    m0, m1 = 3.6 * f0["min_speed_ms"], 3.6 * f1["min_speed_ms"]
    n["minimum speed, km/h"] = {"you": _fmt(m0), "reference": _fmt(m1), "difference": _diff(m0, m1, "km/h faster", "km/h slower")}
    t0, t1 = f0["throttle_back_m"], f1["throttle_back_m"]
    if not (np.isnan(t0) or np.isnan(t1)):
        rel = lambda x: f"{_fmt(abs(x))} metres {'after' if round(x) >= 0 else 'before'} the apex"      # noqa: E731
        n["back on the throttle"] = {"you": rel(t0), "reference": rel(t1), "difference": _diff(t0, t1, "metres later", "metres sooner", verb="is on the throttle")}
    e0, e1 = 3.6 * f0["exit_speed_ms"], 3.6 * f1["exit_speed_ms"]
    n["exit speed 80 metres after the apex, km/h"] = {"you": _fmt(e0), "reference": _fmt(e1), "difference": _diff(e0, e1, "km/h faster", "km/h slower")}
    l0, l1 = abs(f0["line_to_inside_m"]), abs(f1["line_to_inside_m"])
    n["distance to the inside at the apex, metres"] = {"you": _fmt(l0, 1), "reference": _fmt(l1, 1), "difference": _diff(l0, l1, "metres wider", "metres closer", nd=1)}
    return n


def detail_straight(f0, f1):
    n = {}
    if f0 and f1:
        n["speed onto the straight, km/h"] = {"you": _fmt(3.6 * f0["v_in"]), "reference": _fmt(3.6 * f1["v_in"]), "difference": _diff(3.6 * f0["v_in"], 3.6 * f1["v_in"], "km/h faster", "km/h slower")}
        n["top speed, km/h"] = {"you": _fmt(3.6 * f0["v_top"]), "reference": _fmt(3.6 * f1["v_top"]), "difference": _diff(3.6 * f0["v_top"], 3.6 * f1["v_top"], "km/h faster", "km/h slower")}
        n["full throttle, % of the straight"] = {"you": _fmt(100 * f0["full_share"]), "reference": _fmt(100 * f1["full_share"]),
                                                 "difference": _diff(100 * f0["full_share"], 100 * f1["full_share"], "% more", "% less")}
    return n


def card_numbers(card):
    """Every number written on a detailed card (the only numbers a message may contain)."""
    return re.findall(r"\d+(?:\.\d+)?", json.dumps({k: v for k, v in card.items() if k not in ("place", "name")}))


def merge_same(cards):
    """Consecutive corners of one chicane that get the same card are one place ('T7-T9 Ascari chicane'): one message instead of three equal ones."""
    keys = ("main", "number", "also", "so_that", "importance", "keep", "do_not_copy")
    out = []
    for pl, c in cards:
        if out and pl["kind"] == "corner" and out[-1][0]["kind"] == "corner" and pl.get("name") and out[-1][0].get("name") == pl["name"] and all(out[-1][1].get(k) == c.get(k) for k in keys):
            p0 = out[-1][0]
            p0["b"], p0["corner_last"] = pl["b"], pl["corner"]
            p0["label"] = f"T{p0['corner']}-T{pl['corner']} {pl['name']}"
            out[-1][1]["place"] = f"T{p0['corner']} to T{pl['corner']}"
            continue
        out.append((pl, c))
    return out


HOW_WE_WORK = {   # the briefing's line on how we work, by what the reference lap is
    "fast": "we go place by place, one thing at a time; the reference lap is faster, but its busy steering is not to be copied",
    "human": "we go place by place, one thing at a time; the reference lap is faster and its hands and feet stay within what real drivers do",
    "feet": "we go place by place, one thing at a time; the reference lap is faster, its hands stay within what real drivers do and its pedal limits are taken from your own driving",
    "style": "we go place by place, one thing at a time; the reference lap is faster and keeps your style",
}


def zone_shares(sec, gap):
    """Each sector's share of the lap time the reference gains."""
    return {r.sector: max(-r.keep_vs_driver, 0.0) / max(gap, 1e-9) for r in sec.itertuples()}


def briefing_card(t0, t1, sec, reference="fast"):
    zs = sec[sec.kind == "corners"].copy()
    zs["gain"] = -zs.keep_vs_driver
    top = []
    for r in zs.sort_values("gain", ascending=False).head(2).itertuples():
        top.append(ZONE_NAMES.get(r.sector.split()[0], r.sector))
    gap = f"{t0 - t1:.1f}"
    return {"place": "before the lap", "type": "briefing", "gap_in_seconds": gap, "most_of_the_time_is_in": top,
            "how_we_work": HOW_WE_WORK.get(reference, HOW_WE_WORK["fast"])}, [gap]


def debrief_card(places_cards, shares):
    """The (at most three) places in different zones with the biggest gain that have something to change, with the main thing at each."""
    cand = sorted([(shares.get(pl["zone"], 0.0), pl, c) for pl, c in places_cards if not c["keep"] and c["importance"] != "small"], key=lambda x: -x[0])
    items, nums, seen = [], [], set()
    for sh, pl, c in cand:
        if pl["zone"] in seen:
            continue
        seen.add(pl["zone"])
        items.append({"where": pl["label"], "do": c["main"]})
        if c["number"]:
            nums.append(c["number"])
        if len(items) == 3:
            break
    return {"place": "after the lap", "type": "debrief", "work_on_next_lap_in_this_order": items, "also": "keep everything else as it is"}, nums


# ---------------------------------------------------------------------------------------------------- asking the model, and the check
LABEL = re.compile(r"\b[TCS]\d+(?:\s*(?:-|to|and)\s*[TC]?\d+)?\b")


def digits_in(text):
    """The numbers in a message, not counting place names (T3, S1, T3 to T6, Lesmo 1)."""
    text = re.sub(r"\bTurns?\s*\d+(?:\s*(?:-|to|and)\s*\d+)?", " ", text)
    return re.findall(r"\d+(?:\.\d+)?", LABEL.sub(" ", re.sub(r"Lesmo\s*[12]", "Lesmo", text)))


INSTEAD = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|km/h|metres|m)?(?:\s+before the apex|\s+after the apex)?\s+instead of\s+(\d+(?:\.\d+)?)")


def reversed_pairs(text, card):
    """'A instead of B' must give the reference's number first (the target) and his own second; returns the pairs said the wrong way round."""
    pairs = set()
    for v in (card or {}).get("numbers", {}).values():
        a, b = re.findall(r"\d+(?:\.\d+)?", str(v.get("you", ""))), re.findall(r"\d+(?:\.\d+)?", str(v.get("reference", "")))
        if a and b and Decimal(a[0]) != Decimal(b[0]):
            pairs.add((Decimal(a[0]), Decimal(b[0])))
    return [f"{x} instead of {y}" for x, y in INSTEAD.findall(text) if (Decimal(x), Decimal(y)) in pairs]


def check_message(text, allowed, max_words, card=None):
    toks = digits_in(text)
    allow = {Decimal(a) for a in allowed}
    bad = [t for t in toks if Decimal(t) not in allow]
    words = cl.word_count(text)
    rev = reversed_pairs(text, card)
    return {"ok": not bad and not rev and words <= max_words, "numbers": {"quoted": len(toks), "exact": len(toks) - len(bad), "rounded": [], "not_in_brief": bad},
            "reversed": rev, "words": words, "word_limit": max_words, "words_ok": words <= max_words, "other_corner_numbers": [], "off_place_corners": []}


def parse_reply(text):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    m = re.search(r"\{.*\}", t, re.S)
    for cand in (t, m.group(0) if m else None):
        if not cand:
            continue
        try:
            j = json.loads(cand)
            return str(j.get("headline", "")).strip(), str(j.get("say", "")).strip()
        except (ValueError, AttributeError):
            continue
    return "", t


def ask_card(provider, model, system, kind, card, allowed, max_words, tries=3):
    """One checked message: asks, checks, and asks again with the reason when the check fails (at most tries - 1 times). Returns the best attempt."""
    base = f"{TASKS[kind].format(words=max_words)}\n\nCARD:\n{json.dumps(card, indent=1)}"
    best, extra, tot = None, "", {"input_tokens": 0, "output_tokens": 0}
    for attempt in range(1, tries + 1):
        inp = base + extra
        r = cl.complete(provider, system, inp, model)
        for k in tot:
            tot[k] += r["usage"][k]
        headline, say = parse_reply(r["text"])
        res = check_message(say, allowed, max_words, card)
        bad = len(res["numbers"]["not_in_brief"]) + len(res.get("reversed", [])) + (0 if res["words_ok"] else 1)
        cand = {"headline": headline, "text": say, "checks": res, "attempts": attempt, "model": r.get("model"), "request_id": r.get("id"), "input": inp}     # input = the exact user message of this attempt
        if best is None or bad < best[0]:
            best = (bad, cand)
        if res["ok"]:
            break
        why = []
        if res["numbers"]["not_in_brief"]:
            why.append("it contains numbers that are not on the card: " + ", ".join(res["numbers"]["not_in_brief"]) + " (use only the card's number, or none)")
        if res.get("reversed"):
            why.append("these are the wrong way round: " + "; ".join(res["reversed"]) + " (say the reference number first and his own second: 'the reference number instead of his')")
        if not res["words_ok"]:
            why.append(f"it has {res['words']} words, the limit is {max_words}")
        extra = "\n\nYour previous answer was rejected: " + "; ".join(why) + ". Write it again in the same JSON format."
    cand = best[1]
    cand["tokens"] = tot
    return cand


def system_text(who, style, words):
    return LIVE_SYSTEM.format(who=who, style=style, words=words)


def driver_style(driver, who_arg):
    if who_arg:
        return who_arg
    m = json.loads((ROOT / "targets" / "manifest.json").read_text(encoding="utf-8")).get(driver, {})
    desc = m.get("description", "")
    if desc:
        return f"He is the {driver} driver: {desc[0].lower() + desc[1:].rstrip('. ')}. Coach him to be quicker as the driver he is; never ask him to become a different driver."
    return f"He is the {driver} driver."


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--driver", default="attacker")
    ap.add_argument("--who", default=None, help="one or two sentences about the driver's style (default: from targets/manifest.json)")
    ap.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--reference", default="style", choices=sorted(cb.REFERENCE))
    ap.add_argument("--only", nargs="+", default=None, help="only these places (T3, S1, briefing, debrief)")
    ap.add_argument("--dry-run", action="store_true", help="print the cards and the system text and stop (nothing is sent)")
    ap.add_argument("--detail", action="store_true", help="detailed coaching (prompt live-5-detail): every measured number of each place for both laps, longer messages")
    ap.add_argument("--formal", action="store_true", help="formal register for reports and figures (implies --detail): instruction with its numbers, the time lost and at most two supporting numbers, at most 75 words")
    a = ap.parse_args(argv)
    if a.formal:
        a.detail = True
    laps, info, sn = load(a.data / a.driver)
    corners = pd.read_csv(ROOT / "data" / "monza_corners.csv")
    L = min(float(df.progress.iloc[-1]) for df in laps.values())
    segs = sectors(L)
    cf = {k: cb.corner_facts(laps[k], corners) for k in cb.TWO}
    sec = sector_table(laps, segs)
    t0, t1 = info["driver"]["lap_time"], info["keep"]["lap_time"]
    shares = zone_shares(sec, t0 - t1)
    places = build_places(corners, segs, cf, L)
    cards = []
    for pl in places:
        if pl["kind"] == "corner":
            cards.append((pl, corner_card(pl, cf["driver"][pl["corner"]], cf["keep"][pl["corner"]], shares.get(pl["zone"], 0.0))))
        else:
            r = sec[sec.sector == pl["id"]].iloc[0]
            cards.append((pl, straight_card(pl, cb.straight_facts(laps["driver"], r.from_m, r.to_m), cb.straight_facts(laps["keep"], r.from_m, r.to_m), shares.get(pl["id"], 0.0))))
    lost = {}
    if a.detail:                                          # every corner its own message, with all its numbers and the time lost there
        for pl, c in cards:
            x = place_time_lost(laps, pl["a"], pl["b"])
            c["time_here"] = f"you lose {x:.2f} seconds here" if x >= 0.005 else (f"you gain {-x:.2f} seconds here" if x <= -0.005 else "the same time here")
            lost[pl["id"]] = x
            if a.formal and x <= -0.05:                    # he is already quicker here than the reference: the formal coach tells him to maintain it, with the numbers that show it
                c.update({"keep": True, "main": None, "number": None, "also": [], "so_that": []})
            if pl["kind"] == "corner":
                c["numbers"] = detail_corner(pl, cf["driver"][pl["corner"]], cf["keep"][pl["corner"]], laps)
                f0, f1 = cf["driver"][pl["corner"]], cf["keep"][pl["corner"]]           # the main line from the rounded numbers, so it matches them
                if c.get("number") and c["main"].startswith("brake ") and not (np.isnan(f0["brake_start_m"]) or np.isnan(f1["brake_start_m"])):
                    d = round(f0["brake_start_m"]) - round(f1["brake_start_m"])
                    c["main"], c["number"] = f"brake {abs(d)} metres {'later' if d > 0 else 'earlier'}", str(abs(d))
                elif c.get("number") and c["main"].startswith("be back on the throttle"):
                    d = round(f0["throttle_back_m"]) - round(f1["throttle_back_m"])
                    c["main"], c["number"] = f"be back on the throttle {abs(d)} metres sooner", str(abs(d))
            else:
                r = sec[sec.sector == pl["id"]].iloc[0]
                c["numbers"] = detail_straight(cb.straight_facts(laps["driver"], r.from_m, r.to_m), cb.straight_facts(laps["keep"], r.from_m, r.to_m))
    else:
        cards = merge_same(cards)
    if a.formal:
        for pl, c in cards:
            if pl["kind"] == "straight":
                pl["label"] = STRAIGHT_NAMES.get(pl["id"], pl["label"])
                c["name"] = pl["label"]
                if c["keep"] and lost.get(pl["id"], 0.0) >= 0.05:          # no KEEP where he loses time: the straight's own main thing
                    v = c.get("numbers", {}).get("speed onto the straight, km/h", {})
                    try:
                        slower_in = float(v.get("reference", "nan")) > float(v.get("you", "nan"))
                    except ValueError:
                        slower_in = False
                    c.update({"keep": False, "main": "carry more speed out of the last corner onto the straight" if slower_in else "stay flat out for more of the straight", "number": None})
            else:
                pl["label"] = f"Turn {pl['corner']} {pl.get('name', '')}".strip()
                c["place"] = pl["label"]
    bcard, bnums = briefing_card(t0, t1, sec, a.reference)
    dcard, dnums = debrief_card(cards, shares)
    if a.detail:
        bcard["seconds_lost_by_part"] = {(ZONE_NAMES.get(r.sector.split()[0], r.sector) if r.kind == "corners" else f"straight {r.sector}"): f"{-r.keep_vs_driver:.2f}"
                                         for r in sec.itertuples() if -r.keep_vs_driver >= 0.005}
        if a.formal:                                     # the debrief in order of the time lost at the place
            top = sorted([(lost.get(pl["id"], 0.0), pl, c) for pl, c in cards if not c["keep"] and lost.get(pl["id"], 0.0) >= 0.05], key=lambda r: -r[0])[:3]
            dcard["work_on_next_lap_in_this_order"] = [{"where": pl["label"], "do": c["main"]} for _, pl, c in top]
        by_label = {pl["label"]: c for pl, c in cards}
        for it in dcard["work_on_next_lap_in_this_order"]:
            c = by_label.get(it["where"], {})
            it["time_here"] = c.get("time_here", "")
            key = next((k for k in ("braking point, metres before the apex", "minimum speed, km/h") if k in c.get("numbers", {})), None)
            if key:
                it[key] = c["numbers"][key]
        bnums, dnums = card_numbers(bcard), card_numbers(dcard)
    style = driver_style(a.driver, a.who)
    who = f"the {a.driver} driver" if a.driver in ("attacker", "smooth") else "this driver"
    print(f"{a.driver}: {len(places)} places: " + ", ".join(f"{p['id']} {p['a']}-{p['b']} m" for p in places))
    if a.dry_run:
        for pl, c in cards:
            print(f"  {pl['id']:4s} {json.dumps({k: v for k, v in c.items() if k not in ('place', 'name', 'type')})}")
        print("  briefing", json.dumps(bcard))
        print("  debrief ", json.dumps(dcard))
        SYS, WORDS = (LIVE_SYSTEM_FORMAL, MAX_WORDS_FORMAL) if a.formal else ((LIVE_SYSTEM_DETAIL, MAX_WORDS_DETAIL) if a.detail else (LIVE_SYSTEM, MAX_WORDS))
        print("\n--- system ---\n" + SYS.format(who=who, style=style, words=WORDS["place"]))
        return 0
    SYS, WORDS = (LIVE_SYSTEM_FORMAL, MAX_WORDS_FORMAL) if a.formal else ((LIVE_SYSTEM_DETAIL, MAX_WORDS_DETAIL) if a.detail else (LIVE_SYSTEM, MAX_WORDS))
    result = {"driver": a.driver, "provider": a.provider, "model": a.model, "reference": a.reference, "prompt_version": PROMPT_VERSION + ("-formal" if a.formal else ("-detail" if a.detail else "")),
              "created": time.strftime("%Y-%m-%d %H:%M:%S"), "system_sha256": hashlib.sha256(SYS.encode("utf-8")).hexdigest(), "driver_lap_s": t0, "reference_lap_s": t1, "L": L,
              "briefing": None, "places": [], "debrief": None,
              "system": {kind: SYS.format(who=who, style=style, words=w) for kind, w in WORDS.items()}}      # the exact system text of each kind of message (shown on the replay page)
    place_allowed = (lambda c: card_numbers(c)) if a.detail else (lambda c: [c["number"]] if c["number"] else [])
    jobs = [("briefing", None, bcard, bnums)] + [("place", pl, c, place_allowed(c)) for pl, c in cards] + [("debrief", None, dcard, dnums)]
    if a.only:
        jobs = [j for j in jobs if (j[1]["id"] if j[1] else j[0]) in a.only]
    tot = {"input_tokens": 0, "output_tokens": 0}
    for kind, pl, card, allowed in jobs:
        words = WORDS[kind]
        r = ask_card(a.provider, a.model, SYS.format(who=who, style=style, words=words), kind, card, allowed, words)
        for k in tot:
            tot[k] += r["tokens"][k]
        name = pl["id"] if pl else kind
        print(f"  {name:9s} [{r['attempts']} try, {'ok' if r['checks']['ok'] else 'CHECK FAILED'}] {r['headline']}: {r['text']}")
        r["card"] = card
        r["source"] = ("keep it as it is" if card.get("keep") else "; ".join([x for x in [card.get("main")] + card.get("also", []) if x])) if kind == "place" else ""
        if kind == "place":
            result["places"].append({**pl, **r})
        else:
            result[kind] = r
    result["tokens"] = tot
    cdir = a.out / "coaching"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / f"coach_live_{a.driver}.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    md = [f"# Live coach for {a.driver} ({a.provider} {a.model}, prompt {PROMPT_VERSION}, reference lap {t1:.2f} s against the driver's {t0:.2f} s)\n"]
    if result["briefing"]:
        md.append(f"## Briefing: {result['briefing']['headline']}\n{result['briefing']['text']}\n")
    for p in result["places"]:
        md.append(f"## {p['label']} ({p['a']}-{p['b']} m): {p['headline']}\n{p['text']}\n(card: {p['source']})\n")
    if result["debrief"]:
        md.append(f"## Debrief: {result['debrief']['headline']}\n{result['debrief']['text']}\n")
    (cdir / f"coach_live_{a.driver}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"tokens: {tot['input_tokens']} in, {tot['output_tokens']} out; written {cdir / ('coach_live_' + a.driver + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
