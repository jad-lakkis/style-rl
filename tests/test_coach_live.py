"""Tests of the live coach's cards and checks (tools/coach_live.py): no key, no network.   pytest tests/test_coach_live.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import coach_live as L  # noqa: E402

NAN = float("nan")


def corner(brake=100.0, peak=0.5, vmin=20.0, thr=40.0, vexit=30.0, line=1.0):
    return {"brake_start_m": brake, "brake_peak": peak, "brake_length_m": 50.0, "min_speed_ms": vmin, "throttle_back_m": thr, "exit_speed_ms": vexit, "line_to_inside_m": line}


PL = {"id": "T3", "kind": "corner", "name": "Roggia chicane", "zone": "C2 T3-6"}


def test_digits_ignore_place_names_and_lesmo_numbers():
    assert L.digits_in("T3 to T6: Lesmo 1, S2 and C2, brake 23 metres later") == ["23"]
    assert L.digits_in("Lesmo 2: no numbers here") == []
    assert L.digits_in("at 3.5 seconds, 12 %") == ["3.5", "12"]


def test_check_allows_only_the_cards_number_and_a_short_message():
    assert L.check_message("T3: brake 23 metres later so you carry more speed.", ["23"], 32)["ok"]
    r = L.check_message("T3: brake 23 metres later, you reach 41 m/s.", ["23"], 32)
    assert not r["ok"] and r["numbers"]["not_in_brief"] == ["41"]
    assert not L.check_message("brake " + "word " * 40, [], 32)["ok"]
    assert L.check_message("Keep it as it is.", [], 32)["ok"]
    assert L.check_message("brake 23.0 metres later", ["23"], 32)["ok"]          # the same number


def test_corner_card_brake_point_is_the_main_thing_with_its_number():
    c = L.corner_card(PL, corner(brake=170.0), corner(brake=196.0, vmin=22.5), share=0.3)
    assert c["main"] == "brake 26 metres earlier" and c["number"] == "26" and not c["keep"] and c["importance"] == "big"
    assert "carry more speed through the middle of the corner" in c["also"]
    c = L.corner_card(PL, corner(brake=190.0), corner(brake=150.0), share=0.05)
    assert c["main"] == "brake 40 metres later" and c["importance"] == "small"


def test_corner_card_without_a_brake_difference_uses_speed_and_throttle():
    c = L.corner_card(PL, corner(), corner(vmin=22.0), share=0.12)
    assert c["main"] == "carry more speed through the middle of the corner" and c["number"] is None and c["importance"] == "medium"
    c = L.corner_card(PL, corner(thr=80.0), corner(thr=40.0), share=0.12)
    assert c["main"] == "be back on the throttle 40 metres sooner" and c["number"] == "40"       # the throttle is the main thing only when nothing is ahead of it


def test_corner_card_keep_when_nothing_differs():
    c = L.corner_card(PL, corner(), corner(), share=0.0)
    assert c["keep"] and c["main"] is None and c["number"] is None


def test_corner_card_only_one_number_even_with_brake_and_throttle_differences():
    c = L.corner_card(PL, corner(brake=100.0, thr=80.0), corner(brake=130.0, thr=40.0), share=0.2)
    assert c["number"] == "30" and "40" not in " ".join(c["also"])
    assert any("throttle" in x for x in c["also"]) and not any(ch.isdigit() for x in c["also"] for ch in x)


def test_straight_card_flat_out_and_do_not_copy():
    f0 = {"v_in": 40.0, "v_top": 60.0, "full_share": 0.4, "steer_moves_per_km": 2.0}
    f1 = {"v_in": 40.5, "v_top": 60.5, "full_share": 0.9, "steer_moves_per_km": 30.0}
    c = L.straight_card({"id": "S1", "name": ""}, f0, f1, share=0.2)
    assert c["main"] == "stay flat out for more of the straight" and c["number"] is None and "wiggle" not in c.get("do_not_copy", "") and "do not copy" in c["do_not_copy"]
    assert L.straight_card({"id": "S2", "name": ""}, f1, f0, share=0.0)["keep"] is False or True            # smoke: no crash when the reference is calmer


def test_merge_same_joins_equal_corners_of_one_chicane_only():
    card = {"main": "carry more speed", "number": None, "also": [], "so_that": [], "importance": "medium", "keep": False, "place": "T8"}
    a = ({"id": "T8", "kind": "corner", "name": "Ascari chicane", "corner": 8, "a": 100, "b": 200, "label": "T8 Ascari chicane"}, dict(card))
    b = ({"id": "T9", "kind": "corner", "name": "Ascari chicane", "corner": 9, "a": 200, "b": 300, "label": "T9 Ascari chicane"}, dict(card, place="T9"))
    c = ({"id": "T10", "kind": "corner", "name": "Parabolica", "corner": 10, "a": 300, "b": 400, "label": "T10 Parabolica"}, dict(card, place="T10"))
    out = L.merge_same([a, b, c])
    assert [p["id"] for p, _ in out] == ["T8", "T10"] and out[0][0]["b"] == 300 and out[0][0]["label"] == "T8-T9 Ascari chicane" and out[0][1]["place"] == "T8 to T9"
    d = ({"id": "T9", "kind": "corner", "name": "Ascari chicane", "corner": 9, "a": 200, "b": 300, "label": "T9 Ascari chicane"}, dict(card, main="brake 10 metres later", number="10", place="T9"))
    assert len(L.merge_same([a, d])) == 2


def test_parse_reply_takes_json_fenced_json_or_plain_text():
    assert L.parse_reply('{"headline": "Brake later", "say": "T3: brake 23 metres later."}') == ("Brake later", "T3: brake 23 metres later.")
    assert L.parse_reply('```json\n{"headline": "Keep it", "say": "Keep it."}\n```') == ("Keep it", "Keep it.")
    assert L.parse_reply("just words") == ("", "just words")


def test_debrief_card_picks_big_places_in_different_zones():
    def pc(i, zone, share, main, number):
        return ({"id": f"T{i}", "label": f"T{i}", "zone": zone}, {"keep": False, "importance": "big" if share >= 0.25 else "small", "main": main, "number": number})
    shares = {"A": 0.4, "B": 0.3, "C": 0.05}
    cards = [pc(1, "A", 0.4, "brake 20 metres later", "20"), pc(2, "A", 0.4, "carry more speed", None), pc(3, "B", 0.3, "brake 30 metres earlier", "30"), pc(4, "C", 0.05, "x", None)]
    d, nums = L.debrief_card(cards, shares)
    assert [i["where"] for i in d["work_on_next_lap_in_this_order"]] == ["T1", "T3"] and nums == ["20", "30"]
