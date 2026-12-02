"""Tests of tools/coach_llm.py (the live LLM coach and its checks). No key and no network: a fake client, and for the SDK path a fake HTTP transport.   pytest tests/test_coach_llm.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import coach_llm as C  # noqa: E402

BRIEF = """# Coaching brief: test

## The laps
The driver's run takes 94.20 s. The RL lap takes 86.97 s, 7.23 s faster.

## Where the time is gained
Biggest gains: C2 T3-6 (1970-3032 m) 1.68 s faster (22.94 s to 21.25 s); C4 T10 (4939-5559 m) 1.07 s faster (10.74 s to 9.67 s); S0 (0-770 m) 0.89 s faster (9.30 s to 8.42 s).
The straights together change by -2.80 s.

## Corner by corner
- T3: the RL lap starts braking 30 m later (135 m before the apex, the driver's run 165 m), presses the brake harder (peak 0.64 against 0.30). (zone C2 T3-6: -1.68 s)
- T4: the RL lap carries more speed through the corner (lowest speed 28.9 against 23.4 m/s). (zone C2 T3-6: -1.68 s)
- T10: the RL lap starts braking 18 m later (172 m before the apex, the driver's run 189 m), presses the brake harder (peak 0.80 against 0.30). (zone C4 T10: -1.07 s)

## The style
- Steering corrections: 2.61 to 41.01 per km (+38.40).
- Exit width: 4.31 to 4.30 m.
"""
PROMPT = "# Prompt for the coaching LLM (example for the test)\n\n## System\nYou are a racing coach.\nRules:\n1. Use only the facts in the brief.\n\n## Brief\n" + BRIEF + "\n## Task\nWrite the coaching message.\n"


def nums(text):
    return [str(x) for x in C.numbers_in(text)]


def test_prompt_is_split_into_system_user_and_brief():
    system, user = C.parse_prompt(PROMPT)
    assert system.startswith("You are a racing coach") and "## Brief" not in system
    assert user.startswith("# Coaching brief: test") and user.rstrip().endswith("Write the coaching message.")
    brief = C.brief_of(user)
    assert "## Task" not in brief and brief.endswith("4.31 to 4.30 m.")
    with pytest.raises(C.CoachError):
        C.parse_prompt("no sections here")


def test_corner_labels_list_numerals_and_ordinals_are_not_numbers():
    assert nums("T3 and C2, T10") == []                              # labels glued to a letter
    assert nums("1. **T3 to T6, worth 1.68 s.**\n2. Brake 70 m later\n- 3) and the 3rd corner") == ["1.68", "70"]


def test_a_line_that_starts_with_a_decimal_is_not_a_list_numeral():
    assert nums("1.68 s faster") == ["1.68"]


def test_numbers_exact_sign_free_rounded_and_foreign():
    reply = "Brake 135 m before the apex, peak 0.3 not 0.30; the lap is 2.80 s faster. Steering corrections 2.6 to 41 per km. About 77 m earlier."
    res = C.check_numbers(reply, BRIEF)
    assert res["not_in_brief"] == ["77"]                              # invented
    assert sorted(res["rounded"]) == ["2.6", "41"]                    # copies of 2.61 and 41.01
    assert res["exact"] == 4 and res["quoted"] == 7                   # 135, 0.3, 0.30, 2.80 (the brief has -2.80)
    assert C.check_numbers("Exit width 4.3 m.", BRIEF)["exact"] == 1  # 4.3 equals 4.30


def test_rounding_goes_by_the_decimals_shown():
    pool = {C.Decimal("69.56")}
    assert C.rounded_from(C.Decimal("70"), pool) and C.rounded_from(C.Decimal("69.6"), pool)
    assert not C.rounded_from(C.Decimal("69"), pool) and not C.rounded_from(C.Decimal("69.5"), pool)


def test_corner_ranges():
    assert C.corners_in("T3-6 and T10") == {3, 4, 5, 6, 10}
    assert C.corners_in("T3 to T6, T1-2") == {1, 2, 3, 4, 5, 6}
    assert C.corners_in("through T4 to the apex") == {4}
    assert C.corners_in("no corner, C2 only") == set()


def test_attribution_flags_a_number_of_another_corner():
    ok = "Brake 135 m before the apex of T3. Carry 28.9 m/s through T4. T3 to T6 is worth 1.68 s."
    assert C.check_corners(ok, BRIEF) == []
    bad = "Into T10 brake 135 m before the apex."                    # 135 belongs to T3
    flagged = C.check_corners(bad, BRIEF)
    assert [f["number"] for f in flagged] == ["135"]
    assert C.check_corners("Your lap takes 94.20 s, brake 135 m before the apex.", BRIEF) == []     # no corner named: no attribution check
    assert [f["number"] for f in C.check_corners("T4: peak 0.64", BRIEF)] == ["0.64"]               # 0.64 is T3's peak


def test_whole_check_passes_a_good_message_and_fails_an_invented_number():
    good = "Your lap takes 94.20 s; the RL lap takes 86.97 s.\n1. **T3 to T6, worth 1.68 s.** Brake 135 m before the apex instead of 165 m.\n**Keep:** exit width 4.3 m."
    assert C.check(good, BRIEF)["ok"]
    assert not C.check(good + " That is 12 s in total.", BRIEF)["ok"]
    assert not C.check("word " * 251, BRIEF)["ok"]


def test_guard_refuses_private_text():
    C.guard("T3: braking 30 m later (135 m before the apex)")
    for t in ("write to someone@example.com", r"saved in C:\Users\someone\work", "/Users/someone/work", "/home/someone/x"):
        with pytest.raises(C.CoachError):
            C.guard("fine", t)


def test_request_shape():
    kw = C.request_for("sys", "user")
    assert kw["model"] == "claude-opus-5-5" and "thinking" not in kw and "temperature" not in kw
    assert kw["output_config"] == {"effort": "high"} and kw["betas"] == [C.FALLBACK_BETA] and kw["fallbacks"] == "default"
    plain = C.request_for("sys", "user", effort="", fallback=False)
    assert "betas" not in plain and "fallbacks" not in plain and "output_config" not in plain


def reply_message(text="Your lap takes 94.20 s.", stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)], stop_reason=stop, stop_details=None, model="claude-opus-5-5",
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=500), _request_id="req_test")


def test_answer_takes_the_text_and_stops_on_refusal_or_cut():
    assert C.answer(reply_message("hello")) == "hello"
    with pytest.raises(C.CoachError):
        C.answer(reply_message(stop="refusal"))
    with pytest.raises(C.CoachError):
        C.answer(reply_message(stop="max_tokens"))


class FakeClient:
    def __init__(self, message):
        self.calls, self.message = [], message
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return self.message


def args(**kw):
    return SimpleNamespace(**{"model": C.MODEL, "effort": "high", "max_tokens": 16000, "no_fallback": False, "at_words": 80, **kw})


def test_coach_one_writes_message_and_run_file(tmp_path):
    p = tmp_path / "attacker_prompt.md"
    p.write_text(PROMPT, encoding="utf-8")
    client = FakeClient(reply_message("Your lap takes 94.20 s; the RL lap takes 86.97 s."))
    res = C.coach_one(client, p, tmp_path / "out", args())
    assert res["ok"] and len(client.calls) == 1 and client.calls[0]["fallbacks"] == "default"
    assert (tmp_path / "out" / "attacker_coach_message.md").read_text(encoding="utf-8").startswith("Your lap takes 94.20 s")
    run = json.loads((tmp_path / "out" / "attacker_coach_run.json").read_text(encoding="utf-8"))
    assert run["request_id"] == "req_test" and run["usage"] == {"input_tokens": 1000, "output_tokens": 500} and run["cost_usd_estimate"] == 0.014
    assert run["prompt_sha256"] and "key" not in json.dumps(run).lower().replace("request_id", "")


def test_coach_one_refuses_private_prompt_before_calling(tmp_path):
    p = tmp_path / "x_prompt.md"
    p.write_text(PROMPT.replace("racing coach", r"racing coach at C:\Users\someone\work"), encoding="utf-8")
    client = FakeClient(reply_message())
    with pytest.raises(C.CoachError):
        C.coach_one(client, p, tmp_path / "out", args())
    assert client.calls == []


def test_check_mode_needs_no_client(tmp_path, capsys):
    p, m = tmp_path / "p_prompt.md", tmp_path / "m.md"
    p.write_text(PROMPT, encoding="utf-8")
    m.write_text("Brake 135 m before the apex at T3.", encoding="utf-8")
    assert C.main(["--prompt", str(p), "--check", str(m)]) == 0
    m.write_text("Brake 99 m before the apex at T3.", encoding="utf-8")
    assert C.main(["--prompt", str(p), "--check", str(m)]) == 1
    assert "NOT IN THE BRIEF" in capsys.readouterr().out


def test_dry_run_prints_the_request_and_sends_nothing(tmp_path, capsys):
    p = tmp_path / "p_prompt.md"
    p.write_text(PROMPT, encoding="utf-8")
    assert C.main(["--prompt", str(p), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing is sent" in out and "claude-opus-5-5" in out and "You are a racing coach." in out and "# Coaching brief: test" in out


def test_request_goes_through_the_real_sdk_to_a_fake_server(tmp_path):
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    seen = {}

    def handler(request):
        seen["body"], seen["headers"], seen["url"] = json.loads(request.content), dict(request.headers), str(request.url)
        return httpx2.Response(200, headers={"request-id": "req_fake"}, json={
            "id": "msg_fake", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "stop_reason": "end_turn", "stop_sequence": None,
            "content": [{"type": "text", "text": "Your lap takes 94.20 s."}], "usage": {"input_tokens": 12, "output_tokens": 7}})

    client = anthropic.Anthropic(api_key="not-a-real-key", base_url="http://fake.invalid", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    p = tmp_path / "t_prompt.md"
    p.write_text(PROMPT, encoding="utf-8")
    res = C.coach_one(client, p, tmp_path / "out", args())
    assert res["ok"]
    b = seen["body"]
    assert b["model"] == "claude-opus-5-5" and b["fallbacks"] == "default" and b["output_config"] == {"effort": "high"} and b["messages"][0]["role"] == "user"
    assert "thinking" not in b and "temperature" not in b and "top_p" not in b
    assert C.FALLBACK_BETA in seen["headers"].get("anthropic-beta", "")
    run = json.loads((tmp_path / "out" / "t_coach_run.json").read_text(encoding="utf-8"))
    assert run["request_id"] == "req_fake" and run["usage"]["output_tokens"] == 7
    assert "not-a-real-key" not in (tmp_path / "out" / "t_coach_run.json").read_text(encoding="utf-8")


def test_at_request_keeps_the_fixed_text_and_adds_the_place():
    system, user = C.parse_prompt(PROMPT)
    s2, u2 = C.at_request(system, user, "T4", 80)
    assert s2.startswith(system) and "7. If the message after the brief says where the driver is now" in s2 and "At most 80 words" in s2
    assert BRIEF.strip() in u2 and "## Where the driver is now\nThe driver is at T4." in u2 and u2.rstrip().endswith("following rule 7.")
    assert "Write the coaching message." not in u2                       # the lap-wide task is replaced


def test_corners_of_a_place():
    assert C.corners_of("T4", BRIEF) == {4}
    assert C.corners_of("C2", BRIEF) == {3, 4, 5, 6}                      # 'C2 T3-6' in the brief
    assert C.corners_of("C4", BRIEF) == {10}
    assert C.corners_of("S0", BRIEF) == set()                             # a straight has no corner


def test_message_about_a_place_must_stay_there():
    ok = "At T4 carry 28.9 m/s instead of 23.4 m/s: worth 1.68 s."
    assert C.check(ok, BRIEF, word_limit=80, allowed_corners={4})["ok"]
    wandering = ok + " Then at T10 brake 18 m later."
    res = C.check(wandering, BRIEF, word_limit=80, allowed_corners={4})
    assert res["off_place_corners"] == [10] and not res["ok"]
    assert not C.check("word " * 81, BRIEF, word_limit=80, allowed_corners={4})["ok"]
    assert C.check(wandering, BRIEF)["ok"]                                # no place: the whole lap, nothing is off place


def test_coach_one_at_a_place(tmp_path):
    p = tmp_path / "attacker_prompt.md"
    p.write_text(PROMPT, encoding="utf-8")
    client = FakeClient(reply_message("At T4 carry 28.9 m/s instead of 23.4 m/s."))
    res = C.coach_one(client, p, tmp_path / "out", args(), where="T4")
    assert res["ok"] and "7. If the message after the brief" in client.calls[0]["system"] and "The driver is at T4." in client.calls[0]["messages"][0]["content"]
    assert (tmp_path / "out" / "attacker_at_T4_coach_message.md").exists()
    run = json.loads((tmp_path / "out" / "attacker_at_T4_coach_run.json").read_text(encoding="utf-8"))
    assert run["place"] == "T4" and run["checks"]["word_limit"] == 80


def test_dry_run_and_check_with_a_place(tmp_path, capsys):
    p, m = tmp_path / "p_prompt.md", tmp_path / "m.md"
    p.write_text(PROMPT, encoding="utf-8")
    assert C.main(["--prompt", str(p), "--dry-run", "--at", "T4", "C4"]) == 0
    out = capsys.readouterr().out
    assert out.count("nothing is sent") == 2 and "The driver is at C4." in out
    m.write_text("At T4 carry 28.9 m/s. Also T10.", encoding="utf-8")
    assert C.main(["--prompt", str(p), "--check", str(m), "--at", "T4"]) == 1
    assert "place check" in capsys.readouterr().out
