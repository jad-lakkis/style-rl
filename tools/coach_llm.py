"""Live LLM coaching: the fixed-rule brief of tools/coach_brief.py goes to Claude, and the answer is checked against the brief.

    python tools/coach_llm.py --prompt PROMPT.md [PROMPT.md ...] --out OUT_DIR [--repeat N] [--dry-run]
    python tools/coach_llm.py --prompt PROMPT.md --out OUT_DIR --at T5 T7 "C2"   (live style: tell the coach where the driver is now, one short message per place)
    python tools/coach_llm.py --prompt PROMPT.md --check MESSAGE.md          (no model call: only the checks, e.g. for a message written by hand)

PROMPT.md is a `<driver>_prompt.md` written by tools/coach_brief.py (sections System, Brief, Task). For each prompt the script writes into OUT_DIR
    <stem>_coach_message.md     the coaching message (the model's text, nothing else)
    <stem>_coach_run.json       what was sent (model, effort, hash of the prompt), what came back (request id, stop reason, tokens, estimated cost) and the checks below
The checks use the brief only (no model is involved):
    numbers   every number of the message must be a number of the brief (same value, the sign is ignored); a rounded copy of a brief number (2.6 for 2.61) is allowed but listed;
              anything else fails (the prompt says: use only the brief's numbers)
    corners   a sentence that names corners (T3, T3-6, T3 to T6) should quote only numbers the brief gives for those corners; a number that exists in the brief only for other corners is listed
    words     the prompt asks for at most 250 words (80 for a message about one place, --at-words)
    place     with --at the message must not talk about other corners than the place it was asked about
They show that no number was invented and that the numbers sit at the right corner; they do not show that the advice is good.
--at: the fixed text (the system rules and the brief) stays as it is; one extra rule and a short section 'Where the driver is now' are added, so the coach says what the driver does differently
from the RL lap at that corner or zone, what to correct and what it is worth. A place is a corner (T5), a zone as the brief names it (C2) or a straight (S1).

The key: the Anthropic SDK reads ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, or a login profile) from the environment; --provider openai reads OPENAI_API_KEY. This script never stores or prints a key. Before anything is sent, the text is scanned
for e-mail addresses and user-folder paths and refused if it has one. --dry-run prints the request and sends nothing.
"""
import argparse
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

MODEL = "claude-opus-5-5"
PRICE_PER_MTOK = (4.0, 20.0)          # USD per million input / output tokens of MODEL (the SDK guide's price table of 2026-11-03): an estimate for the bill, not the bill
WORD_LIMIT = 250                      # the limit written in the prompt (rule 6)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|[A-Za-z]:[\\/]+Users[\\/]|/Users/|/home/\w")
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?!\d|(?:st|nd|rd|th)\b)")      # a number not glued to a letter (T3, C2) and not an ordinal (3rd)
LIST_MARK = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]+)?\d+[.)][ \t]+")               # '1. ' at the start of a line is a list numeral, not a quoted number
CORNER = re.compile(r"\bT(\d{1,2})(?:[ \t]*(?:-|–|to|through)[ \t]*T?(\d{1,2})\b)?")


class CoachError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------- the prompt and the request
def parse_prompt(text):
    """(system, user) of a prompt file made by coach_brief.py: '## System' is the system prompt; everything after '## Brief' (the brief and the task) is the user turn."""
    m = re.search(r"^## System[ \t]*\n(.*?)^## Brief[ \t]*\n(.*)\Z", text, re.S | re.M)
    if not m:
        raise CoachError("the prompt file needs the sections '## System' and '## Brief' (as written by tools/coach_brief.py)")
    return m.group(1).strip(), m.group(2).strip()


def brief_of(user):
    """The brief itself: the user turn without the closing '## Task' section."""
    return re.split(r"^## Task[ \t]*$", user, maxsplit=1, flags=re.M)[0].strip()


def guard(*texts):
    """Refuses texts that are about to leave the laptop and contain an e-mail address or a user-folder path."""
    for t in texts:
        m = PRIVATE.search(t)
        if m:
            raise CoachError(f"not sent: the text contains something that looks private ({m.group(0)!r}); take it out of the prompt file first")


AT_RULE = ("7. If the message after the brief says where the driver is now (a corner such as T5, a zone such as C2 or a straight such as S1), coach only there and ignore rules 2 to 6: say what the "
           "driver does differently from the RL lap at this place, what to correct and by how much (the numbers the brief gives for this corner and its zone), and what it is worth in seconds. "
           "At most {words} words. Say nothing about other corners. If the brief shows no clear difference here, say so in one sentence.")


def at_request(system, user, where, words=80):
    """The fixed text plus the place: (system with rule 7, user turn = the brief + 'Where the driver is now' + a short task)."""
    brief = brief_of(user)
    return (system.rstrip() + "\n" + AT_RULE.format(words=words),
            f"{brief}\n\n## Where the driver is now\nThe driver is at {where}.\n\n## Task\nCoach the driver at {where}, following rule 7.")


def corners_of(where, brief):
    """The corner numbers a place stands for: T5 -> {5}; a zone name -> the corners the brief gives that zone (C2 T3-6 -> 3..6); a straight -> none."""
    named = corners_in(where)
    if named:
        return named
    m = re.search(rf"\b{re.escape(where.strip())}\s+(T\d+(?:\s*-\s*\d+)?)", brief)
    return corners_in(m.group(1)) if m else set()


def request_for(system, user, model=MODEL, effort="high", max_tokens=16000, fallback=True):
    """The arguments of the API call. Thinking is always on for this model (adaptive), so `thinking` is not set; effort is the depth control. The server-side refusal fallback is on by default."""
    kw = {"model": model, "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}
    if effort:
        kw["output_config"] = {"effort": effort}
    if fallback:
        kw.update(betas=[FALLBACK_BETA], fallbacks="default")
    return kw


def ask(client, kw):
    """One call (the beta endpoint carries the fallback)."""
    return (client.beta.messages if "betas" in kw else client.messages).create(**kw)


def answer(message):
    """The text of the reply; stops with an explanation when the model declined or ran out of room."""
    stop = getattr(message, "stop_reason", None)
    if stop == "refusal":
        raise CoachError(f"the model declined to answer (category {getattr(getattr(message, 'stop_details', None), 'category', None)}); nothing was written")
    if stop == "max_tokens":
        raise CoachError("the reply was cut at max_tokens (the thinking counts towards it): raise --max-tokens")
    text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()
    if not text:
        raise CoachError("the reply has no text")
    return text


def explain(e):
    """An SDK error in words (the request, and so the key, is never printed)."""
    name, msg = type(e).__name__, str(getattr(e, "message", "") or e)
    if name == "TypeError" and "authentication" in msg.lower():
        return "no key found: set ANTHROPIC_API_KEY in this terminal first (PowerShell: $env:ANTHROPIC_API_KEY = '...')"
    return {"AuthenticationError": "the key was refused (401): check it is the full key and still active",
            "PermissionDeniedError": "the key has no permission for this model (403)",
            "RateLimitError": "rate limited (429): wait a minute and run again",
            "APIConnectionError": "no connection to the API: check the network",
            "NotFoundError": "model or endpoint not found (404): check --model"}.get(name, f"{name}: {msg[:300]}")


# ---------------------------------------------------------------------------------------------------- other providers
def openai_chat(system, user, model, timeout=180):
    """One request to the OpenAI chat endpoint (plain HTTPS, no package); the key is read from OPENAI_API_KEY and never printed. Returns {'text', 'finish', 'usage': {'input_tokens', 'output_tokens'}, 'id', 'model'}."""
    import os
    import urllib.error
    import urllib.request
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise CoachError("no key found: set OPENAI_API_KEY in this terminal first (PowerShell: $env:OPENAI_API_KEY = '...')")
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode("utf-8")
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:                       # the body is not the usual error json
            pass
        raise CoachError({401: "the key was refused (401)", 403: "no permission for this model (403)", 404: "model not found (404): check --model", 429: "rate limited (429): wait a minute and run again"}.get(
            e.code, f"HTTP {e.code}") + (f": {detail[:200]}" if detail and e.code not in (401,) else "")) from None
    except urllib.error.URLError as e:
        raise CoachError(f"no connection to the API: {e.reason}") from None
    ch = j["choices"][0]
    return {"text": (ch["message"].get("content") or "").strip(), "finish": ch.get("finish_reason"), "id": j.get("id"), "model": j.get("model"),
            "usage": {"input_tokens": int(j["usage"]["prompt_tokens"]), "output_tokens": int(j["usage"]["completion_tokens"])}}


def complete(provider, system, user, model=None, effort="high", max_tokens=16000, fallback=True):
    """One reply from the chosen provider ('anthropic' or 'openai') as the same dict: text, usage, id, model, finish. Raises CoachError with a plain message."""
    guard(system, user)
    if provider == "openai":
        r = openai_chat(system, user, model or "gpt-6-luna")
        if r["finish"] == "length":
            raise CoachError("the reply was cut (finish_reason length)")
        if r["finish"] == "content_filter":
            raise CoachError("the reply was stopped by the provider's content filter")
        if not r["text"]:
            raise CoachError("the reply has no text")
        return r
    client = make_client()
    kw = request_for(system, user, model or MODEL, effort, max_tokens, fallback)
    try:
        msg = ask(client, kw)
    except Exception as e:
        raise CoachError(explain(e)) from None
    return {"text": answer(msg), "finish": msg.stop_reason, "id": getattr(msg, "_request_id", None), "model": getattr(msg, "model", None),
            "usage": {"input_tokens": int(msg.usage.input_tokens), "output_tokens": int(msg.usage.output_tokens)}}


# ---------------------------------------------------------------------------------------------------- the checks
def numbers_in(text):
    """The numbers of a text as Decimals; list numerals at the start of a line are not numbers, the sign is ignored."""
    return [Decimal(s) for s in NUMBER.findall(LIST_MARK.sub("", text))]


def rounded_from(x, pool):
    """True if x is a number of the pool rounded to the decimals x shows (2.6 for 2.61, 41 for 41.01)."""
    q = Decimal(1).scaleb(x.as_tuple().exponent)
    return any(b.quantize(q, rounding=ROUND_HALF_UP) == x for b in pool)


def corners_in(text):
    """The corner numbers a text names: T3, T3-6 and T3 to T6 (a range names every corner in it)."""
    out = set()
    for m in CORNER.finditer(text):
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out.update(range(min(a, b), max(a, b) + 1))
    return out


def brief_segments(brief):
    """(corners, numbers) of each clause of the brief (split at line ends and ';'). A corner line 'T5: ...' belongs to corner 5 alone; another clause to the corners it names (none: a lap-wide fact)."""
    segs = []
    for part in re.split(r"[\n;]", brief):
        part = part.strip(" -\t")
        if part:
            m = re.match(r"T(\d{1,2}):", part)
            segs.append(({int(m.group(1))} if m else corners_in(part), set(numbers_in(part))))
    return segs


def check_numbers(reply, brief):
    pool, out = set(numbers_in(brief)), {"quoted": 0, "exact": 0, "rounded": [], "not_in_brief": []}
    for x in numbers_in(reply):
        out["quoted"] += 1
        if x in pool:
            out["exact"] += 1
        elif rounded_from(x, pool):
            out["rounded"].append(str(x))
        else:
            out["not_in_brief"].append(str(x))
    return out


def check_corners(reply, brief):
    """Numbers that a sentence quotes next to a corner, that the brief has only for other corners: [{'sentence', 'number'}]."""
    segs = brief_segments(brief)
    pool = set().union(*(n for _, n in segs)) if segs else set()
    bad = []
    for sent in re.split(r"(?<=[.;!?])[ \t]+|\n+", reply):
        named = corners_in(sent)
        if not named:
            continue
        have = set().union(*(n for c, n in segs if c & named))
        for x in numbers_in(sent):
            here = x in have or rounded_from(x, have)
            elsewhere = x in pool or rounded_from(x, pool)
            if elsewhere and not here:
                bad.append({"sentence": sent.strip()[:160], "number": str(x)})
    return bad


def word_count(text):
    return sum(1 for w in text.split() if re.search(r"\w", w))


def check(reply, brief, word_limit=WORD_LIMIT, allowed_corners=None):
    """allowed_corners: the corners of the place the message was asked about (--at); None = no place, the whole lap."""
    nums, words = check_numbers(reply, brief), word_count(reply)
    corners = check_corners(reply, brief)
    off = sorted(corners_in(reply) - set(allowed_corners)) if allowed_corners else []
    return {"words": words, "word_limit": word_limit, "words_ok": words <= word_limit, "numbers": nums, "other_corner_numbers": corners, "off_place_corners": off,
            "ok": not nums["not_in_brief"] and words <= word_limit and not off}


def report(res):
    n = res["numbers"]
    lines = [f"words           {res['words']} (limit {res.get('word_limit', WORD_LIMIT)}): {'ok' if res['words_ok'] else 'TOO LONG'}",
             f"numbers         {n['quoted']} quoted: {n['exact']} exact, {len(n['rounded'])} rounded copies {n['rounded'] or ''}, {len(n['not_in_brief'])} NOT IN THE BRIEF {n['not_in_brief'] or ''}"]
    for c in res["other_corner_numbers"]:
        lines.append(f"corner check    {c['number']} is in the brief only for other corners: \"{c['sentence']}\"")
    if not res["other_corner_numbers"]:
        lines.append("corner check    every number sits at a corner the brief gives it for")
    if res.get("off_place_corners"):
        lines.append(f"place check     the message talks about other corners than the place it was asked about: {['T%d' % c for c in res['off_place_corners']]}")
    lines.append("RESULT          " + ("ok" if res["ok"] else "FAILED (a number is not in the brief, the message is too long, or it talks about another place)"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- the run
def make_client():
    try:
        import anthropic
    except ImportError:
        raise CoachError("the 'anthropic' package is not installed in this Python (pip install anthropic)") from None
    return anthropic.Anthropic()


def cost_usd(usage):
    return (usage["input_tokens"] * PRICE_PER_MTOK[0] + usage["output_tokens"] * PRICE_PER_MTOK[1]) / 1e6


def prepare(text, where, at_words):
    """(system, user, brief, allowed corners, word limit) for a prompt file's text, for the whole lap (where = None) or for one place."""
    system, user = parse_prompt(text)
    brief = brief_of(user)
    if not where:
        return system, user, brief, None, WORD_LIMIT
    system, user = at_request(system, user, where, at_words)
    return system, user, brief, corners_of(where, brief) or None, at_words


def coach_one(client, prompt_path, out_dir, a, tag="", where=None):
    """One prompt (and place), one message: sends, checks, writes the two files. Returns the checks."""
    text = prompt_path.read_text(encoding="utf-8")
    system, user, brief, allowed, limit = prepare(text, where, a.at_words)
    guard(system, user)
    kw = request_for(system, user, a.model, a.effort, a.max_tokens, not a.no_fallback)
    try:
        msg = ask(client, kw)
    except Exception as e:                      # the SDK's own error classes, in words
        raise CoachError(explain(e)) from None
    reply = answer(msg)
    res = check(reply, brief, word_limit=limit, allowed_corners=allowed)
    usage = {"input_tokens": int(msg.usage.input_tokens), "output_tokens": int(msg.usage.output_tokens)}
    stem = prompt_path.stem.removesuffix("_prompt") + (("_at_" + re.sub(r"\W+", "_", where).strip("_")) if where else "") + tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}_coach_message.md").write_text(reply + "\n", encoding="utf-8")
    (out_dir / f"{stem}_coach_run.json").write_text(json.dumps({
        "prompt_file": prompt_path.name, "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "place": where, "model_asked": a.model, "model_served": getattr(msg, "model", None),
        "effort": a.effort or None, "max_tokens": a.max_tokens, "fallback": not a.no_fallback, "request_id": getattr(msg, "_request_id", None), "stop_reason": msg.stop_reason,
        "usage": usage, "cost_usd_estimate": round(cost_usd(usage), 4), "checks": res}, indent=1), encoding="utf-8")
    print(f"\n{stem}: {usage['input_tokens']} tokens in, {usage['output_tokens']} out (about ${cost_usd(usage):.3f}); written {stem}_coach_message.md\n{report(res)}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", type=Path, nargs="+", required=True, help="prompt file(s) written by tools/coach_brief.py")
    ap.add_argument("--out", type=Path, help="folder for the messages and the run files")
    ap.add_argument("--at", nargs="+", default=None, help="where the driver is now: a corner (T5), a zone as the brief names it (C2) or a straight (S1); one short message per place")
    ap.add_argument("--at-words", type=int, default=80, help="word limit of a message about one place")
    ap.add_argument("--check", type=Path, help="no model call: check this message file against the brief of the (first) prompt file (with --at: against that place)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent and stop")
    ap.add_argument("--repeat", type=int, default=1, help="messages per prompt and place (to see how much the answer varies)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="high", help="low | medium | high | xhigh | max (empty: not sent)")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--no-fallback", action="store_true", help="do not ask for the server-side refusal fallback")
    a = ap.parse_args(argv)
    places = a.at or [None]
    try:
        if a.check:
            _, _, brief, allowed, limit = prepare(a.prompt[0].read_text(encoding="utf-8"), places[0], a.at_words)
            res = check(a.check.read_text(encoding="utf-8"), brief, word_limit=limit, allowed_corners=allowed)
            print(report(res))
            return 0 if res["ok"] else 1
        if a.dry_run:
            for p in a.prompt:
                for where in places:
                    system, user, _, _, _ = prepare(p.read_text(encoding="utf-8"), where, a.at_words)
                    guard(system, user)
                    kw = request_for(system, user, a.model, a.effort, a.max_tokens, not a.no_fallback)
                    print(f"===== {p.name}{'' if not where else ' at ' + where}: nothing is sent =====\nparameters: " + json.dumps({k: v for k, v in kw.items() if k not in ("system", "messages")}) +
                          f"\n\n--- system ---\n{system}\n\n--- user ---\n{user}\n")
            return 0
        if a.out is None:
            ap.error("--out is needed (the folder for the messages)")
        client, failed = make_client(), 0
        for p in a.prompt:
            for where in places:
                for k in range(a.repeat):
                    failed += not coach_one(client, p, a.out, a, f"_r{k + 1}" if a.repeat > 1 else "", where)["ok"]
        return 1 if failed else 0
    except CoachError as e:
        print(f"coach_llm: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
