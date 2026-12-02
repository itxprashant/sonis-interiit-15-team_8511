"""M1: malformed and degenerate inputs. Does every input give a speakable output, and nothing the TTS should not get?

    python -m eval.experiments.input_robustness.malformed --out DIR        (local: rules-only labels, identity transliteration)

Each case goes through ``sanitize`` and then the rules-only frontend (``render`` with ``rule_labels``), and, unsanitized,
through the same frontend. Checks per output: no exception; not empty when the input has a letter or a digit; no format
residue (``fuzz._RESIDUE``) and no control character; no ASCII digit left (a digit reaches the TTS unread); not longer
than 12 spoken words per input word + 20 (a runaway). The cases are written by hand from the PS's "every output must
work" and the shapes chat models produce; none is an eval reply.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

LONG = ("Aapka refund ₹1,20,000 kal tak aa jayega. Order #A-204 ka status check karne ke liye 1800-180-1961 par call "
        "kijiye ya support@example.in par mail kijiye. ")
CASES = {
    "empty": "", "space": "   ", "newlines": "\n\n\n", "emoji_only": "😊", "emoji_many": "😊🙏✅👍🏽",
    "stars_only": "**", "bullets_only": "- \n- \n-", "dots": "...", "question": "?", "rupee_only": "₹", "hash_only": "#",
    "at_only": "@", "one_digit": "1", "money_only": "₹500", "id_only": "PNR 4521367890", "code_only": "A-204",
    "one_word_en": "OK", "one_word_hi_latin": "ji", "one_word_hi": "हाँ", "one_word_ta": "சரி",
    "long_150": (LONG * 8).strip(), "long_600": (LONG * 30).strip(), "digits_only": "4521367890",
    "url_only": "https://example.com/track?id=A204&x=1", "email_only": "support@example.in",
    "code_block": "```json\n{\"amount\": 500, \"status\": \"paid\"}\n```", "html": "<b>₹500</b> aapke account mein <br> aa gaye",
    "md_table": "| Item | Amount |\n|---|---|\n| Fee | ₹500 |\n| Tax | ₹90 |", "json_line": "{\"reply\": \"Aapka ₹500 refund ho gaya\"}",
    "bangs": "!!!!!!!!", "long_number": "123456789012345678901234567890", "glued_scripts": "आपकाrefund ₹500 है",
    "chinese": "你好 ₹500", "arabic": "مرحبا ₹500", "bengali": "আপনার ₹৫০০ ফেরত", "control": "Aapka\x00 refund\x07 ₹500",
    "tabs": "Fee\t₹500\tTax\t₹90", "rtl_override": "Aapka \u202e₹500\u202c refund", "combining_only": "́́",
    "long_token": "a" * 300, "unbalanced_quote": "Aapka \"refund ₹500 ho gaya", "rupee_run": "₹₹₹ 500",
    "rs_dot": "Rs.", "negative": "-5", "plus91": "+91", "percent": "50%", "half": "½", "math": "2+2=4",
    "infinity": "∞ plans", "nested_md": "***₹500*** __**urgent**__", "heading_only": "### Update", "hr_only": "---",
    "link_only": "[Track order](https://example.com/t/A204)", "numbered": "1. Aadhaar\n2. PAN\n3. ₹500 fee",
    "emoji_digits": "1️⃣ Aadhaar 2️⃣ PAN", "zero_width_only": "\u200b‌‍", "nbsp_only": "   ",
    "shout_ta": "உங்க PAYMENT ₹500 DUE ஆகிடுச்சு", "repeated_word": "ok " * 200,
}


def checks(raw, out, err):
    words = len(raw.split())
    bad = []
    if err:
        bad.append("exception")
    speakable = bool(re.search(r"[^\W_]", raw))
    if speakable and not (out or "").strip():
        bad.append("empty")
    from .fuzz import _RESIDUE
    if out and _RESIDUE.search(out):
        bad.append("residue")
    if out and any(unicodedata.category(c) in ("Cc", "Cf") and c not in "‌‍" for c in out):
        bad.append("control")
    if out and re.search(r"[0-9]", out):
        bad.append("digit_left")
    if out and len(out.split()) > 12 * max(words, 1) + 20:
        bad.append("runaway")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from frontend.common.reading.pipeline import render
    from frontend.common.reading.rule_labels import rule_labels

    from frontend.common.sanitize import sanitize
    rows = []
    for name, raw in CASES.items():
        for arm in ("raw", "san"):
            text = sanitize(raw) if arm == "san" else raw
            out, err = None, None
            try:
                pair = "ta-en" if re.search("[஀-௿]", text) else "hi-en"
                out = render(text, rule_labels(text.split(), pair), pair) if text.strip() else ""
            except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
                err = f"{type(e).__name__}: {e}"
            rows.append({"case": name, "arm": arm, "input": raw, "text": text, "output": out, "error": err, "problems": checks(raw, out, err)})
        from frontend.common.reading.pipeline import Frontend
        speech, route, _seen = Frontend(lambda r, w, p: rule_labels(w, p), sanitize=True).safe_speak(raw, "hi-en")
        rows.append({"case": name, "arm": "safe", "input": raw, "text": raw, "output": speech, "error": None, "route": route,
                         "problems": checks(raw, speech, None) if route != "empty" else []})
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "malformed.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    for arm in ("raw", "san", "safe"):
        rs = [r for r in rows if r["arm"] == arm]
        from collections import Counter
        c = Counter(x for r in rs for x in r["problems"])
        print(arm, f"{sum(not r['problems'] for r in rs)}/{len(rs)} clean", dict(c),
              dict(Counter(r.get("route") for r in rs)) if arm == "safe" else "")
    for r in rows:
        if r["arm"] == "san" and r["problems"]:
            print(" ", r["case"], r["problems"], repr(r["text"][:60]), "->", repr((r["output"] or "")[:80]), r["error"] or "")


if __name__ == "__main__":
    main()
