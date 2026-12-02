"""Writes proposed_regress_rows.jsonl: tagger regression rows for homographs (a word spelled the same in romanised Hindi / Tamil
and in English). TEST rows only: they never enter training. The word under test is marked [[like this]]; word_index is its
whitespace-token index.

    PYTHONPATH=. python -m eval.experiments.homograph_audit.propose_rows
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent

# (form, pair, text, expect_lang)   expect_lang hi / ta: the word is Hindi / Tamil (target); en: it is English (contrast)
ROWS = [
    # --- hi-en
    ("tab", "hi-en", "jab tak aap nahi aate [[tab]] tak main ruka rahunga", "hi"),
    ("tab", "hi-en", "pehle OTP daalo [[tab]] aapko refund milega", "hi"),
    ("tab", "hi-en", "mera samsung [[tab]] kal se charge nahi ho raha", "en"),
    ("to", "hi-en", "agar aap kal aao [[to]] main bata dunga", "hi"),
    ("to", "hi-en", "paisa kat gaya [[to]] mujhe refund chahiye", "hi"),
    ("to", "hi-en", "please send the receipt [[to]] my email", "en"),
    ("the", "hi-en", "hum kal wahan [[the]] jab payment hua", "hi"),
    ("the", "hi-en", "aap kahan [[the]] jab call aaya", "hi"),
    ("the", "hi-en", "please share [[the]] ticket number", "en"),
    ("do", "hi-en", "mujhe [[do]] roti aur ek sabzi chahiye", "hi"),
    ("do", "hi-en", "[[do]] not share your password with anyone", "en"),
    ("main", "hi-en", "[[main]] kal subah aapko call karunga", "hi"),
    ("main", "hi-en", "[[main]] gate pe guard se milna", "en"),
    ("me", "hi-en", "paisa mere account [[me]] aa gaya", "hi"),
    ("me", "hi-en", "please call [[me]] after lunch", "en"),
    ("hi", "hi-en", "aap [[hi]] bata sakte hain ki kya hua", "hi"),
    ("hi", "hi-en", "[[hi]] sir, your order is on the way", "en"),
    ("is", "hi-en", "[[is]] baar payment fail ho gaya", "hi"),
    ("is", "hi-en", "this [[is]] the final reminder", "en"),
    ("are", "hi-en", "[[are]] bhai ruko zara", "hi"),
    ("are", "hi-en", "how [[are]] you sir, kaise hain", "en"),
    ("he", "hi-en", "ye sahi [[he]] ya nahi batao", "hi"),
    ("he", "hi-en", "[[he]] said the parcel will come tomorrow", "en"),
    ("pass", "hi-en", "mera ghar aapke [[pass]] hi hai", "hi"),
    ("pass", "hi-en", "show your boarding [[pass]] at the gate", "en"),
    ("door", "hi-en", "station yahan se bahut [[door]] hai", "hi"),
    ("door", "hi-en", "delivery boy ne [[door]] pe knock kiya", "en"),
    ("mat", "hi-en", "yeh OTP kisi ko [[mat]] batana", "hi"),
    ("mat", "hi-en", "bathroom ka rubber [[mat]] kharab ho gaya", "en"),
    ("log", "hi-en", "bahut saare [[log]] line mein khade hain", "hi"),
    ("log", "hi-en", "app ka error [[log]] bhej dijiye", "en"),
    ("bar", "hi-en", "ek [[bar]] aur try kijiye", "hi"),
    ("bar", "hi-en", "wo kal raat [[bar]] mein tha", "en"),
    ("us", "hi-en", "[[us]] din aapko call aaya tha", "hi"),
    ("us", "hi-en", "please give [[us]] some time", "en"),
    ("so", "hi-en", "bachcha abhi [[so]] gaya hai", "hi"),
    ("so", "hi-en", "[[so]] please update your KYC today", "en"),
    ("per", "hi-en", "aap ghar [[per]] hi rukiye", "hi"),
    ("per", "hi-en", "charge is ₹50 [[per]] day", "en"),
    ("bas", "hi-en", "[[bas]] ek minute ruko", "hi"),
    ("lag", "hi-en", "mujhe lagta hai kuch [[lag]] gaya hai", "hi"),
    ("lag", "hi-en", "network mein bahut [[lag]] aa raha hai", "en"),
    # --- ta-en
    ("than", "ta-en", "naan [[than]] anga poonen", "ta"),
    ("than", "ta-en", "avan en annan [[than]] da", "ta"),
    ("than", "ta-en", "this plan is cheaper [[than]] the old one", "en"),
    ("ipo", "ta-en", "[[ipo]] neenga enga irukeenga", "ta"),
    ("ipo", "ta-en", "[[ipo]] dhan paartha, bill pay panniten", "ta"),
    ("IPO", "ta-en", "Tata Capital [[IPO]] next week open aagum", "en"),
    ("ur", "ta-en", "en [[ur]] Madurai pakkathula irukku", "ta"),
    ("ur", "ta-en", "please send [[ur]] details to the bank", "en"),
    ("man", "ta-en", "intha [[man]] romba nalla irukku", "ta"),
    ("man", "ta-en", "he is a good [[man]] sir", "en"),
    ("thu", "ta-en", "[[thu]] ennada ithu, romba mosam", "ta"),
    ("per", "ta-en", "unga [[per]] enna sir", "ta"),
    ("per", "ta-en", "charge is ₹50 [[per]] day sir", "en"),
    ("en", "ta-en", "[[en]] veetuku vaanga", "ta"),
    ("en", "ta-en", "bus is [[en]] route to Chennai now", "en"),
    ("sir", "ta-en", "[[sir]] naan ippo vandhuten", "en"),
]


def main():
    out = []
    for n, (form, pair, text, lang) in enumerate(ROWS):
        m = re.search(r"\[\[(.+?)\]\]", text)
        before = text[:m.start()].split()
        clean = text.replace("[[", "").replace("]]", "")
        idx = len(before)
        assert clean.split()[idx] == m.group(1), text
        assert form.lower() == m.group(1).lower(), (form, text)
        out.append({"id": f"homograph-{n:03d}", "family": "homograph_lang", "form": form, "kind": "target" if lang != "en" else "contrast",
                        "pair": pair, "text": clean, "word_index": idx, "expect_lang": lang})
    with open(HERE / "proposed_regress_rows.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out)
    print(len(out), "rows")


if __name__ == "__main__":
    main()
