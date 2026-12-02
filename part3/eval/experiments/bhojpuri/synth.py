"""Deterministic synthetic Bhojpuri set with numbers: every class of the pipeline, gold token labels, no LLM text.

    python -m eval.experiments.bhojpuri.synth [per_class]      # default 60 -> outputs/bhojpuri/synth.jsonl

Provenance (PS section 9): no model writes a sentence here. Each row is a Bhojpuri carrier frame (code, in the register of
the 400-sentence set: voice-agent / everyday Bhojpuri, Devanagari) with typed slots filled by seeded generators (shared.rng.rng_for).
The labels are exact because the generator knows where it put each slot. Names come from the 400-sentence set itself.
The frames are plain code written by a non-native: a Bhojpuri speaker should read them before any number is quoted
(verb forms: बा/बाटे/रहे/होई). There is no gold spoken form: this feeds the pipeline, it is not a score.

Row: id, text, tokens, labels (v7 BIO `B-CLASS.hi`; every span is `.hi` as the tagger has no bho head), facts [{cls, surface, token_span}],
cls (the row's main class), lang "bho", slice "synth", split (70/30 by class, same rule as the eval set).
"""
from __future__ import annotations

import json
import sys

from shared.paths import outputs_for
from shared.rng import rng_for

NAMES = ["सीमा", "रजत", "अजितेश", "सुष्मिता", "सुबेश", "मनोज", "रेखा", "दीपक", "सुनीता", "राजेश", "प्रिया", "अनिल"]
PLACES = ["पटना", "बलिया", "छपरा", "आरा", "गोरखपुर", "बक्सर", "सिवान", "वाराणसी", "रांची", "दिल्ली"]
MONTHS = ["जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]
ITEMS = ["चावल", "आटा", "चीनी", "दूध", "तेल", "दाल"]
LETTERS = ["SBI", "LIC", "ATM", "PNR", "KYC", "OTP", "UPI", "PAN", "HDFC", "IRCTC", "CBSE", "BSNL"]
DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "sbi.co.in"]
ORD = {1: "पहिला", 2: "दूसरा", 3: "तीसरा"}


def _digits(r, n):
    return "".join(str(r.randrange(10)) for _ in range(n))


def _indian(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


# slot makers: rng -> (surface, extra_before_words_unused)
def s_cardinal(r):
    return str(r.choice([r.randrange(2, 99), r.randrange(100, 999), r.randrange(1000, 99999)]))


def s_year(r):
    return str(r.randrange(1947, 2031))


def s_date(r):
    d, m = r.randrange(1, 29), r.choice(MONTHS)
    return r.choice([f"{d} {m}", f"{d} {m} {r.randrange(1950, 2030)}", f"{d:02d}/{r.randrange(1, 13):02d}/{r.randrange(1990, 2030)}"])


def s_time(r):
    return r.choice([f"{r.randrange(1, 13)}.{r.choice(['00', '15', '30', '45'])}", f"{r.randrange(0, 24):02d}:{r.choice(['00', '10', '30', '50'])}", f"{r.randrange(1, 13)}"])


def s_money(r):
    a = r.choice([r.randrange(10, 999), r.randrange(1000, 99999), r.randrange(100000, 9999999)])
    return r.choice([f"₹{_indian(a)}", f"₹{a}", f"{_indian(a)} रुपया", f"Rs. {a}", f"{r.randrange(2, 90)}.{r.randrange(10, 99)} करोड़ रुपया"])


def s_measure(r):
    return r.choice([f"{r.randrange(2, 99)} किलो", f"{r.randrange(1, 9)}.{r.randrange(1, 9)} लीटर", f"{r.randrange(100, 900)} ग्राम"])  # goods units: every frame takes an item


def s_other_measure(r):
    return r.choice([f"{r.randrange(2, 99)}%", f"{r.randrange(10, 400)} किमी", f"{r.randrange(2, 60)}°C"])


def s_fraction(r):
    return r.choice(["1/2", "3/4", "1/4", "2/3", "5/8", f"{r.randrange(1, 9)} 1/2"])


def s_ordinal(r):
    return r.choice([f"{n}वाँ" for n in (5, 6, 7, 8, 9, 10, 11, 12, 15, 20)])


def s_range(r):
    a = r.randrange(2, 50)
    return r.choice([f"{a}-{a + r.randrange(1, 9)}", f"{a} से {a + r.randrange(2, 20)}", f"{(y := r.randrange(1990, 2020))}-{str(y + 1)[2:]}"])


def s_phone(r):
    return r.choice([f"{r.choice('6789')}{_digits(r, 9)}", f"+91 {r.choice('6789')}{_digits(r, 4)} {_digits(r, 5)}", f"0{_digits(r, 2)}-{_digits(r, 8)}"])


def s_id(r):
    return r.choice([f"{_digits(r, 4)} {_digits(r, 4)} {_digits(r, 4)}", "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(5)) + _digits(r, 4) + r.choice("ABCDEFGHJKLMNPRS"),
                     f"PNR {_digits(r, 10)}", f"{r.choice('ABCDEFGH')}{r.choice('ABCDEFGH')}{_digits(r, 6)}", f"{r.choice(['UP', 'BR', 'JH'])}{_digits(r, 2)} {r.choice('ABCDEFG')}{r.choice('ABCDEFG')} {_digits(r, 4)}"])


def s_email(r):
    return f"{r.choice(['ajit', 'seema', 'manoj', 'rekha', 'deepak', 'priya'])}{r.choice(['.', '_', ''])}{r.randrange(1, 9999)}@{r.choice(DOMAINS)}"


def s_letters(r):
    return r.choice(LETTERS)


def s_name(r):
    return r.choice(NAMES)


# (class, leaf label, slot maker, frames); "{}" is the slot, other text is Bhojpuri carrier. Frames hold one slot unless two "{}" are given.
FRAMES: dict[str, tuple] = {
    "CARDINAL": ("CARDINAL", s_cardinal, ["हमरा लगे {} गो किताब बा।", "गाँव में कुल {} लोग रहेला।", "ऊ दुकान से {} गो आम किनलन।", "एह बेर {} जाना आइल रहलन।"]),
    "YEAR": ("DATETIME", s_year, ["हमार बियाह {} में भइल रहे।", "{} के बाद ऊ गाँव छोड़ दिहलन।", "ई मंदिर {} में बनल रहे।", "उनकर जनम {} में भइल।"]),
    "DATE": ("DATETIME", s_date, ["हमार शादी {} के भइल।", "परीक्षा {} से शुरू होई।", "ऊ {} के पटना जइहें।", "रउआ के {} तक आवे के बा।"]),
    "TIME": ("DATETIME", s_time, ["गाड़ी ठीक {} बजे आई।", "रात के {} बजे हमरा किहाँ आइल लोग।", "सबेरे {} बजे उठ जाइब।", "बैठक {} बजे से बा।"]),
    "MONEY": ("MONEY", s_money, ["एकर दाम {} बा।", "हम दुकानदार के {} दिहनीं।", "बिजली के बिल {} आइल बा।", "ओकरा खाता में {} जमा भइल।"]),
    "MEASURE": ("MEASURE", s_measure, ["हम बाजार से {} {} किनलीं।", "दुकान से {} {} मँगवा दीं।", "रोज {} {} चाहीं।"]),
    "MEASURE2": ("MEASURE", s_other_measure, ["रिपोर्ट में {} लिखल बा।", "ओकर नाप {} रहे।", "ऊ कहलन कि {} होई।"]),
    "FRACTION": ("FRACTION", s_fraction, ["खेत के {} हिस्सा हमरा मिलल।", "आधा नाहीं, {} बाँटल गइल।", "कटोरी में {} कप दूध डालीं।"]),
    "ORDINAL": ("ORDINAL", s_ordinal, ["ऊ अपना कक्षा में {} नंबर पर आइल।", "हमनी के {} मंजिल पर रहीलें।", "आजु {} दिन ह।", "ई ओकर {} बेर के कोशिश रहे।"]),
    "RANGE": ("RANGE", s_range, ["बच्चा लोग के उमर {} साल बा।", "{} के बीच में आइल जाई।", "कल {} घंटा काम चली।", "टीम के स्कोर {} रहल।"]),
    "PHONE": ("PHONE", s_phone, ["हमार नंबर {} बा, फोन करब।", "एह नंबर {} पर बात करीं।", "रउआ के {} पर फोन आई।"]),
    "ID": ("ID", s_id, ["हमार आधार {} बा।", "टिकट के नंबर {} ह।", "गाड़ी के नंबर {} बा।", "रउआ के आईडी {} ह, सँभार के रखीं।"]),
    "EMAIL": ("EMAIL", s_email, ["हमार ईमेल {} बा।", "सब कागज {} पर भेज दीं।", "ई-मेल पता {} लिखीं।"]),
    "LETTERS": ("LETTERS", s_letters, ["{} के नंबर कहाँ बा?", "हम {} से पइसा निकललीं।", "ई {} के कार्ड ह।"]),
    "NAME": ("NAME", s_name, ["{} जी कहवाँ रहिहन?", "तोहार भाई {} आजु अइलन।", "हम {} से बतियइनीं।"]),
}
MEASURE_UNITS_NOTE = "MEASURE frames with two slots (qty + item) get the item as plain."


def build_row(cls: str, k: int, r) -> dict:
    leaf, maker, frames = FRAMES[cls]
    frame = r.choice(frames)
    surf = maker(r)
    if frame.count("{}") == 2:  # MEASURE: "{} {}" quantity then item word, e.g. "5 किलो चावल"
        frame = frame.replace("{} {}", "{} " + r.choice(ITEMS), 1)
    before, after = frame.split("{}", 1)
    # the value form spans several whitespace tokens ("5 किलो", "31 दिसंबर 1986"): label every token B- then I-
    b_tok, v_tok, a_tok = before.split(), surf.split(), after.split()
    tokens = b_tok + v_tok + a_tok
    labels = ["HI"] * len(b_tok) + [("B" if n == 0 else "I") + f"-{leaf}.hi" for n in range(len(v_tok))] + ["HI"] * len(a_tok)
    if cls == "NAME":
        labels = ["HI" if "NAME" not in l else l for l in labels]
    text = " ".join(tokens)
    return {"id": f"bhosyn_{cls.lower()}_{k:04d}", "text": text, "tokens": tokens, "labels": labels, "cls": cls.rstrip("2"), "lang": "bho", "slice": "synth",
                "facts": [{"cls": cls.rstrip("2"), "surface": surf, "token_span": [len(b_tok), len(b_tok) + len(v_tok)]}]}


def multi_rows(per: int, r) -> list[dict]:
    """Dense rows: 2-3 facts in one reply (what the real 400 set shows in e.g. bho0003: date + year + time)."""
    combos = [("DATE", "TIME"), ("NAME", "PHONE"), ("MONEY", "DATE"), ("CARDINAL", "MEASURE"), ("ID", "PHONE"), ("TIME", "RANGE"), ("EMAIL", "NAME")]
    rows = []
    for k in range(per):
        c1, c2 = r.choice(combos)
        parts = []
        for c in (c1, c2):
            leaf, maker, _ = FRAMES[c]
            parts.append((leaf, maker(r), c))
        lead = r.choice(["सुनीं, ", "ठीक बा, ", "जी, ", ""])
        tail = r.choice([" ई याद रखब।", " एकदम सही बा।", " बता दीं।", " लिख लीं।"])
        tokens, labels, facts = [], [], []
        for w in lead.split():
            tokens.append(w), labels.append("HI")
        for i, (leaf, surf, c) in enumerate(parts):
            if i:
                for w in r.choice(["आ", "फेर", "आ साथे में"]).split():
                    tokens.append(w), labels.append("HI")
            start = len(tokens)
            for n, w in enumerate(surf.split()):
                tokens.append(w), labels.append(("B" if n == 0 else "I") + f"-{leaf}.hi")
            facts.append({"cls": c, "surface": surf, "token_span": [start, len(tokens)]})
        for w in tail.split():
            tokens.append(w), labels.append("HI")
        rows.append({"id": f"bhosyn_dense_{k:04d}", "text": " ".join(tokens), "tokens": tokens, "labels": labels, "cls": "DENSE", "lang": "bho", "slice": "synth", "facts": facts})
    return rows


def main(per: int = 60) -> None:
    rows = []
    for cls in FRAMES:
        r = rng_for("bhojpuri_synth", cls)
        seen, k, tries = set(), 0, 0
        while k < per and tries < per * 40:  # closed-vocabulary classes (NAME, LETTERS, FRACTION) hold fewer than `per` distinct rows
            tries += 1
            row = build_row(cls, k, r)
            if row["text"] in seen:
                continue
            seen.add(row["text"])
            rows.append(row)
            k += 1
    rows += multi_rows(per * 2, rng_for("bhojpuri_synth", "dense"))
    for _i, row in enumerate(rows):  # 70/30 by class: every 10th..: positions 0-6 validation, 7-9 test within each class run
        row["split"] = "test" if int(row["id"].rsplit("_", 1)[1]) % 10 >= 7 else "validation"
    d = outputs_for("bhojpuri")
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "synth.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(len(rows), "rows ->", d / "synth.jsonl")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
