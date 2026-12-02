"""Map token_gold_425 13-label gold onto TAGGER_CLASSES plus a spoken-lang head.

Source: ``member_b/p3-tag-eval`` ``bench_tag/code/eval_set.jsonl`` (now ``gold/``), kept as
``gold/source_v13/eval_set.v13.jsonl`` (425 rows, 8477 tokens).

HI / EN / TA / O are splits, not PLAIN. Every token gets ``lang`` ∈ hi,en,ta:
the language the span should be spoken in to fit the surrounding text.
UPI handles fold into EMAIL (same ``x@y`` shape as mail).

  python -m tagger.data.token_gold_425.from_bench
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from shared.paths import TOKEN_GOLD
from shared.semiotic import TAGGER_CLASSES, TAGGER_LANGS

SOURCE = TOKEN_GOLD / "gold" / "source_v13" / "eval_set.v13.jsonl"
DEST = TOKEN_GOLD / "gold" / "eval_set.jsonl"
FEWSHOT_SOURCE = TOKEN_GOLD / "gold" / "source_v13" / "fewshot.v13.jsonl"
FEWSHOT_DEST = TOKEN_GOLD / "gold" / "fewshot.jsonl"

BENCH_BASES: frozenset[str] = frozenset(
    {
        "HI",
        "EN",
        "TA",
        "O",
        "NAME",
        "ABBR",
        "AMT",
        "TIME",
        "DATE",
        "PCT",
        "NUM",
        "ID",
        "UPI",
    }
)

# Type is 1:1. Lang still has to be filled for tokens with no .hi/.en suffix.
DIRECT: dict[str, str] = {
    "NAME": "NAME",
    "ABBR": "ABBREVIATION",
    "AMT": "MONEY",
    "TIME": "DATETIME",
    "DATE": "DATETIME",
    "PCT": "MEASURE",
}

# One source label, several of ours. Walked on the full 425-row set.
SPLITS: frozenset[str] = frozenset({"HI", "EN", "TA", "O", "NUM", "ID", "UPI"})

LANG_FROM_BASE: dict[str, str] = {"HI": "hi", "EN": "en", "TA": "ta"}
PAIR_NATIVE: dict[str, str] = {"hi-en": "hi", "ta-en": "ta", "hi": "hi", "ta": "ta", "en": "en"}

# EN/HI/TA acronyms said as letter names. Brands (Netflix, SBI, HDFC) stay PLAIN.
# Extra from a pass over allcaps EN in the set: ATM DTH PPF NPS SHG HR OPD COD
# PUC RTO FD EB NCB BMI ETA YTD NAV BP DMK RCB PSK DCP SCA.
# Spoken words stay PLAIN: txn (transaction), AC / A/C (account or air-con).
LETTERS_WORDS: frozenset[str] = frozenset(
    {
        "otp",
        "emi",
        "upi",
        "pan",
        "sms",
        "fir",
        "awb",
        "id",
        "qr",
        "pnr",
        "uan",
        "pf",
        "kyc",
        "ifsc",
        "cvv",
        "pin",
        "gst",
        "imei",
        "url",
        "sim",
        "neo",
        "llpin",
        "gstin",
        "cin",
        "din",
        "tan",
        "atm",
        "dth",
        "ppf",
        "nps",
        "shg",
        "hr",
        "opd",
        "cod",
        "puc",
        "rto",
        "fd",
        "eb",
        "ncb",
        "bmi",
        "eta",
        "ytd",
        "nav",
        "bp",
        "dmk",
        "rcb",
        "psk",
        "dcp",
        "sca",
    }
)

# Physical / data / land / duration units. Number + unit → MEASURE.
# Percent usually arrives as PCT already. Clock + hrs stays DATETIME (absorb skips it).
UNIT_WORDS: frozenset[str] = frozenset(
    {
        "gb",
        "mb",
        "kb",
        "tb",
        "km",
        "kg",
        "cm",
        "mm",
        "mg",
        "ml",
        "km/h",
        "kmph",
        "mph",
        "%",
        "percent",
        "प्रतिशत",
        "சதவீத",
        "சதவீதம்",
        "किलो",
        "किमी",
        "किलोमीटर",
        "मीटर",
        "கிமீ",
        "கிலோ",
        "acre",
        "acres",
        "ஏக்கர்",
        "ஏக்கரில்",
        "एकड़",
        "hectare",
        "hectares",
        "sqft",
        "sq.ft",
        "quintal",
        "units",
        "unit",
        "அடி",
        "minute",
        "minutes",
        "min",
        "mins",
        "hour",
        "hours",
        "நிமிஷம்",
        "நிமிஷத்துல",
    }
)

# Duration words that are also ordinary vocabulary. Attach only after a number
# (`2 hours`, `3 din`, `1.5 மணி நேரம்`). Standalone `மாதம்` / `ஆண்டு` stay PLAIN.
DURATION_ATTACH: frozenset[str] = frozenset(
    {
        "hr",
        "hrs",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "yr",
        "yrs",
        "second",
        "seconds",
        "sec",
        "ghante",
        "ghanta",
        "saal",
        "mahine",
        "din",
        "மணி",
        "நேரம்",
        "நேரத்தில்",
        "நாள்",
        "நாள்கள்",
        "மாதம்",
        "மாதங்கள்",
        "மாதங்களுக்குள்",
        "ஆண்டு",
        "ஆண்டுகள்",
        "ஆண்டுக்கு",
        "ஆண்டுகளாக",
        "ஆண்டுகளுக்கும்",
    }
)

_CLOCK = re.compile(r"^\d{1,2}[:.]\d{2}(?:\s*[ap]m)?$", re.IGNORECASE)
_CLOCK_HRS = frozenset({"hrs", "hr", "மணி"})

# Scale words that stay on a MEASURE span when a unit follows (5 lakh acres).
SCALE_WORDS: frozenset[str] = frozenset(
    {
        "lakh",
        "lakhs",
        "lac",
        "lacs",
        "crore",
        "crores",
        "cr",
        "லட்சம்",
        "கோடி",
        "ஆயிரம்",
        "लाख",
        "करोड़",
        "हजार",
        "हज़ार",
    }
)

_GLUED_UNIT = re.compile(
    r"\d.+(?:kg|km|cm|mm|mg|ml|gb|mb|kb|°c|किमी|கிமீ)\.?$",
    re.IGNORECASE,
)
_ORDINAL_TAIL = re.compile(
    r"(?:st|nd|rd|th|वीं|वें|वां|वाँ|आं|ஆம்|வது|முதல்)$",
    re.IGNORECASE,
)
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_DASH_RANGE = re.compile(r"\d+\s*[-–]\s*\d")
_SCORE_SLASH = re.compile(r"^\d+(?:\.\d+)?/\d+(?:\.\d+)?$")
_FRAC_DEN = frozenset({"2", "3", "4", "8", "16"})


def bench_base(label: str) -> str:
    return label.split(".", 1)[0]


def bench_lang(label: str) -> str | None:
    if "." not in label:
        return None
    s = label.split(".", 1)[1]
    return s if s in TAGGER_LANGS else None


def _strip(tok: str) -> str:
    return re.sub(r"^[(\[]+|[.,!?;:)\]%]+$", "", tok.strip())


def _norm(tok: str) -> str:
    return _strip(tok).lower()


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def pair_native(pair: str | None) -> str:
    if not pair:
        return "en"
    return PAIR_NATIVE.get(pair, "hi" if pair.startswith("hi") else "ta" if pair.startswith("ta") else "en")


def map_num(tok: str) -> str:
    s = _strip(tok)
    if not re.search(r"\d", tok):
        return "CARDINAL"
    compact = re.sub(r"[^\d./xX-–]", "", s)
    if _ORDINAL_TAIL.search(s):
        return "ORDINAL"
    if _GLUED_UNIT.search(s):
        return "MEASURE"
    if _DASH_RANGE.search(s) or re.fullmatch(r"(?:19|20)\d{2}-\d{2,4}", s):
        return "RANGE"
    if _SCORE_SLASH.match(compact):
        den = compact.split("/")[-1]
        if den in _FRAC_DEN:
            return "FRACTION"
        return "RANGE"
    if _YEAR.match(_digits(s)) and "-" not in s:
        return "DATETIME"
    return "CARDINAL"


def map_upi(tok: str) -> str:
    """UPI handles share EMAIL. The type sits on the whole ``x@y`` token."""
    return "EMAIL"


def looks_phone_text(s: str) -> bool:
    d = _digits(s)
    if re.search(r"1800|1860|1868", s):
        return True
    if s.strip().startswith("+91") or (d.startswith("91") and len(d) >= 12):
        return True
    if len(d) == 10 and d[:1] in "6789":
        return True
    return bool(len(d) == 11 and d.startswith("0") and d[1:2] in "6789")


def looks_phone_token(tok: str) -> bool:
    s = _strip(tok)
    if re.match(r"[A-Za-z]", s) and not s.startswith("+"):
        return False
    return looks_phone_text(s)


def id_run_tag(tokens: list[str]) -> str:
    joined = "".join(_strip(t) for t in tokens)
    lettered = [
        t
        for t in tokens
        if re.search(r"[A-Za-z]", _strip(t)) and not _strip(t).startswith("+")
    ]
    if lettered and not any(_strip(t).startswith("+") for t in tokens):
        return "ID"
    if any(looks_phone_token(t) for t in tokens) or looks_phone_text(joined):
        return "PHONE"
    return "ID"


def map_word(tok: str, nxt: str | None, source: str) -> str:
    """HI / EN / TA: LETTERS, MEASURE (unit or scale+unit), else PLAIN. O is PLAIN.

    LETTERS only on EN (and Latin allcaps on TA). Hindi ``din`` is the word
    for day, not the DIN acronym.
    """
    s = _norm(tok)
    raw = _strip(tok)
    if source == "EN" and (s in LETTERS_WORDS or raw.lower() in LETTERS_WORDS):
        return "LETTERS"
    if (
        source == "TA"
        and re.fullmatch(r"[A-Z]{2,8}", raw)
        and s in LETTERS_WORDS
    ):
        return "LETTERS"
    nxt_n = _norm(nxt) if nxt else ""
    nxt_raw = _strip(nxt) if nxt else ""
    if s in UNIT_WORDS or raw in UNIT_WORDS:
        return "MEASURE"
    if (s in SCALE_WORDS or raw in SCALE_WORDS) and (
        nxt_n in UNIT_WORDS or nxt_raw in UNIT_WORDS
    ):
        return "MEASURE"
    return "PLAIN"


def fill_langs(gold: list[str], pair: str | None) -> list[str]:
    """Spoken lang for every token. Suffix, else HI/EN/TA, else neighbours, else pair native."""
    n = len(gold)
    native = pair_native(pair)
    langs: list[str | None] = [None] * n
    word_langs: list[str | None] = [None] * n
    for i, g in enumerate(gold):
        suffix = bench_lang(g)
        b = bench_base(g)
        if suffix:
            langs[i] = suffix
        if b in LANG_FROM_BASE:
            word_langs[i] = LANG_FROM_BASE[b]
            if langs[i] is None:
                langs[i] = word_langs[i]
    for i in range(n):
        if langs[i] is not None:
            continue
        left = next((word_langs[j] for j in range(i - 1, -1, -1) if word_langs[j]), None)
        right = next((word_langs[j] for j in range(i + 1, n) if word_langs[j]), None)
        if left and right and left != right:
            langs[i] = native
        else:
            langs[i] = left or right or native
    return [x if x is not None else native for x in langs]


def _is_unit_next(tok: str) -> bool:
    s = _norm(tok)
    raw = _strip(tok)
    return s in UNIT_WORDS or raw in UNIT_WORDS or s in DURATION_ATTACH or raw in DURATION_ATTACH


def _absorb_measure(tokens: list[str], types: list[str]) -> None:
    n = len(types)
    for k in range(n - 1):
        nxt = _norm(tokens[k + 1])
        unit_next = _is_unit_next(tokens[k + 1])
        scale_here = _norm(tokens[k]) in SCALE_WORDS or _strip(tokens[k]) in SCALE_WORDS
        if scale_here and unit_next:
            types[k] = types[k + 1] = "MEASURE"
            if k > 0 and types[k - 1] in {"CARDINAL", "MEASURE"}:
                types[k - 1] = "MEASURE"
        elif types[k] in {"CARDINAL", "MEASURE"} and unit_next:
            if _CLOCK.match(_strip(tokens[k])) and nxt in _CLOCK_HRS:
                continue
            types[k] = types[k + 1] = "MEASURE"


def remap_labels(
    tokens: list[str],
    gold: list[str],
    pair: str | None = None,
) -> tuple[list[str], list[str]]:
    if len(tokens) != len(gold):
        raise ValueError(f"token/gold length {len(tokens)} != {len(gold)}")
    n = len(tokens)
    bases = [bench_base(g) for g in gold]
    unknown = sorted({b for b in bases if b not in BENCH_BASES})
    if unknown:
        raise ValueError(f"unknown bench labels: {unknown}")
    types: list[str] = [""] * n
    i = 0
    while i < n:
        b = bases[i]
        if b in {"HI", "EN", "TA"}:
            nxt = tokens[i + 1] if i + 1 < n else None
            types[i] = map_word(tokens[i], nxt, b)
            i += 1
            continue
        if b == "O":
            types[i] = "PLAIN"
            i += 1
            continue
        if b == "NUM":
            types[i] = map_num(tokens[i])
            i += 1
            continue
        if b == "UPI":
            types[i] = map_upi(tokens[i])
            i += 1
            continue
        if b == "ID":
            j = i + 1
            while j < n and bases[j] == "ID":
                j += 1
            tag = id_run_tag(tokens[i:j])
            for k in range(i, j):
                types[k] = tag
            i = j
            continue
        types[i] = DIRECT[b]
        i += 1
    _absorb_measure(tokens, types)
    langs = fill_langs(gold, pair)
    return types, langs


def remap_row(row: dict) -> dict:
    types, langs = remap_labels(row["tokens"], row["gold"], row.get("pair"))
    out = dict(row)
    out["gold"] = types
    out["lang"] = langs
    return out


def verify_mapped(row: dict) -> None:
    gold = row["gold"]
    langs = row["lang"]
    if len(gold) != len(row["tokens"]) or len(langs) != len(row["tokens"]):
        raise AssertionError(f"{row.get('id')}: length mismatch")
    bad = [g for g in gold if g not in TAGGER_CLASSES]
    if bad:
        raise AssertionError(f"{row.get('id')}: not TAGGER_CLASSES {bad}")
    bad_l = [x for x in langs if x not in TAGGER_LANGS]
    if bad_l:
        raise AssertionError(f"{row.get('id')}: lang not in {TAGGER_LANGS} {bad_l}")


def remap_file(src: Path, dst: Path) -> tuple[int, int]:
    rows = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(remap_row(json.loads(line)))
    for row in rows:
        verify_mapped(row)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(rows), sum(len(r["gold"]) for r in rows)


def audit_source(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for g in row["gold"]:
                b = bench_base(g)
                if b not in BENCH_BASES:
                    raise ValueError(f"{row.get('id')}: unknown bench label {g}")
                counts[b] = counts.get(b, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=SOURCE)
    p.add_argument("--dst", type=Path, default=DEST)
    p.add_argument("--check", action="store_true", help="audit source tags only")
    args = p.parse_args(argv)
    counts = audit_source(args.src)
    print("source bases", dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))))
    if args.check:
        return 0
    n, t = remap_file(args.src, args.dst)
    print(f"wrote {args.dst} {n} items {t} tokens")
    if FEWSHOT_SOURCE.exists() and args.src == SOURCE:
        nf, tf = remap_file(FEWSHOT_SOURCE, FEWSHOT_DEST)
        print(f"wrote {FEWSHOT_DEST} {nf} items {tf} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
