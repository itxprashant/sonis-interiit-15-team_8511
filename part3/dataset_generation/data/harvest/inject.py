"""Closed-inventory NSW inject. Surfaces are a function of index, not sampled IDs."""

from __future__ import annotations

from dataset_generation.data.harvest.coarse import coarse_tag
from dataset_generation.data.harvest.const import INJECT_N
from dataset_generation.data.harvest.text import n_words
from shared.rng import rng_for, seeded_take

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NAMES = (
    "rahul",
    "priya",
    "arjun",
    "meena",
    "karthik",
    "lakshmi",
    "amit",
    "divya",
    "suresh",
    "ananya",
    "ravi",
    "nisha",
    "vijay",
    "pooja",
    "sanjay",
    "kavya",
)
_BANKS = ("icici", "sbi", "hdfc", "axis", "pnb", "kotak", "yesbank", "idfc")
_AIR = ("6E", "AI", "UK", "SG", "I5", "QP")
_STATE = ("MH", "TN", "KA", "DL", "UP", "BR", "GJ", "WB", "RJ", "AP")


def _pan(i: int) -> str:
    five = "".join(_LETTERS[(i + j * 7) % 26] for j in range(5))
    return f"{five}{(1000 + i * 17) % 10000:04d}{_LETTERS[i % 26]}"


def _ifsc(i: int) -> str:
    bank = ("SBIN", "HDFC", "ICIC", "UTIB", "PUNB")[i % 5]
    return f"{bank}0{(100000 + i * 41) % 1000000:06d}"[:11]


def _upi(i: int) -> str:
    return f"{_NAMES[i % len(_NAMES)]}@ok{_BANKS[i % len(_BANKS)]}"


def _phone(i: int) -> str:
    n = 9000000000 + (i * 104729) % 999999999
    s = f"{n:010d}"
    return f"+91 {s[:5]} {s[5:]}"


def _vehicle(i: int) -> str:
    st = _STATE[i % len(_STATE)]
    return f"{st}{(i % 99) + 1:02d}{_LETTERS[i % 26]}{_LETTERS[(i * 3) % 26]}{(1000 + i * 13) % 10000:04d}"


def _pnr(i: int) -> str:
    return f"PNR {(100000 + i * 97) % 1000000:06d}"


def _flight(i: int) -> str:
    return f"{_AIR[i % len(_AIR)]} {(200 + i * 3) % 9000:03d}"


def _pin(i: int) -> str:
    return f"PIN {(110001 + i * 137) % 900000:06d}"


def _money(i: int) -> str:
    opts = (
        "₹2.5 cr",
        "Rs 450",
        "₹1,20,000",
        "₹75",
        "INR 3.5 lakh",
        "$20",
        "₹999",
        "Rs 1.5 cr",
        "₹50,000",
        "₹8.25 lakh",
    )
    return opts[i % len(opts)]


def _time(i: int) -> str:
    h = 1 + (i % 12)
    m = (i * 5) % 60
    am = "am" if i % 2 == 0 else "pm"
    return f"{h}:{m:02d} {am}"


def _score(i: int) -> str:
    return f"{(i * 3) % 250}/{(i % 10)}"


def _range(i: int) -> str:
    a = 2010 + (i % 14)
    return f"{a}-{a + 1 + (i % 4)}"


# Plan examples: UPI, PNR, VEHICLE, PAN, PHONE, PIN, IFSC, FLIGHT × 200, plus 100×4.
_KINDS: tuple[tuple[str, int, object], ...] = (
    ("upi", 200, _upi),
    ("pnr", 200, _pnr),
    ("vehicle", 200, _vehicle),
    ("pan", 200, _pan),
    ("phone", 200, _phone),
    ("pin", 200, _pin),
    ("ifsc", 200, _ifsc),
    ("flight", 200, _flight),
    ("money", 100, _money),
    ("time", 100, _time),
    ("score", 100, _score),
    ("range", 100, _range),
)


def inventory() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for kind, n, fn in _KINDS:
        for i in range(n):
            out.append((kind, fn(i)))  # type: ignore[operator]
    assert len(out) == INJECT_N, len(out)
    return out


def inject_into(rows: list[dict]) -> list[dict]:
    """Stamp 2,000 closed spans onto ta (then others) that lack id/phone/money."""

    spans = inventory()
    prefer = [
        r
        for r in rows
        if r["slice"] in {"ta", "ta-en"}
        and not {"id", "phone", "money"} & set(r["nsw_buckets"])
        and not r.get("has_inject")
        and n_words(r["text"]) <= 36
    ]
    prefer_ids = {r["id"] for r in prefer}
    rest = [
        r
        for r in rows
        if r["id"] not in prefer_ids
        and not r.get("has_inject")
        and n_words(r["text"]) <= 36
    ]
    rng = rng_for("inject")
    hosts = seeded_take(prefer, len(spans), rng)
    if len(hosts) < len(spans):
        extra = seeded_take(rest, len(spans) - len(hosts), rng_for("inject", "extra"))
        hosts = hosts + extra
    host_ids = {r["id"] for r in hosts[: len(spans)]}
    by_id = {r["id"]: dict(r) for r in rows}
    for host, (kind, surface) in zip(hosts, spans, strict=False):
        row = by_id[host["id"]]
        text = f"{row['text'].rstrip()} {surface}"
        tagged = coarse_tag(
            text,
            matrix_hint=row["matrix_lang"],
            slice_hint=row["slice"],
            name_source="name" in row["nsw_buckets"],
        )
        row["text"] = text
        row["has_inject"] = True
        row["inject_kind"] = kind
        row.update(tagged)
        by_id[host["id"]] = row
    out = []
    for r in rows:
        out.append(by_id[r["id"]] if r["id"] in host_ids else r)
    return out
