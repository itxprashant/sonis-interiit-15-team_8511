"""Questions from real Bhojpuri text: the Vaani Bhojpuri transcripts (human-written, licensed; PS section 9 allows them).

    python -m eval.experiments.bhojpuri.real_text mine  --manifest <Bhojpuri_Final_Manifest.csv>     # counts, spoken forms per number
    python -m eval.experiments.bhojpuri.real_text build --manifest <...> [--per-family 120]          # -> outputs/bhojpuri/questionnaire/real/

Why this shape. The transcripts spell numbers out in words (11 of 202,497 contain a digit), so they hold no written forms.
They do hold how Bhojpuri speakers SAY numbers. So: find a numeral phrase in a context that has a written form (a time before
बजे, an amount before रुपया, a count before गो, a duration), replace it with digits, and ask the models how the written form
is said in that reply. The transcriber's own words are the real reading: a human-written reference for the answers, which
Telugu did not have. The digit form is derived (not real); the sentence and the reading are real.

Split (as Telugu round 3): by a hash of the sentence, half "asked" (questions) and half "held-out" (never asked; scoring only).
The 400-sentence set is not in this manifest (checked: 0 overlap).
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import unicodedata

from shared.paths import outputs_for

csv.field_size_limit(10 ** 9)
# numeral words -> value. Hindi forms plus the Bhojpuri / dialect spellings seen in the corpus (counts in README of the run).
UNITS = {
    0: ["शून्य"], 1: ["एक"], 2: ["दो", "दू", "दुई", "दुइ"], 3: ["तीन", "तिन"], 4: ["चार"], 5: ["पाँच", "पांच"],
    6: ["छह", "छः", "छव", "छौ", "छो", "छै"], 7: ["सात"], 8: ["आठ"], 9: ["नौ", "नव"], 10: ["दस"],
    11: ["ग्यारह"], 12: ["बारह"], 13: ["तेरह"], 14: ["चौदह"], 15: ["पंद्रह", "पन्द्रह"], 16: ["सोलह"], 17: ["सत्रह"],
    18: ["अठारह"], 19: ["उन्नीस"], 20: ["बीस"], 25: ["पच्चीस"], 30: ["तीस"], 40: ["चालीस"], 50: ["पचास"], 60: ["साठ"],
    70: ["सत्तर"], 80: ["अस्सी"], 90: ["नब्बे"],
}
GLUED = {"दुगो": 2, "दूगो": 2, "दोगो": 2, "दुनो": 2, "दूनो": 2, "तीनगो": 3, "चारगो": 4, "पाँचगो": 5}   # numeral + classifier
MULT = {"सौ": 100, "हजार": 1000, "हज़ार": 1000, "लाख": 100000, "करोड़": 10 ** 7}
CURRENCY = {"रुपया", "रुपिया", "रुपैया", "रूपया", "रुपये", "रुपए", "रूपये"}
CLOCK = {"बजे", "बजा", "बाजे"}
DURATION = {"घंटा", "घंटे", "दिन", "साल", "महीना", "मिनट", "बरिस", "बरस"}
HALVES = {"डेढ़": 1.5, "डेढ": 1.5, "ढाई": 2.5}

nk = lambda w: unicodedata.normalize("NFD", w).replace("़", "")
WORD = {}
for v, ws in UNITS.items():
    for w in ws:
        WORD[nk(w)] = v
# tens + unit words 21-99 (Hindi forms): from the Hindi verbalizer, so no hand list of 70 words
try:
    from frontend.common.reading.verbalisers import hindi as _HI
    for n in range(21, 100):
        WORD.setdefault(nk(_HI.cardinal(n)), n)
except Exception:  # the verbalizer is only a convenience  # noqa: BLE001, S110 - broad catch kept as in the run; error ignored as in the run
    pass
MULTN = {nk(k): v for k, v in MULT.items()}
GLUEDN = {nk(k): v for k, v in GLUED.items()}


def parse_number(toks, i):
    """numeral phrase at toks[i:] -> (value, end, glued classifier?) or None. Rejects runs of plain numerals ("एक दो तीन")."""
    total = seg = 0
    j, last_unit, hundred, seen = i, False, False, False
    glued = False
    while j < len(toks):
        t = nk(toks[j])
        if t in GLUEDN and not seen:
            total += GLUEDN[t]; seen = True; j += 1; glued = True
            break
        if t in WORD:
            if last_unit:
                return None
            seg += WORD[t]; last_unit = True; seen = True; j += 1
        elif t in MULTN:
            m = MULTN[t]
            if m == 100:
                if hundred or seg >= 100:
                    return None
                seg = (seg or 1) * 100; hundred = True
            else:
                total += (seg or 1) * m; seg = 0; hundred = False
            last_unit = False; seen = True; j += 1
        else:
            break
    if not seen:
        return None
    return total + seg, j, glued


def clean(tok):
    return tok.strip(".,।?!|\"'()[]{}:;-")


def spans_of(sentence):
    """-> list of dict(family, surface, spoken, start, end) found in one transcript"""
    toks = sentence.split()
    ct = [clean(t) for t in toks]
    out, i = [], 0
    while i < len(toks):
        c = nk(ct[i])
        half = None
        # साढ़े N / सवा N / पौने N (before a clock word or a measure) and डेढ़ / ढाई
        if c in ("साढ़े", "साढे", "साढ़े".replace("़", "")) or nk("साढ़े") == c:
            pn = parse_number(ct, i + 1)
            if pn and pn[0] < 1000:
                half = (pn[0] + 0.5, pn[1], "half")
        elif nk("सवा") == c:
            pn = parse_number(ct, i + 1)
            if pn and pn[0] < 100:
                half = (pn[0] + 0.25, pn[1], "quarter")
        elif nk("पौने") == c:
            pn = parse_number(ct, i + 1)
            if pn and 1 <= pn[0] <= 24:
                half = (pn[0] - 0.25, pn[1], "threequarter")
        elif c in {nk(k) for k in HALVES}:
            half = ({nk(k): v for k, v in HALVES.items()}[c], i + 1, "idiom")
        if half:
            v, j, kind = half
            nxt = ct[j] if j < len(ct) else ""
            if nk(nxt) in {nk(x) for x in CLOCK}:
                h = int(v) if kind in ("half", "quarter") else int(v + 0.25)
                mm = {"half": 30, "quarter": 15, "threequarter": 45}.get(kind)
                if mm is not None and 1 <= h <= 24:
                    out.append({"family": "time", "surface": f"{h - (1 if kind == 'threequarter' else 0)}:{mm:02d}" if kind != "threequarter" else f"{h - 1}:{mm}",
                                    "spoken": " ".join(toks[i:j]), "start": i, "end": j, "ctx": nxt})
                    i = j; continue
            elif nk(nxt) in {nk(x) for x in DURATION} | {nk(x) for x in CURRENCY} | {nk("हजार"), nk("लाख"), nk("सौ")} and kind in ("half", "idiom"):
                out.append({"family": "qty", "surface": f"{v:g}", "spoken": " ".join(toks[i:j]), "start": i, "end": j, "ctx": nxt})
                i = j; continue
            i += 1; continue
        if i and (nk(ct[i - 1]) in WORD or nk(ct[i - 1]) in GLUEDN):      # "सात चार बजे" is an enumeration, not a number
            i += 1; continue
        pn = parse_number(ct, i)
        if not pn:
            i += 1; continue
        v, j, glued = pn
        nxt = nk(ct[j]) if j < len(ct) else ""
        spoken = " ".join(toks[i:j])
        if nxt in {nk(x) for x in CLOCK} and 1 <= v <= 24:
            out.append({"family": "time", "surface": f"{v} {ct[j]}", "spoken": spoken + " " + toks[j], "start": i, "end": j + 1, "ctx": ct[j]})
            i = j + 1; continue
        if nxt in {nk(x) for x in CURRENCY} and v >= 1:
            out.append({"family": "amount", "surface": f"{v} {ct[j]}", "spoken": spoken + " " + toks[j], "start": i, "end": j + 1, "ctx": ct[j]})
            i = j + 1; continue
        if nxt in {nk(x) for x in DURATION} and 2 <= v <= 100 and not glued:
            out.append({"family": "duration", "surface": f"{v} {ct[j]}", "spoken": spoken + " " + toks[j], "start": i, "end": j + 1, "ctx": ct[j]})
            i = j + 1; continue
        if (nxt == nk("गो") or glued) and 2 <= v <= 99:
            end = j + (1 if nxt == nk("गो") else 0)
            surf = f"{v} गो" if nxt == nk("गो") else f"{v} गो"  # noqa: RUF034 - both branches kept as written
            out.append({"family": "count", "surface": surf, "spoken": " ".join(toks[i:end]), "start": i, "end": end, "ctx": "गो"})
            i = max(end, i + 1); continue
        i = max(j, i + 1)
    return out


def load(manifest):
    seen, rows = set(), []
    with open(manifest, encoding="utf-8-sig", newline="") as f:
        for x in csv.DictReader(f):
            t = x["transcript"].strip()
            if t and t not in seen:
                seen.add(t); rows.append((t, x["district"], x["pair_id"]))
    return rows


def half_of(sentence):
    return "asked" if int(hashlib.sha256(sentence.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "heldout"


def mine(a):
    rows = load(a.manifest)
    fam, forms = collections.Counter(), collections.defaultdict(collections.Counter)
    n_sent = 0
    for t, _d, _ in rows:
        sp = spans_of(t)
        n_sent += bool(sp)
        for s in sp:
            fam[s["family"]] += 1
            forms[s["family"]][s["spoken"]] += 1
    print(len(rows), "unique transcripts;", n_sent, "hold a numeral span;", dict(fam))
    for f, c in forms.items():
        print(f"\n== {f}: {len(c)} distinct spoken forms; top 25"); print("  ", c.most_common(25))


def build(a):
    rows = load(a.manifest)
    by = collections.defaultdict(lambda: collections.defaultdict(list))     # family -> (surface, spoken) -> sentences
    for t, d, _pid in rows:
        for s in spans_of(t):
            by[s["family"]][(s["surface"], s["spoken"])].append((t, d, s))
    out = outputs_for("bhojpuri") / "questionnaire" / "real"
    out.mkdir(parents=True, exist_ok=True)
    pool = []
    for fam, forms in by.items():
        # one question per (written surface); the real reading is the most frequent spoken form for that surface in the sentence's half
        surfaces = collections.defaultdict(list)
        for (surf, spoken), ex in forms.items():
            surfaces[surf].append((len(ex), spoken, ex))
        ranked = sorted(surfaces.items(), key=lambda kv: -sum(n for n, _, _ in kv[1]))
        for k, (_surf, vs) in enumerate(ranked):
            for h in ("asked", "heldout"):
                cand = [(n, sp, [e for e in ex if half_of(e[0]) == h]) for n, sp, ex in vs]
                cand = [(len([e for e in ex]), sp, ex) for n, sp, ex in cand if ex]
                if not cand:
                    continue
                cand.sort(key=lambda x: (-x[0], x[1]))
                _n, sp, ex = cand[0]
                t, d, s = min(ex, key=lambda e: (len(e[0]), e[0]))       # the shortest real sentence for the form
                toks = t.split()
                written_ctx = " ".join(toks[:s["start"]] + [s["surface"]] + toks[s["end"]:])
                pool.append({"family": fam, "half": h, "surface": s["surface"], "spoken_real": sp, "n_real": sum(len(e[2]) for e in cand),
                                 "spoken_variants": {x[1]: x[0] for x in cand}, "sentence_real": t, "sentence_written": written_ctx, "district": d,
                                 "rank": k})
    pool.sort(key=lambda r: (r["family"], r["half"], r["rank"]))
    kept = []
    quota = collections.Counter()
    for r in pool:
        if quota[(r["family"], r["half"])] < a.per_family:
            quota[(r["family"], r["half"])] += 1
            kept.append(r)
    with open(out / "real_pool.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print("pool:", dict(collections.Counter((r["family"], r["half"]) for r in kept)), "->", out / "real_pool.jsonl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["mine", "build"])
    p.add_argument("--manifest", required=True)
    p.add_argument("--per-family", type=int, default=120)
    a = p.parse_args()
    {"mine": mine, "build": build}[a.cmd](a)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
