"""Inputs of the written-form study (CPU): which English words, in which replies, and the texts of each arm.

    python -m eval.experiments.written_form.build targets            # replies + English words -> inputs/
    python -m eval.experiments.written_form.build arms --spell <spell.jsonl> --design e1    # request table of a design

A *target* is a plain word the gold labels mark English (``EN``) that is written in Latin letters in the gold spoken text
(``normalised``): ``payment``, ``Sorry,``, ``account-ல`` (core ``account``, glued Tamil suffix kept). Acronyms in capitals,
single letters, symbols, names and fact readings are not targets: they are other decisions (letters, names, facts).

Only the eval set's ``validation`` split is read. ``test`` (and so the mid-term listening replies) is never opened here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from eval.experiments.written_form.keys import lev, native_key
from eval.runner.data import gold_labels
from shared.paths import EVAL_DATA
from shared.rng import rng_for, seeded_take

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
LATIN_CORE = re.compile(r"^([^A-Za-z]*)([A-Za-z](?:[A-Za-z'’]*[A-Za-z])?(?:-[A-Za-z]+)*)(.*)$")
NATIVE = {"hi-en": re.compile(r"[ऀ-ॿ]"), "ta-en": re.compile(r"[஀-௿]")}
LANG = {"hi-en": "hi", "ta-en": "ta"}
AGENT_SOURCES = ("gemma", "cucom_agent", "handwritten_eval")     # agent-side replies, the PS's kind of text


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def word_fold(key: str) -> str:
    """Held-out fold of a word type, fixed by its spelling alone: 'train' (80%) or 'heldout' (20%)."""
    h = int(hashlib.sha256(f"4|written_form|{key}".encode()).hexdigest()[:8], 16)
    return "heldout" if h % 5 == 0 else "train"


# ----------------------------------------------------------------------------------------------------------- targets
def split_token(tok: str, pair: str):
    """'account-ல' -> ('', 'account', '-ல'); None when the token is not a plain Latin word (+ punctuation / Indic suffix)."""
    m = LATIN_CORE.match(tok)
    if not m:
        return None
    lead, core, rest = m.groups()
    if re.search(r"[A-Za-z0-9]", rest) or re.search(r"[0-9]", lead):
        return None
    if len(core.replace("-", "")) < 2 or core.isupper():
        return None                                   # single letters and capitals (KYC, OTP) are other decisions
    if re.search(r"[A-Z]", core[1:]) and not core[1:].islower():
        return None                                   # camel case (PayTM, iPhone): brands, not plain words
    return lead, core, rest


def targets_of(row):
    """The English plain words of a reply, located in its gold spoken text (character offsets)."""
    spoken, pair = row["normalised"], row["pair"]
    out, pos = [], 0
    for i, (tok, lab) in enumerate(zip(row["text"].split(), gold_labels(row))):
        if lab != "EN":
            continue
        parts = split_token(tok, pair)
        if parts is None:
            continue
        _lead, core, rest = parts
        rx = re.compile(r"(?<![A-Za-z])" + re.escape(core) + r"(?![A-Za-z])")
        m = rx.search(spoken, pos)
        if m is None:
            continue
        glued = rest.lstrip(".,;:!?'\"’”)") if NATIVE[pair].search(rest) else ""
        out.append({"token": i, "core": core, "key": core.lower(), "start": m.start(), "end": m.end(), "suffix": glued})
        pos = m.end()
    return out


def longest_latin_run(spoken: str) -> int:
    best = run = 0
    for w in spoken.split():
        run = run + 1 if re.search(r"[A-Za-z]", w) and not re.search(r"[ऀ-ॿ஀-௿]", w) else 0
        best = max(best, run)
    return best


def native_words(spoken: str, pair: str) -> int:
    return sum(bool(NATIVE[pair].search(w)) for w in spoken.split())


def cmd_targets(a):
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    rows = [r for r in rows if r["split"] == "validation" and r["status"] == "ok"]
    replies, types = [], defaultdict(lambda: {"count": 0, "contexts": []})
    for r in rows:
        t = targets_of(r)
        if not t:
            continue
        rec = {"id": r["id"], "pair": r["pair"], "source": r["source"], "spoken": r["normalised"], "raw": r["text"], "targets": t,
                   "native_words": native_words(r["normalised"], r["pair"]), "words": len(r["normalised"].split()),
                   "latin_run": longest_latin_run(r["normalised"])}
        replies.append(rec)
        for x in t:
            ty = types[(r["pair"], x["key"])]
            ty["count"] += 1
            if len(ty["contexts"]) < 3:
                ty["contexts"].append({"id": r["id"], "spoken": r["normalised"], "core": x["core"]})
    # E1: agent replies that really mix (>= 3 native words, >= 2 targets), at most 45 spoken words, English embedded in the
    # native sentence (no Latin run longer than 4 words: whole English sentences are left to the per-word study); 80 per pair
    e1 = []
    for pair in ("hi-en", "ta-en"):
        pool = [r for r in replies if r["pair"] == pair and r["source"] in AGENT_SOURCES and r["native_words"] >= 3 and len(r["targets"]) >= 2 and r["words"] <= 45
                and r["latin_run"] <= 4]
        e1 += seeded_take(pool, a.e1_per_pair, rng_for("written_form", "e1", pair))
    e1_ids = {r["id"] for r in e1}
    for r in replies:
        r["set"] = "e1" if r["id"] in e1_ids else "pool"
    write_jsonl(INPUTS / "replies.jsonl", replies)
    words = [dict(pair=p, key=k, fold=word_fold(k), **v) for (p, k), v in sorted(types.items())]
    write_jsonl(INPUTS / "words.jsonl", words)
    stats = {"replies": {f"{p}/{s}": n for (p, s), n in sorted(Counter((r["pair"], r["set"]) for r in replies).items())},
                 "targets": dict(Counter(r["pair"] for r in replies for _ in r["targets"])),
                 "types": dict(Counter(w["pair"] for w in words)),
                 "heldout_types": dict(Counter(w["pair"] for w in words if w["fold"] == "heldout"))}
    (INPUTS / "targets_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, ensure_ascii=False))


# -------------------------------------------------------------------------------------------------------------- arms
# LLM answers that pass the sound-key check but are translations or garbles: found by reading every borderline answer
# (similar to one of IndicXlit's eight but to none of its top three) on 25 Nov 2026, after E1's audio was made with them.
LLM_REJECT = {"देरी", "प्रदान", "वैधता", "அதிகாரிகள்", "சர்க்கரை", "சர்வீஸ்ஸஃப்ளி", "ஏக்ப்ட்"}


def is_transliteration(cand: str, xlit) -> bool:
    """The LLM's answer sounds like the English word (it may translate instead: 'and' -> और, 'advice' -> सलाह): its sound
    key is close to one of IndicXlit's eight transliterations, and it is not a known leak (``LLM_REJECT``)."""
    if cand in LLM_REJECT:
        return False
    k = native_key(cand)
    return any(1 - lev(k, native_key(x)) / max(len(k), len(native_key(x)), 1) >= 0.5 for x, _ in xlit)


def native_spelling(spell, pair, key, source):
    s = spell.get((pair, key))
    if not s:
        return None
    if source == "llm":
        return s["llm"] if s.get("llm") and is_transliteration(s["llm"], s.get("xlit", [])) else None
    if source == "xlit":
        return s["xlit"][0][0] if s.get("xlit") else None
    raise ValueError(source)


def render(spoken, targets, forms):
    """Spoken text with target k written as forms[k] (None = keep Latin)."""
    out, pos = [], 0
    for t, f in zip(targets, forms):
        out.append(spoken[pos:t["start"]])
        out.append(t["core"] if f is None else f)
        pos = t["end"]
    out.append(spoken[pos:])
    return "".join(out)


def word_index(spoken: str, start: int) -> int:
    """Index of the whitespace word holding character ``start`` (the same in every arm: a form is one word)."""
    before = spoken[:start]
    return len(before.split()) - (1 if before and not before[-1].isspace() else 0)


def cmd_arms(a):
    spell = {(s["pair"], s["key"]): s for s in read_jsonl(a.spell)}
    replies = [r for r in read_jsonl(INPUTS / "replies.jsonl") if r["set"] == a.set]
    rows, missing = [], Counter()
    for r in replies:
        xl = [native_spelling(spell, r["pair"], t["key"], "xlit") for t in r["targets"]]
        llm = [native_spelling(spell, r["pair"], t["key"], "llm") for t in r["targets"]]
        missing.update(t["key"] for t, s in zip(r["targets"], llm) if s is None)
        llm = [s or x for s, x in zip(llm, xl)]                        # no usable LLM answer: IndicXlit's top choice
        targets = [{"key": t["key"], "core": t["core"], "suffix": t["suffix"], "word": word_index(r["spoken"], t["start"])}
                   for t in r["targets"]]
        for arm, forms in {"L": [None] * len(llm), "N": llm, "X": xl}.items():
            text = render(r["spoken"], r["targets"], forms)
            assert len(text.split()) == len(r["spoken"].split()), (r["id"], arm)
            rows.append({"reply": r["id"], "pair": r["pair"], "arm": arm, "text": text, "targets": targets,
                             "forms": [f if f is not None else t["core"] for t, f in zip(r["targets"], forms)]})
    write_jsonl(INPUTS / f"arms_{a.tag or a.set}.jsonl", rows)
    print(json.dumps({"rows": len(rows), "missing_llm": sum(missing.values()), "examples": missing.most_common(10)}, ensure_ascii=False))


# --------------------------------------------------------------------------------------- C1: confirmation on test
def cmd_confirm(a):
    """C1: every agent-side ``test`` reply with an English target (the split nothing else here reads). Writes
    replies_c1.jsonl, words_c1.jsonl (types not yet spelled, for ``spell.py --no-llm``)."""
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    rows = [r for r in rows if r["split"] == "test" and r["status"] == "ok" and r["source"] in AGENT_SOURCES]
    replies, types = [], {}
    for r in rows:
        t = targets_of(r)
        if not t or len(r["normalised"].split()) > 60:
            continue
        replies.append({"id": r["id"], "pair": r["pair"], "source": r["source"], "spoken": r["normalised"], "raw": r["text"], "targets": t,
                            "native_words": native_words(r["normalised"], r["pair"]), "words": len(r["normalised"].split()),
                            "latin_run": longest_latin_run(r["normalised"]), "set": "c1"})
        for x in t:
            types.setdefault((r["pair"], x["key"]), {"pair": r["pair"], "key": x["key"], "fold": word_fold(x["key"]), "count": 0,
                                                        "contexts": [{"id": r["id"], "spoken": r["normalised"], "core": x["core"]}]})
            types[(r["pair"], x["key"])]["count"] += 1
    write_jsonl(INPUTS / "replies_c1.jsonl", replies)
    write_jsonl(INPUTS / "words_c1.jsonl", sorted(types.values(), key=lambda w: (w["pair"], w["key"])))
    print(json.dumps({"replies": dict(Counter(r["pair"] for r in replies)), "types": len(types)}))


def cmd_confirm_arms(a):
    xl = {(s["pair"], s["key"]): s for s in read_jsonl(a.spell)}
    rows = []
    for r in read_jsonl(INPUTS / "replies_c1.jsonl"):
        forms = [xl[(r["pair"], t["key"])]["xlit"][0][0] for t in r["targets"]]
        targets = [{"key": t["key"], "core": t["core"], "suffix": t["suffix"], "word": word_index(r["spoken"], t["start"])} for t in r["targets"]]
        for arm, fs in (("L", [None] * len(forms)), ("X", forms), ("N", forms)):     # N: the MMS reference (= X here)
            text = render(r["spoken"], r["targets"], fs)
            assert len(text.split()) == len(r["spoken"].split()), r["id"]
            rows.append({"reply": r["id"], "pair": r["pair"], "arm": arm, "text": text, "targets": targets,
                             "forms": [f if f is not None else t["core"] for t, f in zip(r["targets"], fs)]})
    write_jsonl(INPUTS / "arms_c1.jsonl", rows)
    write_jsonl(INPUTS / "spell_c1.jsonl", [{"pair": s["pair"], "key": s["key"], "llm": None, "xlit": s["xlit"]} for s in xl.values()])
    print(json.dumps({"rows": len(rows)}))


# -------------------------------------------------------------------------------------------------- E2: per-word labels
def cmd_mixed(a):
    """E2 table: every pool reply twice, each target's form drawn at random (Latin or native) in version A and the
    opposite in version B, so every word is heard in both forms with its neighbours' forms decorrelated (seed 4)."""
    spell = {(s["pair"], s["key"]): s for s in read_jsonl(a.spell)}
    replies = [r for r in read_jsonl(INPUTS / "replies.jsonl") if r["set"] == "pool" and r["words"] <= 60]
    rows = []
    for r in replies:
        rng = rng_for("written_form", "e2_assign", r["id"])
        xl = [native_spelling(spell, r["pair"], t["key"], "xlit") for t in r["targets"]]
        llm = [native_spelling(spell, r["pair"], t["key"], "llm") for t in r["targets"]]
        nat = [s or x for s, x in zip(llm, xl)]
        draw = [rng.random() < 0.5 for _ in r["targets"]]
        targets = [{"key": t["key"], "core": t["core"], "suffix": t["suffix"], "word": word_index(r["spoken"], t["start"]),
                        "fold": word_fold(t["key"])} for t in r["targets"]]
        for arm, use in (("A", draw), ("B", [not d for d in draw])):
            forms = [n if u else None for n, u in zip(nat, use)]
            text = render(r["spoken"], r["targets"], forms)
            assert len(text.split()) == len(r["spoken"].split()), r["id"]
            rows.append({"reply": r["id"], "pair": r["pair"], "arm": arm, "text": text, "targets": targets,
                             "forms": ["N" if u else "L" for u in use]})
        rows.append({"reply": r["id"], "pair": r["pair"], "arm": "N", "text": render(r["spoken"], r["targets"], nat), "targets": targets,
                         "forms": ["N"] * len(nat), "reference_only": True})
    write_jsonl(INPUTS / "arms_e2.jsonl", rows)
    print(json.dumps({"replies": len(replies), "rows": len(rows), "targets": sum(len(r["targets"]) for r in replies),
                          "types": len({(r["pair"], t["key"]) for r in replies for t in r["targets"]})}))


# ------------------------------------------------------------------------------------------------------------ names
NAME_CARRIER = {"hi-en": "नमस्ते {name} जी, आपकी बुकिंग कन्फर्म हो गई है और टिकट आपके नंबर पर भेज दिया गया है।",
                "ta-en": "வணக்கம் {name}, உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது, டிக்கெட் உங்கள் எண்ணுக்கு அனுப்பப்பட்டுள்ளது."}


def cmd_names(a):
    """N1 names: Aksharantar test named entities of Indian origin (AK-NEI), Latin key + gold native spelling; the
    words file feeds ``spell.py --no-llm`` (IndicXlit beam-8). ``--source Wikidata --tag n2``: N2's training names
    (Aksharantar train), none sharing a key with N1."""
    out = []
    n1_keys = {w["key"] for w in read_jsonl(INPUTS / "names_n1_words.jsonl")} if a.tag != "n1" else set()
    for pair, f in (("hi-en", a.hin), ("ta-en", a.tam)):
        if not f:
            continue
        with open(f, encoding="utf-8") as _fh:
            rows = [json.loads(l) for l in _fh if l.strip()]
        rows = [r for r in rows if r["source"] == a.source and re.fullmatch(r"[a-z]{3,}", r["english word"])
                and r["english word"] not in n1_keys]
        pick = seeded_take([dict(id=r["unique_identifier"], **r) for r in rows], a.per_pair, rng_for("written_form", a.tag, pair))
        for r in pick:
            name = r["english word"].capitalize()
            out.append({"pair": pair, "key": r["english word"], "gold": unicodedata.normalize("NFC", r["native word"]),
                            "source_id": r["id"], "fold": word_fold(r["english word"]), "count": 1,
                            "contexts": [{"id": r["id"], "core": name, "spoken": NAME_CARRIER[pair].format(name=name)}]})
    write_jsonl(INPUTS / f"names_{a.tag}_words.jsonl", out)
    print(json.dumps({"names": len(out)}))


def cmd_names_arms(a):
    spell = read_jsonl(a.spell)
    rows = []
    for s in spell:
        cands = [c for c, _ in s["xlit"]]
        name = s["key"].capitalize()
        forms = {"N": s["gold"], "X1": cands[0], "X2": cands[1] if len(cands) > 1 else None, "X3": cands[2] if len(cands) > 2 else None,
                     "L": name}
        if a.tag == "n2":                                     # N2: gold + top 4, no Latin
            forms = dict(N=s["gold"], **{f"X{k + 1}": c for k, c in enumerate(cands[:4])})
        rid = f"{s['source_id']}"
        carrier = NAME_CARRIER[s["pair"]]
        word = len(carrier.split("{name}")[0].split())
        for arm, form in forms.items():
            if form is None:
                continue
            rows.append({"reply": rid, "pair": s["pair"], "arm": arm, "text": carrier.format(name=form), "form": form, "gold": s["gold"],
                             "x1_is_gold": cands[0] == s["gold"], "gold_rank": cands.index(s["gold"]) + 1 if s["gold"] in cands else None,
                             "targets": [{"key": s["key"], "core": name, "suffix": "", "word": word}]})
    write_jsonl(INPUTS / f"arms_{a.tag}.jsonl", rows)
    # GOP candidates per name: the gold spelling first, then IndicXlit's top 3 (job.py reads 'llm' + 'xlit')
    write_jsonl(INPUTS / ("spell_names.jsonl" if a.tag == "n1" else f"spell_names_{a.tag}.jsonl"),
                [{"pair": s["pair"], "key": s["key"], "llm": s["gold"], "xlit": s["xlit"]} for s in spell])
    stats = Counter((r["pair"], r["x1_is_gold"]) for r in rows if r["arm"] == "N")
    print(json.dumps({"rows": len(rows), "x1_is_gold": {f"{p}/{k}": v for (p, k), v in stats.items()}}))


# ------------------------------------------------------------------------------------------------------- fact readings
def code_shape(code: str) -> str:
    if code.isdigit() and len(code) == 10 and code[0] in "6789":
        return "mobile"
    if code.isdigit():
        return "digits"
    return "alnum"


def fact_candidates(code: str, pair: str, groups=None):
    """Readings Appendix B accepts for a code, all from the identifier reader's own ``spell`` (R01's readings are
    consumed, never re-decided). Same words in a different script count as a different *written form*."""
    from eval.experiments.written_form.codes import EN_DIGIT_NATIVE, LETTER_NATIVE
    from frontend.common.reading.tags import identifier as I
    from frontend.common.reading.verbalisers import english as EN
    from frontend.common.reading.verbalisers import hindi as HI
    from frontend.common.reading.verbalisers import tamil as TA
    lang = pair[:2]
    nat_digit = (lambda d: HI.NUM[d]) if lang == "hi" else (lambda d: TA.DIGIT[d])
    nat_dbl = I._DOUBLE["hi"] if lang == "hi" else (lambda k, d: ("டபுள் " if k == 2 else "ட்ரிபிள் ") + TA.DIGIT[d])
    en_script = {d: ws[0] if lang == "hi" else next(w for w in ws if re.search(r"[஀-௿]", w)) for d, ws in EN_DIGIT_NATIVE.items()}
    en_script_dbl = (lambda k, d: ("डबल " if k == 2 else "ट्रिपल ") + en_script[d]) if lang == "hi" else \
        (lambda k, d: ("டபுள் " if k == 2 else "ட்ரிபிள் ") + en_script[d])
    letters = {L: [w for w in ws if (re.search(r"[ऀ-ॿ]", w) if lang == "hi" else re.search(r"[஀-௿]", w))][0]  # noqa: RUF015 - empty input keeps raising IndexError
               for L, ws in LETTER_NATIVE.items()}

    def native_letters(text):
        return " ".join(letters.get(w, w) if re.fullmatch(r"[A-Z]", w) else w for w in text.split())

    en = lambda d: EN.ONES[d]
    c = {"en": I.spell(code, groups, digit=en), "en_dbl": I.spell(code, groups, digit=en, dbl=I._DOUBLE["en"]),
             "nat": I.spell(code, groups, digit=nat_digit), "nat_dbl": I.spell(code, groups, digit=nat_digit, dbl=nat_dbl),
             "en_script": native_letters(I.spell(code, groups, digit=lambda d: en_script[d])),
             "en_script_dbl": native_letters(I.spell(code, groups, digit=lambda d: en_script[d], dbl=en_script_dbl))}
    if re.search(r"[A-Z]", code):
        c["en_natletters"] = native_letters(c["en"])
    has_repeat = re.search(r"(\d)\1", code) is not None
    if not has_repeat:
        for k in ("en_dbl", "nat_dbl", "en_script_dbl"):
            c.pop(k)
    return c


def cmd_facts(a):
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    e1 = {r["id"] for r in read_jsonl(INPUTS / "replies.jsonl") if r["set"] == "e1"}
    rows = [r for r in rows if r["split"] == "validation" and r["status"] == "ok" and r["id"] not in e1]
    spans = []
    for r in rows:
        for k, f in enumerate(r["facts"]):
            if f["cls"] not in ("ID", "PHONE"):
                continue
            code = re.sub(r"[^A-Za-z0-9]", "", (f.get("value") or {}).get("chars", "")).upper()
            if not code or len(code) < 4 or not re.search(r"\d", code):
                continue
            hit = next((x for x in sorted(f["readings"], key=len, reverse=True) if x in r["normalised"]), None)
            if hit is None or len(r["normalised"].split()) > 60:
                continue
            spans.append({"id": f"{r['id']}#{k}", "reply": r["id"], "fact": k, "pair": r["pair"], "cls": f["cls"], "code": code, "shape": code_shape(code),
                              "current": hit, "spoken": r["normalised"], "repeat": re.search(r"(\d)\1", code) is not None})
    pick = []
    for pair in ("hi-en", "ta-en"):
        pool = [s for s in spans if s["pair"] == pair]
        rep = [s for s in pool if s["repeat"]]
        norep = [s for s in pool if not s["repeat"]]
        n_rep = min(len(rep), a.per_pair * 2 // 3)
        pick += seeded_take(rep, n_rep, rng_for("written_form", "f1", pair, "rep"))
        pick += seeded_take(norep, a.per_pair - n_rep, rng_for("written_form", "f1", pair, "norep"))
    write_jsonl(INPUTS / "facts_f1.jsonl", pick)
    rows_out = []
    for s in pick:
        for arm, reading in fact_candidates(s["code"], s["pair"]).items():
            text = s["spoken"].replace(s["current"], reading, 1)
            rows_out.append({"reply": s["id"], "pair": s["pair"], "arm": arm, "text": text, "targets": [], "code": s["code"], "shape": s["shape"],
                                 "cls": s["cls"], "reading": reading})
    write_jsonl(INPUTS / "arms_f1.jsonl", rows_out)
    print(json.dumps({"spans": len(pick), "rows": len(rows_out), "shapes": Counter((s["pair"], s["shape"]) for s in pick).most_common(),
                          "arms": Counter(r["arm"] for r in rows_out).most_common()}, ensure_ascii=False, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets")
    t.add_argument("--e1-per-pair", type=int, default=80)
    ar = sub.add_parser("arms")
    ar.add_argument("--spell", type=Path, required=True)
    ar.add_argument("--set", default="e1")
    ar.add_argument("--tag", default="", help="file name of the table (default: the set)")
    nm = sub.add_parser("names")
    nm.add_argument("--hin", default="")
    nm.add_argument("--tam", default="")
    nm.add_argument("--per-pair", type=int, default=120)
    nm.add_argument("--source", default="AK-NEI")
    nm.add_argument("--tag", default="n1")
    na = sub.add_parser("names-arms")
    na.add_argument("--spell", type=Path, required=True)
    na.add_argument("--tag", default="n1")
    sub.add_parser("confirm")
    ca = sub.add_parser("confirm-arms")
    ca.add_argument("--spell", type=Path, required=True)
    m = sub.add_parser("mixed")
    m.add_argument("--spell", type=Path, default=INPUTS / "spell.jsonl")
    f = sub.add_parser("facts")
    f.add_argument("--per-pair", type=int, default=75)
    a = p.parse_args(argv)
    dict(targets=cmd_targets, arms=cmd_arms, facts=cmd_facts, mixed=cmd_mixed, names=cmd_names,
         confirm=cmd_confirm, **{"names-arms": cmd_names_arms, "confirm-arms": cmd_confirm_arms})[a.cmd](a)


if __name__ == "__main__":
    main()
