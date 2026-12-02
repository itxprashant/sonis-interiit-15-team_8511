"""A name-word lexicon from the gazetteer's reference spellings (Wikidata labels, Wikipedia titles; no Gemma, no Aksharantar):
each entity's English and hi / ta titles are aligned word by word (same word count), a pair is kept only if the two sound alike
(``sound_key`` ratio, drops translations: Indian -> भारतीय) and is not a Tamil purist spelling (``purist``), and a Latin word's
spelling is the majority of its kept pairs (a Hindi spelling class votes as one: ``variant``). Tamil takes Indian entities only (``--world hi``): Tamil Wikipedia spells foreign
names its own way (Albert அல்பேர்ட், Windows விண்டோசு). Read after the names table, before IndicXlit: Nagar -> नगर (IndicXlit
नागर), Salai -> சாலை (சலை). ``phrases.json``: whole multi-word titles (Anna Nagar -> அண்ணா நகர், Anna alone அன்னா).

    python -m frontend.experiments.name_path.lexicon --xlit-dir models/indicxlit_dl [--n-eval 1500] [--world hi]

Evaluation: entities split by a hash of the QID (1 in 10 held out; the lexicon is built from the rest), held-out entities whose
every word pair sounds alike (a transliterated title), read word by word: the shipped name path, the rule, the rule + lexicon;
exact title and CER (``sound_key``) against the reference title.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz import fuzz

from frontend.experiments.name_path.rule import lex_word
from shared.paths import FRONTEND_DATA, ROOT

nfc = lambda s: unicodedata.normalize("NFC", s)
FOLDERS = (ROOT / "outputs/gazetteer_v1_merged", ROOT / "outputs/wiki_lists/gazetteer_wd")
REF = ("", "label", "wiki")                                    # reference spellings (an empty src in a v1 file is a Wikidata label)
SCRIPT = {"hi": re.compile(r"[ऀ-ॿ]+"), "ta": re.compile(r"[஀-௿]+")}
SOUND = 70                                                     # sound_key ratio a word pair needs
MIN_VOTES, MIN_SHARE = 2, 0.6
# xlit_rescue: the IndicXlit readings a spelling is compared with (top 5 of the n-best) and the ratio it needs there (two native
# spellings, so stricter than SOUND across scripts); run 8 audit of the rescued spellings
RESCUE_TOP, RESCUE_SOUND = 5, 75
# a danda, a digit or a sign is not a spelling (SCRIPT takes the whole block: ॰, ।, ௗ௰ ...); dropped when the tables are built, not
# in ``pairs_of``, so the held-out sample stays the one of the earlier runs (run 7)
SIGNS = re.compile(r"[।-॰௦-௺]")
_STOP = "कखगघचछजझटठडढतथदधपफबभ"


def variant(form: str, lang: str) -> str:
    """the spelling class a Hindi form votes in: a nukta dropped, a chandrabindu as an anusvara, a nasal consonant with a virama
    before a stop as an anusvara (इन्दौर = इंदौर, हाँ = हां). Wikipedia writes both; split, neither had a majority (Indore,
    run 7). The class's commonest written form is the spelling."""
    if lang != "hi":
        return form
    s = unicodedata.normalize("NFD", form).replace("़", "").replace("ँ", "ं")
    return re.sub(f"[ङञणनम]्(?=[{_STOP}])", "ं", s)


def held_out(qid: str) -> bool:
    return zlib.crc32(qid.encode()) % 10 == 0


def _latin_words(en: str) -> list[str]:
    en = re.sub(r"\s*\([^)]*\)\s*", " ", en)                  # a disambiguation in brackets
    return [w for w in re.split(r"[\s\-]+", en.replace(",", " ")) if w]


def pairs_of(en: str, native: str, lang: str, sound_key, rescue=None, cite: bool = False) -> list[tuple[str, str, bool]] | None:
    """(latin, native, sounds_alike) per aligned word, None when the word counts differ or a word is not plain letters.
    ``rescue(latin, native, lang)``: a second chance for a pair the sound test fails (``xlit_rescue``); ``cite``: a Tamil word
    as said alone (``cite_form``; the word votes, not the phrase table or the held-out titles); run 8"""
    lw = [lex_word(w) for w in _latin_words(en)]               # as the rule looks a word up (McDonald's -> McDonalds, José -> Jose)
    nw = [w for w in re.split(r"[\s\-]+", nfc(native)) if w]
    if len(lw) != len(nw) or not lw:
        return None
    if lang == "ta" and cite:
        key = lambda x: ta_fold(sound_key(x))
        nw = [cite_form(a, b, nxt, key) for a, b, nxt in zip(lw, nw, nw[1:] + [""])]
    out = []
    for a, b in zip(lw, nw):
        if not re.fullmatch(r"[A-Za-z]+", a) or not SCRIPT[lang].fullmatch(b):
            return None
        ka, kb = sound_key(a), sound_key(b)
        if lang == "ta":
            ka, kb = ta_fold(ka), ta_fold(kb)
        alike = fuzz.ratio(ka, kb) >= SOUND or (rescue is not None and rescue(a, b, lang))
        out.append((a, b, alike and not purist(a, b, lang)))
    return out


_SANDHI = {"க்": "க", "ச்": "ச", "த்": "த", "ப்": "ப"}


def cite_form(latin: str, native: str, nxt: str, key) -> str:
    """a Tamil title's word takes its joining form; the name said alone has the citation form. A word before a word that starts
    with க ச த ப doubles that stop (Athisaya Piravi -> அதிசயப் பிறவி, Ayurveda -> ஆயுர்வேதப்) and an -am word drops its ம்
    (Malayalam cinema -> மலையாளத் திரைப்படம், மலையாள இலக்கியம்). The citation form is the one of {as written, the doubled
    stop dropped, ம் put back after a Latin -m} that sounds most like the Latin word, as written on a tie: a stop the word
    has stays (Amit Tiwari -> அமித்: ``amit`` beats ``ami``). Was: the stop dropped after a Latin vowel only, an -am word left to
    ``build``'s last-word vote (which never chose a joining form: run 8 audit)"""
    cands = [native]
    tail = native[-2:]
    if len(native) > 2 and tail in _SANDHI and nxt.startswith(_SANDHI[tail]):
        cands.append(native[:-2])
    if latin[-1:].lower() == "m":
        cands += [c + "ம்" for c in cands if re.search("[க-ஹ]$", c)]
    k = key(latin)
    return max(cands, key=lambda c: fuzz.ratio(k, key(c)))


_TA_FOLD = (("ன", "n"), ("è", "e"), ("ò", "o"),
            ("kh", "s"), ("jh", "s"), ("j", "s"), ("g", "k"), ("d", "t"), ("b", "p"), ("f", "p"))


def ta_fold(key: str) -> str:
    """Tamil script writes no voicing and one letter for s / ch / j, and ``sound_key`` romanises it voiced (ச -> jh, க -> g,
    த -> d, ப -> b): Salai / சாலை, Siva / சிவா, Singh / சிங் failed the sound-alike test. Both keys are folded to one stop per
    place (a Latin ``ch`` is ``kh`` in a ``sound_key``); run 6. ``sound_key`` (ITRANS) also leaves ன as it is and writes a short
    e / o as è / ò: Chennai / சென்னை keyed ``sene`` / ``sèனe`` (ratio 50) never voted; run 8"""
    for a, b in _TA_FOLD:
        key = key.replace(a, b)
    return key


_TA_VOWEL = "அஆஇஈஉஊஎஏஐஒஓஔ"


def purist(latin: str, native: str, lang: str) -> bool:
    """a Tamil Wikipedia spelling a voice agent does not say: a vowel put before an initial r / l (Ragini -> இராகினி, Roman ->
    உரோமன், Lyudmila -> இலியூத்மிலா) or an initial h dropped (Hardik -> அர்திக், Holkar -> ஓல்கர்); run 3. A final -a written
    -ai, a Sanskrit long-a stem made Tamil (Ganga -> கங்கை, Gita -> கீதை, Lanka -> இலங்கை): a person in a reply is கங்கா,
    கீதா; run 8"""
    if lang != "ta":
        return False
    return (latin[:1].lower() in "rlh" and native[:1] in _TA_VOWEL) or (latin[-1:].lower() == "a" and native.endswith("ை"))


def entities():
    from dataset_generation.data.final_v7 import gazetteer as G
    seen = set()
    for fd in FOLDERS:
        for p in sorted(fd.glob("*.tsv")):
            if p.stem == "provenance":
                continue
            for r in G.load_file(p):
                if r["qid"] in seen:
                    continue
                seen.add(r["qid"])
                yield p.stem, r


def indian(stem: str) -> bool:
    """an Indian gazetteer file (person_india, place_in_cities, org_in_wd, person_wd_in, org_global_wd_in_brands, ...)"""
    return "india" in stem or re.search(r"(^|_)in(_|$)", stem) is not None


def _refs(rows, world, refs=REF):
    """(stem, lang, en, native) per spelling whose source is in ``refs`` (the reference spellings by default; ("gemma",) for the
    Gemma fill); an entity of a world file only for the languages in ``world`` (Tamil Wikipedia spells foreign names in its own
    purist way: Albert அல்பேர்ட், Windows விண்டோசு; Indian ones as said)"""
    for stem, r in rows:
        for lang in ("hi", "ta"):
            if r.get(lang) and r.get(f"{lang}_src", "") in refs and (lang in world or indian(stem)):
                yield stem, lang, r["en"], r[lang]


def gemma_fill(rows, work: Path) -> list:
    """the entities with the Gemma spellings of ``spell_names``'s work folder (``_work/*.jsonl``, finished shards and a running
    job's partial ones) put in their empty cells, as its merge does: keyed by (en, category), the same ``valid`` check, never over
    a Wikidata value; src ``gemma``. A v1 file's own Gemma cells stay as they are"""
    from dataset_generation.data.final_v7.spell_names import valid
    got: dict[tuple[str, str, str], str] = {}
    for f in sorted(Path(work).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:                   # a running shard's last line
                    continue
                got[(d["s"], d["en"], d["cat"])] = d["v"]
    ok = {k: v for k, v in got.items() if isinstance(v, str) and valid(k[1], v, k[0])[0]}     # v null: no answer
    out, n = [], Counter()
    for stem, r in rows:
        add = {}
        for lang in ("hi", "ta"):
            v = None if r.get(lang) else ok.get((lang, r["en"], r.get("category", "")))
            if v:
                add[lang], add[f"{lang}_src"] = v, "gemma"
                n[lang] += 1
        out.append((stem, {**r, **add} if add else r))
    print(f"gemma fill: {len(got)} answers, {len(ok)} valid; cells filled hi {n['hi']} ta {n['ta']}")
    return out


def gap(ref: dict, extra: dict) -> dict:
    """``ref``'s tables with ``extra``'s entries for the keys ref lacks (a reference spelling always wins)"""
    return {lang: {**extra.get(lang, {}), **ref.get(lang, {})} for lang in ("hi", "ta")}


def guarded(ref: dict, filled: dict) -> dict:
    """``filled`` through the shipped build's ``gap_guard`` (round 11): the keys ``ref`` lacks that a chat word spells otherwise
    or that are common English words are out"""
    from frontend.data.build_name_lexicon import chat_words, common_english, gap_guard
    return gap_guard(ref, filled, chat_words(), common_english())


# round 11 probes (reported only): brand and place names with a common English word
BRANDS = ("Google Pay", "Amazon Pay", "Apple Pay", "Samsung Pay", "Star Health", "Care Health", "Max Life", "Home Credit",
          "Yes Bank", "Hero FinCorp", "Tata Capital", "Sun Pharma", "Big Bazaar", "Reliance Fresh", "Blue Dart", "Indian Oil",
          "Pay Commission", "August Kranti Marg", "Union Bank of India", "Apollo Pharmacy")


def colliders() -> frozenset[str]:
    """romanised Hindi words that are also English words (``roman_colliders.tsv``: main, me, to, are) get no word entry: Hindi
    film titles vote main -> मैं (Main Hoon Na, 34 titles) but a name's Main is the English word (MG Main Road, Main Gate:
    IndicXlit मैन). A whole title keeps its phrase (``build_phrases``); run 5"""
    rows = [w.strip().lower() for w in (FRONTEND_DATA / "roman_colliders.tsv").read_text(encoding="utf-8").splitlines()
            if w.strip() and not w.startswith("#")]
    return frozenset(rows[1:])                                   # rows[0]: the header


def _top(c: Counter, lang: str, min_votes: int = MIN_VOTES) -> str | None:
    """the commonest written form of the spelling class (``variant``) with a majority, None without one"""
    if not c:
        return None
    groups: Counter = Counter()
    for form, n in c.items():
        groups[variant(form, lang)] += n
    top, n = groups.most_common(1)[0]
    if n < min_votes or n / sum(groups.values()) < MIN_SHARE:
        return None
    return next(form for form, _ in c.most_common() if variant(form, lang) == top)


def build(rows, sound_key, world=("hi", "ta"), min_votes: int = MIN_VOTES, rescue=None, grantha=None,
          last_word: bool = False, refs=REF) -> dict[str, dict[str, str]]:
    """the majority spelling of each word. ``grantha(word)``: the grantha letters IndicXlit's Tamil reading has; a Tamil
    spelling with fewer does not vote (Thomas தாமஸ் 7 / தாமசு 7, Sri ஸ்ரீ 28 / சிறீ 20: Tamil Wikipedia writes a foreign or
    Sanskrit sound with a Tamil letter, a reply writes the sound; run 8; ``drop_grantha_loss`` dropped such a word after the vote).
    ``last_word``: the run-7 rule, the spelling a word has as a title's last word wins when it has a majority of its own; it was
    meant for Tamil joining forms (now ``cite_form``) and chose none of them, it chose another word (Jai ஜே over ஜெய் 8 / 2,
    Dharam धर्म over धरम 6 / 5, Bal बल on a 5 / 5 tie); run 8 audit, kept as an arm"""
    votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    last: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for _, lang, en, native in _refs(rows, world, refs):
        pr = pairs_of(en, native, lang, sound_key, rescue=rescue, cite=True) or []
        for k, (a, b, ok) in enumerate(pr):
            if ok and not SIGNS.search(b):
                votes[(lang, a.lower())][b] += 1
                if k == len(pr) - 1:
                    last[(lang, a.lower())][b] += 1
    if grantha is not None:
        need = grantha(sorted({w for lang, w in votes if lang == "ta"}))
        for key, c in votes.items():
            if key[0] == "ta" and need.get(key[1]):
                votes[key] = Counter({f: n for f, n in c.items() if len(GRANTHA.findall(f)) >= need[key[1]]})
                last[key] = Counter({f: n for f, n in last[key].items() if len(GRANTHA.findall(f)) >= need[key[1]]})
    lex: dict[str, dict[str, str]] = {"hi": {}, "ta": {}}
    skip = colliders()
    for key, c in votes.items():
        if key[1] in skip:
            continue
        form = (_top(last.get(key, Counter()), key[0], min_votes) if last_word else None) or _top(c, key[0], min_votes)
        if form:
            lex[key[0]][key[1]] = form
    return lex


def xlit_grantha(tl):
    """-> ``grantha(words)``: {word: grantha letters in IndicXlit's top Tamil reading}"""
    def grantha(words):
        tl.candidates(words, "ta")
        return {w: len(GRANTHA.findall(nfc(c[0][0]))) for w in words if (c := tl._cands.get((w, "ta")))}
    return grantha


GRANTHA = re.compile("[ஜஷஸஹஶ]")


def drop_grantha_loss(lex: dict, tl) -> dict:
    """drop a Tamil spelling (a word, or a phrase word by word) with fewer grantha letters than IndicXlit's own: Tamil Wikipedia
    writes a Sanskrit or foreign sound with a Tamil letter (Vishal விசால், Swaraj சுவராஜ், Maharashtra மகாராட்டிரா, Zaman
    சமான்), the voice says the sound (IndicXlit விஷால், ஸ்வராஜ்); run 4"""
    ta = lex.get("ta", {})
    tl.candidates(sorted({w for k in ta for w in k.split()}), "ta")

    def ok(w, form):
        c = tl._cands.get((w, "ta")) or []
        return not c or len(GRANTHA.findall(form)) >= len(GRANTHA.findall(nfc(c[0][0])))
    return {**lex, "ta": {k: v for k, v in ta.items() if all(ok(w, f) for w, f in zip(k.split(), v.split()))}}


def xlit_rescue(rows, sound_key, tl, world=("hi", "ta")):
    """-> ``rescue(latin, native, lang)``: a pair the sound test fails still sounds alike when the native form sounds like one
    of IndicXlit's readings of the Latin word. A Latin spelling is no sound (Delhi ``delhi`` / दिल्ली ``dili``, ratio 67; Mysore
    / मैसूर 55; Meerut / मेरठ 60) and IndicXlit knows how one is read (देल्ली, मैसूर, मीरट); a translation is no reading of the
    word (National / राष्ट्रीय: IndicXlit नेशनल; Gurgaon / गुरुग्राम: गुड़गांव). Only a word with a failed spelling class of
    MIN_VOTES votes is looked up; run 8. Compared with IndicXlit's top RESCUE_TOP at RESCUE_SOUND: with all 8 readings at ratio
    70 a translation found a far reading to match (College கல்லூரி ~ காலிஜ், Technical तकनीकी, Railways रेल, Junction
    சந்திப்பு, Mosque மசூதி; 33 of 653 rescued spellings, most of them translations or another name: Triplicane
    திருவல்லிக்கேணி), run 8 audit. Run 9 tried a gap-only rescue in Hindi only: same held-out and dev-R numbers, 7 Hindi
    words worse (Jane जाने, Sun सुन) and 108 Tamil entries lost (Erode, Salem, Iyer) for one fixed (Delhi தில்லி); reverted"""
    fails: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for _, lang, en, native in _refs(rows, world):
        for a, b, ok in pairs_of(en, native, lang, sound_key, cite=True) or []:
            if not ok and not purist(a, b, lang) and not SIGNS.search(b):
                fails[(lang, a.lower())][variant(b, lang)] += 1
    skip = colliders()
    words: dict[str, set] = {"hi": set(), "ta": set()}
    for (lang, w), c in fails.items():
        if w not in skip and c.most_common(1)[0][1] >= MIN_VOTES:
            words[lang].add(w)
    for lang, ws in words.items():
        tl.candidates(sorted(ws), lang)
    print(f"rescue: IndicXlit readings looked up for hi {len(words['hi'])} ta {len(words['ta'])} words")
    key = lambda s, lang: ta_fold(sound_key(s)) if lang == "ta" else sound_key(s)
    memo: dict[tuple[str, str, str], bool] = {}

    def rescue(a, b, lang):
        w = a.lower()
        if w not in words[lang]:
            return False
        if (lang, w, b) not in memo:
            kb = key(b, lang)
            memo[(lang, w, b)] = any(fuzz.ratio(key(x, lang), kb) >= RESCUE_SOUND
                                     for x, _ in (tl._cands.get((w, lang)) or [])[:RESCUE_TOP])
        return memo[(lang, w, b)]
    return rescue


def build_phrases(rows, sound_key, world=("hi", "ta"), refs=REF) -> dict[str, dict[str, str]]:
    """{lang: {lower-case English title: native}}: multi-word titles whose every word pair sounds alike (Anna Nagar -> அண்ணா
    நகர், where the word lexicon has Anna -> அன்னா, the person). A trailing ", place" of either title is dropped
    (पार्क स्ट्रीट, कोलकाता); a title two entities share with spellings of different classes (``variant``) is left out, one
    class's commonest form kept."""
    seen: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for _, lang, en, native in _refs(rows, world, refs):
        en, native = en.split(",")[0].strip(), native.split(",")[0].strip()
        pr = pairs_of(en, native, lang, sound_key)
        if pr and len(pr) >= 2 and all(ok for _, _, ok in pr) and not SIGNS.search(native):
            seen[(lang, " ".join(a.lower() for a, _, _ in pr))][" ".join(b for _, b, _ in pr)] += 1
    out: dict[str, dict[str, str]] = {"hi": {}, "ta": {}}
    for (lang, k), c in seen.items():
        if len({variant(f, lang) for f in c}) == 1:
            out[lang][k] = c.most_common(1)[0][0]
    return out


def devr_check(tl, lex, run: Path):
    """dev-R tune gold names (spellings from names.tsv, not Wikipedia: an independent reference), table without the eval pool
    (else every dev-R name is a table hit): the rule with and without the lexicon after the table"""
    from eval.scoring.p3_score import cer, name_said
    from frontend.experiments.name_path import rule as R
    items = [i for i in json.load(open(run / "items.json", encoding="utf-8"))["items"] if i.get("split") == "tune"]
    table = R.table_without_eval_pool()
    spans = [(i["pair"][:2], n["surface"], nfc(n["native"])) for i in items for n in i["names"]
             if n.get("native") and re.search("[A-Za-z]", n["surface"])]
    for lang in ("hi", "ta"):
        tl.candidates([w.strip(".,'") for la, s, _ in spans if la == lang for w in s.split()], lang)
    rule, with_lex = R.make_rule_translit(tl, table), R.make_rule_translit(tl, table, lexicon=lex)
    strip = lambda s: " ".join(w.strip(".,!?;:()\"'") for w in s.split())     # as LiveXlit keys a word (Dr. -> Dr)
    print(f"\n== dev-R tune: {len(spans)} gold names, table without the eval pool")
    outs = {}
    for arm, nt in (("rule", rule), ("rule+lexicon", with_lex)):
        outs[arm] = [nt(strip(s), la) for la, s, _ in spans]
        ex = sum(nfc(o) == g for o, (_, _, g) in zip(outs[arm], spans)) / len(spans)
        said = sum(name_said(g, None, o) for o, (_, _, g) in zip(outs[arm], spans)) / len(spans)
        c = sum(cer(g, o) for o, (_, _, g) in zip(outs[arm], spans)) / len(spans)
        print(f"  {arm:14s} exact {ex:.3f}  said {said:.3f}  CER {c:5.1f}")
    for (la, s, g), a, b in zip(spans, outs["rule"], outs["rule+lexicon"]):
        if a != b:
            print(f"    {la} {s} | gold {g} | rule {a} ({cer(g, a):.0f}) | +lex {b} ({cer(g, b):.0f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlit-dir", required=True)
    ap.add_argument("--device", default="cpu", help="IndicXlit device (cuda on a cluster GPU node)")
    ap.add_argument("--n-eval", type=int, default=1500)
    ap.add_argument("--out", default=str(ROOT / "outputs/name_path"))
    ap.add_argument("--devr", default="", help="only the dev-R check with OUT/lexicon.json: the bench run folder (items.json)")
    ap.add_argument("--world", default="hi", help="languages whose written tables take world (non-Indian) entities")
    ap.add_argument("--grantha", type=int, default=1, help="1: a Tamil spelling that loses a grantha letter does not vote "
                    "(build's grantha=) and a word or phrase whose spelling still loses one is dropped (drop_grantha_loss)")
    ap.add_argument("--rescue", type=int, default=1, help="1: the written lexicon takes pairs IndicXlit reads alike (xlit_rescue)")
    ap.add_argument("--gemma-work", default="", help="spell_names' _work folder: the Gemma spellings fill the reference lexicon's "
                    "gaps (arms shipped / +gemma gap / +gemma pooled; writes lexicon_gemma.json and phrases_gemma.json too)")
    ap.add_argument("--guard", action="store_true", help="with --gemma-work (round 11): an arm +gemma guard (build_name_lexicon."
                    "gap_guard: chat words and common English words out of the gap), the brand probes, and lexicon_gemma.json guarded")
    ap.add_argument("--lexicon-file", default="", help="with --devr: the lexicon to check (default OUT/lexicon.json)")
    a = ap.parse_args()
    if a.devr:
        from frontend.common.xlit_rerank import Transliterator
        lex = json.loads(Path(a.lexicon_file or Path(a.out) / "lexicon.json").read_text(encoding="utf-8"))
        devr_check(Transliterator(a.xlit_dir, mlm=None, device=a.device), lex, Path(a.devr))
        return
    from eval.scoring.p3_score import cer, sound_key
    from frontend.common.xlit_rerank import Transliterator
    from frontend.experiments.name_path import rule as R
    from shared.rng import rng_for
    rows = list(entities())
    train = [x for x in rows if not held_out(x[1]["qid"])]
    tl = Transliterator(a.xlit_dir, mlm=None, device=a.device)
    lex = build(train, sound_key)
    lex_in = build(train, sound_key, world=("hi",))             # Tamil from Indian entities only
    lex_gr = drop_grantha_loss(lex_in, tl)
    lex_v1 = build(train, sound_key, min_votes=1)               # one vote is enough (Karnal करनाल has one title; run 7)
    lex_gr_v1 = drop_grantha_loss(build(train, sound_key, world=("hi",), min_votes=1), tl)
    resc = xlit_rescue(train, sound_key, tl)                    # run 8: a spelling IndicXlit reads alike votes too
    lex_rs = build(train, sound_key, rescue=resc)
    lex_gr_rs = drop_grantha_loss(build(train, sound_key, world=("hi",), rescue=resc), tl)
    gr = xlit_grantha(tl)                                       # run 8: a grantha-losing spelling does not vote
    lex_gv_rs = drop_grantha_loss(build(train, sound_key, world=("hi",), rescue=resc, grantha=gr), tl)
    lex_last = build(train, sound_key, last_word=True)          # run 7's last-word rule, for the comparison
    lex_gr_last = drop_grantha_loss(build(train, sound_key, world=("hi",), last_word=True), tl)
    g_arms = {}
    if a.gemma_work:                                            # 2 Dec: the shipped build, and the Gemma fill in its gaps
        resc_w = xlit_rescue(train, sound_key, tl, ("hi",))
        shipped = drop_grantha_loss(build(train, sound_key, world=("hi",), rescue=resc_w, grantha=gr), tl)
        gtrain = gemma_fill(train, Path(a.gemma_work))
        gem = drop_grantha_loss(build(gtrain, sound_key, world=("hi",), grantha=gr, refs=("gemma",)), tl)
        pooled = drop_grantha_loss(build(gtrain, sound_key, world=("hi",), rescue=resc_w, grantha=gr, refs=REF + ("gemma",)), tl)
        g_arms = {"shipped": shipped, "shipped+gemma gap": gap(shipped, gem), "shipped+gemma pooled": pooled}
        if a.guard:                                             # round 11: the shipped build's guard on the gap
            g_arms["shipped+gemma guard"] = guarded(shipped, g_arms["shipped+gemma gap"])
        print("gemma: " + "; ".join(f"{k} hi {len(v['hi'])} ta {len(v['ta'])}" for k, v in {"gemma only": gem, **g_arms}.items()))
    print(f"entities {len(rows)} (train {len(train)}); lexicon words hi {len(lex['hi'])} ta {len(lex['ta'])} "
          f"(Indian entities only: ta {len(lex_in['ta'])}, without a grantha loss {len(lex_gr['ta'])}); one vote: "
          f"hi {len(lex_v1['hi'])}, ta in+gr {len(lex_gr_v1['ta'])}; rescue: hi {len(lex_rs['hi'])}, ta in+gr {len(lex_gr_rs['ta'])}")
    rng = rng_for("name_path", "lexicon_eval", seed=4)
    res = {}
    for lang in ("hi", "ta"):
        ev = []
        for stem, r in rows:
            if held_out(r["qid"]) and r.get(lang) and r.get(f"{lang}_src", "") in REF:
                pr = pairs_of(r["en"], r[lang], lang, sound_key)
                if pr and all(ok for _, _, ok in pr):
                    ev.append((stem, [x[0] for x in pr], " ".join(x[1] for x in pr)))
        ev = sorted(rng.sample(ev, min(a.n_eval, len(ev))), key=lambda e: e[2])
        tl.candidates([w for _, ws, _ in ev for w in ws], lang)
        arms = {"current": R.make_current_translit(tl), "rule": R.make_rule_translit(tl),
                "rule+lexicon": R.make_rule_translit(tl, lexicon=lex)}
        if lang == "hi":
            arms["rule+lex v1"] = R.make_rule_translit(tl, lexicon=lex_v1)
            arms["rule+lex rescue"] = R.make_rule_translit(tl, lexicon=lex_rs)
            arms["rule+lex last"] = R.make_rule_translit(tl, lexicon=lex_last)
        if lang == "ta":
            arms["rule+lex indian"] = R.make_rule_translit(tl, lexicon=lex_in)
            arms["rule+lex in+gr"] = R.make_rule_translit(tl, lexicon=lex_gr)
            arms["rule+lex in+gr v1"] = R.make_rule_translit(tl, lexicon=lex_gr_v1)
            arms["rule+lex in+gr rs"] = R.make_rule_translit(tl, lexicon=lex_gr_rs)
            arms["rule+lex in+gv rs"] = R.make_rule_translit(tl, lexicon=lex_gv_rs)
            arms["rule+lex in+gr last"] = R.make_rule_translit(tl, lexicon=lex_gr_last)
        for k, v in g_arms.items():
            arms[k] = R.make_rule_translit(tl, lexicon=v)
        print(f"\n== {lang}: {len(ev)} held-out transliterated titles")
        outs = {}
        for arm, nt in arms.items():
            outs[arm] = [" ".join(nt(w, lang) for w in ws) for _, ws, _ in ev]
            for sub, keep in (("all", lambda s: True), ("indian", indian), ("world", lambda s: not indian(s))):
                idx = [i for i, (s, _, _) in enumerate(ev) if keep(s)]
                if not idx or (sub != "all" and lang == "hi"):
                    continue
                ex = sum(nfc(outs[arm][i]) == ev[i][2] for i in idx) / len(idx)
                c = sum(cer(ev[i][2], outs[arm][i]) for i in idx) / len(idx)
                wex = sum(nfc(x) == y for i in idx for x, y in zip(outs[arm][i].split(), ev[i][2].split()))
                nw = sum(len(ev[i][2].split()) for i in idx)
                print(f"  {arm:15s} {sub:6s} ({len(idx):4d}) exact title {ex:.3f}  exact word {wex / nw:.3f}  CER {c:5.1f}")
        res[lang] = [{"file": s, "en": " ".join(ws), "ref": g, **{k: v[i] for k, v in outs.items()}} for i, (s, ws, g) in enumerate(ev)]
        if a.guard:                                             # round 11, reported only: brand names with common English words
            tl.candidates([w for b in BRANDS for w in b.split()], lang)
            for arm in ("shipped", "shipped+gemma gap", "shipped+gemma guard"):
                print(f"  brands {arm:20s} " + " | ".join(arms[arm](b, lang) for b in BRANDS))
        for arm, base in [(k, "shipped" if k.startswith("shipped+") else "rule") for k in arms if k.startswith(("rule+", "shipped+"))] + \
                [("shipped+gemma guard", "shipped+gemma gap")] * a.guard:
            worse = [x for x in res[lang] if cer(x["ref"], x[arm]) > cer(x["ref"], x[base])]
            better = [x for x in res[lang] if cer(x["ref"], x[arm]) < cer(x["ref"], x[base])]
            print(f"  {arm} vs {base}: better {len(better)}, worse {len(worse)}")
            for x in worse[:10]:
                print(f"    worse  {x['en']} | ref {x['ref']} | {base} {x[base]} | {arm} {x[arm]}")
            for x in better[:6]:
                print(f"    better {x['en']} | ref {x['ref']} | {base} {x[base]} | {arm} {x[arm]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    world = tuple(a.world.split(","))                           # the runtime tables: every entity (no held-out split)
    rs_all = xlit_rescue(rows, sound_key, tl, world) if a.rescue else None
    full = build(rows, sound_key, world, rescue=rs_all, grantha=xlit_grantha(tl) if a.grantha else None)
    phrases = build_phrases(rows, sound_key, world)
    if a.grantha:
        full, phrases = drop_grantha_loss(full, tl), drop_grantha_loss(phrases, tl)
    print(f"\nwritten (world {world}): lexicon hi {len(full['hi'])} ta {len(full['ta'])}; phrases hi {len(phrases['hi'])} "
          f"ta {len(phrases['ta'])}")
    (out / "lexicon.json").write_text(json.dumps(full, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (out / "phrases.json").write_text(json.dumps(phrases, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    if a.gemma_work:                                            # the Gemma fill in the written tables' gaps
        grows = gemma_fill(rows, Path(a.gemma_work))
        gr_all = xlit_grantha(tl) if a.grantha else None
        g_lex = build(grows, sound_key, world, grantha=gr_all, refs=("gemma",))
        g_phr = build_phrases(grows, sound_key, world, refs=("gemma",))
        if a.grantha:
            g_lex, g_phr = drop_grantha_loss(g_lex, tl), drop_grantha_loss(g_phr, tl)
        full_g, phr_g = gap(full, g_lex), gap(phrases, g_phr)
        if a.guard:
            full_g = guarded(full, full_g)
        print(f"written + gemma gap: lexicon hi {len(full_g['hi'])} ta {len(full_g['ta'])}; phrases hi {len(phr_g['hi'])} "
              f"ta {len(phr_g['ta'])}")
        rng_s = rng_for("name_path", "gemma_sample", seed=4)
        for lang in ("hi", "ta"):
            new = sorted(set(full_g[lang]) - set(full[lang]))
            for w in sorted(rng_s.sample(new, min(25, len(new)))):
                print(f"    new {lang} {w} -> {full_g[lang][w]}")
        (out / "lexicon_gemma.json").write_text(json.dumps(full_g, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        (out / "phrases_gemma.json").write_text(json.dumps(phr_g, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (out / "lexicon_eval.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n"
                                                    for lang in res for x in res[lang]), encoding="utf-8")


if __name__ == "__main__":
    main()
