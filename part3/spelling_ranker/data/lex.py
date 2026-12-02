"""Spelling dictionary for the ranker data: native word -> typed spellings (Dakshina lexicon, Aksharantar).
Filters found by the spot check (check.py): the Tamil Dakshina lexicon has misaligned rows (நீர் -> moolam) and Aksharantar's
`Existing` source has odd Hindi spellings (हम -> hmm, यह -> eh). A spelling is kept only when its first letter can spell
the word's first sound; `Existing` is dropped for Hindi."""
import collections
import glob
import json
import os
import unicodedata

ROOT = os.environ["RANK_HEAD_WS"]                         # workspace holding dataset/dakshina, dataset/aksharantar (README)
nfc = lambda s: unicodedata.normalize("NFC", s)
FIRST = {}
for chars, letters in (("கக்ஷ", "kgcqx"), ("ங", "n"), ("ச", "scj"), ("ஜ", "jz"), ("ஞ", "ngj"), ("ட", "td"), ("ணநன", "n"), ("த", "td"), ("ப", "pbf"),
                       ("ம", "m"), ("ய", "yej"), ("ரற", "r"), ("லளழ", "lz"), ("வ", "vw"), ("ஷஸ", "s"), ("ஹ", "h"), ("அஆ", "a"), ("இஈ", "iey"),
                       ("உஊ", "uow"), ("எஏ", "eay"), ("ஐ", "ae"), ("ஒஓ", "ow"), ("ஔ", "ao"), ("ஃ", "afp"),
                       ("कखक़ख़", "kcqx"), ("गघग़", "g"), ("चछ", "c"), ("जझज़", "jzg"), ("टठतथ", "t"), ("डढदधड़ढ़", "d"), ("णनङञ", "n"), ("पफफ़", "pf"),
                       ("बभ", "bv"), ("म", "m"), ("य", "yj"), ("र", "r"), ("ल", "l"), ("वव़", "vw"), ("शषस", "sc"), ("ह", "h"), ("अआ", "au"),
                       ("इई", "iey"), ("उऊ", "uow"), ("एऐ", "aey"), ("ओऔऑ", "oa"), ("ऋ", "r"), ("क्ष", "kx"), ("ज्ञ", "gj")):
    for c in chars: FIRST[c] = set(letters)
def ok(native, roman): return roman[0] in FIRST.get(native[0], "abcdefghijklmnopqrstuvwxyz")
def load(lang, vocab):
    code = {"hi": "hin", "ta": "tam"}[lang]; lex = collections.defaultdict(collections.Counter)
    for p in glob.glob(f"{ROOT}/dataset/dakshina/dakshina_dataset_v1.0/{lang}/lexicons/*.tsv"):
        with open(p, encoding="utf-8") as _fh1:
            for l in _fh1:
                n, r, c = l.rstrip("\n").split("\t"); n = nfc(n); r = r.lower()
                if n in vocab and r.isascii() and r.isalpha() and ok(n, r): lex[n][r] += 3 * int(c)       # human spellings weigh more
    with open(f"{ROOT}/dataset/aksharantar/{code}/{code}_train.json", encoding="utf-8") as _fh:
        for l in _fh:
            o = json.loads(l); n = nfc(o["native word"]); r = o["english word"].lower()
            if lang == "hi" and o["source"] == "Existing": continue
            if n in vocab and r.isascii() and r.isalpha() and ok(n, r): lex[n][r] += 1
    return lex
