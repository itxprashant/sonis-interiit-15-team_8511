"""Written side: recognisers induced from answered written forms, compiled to regex, matched on a span.

A written form is cut into pieces: number runs (slots), punctuation/symbols, and words. Number runs are mapped to fact
fields by value (``4.30`` with h=4, m=30 -> slots h, m). Answers with the same skeleton (sequence of slot fields,
punctuation and word positions) form one recogniser; the punctuation and words seen at a position form a table. A table
entry can carry fact values that no slot explains (``pm`` -> ap=pm, ``cr`` -> scale=crore, ``$`` -> cur=USD), attributed
from statistics over all answers: >= 3 answers, P(value | word) >= 0.75 and >= 1.25 x the value's base rate (so a word
that merely co-occurs with the common value carries nothing; the common value becomes a learned default). Positions that share a word are unified into one word class, so
``4 baje`` + ``4:30 pm`` also read ``4:30 baje``.
"""
from __future__ import annotations

import collections
import re
import unicodedata
from dataclasses import dataclass, field

from frontend.questionnaire.core import FIELDS, canon, dec

# a leading-dot number (.75) only when no letter precedes it: in 'Rs.500' the dot ends 'Rs.'
NUM_RE = {"time": r"\d+", "amount": r"\d[\d,]*(?:\.\d+)?|(?<![^\W\d_])\.\d+"}
SLOT_RE = {"h": r"\d{1,2}", "m": r"\d{2}", "v": r"\d[\d,]*(?:\.\d+)?|(?<![^\W\d_])\.\d+"}
WORD_FIELDS = {"time": ("ap",), "amount": ("scale", "cur")}
NEUTRAL = set(":.,/-")                 # separators the slot patterns need; never dropped by the consistency pass
# currency symbols mean the same in every language (like digits): declared, not learned
SYMBOL_CUR = {"$": "USD", "₹": "INR", "£": "GBP", "€": "EUR", "¥": "JPY"}
# a word: letters plus Indic vowel signs / virama (Python's \w does not include combining marks); not the danda
WORD = r"(?:[^\W\d_]|[\u0900-\u0963\u0970-\u097F\u0B80-\u0BE5\u0BF0-\u0BFF])+"
_NATIVE_DIGITS = {ord(c): str(i) for base in (0x966, 0xBE6) for i, c in enumerate(chr(base + k) for k in range(10))}


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFC", text).translate(_NATIVE_DIGITS)
    t = re.sub(r"[\u200b-\u200d\ufeff]", "", t)
    t = t.replace("–", "-").replace("—", "-").replace(" ", " ")
    return re.sub(r"\s+", " ", t).strip().lower()


def pieces(family: str, text: str):
    """[(kind, surface)] with kind in num / punct / word."""
    t = normalise(text)
    out = []
    pat = re.compile(rf"(?P<num>{NUM_RE[family]})|(?P<word>{WORD})|(?P<punct>[^\s])", re.UNICODE)
    i = 0
    for m in pat.finditer(t):
        out.append((m.lastgroup, m.group(), m.start() > i or (out == [] and m.start() > 0)))
        i = m.end()
    # third element: was there whitespace before this piece (only used for display)
    return [(k, s) for k, s, _ in out]


def assign_slots(family: str, fact: dict, nums: list[str], d: dict):
    """Map number runs to fact fields by value. Returns (fields per run, fact) or None when the written digits do not
    carry the stated meaning (an inconsistent answer)."""
    if family == "time":
        fields, used = [], set()
        fact = dict(fact)
        for s in nums:
            n = int(s)
            if "h" not in used and (n == fact["h"] or n == d["h24"]) and len(s) <= 2:
                if n != fact["h"]:
                    fact["h"] = n
                fields.append("h"); used.add("h")
            elif "m" not in used and "h" in used and n == fact["m"] and len(s) == 2:
                fields.append("m"); used.add("m")
            else:
                return None
        if "h" not in used or ("m" not in used and fact["m"] != 0):
            return None
        return fields, fact
    if len(nums) != 1:
        return None
    v = dec(nums[0])
    if v is None:
        return None
    fact = dict(fact)
    if v == fact["v"]:
        fact["v"] = canon(v)
        return ["v"], fact
    if v == d["full"]:
        fact["v"], fact["scale"] = canon(v), None
        return ["v"], fact
    return None


@dataclass
class Shape:
    family: str
    skeleton: tuple                    # ("slot", f) | ("punct", i) | ("word", i)
    surfaces: list                     # the punct/word surface at each non-slot position, in order


def shape_of(family: str, written: str, fact: dict, d: dict):
    ps = pieces(family, written)
    nums = [s for k, s in ps if k == "num"]
    a = assign_slots(family, fact, nums, d)
    if a is None:
        return None, None
    fields, fact = a
    skel, surf, ni, pi = [], [], 0, 0
    for k, s in ps:
        if k == "num":
            skel.append(("slot", fields[ni])); ni += 1
        else:
            skel.append((k, pi)); surf.append(s); pi += 1
    return Shape(family, tuple(skel), surf), fact


@dataclass
class Recogniser:
    id: str
    family: str
    skeleton: tuple
    classes: list                      # class id per non-slot position
    support: list = field(default_factory=list)
    regex: re.Pattern | None = None


@dataclass
class WrittenModel:
    family: str
    recognisers: list
    tables: dict                       # class id -> {surface: {field: value}}
    defaults: dict = field(default_factory=dict)   # word-carried field -> value when no written word carries it
    support: dict = field(default_factory=dict)    # (class id, surface) -> answer ids that wrote it
    dropped: list = field(default_factory=list)    # words removed by the consistency pass, with the reason

    def match(self, text: str):
        """All (recogniser id, fact, words) whose pattern matches the whole span."""
        t = normalise(text)
        out = []
        for r in self.recognisers:
            m = r.regex.fullmatch(t)
            if not m:
                continue
            fact = {f: None for f in FIELDS[self.family]}
            fact.update(self.defaults)
            if self.family == "time":
                fact["m"] = 0
            words, ok = [], True
            for k, (kind, x) in enumerate(r.skeleton):
                g = m.group(f"g{k}")
                if kind == "slot":
                    if x in ("h", "m"):
                        fact[x] = int(g)
                    else:
                        fact[x] = dec(g)
                        if fact[x] is None:
                            ok = False
                        else:
                            fact[x] = canon(fact[x])
                else:
                    if kind == "word":
                        words.append(g)
                    for f, v in self.tables[r.classes[x]].get(g, {}).items():
                        fact[f] = v
            if self.family == "time" and (fact["h"] is None or fact["h"] > 24 or fact["m"] >= 60):
                ok = False
            if ok:
                out.append((r.id, fact, words))
        return out


def _attribute(family, shaped):
    """Global P(field=value | word) over the answers, for the word-carried fields."""
    cnt = collections.defaultdict(collections.Counter)
    for shape, fact, _ in shaped:
        for s in set(shape.surfaces):
            for f in WORD_FIELDS[family]:
                cnt[(s, f)][fact[f]] += 1
    return cnt


def induce(family: str, answers, min_p: float = 0.75, min_n: int = 3, min_lift: float = 1.25,
           min_agree: float = 0.5):
    """answers: [(answer id, written, fact, derived)] -> (WrittenModel, rejected ids with reason).

    After the tables and defaults are built, a consistency pass re-reads every answer with the generated regexes: a
    word (or a non-separator symbol) whose answers mostly disagree with what the regexes extract for the word-carried
    fields is dropped (`$` read as the INR default although its answers said USD; `million` carrying no scale). A form
    with that word then misses and goes to the fallback instead of being misread. ``min_agree``: the share of a word's
    answers that must agree for it to stay."""
    shaped, rejected = [], []
    written_of = {}
    for aid, written, fact, d in answers:
        written_of[aid] = written
        shape, fact2 = shape_of(family, written, fact, d)
        if shape is None:
            rejected.append((aid, "digits do not carry the stated meaning"))
            continue
        syms = {SYMBOL_CUR[x] for x in shape.surfaces if x in SYMBOL_CUR}
        if family == "amount" and syms and fact2["cur"] not in syms:
            rejected.append((aid, "currency symbol contradicts the stated currency"))
            continue
        shaped.append((shape, fact2, aid))
    stats = _attribute(family, shaped)
    base = {f: collections.Counter(fact[f] for _, fact, _ in shaped) for f in WORD_FIELDS[family]}
    # position nodes: (skeleton, pos); union positions that share a surface word (words only, not punct)
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_surface = {}
    for shape, _, _ in shaped:
        for (kind, i) in (s for s in shape.skeleton if s[0] != "slot"):
            node = (shape.skeleton, i)
            find(node)
            if kind == "word":
                key = ("word", shape.surfaces[i])
                if key in by_surface:
                    parent[find(node)] = find(by_surface[key])
                else:
                    by_surface[key] = node
    tables = collections.defaultdict(dict)
    groups = collections.defaultdict(list)
    for shape, fact, aid in shaped:
        groups[shape.skeleton].append((shape, fact, aid))
        for (kind, i) in (s for s in shape.skeleton if s[0] != "slot"):
            cls = find((shape.skeleton, i))
            s = shape.surfaces[i]
            vals = tables[cls].setdefault(s, {})
            if family == "amount" and s in SYMBOL_CUR:
                vals["cur"] = SYMBOL_CUR[s]
            for f in WORD_FIELDS[family]:
                if f in vals:
                    continue
                c = stats[(s, f)]
                tot = sum(c.values())
                v, n = c.most_common(1)[0]
                prior = base[f][v] / max(1, sum(base[f].values()))
                # >= min_n answers at P >= min_p, or a unanimous pair; always lift over the base rate
                enough = (n >= min_n and n / tot >= min_p) or (n >= 2 and n == tot)
                if v is not None and enough and n / tot >= min_lift * prior:
                    vals[f] = v
    cls_ids = {c: f"c{k}" for k, c in enumerate(sorted(tables, key=str))}
    tables = {cls_ids[c]: t for c, t in tables.items()}
    recs = []
    for k, (skel, items) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))):
        classes = [cls_ids[find((skel, i))] for (kind, i) in skel if kind != "slot"]
        r = Recogniser(id=f"rec.{family}.{k}", family=family, skeleton=skel, classes=classes,
                       support=[aid for _, _, aid in items])
        recs.append(r)
    # defaults: a word-carried field whose value no written word explains, agreed by >= 80% of such answers
    defaults = {}
    for f in WORD_FIELDS[family]:
        vals = collections.Counter()
        for shape, fact, _ in shaped:
            carried = any(f in tables[cls_ids[find((shape.skeleton, i))]].get(shape.surfaces[i], {})
                          for (kind, i) in shape.skeleton if kind != "slot")
            if not carried:
                vals[fact[f]] += 1
        if vals:
            v, n = vals.most_common(1)[0]
            if v is not None and n >= min_n and n / sum(vals.values()) >= 0.8:
                defaults[f] = v
    uses = collections.defaultdict(list)
    for shape, fact, aid in shaped:
        for (kind, i) in (x for x in shape.skeleton if x[0] != "slot"):
            uses[(cls_ids[find((shape.skeleton, i))], shape.surfaces[i], kind)].append(aid)
    meaning = {aid: fact for _, fact, aid in shaped}
    dropped = []
    for _ in range(3):
        recs = [r for r in recs if all(tables[c] for c in r.classes)]
        model = WrittenModel(family, recs, tables, defaults)
        for r in recs:
            r.regex = compile_regex(r, tables)
        agree = {}
        for aid, f in meaning.items():
            hits = model.match(written_of[aid])
            got = {tuple((x, str(h[1][x])) for x in WORD_FIELDS[family]) for h in hits}
            agree[aid] = got == {tuple((x, str(f[x])) for x in WORD_FIELDS[family])}
        bad = []
        for (cid, surface, kind), aids in uses.items():
            if surface not in tables[cid] or (kind == "punct" and surface in NEUTRAL):
                continue
            share = sum(agree[a] for a in aids) / len(aids)
            if share < min_agree:
                bad.append((cid, surface, share, aids))
        if not bad:
            break
        for cid, surface, share, aids in bad:
            del tables[cid][surface]
            dropped.append({"table": cid, "surface": surface, "answers": len(aids), "agree": round(share, 3),
                                "reason": "most answers that wrote it disagree with what the regexes extract",
                                "examples": [{"written": written_of[a], "meaning": {k: str(v) for k, v in meaning[a].items()}}
                                          for a in aids[:3]]})
    recs = [r for r in recs if all(tables[c] for c in r.classes)]
    model = WrittenModel(family, recs, tables, defaults,
                         support={(c, s): a for (c, s, _), a in uses.items() if s in tables[c]}, dropped=dropped)
    for r in recs:
        r.regex = compile_regex(r, tables)
    return model, rejected


def compile_regex(r: Recogniser, tables) -> re.Pattern:
    parts, prev = [], None
    for k, (kind, x) in enumerate(r.skeleton):
        if kind == "slot":
            body = SLOT_RE[x]
        else:
            alts = sorted(tables[r.classes[x]], key=len, reverse=True)
            body = "|".join(re.escape(a) for a in alts)
        sep = "" if prev is None else (r"\s+" if (prev == "word" and kind == "word") else r"\s*")
        parts.append(f"{sep}(?P<g{k}>{body})")
        prev = kind
    return re.compile("".join(parts))


def pattern_text(r: Recogniser, tables) -> str:
    """Human-readable pattern in the plan's pattern language."""
    out = []
    for kind, x in r.skeleton:
        if kind == "slot":
            out.append("{" + x + "}")
        else:
            alts = sorted(tables[r.classes[x]])
            out.append(alts[0] if len(alts) == 1 else "@" + r.classes[x])
    return "~".join(out)
