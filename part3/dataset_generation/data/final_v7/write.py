"""Gemma writes the v7 generated replies (docs/plans/final_tagger_run.md §5.2-5.4); the briefs, values and gates are code (cells.py).

  python -m dataset_generation.data.final_v7.write write --n 8000 --out raw.jsonl --url http://127.0.0.1:PORT/v1   # Gemma writes
  python -m dataset_generation.data.final_v7.write rows --raw raw.jsonl --out gen_rows.jsonl                     # plan check + code gates
  python -m dataset_generation.data.final_v7.write judge --rows gen_rows.jsonl --out gen_judged.jsonl --url ...  # Gemma naturalness
  python -m dataset_generation.data.final_v7.write keep --judged gen_judged.jsonl --out gen.jsonl                # >= 4/5 -> label set
  python -m dataset_generation.data.final_v7.write dry --n 6                                                     # print prompts

C2 cells (cells.C2_CELLS: products_models, unicode_math, homographs, bhojpuri, proper_nouns at the C2 sizes): `--cells c2` (or `c2:a,b`); own RNG
namespace, PLAIN slots (homographs: planned lang), `exact` slots (the agreed span must equal the planned one), synthetic medicine brand names marked.
Endterm cells (cells.NEW_CELLS: count_vs_id, mixed_fraction, dot_clock, and_between, bhojpuri, proper_nouns): `--cells new` (or a comma
list) on write / topup / keep / dry selects them instead of cells.CELLS (the v7 table, ids and mix stay as they were). Weights are kept
rows wanted, so --n 6500 briefs gives about 13,000 kept rows. A Bhojpuri brief asks for Devanagari Bhojpuri; its rows carry
lang_actual = bho (pair stays hi-en). `rows` drops any reply holding a held-out word (tagger/tests/regress/heldout_vocab.json).

write: one brief = one target cell (cells.CELLS, briefs allocated by weight, exact counts) x domain x role x register x act x pair x
script x style axes x persona x prompt phrasing x temperature; K=5 messages, each with its own code-sampled slots (minimal-pair cells
alternate the cue by message number). RNG rng_for("final_v7_synth", ...). Resumable (briefs already in --out are skipped).
rows: every slot phrase must be in its message verbatim (case-insensitive; a suffix may be glued to the last word) -> planned spans;
then LID (native words present), length 4-60 words, eval contamination (mine.eval_guard), exact and MinHash near-duplicates
(token 3-grams, Jaccard >= 0.8), at most 20 rows per skeleton. 3% of briefs (by hash) go to split dev (synth_dev, never trained).
judge: Gemma scores "would an Indian service agent send this" 1-5 (JSON); keep >= 4.
Then label.sh TASKS=gen:tag+value (Gemma and Qwen blind to the plan) and reconcile --gen (plan + both models must agree).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import threading
import time

from shared.paths import FRONTEND_DATA
from shared.rng import rng_for

from ..tagging_v5.targets import ACTS, REGISTERS
from . import cells as C

MODEL = "google/gemma-4-31B-it"
K = 5
SCRIPTS = {
    "hi-en": [("latin", 0.80, "Hindi in LATIN letters (romanised, as people type it), English words in Latin letters. No Devanagari at all."),
              ("devanagari", 0.12, ("Hindi in DEVANAGARI script (every Hindi word: आपका, है, करें, कल), English words in Latin letters. "
                                   "Items stay exactly as given.")),
              ("mixed", 0.08, "mostly romanised Hindi, but two or three Hindi words in Devanagari (e.g. धन्यवाद, जी, कृपया), English in Latin letters.")],
    "ta-en": [("tamil", 0.65, "Tamil in TAMIL SCRIPT, English words in LATIN letters, often with Tamil suffixes glued to English words (meeting-ல, account-க்கு)."),
              ("tanglish", 0.30, "Tamil in LATIN letters (romanised Tanglish: unga, irukku, pannunga), English words in Latin letters. No Tamil script at all."),
              ("tamil_all", 0.05, "Tamil in Tamil script, and some English words also written in Tamil script.")],
}
# Gemma often ignores the script asked (smokes 210046 / 210218: devanagari briefs came back romanised, a third of tamil briefs as
# Tanglish). The reply is still good text, so it is kept and its row records the script it shows (`script`) beside the one asked
# (`script_asked`); a letter of a third Indic script (a Telugu word in a Tamil reply) drops it.
NATIVE_CH = {"hi-en": re.compile(r"[\u0900-\u097F]"), "ta-en": re.compile(r"[\u0B80-\u0BFF]")}
OTHER_INDIC = {"hi-en": re.compile(r"[\u0980-\u0DFF]"), "ta-en": re.compile(r"[\u0900-\u0B7F\u0C00-\u0DFF]")}


def script_seen(row):
    """-> latin | mixed | native (Devanagari / Tamil) from the share of alphabetic tokens with native letters; None if a letter of
    another Indic script appears"""
    if OTHER_INDIC[row["pair"]].search(row["text"]): return None
    words = [t for t in row["tokens"] if any(ch.isalpha() for ch in t)]
    nat = sum(bool(NATIVE_CH[row["pair"]].search(t)) for t in words)
    if nat == 0: return "latin" if row["pair"] == "hi-en" else "tanglish"
    if nat / max(1, len(words)) < 0.3: return "mixed"
    return "devanagari" if row["pair"] == "hi-en" else "tamil"


# cells whose phrases carry romanised Hindi or Tamil-script words: lock the script so the phrase fits the message
LOCK = {"ORDINAL.fem", "ORDINAL.obl", "pair.day_vs_ordinal", "pair.date_vs_fraction", "pair.marks_vs_date", "pair.duration", "lang.script_vs_spoken"}
LOCKED = {"hi-en": {"latin", "mixed"}, "ta-en": {"tamil", "tamil_all"}}
REGS = [r for r in REGISTERS if r not in ("all caps notice", "lowercase no punctuation")]     # casing is a style axis here
CAPS_DOMAINS = {"sms_alert", "govt", "society", "traffic"}
CITIES = ["Pune", "Lucknow", "Chennai", "Madurai", "Indore", "Coimbatore", "Patna", "Nagpur", "Trichy", "Jaipur", "Bhopal", "Salem", "Kanpur", "Vellore"]
TRAITS = ["brisk and to the point", "warm and chatty", "formal and careful", "casual, uses slang", "patient, explains slowly", "upbeat"]
CURRENCY = ["₹", "₹", "Rs.", "Rs", "₨", "INR", "$", "AED"]

SYSTEMS = [
    """You write realistic messages that an Indian voice agent or assistant is about to SPEAK or send to a user. They are training data
for a text-normalisation tagger, so they must read exactly like real agent text: specific, natural, varied, never a template.
- Follow the language pair, script and style instructions exactly.
- Each message must contain its listed items EXACTLY as given (same characters), used with the meaning given. You may glue a
  suffix to the last word of an item (-ல, -க்கு, -ko). Make the meaning clear from the words around it; never explain an item in brackets.
- The {k} messages differ from each other in opening, sentence shape, length and wording.
- Output exactly {k} lines, numbered "1)" to "{k})", one message per line, nothing else.""",
    """Write {k} short messages in the voice of an Indian customer-facing agent (a call, a chat or an app notification). Real people will
hear them read aloud, so they must sound like something a real agent would say, in the language mix and script asked for.
Every message has its own required items: copy each item character for character (a suffix such as -ல or -ko may follow its last word)
and use it in the sense described, so a listener understands what it is from the context alone. No brackets, no notes, no quotes
around items. Vary how each message starts and how it is built.
Answer with {k} numbered lines "1)" ... "{k})" and nothing else.""",
    """Task: compose {k} distinct agent replies (Indian service context) for a speech system's training set.
Constraints: (a) language pair, script, register and style as specified; (b) each reply contains each of its items verbatim, in the
meaning stated next to it (a glued suffix on the item's last word is fine); (c) the context must make each item's meaning obvious;
(d) no explanations, no brackets, no placeholders; (e) replies differ in structure and wording.
Format: {k} lines numbered "1)" to "{k})"; no other text.""",
]
SYSTEM_SHA = hashlib.sha1("\n----\n".join(SYSTEMS).encode()).hexdigest()[:10]


ALL_CELLS = {**C.CELLS, **C.NEW_CELLS, **{k: v for k, v in C.C2_CELLS.items() if k not in C.NEW_CELLS}}
ACTIVE = []                                                      # cell names selected by --cells; empty = the v7 table
C2 = [False]                                                     # --cells c2 | c3: that table's key (its own weights, briefs and ids namespace)
TABLES = {"c2": C.C2_CELLS, "c3": C.C3_CELLS, "c4": C.C4_CELLS, "c5": C.C5_CELLS}


def select_cells(arg):
    """'new' | 'c2' | 'c3' | 'a,b' | '' -> sets ACTIVE (module state read by table()). `c2` = C.C2_CELLS: products_models, unicode_math, homographs,
    bhojpuri, proper_nouns at the C2 sizes; `c3` = C.C3_CELLS (hrs_clock, slash_date); a comma list is looked up in that table when
    `c2:` / `c3:` prefixes it (c2:homographs,bhojpuri)."""
    key = (arg or "").split(":")[0]
    C2[0] = key if key in TABLES else False
    if C2[0] and ":" not in arg: names = list(TABLES[key])
    elif C2[0]: names = [x for x in arg.split(":", 1)[1].split(",") if x]
    elif arg == "new": names = list(C.NEW_CELLS)
    else: names = [x for x in (arg or "").split(",") if x]
    pool = TABLES[C2[0]] if C2[0] else ALL_CELLS
    bad = [x for x in names if x not in pool]
    if bad: raise SystemExit(f"unknown cells {bad}; known: {sorted(pool)}")
    ACTIVE[:] = names


def table():
    if C2[0]: return {k: TABLES[C2[0]][k] for k in ACTIVE}
    return {k: ALL_CELLS[k] for k in ACTIVE} if ACTIVE else C.CELLS


def spec_of(cell):
    t = table()
    return t[cell] if cell in t else ALL_CELLS[cell]


def is_endterm_cell(cell):
    return bool(C2[0]) or cell in C.NEW_CELLS or cell in C.C2_CELLS or cell in C.C3_CELLS or cell in C.C4_CELLS or cell in C.C5_CELLS


def brief_rng(name):
    """the RNG of a brief generator: the C2 table has its own namespace so its briefs never repeat the endterm cells' briefs of the same name"""
    return rng_for("final_v7_synth", name, *((C2[0],) if C2[0] else ()))


def allocate(n):
    """exact brief counts per cell, proportional to weight (largest remainder)"""
    w = {k: v[0] for k, v in table().items()}; tot = sum(w.values())
    raw = {k: n * x / tot for k, x in w.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:n - sum(out.values())]: out[k] += 1
    return out


def pick_script(rng, pair, cell):
    sc = [s for s in SCRIPTS[pair] if cell not in LOCK or s[0] in LOCKED[pair]]
    return rng.choices(sc, weights=[s[1] for s in sc])[0]


def companions(cell, pair, domain):
    """cells that may add a second slot to a message: not a pair / lang cell, legal for the pair, and fit the domain"""
    return sorted(k for k, (_w, prs, doms, _g) in C.CELLS.items() if k != cell and "." in k and not k.startswith(("pair.", "lang."))
                  and (prs == "both" or pair == "hi-en") and (domain == "mixed" or domain in doms) and k not in LOCK)


def make_brief(rng, cell, pair, brief_id, script=None):
    """one brief; `script` forces the script asked (top-up briefs), else it is drawn by SCRIPTS weight within the cell's lock"""
    names = C.N.pools(); tab = C.N.table()
    spec = spec_of(cell)
    _w, _prs, doms, gen = spec[:4]
    opts = spec[4] if len(spec) > 4 else {}
    domain = rng.choice(doms)
    sc = pick_script(rng, pair, cell)
    if opts.get("script"): sc = (opts["script"], 1.0, opts["script_text"])      # e.g. Bhojpuri: Devanagari only
    if opts.get("script_by_pair"): sc = (opts["script_by_pair"][pair][0], 1.0, opts["script_by_pair"][pair][1])     # e.g. homographs: romanised only
    if script and not opts.get("script") and not opts.get("script_by_pair"): sc = next(x for x in SCRIPTS[pair] if x[0] == script)
    side = "hi" if pair == "hi-en" else "ta"
    agent = tab[rng.choice(sorted(names[f"{side}_first"]["train"]))][0][0]
    case = "normal"
    if sc[0] in ("latin", "tanglish"):
        r = rng.random()
        case = "caps" if r < 0.10 and domain in CAPS_DOMAINS else "lower" if r < 0.25 else "normal"
    style = {"case": case, "sentences": rng.choice([1, 1, 2, 2, 3, 4]), "extra": rng.choice([0, 1, 1, 2, 3]),
                 "number_words": rng.random() < 0.25 and not opts.get("lang_actual"), "currency": rng.choice(CURRENCY)}
    ctx = {"pair": pair, "domain": domain, "script": sc[0]}
    comp = [] if is_endterm_cell(cell) else companions(cell, pair, domain)       # endterm / C2 cells carry their own facts
    msgs = []
    for k in range(1, K + 1):
        slots = gen(rng, ctx, k)
        if comp and rng.random() < 0.3:
            extra = C.CELLS[c := rng.choice(comp)][3](rng, ctx, k)
            if all(e["phrase"].lower() not in s["phrase"].lower() and s["phrase"].lower() not in e["phrase"].lower() for e in extra for s in slots):
                slots += [dict(e, companion=c) for e in extra]
        msgs.append(slots)
    return dict(brief_id=brief_id, cell=cell, pair=pair, domain=domain, script=sc[0], script_text=sc[2], **({"lang_actual": opts["lang_actual"]} if opts.get("lang_actual") else {}),
                role=rng.choice(C.ROLES), register=rng.choice(REGS), act=rng.choice(ACTS + ["correct an earlier wrong detail ('X nahi, Y' / 'X இல்ல, Y')"]),
                persona=f"{agent} from {rng.choice(CITIES)}, {rng.choice(TRAITS)}", style=style,
                phrasing=rng.randrange(len(SYSTEMS)), temperature=rng.choice([0.7, 0.8, 0.9, 1.0]), slots=msgs)


def briefs(n):
    rng = brief_rng("briefs")
    out = []
    for ci, (cell, cnt) in enumerate(allocate(n).items()):
        prs = table()[cell][1]
        for i in range(cnt):
            pair = "hi-en" if prs == "hi" or (i + ci) % 2 == 0 else "ta-en"      # ci: a 1-brief smoke still sees both pairs
            out.append(make_brief(rng, cell, pair, f"v7g:{cell}:{pair}:{i:05d}"))
    return out


def style_text(b):
    s, hi = b["style"], b["pair"] == "hi-en"
    parts = [{"normal": "normal casing", "lower": "all lowercase, light punctuation, like a quick SMS (items keep their own characters)",
              "caps": "ALL CAPS like an SMS alert"}[s["case"]]]
    if s["extra"]: parts.append(f"besides the items, about {s['extra']} other fact(s) of your own (amounts, dates, times, codes, names)")
    else: parts.append("no facts besides the items")
    if s["number_words"]: parts.append("other numbers as words (" + ("saade teen, dedh, paune do, sawa, do" if hi else "Tamil number words: ரெண்டு, மூணு, அரை") + ")")
    if s["extra"]: parts.append(f"money written with {s['currency']}")
    return "; ".join(parts)


def messages(b):
    lines = []
    for k, slots in enumerate(b["slots"], 1):
        for t, s in enumerate(slots):
            lines.append(f"{f'{k})' if t == 0 else '  '} \"{s['phrase']}\" = {s['cue']}")
    lang = b["pair"] + (" (the language is BHOJPURI, not Hindi)" if b.get("lang_actual") == "bho" else "")
    user = (f"Language pair: {lang}\nScript: {b['script_text']}\nSetting: {C.DOMAINS[b['domain']]}.\nYou: {b['role']} "
            f"({b['persona']}).\nRegister: {b['register']}\nSpeech act: {b['act']}\nStyle: {style_text(b)}\n"
            f"Length: {b['style']['sentences']} sentence(s), at most 40 words per message.\n\nItems per message:\n" + "\n".join(lines) +
            f"\n\nWrite the {K} messages, in this order. Script for every message: {b['script_text']}")
    return [{"role": "system", "content": SYSTEMS[b["phrasing"]].replace("{k}", str(K))}, {"role": "user", "content": user}]


NUM = re.compile(r"^\s*(\d+)\)\s*(.+?)\s*$")


def parse(text):
    got = {}
    for line in (text or "").splitlines():
        m = NUM.match(line)
        if m and 1 <= int(m.group(1)) <= K and m.group(2).strip('"'): got[int(m.group(1))] = m.group(2).strip().strip('"')
    return got


# ---------------------------------------------------------------------------------------------------------------- plan check
LEAD, TRAIL = "(\"'“‘[«", ".,;:!?)\"'”’]»…"
GLUE = re.compile(r"^(?:-?[ऀ-ॿ஀-௿]+|-[a-z]+|'s)$")


def _eq(tok, p, first, last):
    t, q = tok.casefold(), p.casefold()
    if first: t = t.lstrip(LEAD)
    if t == q: return True
    t2 = t.rstrip(TRAIL) if last else t.rstrip(",;")
    if t2 == q or t2 == q.rstrip(TRAIL): return True
    return last and t2.startswith(q) and bool(GLUE.match(t2[len(q):]))


def find_slot(tokens, slot, taken=()):
    """-> (i, j) of the slot's surface tokens, or None. The phrase must be a run of tokens (first match not overlapping `taken`)."""
    P, Sx = slot["phrase"].split(), slot["surface"].split()
    off = next((o for o in range(len(P) - len(Sx) + 1) if P[o:o + len(Sx)] == Sx), None)
    if off is None: return None
    for i in range(len(tokens) - len(P) + 1):
        if all(_eq(tokens[i + t], P[t], t == 0, t == len(P) - 1) for t in range(len(P))):
            sp = (i + off, i + off + len(Sx))
            if not any(a < sp[1] and sp[0] < b for a, b in taken): return sp
    return None


def plan_row(r):
    """raw reply -> row with `plan` [{i, j, leaf, value, lang, cell}] or (None, why)"""
    toks = r["text"].split(); plan, taken = [], []
    for s in r["slots"]:
        sp = find_slot(toks, s, taken)
        if sp is None: return None, "plan_miss"
        taken.append(sp)
        nat = "hi" if r["pair"] == "hi-en" else "ta"
        plan.append(dict(i=sp[0], j=sp[1], leaf=s["leaf"], value=s["value"], lang={"en": "en", "native": nat}.get(s["lang"]),
                         cell=s.get("companion", r["cell"]), **({"exact": True} if s.get("exact") else {})))
    split = "dev" if int(hashlib.md5(r["brief_id"].encode()).hexdigest()[:6], 16) % 100 < 3 else "train"
    return dict(id=r["id"], pair=r["pair"], tokens=toks, text=" ".join(toks), source="v7gen", split=split, plan=plan,
                brief_id=r["brief_id"], cell=r["cell"], domain=r["domain"], script=r["script"],
                **({"synthetic_names": True} if any(s.get("synthetic") for s in r["slots"]) else {}), **({"topup": r["topup"]} if r.get("topup") else {}),
                **({"lang_actual": r["lang_actual"]} if r.get("lang_actual") else {})), "ok"


# ------------------------------------------------------------------------------------------------------------------ gates
def native_words():
    out = {"hi": set(), "ta": set()}
    for line in (FRONTEND_DATA / "function_words.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith(("#", "roman\t")) or not line.strip(): continue
        f = line.split("\t")
        if len(f) > 1 and f[1] in out: out[f[1]].add(f[0].lower())
    return out


NATIVE = {"hi": re.compile(r"[ऀ-ॿ]"), "ta": re.compile(r"[஀-௿]")}


# romanised Tamil: function_words.tsv holds 35 Tamil rows, so the smoke dropped 19 of 30 real Tanglish replies ("Unga D.No. 622/5 file
# process aagiduchu"). Common words plus verb / case endings, Latin suffixes glued with a hyphen (request-ai, event-a).
TANGLISH = {"unga", "ungal", "ungalukku", "ungaluku", "ungaloda", "naan", "naanga", "nanga", "neenga", "neengal", "avar", "avaru", "avanga", "ivanga", "kitta", "pathi", "iruku", "irukku", "irukkum", "irundhu", "irunthu", "illa", "illai", "illaya", "panni", "pannunga", "panren", "panrom", "pannuvom", "panniten", "pannalam", "pannanum", "pannu", "varum", "vandhurchu", "vandhiruku", "vandhuruchu", "aagiduchu", "aagidum", "aayiduchu", "mudinjiduchu", "mudinjirchu", "kulla", "thaan", "dhaan", "nu", "enna", "epdi", "eppadi", "sollunga", "solren", "paarunga", "paathu", "konjam", "romba", "seri", "sari", "inniki", "innaiku", "inaikku", "naalaikku", "nalaikku", "ippo", "ipo", "apparam", "aprom", "mattum", "oda", "vanakkam", "kedaikkum", "kidaikkum", "kidaikum", "venum", "vendam", "vechu", "anupunga", "anupitom", "anupittom", "pesuren", "pesunga", "kudunga", "edhuku", "ethukku", "yaaru", "enga", "inga", "anga"}
TANGLISH_END = re.compile(r"(?:[a-z]{2,}(?:unga|inga|kkum|kkanum|iduchu|iruku|irukku|ruchu|chu|dhu|rom|vom|nanum)|"
                          r"[a-z0-9]+-(?:la|le|ku|kku|ai|a|ah|oda|nu|um|thaan))$")


def lid_ok(row, words):
    nat = "hi" if row["pair"] == "hi-en" else "ta"
    if NATIVE[nat].search(row["text"]): return True
    toks = [w.lower().strip(TRAIL + LEAD) for w in row["tokens"]]
    hits = sum(t in words[nat] or (nat == "ta" and (t in TANGLISH or bool(TANGLISH_END.match(t)))) for t in toks)
    return hits >= (2 if len(row["tokens"]) >= 8 else 1)


def skeleton(row):
    t = list(row["tokens"])
    for p in row["plan"]:
        for k in range(p["i"], p["j"]): t[k] = "<S>" if k == p["i"] else ""
    return re.sub(r"\d+", "0", " ".join(w for w in t if w).lower())


def _h(x, seed):
    return int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8, key=seed.to_bytes(4, "little")).digest(), "little")


def minhash_dups(rows, perms=32, bands=8, thr=0.8):
    """ids of rows whose token-3-gram Jaccard with an earlier kept row is >= thr (LSH candidates, exact check)"""
    r = perms // bands; buckets = collections.defaultdict(list); sh, drop = {}, set()
    for row in rows:
        w = row["text"].lower().split()
        g = {" ".join(w[i:i + 3]) for i in range(max(1, len(w) - 2))}
        sig = [min(_h(x, s) for x in g) for s in range(perms)]
        cands = {c for b in range(bands) for c in buckets[(b, tuple(sig[b * r:(b + 1) * r]))]}
        if any(len(g & sh[c]) / len(g | sh[c]) >= thr for c in cands): drop.add(row["id"]); continue
        sh[row["id"]] = g
        for b in range(bands): buckets[(b, tuple(sig[b * r:(b + 1) * r]))].append(row["id"])
    return drop


def plan_any(r, sib):
    """plan the reply with its own items, else with a sibling message's items (Gemma sometimes writes the briefs' messages out of
    order: smoke 210218 lost 4 of 15 ID.as_number replies that way). A sibling match takes that message's slots and labels."""
    row, why = plan_row(r)
    if row is not None: return row, why
    for k, slots in sorted(sib.get(r["brief_id"], {}).items()):
        if k == r.get("k"): continue
        row, _ = plan_row(dict(r, slots=slots))
        if row is not None: return dict(row, slots_from=k), "ok"
    return None, why


def gate_rows(raw, contaminated, max_skel=20, heldout=None):
    """-> kept rows, Counter of drops. `heldout`: a set of normalised words (cells.load_heldout()); a row holding one is dropped"""
    words, drop, kept, seen, skel = native_words(), collections.Counter(), [], set(), collections.Counter()
    sib = collections.defaultdict(dict)
    for r in raw:
        if r.get("status") == "ok": sib[r["brief_id"]][r.get("k", 0)] = r["slots"]
    for r in sorted(raw, key=lambda r: r["id"]):
        if r.get("status") != "ok": drop[f"write_{r.get('status')}"] += 1; continue
        row, why = plan_any(r, sib)
        if row is None: drop[why] += 1; continue
        if "slots_from" in row: drop["(recovered_from_sibling)"] += 1
        if not 4 <= len(row["tokens"]) <= 60: drop["length"] += 1; continue
        if heldout and (any(C.norm(t) in heldout for t in row["tokens"]) or C.has_symbol(row["text"])): drop["heldout"] += 1; continue
        if row.get("cell") not in C.ENGLISH_CELLS and not lid_ok(row, words): drop["lid"] += 1; continue      # C5 English replies: no native words by design
        seen_sc = script_seen(row)
        if seen_sc is None: drop["other_script"] += 1; continue
        row["script_asked"], row["script"] = row["script"], seen_sc
        if row.get("topup") and seen_sc != canon(row["script_asked"]): drop["topup_script"] += 1; continue   # top-ups exist to fill that script
        if (c := contaminated(row["tokens"])): drop[c] += 1; continue
        if row["text"].lower() in seen: drop["duplicate"] += 1; continue
        seen.add(row["text"].lower())
        sk = skeleton(row)
        if skel[sk] >= max_skel: drop["skeleton_cap"] += 1; continue
        skel[sk] += 1
        kept.append(row)
    near = minhash_dups(kept)
    drop["near_duplicate"] += len(near)
    return [r for r in kept if r["id"] not in near], drop


# ------------------------------------------------------------------------------------------------------------------ balance
# The script mix and the cell mix of the kept rows should match the briefs (SCRIPTS weights within each cell's lock, CELLS weights).
# Gemma writes romanised text for many native-script briefs and some cells lose more replies at the plan check, so after a pass:
# `topup` writes extra briefs for every (cell, pair, script) group short of its target (top-up replies count only when they show the
# script asked), and `keep` caps each pair's romanised rows at their target share of that pair.
ROMAN = {"hi-en": "latin", "ta-en": "tanglish"}


def canon(script):
    """script_seen cannot tell tamil_all (English words in Tamil script too) from tamil, so both count as tamil"""
    return "tamil" if script == "tamil_all" else script


def targets(n, kept_total):
    """(cell, pair, script) -> kept rows wanted: the base briefs' mix scaled to `kept_total`"""
    c = collections.Counter((b["cell"], b["pair"], canon(b["script"])) for b in briefs(n))
    return {k: v * kept_total / max(1, sum(c.values())) for k, v in c.items()}


def topup_briefs(n, kept, rnd, prev=(), min_yield=0.25, max_frac=0.5):
    """-> new briefs for the groups short of target (ids v7g:<cell>:<pair>:t<rnd>_<i>, script forced). Group yield = kept rows of the
    group per brief written for it so far (base briefs + `prev` top-up briefs; floor min_yield x K); total capped at max_frac x n."""
    asked = collections.Counter((b["cell"], b["pair"], canon(b["script"])) for b in [*briefs(n), *prev])
    got = collections.Counter((r["cell"], r["pair"], r["script"]) for r in kept if r["script"] == canon(r.get("script_asked", r["script"])))
    tot = targets(n, len(kept))
    rng = brief_rng(f"topup{rnd}")
    have = collections.Counter((r["cell"], r["pair"], r["script"]) for r in kept)
    need = {}
    for g, want in sorted(tot.items()):
        short = want - have[g]
        if short < 1: continue
        y = max(min_yield * K, got[g] / max(1, asked[g]))
        need[g] = math.ceil(short / y)
    scale = min(1.0, max_frac * n / max(1, sum(need.values())))
    out = []
    for (cell, pair, script), m in sorted(need.items()):
        for i in range(max(1, round(m * scale))):
            b = make_brief(rng, cell, pair, f"v7g:{cell}:{pair}:t{rnd}_{i:05d}", script=script)
            out.append(dict(b, topup=rnd))
    return out


def cap_roman(rows, n):
    """drop seeded-random romanised rows of a pair above the romanised share of that pair's briefs; -> rows, {pair: dropped}"""
    base = briefs(n)
    rng = brief_rng("cap_roman")
    out, dropped = [], {}
    for pair, rom in ROMAN.items():
        pr = [r for r in rows if r["pair"] == pair]
        share = sum(b["script"] == rom for b in base if b["pair"] == pair) / max(1, sum(b["pair"] == pair for b in base))
        roman = sorted((r for r in pr if r["script"] == rom), key=lambda r: r["id"])
        other = [r for r in pr if r["script"] != rom]
        allow = len(roman) if share >= 1 else int(share / (1 - share) * len(other))
        if len(roman) > allow:
            roman = sorted(rng.sample(roman, allow), key=lambda r: r["id"])
        dropped[pair] = len([r for r in pr if r["script"] == rom]) - len(roman)
        out += other + roman
    return sorted(out, key=lambda r: r["id"]), dropped


# ------------------------------------------------------------------------------------------------------------------ judge
JUDGE = """You check training data for an Indian voice agent. Read the message and rate it 1-5:
5 = a real Indian agent / assistant could send exactly this; natural language mix and script; facts used sensibly.
4 = natural with a small oddity. 3 = understandable but stilted or template-like. 2 = unnatural, contradictory or a fact used in a
nonsensical way. 1 = broken, not the requested language mix, or not something an agent would say.
Answer JSON {"score": n}."""


def judge_one(url, row):
    from .label import body, post
    msgs = [{"role": "system", "content": JUDGE}, {"role": "user", "content": f"Language pair: {row['pair']}\nMessage: {row['text']}"}]
    try:
        raw = post(url, body(MODEL, msgs, 16, response_format={"type": "json_schema", "json_schema": {"name": "score", "strict": True,
                   "schema": {"type": "object", "properties": {"score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}, "required": ["score"]}}}))
        return int(json.loads(raw)["score"])
    except Exception:  # noqa: BLE001 - a failing item is recorded, the run goes on
        return None


# ------------------------------------------------------------------------------------------------------------------ io / main
def rd(p):
    if not os.path.exists(p): return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(r):
    return json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"


def run_pool(items, fn, out, workers, every=500):
    lock, t0, n = threading.Lock(), time.time(), [0]
    with open(out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(workers) as ex:
        for fut in cf.as_completed([ex.submit(fn, x) for x in items]):
            recs = fut.result()
            with lock:
                f.writelines(dump(r) for r in recs)
                n[0] += 1
                if n[0] % 100 == 0: f.flush()
                if n[0] % every == 0: print(f"{time.strftime('%H:%M:%S')} {n[0]}/{len(items)} {n[0] / (time.time() - t0) * 60:.0f}/min", flush=True)
    print(f"done {n[0]} in {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_write(a):
    from .label import body, post
    bs = rd(a.briefs) if a.briefs else briefs(a.n)
    if getattr(a, "shard", "0/1") != "0/1":                       # one GPU per shard: every i-th brief (ids stay unique across shards)
        i, n = map(int, a.shard.split("/")); bs = bs[i::n]
    done = {r["brief_id"] for r in rd(a.out)}
    todo = [b for b in bs if b["brief_id"] not in done]
    print(f"{len(done)} briefs done, {len(todo)} to write; systems sha1 {SYSTEM_SHA}; cells {allocate(a.n)}", flush=True)

    def one(b):
        seed = int(hashlib.md5(b["brief_id"].encode()).hexdigest()[:8], 16)
        try: text, err = post(a.url, body(MODEL, messages(b), 1200, temperature=b["temperature"], seed=seed)), None
        except Exception as e: text, err = "", repr(e)[:300]  # noqa: BLE001 - a failing item is recorded, the run goes on
        got = parse(text)
        keep = {x: b[x] for x in ("brief_id", "cell", "pair", "domain", "script", "phrasing", "temperature")}
        if b.get("lang_actual"): keep["lang_actual"] = b["lang_actual"]
        if b.get("topup"): keep["topup"] = b["topup"]
        recs = [dict(id=f"{b['brief_id']}:{k}", k=k, text=got[k], status="ok", slots=b["slots"][k - 1], **keep) for k in sorted(got)]
        return recs or [dict(id=f"{b['brief_id']}:0", status="error" if err else "unparsed", text=None, raw=(text or err or "")[:1000], **keep)]
    run_pool(todo, one, a.out, a.workers)


def cmd_rows(a):
    from .mine import eval_guard
    rows, drop = gate_rows(rd(a.raw), eval_guard(), a.max_skeleton, C.load_heldout())
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(dump(r) for r in rows)
    by = collections.Counter(p["cell"] for r in rows for p in r["plan"])
    print(json.dumps({"kept": len(rows), "drops": dict(sorted(drop.items())), "slots_per_cell": dict(sorted(by.items()))}, ensure_ascii=False, indent=1))


def cmd_judge(a):
    done = {r["id"] for r in rd(a.out)}
    todo = [r for r in rd(a.rows) if r["id"] not in done]
    print(f"{len(done)} judged, {len(todo)} to judge", flush=True)
    run_pool(todo, lambda r: [dict(r, judge=judge_one(a.url, r))], a.out, a.workers, every=2000)


def judged_ok(rows, current=None):
    """judge >= 4; with `current` (the latest rows file) only rows still passing the gates (a re-gate after a top-up round can drop
    an earlier row as a near-duplicate of a new one)"""
    ids = None if current is None else {r["id"] for r in rd(current)}
    return [r for r in rows if (r.get("judge") or 0) >= 4 and (ids is None or r["id"] in ids)]


def cmd_keep(a):
    rows = rd(a.judged)
    c = collections.Counter(r.get("judge") for r in rows)
    ok = judged_ok(rows, a.rows)
    keep, capped = cap_roman(ok, a.n)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(dump(r) for r in keep)
    mix = collections.Counter(f"{r['pair']}:{r['script']}" for r in keep)
    print(json.dumps({"judged": len(rows), "scores": {str(k): v for k, v in sorted(c.items(), key=str)}, "judged_ok": len(ok),
                          "roman_capped": capped, "kept": len(keep), "script_mix": dict(sorted(mix.items())),
                          "per_cell": dict(sorted(collections.Counter(r["cell"] for r in keep).items()))}))


def cmd_topup(a):
    """write the round's top-up briefs (deficits against the judged-ok rows) to --out"""
    kept = judged_ok(rd(a.judged), a.rows)
    prev = [b for i in range(1, a.round) for b in rd(os.path.join(os.path.dirname(a.out) or ".", f"topup_r{i}.jsonl"))]
    tb = topup_briefs(a.n, kept, a.round, prev)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(dump(b) for b in tb)
    print(json.dumps({"round": a.round, "judged_ok": len(kept), "briefs": len(tb),
                          "by_group": dict(collections.Counter(f"{b['pair']}:{b['script']}" for b in tb))}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write"); w.add_argument("--n", type=int, required=True); w.add_argument("--out", required=True)
    w.add_argument("--url", required=True); w.add_argument("--workers", type=int, default=64)
    for sp in (w,):
        sp.add_argument("--cells", default="", help="new | a,b,c: the endterm cells (cells.NEW_CELLS) instead of the v7 table")
    w.add_argument("--briefs", help="write these briefs (a topup file) instead of briefs(n)")
    w.add_argument("--shard", default="0/1", help="i/n: write only every n-th brief from i (several GPUs; skip topup rounds then)")
    t = sub.add_parser("topup"); t.add_argument("--n", type=int, required=True); t.add_argument("--judged", required=True)
    t.add_argument("--out", required=True); t.add_argument("--round", type=int, required=True)
    t.add_argument("--cells", default="")
    t.add_argument("--rows", help="the latest gen_rows.jsonl (judged rows no longer in it are ignored)")
    r = sub.add_parser("rows"); r.add_argument("--raw", required=True); r.add_argument("--out", required=True); r.add_argument("--max-skeleton", type=int, default=20)
    j = sub.add_parser("judge"); j.add_argument("--rows", required=True); j.add_argument("--out", required=True)
    j.add_argument("--url", required=True); j.add_argument("--workers", type=int, default=64)
    k = sub.add_parser("keep"); k.add_argument("--judged", required=True); k.add_argument("--out", required=True)
    k.add_argument("--n", type=int, required=True, help="the base N (target script mix)")
    k.add_argument("--cells", default="")
    k.add_argument("--rows", help="the latest gen_rows.jsonl (judged rows no longer in it are ignored)")
    d = sub.add_parser("dry"); d.add_argument("--n", type=int, default=6); d.add_argument("--total", type=int, default=8000)
    d.add_argument("--cells", default="")
    a = ap.parse_args(argv)
    select_cells(getattr(a, "cells", ""))
    if a.cmd == "dry":
        bs = briefs(a.total); rng = rng_for("final_v7_synth", "dry")
        for b in rng.sample(bs, a.n): print(b["brief_id"], "T", b["temperature"]); print(messages(b)[1]["content"]); print("-" * 80)
        return
    {"write": cmd_write, "rows": cmd_rows, "judge": cmd_judge, "keep": cmd_keep, "topup": cmd_topup}[a.cmd](a)


if __name__ == "__main__":
    main()
