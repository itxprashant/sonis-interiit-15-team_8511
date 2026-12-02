"""Learn the planner's and the text code's language knowledge from round 13 answers and round 12's duration answers, and write it as rule files.

    learned = cues.learn("te", lists, singles, models=models, words=words)      # votes -> rows (nothing is written)
    cues.write_rules("te", "Telugu", learned, models, rules_root)                # rules/te/{planner,words,text,tables,codes}.star
    cues.write_data("te", learned, data_root)                                   # frontend/data/lang/te/*.tsv

``lists``: ``cue_answers.load_lists`` (KB / KL / W items). ``singles``: ``answers.load`` (LN, L, CK items and round 12's CD items: one reading per model).
The thresholds are the plan's (docs/plans/rules_decoupling.md section 5.2): a cue word needs at least 2 models and no digit, native
forms 80 percent in the language's script; a single-valued decision (a letter name, a title, a unit word) needs 2 votes and twice
the runner-up; function words need 2 models and 20 occurrences in real text where there is text, else 3 models; a short form needs
3 models. A cue word that is also a row of another language's cue lexicon (a different family), a common English word, a function
word of any language or one of this language's own function words is a collision: it is listed in the report and not written.

``learned`` is::

    {"lexicons": {name: {"file": "planner" | "words" | "text", "rows": [Row], "stems": [Row], "kind": "list" | "dict"}},
     "terms": {"minute_word": ...}, "language": {"duration_style": .., "letter_names": {..}, "symbols": {..}, "reads_codes": .., ...},
     "tables": {"part_word": {..}, "day_parts": {..}, "marks": {..}, "joins": {..}},
     "data_rows": {"short_forms": [..], "function_words": [..], "name_titles": [..], "measure_units": [..], "currencies": [..]},
     "report": {"empty": [..], "collisions": [(lexicon, row, why, votes)], "invalid": [(family, form, why, votes)], "lowvotes": n,
                "redundant": n, "votes": {..}, "decisions": {..}}}

Every learned row carries ``models``, ``votes``, ``seeds`` and the round; the writers put them in a comment on the row's own line.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from eval.experiments.questionnaire.langgen import seeds as SD
from eval.experiments.questionnaire.langgen.answers import DIGIT
from eval.experiments.questionnaire.langgen.ask import FORMS12D
from eval.experiments.questionnaire.langgen.cue_answers import list_forms, seed_forms
from eval.experiments.questionnaire.langgen.spec import LANGS

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "frontend" / "data"
MIN_MODELS = 2           # models that must give a cue word
MIN_ABBR = 3             # models that must give a short chat spelling
SHARE = 0.8              # the share of a native form's letters that must be in the language's script
RATIO = 2.0              # a single-valued decision: votes of the winner / votes of the runner-up
TIME_SHARE = 0.6         # duration style is "time" when this share of the readings use the clock word and no hours-unit word
STEM_FAMILIES = ("hour", "minute")           # families whose forms carry case endings: a common prefix is declared as a stem
STEM_LEXICONS = ("ending_at_cs", "ending_within_cs")      # lexicons of glued endings: read as stems (a prefix match)
GLUED_FROM = ("ending_at", "ending_within", "range_glued")       # families whose Latin endings are the tokenizer's ``glued_ending``
ROUND = "r13"


@dataclass
class Row:
    surface: str
    value: object = None                    # None: a list lexicon row; a dict: its value
    models: tuple = ()
    seeds: tuple = ()
    why: str = ""

    @property
    def votes(self) -> int:
        return len(self.models)

    @property
    def note(self) -> str:
        w = f"{self.votes} votes ({', '.join(self.models)})" if self.models else ""
        s = f"; seed: {', '.join(self.seeds[:3])}" if self.seeds else ""
        return f"{ROUND}: {w}{s}{'; ' + self.why if self.why else ''}".strip()


# ------------------------------------------------------------------------------------------------------------ the base book
class Base:
    """What the hand-written languages already declare, for the collision check: every row of the cue lexicons of the other
    languages, the function words of every language, the common English words."""
    NAMES = re.compile(r"^(cue_|duration_|after_unit_stop|range_closed_by$)")

    def __init__(self, exclude=()):
        from frontend.renderer import book as B
        data = B.build()
        self.rows = collections.defaultdict(set)              # lower-case surface -> {(lexicon, language)}
        for name, lx in data["lexicons"].items():
            if not self.NAMES.match(name):
                continue
            by = lx.get("by_lang") or {}
            for surface in lx["rows"]:
                langs = set(by.get(surface) or ["*"]) - set(exclude)
                for lang in langs:
                    self.rows[surface.lower()].add((name, lang))
        from frontend.planner import cues as C
        self.function = set(C.function_table()) | set(C.never_name())
        self.en_words = {l.strip() for l in (DATA / "en_words.txt").read_text(encoding="utf-8").splitlines() if not l.startswith("#")}
        self.colliders = {l.split("\t")[0] for l in (DATA / "roman_colliders.tsv").read_text(encoding="utf-8").splitlines()[1:] if l.strip()}
        self.titles = {l.split("\t")[0].lower() for l in (DATA / "name_titles.tsv").read_text(encoding="utf-8").splitlines()
                       if l.strip() and not l.startswith("#")}
        self.units = {l.split("\t")[0] for l in (DATA / "measure_units.tsv").read_text(encoding="utf-8").splitlines()
                      if l.strip() and not l.startswith("#")}
        self.currencies = {l.split("\t")[0] for l in (DATA / "currencies.tsv").read_text(encoding="utf-8").splitlines()
                           if l.strip() and not l.startswith("#")}

    def check(self, lexicon: str, surface: str, latin: bool, own_function=frozenset()):
        """None when the row may be written; ``"redundant"`` when the base already has it for this lexicon; else the reason it collides"""
        low = surface.lower()
        hits = self.rows.get(low, set())
        if any(n == lexicon for n, _ in hits):
            return "redundant"
        if hits:
            n, lang = min(hits)
            return f"row of {n} ({lang})"
        if latin and (low in self.function or low in self.en_words or low in self.colliders):
            return "a common English word or a function word"
        if low in own_function and lexicon != "cue_function_extra":
            return "one of the language's own function words"
        return None


@cache
def base_for(exclude: tuple = ()) -> Base:
    return Base(exclude)


# ------------------------------------------------------------------------------------------------------------ small helpers
def lcp(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def ok_script(lg, form: str, phrase: bool) -> bool:
    return bool(form) and not DIGIT.search(form) and lg.share(form) >= SHARE and (phrase or " " not in form)


def ok_latin(form: str, phrase: bool) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z.'/\-]*" + (r"(?: [A-Za-z][A-Za-z.'/\-]*)*" if phrase else ""), form)) and len(form) >= 2


def decide(votes, lg, min_votes=MIN_MODELS, ratio=RATIO):
    """one reading per model (its main reading): -> (reading, votes, runner-up votes, models) or None below 2 votes and twice the runner-up"""
    ok = [v for v in votes if v.ok(lg)]
    c = collections.Counter(v.main for v in ok)
    if not c:
        return None
    ranked = c.most_common()
    top, n = ranked[0]
    run = ranked[1][1] if len(ranked) > 1 else 0
    if n < min_votes or n < ratio * run:
        return None
    return top, n, run, tuple(sorted(v.model for v in ok if v.main == top))


# ------------------------------------------------------------------------------------------------------------ KB families
def collect(fam, lists, lg):
    """{(form, "script" | "latin"): {"models": set, "seeds": [..]}} over every batch of a family, one entry per form"""
    sup = {}
    items = [(f"KB.{fam.key}.{k}", seeds) for k, seeds in enumerate(fam.batches())]
    if fam.key == "duration":
        items.append(("KB.duration_sent.0", list(SD.DURATION_SENTENCES)))
    for item, seeds in items:
        for v in lists.get(item, []):
            for seed in seeds:
                for which, tag in ((0, "script"), (1, "latin")):
                    for f in seed_forms(v, seed, which):
                        e = sup.setdefault((f, tag), {"models": set(), "seeds": []})
                        e["models"].add(v.model)
                        if seed not in e["seeds"]:
                            e["seeds"].append(seed)
    return sup


def _clean_form(fam, form, tag, lg):
    """-> (the form as a row: an ending without its hyphen, a Latin form lower-case; or None, why it is not one)"""
    f = form
    if fam.kind == "ending":
        f = f.lstrip("-").strip()
    if not f:
        return None, "empty"
    if tag == "script":
        if DIGIT.search(f):
            return None, "digit"
        if " " in f and fam.kind != "phrase":
            return None, "two words"
        return (f, None) if ok_script(lg, f, fam.kind == "phrase") else (None, "not in the script")
    return (f.lower(), None) if ok_latin(f, fam.kind == "phrase") else (None, "not Latin letters")


def stems_of(forms: dict, lg, models_of):
    """forms with case endings cut to a stem: native single-word forms that share a start of at least 3 letters, when at least two
    forms and two models stand behind the start (``forms``: {form: models}). -> {stem: models}"""
    words = sorted(f for f in forms if " " not in f and not f.isascii())
    out = {}
    for i, a in enumerate(words):
        cluster = [a]
        for b in words[i + 1:]:
            if lcp(a, b) >= 3:
                cluster.append(b)
        if len(cluster) < 2:
            continue
        p = cluster[0]
        for f in cluster:
            p = p[:lcp(p, f)]
        ms = set().union(*(forms[f] for f in cluster))
        if len(p) >= 3 and len(ms) >= MIN_MODELS and p not in out:
            out[p] = ms
    return out


def learn_families(code, lg, lists, base, own_function, report):
    lex = collections.OrderedDict()
    glued = {}
    for fam in SD.FAMILIES:
        sup = collect(fam, lists, lg)
        rows = {}
        for (form, tag), e in sup.items():
            if len(e["models"]) < MIN_MODELS:
                report["lowvotes"] += 1
                continue
            f, why = _clean_form(fam, form, tag, lg)
            if f is None:
                report["invalid"].append((fam.key, form, why, len(e["models"])))
                continue
            r = rows.setdefault(f, Row(f, None, (), ()))
            r.models = tuple(sorted(set(r.models) | e["models"]))
            r.seeds = tuple(dict.fromkeys(r.seeds + tuple(e["seeds"])))
            if tag == "latin" and fam.key in GLUED_FROM:
                glued[f] = r
        stems = {}
        if fam.key in STEM_FAMILIES:
            by_form = {f: set(r.models) for f, r in rows.items() if not f.isascii()}
            for st, ms in stems_of(by_form, lg, None).items():
                stems[st] = Row(st, {}, tuple(sorted(ms)), (), "stem of the forms with endings")
        report["votes"][fam.key] = len(sup)
        for name, file, value in fam.lexicons:
            out_rows, out_stems = [], []
            for surface in sorted(rows):
                r = rows[surface]
                why = base.check(name, surface, surface.isascii(), own_function)
                if why == "redundant":
                    report["redundant"] += 1
                    continue
                if why:
                    report["collisions"].append((name, surface, why, r.votes))
                    continue
                v = value
                if fam.value_by_seed:
                    seed = next((s for s in r.seeds if s in SD.VALUE_BY_SEED[fam.key]), None)
                    v = dict(SD.VALUE_BY_SEED[fam.key][seed]) if seed else None
                    if v is None:
                        continue
                elif isinstance(value, dict) and value.get("lang") == "<code>":
                    v = {"lang": code} if " " in surface else {}
                out_rows.append(Row(surface, v, r.models, r.seeds, r.why))
            for st, r in sorted(stems.items() if name in ("duration_hour", "duration_minute") else ()):
                if base.check(name, st, False, own_function) is None:
                    out_stems.append(r)
            if name in STEM_LEXICONS:                              # glued endings are stems of the tail that follows the hyphen
                out_stems, out_rows = out_rows, []
                for r in out_stems:
                    r.value = {}
            e = lex.setdefault(name, {"file": file, "rows": [], "stems": [], "kind": "dict" if any(r.value is not None for r in out_rows + out_stems) or value is not None else "list"})
            e["rows"] += out_rows
            e["stems"] += out_stems
            if not (out_rows or out_stems):
                report["empty"].append(f"{name} (family {fam.key})")
    return lex, glued


# ------------------------------------------------------------------------------------------------------------ function words
def learn_function(code, lg, lists, corpus, report):
    """-> ({word: (category, models)}, {continuer: models}); at least 2 models and 20 real occurrences where there is text, else 3 models"""
    need = 2 if corpus else 3
    words, cont = {}, collections.defaultdict(set)
    seen = collections.defaultdict(set)
    kind = {}
    for cat, _ in SD.FUNCTION_LISTS:
        for v in lists.get(f"KL.{cat}", []):
            for w in list_forms(v, "words"):
                w = w.lower()
                if ok_script(lg, w, False):
                    seen[w].add(v.model)
                    kind.setdefault(w, cat)
            for w in list_forms(v, "continuers"):
                if ok_script(lg, w.lower(), False):
                    cont[w.lower()].add(v.model)
    for w, ms in seen.items():
        if len(ms) >= need and (not corpus or corpus.get(w, 0) >= 20):
            words[w] = (kind[w], tuple(sorted(ms)))
    conts = {w: tuple(sorted(ms)) for w, ms in cont.items() if len(ms) >= MIN_MODELS and w in words}
    report["votes"]["function_words"] = len(seen)
    report["decisions"]["function_words"] = f"{len(words)} words ({need}+ models{', 20+ occurrences' if corpus else ''}), {len(conts)} continuers"
    return words, conts


# ------------------------------------------------------------------------------------------------------------ single readings
def learn_letters(lg, singles, report):
    names, notes = {}, {}
    for ch in SD.LETTERS:
        d = decide(singles.get(f"LN.{ch}", []), lg)
        if d:
            names[ch], notes[ch] = d[0], d
    report["decisions"]["letter_names"] = f"{len(names)}/26 letters"
    return names, notes


def learn_symbols(lg, singles, report):
    out, notes = {}, {}
    for k, sym, _ in SD.SYMBOLS:
        d = decide(singles.get(f"sym.{k}", []), lg)
        if d:
            out[sym], notes[sym] = d[0], d
    report["decisions"]["symbols"] = f"{len(out)}/{len(SD.SYMBOLS)}"
    return out, notes


def learn_titles(lg, singles, base, report):
    rows = []
    for k, short, _ in SD.TITLES:
        sp, sh = decide(singles.get(f"title.{k}", []), lg), decide(singles.get(f"title.{k}.short", []), lg)
        if not (sp and sh):
            continue
        key = sh[0].strip(".").lower()
        if key in base.titles:
            report["collisions"].append(("name_titles", sh[0], "a title key of another language", sh[1]))
            continue
        rows.append({"short": sh[0].strip("."), "spoken": sp[0], "mode": "title", "dot_cue": "1", "models": sorted(set(sp[3]) & set(sh[3])) or list(sp[3]),
                         "votes": min(sp[1], sh[1]), "seed": short})
    report["decisions"]["titles"] = f"{len(rows)}/{len(SD.TITLES)}"
    return rows


def learn_units(code, lg, singles, base, report):
    units, cur = [], []
    for key, _ in SD.UNITS11:
        s = decide(singles.get(f"unit13.{key}", []), lg)
        if not s:
            continue
        if key not in base.units:
            report["collisions"].append(("measure_units", key, "no such key in measure_units.tsv", s[1]))
            continue
        p = decide(singles.get(f"unit13.{key}.pl", []), lg)
        units.append({"key": key, "singular": s[0], "plural": (p[0] if p else s[0]), "models": list(s[3]), "votes": s[1], "seed": key})
    for c, _ in SD.CURRENCIES11:
        d = decide(singles.get(f"cur13.{c}", []), lg)
        if d and c in base.currencies:
            cur.append({"code": c, "major": d[0], "models": list(d[3]), "votes": d[1], "seed": c})
    report["decisions"]["units"] = f"{len(units)}/{len(SD.UNITS11)} units, {len(cur)}/{len(SD.CURRENCIES11)} currencies"
    return units, cur


def learn_abbreviations(code, lg, lists, base, own_function, report):
    """short chat spellings given by at least 3 models for a meaning: ``always`` when the spelling is no word of en / hi / ta, else ``cue_or_num``"""
    rows = []
    for k in range(0, len(SD.ABBREVIATIONS), 10):
        item = f"W.abbr.{k // 10}"
        for seed in SD.ABBREVIATIONS[k:k + 10]:
            full = collections.Counter()
            latin = collections.defaultdict(set)
            for v in lists.get(item, []):
                for f in seed_forms(v, seed, 0):
                    if ok_script(lg, f, False):
                        full[f] += 1
                for f in seed_forms(v, seed, 1):
                    if ok_latin(f, False) and f.lower() != seed:
                        latin[f.lower()].add(v.model)
            if not full:
                continue
            top, n = full.most_common(1)[0]
            if n < MIN_MODELS:
                continue
            for sp, ms in sorted(latin.items()):
                if len(ms) < MIN_ABBR or len(sp) > 6:
                    continue
                coll = base.check("short_forms", sp, True, own_function)
                rows.append({"short": sp, "lang": code, "expansion": top, "when": "always" if coll is None else "cue_or_num", "kind": "chat",
                                 "models": sorted(ms), "votes": len(ms), "seed": seed})
    report["decisions"]["abbreviations"] = f"{len(rows)} rows ({sum(r['when'] == 'always' for r in rows)} always)"
    return rows


def learn_codes(lg, singles, digit_words, report):
    """``reads_codes``: the digit words are used in at least half of the readings of the four code forms; USSD native (>= 3 models) or English"""
    digit_words = set(digit_words)
    n = tot = 0
    ussd = 0
    for i, (_, _, _, tag) in enumerate(SD.CODE_FORMS):
        for v in singles.get(f"CK{i:03d}", []):
            if not v.main:
                continue
            toks = (v.main or "").split()
            native = any(t in digit_words for t in toks)
            if tag == "ussd":
                ussd += native
            else:
                tot += 1
                n += native
    reads = bool(tot) and n * 2 >= tot and n >= MIN_MODELS
    report["decisions"]["codes"] = f"reads_codes {reads} ({n}/{tot} readings with the language's digit words); USSD native {ussd >= 3} ({ussd} models)"
    return reads, ussd >= 3


def learn_duration_style(code, lg, singles, clock_words, hour_units, report):
    """``time`` when at least 60 percent of the readings of round 12's duration forms (``ask.FORMS12D``, items CD000.., durations
    written like a clock: 3:45 hrs) use the language's clock word and no separate hours-unit word, else ``measure``; ties go to
    ``measure``. Round 12 is asked by ``ask.questions12``; this learner only reads its answers (no question of its own)"""
    clock = [c for c in clock_words if c]
    units = {u for u in hour_units if u and " " not in u}
    n = tot = 0
    for i in range(len(FORMS12D)):
        for v in singles.get(f"CD{i:03d}", []):
            if not v.ok(lg):
                continue
            toks = v.main.split()
            has_clock = any(t.startswith(c) for t in toks for c in clock)
            has_unit = any(t in units and not any(t.startswith(c) for c in clock) for t in toks)
            tot += 1
            n += has_clock and not has_unit
    style = "time" if tot and n / tot >= TIME_SHARE and n * 2 > tot else "measure"
    report["decisions"]["duration_style"] = f"{style} ({n}/{tot} readings with the clock word and no hours-unit word)"
    return style, (n, tot)


# ------------------------------------------------------------------------------------------------------------ learn
def learn(code, lists, singles, models=(), words=None, fn_data=None, digit_words=(), corpus=None, base=None):
    """-> ``learned`` (see the module doc). ``words``: the words of rounds 1-10 (``S.words``; the clock word); ``fn_data``: the
    generated functions' data (``emit.functions_data``; the tables); ``digit_words``: the language's digit words (its number core)."""
    lg = LANGS[code]
    words = words or {}
    base = base or base_for((code,))
    report = {"empty": [], "collisions": [], "invalid": [], "lowvotes": 0, "redundant": 0, "votes": {}, "decisions": {}}
    fwords, conts = learn_function(code, lg, lists, corpus, report)
    own = set(fwords)
    lex, glued = learn_families(code, lg, lists, base, own, report)
    out = {"lexicons": lex, "terms": {}, "language": {}, "tables": {}, "data_rows": {}, "report": report, "models": list(models)}

    def put(name, file, rows, kind="list"):
        e = out["lexicons"].setdefault(name, {"file": file, "rows": [], "stems": [], "kind": kind})
        e["rows"] += rows
        return e
    for name in ("range_closed_by",):                      # declared even when empty: the generated range reader asks it
        put(name, "words", [])
    if fwords:
        put("cue_function_extra", "planner", [Row(w, None, ms, (cat,)) for w, (cat, ms) in sorted(fwords.items())])
    if conts:
        put("sentence_continuer", "text", [Row(w, None, ms) for w, ms in sorted(conts.items())])
    if glued:
        put("glued_ending", "text", [Row(f, None, r.models, r.seeds) for f, r in sorted(glued.items())])
    # terms and language keys
    mins = decide(singles_minute(lists, lg), lg)
    if mins:
        out["terms"]["minute_word"] = Row(mins[0], None, mins[3], ("minutes",))
    hour_rows = [r.surface for r in lex.get("duration_hour", {}).get("rows", [])]
    clock_words = [words.get("sheet.clock_word")] + [r.surface for r in lex.get("cue_clock_word", {}).get("rows", []) if not r.surface.isascii()]
    style, ratio = learn_duration_style(code, lg, singles, clock_words, hour_rows, report)
    out["language"]["duration_style"] = style
    out["language"]["_duration_ratio"] = ratio
    names, notes = learn_letters(lg, singles, report)
    if names:
        out["language"]["letter_names"] = names
        out["language"]["_letter_notes"] = notes
    syms, snotes = learn_symbols(lg, singles, report)
    if syms:
        out["language"]["symbols"] = syms
        out["language"]["_symbol_notes"] = snotes
    reads, ussd = learn_codes(lg, singles, digit_words, report)
    out["language"]["reads_codes"] = reads
    out["language"]["ussd_native"] = ussd
    out["language"]["translit"] = False                  # needs a transliterator model for the language: not learned from answers
    out["language"]["sentence_marks"] = "."              # the full stop of the script: not learned from answers
    # tables from the generated functions' data (WP7): part words, hour -> part of the day, marks, joins
    if fn_data:
        w, parts = fn_data["WORDS"], fn_data["PARTS"]
        pw = {k: w[key] for k, key in (("morning", "sheet.morning"), ("afternoon", "part.afternoon"), ("evening", "sheet.evening"),
                                       ("night", "part.night")) if w.get(key)}
        if pw.get("afternoon"):
            pw.setdefault("noon", pw["afternoon"])
        out["tables"]["part_word"] = pw
        out["tables"]["day_parts"] = {str(h): p for h, p in sorted(parts.items())}
        out["tables"]["marks"] = {k: list(v) for k, v in sorted(fn_data["MARKS"].items())}
        if fn_data.get("JOINS"):
            out["tables"]["joins"] = dict(sorted(fn_data["JOINS"].items()))
    # data rows
    out["data_rows"]["short_forms"] = learn_abbreviations(code, lg, lists, base, own, report)
    out["data_rows"]["function_words"] = [{"word": w, "kind": cat, "gloss": "", "models": list(ms), "votes": len(ms), "seed": cat} for w, (cat, ms) in sorted(fwords.items())]
    out["data_rows"]["name_titles"] = learn_titles(lg, singles, base, report)
    out["data_rows"]["measure_units"], out["data_rows"]["currencies"] = learn_units(code, lg, singles, base, report)
    return out


def singles_minute(lists, lg):
    """one vote per model for the word for minutes: the first script form of its answer to the seed "minutes" (a Vote-like record)"""
    from eval.experiments.questionnaire.langgen.answers import Vote
    out = []
    fam = next(f for f in SD.FAMILIES if f.key == "minute")
    for k, _seeds in enumerate(fam.batches()):
        for v in lists.get(f"KB.minute.{k}", []):
            forms = [f for f in v.items.get("minutes", ((), ()))[0] if ok_script(lg, f, False)]
            out.append(Vote(v.model, forms[0] if forms else None))
    return out


# ------------------------------------------------------------------------------------------------------------ writers
def star(x) -> str:
    return repr(x)


def _head(code, name, what, models):
    return (f"# {name}: {what}, GENERATED by eval/experiments/questionnaire/langgen/cues.py from questionnaire round 13 answers and round 12's duration answers\n"
            f"# ({', '.join(models)}). Not native-reviewed. Every row's comment gives the models that said it and the English seed word.\n")


def _lexicon(name, e) -> str:
    rows, stems = e["rows"], e["stems"]
    lines = []
    dict_kind = e["kind"] == "dict" or any(r.value is not None for r in rows)
    if rows or not stems:
        if not rows:
            lines.append(f'lexicon("{name}", [])   # {ROUND}: no row reached 2 votes (a declared gap)')
        else:
            open_, close = ("{", "}") if dict_kind else ("[", "]")
            lines.append(f'lexicon("{name}", {open_}')
            for r in rows:
                body = f"{star(r.surface)}: {star(r.value if r.value is not None else {})}" if dict_kind else star(r.surface)
                lines.append(f"    {body},   # {r.note}")
            lines.append(f"{close})")
    if stems:
        lines.append(f'lexicon_stems("{name}", {{')
        for r in stems:
            lines.append(f"    {star(r.surface)}: {star(r.value or {})},   # {r.note}")
        lines.append("})")
    return "\n".join(lines)


def planner_star(code, name, learned, models) -> str:
    out = [_head(code, name, "planner cue lexicons", models)]
    for lname, e in learned["lexicons"].items():
        if e["file"] == "planner":
            out.append(_lexicon(lname, e))
    lang = learned["language"]
    kw = []
    if "minute_word" in learned["terms"]:
        r = learned["terms"]["minute_word"]
        out.append(f"# D13 `min` meaning minutes, said in {name}: {r.note}")
        kw.append(f"terms = {{\"minute_word\": {star(r.surface)}}}")
    n, tot = lang["_duration_ratio"]
    out.append(f"# D7: duration_style {lang['duration_style']!r}: {n} of {tot} readings of round 12's duration forms use the clock word and no hours-unit word (CD items, round 12)")
    kw.append(f'duration_style = "{lang["duration_style"]}"')
    out.append("language(" + ", ".join(kw) + ")")
    return "\n".join(out) + "\n"


def words_star(code, name, learned, models) -> str:
    out = [_head(code, name, "lexicons of the shared grammar and the planner that hi and ta fill and te / kn lacked", models)]
    for lname, e in learned["lexicons"].items():
        if e["file"] == "words":
            out.append(_lexicon(lname, e))
    return "\n".join(out) + "\n"


def text_star(code, name, learned, models) -> str:
    out = [_head(code, name, "sentence and text knowledge", models)]
    for lname, e in learned["lexicons"].items():
        if e["file"] == "text":
            out.append(_lexicon(lname, e))
    lang, kw = learned["language"], []
    out.append("# a romanised word of this language is converted to its script by a transliterator: needs a model for the language, not learned")
    kw.append(f"translit = {lang['translit']}")
    out.append("# the marks that end a sentence: the script's full stop, not learned from answers")
    kw.append(f"sentence_marks = {star(lang['sentence_marks'])}")
    if lang.get("letter_names"):
        out.append("# how a code's letters are named when it is read aloud (round 13, LN): " + ", ".join(
            f"{k} {v[1]} votes" for k, v in sorted(lang["_letter_notes"].items())))
        kw.append(f"letter_names = {star(lang['letter_names'])}")
    if lang.get("symbols"):
        out.append("# the word for a symbol standing alone between words (round 13, L): " + ", ".join(
            f"{k} {len(v[3])} votes" for k, v in sorted(lang["_symbol_notes"].items())))
        kw.append(f"symbols = {star(lang['symbols'])}")
    if lang.get("reads_codes"):
        out.append("# codes and phone numbers are said with the language's digit words (round 13, code forms)")
        kw.append("reads_codes = True")
    out.append("language(\n    " + ",\n    ".join(kw) + ",\n)")
    return "\n".join(out) + "\n"


def tables_star(code, name, learned, models) -> str:
    out = [_head(code, name, "helper tables of the generated readers", models)]
    notes = {"part_word": "the word for a part of the day written next to a clock time (rounds 1 and 3)",
             "day_parts": "24-hour hour -> the part of the day the answers said with it (round 3)",
             "marks": "mark -> [words before, words after] a value (round 10)",
             "joins": "a number word plus a glued ending -> the joined form the language's text writes (round 9)"}
    for tname, value in learned["tables"].items():
        out.append(f"# {notes.get(tname, tname)}")
        out.append(f"table({tname!r}, {star(value)})")
    return "\n".join(out) + "\n"


def codes_star(code, name, learned, models) -> str:
    ussd = '' if learned["language"].get("ussd_native") else (
        "    case(when = \"keys\", value = 'read_in(\"en\", v)'),   # USSD (*121#): its keys in English unless 3 models answered natively\n")
    return (_head(code, name, "the code reader", models)
            + "# Codes and phone numbers: the digit words come from numerals(...), the word for + from terms, the letter names from\n"
              "# language(letter_names = ...); one shared reader (say_named_code in frontend/renderer/codes.py). A code it cannot name\n"
              "# (a letter without a name, a code with a symbol) is read in English.\n"
              "reader(\"code\", cases = [\n"
              "    case(when = 'attr == \"model\"', value = 'read_in(\"en\", v)'),   # ID.model (iPhone 15, Dolo 650): the name in English\n"
            + ussd
            + "    case(when = \"say_named_code(s, groups, lang())\", value = \"say_named_code(s, groups, lang())\"),\n"
              "    case(value = 'read_in(\"en\", v)'),\n"
              "])\n")


def write_rules(code, name, learned, models, rules_root) -> list:
    """write ``<rules_root>/<code>/{planner,words,text,tables,codes}.star``; -> the paths"""
    d = Path(rules_root) / code
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for fname, fn in (("planner", planner_star), ("words", words_star), ("text", text_star), ("tables", tables_star), ("codes", codes_star)):
        if fname == "tables" and not learned["tables"]:
            continue
        p = d / f"{fname}.star"
        p.write_text(fn(code, name, learned, models), encoding="utf-8")
        out.append(p)
    return out


def _tsv(header, rows, comment, fields) -> str:
    lines = [f"# {comment}", "\t".join(header)]
    for r in rows:
        lines.append(f"# {ROUND}: {r['votes']} votes ({', '.join(r['models'])}); seed: {r['seed']}")
        lines.append("\t".join(str(r[f]) for f in fields))
    return "\n".join(lines) + "\n"


def write_data(code, learned, data_root) -> list:
    """write the overlay tables ``<data_root>/<code>/*.tsv`` (frontend/data/lang/<code>/): a table with no learned row is not written"""
    d = Path(data_root) / code
    rows = learned["data_rows"]
    specs = {
        "short_forms": (("short", "lang", "expansion", "when", "kind"), ("short", "lang", "expansion", "when", "kind"),
                        "chat short forms of the language (questionnaire round 13, W)"),
        "function_words": (("word", "kind", "gloss", "source"), ("word", "kind", "gloss", "source"),
                           "function words that are never a name (questionnaire round 13, KL)"),
        "name_titles": (("short", "lang", "spoken", "mode", "dot_cue"), ("short", "lang", "spoken", "mode", "dot_cue"),
                        "spoken titles before a name (questionnaire round 13, L)"),
        "measure_units": (("key", "surfaces", f"{code}_singular", f"{code}_plural"), ("key", "surfaces", "singular", "plural"),
                          "unit words (questionnaire round 13, L)"),
        "currencies": (("code", f"{code}_major", f"{code}_minor"), ("code", "major", "minor"), "currency words (questionnaire round 13, L)"),
    }
    out = []
    for name, (header, fields, comment) in specs.items():
        rs = [dict(r) for r in rows.get(name, [])]
        if not rs:
            continue
        for r in rs:
            r.setdefault("lang", code)
            r.setdefault("source", f"questionnaire {ROUND} ({', '.join(r['models'])})")
            r.setdefault("surfaces", "")
            r.setdefault("minor", "")
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.tsv"
        p.write_text(_tsv(header, rs, comment, fields), encoding="utf-8")
        out.append(p)
    return out


def summary(learned) -> dict:
    """a count per lexicon / key / table, for ``cue_check``"""
    return {"lexicons": {n: len(e["rows"]) + len(e["stems"]) for n, e in learned["lexicons"].items()},
                "language": sorted(k for k in learned["language"] if not k.startswith("_")),
                "tables": {k: len(v) for k, v in learned["tables"].items()},
                "data": {k: len(v) for k, v in learned["data_rows"].items()}}
