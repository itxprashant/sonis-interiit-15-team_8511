"""PLAIN words: what the renderer does with words that are not facts (rules/common/PLAIN.star declares the order).

- A word is said as written: a Latin-written Hindi / Tamil word through the transliterator (``word_native``), a shouted
  English word in small letters (acronyms stay), a hashtag or handle as words (#Dhoni -> hashtag Dhoni), a symbol standing
  alone between words as its word (the language's ``symbols``).
- A short form the tagger left plain is expanded only from the short-form rows marked ``on = plain`` (RIME_PLAIN_SHORT,
  default on): spellings that are no word of their own (govt, a/c). A row marked ``tag`` (tab, ref, cod) and a short form
  with several meanings (Dr, St, min, CC) or a weekday (Sun) is read only when the tagger tagged it: a plain word is the
  tagger's call that it is a word ("Sun liya" is sun, "tab tak" is tab). A dotted title before a capitalised word
  (Dr. Mehta) is a title.
- A word with digits or a fact symbol is a fact the tagger missed: the classes of ``untagged(...)`` try it in order, with
  up to ``words`` following plain words; the first whole parse wins and its class reads it.
"""
from __future__ import annotations

import re

from frontend import settings
from frontend.common import short_forms
from frontend.common.reading import tables
from frontend.common.reading.tokens import split_punct
from frontend.common.reading.verbalisers import english as EN
from frontend.common.scripts import ANY as _ANY_NATIVE

_EMAIL = re.compile(r"^[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_SOCIAL = re.compile(r"^([^\w#@]*)([#@])([^\W_][\w]*(?:\.[\w]+)*?)([^\w]*)$")
_FACT = re.compile(r"[\d₹%@½¼¾⅓⅔$€£]")


def is_shouting(raw: str) -> bool:
    latin = [c for c in raw if c.isascii() and c.isalpha()]
    return len(latin) > 10 and sum(c.isupper() for c in latin) / len(latin) > 0.8


def unshout(core: str) -> str:
    keep_caps, _ = tables.acronyms()
    return core.lower() if core.lower() not in keep_caps and not re.search(r"\d", core) else core


def camel_words(s: str) -> str:
    s = s.replace("_", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", s)
    s = re.sub(r"\d+", lambda m: EN.cardinal(int(m.group(0))) if len(m.group(0)) <= 4 and m.group(0)[0] != "0"
               else EN.digits(m.group(0)), s)
    return re.sub(r"\s+", " ", s).strip()


def _en_term(name: str) -> str:
    """An English word of rules/en/text.star (``language(terms = ...)``)."""
    from frontend.renderer.engine import engine
    return engine().term("en", name)


def social(text: str):
    """#Dhoni -> hashtag Dhoni, @sachin_rt -> at sachin rt; None for anything else (#5 is left to the sweep)."""
    if _EMAIL.match(text.strip(".,;:!?()")):
        return None
    m = _SOCIAL.match(text)
    if not m or (m.group(2) == "#" and m.group(3).isdigit()):
        return None
    return f"{_en_term('hashtag' if m.group(2) == '#' else 'at')} {camel_words(m.group(3))}{m.group(4)}"


def short_form(words, k, lang, plain=True):
    """-> the expansion or None. ``plain`` (a word the tagger left plain): only the ``on = plain`` rows of short_forms.tsv
    (govt, a/c; "tab tak" stays tab); ``plain=False`` (the SHORT / TITLE resolver: the tagger called it a short form): every row."""
    return short_forms.expand(list(words), k, lang, plain=plain)


def _plain_short_on() -> bool:
    return settings.current().plain_short


def read_plain(R, spans, k):
    """-> (items, number of spans used) for the plain span ``spans[k]``."""
    s = spans[k]
    word = R.words[s.i]
    lead, core, p = split_punct(word)
    lang = s.lang if s.lang in R.E.languages else R.plang
    from frontend.renderer.render import script_lang
    lang = script_lang(core) or lang
    if lang not in R.E.languages:                                 # a script no rule-book language has (a Kannada word in a hi reply): the pair's language
        lang = R.plang

    if core and _FACT.search(core) and not social(word):          # a fact the tagger missed
        got = _untagged(R, spans, k)
        if got is not None:
            return got

    said = social(word)
    if said is not None:
        return [("en", said, False)], 1
    symbols = R.E.languages[lang].get("symbols") or {}
    sym = word.strip() if word.strip() in symbols else core if (core in symbols and not lead) else None
    if sym is not None and not sym.isalpha():                     # a lone / + ~ & between words (a lone x is a letter)
        return [(lang, symbols[sym] + ("" if sym == word.strip() else p), False)], 1
    if word in ("x", "X", "×") and 0 < s.i < len(R.words) - 1 and re.search(r"\d", R.words[s.i - 1]) \
            and re.search(r"[\d₹$]", R.words[s.i + 1]):
        return [("en", _en_term("times"), False)], 1
    if word.rstrip(".") and word in tables.dotted_titles() and s.i + 1 < len(R.words) \
            and re.match(r"[A-Z]|" + _ANY_NATIVE, R.words[s.i + 1]):              # Dr. Mehta: a title even when tagged plain
        parses = R.E.grammar.parse("TITLE", core + ".")
        if parses:
            return [(lang if lang != "en" else "en", R.E.read(parses[0].value, "en"), False)], 1
    if _plain_short_on():
        # only the tagger's language: a romanised Hindi / Tamil word is never given an English short form of the same spelling
        # ("tab tak" is तब तक, not "tablet"; the old English retry fired 18 times on gold labels, all wrong)
        exp = short_form(R.words, s.i, lang)
        if (exp is None and lang != "en" and s.i + 1 < len(R.words)     # the reply's last word: its dot ends the sentence (Milte hain tab.)
                and re.fullmatch(r"[A-Za-z/&]+\.(?:[A-Za-z/&]+\.?)*", word.strip(",;:!?()\"'"))):
            exp = short_form(R.words, s.i, "en")              # a written abbreviation (its dot: No., Govt.) is English whatever the tag
        if exp is not None and exp != word:
            return [(script_lang(exp) or lang, exp, False)], 1
    m = re.fullmatch(r"([A-Za-z][A-Za-z0-9.']*)-?((?:" + _ANY_NATIVE + r")+)", core or "")
    if m:                                                          # meeting-ல, OTPக்கு: the word, then its ending
        w = unshout(m.group(1)) if R.shouting else m.group(1)
        return [("en", lead + w, False), (script_lang(m.group(2)), m.group(2) + p, False)], 1
    text = core
    if re.fullmatch(r"[A-Za-z]+(?:\*[A-Za-z]+)+", core or ""):  # a merchant descriptor (Zomato*Order): the star joins two words
        text = core = core.replace("*", " ")
    if lang == "en" and R.shouting:
        text = unshout(core)
    native = R.word_native[s.i] if s.i < len(R.word_native) else None
    if R.E.policy(lang, "translit") and native and not script_lang(core):
        text = native
    stop = R.E.languages[lang].get("full_stop") or "."
    if stop != ".":
        p = re.sub(r"(?<!\.)\.(?!\.)", stop, p)                 # a single dot only: an ellipsis stays one mark
    return [(lang, lead + (text or core) + p, False)], 1


def _untagged(R, spans, k):
    """A plain word with digits (and up to ``words`` following plain words): the first untagged class whose grammar
    parses it whole reads it. None when no class does (the word is said as written; the sweep reads its digits)."""
    from frontend.renderer.engine import Env
    from frontend.renderer.expr import compile_expr, run
    from frontend.renderer.spans import Span
    s = spans[k]
    lead, core, _ = split_punct(R.words[s.i])
    for u in R.E.untagged:
        if u["when"]:
            nxt = split_punct(R.words[s.i + 1])[1].lower() if s.i + 1 < len(R.words) else ""        # the word after (4:30 ghante)
            if not run(compile_expr(u["when"], "untagged"), Env({"core": core, "next": nxt, "lang": s.lang or ""}), R.E.grammar.functions):
                continue
        for n in range(u["words"], 0, -1):
            group = spans[k:k + n]
            if len(group) < n or any(g.leaf != "PLAIN" for g in group):
                continue
            if any(split_punct(R.words[g.i])[2] for g in group[:-1]):  # punctuation inside: not one fact
                continue
            text = " ".join(R.words[g.i] for g in group)
            klass = dict(R.E.classes[u["leaf"]])
            if u.get("root"):
                klass["root"] = u["root"]
            lang = R.E.languages[R.plang].get("untagged_fact_lang") or "en"
            if lang != R.plang and any(re.search(_ANY_NATIVE, R.words[g.i]) for g in group):
                lang = R.plang                       # a native cue word in the group (4:30 மணிக்கு): read it in that language, keep the cue
            fake = Span(s.i, group[-1].j, u["leaf"], tuple(lang for _ in group), {}, None)
            from frontend.common.reading.tokens import pre_clean
            from frontend.renderer.render import split_fact_punct
            body, punct = split_fact_punct(text[len(lead):])
            rec = {"i": fake.i, "j": fake.j, "leaf": u["leaf"], "lang": reading_lang_of(R, lang, klass), "untagged": True, "tried": ["grammar"]}
            got = R._link_grammar(fake, pre_clean(body), rec["lang"], klass, rec, "")
            if got is not None:
                rec["link"], rec["text"] = "grammar", got[0][1]
                R.records.append(rec)
                keep = "" if lead == "'" and re.fullmatch(r"\d\d", body.strip()) else lead    # '26: the year's apostrophe
                return [(got[0][0], keep + got[0][1] + punct, False)], n
    return None


def reading_lang_of(R, lang, klass):
    from frontend.renderer.render import reading_lang
    return reading_lang(lang, R.pair, klass.get("lang"))
