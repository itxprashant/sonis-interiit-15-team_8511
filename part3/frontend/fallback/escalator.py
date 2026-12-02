"""Which spans leave the rule renderer, and what they are read as.

    esc = Escalator(proposer)                           # proposer: FastProposer (the model) or FakeProposer (no model)
    reqs = esc.decide(words, labels, pair, parse_fail=[(s, e, TYPE)])
    readings = esc.read(reqs)                           # [dict(reading, core, ms, **req)]

One trigger (reason ``parse``): no rule could parse the span (the renderer's report). The type and language are trusted,
so the grammar is tight. A span the rules parse is never sent, however unsure the tagger was. Never sent either: PHONE,
ID, EMAIL (digit codes: context adds nothing, rules are right), NAME (transliteration) and plain words.
The reading is the proposer's one greedy candidate: no sampling, no reranking.
``Escalator.stats`` counts ``sent`` spans, ``read`` (a reading came back) and ``ms`` (time in ``read``).
"""
from __future__ import annotations

import collections
import re
import time

from frontend.fallback.choices import Template, options
from frontend.fallback.grammar import leaks

NEVER = {"PHONE", "ID", "EMAIL", "NAME", "PLAIN", "ABBREVIATION"}
WORD = ("HI", "EN", "TA", "BHO", "TE", "O")


def spans(labels):
    """[(start, end_exclusive, TYPE, lang)] over tagger labels; plain words are (i, i+1, 'PLAIN', lang)."""
    out = []
    for i, l in enumerate(labels):
        if l in WORD or "-" not in l:
            out.append((i, i + 1, "PLAIN", l.lower())); continue
        bio, rest = l.split("-", 1)
        typ, _, lang = rest.partition(".")
        if bio == "I" and out and out[-1][2] == typ and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1, typ, out[-1][3])
        else:
            out.append((i, i + 1, typ, lang or "en"))
    return out


def join_failed(sp, fails):
    """The renderer reads one RANGE across a language change, where ``spans`` sees two runs: a failed span covering whole
    runs replaces them, or its parse failure would match no span and be lost."""
    out = list(sp)
    for (fs, fe), typ in fails.items():
        inside = [x for x in out if fs <= x[0] and x[1] <= fe]
        if inside and (inside[0][0], inside[-1][1]) == (fs, fe) and len(inside) > 1:
            out = [x for x in out if x not in inside] + [(fs, fe, typ, inside[0][3])]
    return sorted(out)


_TA = "\u0b80-\u0bff"
_SUFFIX = re.compile(rf"^(?P<core>[^{_TA}]*[A-Za-z0-9%)\]'\"])[-‐–]?(?P<suf>[{_TA}]+)(?P<tail>[.,!?;:]*)$")


_TA_ORDINAL_SUFFIX = re.compile("(வது|ஆவது|ம்$|ஆம்$)")


def split_suffix(req: dict) -> tuple[dict, str]:
    """A Tamil case suffix glued to a Latin/number span ("11:30-க்கு", "7 am-க்குள்ள") is not part of the fact: the
    renderer reads it as a word after the span. The request is rewritten with the suffix as the next context word;
    -> (request, suffix word to append to the reading) -- ("", unchanged) when there is none."""
    w = req["words"]; e = req["end"]
    m = _SUFFIX.match(w[e - 1]) if e > req["start"] else None
    if not m or req["pair"].startswith("hi") or (m["core"].strip("-‐–").isdigit() and _TA_ORDINAL_SUFFIX.match(m["suf"])):
        return req, ""                                   # 12-வது: the ending makes the number an ordinal, it stays in the span
    words = w[:e - 1] + [m["core"]] + [m["suf"] + m["tail"]] + w[e:]
    return dict(req, words=words), m["suf"]


def _norm_words(ws):
    return [re.sub(r"[^\w]", "", x).lower() for x in ws if re.sub(r"[^\w]", "", x)]


def context_leak(reading: str, ctx_words: set, span_words: int) -> bool:
    """True if the reading repeats >= 2 distinct words of the context outside the span (the model read past the
    marker) or runs far longer than the span can justify."""
    rw = _norm_words(reading.split())
    hits = {x for x in rw if x in ctx_words and len(x) > 1}
    return len(hits) >= 2 or len(rw) > 6 * max(span_words, 1) + 6


def _with_options(req: dict, opts) -> dict:
    if isinstance(opts, Template):
        return dict(req, template=opts.parts, template_src=opts.src)
    return dict(req, choices=opts) if opts else req


class Escalator:
    def __init__(self, proposer, kind: str = ""):
        self.proposer, self.kind = proposer, kind
        self.stats = collections.Counter()
        self.warm_s = 0.0                                # seconds of ``proposer.warm()`` (set by ``reader.build_reader``)

    def summary(self) -> dict:
        """What the reader did so far, for a run's meta: spans sent, readings returned, ms a span, warm-up seconds."""
        n = self.stats["sent"]
        out = {"reader": self.kind, "spans_sent": n, "spans_read": self.stats["read"],
               "ms_per_span": round(self.stats["ms"] / n, 1) if n else None, "warmup_s": round(self.warm_s, 1)}
        xn = self.stats["xlit_sent"]
        if xn:
            out["xlit_sent"] = xn
            out["xlit_read"] = self.stats["xlit_read"]
            out["xlit_changed"] = self.stats["xlit_changed"]
            out["xlit_ms_per_word"] = round(self.stats["xlit_ms"] / xn, 1)
        return out

    def transliterate(self, words: list[str], pos: int, typed: str, lang: str, draft: str | None = None,
                      pair: str | None = None) -> str:
        """Transliterate one uncertain Romanised word through the proposer (reuses the loaded E4B engine)."""
        t0 = time.perf_counter()
        self.stats["xlit_sent"] += 1
        fn = getattr(self.proposer, "transliterate", None)
        try:
            out = fn(words, pos, typed, lang, pair=pair, draft=draft) if fn is not None else ""
        except Exception:
            self.stats["xlit_errors"] += 1
            out = ""
        self.stats["xlit_ms"] += 1000 * (time.perf_counter() - t0)
        if out:
            self.stats["xlit_read"] += 1
            if draft and out != draft:
                self.stats["xlit_changed"] += 1
        return out

    # ------------------------------------------------------------------ decide
    def decide(self, words, labels, pair, parse_fail=()):
        """Requests for the spans in ``parse_fail`` [(start, end, TYPE)] (the renderer's list of spans no rule read)."""
        fails = {(s, e): t for s, e, t in parse_fail}
        reqs = []
        for s, e, typ, lang in join_failed(spans(labels), fails):
            if typ in NEVER or (s, e) not in fails:
                continue
            surf = " ".join(words[s:e])
            if not re.search(r"[A-Za-z0-9\u0900-\u097F\u0B80-\u0BFF½¼¾⅓⅔]", surf):
                continue
            if lang == "bho":
                lang = "hi"
            lang = lang if lang in ("hi", "en", "ta") else None
            self.stats["sent"] += 1
            if typ in ("SHORT", "TITLE") and not re.search(r"[\d½¼¾⅓⅔]", surf):
                reqs.append({"words": list(words), "start": s, "end": e, "pair": pair, "tag": None, "lang": None,
                             "reason": "abbr", "hint": None, "lang_hint": lang})
            else:
                reqs.append({"words": list(words), "start": s, "end": e, "pair": pair, "tag": typ, "lang": lang,
                             "reason": "parse", "hint": typ, "lang_hint": lang})
        return reqs

    # ------------------------------------------------------------------ read
    def read(self, reqs: list[dict]) -> list[dict]:
        """-> request + ``reading`` (what the TTS says; "" when none), ``core`` (the reading of the span without a split-off
        Tamil case suffix) and ``ms`` (what the span took: the proposer call shared by the spans of one call)."""
        if not reqs:
            return []
        t0 = time.perf_counter()
        split = [split_suffix(r) for r in reqs]
        opts = []
        for q, _ in split:
            try:
                opts.append(options(q))
            except Exception:
                self.stats["errors"] += 1
                opts.append(None)
        ask = [i for i, o in enumerate(opts) if o is None or isinstance(o, Template) or len(o) > 1]
        cands = [[(o[0], 0.0)] if isinstance(o, list) and o else [] for o in opts]   # no model: one reading, or the rules ([])
        if ask:
            try:
                asked = self.proposer.propose([_with_options(split[i][0], opts[i]) for i in ask])
                for i, cl in zip(ask, asked):
                    cands[i] = cl
            except Exception:
                # Isolate failures per span so one pathological span never blanks sibling spans or crashes a reply
                for i in ask:
                    try:
                        res = self.proposer.propose([_with_options(split[i][0], opts[i])])
                        cands[i] = res[0] if res else []
                    except Exception:
                        self.stats["errors"] += 1
                        cands[i] = []
        out = []
        ms = 1000 * (time.perf_counter() - t0) / len(reqs)
        for r, (q, suf), cl, o in zip(reqs, split, cands, opts):
            ctx = set(_norm_words(q["words"][:q["start"]] + q["words"][q["end"]:]))
            if not isinstance(o, list):                                  # code-made readings need no checking
                cl = [(c, s) for c, s in cl if c and not leaks(c) and not context_leak(c, ctx, q["end"] - q["start"])]
            best = max(cl, key=lambda x: x[1])[0] if cl else ""
            out.append(dict(r, reading=(best + " " + suf).strip() if best else "", core=best, ms=ms))
            self.stats["read"] += bool(best)
        self.stats["ms"] += 1000 * (time.perf_counter() - t0)
        return out
