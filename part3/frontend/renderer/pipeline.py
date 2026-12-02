"""The final system, composed (plan D1): raw agent text -> input sanitizer (default on) -> final_v7 tagger (``tagger/v7.py``)
-> IndicXlit + a spelling ranker (``RIME_XLIT``) -> the P1 planner -> the span renderer -> (spans no rule could parse) the E4B fallback. The one module the
bench, the ``generate`` command and the tests call; the bench's ``tag`` + ``xlit e2e`` + ``run spans e2e`` and this give the same text.

    fe = build_frontend(ckpt, xlit_dir, mlm=muril_base, encoder=encoder_dir)    # ckpt: weights/tagger_lora_large/tagger_lora_large.pt, encoder_dir: weights/muril-large-cased; the fallback model from $FB_LLM
    fe("Aapka ₹2,500 ka EMI 5 tarikh ko due hai", "hi-en")                       # -> spoken text
    fe.batch(raws, pairs)                                                         # one batched tagger call

Three seams (``SpanFrontend(tagger, xlit=..., reader=...)``):

* **tag**: ``decode(word_lists, pairs, ids=None) -> [tagger.TagResult]`` (``tagger/__init__.py``). Adapters: every tagger
  (``tagger.load``: ``V7Tagger`` live, ``RuleTagger``, ``MindTagger``) and ``StoredTags`` (the bench's ``labels_tagger.json`` with
  attrs / attr_p / conf, or the gold labels of ``@decode``, by ``ids``).
* **xlit**: ``for_batch(word_lists, label_lists, pairs, keys=None) -> [dict(words, expanded, names)]`` (``for_reply``: a batch
  of one). Adapters: ``LiveXlit`` (``frontend.common.xlit_rerank.Transliterator``) and ``StoredXlit`` (the bench's
  ``xlit_<level>.json``).
* **fallback** (``reader``): ``frontend.fallback.Escalator`` over ``FastProposer`` (the E4B reader) or ``FakeProposer``, or None.

``sense`` (``frontend.planner.sense_pair.SensePair``, ``frontend.planner.sense_mlm.SenseRanker``, or None): the rules read the
reply first; a tagged short form with several meanings (Dr, St, Sec ...) goes to the ranker with that reading (the trace), the
ranker writes the form as its word where its rule says so, and the reply is read again. ``SensePair`` (``RIME_SENSE=lora``, the
default: LoRA adapters on one MuRIL, shipped as ``weights/sense_lora_large_2``; ``pair``: six fine-tuned MuRIL scorers, a research
option, weights not shipped): over the rules' meaning only when sure; ``SenseRanker`` (``l2r``): MuRIL's masked-LM
score, only where the rules left the form as written. ``build_frontend`` and the bench's ``spans`` stage attach one; a bare
``SpanFrontend`` has none.

``attrs=False`` (or ``RIME_ATTRS=0``) drops the tagger's context values, as the bench does. The parse-only E4B fallback
(``frontend/fallback/README.md``) is on by default and needs ``FB_LLM`` (``RIME_FALLBACK=off`` without it).
"""
from __future__ import annotations

import re
from collections.abc import Callable

from frontend import settings
from frontend.common import scripts, short_forms

# Pairs the tagger was not trained on, read as a trained pair and relabelled (``relabel``): an English-only reply
# ('en-en': every fact and word English, names as written, no transliteration) and Bhojpuri ('bho-en': Devanagari like
# Hindi, read by the generated Bhojpuri rules). Chosen only by an explicit hint: the script cannot tell Bhojpuri from
# Hindi, and a reply in Latin letters is Hinglish unless the caller says it is English.
TAG_PAIR = {"en-en": "hi-en", "bho-en": "hi-en"}
EXTRA_PAIRS = {"en": "en-en", "en-en": "en-en", "english": "en-en", "bho": "bho-en", "bho-en": "bho-en", "bhojpuri": "bho-en"}
_EDGE = ".,!?;:()\"'“”‘’"                    # off a word's edges before it is a name key (``_names_of`` strips ".,")
XLIT_AS = {"bho": "hi"}              # the transliterator's language for a pair's own language (Bhojpuri: Devanagari, as Hindi)


def relabel(labels: list[str], pair: str) -> list[str]:
    """The tagger's labels (tagged as ``TAG_PAIR[pair]``) in the reply's own pair: 'en-en' makes every span and word
    English; 'bho-en' makes the Hindi ones Bhojpuri. Other pairs are returned as they are."""
    if pair == "en-en":
        return [re.sub(r"\.(hi|ta)$", ".en", l) if "-" in l else ("EN" if l in ("HI", "TA") else l) for l in labels]
    if pair == "bho-en":
        return [re.sub(r"\.hi$", ".bho", l) if "-" in l else ("BHO" if l == "HI" else l) for l in labels]
    return labels


def pair_of(raw: str, hint: str | None = None) -> str:
    """'hi-en' / 'ta-en' from a pair, a matrix language ('hi', 'ta', 'en') or the script of the text; 'en-en' (English only:
    hint 'en', 'english' or 'en-en') and 'bho-en' (Bhojpuri) only from an explicit hint (``EXTRA_PAIRS``)."""
    h = hint.strip().lower() if isinstance(hint, str) else None
    if h in EXTRA_PAIRS:
        return EXTRA_PAIRS[h]
    pairs = {f"{code}-en": code for code, _block, _zero in scripts.natives()}
    if h in pairs:
        return h
    if h in pairs.values() and h != scripts.DEFAULT_PAIR[:2]:
        return f"{h}-en"
    if h is None:
        return f"{scripts.guess_native(raw)}-en"
    return scripts.DEFAULT_PAIR


def make_name_translit(tl, mode: str | None = None) -> Callable[[str, str], str]:
    """Names (``mode``, default ``settings.current().names``): ``reader`` = ``frontend.common.name_reader`` (the names table, the
    gazetteer lexicon, IndicXlit with a letter guard); ``table`` = the names table, IndicXlit top-1 (``tl.name``) for every other part."""
    from frontend.common import names
    if (mode or settings.current().names) == "reader":
        from frontend.common import name_reader
        return name_reader.make_reader(tl)

    def name_translit(core: str, lang: str) -> str:
        out = []
        for part in core.split():
            known = names.native(part, lang)
            out.append(known if known != part or re.search(scripts.ANY, part) else tl.name(part, lang))
        return " ".join(out)
    return name_translit


def xlit_args(xlit_dir: str | None, mlm: str | None, mode: str | None = None) -> tuple[str | None, str | None]:
    """(xlit_dir, mlm) for a transliteration mode (default: ``settings.current().xlit``): ``rerank`` as given, ``top1`` drops the
    reranker, ``none`` drops IndicXlit too (words and names stay Roman), ``head`` keeps IndicXlit and drops the reranker (the spelling
    adapter ranks instead: ``build_frontend``)."""
    mode = mode or settings.current().xlit
    if mode not in settings.XLIT_MODES:
        raise ValueError(f"xlit mode {mode!r}: use one of {', '.join(settings.XLIT_MODES)}")
    return (None if mode == "none" else xlit_dir), (None if mode != "rerank" else mlm)


def word_need(words: list[str], labels: list[str], pair: str) -> list[str | None]:
    """Which whitespace words the transliterator converts: plain words of the pair's own Indic language."""
    plang = scripts.of_pair(pair)
    if plang == "en":                                    # an English-only reply: nothing is transliterated
        return [None] * len(labels)
    xl = XLIT_AS.get(plang, plang)
    return [xl if lab == plang.upper() else None for lab in labels]


# ------------------------------------------------------------------------------------------------------ tag seam
class StoredTags:
    """Tag adapter over stored results: ``labels`` {id: label per word} (the bench's ``labels_for(level)``), optionally ``attrs`` /
    ``attr_p`` / ``conf`` {id: per word} (``labels_tagger.json``). ``v14``: the labels are the 14-class gold (``@decode``). The
    replies are found by ``ids``, not by their words."""

    def __init__(self, labels: dict, attrs: dict | None = None, attr_p: dict | None = None, conf: dict | None = None, v14: bool = False):
        self.labels, self.attrs, self.attr_p, self.conf, self.v14 = labels, attrs or {}, attr_p or {}, conf or {}, v14

    def decode(self, word_lists, pairs, ids=None):
        return [{"labels": self.labels[i], "attrs": self.attrs.get(i), "attr_p": self.attr_p.get(i), "conf": self.conf.get(i), "v14": self.v14}
                for i in ids]


# ----------------------------------------------------------------------------------------------------- xlit seam
class LiveXlit:
    """Xlit adapter over a ``Transliterator``: the native form of every word the labels mark as the pair's language (short forms
    expanded on those words first: the plain rows, short_forms.tsv `on`) and the names (names table, then IndicXlit top-1). The dict the bench's ``xlit_<level>.json`` stores."""

    def __init__(self, translit, name_translit: Callable[[str, str], str] | None = None, runs: bool | None = None):
        """``runs`` (default: ``RIME_NAMES=reader``): also the reader's keys beyond one word each (``_name_extras``)"""
        self.translit = translit
        self.name_translit = name_translit or make_name_translit(translit)
        self.runs = settings.current().names == "reader" if runs is None else runs

    def for_batch(self, word_lists, label_lists, pairs, keys=None) -> list[dict]:
        """the dicts of many replies, one reply after the other (the order fills IndicXlit's n-best cache as single calls would; one
        IndicXlit / MuRIL pass over all replies could round differently on the GPU, so it is not done)"""
        return [self._one(w, l, p) for w, l, p in zip(word_lists, label_lists, pairs)]

    def for_reply(self, words, labels, pair, key=None) -> dict:
        return self.for_batch([words], [labels], [pair], [key])[0]

    def _one(self, words, labels, pair) -> dict:
        need = word_need(words, labels, pair)
        expanded = [(short_forms.expand(words, i, n, plain=True) or w) if n else w for i, (w, n) in enumerate(zip(words, need))]
        names = {}
        lang = XLIT_AS.get(scripts.of_pair(pair), scripts.of_pair(pair))
        for w, lab in zip(words, labels):
            core = w.strip(_EDGE)
            # a NAME read in English (a brand, a foreign place: NAME = any proper noun, plan #9) keeps its Latin spelling
            if "NAME" in lab and core and re.search("[A-Za-z]", core) and not lab.endswith(".en"):
                names[core] = self.name_translit(core, lang)
        if self.runs:
            self._name_extras(names, words, labels, lang)
        return {"words": self.translit.reply(expanded, need), "expanded": [e if e != w else None for e, w in zip(expanded, words)],
                    "names": names}


    def _name_extras(self, names: dict, words, labels, lang: str) -> None:
        """The reader's keys beyond one word each (``frontend.common.name_reader``; study ``frontend/experiments/name_path``):
        a glued name's stem (the renderer splits Kamal-kku and looks Kamal up, ``render.split_ending``); what a run of NAME words
        fixes over each word's own reading (``run_readings``: a gazetteer phrase, Anna Nagar -> அண்ணா நகர்; St before a name Saint,
        after one Street; Gate No. 4 -> Number); an English name's company ending (``english_ending``: Reliance Industries Ltd.
        -> Limited)."""
        from frontend.common import name_reader
        from frontend.renderer.render import split_ending
        for core in list(names):
            stem, ending = split_ending(core)
            if ending and stem and stem not in names:
                names[stem] = self.name_translit(stem, lang)
        run: list[tuple[str, str]] = []
        for w, lab in list(zip(words, labels)) + [("", "O")]:
            core = w.strip(_EDGE)
            if "NAME" in lab and not lab.endswith(".en") and re.search("[A-Za-z0-9]", core):
                run.append((core, w))
                continue
            if len(run) > 1:
                cores = [c for c, _ in run]
                for c, reading in zip(cores, name_reader.run_readings(cores, lang, name_reader.phrase_table(), [x for _, x in run])):
                    if reading and re.search("[A-Za-z]", c):
                        names[c] = reading
            run = []
        for i, (w, lab) in enumerate(zip(words, labels)):
            core = w.strip(_EDGE)
            if "NAME" in lab and lab.endswith(".en") and core not in names:
                said = name_reader.english_ending(words, i)
                if said:
                    names[core] = said


class StoredXlit:
    """Xlit adapter over a stored table {id: dict(words, expanded?, names)} (the bench's ``xlit_<level>.json``, key ``xlit``)."""

    def __init__(self, table: dict):
        self.table = table

    def for_batch(self, word_lists, label_lists, pairs, keys=None) -> list[dict]:
        return [self.table[k] for k in keys]

    def for_reply(self, words, labels, pair, key=None) -> dict:
        return self.table[key]


def _names_of(x: dict) -> Callable[[str, str], str]:
    return lambda core, lang: " ".join(x["names"].get(p.strip(".,"), p) for p in core.split())


# ---------------------------------------------------------------------------------------------------- the module
class SpanFrontend:
    def __init__(self, tagger, translit=None, name_translit: Callable[[str, str], str] | None = None, attrs: bool | None = None,
                 reader=None, *, xlit=None, render: Callable | None = None, sanitize: bool | None = None, sense=None):
        """``tagger``: the tag seam (``decode(word_lists, pairs, ids=None)``, ``tagger/__init__.py``: any ``tagger.load`` tagger, or
        ``StoredTags``); None when only ``xlit_of`` is used. ``translit`` (a ``Transliterator``: has ``reply(words, need)``) or
        ``xlit`` (the seam: ``LiveXlit``, ``StoredXlit``); neither keeps Roman words. ``reader``: the fallback seam
        (``frontend.fallback.Escalator`` over ``FastProposer``, or None): spans no rule could parse go to it; ``fallback_stats()``
        says how many and how long. ``render``: the renderer function, default the planner then the span renderer
        (``frontend.planner.render``); the bench's ``spans_noplan`` passes ``frontend.renderer.render.render``. ``sanitize`` (default
        on; ``RIME_SANITIZE=0`` or ``sanitize=False`` for the ablation): ``__call__`` and ``batch`` first put every reply through
        ``frontend.common.sanitize`` (markdown, emoji, native digits, zero-width characters, capitals undone), as the bench's default
        ``SANITIZE=1`` (``eval/experiments/input_robustness``); ``render_item`` takes the reply as given (the bench sanitized it).
        ``sense``: the short-form meaning seam (``pick(words, labels, pair, trace=<the rules' reading>)``: ``SensePair``,
        ``SenseRanker``; None: the rules alone)."""
        self.tagger, self.reader, self.sense = tagger, reader, sense
        self.xlit = xlit if xlit is not None else (LiveXlit(translit, name_translit) if translit is not None else None)
        self.config = settings.current()
        self.attrs = self.config.attrs if attrs is None else attrs
        self.sanitize = self.config.sanitize if sanitize is None else sanitize
        if render is None:
            from frontend.planner import render
        self.render = render

    def _clean(self, raw: str) -> str:
        if not self.sanitize or not raw:
            return raw
        from frontend.common.sanitize import sanitize
        return sanitize(raw)

    def _tag(self, word_lists, pairs, ids=None):
        own = list(pairs)
        pairs = [TAG_PAIR.get(p, p) for p in pairs]       # a pair the tagger was not trained on is tagged as a trained one
        if getattr(self.tagger, "_supports_no_conf", False):
            got = self.tagger.decode(word_lists, pairs, ids, need_conf=False)
        else:
            got = self.tagger.decode(word_lists, pairs, ids)
        return [dict(g, labels=relabel(g["labels"], p)) if p in TAG_PAIR else g for g, p in zip(got, own)]

    def xlit_of(self, words, labels, pair, key=None) -> dict | None:
        """the xlit seam's dict for one reply (None: no transliterator)"""
        return self.xlit.for_reply(words, labels, pair, key) if self.xlit is not None else None

    def _render(self, raw, pair, t, key=None, trace=None):
        from frontend.renderer.engine import reading
        with reading(pair):                                # Bhojpuri: the book that adds rules/bho (engine.reading)
            return self._render_in(raw, pair, t, key, trace)

    def _render_in(self, raw, pair, t, key=None, trace=None):
        words = raw.split()
        if not words:
            return ""
        labels = t["labels"]
        if self.sense is None:
            return self._read(raw, words, labels, pair, t, key, trace)
        from frontend.planner.sense_mlm import apply
        first: dict = {}                                   # the rules first; the ranker reads their reading off the trace
        x_cache: list = []
        out = self._read(raw, words, labels, pair, t, key, first, _x_out=x_cache)
        picks = self.sense.pick(words, labels, pair, trace=first)
        if not picks:
            if trace is not None:
                trace.update(first)
            return out
        words, labels = apply(words, labels, picks)        # one word for one word: per-word side data keeps its index
        if trace is not None:
            trace["sense"] = [dict(i=i, **p) for i, p in sorted(picks.items())]
        return self._read(" ".join(words), words, labels, pair, t, key, trace, picked=picks,
                          _x_given=x_cache[0] if x_cache else None)

    def _read(self, raw, words, labels, pair, t, key, trace, picked=(), *, _x_out=None, _x_given=None):
        attrs = (t.get("attrs") if self.attrs else None) or [None] * len(words)
        x = _x_given if _x_given is not None else self.xlit_of(words, labels, pair, key)
        if _x_out is not None:
            _x_out.append(x)
        if picked and x:                                   # a picked word is English now: no native form (a stored table has the old word)
            x = dict(x, words=[None if i in picked else w for i, w in enumerate(x["words"])])
        labels = [f"{l}~{a}" if a and "-" in l else l for l, a in zip(labels, attrs)]
        return self.render(raw, labels, pair, x["words"] if x else None, _names_of(x) if x else None, trace=trace,
                           attr_p=t.get("attr_p") if self.attrs else None, v14=t.get("v14", False), reader=self.reader)

    def render_item(self, key, raw: str, pair: str, trace: dict | None = None) -> str:
        """One reply as it is (the pair given): the tags and the xlit come from the seams by ``key``. What the bench calls."""
        return self._render(raw, pair, self._tag([raw.split()], [pair], [key])[0], key, trace)

    def batch(self, raws: list[str], pairs: list[str | None], traces: list[dict | None] | None = None) -> list[str]:
        """-> the spoken form of each reply: the tagger runs once over the batch, the rest one reply after the other (``LiveXlit.for_batch``
        says why). ``traces``: a dict per reply (or None) to fill as ``__call__``'s ``trace``."""
        raws = [self._clean(r) for r in raws]
        pairs = [pair_of(r, p) for r, p in zip(raws, pairs)]
        traces = traces or [None] * len(raws)
        idx = [i for i, r in enumerate(raws) if r.strip()]
        got = dict(zip(idx, self._tag([raws[i].split() for i in idx], [pairs[i] for i in idx], idx))) if idx else {}
        return [self._render(r, p, got[i], i, tr) if i in got else "" for i, (r, p, tr) in enumerate(zip(raws, pairs, traces))]

    def __call__(self, raw: str, pair: str | None = None, trace: dict | None = None) -> str:
        """-> the spoken form of one reply (a batch of one)"""
        return self.batch([raw], [pair], [trace])[0]

    speak = __call__

    def meta(self) -> dict:
        """The settings in force and the fallback's stats, as plain values for a run's meta."""
        out = {"settings": self.config.as_meta()}
        if self.reader is not None:
            out["fallback"] = self.fallback_stats()
        if self.sense is not None:
            out["sense"] = self.sense.summary()
        tl = getattr(self.xlit, "translit", None)
        if tl is not None and hasattr(getattr(tl, "head", None), "rank"):
            out["xlit_freq"] = dict(tl.freq_stats)
        return out

    def fallback_stats(self) -> dict:
        """What the fallback did so far (spans sent, ms a span, warm-up seconds), for a run's meta; ``{}`` without a reader."""
        return self.reader.summary() if self.reader is not None else {}


def build_frontend(tagger_ckpt: str, xlit_dir: str | None, mlm: str | None = "google/muril-base-cased", encoder: str | None = None,
                   device: str | None = None, attrs: bool | None = None, sanitize: bool | None = None,
                   fallback: bool | None = None, fallback_dir: str | None = None, xlit: str | None = None,
                   sense: bool | str | None = None, sense_dir: str | None = None, spell_dir: str | None = None,
                   freq_table: str | None = None, fb_retrieval: str | bool | None = None,
                   xlit_fallback: bool | None = None) -> SpanFrontend:
    """Assemble the complete end-to-end TTS frontend in one process on ONE shared frozen MuRIL-large base + ONE Gemma 4 E4B:

    1. Input sanitizer (``RIME_SANITIZE``)
    2. LoRA tagger on shared MuRIL-large (``tagger_ckpt``; the jobs' default ``weights/tagger_lora_large/tagger_lora_large.pt``
       on ``weights/muril-large-cased``)
    3. Transliteration (``RIME_XLIT``): ``rerank`` | ``top1`` | ``none`` | ``head`` (a research option, weights not shipped:
       ``$SPELL_HEAD``) | ``freq`` (the jobs' setting: IndicXlit top-16 -> frequency sort top-6 -> LoRA r16 + 8-feature
       frequency MLP on the SAME shared MuRIL-large, weights ``$SPELL_FREQ``, shipped as ``weights/spell_freq``)
       + optional E4B transliteration fallback (``RIME_XLIT_FALLBACK=on``) on the SAME Gemma 4 E4B instance
    4. Short-form / abbreviation meaning ranker (``RIME_SENSE=lora``, weights ``$SENSE_LORA``, shipped as
       ``weights/sense_lora_large_2``: 2 LoRA adapters on the SAME shared MuRIL-large; ``pair`` is a research option, weights
       not shipped)
    5. P1 planner + Starlark span renderer + name reader (``RIME_NAMES=reader``)
    6. Parse-failure E4B fallback (``RIME_FALLBACK=on``, ``$FB_LLM``, FastGemma4Text Triton/CUDA-graph engine) with
       optional solidified fuzzy bank retrieval (``RIME_FB_RETRIEVAL=fuzzy``, zero GPU VRAM, no E5)
    """
    cfg = settings.current()
    sense = cfg.sense if sense is None else {True: "lora", False: "off"}.get(sense, sense)
    if sense not in settings.SENSE_MODES:
        raise ValueError(f"sense={sense!r}: use one of {', '.join(settings.SENSE_MODES)}")
    if sense in ("lora", "pair"):
        from frontend.planner.sense_pair import check_dir
        sense_dir = str(check_dir(sense_dir, sense))
    sense_mlm = mlm                                                    # xlit_args drops mlm under top1 / none; the l2r ranker still reads it
    xlit_mode = xlit or cfg.xlit
    xlit_dir, mlm = xlit_args(xlit_dir, mlm, xlit_mode)
    head_dir = None
    freq_dir = freq_tbl = None
    if xlit_dir and xlit_mode == "head":
        from frontend.common.spell_head import check_dir as check_spell
        head_dir = check_spell(spell_dir)
    elif xlit_dir and xlit_mode == "freq":
        from frontend.common.spell_freq import check_dir as check_freq
        freq_dir, freq_tbl = check_freq(spell_dir, freq_table)

    fb_on = cfg.fallback if fallback is None else fallback
    xlit_fb_on = (cfg.xlit_fallback if xlit_fallback is None else bool(xlit_fallback)) and (xlit_mode == "freq")
    reader = None
    if fb_on or xlit_fb_on:
        from frontend.fallback.reader import build_reader
        reader = build_reader(fallback_dir, device=device, retrieval=fb_retrieval,
                              xlit_fallback=xlit_fb_on, span_prefixes=fb_on)

    import tagger
    tg = tagger.load(tagger_ckpt, encoder=encoder, device=device)
    if getattr(tg, "_supports_no_conf", False) and str(getattr(tg, "device", "")).startswith("cuda"):
        tg.decode([["hello"]], ["hi-en"], need_conf=False)       # capture B=1 CUDA graphs at build time, never on caller's 1st reply
    tl = None
    if xlit_dir:
        from frontend.common.xlit_rerank import Transliterator
        xl_kw = {"k": 16} if xlit_mode == "freq" else {}
        tl = Transliterator(xlit_dir, mlm=mlm, device=device, **xl_kw)
        if head_dir is not None:
            from frontend.common.spell_head import SpellHead
            tl.head = SpellHead.load(head_dir, device=device, tagger=tg)
        elif freq_dir is not None:
            from frontend.common.spell_freq import FreqSpellHead
            tl.head = FreqSpellHead.load(freq_dir, base_enc=encoder, table=freq_tbl, device=device, tagger=tg)
            if xlit_fb_on and reader is not None:
                tl.xlit_fallback = reader.transliterate
    ranker = None
    if sense in ("lora", "pair"):
        from frontend.planner.sense_pair import SensePair
        ranker = SensePair.load(sense_dir, device=device, kind=sense)
    elif sense == "l2r":
        from frontend.planner.sense_mlm import SenseRanker
        ranker = (SenseRanker(tl.scorer) if tl is not None and tl.scorer is not None
                  else SenseRanker.load(sense_mlm or "google/muril-base-cased", device=device))
    return SpanFrontend(tg, tl, attrs=attrs, reader=reader if fb_on else None, sanitize=sanitize,
                        sense=ranker)
