"""Never an error on a reply: the shipped frontend with a ladder of simpler readers behind it, for the end-term outputs.

    fe = SafeFrontend(build_frontend(...))       # or SafeFrontend(None) when no frontend could be built
    text = fe(raw, pair)                         # never raises; fe.last = {"level": ..., "errors": [...]}
    texts = fe.batch(raws, pairs)                # the frontend's batch path; a reply it cannot read goes down the ladder alone

Each reply goes down the ladder until a level returns a usable text (a non-empty string, not absurdly longer than the reply;
empty only when the reply has nothing to say after the sanitizer):

    full         the frontend as built (tagger, planner, renderer, transliteration, L12, the E4B fallback)
    lite         the same tagger and transliterator without the optional models (no L12, no E4B fallback)
    rules        the rules-only tagger (the lead-part control) with the same transliterator
    rules_plain  the rules-only tagger without transliteration (Roman words stay Roman)
    sanitized    the reply as written, through the sanitizer (markdown, emoji, zero-width characters out)
    raw          the reply as given

A level the frontend cannot offer (no frontend, no transliterator) is skipped. An error is recorded as its type and a short
message with any absolute path replaced by ``<path>`` (the records go into the outputs, which name no machine path).
"""
from __future__ import annotations

import re
import sys

LEVELS = ("full", "lite", "rules", "rules_plain", "sanitized", "raw")
_PATH = re.compile(r"(?:[A-Za-z]:)?(?:/[^\s/'\"(),:;]+){2,}/?")


def describe_error(e: BaseException) -> str:
    """``Type: message`` in at most 160 characters, absolute paths replaced by ``<path>``"""
    msg = _PATH.sub("<path>", str(e)).replace("\n", " ").strip()
    return f"{type(e).__name__}: {msg}"[:160] if msg else type(e).__name__


def usable(text, raw: str) -> bool:
    """a reading that can be spoken: a non-empty string (empty only when the reply is empty, or has nothing left after the
    sanitizer), at most 10x the reply's length + 500 characters (a runaway reader)"""
    if not isinstance(text, str):
        return False
    if not (raw or "").strip():
        return True
    if not text.strip():
        try:
            from frontend.common.sanitize import sanitize
            return not sanitize(raw).strip()
        except Exception:  # noqa: BLE001 - no sanitizer: an empty reading of a non-empty reply is not usable
            return False
    return len(text) <= 10 * len(raw or "") + 500


def free_gpu() -> None:
    """after a failure that may have been an out-of-memory error: give the cached CUDA blocks back"""
    import gc
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best effort only
            pass


class SafeFrontend:
    def __init__(self, fe=None, rules_tagger=None):
        """``fe``: a ``SpanFrontend`` (``build_frontend``), or None. ``rules_tagger``: the rules-only tagger to use (default:
        ``tagger.load("rules")``, built on first need)."""
        self.fe, self._rules, self.last = fe, rules_tagger, {"level": None, "errors": []}
        self._lite = self._rules_fe = self._plain_fe = None
        self.counts = {lvl: 0 for lvl in LEVELS}

    # ----------------------------------------------------------------------------------------------------------- levels
    def _span(self, tagger, xlit):
        from frontend.renderer.pipeline import SpanFrontend
        fe = self.fe
        return SpanFrontend(tagger, xlit=xlit, reader=None, sense=None, attrs=getattr(fe, "attrs", None),
                            sanitize=getattr(fe, "sanitize", None), render=getattr(fe, "render", None))

    def _rules_tagger(self):
        if self._rules is None:
            import tagger
            self._rules = tagger.load("rules")
        return self._rules

    def _level(self, name):
        """-> the callable of one level, or None when this frontend has no such level"""
        fe = self.fe
        if name == "full":
            return fe
        if name == "lite":
            if fe is None or getattr(fe, "tagger", None) is None or (fe.reader is None and fe.sense is None):
                return None                                # nothing optional to drop: the same as full
            if self._lite is None:
                self._lite = self._span(fe.tagger, fe.xlit)
            return self._lite
        if name == "rules":
            if self._rules_fe is None:
                self._rules_fe = self._span(self._rules_tagger(), getattr(fe, "xlit", None))
            return self._rules_fe
        if name == "rules_plain":
            if getattr(fe, "xlit", None) is None:
                return None                                # rules already ran without transliteration
            if self._plain_fe is None:
                self._plain_fe = self._span(self._rules_tagger(), None)
            return self._plain_fe
        if name == "sanitized":
            from frontend.common.sanitize import sanitize
            return lambda raw, pair=None, trace=None: sanitize(raw)
        return lambda raw, pair=None, trace=None: raw

    # --------------------------------------------------------------------------------------------------------------- call
    def __call__(self, raw: str, pair: str | None = None, trace: dict | None = None) -> str:
        errors = []
        for name in LEVELS:
            try:
                fn = self._level(name)
                if fn is None:
                    continue
                out = fn(raw, pair, trace) if name in ("full", "lite") else fn(raw, pair)
            except Exception as e:  # noqa: BLE001 - every failure moves the reply down the ladder
                errors.append(f"{name}: {describe_error(e)}")
                free_gpu()
                continue
            if usable(out, raw) or name == "raw":
                self.counts[name] += 1
                self.last = {"level": name, "errors": errors}
                return out if isinstance(out, str) else ("" if raw is None else str(raw))
            errors.append(f"{name}: unusable output ({'empty' if not (isinstance(out, str) and out.strip()) else 'too long'})")
        raise AssertionError("unreachable: the raw level always returns")

    speak = __call__

    def batch(self, raws: list[str], pairs: list[str | None], traces: list[dict | None] | None = None) -> list[str]:
        """the frontend's batch path at level ``full``; a reply whose text is not usable, or every reply when the batch call fails,
        goes down the ladder alone (``__call__``)"""
        if self.fe is not None and hasattr(self.fe, "batch"):
            try:
                outs = self.fe.batch(raws, pairs, traces=traces)
                fixed: list[str] = []
                for idx, (raw, pair, out) in enumerate(zip(raws, pairs, outs)):
                    if usable(out, raw):
                        self.counts["full"] += 1
                        fixed.append(out)
                    else:
                        fixed.append(self(raw, pair, traces[idx] if traces else None))
                self.last = {"level": "full", "errors": []}
                return fixed
            except Exception:  # noqa: BLE001 - the batch failed: one reply at a time
                free_gpu()
        return [self(r, p, traces[i] if traces else None) for i, (r, p) in enumerate(zip(raws, pairs))]

    def meta(self) -> dict:
        out = {"levels": {k: v for k, v in self.counts.items() if v}}
        if self.fe is not None and hasattr(self.fe, "meta"):
            try:
                out.update(self.fe.meta())
            except Exception as e:  # noqa: BLE001 - a run's record never fails the run
                out["meta_error"] = describe_error(e)
        return out

    def __getattr__(self, name: str):
        """any other attribute is the wrapped frontend's (``fe.tagger``, ``fe.fallback_stats`` ...)"""
        fe = object.__getattribute__(self, "fe")
        if fe is not None and hasattr(fe, name):
            return getattr(fe, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
