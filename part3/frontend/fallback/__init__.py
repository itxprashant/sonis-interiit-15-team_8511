"""The parse-only fallback: a span no rule could parse goes to a small LLM (Gemma 4 E4B, prompted, no adapter) under an
xgrammar grammar that allows spoken words only. See escalator.py (which spans, the readings), choices.py (numbers and
table acronyms decided by code), grammar.py, prompt.py, propose.py (FakeProposer, the HF base), fast.py (FastProposer, the
reader that ships), reader.py (``build_reader``: the shipped setup), README.md."""
from frontend.fallback.escalator import Escalator, spans
from frontend.fallback.grammar import build, leaks
from frontend.fallback.reader import build_reader

__all__ = ["Escalator", "build", "build_reader", "leaks", "spans"]
