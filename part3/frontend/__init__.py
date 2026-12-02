"""The text frontend. One lookup crosses its layers: ``frontend.common.scripts`` (the language registry, sentence marks,
lexicon rows) reads the renderer's rule book, and ``frontend/common`` never imports the renderer. Python runs this file
before any ``frontend.*`` module, so the book is provided here, before a common module looks a mark up at import time. The
renderer is imported on the first lookup, not here."""
from frontend.common import scripts as _scripts


def _rule_book():
    from frontend.renderer.engine import engine
    return engine()


_scripts.provide(_rule_book)
