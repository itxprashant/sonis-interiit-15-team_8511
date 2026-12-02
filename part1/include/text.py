"""Cleaning of Vaani's human transcripts.

Vaani transcripts carry tags (<noise>, [inhaling], ...), English words written as "word {english}", and markers of
unusable speech. Two cleanings:

  ps_baseline_clean   the PS's baseline recipe (steps 2-6): drop the clip if it has [unintelligible], [inaudible] or
                      <unknown_segment>; remove every <...> and [...] tag; remove every {...} annotation; remove "--";
                      collapse whitespace. Each removal leaves a space, so the words on either side never merge
                      (Bhojpuri: 16 of 14,249 baseline transcripts differ from outright deletion, in spacing only).
  pipeline_clean      the same, except that a word followed by a Latin-script {annotation} is REPLACED by the
                      annotation, so English words come out in Latin script as the PS asks. A Devanagari {...}
                      annotation (a spelling note) is removed and the spoken word kept.

Both return None when the clip is unusable or nothing is left.
"""
import re

UNUSABLE = re.compile(r'\[unintelligible\]|\[inaudible\]|<unknown_segment>', re.I)
TAG = re.compile(r'<[^<>]*>|\[[^\[\]]*\]')
BRACE = re.compile(r'\{[^{}]*\}')
WORD_BRACE = re.compile(r'(\S+)\s*\{([^{}]*)\}')
LATIN = re.compile(r'[A-Za-z]')


def is_unusable(text):
    return bool(UNUSABLE.search(text))


def ps_baseline_clean(text):
    if UNUSABLE.search(text):
        return None
    t = TAG.sub(' ', text)
    t = BRACE.sub(' ', t)
    t = t.replace('--', ' ')
    t = re.sub(r'\s+', ' ', t).strip()
    return t or None


def pipeline_clean(text):
    if UNUSABLE.search(text):
        return None
    t = TAG.sub(' ', text)
    t = WORD_BRACE.sub(lambda m: m.group(2).strip() if LATIN.search(m.group(2)) else m.group(1), t)
    t = BRACE.sub(' ', t)
    t = t.replace('--', ' ')
    t = re.sub(r'\s+', ' ', t).strip()
    return t or None
