"""The frozen item list and the tag helpers every stage shares.

An item is one eval-set reply: its whitespace words, gold v14 labels (from the eval set's 14-class tags + reading
language), gold facts / others / names, and the gold spoken text (the oracle text).
"""
from __future__ import annotations

import collections

from frontend.common.labels import span_runs
from shared import jsonl
from shared.paths import EVAL_DATA, LABELS_V7, LABELS_V7N

from .config import GOLD, N_ITEMS, SANITIZE, SET, SPLIT
from .store import jdump, jload, log


def gold_labels(row):
    """Ground-truth v14 joint labels per whitespace token (HI / EN / TA, B-MONEY.hi, I-ID.en, ...), used by the decode level
    and to score the tagger. The class comes from the gold spans where a token is in one (facts first, then names, then
    others), because the patches and the class mapping fixed the spans, not the token tags (a merged RANGE, an
    ABBREVIATION tagged PLAIN); elsewhere, and for the reading language, from the eval set's v3e tags."""
    words, text = row["text"].split(), row["text"]
    spans = _word_spans(text, words)
    owner = [None] * len(words)                                   # (span number, class) per token
    gold = [(f, f["cls"]) for f in row["facts"]] + [(n, "NAME") for n in row["names"]] + [(o, o["kind"]) for o in row["others"] if o["kind"] != "PLAIN"]
    for num, (s, cls) in enumerate(gold):
        at = text.find(s["surface"])
        if at < 0: continue
        for i, (a, b) in enumerate(spans):
            if a < at + len(s["surface"]) and b > at and owner[i] is None: owner[i] = (num, cls)
    out, prev = [], None
    for i, (tag, lang) in enumerate(zip(row["tags"], row["langs"])):
        key = owner[i] or (None if tag == "PLAIN" else ("v3e", tag))
        if key is None: out.append(lang.upper()); prev = None; continue
        cont = prev is not None and prev[:2] == key and prev[2] == lang
        out.append(f"{'I' if cont else 'B'}-{key[1]}.{lang}"); prev = (*key, lang)
    return out


def stage_items():
    rows = jsonl.read(EVAL_DATA / SET / "final.jsonl")
    rows = [r for r in rows if SET == "handwritten" or SPLIT == "all" or r["split"] == SPLIT]
    if N_ITEMS:
        seen, keep = collections.Counter(), []
        for r in rows:
            if seen[(r["pair"], r["slice"])] < N_ITEMS: keep.append(r); seen[(r["pair"], r["slice"])] += 1
        rows = keep
    items = []
    for r in rows:
        words = r["text"].split()
        assert r["tokens"] == words and len(r["tags"]) == len(words), f"{r['id']}: tokens / tags out of line with the text"
        items.append({"id": r["id"], "pair": r["pair"], "slice": r["slice"], "split": r["split"], "source": r.get("source"),
                          "trap": r.get("trap"), "text": r["text"], "words": words, "gold_labels": gold_labels(r), "facts": r["facts"],
                          "others": r["others"], "names": r["names"], "oracle": r["normalised"], "flags": r.get("flags", [])})
    jdump({"set": SET, "split": SPLIT, "n": len(items), "items": items}, "items.json")
    jdump(gold_tags(), "labels_decode.json")                      # the decode level's tags and which gold they are (GOLD)
    log(f"items: {len(items)} ({dict(collections.Counter(i['pair'] for i in items))}) from {SET}/{SPLIT}")


def items(level=None):
    """the frozen items. ``level="e2e"`` (the tagger, the transliteration and every e2e frontend) sees the sanitized reply
    when SANITIZE=1 (``raw_text`` keeps the original); the decode level and the baseline always see the reply as written
    (gold labels are aligned to its words; Appendix C feeds the baseline the reply unchanged)."""
    its = jload("items.json")["items"]
    return [sanitized(it) for it in its] if level == "e2e" and SANITIZE else its


def sanitized(it):
    from frontend.common.sanitize import sanitize
    t = sanitize(it["text"])
    return it if t == it["text"] else dict(it, text=t, words=t.split(), raw_text=it["text"])


TAG_SOURCES = ("tagger", "rules")      # e2e labels: labels_tagger.json (bench `tag`) | labels_rules.json (bench `tag rules`)


V7_SETS = {("clean", "validation"): "val", ("clean", "test"): "test", ("devr", None): "devr", ("handwritten", None): "hw"}


def v7_file():
    """the v7 gold overlay of the run's set (eval/data/labels_v7/<set>.jsonl; GOLD=v7n: labels_v7n/, the NAME = any proper noun
    convention); any other set / split is an error"""
    name = V7_SETS.get((SET, SPLIT)) or V7_SETS.get((SET, None))
    folder = LABELS_V7N if GOLD == "v7n" else LABELS_V7
    path = folder / f"{name}.jsonl" if name else folder / f"{SET}-{SPLIT}.jsonl (no v7 gold for this set)"
    if not name or not path.exists():
        raise SystemExit(f"GOLD={GOLD} needs a v7 overlay for SET={SET} SPLIT={SPLIT}: missing {path}")
    return path


def v7_tags(row):
    """one v7 overlay row -> what the trained tagger gives at e2e (``tagger.v7.to_labels``): v16 labels per word (``B-LEAF.lang`` in a
    span, the upper-case language outside), attrs (the span's value where it is not default, else None), attr_p (1.0 where set), conf 1.0"""
    from shared import tags_v7 as T
    words, pair = row["tokens"], row["pair"]
    labs = [T.absolute(T.relative(l, pair), pair).upper() for l in row["langs"]]
    attrs, attr_p = [None] * len(words), [None] * len(words)
    for sp in row["spans"]:
        i, j, leaf, v = sp["i"], sp["j"], sp["leaf"], T.value_of(sp.get("s"))
        lang = T.absolute(T.relative(row["langs"][i], pair), pair)
        for k in range(i, j):
            labs[k] = f"{'B' if k == i else 'I'}-{leaf}.{lang}"
            if v not in ("default", "*") and "|" not in v: attrs[k], attr_p[k] = v, 1.0
    return {"labels": labs, "attrs": attrs, "attr_p": attr_p, "conf": [1.0] * len(words)}


def gold_tags():
    """the decode level's tags, by ``GOLD``: v14 -> the items' ``gold_labels`` (v14 style, no attrs); v7 / v7n -> the v7 / v7n gold overlay in the
    form the final tagger gives at e2e. {gold, labels, attrs, attr_p, conf}, each {id: per word} (None for v14)"""
    if GOLD not in ("v14", "v7", "v7n"): raise SystemExit(f"GOLD={GOLD!r}: use v14, v7 or v7n")
    its = items()
    if GOLD == "v14":
        return {"gold": "v14", "labels": {it["id"]: it["gold_labels"] for it in its}, "attrs": None, "attr_p": None, "conf": None}
    rows = {r["id"]: r for r in jsonl.read(v7_file())}
    out = {"gold": GOLD, "labels": {}, "attrs": {}, "attr_p": {}, "conf": {}}
    for it in its:
        r = rows.get(it["id"])
        if r is None: raise SystemExit(f"GOLD={GOLD}: {it['id']} is not in {v7_file()}")
        assert r["tokens"] == it["words"], f"GOLD={GOLD}: {it['id']}: the v7 row's words differ from the item's whitespace words"
        t = v7_tags(r)
        for k in ("labels", "attrs", "attr_p", "conf"): out[k][it["id"]] = t[k]
    return out


def labels_for(level, source="tagger"):
    """decode -> the gold labels (``gold_tags``: GOLD=v14 | v7); e2e -> the e2e labels of ``source`` (the trained tagger's or the rules-only tagger's)"""
    if level == "decode": return gold_tags()["labels"]
    if level == "e2e": return jload(tag_file(source))["labels"]
    raise SystemExit(f"unknown level {level!r} (decode | e2e)")


def tag_file(source="tagger"):
    if source not in TAG_SOURCES: raise SystemExit(f"unknown tag source {source!r} ({' | '.join(TAG_SOURCES)})")
    return f"labels_{source}.json"


def xlit_file(level, source="tagger"):
    """xlit_<level>.json for the gold or the trained tagger's labels; xlit_e2e_rules.json for the rules-only tagger's"""
    return f"xlit_{level}.json" if source == "tagger" or level == "decode" else f"xlit_{level}_{source}.json"


# ------------------------------------------------------------------------------------------------- spans and tags
def _word_spans(text, words):
    pos, spans = 0, []
    for w in words:
        k = text.find(w, pos); spans.append((k, k + len(w))); pos = k + len(w)
    return spans


def tag_types(it, labels, surface):
    """types of the label runs that overlap a gold span (None if the surface is not in the text)"""
    at = it["text"].find(surface)
    if at < 0: return None
    ws = _word_spans(it["text"], it["words"])
    return [typ for s, e, typ in span_runs(labels) if ws[s][0] < at + len(surface) and ws[e - 1][1] > at]


def tag_ok(cls, types):
    """the tags give the span a run of its class (ID and PHONE count as one: both are read character by character)"""
    if types is None or cls == "PLAIN": return None           # a bare spoken symbol is not a tag target
    return cls in types or (cls in ("ID", "PHONE") and bool({"ID", "PHONE"} & set(types)))
