"""Meaning verdict for dev-R planted spans: did the system read the planted surface with the planted MEANING?

dev-R plants surfaces whose reading hangs on context (`eval/data/devr/catalogue.json`: `5m` minutes vs metres, `Dr` doctor /
drive / debit, `11/12` marks vs date vs BP ...). The strict verdict asks for one of Gemma's readings word for word; this one asks
only whether the meaning came through, so it does not reward copying Gemma's wording:

  1. the system's reading of the span is cut out of its output (token alignment, input -> output, difflib),
  2. it must match the meaning's `expect` regex and not its `avoid` regex (the same regexes the gold went through, G4),
     When the cut misses `expect`, the cut is retried over the surface plus the next one or two input words: a reading
     often reuses a unit word that was already written after the span (`1:10 மணி நேரம்` -> `ஒரு மணி பத்து நிமிடம்`),
     and the aligner then leaves that word outside the cut. The expect must then hit a word the system wrote, not the
     carried-over unit word itself.
  3. for a fact with a gold value, the code value check (`eval.generator.readings.reading_problem`) must find no problem.

    python -m eval.scoring.devr_meaning RUN_DIR [RUN_DIR ...]    # per system x meaning table from joined.jsonl (or trace_*.jsonl)

`oracle` (the gold spoken text) is the control: it should be near 100, and every miss of it is a flaw of this verdict.
"""
from __future__ import annotations

import collections
import difflib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

from shared.paths import EVAL_DATA

PUNCT = ".,;:!?()[]{}\"'“”‘’।|"


@lru_cache(maxsize=1)
def catalogue():
    return json.loads((EVAL_DATA / "devr" / "catalogue.json").read_text(encoding="utf-8"))["meanings"]


@lru_cache(maxsize=1)
def rows():
    return {r["id"]: r for r in map(json.loads, open(EVAL_DATA / "devr" / "final.jsonl", encoding="utf-8"))}


def _toks(s):
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", s)]


def _key(w):
    return w.strip(PUNCT).lower()


def span_text(inp: str, out: str, surface: str, occurrence: int = 0) -> str | None:
    """the output words that stand where `surface` stands in the input, or None if the surface is not in the input.
    Input words that come through unchanged anchor the cut; the changed block that holds the surface is the reading."""
    start = -1
    for _ in range(occurrence + 1):
        start = inp.find(surface, start + 1)
        if start < 0: return None
    end = start + len(surface)
    ti, to = _toks(inp), _toks(out)
    hit = [k for k, (_, a, b) in enumerate(ti) if a < end and b > start]
    if not hit: return None
    i0, i1 = hit[0], hit[-1] + 1
    sm = difflib.SequenceMatcher(None, [_key(w) for w, _, _ in ti], [_key(w) for w, _, _ in to], autojunk=False)
    o0 = o1 = None
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if (a1 <= i0 or a0 >= i1) and not (tag == "insert" and a0 == i0 == a1):
            continue                                                   # pure insertion right at the span start belongs to it
        if tag == "equal":                                             # unchanged input words inside the span: keep their share
            b0, b1 = b0 + max(0, i0 - a0), b1 - max(0, a1 - i1)
        o0 = b0 if o0 is None else min(o0, b0); o1 = b1 if o1 is None else max(o1, b1)
    if o0 is None or o1 <= o0: return ""
    return " ".join(w for w, _, _ in to[o0:o1])


def _gold_span(row, surface):
    for s in (row.get("facts") or []) + (row.get("others") or []):
        if s.get("surface") == surface: return s
    for s in (row.get("facts") or []) + (row.get("others") or []):
        if surface in s.get("surface", "") or s.get("surface", "") in surface: return s
    return None


_TA_CASE = ("இலிருந்து", "லிருந்து", "க்குள்ள", "க்குள்", "உக்கு", "க்கு", "இல்", "ல்", "ல", "ஐ", "ஆம்", "ஆவது", "ஆன", "ஆக")


def _variants(said):
    """the reading as cut, with hyphens and Tamil / Hindi endings glued to its last word split off (ஐம்பதில் -> ஐம்பது,
    பத்து-ல -> பத்து): the value parser reads bare number words"""
    base = re.sub(r"(?<=\w)-(?=\w)", " ", said)
    out = [said, base]
    ws = base.split()
    if ws:
        last = ws[-1].strip(PUNCT)
        for e in _TA_CASE:
            if last.endswith(e) and len(last) > len(e) + 1:
                stem = last[: -len(e)]
                out += [" ".join(ws[:-1] + [x]) for x in (stem, stem + "ு", stem + "்", stem + "ம்")]
        out.append(" ".join(ws[:-1]))
    return out


def _sandhi(s):
    """Tamil number words fuse with ஆயிரம் (மூவாயிரம், பத்தாயிரம்): let a catalogue regex that names ஆயிரம் see it"""
    return s.replace("ாயிர", " ஆயிர")


def _extended(text, surface):
    """the surface followed by its next one and two input words"""
    k = text.find(surface)
    rest = text[k + len(surface):].split()
    return [surface + " " + " ".join(rest[:n]) for n in (1, 2) if len(rest) >= n and text.find(surface + " " + " ".join(rest[:n])) == k]


def verdict(row, planted, out) -> tuple[bool, str]:
    """(ok, why) for one planted item of one reply"""
    from eval.generator.readings import reading_problem
    m = catalogue().get(planted["meaning"]) or {}
    said = span_text(row["text"], out, planted["surface"])
    if said is None: return False, "surface_not_in_input"
    if not said: return False, "dropped"
    if re.search(r"[0-9०-९௦-௯]", said): return False, f"digits_left:{said}"
    if m.get("expect") and not re.search(m["expect"], _sandhi(said), re.IGNORECASE):
        for longer in _extended(row["text"], planted["surface"]):
            alt = span_text(row["text"], out, longer)
            carried = {_key(w) for w in longer[len(planted["surface"]):].split()}
            new = " ".join(w for w in (alt or "").split() if _key(w) not in carried)   # the expect must hit a word the system wrote
            if new and re.search(m["expect"], new, re.IGNORECASE) and not re.search(r"[0-9०-९௦-௯]", alt): said = alt; break
        else:
            return False, f"no_expect:{said}"
    if m.get("avoid") and re.search(m["avoid"], said, re.IGNORECASE): return False, f"avoid:{said}"
    g = _gold_span(row, planted["surface"])
    if g and g.get("value") and all(reading_problem(g, v) for v in _variants(said)):
        return False, f"value:{reading_problem(g, said)}:{said}"
    return True, said


def score_texts(texts: dict[str, str]):
    """{id: output} -> list of (id, meaning, family, decisions, ok, why) over every planted item of those replies"""
    out = []
    for i, text in texts.items():
        r = rows().get(i)
        if not r: continue
        for p in r.get("planted") or []:
            ok, why = verdict(r, p, text)
            out.append((i, p["meaning"], p["family"], tuple(sorted(p.get("decisions") or {})), ok, why))
    return out


def _texts(run: Path):
    """{system: {id: output}} from a holy-bench run (joined.jsonl, else trace_*.jsonl), plus the oracle"""
    T = collections.defaultdict(dict)
    if (run / "joined.jsonl").exists():
        with open(run / "joined.jsonl", encoding="utf-8") as handle:
            for l in handle:
                j = json.loads(l); T[j["system"]][j["id"]] = j["output"]; T["oracle"][j["id"]] = j.get("oracle") or ""
    else:
        for p in run.glob("trace_*.jsonl"):
            with open(p, encoding="utf-8") as handle:
                for l in handle:
                    j = json.loads(l); T[p.stem[6:]][j["id"]] = j["output"]
        if (run / "items.json").exists():
            with open(run / "items.json", encoding="utf-8") as handle:
                for it in json.load(handle)["items"]: T["oracle"][it["id"]] = it.get("oracle") or ""
    return T


def report(runs):
    res = {}
    for run in map(Path, runs):
        for s, texts in _texts(run).items(): res[f"{run.name}:{s}" if len(runs) > 1 else s] = score_texts(texts)
    systems = sorted(res)
    meanings = sorted({m for v in res.values() for _, m, *_ in v})
    pct = lambda v: f"{100 * sum(x[4] for x in v) / len(v):.1f}" if v else "—"
    lines = ["| meaning | n | " + " | ".join(systems) + " |", "|---|---|" + "---|" * len(systems)]
    for m in meanings:
        n = len([x for x in res[systems[0]] if x[1] == m])
        lines.append(f"| {m} | {n} | " + " | ".join(pct([x for x in res[s] if x[1] == m]) for s in systems) + " |")
    lines.append("| **all** | " + str(len(res[systems[0]])) + " | " + " | ".join(f"**{pct(res[s])}**" for s in systems) + " |")
    for pair in ("hi-en", "ta-en"):
        lines.append(f"| {pair} | {len([x for x in res[systems[0]] if pair in x[0]])} | "
                     + " | ".join(pct([x for x in res[s] if pair in x[0]]) for s in systems) + " |")
    return "\n".join(lines), res


if __name__ == "__main__":
    table, res = report(sys.argv[1:])
    print(table)
