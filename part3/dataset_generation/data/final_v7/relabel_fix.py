"""Deterministic relabel fixes over the merged training set for the homograph audit's mislabels (eval/experiments/homograph_audit/README.md).

    python -m dataset_generation.data.final_v7.relabel_fix IN.jsonl OUT.jsonl [--stats STATS.md]

A Hindi word spelled like an English word or an acronym was sometimes tagged a fact class (`Tab tak` SHORT, `abhi` NAME, `maa` NAME),
which teaches the tagger to expand or spell a Hindi word. Rules (no model, no new text; a row is changed in place, `relabel_fix` lists what):

- tab: a non-PLAIN `tab` (SHORT / LETTERS / DATETIME ...) followed by a Hindi function word (tak, toh, to, bhi, ke, kya ...) or by nothing
  numeric becomes PLAIN hi. `Tab. 500 mg`, `1/2 tab`, `Tab 3` (a dose, a number before / after, a dotted form) stay SHORT. A PLAIN `tab` tagged en
  in a hi-en row with the same Hindi follower becomes hi.
- aap: LETTERS / NAME / ID on `aap` / `Aap` (not the capitals AAP, the party) or on `AAP` in an all-caps row beside Hindi grammar words -> PLAIN hi.
- maa: a one-token NAME / LETTERS / ID span `maa` / `Maa` (mother) -> PLAIN hi; `MAA` (the Chennai airport code), `Maa Sarasvati` (multi-token NAME) stay.
- abhi: a NAME `abhi` (now) -> PLAIN hi when lower-case, or capitalised / all-caps with a Hindi grammar word or a number next to it and no
  title before or name after; a capitalised `Abhi` with a title before it, a NAME token next to it or `ji` / `bhai` / `kumar` after it stays NAME.

Also writes a language-consistency report for the audit's top homographs (counts of lang labels per word and per sense cue) to the stats file.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

PUNCT = ".,;:!?()[]\"'।"
HI_FOLLOW = {"tak", "tk", "toh", "to", "bhi", "ke", "kya", "hum", "hi", "main", "mai", "aap", "aapka", "aapko", "mujhe", "maine", "milte", "milenge", "aata", "aaunga",
             "aayega", "karenge", "karna", "kar", "ruko", "rukiye", "bataunga", "batayenge", "chalega", "hoga", "hogi", "milega", "tab", "se", "ko", "ne", "jab", "wapas",
             "phir", "fir", "nahi", "nhi", "aur", "lekin", "magar", "dekhte", "dekhenge", "milegi", "bolenge", "bolunga", "denge", "dunga", "lenge", "jayenge", "jaunga", "rahega", "rahenge", "dekhiye", "full", "sab", "ye", "yeh", "wo", "woh", "kuch", "intezaar", "intezar",
             "तक", "तो", "भी", "के", "क्या", "हम", "मैं", "आप", "मुझे", "तब"}
HI_GRAMMAR = HI_FOLLOW | {"hai", "hain", "ho", "hoon", "tha", "thi", "the", "ka", "ki", "mein", "me", "pe", "par", "kro", "karo", "kijiye", "karein", "chahiye", "ab", "abhi"}
TITLES = {"mr", "mrs", "ms", "dr", "shri", "smt", "prof", "sri", "श्री", "श्रीमती", "डॉ"}
NAME_AFTER = {"ji", "bhai", "kumar", "sharma", "singh", "verma", "gupta", "didi", "sir", "madam"}
DOSE_AFTER = re.compile(r"^(\d|[½¼¾⅓⅔]|mg$|ml$|gm$|mcg$)")
HOMOGRAPHS = ["to", "me", "hi", "do", "main", "tab", "pass", "door", "so", "bas", "mat", "log", "the", "us", "par", "is", "number", "sir", "than", "ipo", "ur", "per", "en"]


def w(tok):
    return tok.strip(PUNCT).lower()


def raw(tok):
    return tok.strip(PUNCT)


def _span_of(row, i):
    return next((s for s in row["spans"] if s["i"] <= i < s["j"]), None)


def _make_plain(row, i, lang):
    """token i leaves its span and becomes PLAIN `lang`; a multi-token span keeps its other tokens, split around i"""
    sp = _span_of(row, i)
    if sp is not None:
        new = []
        for a, b in ((sp["i"], i), (i + 1, sp["j"])):
            if a < b: new.append(dict(sp, i=a, j=b))
        row["spans"] = sorted([s for s in row["spans"] if s is not sp] + new, key=lambda s: (s["i"], s["j"]))
    row["tags"][i] = "PLAIN"
    row["langs"][i] = lang
    return row


def _all_caps_row(row):
    """an all-caps Latin reply (no Devanagari / Tamil token): there a capital `AAP` / `ABHI` may be a Hindi word"""
    if any(re.search("[ऀ-ॿ஀-௿]", t) for t in row["tokens"]): return False
    letters = [t for t in row["tokens"] if re.search("[A-Za-z]", t)]
    return len(letters) >= 3 and sum(t.upper() == t for t in letters) / len(letters) > 0.8


def _next(row, i):
    return row["tokens"][i + 1] if i + 1 < len(row["tokens"]) else ""


def _prev(row, i):
    return row["tokens"][i - 1] if i else ""


def fix_tab(row):
    out = []
    if row["pair"] != "hi-en": return out
    for i, t in enumerate(row["tokens"]):
        if w(t) != "tab" or t.rstrip(",;:!?)").endswith(".") and not t.endswith("..."): continue
        nxt, prv = w(_next(row, i)), w(_prev(row, i))
        hindi_follow = nxt in HI_FOLLOW and not DOSE_AFTER.match(nxt)
        if not hindi_follow: continue
        if re.match(r"[\d½¼¾⅓⅔]", prv) or prv in ("syp", "inj", "cap"): continue         # `1/2 tab`, `Syp tab`: a tablet
        if row["tags"][i] != "PLAIN":
            _make_plain(row, i, "hi"); out.append("tab_to_plain_hi")
        elif row["langs"][i] != "hi":
            row["langs"][i] = "hi"; out.append("tab_lang_hi")
    return out


def fix_aap(row):
    out = []
    caps = _all_caps_row(row)
    for i, t in enumerate(row["tokens"]):
        if w(t) != "aap" or row["tags"][i] not in ("LETTERS", "NAME", "ID"): continue
        r = raw(t)
        if r == "AAP" and not (caps and (w(_next(row, i)) in HI_GRAMMAR or w(_prev(row, i)) in HI_GRAMMAR)): continue    # the party
        _make_plain(row, i, "hi"); out.append("aap_to_plain_hi")
    return out


def fix_maa(row):
    out = []
    for i, t in enumerate(row["tokens"]):
        if w(t) != "maa" or row["tags"][i] not in ("LETTERS", "NAME", "ID") or raw(t) == "MAA": continue
        sp = _span_of(row, i)
        if sp is not None and sp["j"] - sp["i"] > 1: continue                                  # `Maa Sarasvati`
        _make_plain(row, i, "hi"); out.append("maa_to_plain_hi")
    return out


def fix_abhi(row):
    out = []
    for i, t in enumerate(row["tokens"]):
        if w(t) != "abhi" or row["tags"][i] != "NAME": continue
        sp = _span_of(row, i)
        if sp is not None and sp["j"] - sp["i"] > 1: continue
        r = raw(t)
        prv, nxt = w(_prev(row, i)), w(_next(row, i))
        person_cue = prv in TITLES or nxt in NAME_AFTER or (i and row["tags"][i - 1] == "NAME") or (i + 1 < len(row["tokens"]) and row["tags"][i + 1] == "NAME")
        function_cue = nxt in HI_GRAMMAR or bool(re.match(r"[\d₹]", nxt)) or prv in HI_GRAMMAR or (i == 0 and bool(nxt))
        if r == "abhi" or (function_cue and not person_cue):
            _make_plain(row, i, "hi"); out.append("abhi_to_plain_hi" + ("_lower" if r == "abhi" else "_cue"))
        else:
            out.append("abhi_kept_name")
    return out


FIXES = [fix_tab, fix_aap, fix_maa, fix_abhi]


def fix_row(row):
    """-> (row, [fix names]); the row is returned unchanged (same object) when nothing applied"""
    import copy
    r = copy.deepcopy(row)
    done = []
    for f in FIXES: done += f(r)
    changed = [d for d in done if not d.endswith("kept_name")]
    if not changed: return row, done
    r["relabel_fix"] = sorted(set(changed))
    return r, done


def lang_report(rows, words=HOMOGRAPHS):
    """per homograph: PLAIN lang counts by pair, and the lang the neighbour-sense heuristic (±2 PLAIN neighbours' majority) suggests vs the label"""
    tab = {x: collections.Counter() for x in words}
    ctx = {x: collections.Counter() for x in words}
    for r in rows:
        T, L, G = r["tokens"], r["langs"], r["tags"]
        for i, t in enumerate(T):
            x = w(t)
            if x not in tab or G[i] != "PLAIN" or not t[:1].isalpha() or not t.isascii(): continue
            tab[x][(r["pair"], L[i])] += 1
            near = [L[j] for j in range(max(0, i - 2), min(len(T), i + 3)) if j != i and G[j] == "PLAIN"]
            c = collections.Counter(near).most_common(1)
            if c and c[0][0] != "en": ctx[x]["agrees_with_native_neighbours" if L[i] == c[0][0] else "en_beside_native_neighbours"] += 1
    return tab, ctx


def write_stats(path, cnt, examples, tab, ctx, n_rows, n_changed):
    L = ["# relabel_fix stats", "", f"rows {n_rows:,}; rows changed {n_changed:,}", "", "| fix | tokens |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in sorted(cnt.items())]
    L += ["", "## examples (before -> after)", ""]
    for k in sorted(examples):
        L.append(f"### {k}")
        L += [f"- `{a}` -> `{b}`" for a, b in examples[k]]
    L += ["", "## language consistency of the audit's homographs (PLAIN Latin tokens in train)", "",
          "| word | hi-en hi | hi-en en | ta-en ta | ta-en en | en beside native neighbours (hi-en/ta-en) |", "|---|---:|---:|---:|---:|---:|"]
    for x in HOMOGRAPHS:
        c = tab[x]
        L.append(f"| {x} | {c[('hi-en', 'hi')]} | {c[('hi-en', 'en')]} | {c[('ta-en', 'ta')]} | {c[('ta-en', 'en')]} | {ctx[x]['en_beside_native_neighbours']} |")
    L += ["", ("The last column counts tokens labelled en whose two nearest PLAIN neighbours on each side are mostly Hindi / Tamil: candidates for a lang review "
          "(not changed here except `tab`; the sense cannot be decided by code alone). The v7c prompt asks both models to decide by sense.")]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def mark(row):
    return " ".join(f"[{t}]" if g != "PLAIN" else t for t, g in zip(row["tokens"], row["tags"]))[:160]


def run(inp, out, stats):
    cnt, examples, n, changed = collections.Counter(), collections.defaultdict(list), 0, 0
    allrows = []
    with open(out, "w", encoding="utf-8") as f, open(inp, encoding="utf-8") as _fh:
        for line in _fh:
            if not line.strip(): continue
            row = json.loads(line)
            n += 1
            new, done = fix_row(row)
            for d in done: cnt[d] += 1
            if new is not row:
                changed += 1
                for d in new["relabel_fix"]:
                    if len(examples[d]) < 3: examples[d].append((mark(row), mark(new)))
            allrows.append(new)
            f.write(json.dumps(new, ensure_ascii=False, sort_keys=True) + "\n")
    tab, ctx = lang_report(allrows)
    if stats: write_stats(stats, cnt, examples, tab, ctx, n, changed)
    return cnt, examples, n, changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--stats", type=Path, default=None)
    a = ap.parse_args(argv)
    cnt, _ex, n, changed = run(a.inp, a.out, a.stats)
    print(f"{n} rows, {changed} changed: {dict(cnt)}")


if __name__ == "__main__":
    main()
