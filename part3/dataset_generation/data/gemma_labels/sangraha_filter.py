"""Pick good Tamil-script + inline-English sentences from Sangraha verified/tam parquet shards.

Run where the shards are (they are ~360 MB each, one row group, so they cannot be read partially):
  python sangraha_filter.py data-3.parquet data-17.parquet ... --out sangraha_ta.jsonl
Output lines: {text, doc_id, has_num}. clean.py reads this file instead of the shards.
"""
import argparse
import collections
import json
import random
import re
import unicodedata

TAML = re.compile(r"[஀-௿]")
LAT_WORD = re.compile(r"^[^A-Za-z]*[A-Za-z]{2,}")
BOILER = re.compile(r"பரணிடப்பட்டது|மூல முகவரி|©|copyright|posted|comments?\b|share\b|click|subscribe|read more|"
                    r"advertisement|^home\b|next article|previous article|related|tags?:|https?://|www\.|\.com\b|@\w|\|", re.IGNORECASE)
DAYS = re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+\w+\s+\d", re.IGNORECASE)
PER_DOC = 3


def good(s):
    w = s.split()
    if not 6 <= len(w) <= 35: return False
    letters = [c for c in s if c.isalpha()]
    if not letters or sum(bool(TAML.match(c)) for c in letters) < 0.5 * len(letters): return False
    lat = [x for x in w if LAT_WORD.match(x)]
    if not 0.05 <= len(lat) / len(w) <= 0.4: return False
    if not re.search(r"[A-Za-z]{2,}", re.sub(r"\([^)]*\)", " ", s)): return False      # English only as a gloss
    run = best = 0
    for x in w:
        run = run + 1 if LAT_WORD.match(x) else 0; best = max(best, run)
    if best > 6: return False                                                       # a whole English clause
    if BOILER.search(s) or DAYS.search(s) or "\\" in s or re.search(r"\b(Says|Reply|Bible|ERV|Gateway)\b", s): return False
    if re.search(r"\b[A-Z][a-z]{0,3}:|;\s*[A-Z]\b", s): return False                           # citations, "Bri: nils, P;"
    if re.search(r"[À-ɏ]", s) or re.search(r"MOST READ|ALSO READ|READ MORE|^\d{1,2}\s", s): return False   # Turkish/European names (translated news), headers, cut times
    if sum(c.isdigit() for c in s) > 0.3 * len(s.replace(" ", "")): return False
    if re.search(r"(\b\S+\b)(\s+\1){2,}", s) or re.search(r"(.)\1{4,}", s): return False
    return bool(re.search(r"[.!?஀-௿)\"']$", s))                    # False: a cut-off fragment


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("shards", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    seen, out, c = set(), [], collections.Counter()
    for f in a.shards:
        tab = pq.read_table(f, columns=["doc_id", "text"])
        for did, doc in zip(tab.column("doc_id").to_pylist(), tab.column("text").to_pylist()):
            c["docs"] += 1; kept = 0
            doc = (doc or "").replace("\\n", "\n").replace("\\t", "\n").replace("\t", "\n")
            for s in re.split(r"(?<=[.!?])\s+|\n+", doc):
                s = unicodedata.normalize("NFC", s).strip().lstrip("-•*–·> ").strip()
                c["sentences"] += 1
                if not s or not good(s): continue
                key = re.sub(r"[^\w]", "", re.sub(r"\d", "0", s.lower()))
                if key in seen: c["dup"] += 1; continue
                seen.add(key); out.append({"text": s, "doc_id": did, "has_num": bool(re.search(r"\d", s))}); kept += 1
                if kept >= PER_DOC: break
        print(f"{f}: docs {c['docs']} sentences {c['sentences']} kept so far {len(out)}", flush=True)
        del tab
    with open(a.out, "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    n = len(out); print(f"kept {n} ({100 * n / max(c['sentences'], 1):.2f}% of sentences), with a number {100 * sum(r['has_num'] for r in out) / max(n, 1):.0f}%, dups {c['dup']}")
    for r in random.Random(0).sample(out, min(15, n)): print("  -", r["text"][:200])


if __name__ == "__main__":
    main()
