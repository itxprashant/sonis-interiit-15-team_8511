"""Second (Latin-English) transcript for the hi/ta OmniVoice targets from Vaani and IndicVoices (CPU, ~10 min).

  python -m src.training.data.alt_text [--limit_files N]      -> shared/alt_text/alt_hi_ta.parquet + report.txt

Wherever a dataset annotates English words in both scripts, training draws the native-script or the Latin-English
transcript with p = 0.5 each time a clip is used (same scheme as Bhojpuri).
  vaani        raw `transcript`: "शॉपिंग {shopping}" (native word, then Vaani's English spelling in braces); the
               census cleaning deleted the braces.
  indicvoices  `unsanitized_normalized`: "मैम [ma'am]"; square brackets ALSO hold noise / event tags ([breathing],
               [inhaling], [persistent-noise-end], [uhh]). The census text is the `text` column, which has neither.
A bracket/brace is taken as the English spelling of the word before it only if: it directly follows a word in the
native script (Devanagari / Tamil), its content has Latin letters, it is not a tag, and its first sound is compatible
with the native word's first letter.
Tags (IndicVoices): a content is a tag if it is in the fixed list, or appears in brackets in THIS clip's
`unsanitized_verbatim` (which carries the tags but not the English spellings), or appears in brackets in
`unsanitized_verbatim` >= 3 times over the files read, or stands alone (not after a native word) in >= 20 % of its
>= 5 uses.
First-sound check: the English word's first sound class (k/g, ch/j, t/d, p/f/b/v/w, m, n, s/sh, h, r, l, y/vowel)
must be compatible with the native word's first letter's class; a mismatch rejects that annotation. Errs towards
rejecting: a rejected annotation keeps the native word.
Check, per clip: the annotated transcript with every annotation and tag removed must equal the census training text
word for word (NFC, tags and punctuation removed, whitespace collapsed). Clips that fail keep their native text only.
Output columns: clip_id, dataset, lang, text_alt (the Latin-English form, cleaned like the census text), n_eng, duration.
"""
import argparse
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from include.seeding import seed_everything
from src.training import settings as S

DATA = S.DATA_DIR
OUT = S.SHARED / "alt_text"
NATIVE = re.compile(r"[ऀ-ॿ஀-௿]")
LATIN = re.compile(r"[A-Za-z]")
TAG_RE = re.compile(r"<[^>]*>|\[[^\]]*\]|\{[^}]*\}")
BRACKET = re.compile(r"\[([^\]]*)\]|<([^>]*)>")
PUNCT = re.compile(r"[\.,!?;:\"'।॥|()\-–—…]")
FIXED_TAGS = {"breathing", "uhh", "umm", "uh", "um", "hmm", "hm", "ah", "aah", "noise", "laugh", "laughter", "cough",
              "unintelligible", "inaudible", "static", "static_noise", "music", "horn", "silence", "overlap",
              "babble", "click", "sneeze", "throat", "lip smack", "beep", "ring", "bell", "background", "pause",
              "inhaling", "exhaling", "stammers", "stammer", "persistent-noise-start", "persistent-noise-end",
              "bird_squawk", "talking", "tsk", "swallowing", "lip_smack", "sigh", "crying", "whistle", "applause"}
ANNOT = {"vaani": re.compile(r"(\S+)\s*\{([^}]*)\}"), "indicvoices": re.compile(r"(\S+)\s*\[([^\]]*)\]")}
RAW_COL = {"vaani": "transcript", "indicvoices": "unsanitized_normalized"}

# first-sound classes
DEVA = {**{c: "K" for c in "कखक़ख़"}, **{c: "G" for c in "गघग़"}, **{c: "C" for c in "चछ"}, **{c: "J" for c in "जझज़"},
        **{c: "T" for c in "टठतथ"}, **{c: "D" for c in "डढदधड़ढ़"}, **{c: "P" for c in "पफफ़बभवव़"}, "म": "M",
        **{c: "N" for c in "नणञङ"}, **{c: "S" for c in "सशष"}, "ह": "H", "र": "R", "ल": "L", "य": "Y",
        **{c: "V" for c in "अआइईउऊऋएऐओऔऑऍ"}}
TAML = {"க": "KG", "ங": "N", "ச": "CJS", "ஞ": "N", "ட": "TD", "ண": "N", "த": "TD", "ந": "N", "ப": "P", "ம": "M",
        "ய": "Y", "ர": "R", "ல": "L", "வ": "P", "ழ": "L", "ள": "L", "ற": "R", "ன": "N", "ஜ": "J", "ஷ": "S",
        "ஸ": "S", "ஹ": "H", **{c: "V" for c in "அஆஇஈஉஊஎஏஐஒஓஔ"}}
COMPAT = {"K": "KGC", "G": "GKJ", "C": "CJSK", "J": "JCGY", "T": "TD", "D": "DT", "P": "P", "M": "M", "N": "N",
          "S": "SCJ", "H": "HV", "R": "R", "L": "L", "Y": "YVJ", "V": "VYH"}


def latin_class(w):
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return ""
    if w.startswith(("ch", "cz")):
        return "C"
    if w.startswith(("sh", "sch")):
        return "S"
    if w.startswith("ph") or w[0] in "pfbvw":
        return "P"
    if w[0] == "c":
        return "S" if len(w) > 1 and w[1] in "eiy" else "K"
    if w[0] == "x":
        return "V"                                   # "x-ray" = eks
    if w[0] == "q":
        return "K"
    if w[0] == "z":
        return "J"
    if w[0] in "aeiou":
        return "V" if not w.startswith(("u", "eu")) else "VY"   # "unit" = yu
    return {"k": "K", "g": "G", "j": "J", "t": "T", "d": "D", "m": "M", "n": "N", "s": "S", "h": "H", "r": "R",
            "l": "L", "y": "Y"}.get(w[0], "")


def native_class(w):
    w = unicodedata.normalize("NFC", w)
    for ch in w:
        if ch in DEVA:
            return DEVA[ch]
        if ch in TAML:
            return TAML[ch]
    return ""


def sound_ok(native_word, eng):
    n, e = native_class(native_word), latin_class(eng.split()[0] if eng.split() else eng)
    if not n or not e:
        return False
    allowed = set("".join(COMPAT.get(c, c) for c in n))
    return any(c in allowed for c in e)


def norm(t):
    t = unicodedata.normalize("NFC", str(t or ""))
    t = TAG_RE.sub(" ", t).replace("--", " ")
    return " ".join(PUNCT.sub(" ", t).split())


def clean(t):
    """The census cleaning of the kept text: markup removed, whitespace collapsed."""
    t = TAG_RE.sub(" ", t).replace("--", " ")
    return " ".join(t.split())


def raw_texts(df, cols):
    """clip rows -> {col: raw text} read from each parquet (text columns only, no audio)."""
    out = {}
    for p, g in df.groupby("parquet"):
        pf = pq.ParquetFile(DATA / p)
        starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
        have = [c for c in cols if c in pf.schema_arrow.names]
        tab = pf.read(columns=have)
        vals = {c: tab.column(c).to_pylist() for c in have}
        for cid, rg, i in zip(g.clip_id, g.rg, g.idx):
            j = int(starts[int(rg)] + int(i))
            out[cid] = {c: vals[c][j] for c in have}
    return out


def brackets(t):
    return {(a or b).strip().lower() for a, b in BRACKET.findall(str(t or ""))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit-files", "--limit_files", type=int, default=0, help="smoke: only this many parquet files per dataset")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_everything(a.seed)
    omni = pd.read_parquet(S.SHARED / "manifests" / "omni.parquet")
    omni = omni[omni.dataset.isin(list(ANNOT)) & omni.lang.isin(["hi", "ta"])]
    if a.limit_files:
        keep = omni.groupby("dataset").parquet.apply(lambda s: sorted(s.unique())[: a.limit_files]).explode()
        omni = omni[omni.parquet.isin(set(keep))]
    rep, rows = [], []
    for ds, g in omni.groupby("dataset"):
        cols = [RAW_COL[ds]] + (["unsanitized_verbatim"] if ds == "indicvoices" else [])
        raw = raw_texts(g, cols)
        pat = ANNOT[ds]
        tags = set(FIXED_TAGS)
        if ds == "indicvoices":
            tot, alone, verb = Counter(), Counter(), Counter()
            for d in raw.values():
                for m in re.finditer(r"(\S*)\s*\[([^\]]*)\]", str(d.get(RAW_COL[ds]) or "")):
                    c = m.group(2).strip().lower()
                    tot[c] += 1
                    if not NATIVE.search(m.group(1) or ""):
                        alone[c] += 1
                for c in brackets(d.get("unsanitized_verbatim")):
                    verb[c] += 1
            learned_alone = {c for c, n in tot.items() if n >= 5 and alone[c] / n >= 0.2}
            learned_verb = {c for c, n in verb.items() if n >= 3}
            tags |= learned_alone | learned_verb
            rep.append(f"[{ds}] bracket contents in {RAW_COL[ds]}: {len(tot)} distinct; tags learned: standalone "
                       f"{len(learned_alone)}, from unsanitized_verbatim (>= 3) {len(learned_verb)}; top 40 verbatim "
                       f"contents: " + ", ".join(f"{c}={n}" for c, n in verb.most_common(40)))
            cand = [f"{c}={n}" for c, n in tot.most_common(400) if c not in tags][:40]
            rep.append(f"[{ds}] top 40 contents of {RAW_COL[ds]} that are NOT tags (English candidates): "
                       + ", ".join(cand))
        stats = Counter()
        fails, sound_rej = [], Counter()
        for r in g.itertuples():
            d = raw.get(r.clip_id) or {}
            t = d.get(RAW_COL[ds])
            if not t:
                stats["no_raw"] += 1
                continue
            clip_tags = brackets(d.get("unsanitized_verbatim")) if ds == "indicvoices" else set()
            n_eng = 0

            def eng(m):
                prev, c = m.group(1), m.group(2).strip()
                if not (NATIVE.search(prev) and LATIN.search(c)):
                    return False
                if c.lower() in tags or c.lower() in clip_tags:
                    return False
                if not sound_ok(prev, c):
                    sound_rej[f"{prev} [{c}]"] += 1
                    return False
                return True

            def to_native(m):
                return m.group(1) if eng(m) else m.group(0)

            def to_latin(m):
                nonlocal n_eng
                if eng(m):
                    n_eng += 1
                    return m.group(2).strip()
                return m.group(0)
            native = clean(pat.sub(to_native, t))
            alt = clean(pat.sub(to_latin, t))
            if n_eng == 0:
                stats[(r.lang, "no_english")] += 1
                continue
            if norm(native) != norm(r.text):
                stats[(r.lang, "check_failed")] += 1
                if len(fails) < 12:
                    fails.append(f"  {r.clip_id}\n    train: {r.text}\n    raw  : {t}")
                continue
            stats[(r.lang, "accepted")] += 1
            rows.append({"clip_id": r.clip_id, "dataset": ds, "lang": r.lang, "text_alt": alt, "n_eng": n_eng,
                         "duration": r.duration})
        for lang in ["hi", "ta"]:
            n = (g.lang == lang).sum()
            acc, fl, ne = stats[(lang, "accepted")], stats[(lang, "check_failed")], stats[(lang, "no_english")]
            h = g[(g.lang == lang)].duration.sum() / 3600
            rep.append(f"[{ds} {lang}] {n} clips ({h:.1f} h): with an accepted English annotation {acc + fl} "
                       f"({(acc + fl) / max(n, 1):.1%}); accepted {acc} ({acc / max(n, 1):.1%} of clips); check failed "
                       f"{fl} ({fl / max(acc + fl, 1):.1%} of annotated); none {ne}; no raw text {stats['no_raw']}")
        rep.append(f"[{ds}] annotations rejected by the first-sound check: {sum(sound_rej.values())} "
                   f"({len(sound_rej)} distinct); top 40: " + ", ".join(f"{k}={v}" for k, v in sound_rej.most_common(40)))
        rep.append(f"[{ds}] first check failures:\n" + "\n".join(fails))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "alt_hi_ta_smoke" if a.limit_files else "alt_hi_ta"
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    if len(df):
        ex = df.sample(n=min(30, len(df)), random_state=1)
        txt = omni.set_index("clip_id").text
        rep.append("random accepted examples (train text -> alt):\n" + "\n".join(
            f"  [{r.dataset} {r.lang}] {txt[r.clip_id]}\n      -> {r.text_alt}" for r in ex.itertuples()))
        allw = Counter(w for t in df.text_alt for w in t.split() if LATIN.search(w))
        rep.append("top 60 Latin words in the accepted alt texts: " + ", ".join(f"{w}={n}" for w, n in allw.most_common(60)))
        rep.append(f"TOTAL accepted {len(df)} clips, {df.duration.sum() / 3600:.1f} h; English words replaced: "
                   f"{df.n_eng.sum()}")
    msg = "\n".join(rep)
    print(msg)
    (OUT / f"{name}_report.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
