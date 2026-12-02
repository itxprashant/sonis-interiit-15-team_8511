#!/usr/bin/env python3
"""Word-identification items from real native Hindi speech (Kathbath validation split).

For every word of every transcript, each single PS-contrast edit (the same edit tables the
scorers use: aspiration, retroflex vs dental, vowel length, nasal, gemination) gives a partner
word. An item = (clip, word position, spoken word, partner word, contrast type). The spoken
word is the answer; the scorer must prefer the sentence with it over the sentence with the partner.

  real    = the partner is a real Hindi word: seen >= 2 times in the Kathbath Hindi validation
            transcripts (checked against the audio by Kathbath). A subtitle frequency list was tried
            first and dropped: it lists common misspellings (मे, नही, लीए) as words.
  primary = real items, at most 20 per (spoken, partner) word pair (random, seed 0), so frequent
            function-word pairs such as है/हैं do not dominate. Fixed before any scoring.
Clips used to fit the phoneme model's text-to-phoneme rules (../pronunciation_phoneme_hindi:
first 90 Hindi clips of ../pronunciation_gop_kathbath/data/manifest.csv) are left out.
Writes data/clips.csv and data/items.csv.
"""
import glob
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq

from gop_core import apply_edit, base_text, ortho_edits

PARQ = sorted(glob.glob(str(__import__("pathlib").Path.home()) + "/.cache/huggingface/hub/datasets--ai4bharat--Kathbath/snapshots/"
                        "5b9e92849222026d9141acba4e8434fe816396bf/hindi/valid-*.parquet"))
meta = pd.concat([pq.read_table(f, columns=["fname", "text", "speaker_id", "gender", "duration"]).to_pandas()
                  .assign(shard=i, row=lambda d: range(len(d))) for i, f in enumerate(PARQ)], ignore_index=True)
fit = pd.read_csv("../pronunciation_gop_kathbath/data/manifest.csv")
fit = set(fit[fit.language == "Hindi"].head(90).fname)
clips = meta[~meta.fname.isin(fit) & (meta.text.str.strip() != "")].reset_index(drop=True)
clips["clip"] = clips.fname.str.rsplit(".", n=1).str[0]

def norm(w):
    return base_text(w).replace("़", "")              # both scorers ignore the nukta

kb = Counter(norm(w) for t in meta.text for w in base_text(t).split())
lex = {w for w, n in kb.items() if n >= 2}
CAP = 20

items = []
for c in clips.itertuples():
    for k, w in enumerate(base_text(c.text).split()):
        seen = set()
        for e in ortho_edits(list(w), "Hindi"):
            p = "".join(apply_edit(list(w), e))
            if p == w or norm(p) == norm(w) or (p, e[3]) in seen:
                continue
            seen.add((p, e[3]))
            items.append(dict(clip=c.clip, speaker=c.speaker_id, gender=c.gender, pos=k, spoken=w,
                              partner=p, type=e[3], real=norm(p) in lex))
items = pd.DataFrame(items)
keep = items[items.real].groupby(["spoken", "partner"], group_keys=False).apply(
    lambda g: g.sample(min(len(g), CAP), random_state=0)).index
items["primary"] = items.index.isin(keep)
clips[["clip", "fname", "shard", "row", "text", "speaker_id", "gender", "duration"]].to_csv("data/clips.csv", index=False)
items.to_csv("data/items.csv", index=False)
r = items[items.real]
print(f"clips {len(clips)} ({clips.speaker_id.nunique()} speakers, {clips.duration.sum() / 3600:.1f} h); "
      f"lexicon {len(lex)} words")
print(f"items: all {len(items)} | real-word partner {len(r)} in {r['clip'].nunique()} clips, "
      f"{r.groupby(['spoken', 'partner']).ngroups} distinct word pairs")
p = items[items.primary]
print(f"primary (<= {CAP} per pair): {len(p)} items in {p['clip'].nunique()} clips")
print(pd.DataFrame({"real": r.type.value_counts(), "primary": p.type.value_counts()}).to_string())
print("most frequent real pairs:\n" + r.groupby(["spoken", "partner"]).size().sort_values(ascending=False).head(15).to_string())
