#!/usr/bin/env python3
"""Scoring manifest for the native Kathbath clips. Each clip is listed with
  k0               its true transcript (the speaker read it, so it is correct speech)
  k1 / k3          1 or 3 random PS-contrast errors in the text
  t_<type>         1 error of one contrast type (aspiration, place, length, nasal, gemination)
A good scorer gives the true text the higher score. Seed 0. Writes data/scoring_manifest.csv.
"""
import random

import pandas as pd

from common import CONTRAST_TYPES, corrupt

man = pd.read_csv("data/manifest.csv", dtype=str).fillna("")
rng = random.Random(0)
rows = []
for r in man.itertuples(index=False):
    base = {"audio_path": r.audio_path, "language": r.language, "target_word": "",
            "contrast": "", "src": r.clip_id}
    rows.append({**base, "clip_id": f"{r.clip_id}__k0", "text": r.text, "variant": "k0", "edit_types": ""})
    for k in (1, 3):
        t, n, types = corrupt(r.text, r.language, k, rng)
        if n == k:
            rows.append({**base, "clip_id": f"{r.clip_id}__k{k}", "text": t, "variant": f"k{k}",
                         "edit_types": " ".join(types)})
    for typ in CONTRAST_TYPES:
        t, n, _ = corrupt(r.text, r.language, 1, rng, only_type=typ)
        if n == 1:                                   # Tamil script has no aspiration / nasal signs
            rows.append({**base, "clip_id": f"{r.clip_id}__t_{typ}", "text": t,
                         "variant": f"t_{typ}", "edit_types": typ})
out = pd.DataFrame(rows)
out.to_csv("data/scoring_manifest.csv", index=False)
print(len(out), "rows;", out.groupby(["language", "variant"]).size().unstack(fill_value=0).to_string())
