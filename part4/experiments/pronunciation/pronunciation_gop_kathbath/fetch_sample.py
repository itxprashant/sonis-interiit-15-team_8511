#!/usr/bin/env python3
"""Sample Kathbath (ai4bharat/Kathbath, CC-BY-4.0) validation clips for the clip-score baseline.

Per language: 300 clips of 3-25 s, spread over as many speakers as possible (round robin,
alternating gender, seed 0). The train split is never touched. Writes data/<lang>/*.wav and
data/manifest.csv in the Part 4 input format plus speaker_id, gender, duration, fname.
"""
import io
import random
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO, REV = "ai4bharat/Kathbath", "5b9e92849222026d9141acba4e8434fe816396bf"
LANGS = {"hindi": "Hindi", "tamil": "Tamil"}
N_PER_LANG, MIN_S, MAX_S = 300, 3.0, 25.0

rows = []
for cfg, lang in LANGS.items():
    tabs = [pq.read_table(hf_hub_download(REPO, f"{cfg}/valid-0000{i}-of-00002.parquet",
                                          repo_type="dataset", revision=REV))
            for i in range(2)]
    meta = pd.concat([t.drop_columns(["audio_filepath"]).to_pandas().assign(shard=i, row=range(t.num_rows))
                      for i, t in enumerate(tabs)], ignore_index=True)
    print(f"{lang}: {len(meta)} valid clips, {meta.speaker_id.nunique()} speakers, "
          f"duration median {meta.duration.median():.1f}s [{meta.duration.min():.1f}, {meta.duration.max():.1f}]")
    pool = meta[(meta.duration >= MIN_S) & (meta.duration <= MAX_S) & (meta.text.str.strip() != "")]
    rng = random.Random(0)
    by_spk = {}
    for r in pool.sample(frac=1, random_state=0).itertuples():
        by_spk.setdefault((r.gender, r.speaker_id), []).append(r)
    genders = sorted({g for g, _ in by_spk})
    queues = {g: [k for k in by_spk if k[0] == g] for g in genders}
    for q in queues.values():
        rng.shuffle(q)
    chosen, turn = [], 0
    while len(chosen) < N_PER_LANG and any(by_spk[k] for q in queues.values() for k in q):
        g = genders[turn % len(genders)]; turn += 1
        for k in queues[g]:                       # next speaker of this gender with clips left
            if by_spk[k]:
                chosen.append(by_spk[k].pop()); queues[g].remove(k); queues[g].append(k)
                break
    out = Path("data") / lang.lower(); out.mkdir(parents=True, exist_ok=True)
    for r in chosen:
        audio = tabs[r.shard].column("audio_filepath")[r.row].as_py()
        wav, sr = sf.read(io.BytesIO(audio["bytes"]))
        name = f"{lang.lower()}/{r.fname.rsplit('.', 1)[0]}.wav"
        sf.write(Path("data") / name, wav, sr)
        rows.append({"clip_id": f"kb_{lang[:2].lower()}_{r.fname.rsplit('.', 1)[0]}", "audio_path": name,
                     "language": lang, "text": r.text, "reference_audio_path": "",
                     "target_word": "", "contrast": "", "speaker_id": r.speaker_id,
                     "gender": r.gender, "duration": r.duration, "fname": r.fname})
    print(f"  sampled {len(chosen)} clips from {len({r.speaker_id for r in chosen})} speakers")

pd.DataFrame(rows).to_csv("data/manifest.csv", index=False)
