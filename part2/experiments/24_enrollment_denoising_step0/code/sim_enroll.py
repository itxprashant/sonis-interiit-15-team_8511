"""Speaker similarity between each ORIGINAL enrollment and its DENOISED version (DeepFilterNet3, full suppression), with the
project's metric (scoring.models.Speaker.sim: ECAPA cosine, WavLM-SV cosine). For scale, the same metrics between DIFFERENT
speakers (original vs original, same gender and different gender).   -> results/enroll_pair_sim.csv, cross_speaker.csv"""
import csv
import itertools
import json
import os
from pathlib import Path

from scoring.models import Speaker

DE = Path(os.environ["DE"])
items = []
for f in sorted((DE / "work" / "shards").glob("shard_*.json")):
    items += json.loads(f.read_text(encoding="utf-8"))
enr = {}
for it in items:
    enr.setdefault(it["speaker"], (it["enroll"], it["enroll_clean"], it["gender"], it["src"]))
spk = Speaker(wavlm=True, ecapa=True)
rows = []
for s, (orig, clean, g, src) in sorted(enr.items()):
    e, w = spk.sim(orig, clean)
    rows.append({"speaker": s, "gender": g, "src": src, "ecapa": round(e, 5), "wavlm_sv": round(w, 5)})
    print(f"{s:20s} ECAPA {e:.4f}  WavLM-SV {w:.4f}", flush=True)
with open(DE / "results" / "enroll_pair_sim.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
cross = []
for (a, (oa, _, ga, _)), (b, (ob, _, gb, _)) in itertools.combinations(sorted(enr.items()), 2):
    e, w = spk.sim(oa, ob)
    cross.append({"a": a, "b": b, "same_gender": ga == gb, "ecapa": round(e, 5), "wavlm_sv": round(w, 5)})
with open(DE / "results" / "cross_speaker.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, list(cross[0]))
    wr.writeheader()
    wr.writerows(cross)
print(f"done: {len(rows)} pairs, {len(cross)} cross-speaker pairs", flush=True)
