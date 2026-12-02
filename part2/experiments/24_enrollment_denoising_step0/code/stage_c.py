"""Benchmark stage C [omni env, GPU]: the FINAL system (a_gop checkpoint-30000, blend-back 0.75, guidance 3 / 3 / 0.5, long-text
bridge; train/pilots/systems_pilot.json P_G_beta075_g_lf) on every item x arm, then scores each output:
  speaker similarity of the output to the ORIGINAL (noisy) enrollment and to the DENOISED enrollment, each as ECAPA and WavLM-SV
  (scoring.models.Speaker.sim, the project's definition), and Whisper-large-v3 CER (PS normalisation; Bhojpuri: Whisper forced to
  "hi" against the all-Devanagari text, as eval_cbt.stage_score). One row per (item, arm) is appended to results/<shard>.csv
  as soon as it is scored, so a job that hits its walltime loses nothing and a rerun resumes."""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from common import GAP, SR, cer, load24, safe, seed_for
from scoring.models import Speaker, Whisper
from train.pilots.guide import load_model_beta
from train.pilots.longform import long_generate

DE, WORK = Path(os.environ["DE"]), Path(os.environ["WORKD"])
SHARD, MAXSEC = os.environ["SHARD"], float(os.environ.get("MAXSEC", "1e9"))
items = json.loads((DE / "work" / "shards" / f"{SHARD}.json").read_text(encoding="utf-8"))
plan = json.loads((WORK / "plan.json").read_text(encoding="utf-8"))
res_path = DE / "results" / f"{SHARD}.csv"
res_path.parent.mkdir(exist_ok=True)
done = set()
if res_path.exists():
    with open(res_path, encoding="utf-8", newline="") as fh:
        done = {(r["key"], r["arm"]) for r in csv.DictReader(fh)}
todo = [it for it in items if any((it["key"], a) not in done for a in ("noisy", "clean"))]
print(f"stage C: {len(items)} items in shard, {len(done)} rows already done, {len(todo)} items to do", flush=True)
t0 = time.time()
model = load_model_beta(os.environ["CKPT"], 0.75)
model.eval()
asr, spk = Whisper(), Speaker(wavlm=True, ecapa=True)
print(f"models loaded in {time.time() - t0:.0f} s", flush=True)
inf = {"w_text": 3.0, "w_voice": 3.0, "w_donor": 0.5, "donor_frac": 1.0}
(WORK / "anchors").mkdir(exist_ok=True)
(WORK / "gen").mkdir(exist_ok=True)
vcp_cache = {}


def vcp(audio, text):
    if (audio, text) not in vcp_cache:
        vcp_cache[(audio, text)] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
    return vcp_cache[(audio, text)]


FIELDS = ["key", "evalset", "arm", "speaker", "gender", "src", "tgt", "donor", "donor_score", "dur", "cer",
          "ecapa_orig", "wavlm_orig", "ecapa_clean", "wavlm_clean", "hyp", "gen_s", "n_chunks"]
new = not res_path.exists()
fh = open(res_path, "a", encoding="utf-8", newline="")
w = csv.DictWriter(fh, FIELDS)
if new:
    w.writeheader()
n = 0
for it in todo:
    if time.time() - t0 > MAXSEC:
        print(f"MAXSEC reached after {n} items; rerun the shard to continue", flush=True)
        break
    for arm in ("noisy", "clean"):
        if (it["key"], arm) in done:
            continue
        p = plan[f"{arm}|{it['speaker']}|{it['tgt']}"]
        enr = p["enroll"]
        ap = WORK / "anchors" / f"{p['hash']}.wav"
        if not ap.exists():
            parts = []
            for x in p["converted"]:
                parts += [load24(x), GAP]
            sf.write(str(ap), np.concatenate(parts[:-1]), SR, subtype="PCM_16")      # converted donor alone (eval_cbt.anchor_for)
        tg = time.time()
        wav, chunks = long_generate(model, it["text"], it["tgt"], vcp(enr, it["enroll_text"]),
                                    vcp(str(ap), " ".join(t.strip() for t in p["texts"])), inf, seed_for(it["key"]))
        gen_s = time.time() - tg
        op = WORK / "gen" / f"{n}_{arm}.wav"
        sf.write(str(op), np.asarray(wav, dtype=np.float32), SR, subtype="PCM_16")
        if os.environ.get("KEEP_AUDIO"):                     # optional: keep the generated audio for listening
            keep = Path(os.environ["KEEP_AUDIO"]); keep.mkdir(parents=True, exist_ok=True)
            sf.write(str(keep / f"{safe(it['key'])}__{arm}.wav"), np.asarray(wav, dtype=np.float32), SR, subtype="PCM_16")
        hyp = asr(op, "hi" if it["tgt"] == "bho" else it["tgt"])
        ref = it["text_alt"] if it["tgt"] == "bho" else it["text"]
        e_o, w_o = spk.sim(str(op), it["enroll"])
        e_c, w_c = spk.sim(str(op), it["enroll_clean"])
        w.writerow({"key": it["key"], "evalset": it["evalset"], "arm": arm, "speaker": it["speaker"], "gender": it["gender"],
                    "src": it["src"], "tgt": it["tgt"], "donor": p["donor"], "donor_score": round(p["donor_score"], 4),
                    "dur": round(len(wav) / SR, 3), "cer": round(cer(ref, hyp), 4), "ecapa_orig": round(e_o, 5),
                    "wavlm_orig": round(w_o, 5), "ecapa_clean": round(e_c, 5), "wavlm_clean": round(w_c, 5),
                    "hyp": hyp, "gen_s": round(gen_s, 2), "n_chunks": len(chunks)})
        fh.flush()
    n += 1
    if n % 10 == 0:
        print(f"  {n}/{len(todo)} items, {(time.time() - t0) / n:.1f} s per item (both arms)", flush=True)
fh.close()
print(f"stage C finished: {n} items, {time.time() - t0:.0f} s", flush=True)
