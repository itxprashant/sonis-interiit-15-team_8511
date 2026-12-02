"""Benchmark stage A [omni env, GPU]: for every (arm, enrollee, target language) in the shard, find the nearest bank donor
by the project's rule (train/eval/eval_cbt.stage_picks: centred ECAPA, same target language and gender, same-person guard)
and list the Seed-VC conversions (donor clip -> enrollment voice). arm noisy = original enrollment, clean = denoised."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scoring.models import Speaker
from train.data.build_prompts_cb import unit, wav_of

DE, WORK, P2C = Path(os.environ["DE"]), Path(os.environ["WORKD"]), Path(os.environ["P2C"])
items = json.loads((DE / "work" / "shards" / f"{os.environ['SHARD']}.json").read_text(encoding="utf-8"))
B = P2C / "cache" / "train_cbt" / "bank"                      # the final system's bank (pset ours_new_nn)
bank, bemb = pd.read_parquet(B / "bank.parquet"), np.load(B / "emb_ecapa.npy")
meta = json.loads((B / "means.json").read_text())
mu = {k: np.asarray(v, np.float32) for k, v in meta["means"].items()}
spk = Speaker(wavlm=False, ecapa=True)
plan, jobs = {}, []
for it in items:
    for arm, path in [(a, it["enroll"] if a == "noisy" else it["enroll_clean"]) for a in os.environ.get("ARMS", "noisy,clean").split(",")]:
        k = f"{arm}|{it['speaker']}|{it['tgt']}"
        if k in plan:
            continue
        q = unit(spk(path)[0] - mu[it["src"]])
        idx = np.where((bank.lang == it["tgt"]).values & (bank.gender == it["gender"][0]).values)[0]
        sc = unit(bemb[idx] - mu[it["tgt"]]) @ q
        keep = sc < meta["guard"][it["tgt"]]
        idx, sc = idx[keep], sc[keep]
        o = np.argsort(-sc)
        idx, sc = idx[o], sc[o]
        b = bank.iloc[idx[0]]
        h = hashlib.sha1(k.encode()).hexdigest()[:12]
        outs = []
        for j, cid in enumerate(b.clips):
            out = str(WORK / "conv" / f"{h}_{j}.wav")
            jobs.append({"src": str(wav_of(cid)), "ref": path, "out": out})
            outs.append(out)
        plan[k] = {"enroll": path, "converted": outs, "texts": list(b.texts), "donor": str(b.speaker),
                   "donor_score": float(sc[0]), "n_candidates": int(len(idx)), "hash": h}
(WORK / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
(WORK / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
pairs = {(i["speaker"], i["tgt"]) for i in items}
same = sum(plan[f"noisy|{s}|{t}"]["donor"] == plan[f"clean|{s}|{t}"]["donor"] for s, t in pairs if f"noisy|{s}|{t}" in plan and f"clean|{s}|{t}" in plan)
print(f"stage A: {len(items)} items, {len(plan)} (arm,enrollee,lang) donors, {len(jobs)} conversions; "
      f"same donor in both arms for {same} of {len(pairs)} (enrollee,lang) pairs", flush=True)
