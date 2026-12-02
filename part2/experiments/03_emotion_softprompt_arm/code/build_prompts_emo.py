"""Emotion-matched native prompts for the emotion arm a_emo (CPU plan; export / convert / assemble reuse build_prompts).

  P2C_TRAIN=<root> python train/data/build_prompts_emo.py plan [--convert_parts 16] [--min_conf 0.0] [--seed 0]
  then, same P2C_TRAIN:  build_prompts.py export --part k --parts N  ->  pipeline/seedvc.py jobs prompts/vc_jobs_<k>.json
                         ->  build_prompts.py assemble  ->  tokens.py --role prompt

Labels: TRAIN/emotion/labels_p*.parquet (train/data/emotion_label.py); a non-neutral argmax below --min_conf becomes
neutral. Per-clip labels are written to TRAIN/emotion/clip_labels.parquet (read by make_pairs_emo.py).
For every hi/ta target speaker X (>= 3 clips) and every emotion e among the labels of X's targets:
  emonat_<e>  1-2 Rasa clips (<= 10 s) of a style mapped to e, same language and gender as X (unknown gender: a random
              one per speaker), converted into X's voice by base Seed-VC (reference = X's real_0 + real_1, <= 25 s)
  emomix_<e>  X's real_0 + 0.3 s + emonat_<e>                                      (the inference pvc_mix layout)
neutral = Rasa CONV / BOOK / NEWS / WIKI. Rasa clips of the eval hold-out (eval_holdout) are never used here.
real_0 / real_1 and the conversion reference come from round 1 (BASE prompts) when X had them; speakers new in this
root get real prompts here. English keeps round 1's prompts (Rasa has no English).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import safe  # noqa: E402
from train.data.build_prompts import CONV, DONOR_MAX_SEC, P, pick_clips, wav_path  # noqa: E402
from train.data.emotion_label import LABELS, RASA_STYLE  # noqa: E402
from train.paths import BASE_TRAIN, TRAIN  # noqa: E402


def eval_holdout(clip_id):
    """1 in 10 Rasa clips, by hash, is reserved for the eval-set prompts (train/eval/build_evalset.py emo)."""
    return int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16) % 10 == 0


def rasa_pool():
    r = pd.read_parquet(TRAIN / "census" / "rasa.parquet")
    r = r[r.quality.isin(RASA_STYLE) & r.transcribed & r.duration.between(1.5, DONOR_MAX_SEC)]
    r = r.assign(emotion=r.quality.map(RASA_STYLE), g=r.gender.str[0])
    return r


def clip_labels(omni, min_conf):
    lab = pd.concat([pd.read_parquet(p) for p in sorted((TRAIN / "emotion").glob("labels_p*.parquet"))])
    conf = lab[[f"p_{x}" for x in LABELS]].max(1)
    lab["emotion"] = np.where((lab.emotion != "neutral") & (conf < min_conf), "neutral", lab.emotion)
    out = omni[omni.lang.isin(["hi", "ta"])][["clip_id", "lang", "text"]].merge(
        lab[["lang", "text", "emotion"]].drop_duplicates(["lang", "text"]), on=["lang", "text"], how="left")
    missing = out.emotion.isna().sum()
    if missing:
        print(f"WARN: {missing} hi/ta targets have no label (labelling parts missing?); they count as neutral")
    return out.fillna({"emotion": "neutral"})[["clip_id", "emotion"]]


def stage_plan(args):
    assert TRAIN != BASE_TRAIN, "set P2C_TRAIN to the emotion root"
    rng = np.random.default_rng(args.seed)
    omni = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    omni["g"] = omni.gender.fillna("").str[0].replace({"": "u", "0": "f", "1": "m"})
    labels = clip_labels(omni, args.min_conf)
    (TRAIN / "emotion").mkdir(parents=True, exist_ok=True)
    labels.to_parquet(TRAIN / "emotion" / "clip_labels.parquet", index=False)
    omni = omni.merge(labels, on="clip_id", how="left")

    pool = rasa_pool()
    pool = pool[~pool.clip_id.map(eval_holdout)]
    donors = {k: g for k, g in pool.groupby(["lang", "g", "emotion"])}
    base = pd.read_parquet(BASE_TRAIN / "prompts" / "prompts.parquet")
    base_real = {(r.speaker, r.k): r for r in base[base.layout == "real"].itertuples()}
    base_refs = set(json.loads((BASE_TRAIN / "prompts" / "refs.json").read_text()))

    rows, jobs, export, refs = [], [], set(), {}
    by_spk = {s: g for s, g in omni[omni.lang.isin(["hi", "ta"])].groupby("speaker")}
    for s in sorted(by_spk):
        g = by_spk[s]
        if len(g) < 3:
            continue
        lang, gen = g.lang.iloc[0], g.g.iloc[0]
        if gen not in ("f", "m"):
            gen = "f" if rng.random() < 0.5 else "m"
        if (s, 0) in base_real and (s, 1) in base_real:
            real = [base_real[(s, 0)].real_clip, base_real[(s, 1)].real_clip]
            real_text = base_real[(s, 0)].text
        else:                               # new speaker: real prompts as in build_prompts.py
            reals = g.sort_values("duration").iloc[[len(g) // 3, 2 * len(g) // 3]]
            real, real_text = reals.clip_id.tolist(), reals.text.iloc[0]
            for k, r in enumerate(reals.itertuples()):
                rows.append({"prompt_id": f"{s}|real_{k}", "speaker": s, "lang": lang, "layout": "real", "k": k,
                             "parts": [r.clip_id], "converted": [False], "texts": [r.text], "prompt_lang": lang})
            export.update(real)
        if s in base_refs:
            ref_wav = str(BASE_TRAIN / "prompts" / "refs" / f"{safe(s)}.wav")
        else:
            ref_wav = str(P / "refs" / f"{safe(s)}.wav")
            refs[s] = real
            export.update(real)
        for e in sorted(set(g.emotion)):
            cand = donors.get((lang, gen, e))
            if cand is None or cand.empty:
                continue
            clips = pick_clips(cand, rng, DONOR_MAX_SEC)
            outs = []
            for j, c in enumerate(clips):
                out = str(CONV / f"{safe(s)}__emo_{e}_{j}.wav")
                jobs.append({"src": str(wav_path(c.clip_id)), "ref": ref_wav, "out": out})
                export.add(c.clip_id)
                outs.append(out)
            texts = [c.text for c in clips]
            rows.append({"prompt_id": f"{s}|emonat_{e}", "speaker": s, "lang": lang, "layout": "emonat", "k": 0,
                         "parts": outs, "converted": [True] * len(outs), "texts": texts, "prompt_lang": lang,
                         "donor": clips[0].speaker})
            rows.append({"prompt_id": f"{s}|emomix_{e}", "speaker": s, "lang": lang, "layout": "emomix", "k": 0,
                         "parts": [real[0]] + outs, "converted": [False] + [True] * len(outs),
                         "texts": [real_text] + texts, "prompt_lang": lang, "donor": clips[0].speaker})
            export.add(real[0])

    P.mkdir(parents=True, exist_ok=True)
    plan = pd.DataFrame(rows)
    plan.to_parquet(P / "plan.parquet", index=False)
    pd.DataFrame({"clip_id": sorted(export)}).to_parquet(P / "export.parquet", index=False)
    (P / "refs.json").write_text(json.dumps(refs))
    for k, idx in enumerate(np.array_split(np.arange(len(jobs)), args.convert_parts)):
        (P / f"vc_jobs_{k}.json").write_text(json.dumps([jobs[i] for i in idx]))
    emo = plan[plan.layout == "emonat"].prompt_id.str.split("_").str[-1]
    msg = (f"{plan.speaker.nunique()} speakers; {len(plan)} prompts ({plan.layout.value_counts().to_dict()}); "
           f"{len(jobs)} conversions in {args.convert_parts} parts; {len(export)} clips to export; "
           f"{len(refs)} new conversion references\nemotion prompts per emotion: {emo.value_counts().to_dict()}\n"
           f"target labels (min_conf {args.min_conf}): "
           f"{omni[omni.lang != 'en'].groupby('lang').emotion.value_counts().unstack(fill_value=0).to_string()}")
    print(msg)
    (P / "plan.txt").write_text(msg + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan"])
    ap.add_argument("--convert_parts", type=int, default=16)
    ap.add_argument("--min_conf", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    stage_plan(a)
