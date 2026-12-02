"""Emotion showcase for the listening page of the emotion arm: every Rasa emotion, with the ACTOR'S emotion as the label.

  python train/eval/build_emo_showcase.py build                    # CPU: items + 4 prompt plans
  python train/eval/build_emo_showcase.py mix                      # CPU, after the conversions: join the pvc_mix prompts
  python train/eval/build_emo_showcase.py gen   --name base [--ckpt runs/a_emo/checkpoint-N] --prompts zs mix_emo ...
  python train/eval/build_emo_showcase.py score --name base --prompts zs mix_emo ...

Items (team design, 2026-11-01): Hindi and Tamil targets x 7 emotions (neutral + Rasa's 6) x one female and one male
enrolled v4 speaker = 28. Target sentence = a held-out Rasa clip's transcript of that language and emotion (5-20 words, no
digits / Latin, never one of the prompt's donor clips), 2 per (language, emotion), drawn with seed 42. Enrollment
language cycles hi -> ta -> en over the emotions (female and male offset by one), so every enrollment language appears.
Prompts = train/eval/build_evalset.py stage_emo's rule, reproduced exactly (same filters, seed 4, same donor ids, which
are checked against the exported ASSETS/v4/rasa/*.wav): enrollment + 0.3 s + <= 10 s of held-out Rasa clips of the target
language, enrolled speaker's gender and the item's emotion, converted into the enrolled voice by base Seed-VC (mix_emo),
B-ws (mix_emo_ws), B-it (mix_emo_it) or EZ-VC (mix_emo_ez). Rasa has ONE artist per language and gender, so the donor
clips and the target sentence come from the same actor (different clips and text).
OmniVoice generation and scoring as in train/omnivoice/eval_omni.py (fp16, 32 steps, denoise, seed sha1("42|key"); CER
whisper-large-v3, MMS-LID, WavLM-SV / ECAPA to the enrollment); leakage (ecapa_nat / sim_nat) is measured against the
Rasa voice of that language and gender for every column, so the columns are comparable.
Writes ASSETS/emo_showcase/items.json, OUTPUTS/emo_showcase/{pvc_<var>/, gen/<name>/<prompt>/<key>.wav} and
results/listen_softprompt_emotion_omni/showcase_details/details_<name>_<prompts>.csv. Page: viz/listen_softprompt_emotion.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from common import ASSETS, GAP, ISO3, MIX_NATIVE_MAX, OUTPUTS, RESULTS, SR, cer, load24, safe, seed_for  # noqa: E402
from train.eval.build_evalset import SEED as EVAL_SEED, V4, ok_sentence  # noqa: E402
from train.paths import TRAIN  # noqa: E402

EMOS = ["neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted"]
TGTS = ["hi", "ta"]
SRCS = ["hi", "ta", "en"]
SHOW = ASSETS / "emo_showcase"
OUTD = OUTPUTS / "emo_showcase"
DET = RESULTS / "listen_softprompt_emotion_omni" / "showcase_details"
VAR = {"mix_emo": "emo", "mix_emo_ws": "emo_b_ws", "mix_emo_it": "emo_b_it", "mix_emo_ez": "emo_ez"}


def pvc(prompt):
    return OUTD / f"pvc_{VAR[prompt]}"


def load_items():
    return json.loads((SHOW / "items.json").read_text())


def rasa_holdout():
    from train.data.build_prompts_emo import eval_holdout
    from train.data.emotion_label import RASA_STYLE
    rasa = pd.read_parquet(TRAIN / "census" / "rasa.parquet")
    rasa = rasa[rasa.quality.isin(RASA_STYLE) & rasa.transcribed & rasa.clip_id.map(eval_holdout)]
    return rasa.assign(emotion=lambda x: x.quality.map(RASA_STYLE)).sort_values("clip_id")


def donors(rasa):
    """build_evalset.stage_emo's donor choice, step for step (it draws one permutation per group, in groupby order)."""
    r = rasa[rasa.duration.between(3, 10)]
    rng = np.random.default_rng(EVAL_SEED)
    out = {}
    for (lang, g, e), grp in r.groupby(["lang", "gender", "emotion"]):
        grp = grp.iloc[rng.permutation(len(grp))]
        ids, tot = [], 0.0
        for k, row in enumerate(grp.itertuples()):
            if ids and tot + row.duration > MIX_NATIVE_MAX:
                break
            cid = f"rasa_{lang}_{g[0]}_{e}_{k:02d}"
            p = V4 / "rasa" / f"{cid}.wav"
            assert p.exists() and abs(sf.info(str(p)).duration - row.duration) < 0.05, f"donor mismatch {cid}"
            ids.append({"id": cid, "clip_id": row.clip_id, "text": row.text, "path": str(p)})
            tot += row.duration
        out[(lang, g, e)] = ids
    return out


def build(args):
    rasa = rasa_holdout()
    don = donors(rasa)
    used = {d["clip_id"] for v in don.values() for d in v}
    v4 = json.loads((V4 / "items.json").read_text())
    spk = {}
    for it in v4:
        spk.setdefault((it["src"], it["gender"]), {})[it["speaker"]] = it
    spk = {k: [v[s] for s in sorted(v)] for k, v in spk.items()}           # 2 speakers per (enrollment language, gender)
    rng = np.random.default_rng(42)
    items = []
    for ti, tgt in enumerate(TGTS):
        for i, e in enumerate(EMOS):
            pool = rasa[(rasa.lang == tgt) & (rasa.emotion == e) & ~rasa.clip_id.isin(used)]
            pool = pool[[ok_sentence(t, tgt) for t in pool.text]].drop_duplicates("text")
            pick = pool.iloc[rng.permutation(len(pool))[:2]]
            assert len(pick) == 2, (tgt, e, len(pool))
            for gi, (g, row) in enumerate(zip(["female", "male"], pick.itertuples())):
                src = SRCS[(i + ti + gi) % 3]
                s = spk[(src, g)][(i // 3) % 2]
                items.append({"key": f"{s['speaker']}|{src}>{tgt}|{e}", "speaker": s["speaker"], "gender": g,
                              "src": src, "tgt": tgt, "dgroup": f"{src}→{tgt}", "emotion": e, "text": row.text,
                              "text_clip": row.clip_id, "enroll": s["enroll"], "enroll_text": s["enroll_text"]})
    SHOW.mkdir(parents=True, exist_ok=True)
    (SHOW / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    for prompt in VAR:
        d = pvc(prompt)
        (d / "clips").mkdir(parents=True, exist_ok=True)
        jobs, prompts = [], {}
        for it in items:
            stem = Path(it["enroll"]).stem
            key = f"{stem}_{it['tgt']}_{it['emotion']}"
            ids = don[(it["tgt"], it["gender"], it["emotion"])]
            if key not in {p["stem"] for p in prompts.values()}:
                jobs += [{"src": c["path"], "ref": it["enroll"], "out": str(d / "clips" / f"{key}_{c['id']}.wav")}
                         for c in ids]
            prompts[it["key"]] = {"stem": key, "enroll": it["enroll"], "emotion": it["emotion"],
                                  "mix_ids": [c["id"] for c in ids], "mix": str(d / f"{key}_mix.wav"),
                                  "native_path": str(V4 / "rasa" / f"native_{it['tgt']}_{it['gender'][0]}.wav"),
                                  "mix_text": it["enroll_text"] + " " + " ".join(c["text"].strip() for c in ids)}
        (d / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
        (d / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
        print(f"{prompt}: {len(prompts)} items, {len(jobs)} conversions -> {d}")
    print(pd.DataFrame(items).groupby(["tgt", "emotion"]).src.apply(lambda s: "/".join(s)).unstack().to_string())


def mix(args):
    for prompt in VAR:
        d = pvc(prompt)
        n = 0
        for p in {p["mix"]: p for p in json.loads((d / "pvc_prompts.json").read_text()).values()}.values():
            parts = []
            for cid in p["mix_ids"]:
                parts += [load24(d / "clips" / f"{p['stem']}_{cid}.wav"), GAP]
            sf.write(p["mix"], np.concatenate([load24(p["enroll"]), GAP] + parts[:-1]), SR, subtype="PCM_16")
            n += 1
        print(f"{prompt}: {n} pvc_mix prompts written to {d}")


def gen(args):
    import torch
    from train.omnivoice.eval_omni import load_model
    model = load_model(args.ckpt)
    items = load_items()
    mixes = {p: json.loads((pvc(p) / "pvc_prompts.json").read_text()) for p in args.prompts if p != "zs"}
    cache = {}
    for prompt in args.prompts:
        out = OUTD / "gen" / args.name / prompt
        out.mkdir(parents=True, exist_ok=True)
        for it in items:
            path = out / f"{safe(it['key'])}.wav"
            if path.exists():
                continue
            if prompt == "zs":
                audio, text = it["enroll"], it["enroll_text"]
            else:
                audio, text = mixes[prompt][it["key"]]["mix"], mixes[prompt][it["key"]]["mix_text"]
            if audio not in cache:
                cache[audio] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
            torch.manual_seed(seed_for(it["key"]))
            wav = model.generate(text=it["text"], language=it["tgt"], voice_clone_prompt=cache[audio],
                                 denoise=True, num_step=32)
            sf.write(path, np.asarray(wav[0], dtype=np.float32).squeeze(), SR)
        print(f"generated {args.name}/{prompt}", flush=True)


def score(args):
    import torch
    from scoring.models import LID, Speaker, Whisper
    items = load_items()
    asr, lid = Whisper(), LID()
    rows = []
    for prompt in args.prompts:
        for it in items:
            path = OUTD / "gen" / args.name / prompt / f"{safe(it['key'])}.wav"
            hyp = asr(path, it["tgt"])
            pr = lid(path)
            rows.append({"system": f"{args.name}/{prompt}", "key": it["key"], "speaker": it["speaker"],
                         "src": it["src"], "tgt": it["tgt"], "emotion": it["emotion"], "cer": cer(it["text"], hyp),
                         "lid_tgt": pr[lid.label[ISO3[it["tgt"]]]].item(),
                         "lid_src": pr[lid.label[ISO3[it["src"]]]].item(), "dur": sf.info(str(path)).duration,
                         "hyp": hyp, "text": it["text"], "path": str(path)})
    del asr, lid
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        it = next(i for i in items if i["key"] == r["key"])
        r["ecapa"], r["sim"] = spk.sim(r["path"], it["enroll"])
        r["ecapa_nat"], r["sim_nat"] = spk.sim(r["path"], V4 / "rasa" / f"native_{it['tgt']}_{it['gender'][0]}.wav")
    df = pd.DataFrame(rows)
    DET.mkdir(parents=True, exist_ok=True)
    df.to_csv(DET / f"details_{args.name}_{'-'.join(args.prompts)}.csv", index=False)
    print(df.groupby(["system", "tgt"])[["cer", "ecapa", "ecapa_nat", "lid_tgt"]].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "mix", "gen", "score"])
    ap.add_argument("--name", default="base")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--prompts", nargs="*", default=["zs", "mix_emo", "mix_emo_ws", "mix_emo_it", "mix_emo_ez"])
    args = ap.parse_args()
    {"build": build, "mix": mix, "gen": gen, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
