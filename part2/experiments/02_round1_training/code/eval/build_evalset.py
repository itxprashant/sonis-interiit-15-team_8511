"""PS-conformant eval set "v4": enrollment in Hindi / Tamil / English x target Hindi / Tamil / English (3 x 3).

  python train/eval/build_evalset.py build      # CPU, ~1 min: speakers, enrollments, sentences, native en voices,
                                                #   items.json, Seed-VC job list for the pvc_mix prompts
  (python pipeline/seedvc.py jobs OUTPUTS/v4/pvc_prompts/vc_jobs.json   — svc env, GPU, ~2 min)
  python train/eval/build_evalset.py mix [VAR]  # CPU: join enrollment + 0.3 s + converted native clips
  python train/eval/build_evalset.py variant VAR  # same prompts, converted by another Seed-VC: writes
                                                  #   OUTPUTS/v4/pvc_prompts_VAR/vc_jobs.json (VAR = b_ws | b_it)
  python train/eval/build_evalset.py emo      # CPU, after emotion_label.py evalset: emotion-matched pvc_mix plan ->
                                                #   OUTPUTS/v4/pvc_prompts_emo/vc_jobs.json (convert with base Seed-VC),
                                                #   then "mix emo"
  Variants exist for the cascade ablation: pvc_mix prompts converted by base Seed-VC (no suffix), by B-ws, by B-it;
  "emo" = native part from Rasa clips of the sentence's Qwen emotion label (hi/ta targets; en keeps the Svarah voice).

PS p. 7: a speaker is enrolled from <= 30 s (10-30 s natural speech) in ONE of Hindi, Tamil or English, and is scored
in the other languages; the same-language cells are the plain-cloning control.
Speakers: the held-out dev speakers (never trained on; TRAIN/manifests/dev.parquet): 4 per enrollment language
(2 female, 2 male) -> hi/ta from IndicVoices / Vaani / Kathbath, en from Svarah. Enrollment = that speaker's clips
joined with 0.3 s gaps to 10-25 s. Target sentences: 10 per language (5-20 words, no digits), transcripts of OTHER
held-out speakers. 12 speakers x 3 targets x 10 = 360 items.
Native voices for pvc_mix: hi/ta = the IndicTTS artists already used (ASSETS/native); en = two further held-out Svarah
speakers (f/m), never enrollment speakers (team choice 2026-10-30).
Writes ASSETS/v4/{items.json, enroll/, native/, native_ref.json, clips.json, select.txt} and OUTPUTS/v4/pvc_prompts/.
"""
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from common import ASSETS, DATA, GAP, MIX_NATIVE_MAX, NATIVE_DIR, OUTPUTS, SR, load24, peak, safe  # noqa: E402
from train.paths import TRAIN  # noqa: E402

V4 = ASSETS / "v4"
PVC = OUTPUTS / "v4" / "pvc_prompts"
LANGS = ["hi", "ta", "en"]
PER_GENDER, N_SENT = 2, 10
ENR_MIN, ENR_MAX = 10.0, 25.0
SEED = 4


def clip_wav(r):
    import librosa
    import pyarrow.parquet as pq
    blob = pq.ParquetFile(DATA / r.parquet).read_row_group(int(r.rg), columns=[r.audio_col]).column(0)[int(r.idx)]
    blob = blob.as_py()["bytes"]
    try:
        wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        wav = wav.mean(1)
    except Exception:
        wav, sr = librosa.load(io.BytesIO(blob), sr=None, mono=True)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return peak(wav)


def join(rows, lo, hi, out):
    """Clips in order, 0.3 s gaps, until >= lo s; a clip that would pass hi s is skipped. Returns (rows used, sec)."""
    parts, used, tot = [], [], 0.0
    for r in rows:
        if used and tot + r.duration > hi:
            continue
        parts += [clip_wav(r), GAP]
        used.append(r)
        tot += r.duration + 0.3
        if tot - 0.3 >= lo:      # length of the joined audio (no trailing gap) must reach lo
            break
    wav = np.concatenate(parts[:-1])
    sf.write(out, wav, SR, subtype="PCM_16")
    if len(wav) / SR < lo:
        raise ValueError(f"{out.name}: only {len(wav) / SR:.1f} s < {lo} s")
    return used, len(wav) / SR


def ok_sentence(t, lang):
    n = len(str(t).split())
    if not 5 <= n <= 20 or re.search(r"\d", str(t)):
        return False
    if lang in ("hi", "ta") and re.search(r"[A-Za-z]", str(t)):
        return False
    return True


def stage_build():
    rng = np.random.default_rng(SEED)
    dev = pd.read_parquet(TRAIN / "manifests" / "dev.parquet")
    dev = dev[dev.transcribed & dev.duration.between(1.5, 15)]
    spk = dev.groupby(["lang", "speaker"]).agg(dur=("duration", "sum"), gender=("gender", "first")).reset_index()
    nat_ok = dev[dev.duration.between(3, 10)].groupby("speaker").duration.sum()
    (V4 / "enroll").mkdir(parents=True, exist_ok=True)
    (V4 / "native" / "clips").mkdir(parents=True, exist_ok=True)

    chosen, native_en = {}, {}
    for lang in LANGS:
        for g in ["female", "male"]:
            c = spk[(spk.lang == lang) & (spk.gender == g) & (spk.dur >= ENR_MIN + 1)].speaker.tolist()
            rng.shuffle(c)
            chosen.update({s: (lang, g) for s in c[:PER_GENDER]})
            if lang == "en":                     # native Indian-English voice for pvc_mix: next unused speaker
                rest = [s for s in c[PER_GENDER:] if nat_ok.get(s, 0) >= 12]
                native_en[g] = rest[0]

    # target sentences: other held-out speakers' transcripts
    used_spk = set(chosen) | set(native_en.values())
    sents = {}
    for lang in LANGS:
        pool = sorted({t for t in dev[(dev.lang == lang) & ~dev.speaker.isin(used_spk)].text if ok_sentence(t, lang)})
        rng.shuffle(pool)
        sents[lang] = pool[:N_SENT]
        assert len(sents[lang]) == N_SENT, (lang, len(pool))

    items, lines = [], []
    for s, (lang, g) in chosen.items():
        rows = list(dev[dev.speaker == s].sort_values("clip_id").itertuples())
        stem = f"{lang}_{g[0]}_{safe(s)[-10:]}"
        path = V4 / "enroll" / f"{stem}.wav"
        used, sec = join(rows, ENR_MIN, ENR_MAX, path)
        etext = " ".join(r.text.strip() for r in used)
        lines.append(f"{stem}: {lang} {g}, {sec:.1f} s from {len(used)} clips ({rows[0].dataset})")
        for tgt in LANGS:
            for i, t in enumerate(sents[tgt]):
                items.append({"key": f"{stem}|{lang}>{tgt}|{i:02d}", "speaker": stem, "gender": g, "src": lang,
                              "tgt": tgt, "dgroup": f"{lang}→{tgt}", "text": t, "ref_path": None,
                              "enroll": str(path), "enroll_text": etext})

    # native references: hi/ta as before, en from held-out Svarah
    native_ref = json.loads((NATIVE_DIR / "native_ref.json").read_text())
    clips = json.loads((NATIVE_DIR / "clips.json").read_text())
    for g, s in native_en.items():
        rows = [r for r in dev[dev.speaker == s].sort_values("clip_id").itertuples() if 3 <= r.duration <= 10]
        out = V4 / "native" / f"en_{g}.wav"
        used, sec = join(rows, 12.0, 20.0, out)
        ids = []
        for k, r in enumerate(used):
            cid = f"en_{g}_svarah_{k:02d}"
            cp = V4 / "native" / "clips" / f"{cid}.wav"
            w = clip_wav(r)
            sf.write(cp, w, SR, subtype="PCM_16")
            clips.append({"id": cid, "lang": "en", "gender": g, "text": r.text, "duration": len(w) / SR,
                          "path": str(cp), "artist": f"en_{g}"})
            ids.append(cid)
        native_ref[f"en_{g}"] = {"artist": f"en_{g}", "path": str(out), "ids": ids, "sec": round(sec, 2),
                                 "text": " ".join(r.text.strip() for r in used), "source": f"svarah {s}"}
        lines.append(f"native en_{g}: {sec:.1f} s from {len(used)} clips (svarah, held out)")
    (V4 / "native_ref.json").write_text(json.dumps(native_ref, ensure_ascii=False, indent=1))
    (V4 / "clips.json").write_text(json.dumps(clips, ensure_ascii=False, indent=1))
    (V4 / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))

    # pvc_mix: the target language's native clips (<= 10 s), converted into each enrolled voice
    byid = {c["id"]: c for c in clips}
    jobs, prompts = [], {}
    (PVC / "clips").mkdir(parents=True, exist_ok=True)
    for it in items:
        key = f"{Path(it['enroll']).stem}_{it['tgt']}"
        if key in prompts:
            continue
        ref = native_ref[f"{it['tgt']}_{it['gender']}"]
        mix_ids, tot = [], 0.0
        for cid in ref["ids"]:
            if mix_ids and tot + byid[cid]["duration"] > MIX_NATIVE_MAX:
                break
            mix_ids.append(cid)
            tot += byid[cid]["duration"]
        for cid in mix_ids:
            jobs.append({"src": byid[cid]["path"], "ref": it["enroll"], "out": str(PVC / "clips" / f"{key}_{cid}.wav")})
        prompts[key] = {"stem": key, "enroll": it["enroll"], "artist": ref["artist"], "native_path": ref["path"],
                        "mix_ids": mix_ids, "mix": str(PVC / f"{key}_mix.wav"),
                        "mix_text": it["enroll_text"] + " " + " ".join(byid[c]["text"].strip() for c in mix_ids)}
    (PVC / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (PVC / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    lines.append(f"{len(items)} items ({len(chosen)} speakers x 3 targets x {N_SENT}); {len(prompts)} pvc_mix prompts, "
                 f"{len(jobs)} conversions")
    (V4 / "select.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def pvc_dir(var=None):
    return PVC if not var else PVC.parent / f"pvc_prompts_{var}"


def stage_variant(var, base=None):
    """Copy a prompt plan (base Seed-VC's, or pvc_prompts_<base>, e.g. emo) with every output path moved to
    pvc_prompts_<var>; conversion runs with that variant's Seed-VC checkpoint (pipeline/seedvc.py jobs ...
    --checkpoint runs/<b_ws|b_it>/ema-40000.pth).  e.g. "variant emo_b_ws emo"."""
    d, src = pvc_dir(var), pvc_dir(base)
    (d / "clips").mkdir(parents=True, exist_ok=True)
    swap = lambda x: x.replace(str(src) + "/", str(d) + "/")  # noqa: E731
    jobs = [{**j, "out": swap(j["out"])} for j in json.loads((src / "vc_jobs.json").read_text())]
    prompts = {k: {**p, "mix": swap(p["mix"])} for k, p in json.loads((src / "pvc_prompts.json").read_text()).items()}
    (d / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (d / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    print(f"variant {var}: {len(jobs)} conversions -> {d}")


def stage_emo():
    """Per item: the native part of pvc_mix = <= 10 s of Rasa clips (eval hold-out only) of the style mapped to the
    sentence's emotion label (ASSETS/v4/emotion.json), same gender as the enrolled speaker; one fixed clip choice per
    (language, gender, emotion). English targets keep the base prompt's Svarah clips. Converted into each enrolled voice
    by base Seed-VC. pvc_prompts.json is keyed by item key; "native_path" (the Rasa voice of that language and gender,
    neutral clips, 12-20 s) is what eval_omni.py measures leakage against."""
    from train.data.build_prompts_emo import eval_holdout
    from train.data.emotion_label import RASA_STYLE
    d = pvc_dir("emo")
    (d / "clips").mkdir(parents=True, exist_ok=True)
    (V4 / "rasa").mkdir(parents=True, exist_ok=True)
    items = json.loads((V4 / "items.json").read_text())
    emo = {(r["lang"], r["text"]): r["emotion"] for r in json.loads((V4 / "emotion.json").read_text())}
    base = json.loads((PVC / "pvc_prompts.json").read_text())
    clips = {c["id"]: c for c in json.loads((V4 / "clips.json").read_text())}
    rasa = pd.read_parquet(TRAIN / "census" / "rasa.parquet")
    rasa = rasa[rasa.quality.isin(RASA_STYLE) & rasa.transcribed & rasa.duration.between(3, 10)
                & rasa.clip_id.map(eval_holdout)].assign(emotion=lambda x: x.quality.map(RASA_STYLE))
    rasa = rasa.sort_values("clip_id")
    rng = np.random.default_rng(SEED)
    donor, native = {}, {}

    def export(r, cid):
        cp = V4 / "rasa" / f"{cid}.wav"
        if not cp.exists():
            sf.write(cp, clip_wav(r), SR, subtype="PCM_16")
        clips[cid] = {"id": cid, "text": r.text, "duration": r.duration, "path": str(cp)}
        return cid

    for (lang, g, e), grp in rasa.groupby(["lang", "gender", "emotion"]):
        grp = grp.iloc[rng.permutation(len(grp))]
        ids, tot = [], 0.0
        for k, r in enumerate(grp.itertuples()):
            if ids and tot + r.duration > MIX_NATIVE_MAX:
                break
            ids.append(export(r, f"rasa_{lang}_{g[0]}_{e}_{k:02d}"))
            tot += r.duration
        donor[(lang, g, e)] = ids
        if e == "neutral":                   # leakage reference: other neutral clips of the same voice
            rest = list(grp.iloc[len(ids):].itertuples())
            out = V4 / "rasa" / f"native_{lang}_{g[0]}.wav"
            join(rest, 12.0, 20.0, out)
            native[(lang, g)] = str(out)
    jobs, prompts, made = [], {}, {}
    for it in items:
        stem = Path(it["enroll"]).stem
        if it["tgt"] == "en":
            b = base[f"{stem}_en"]
            prompts[it["key"]] = {**b, "mix": str(d / f"{stem}_en_mix.wav"), "emotion": None,
                                  "native_path": b["native_path"]}
            if (stem, "en") not in made:
                made[(stem, "en")] = 1
                jobs += [{"src": clips[c]["path"], "ref": it["enroll"], "out": str(d / "clips" / f"{stem}_en_{c}.wav")}
                         for c in b["mix_ids"]]
            prompts[it["key"]]["stem"] = f"{stem}_en"
            continue
        e = emo[(it["tgt"], it["text"])]
        ids = donor[(it["tgt"], it["gender"], e)]
        key = f"{stem}_{it['tgt']}_{e}"
        if key not in made:
            made[key] = 1
            jobs += [{"src": clips[c]["path"], "ref": it["enroll"], "out": str(d / "clips" / f"{key}_{c}.wav")}
                     for c in ids]
        prompts[it["key"]] = {"stem": key, "enroll": it["enroll"], "emotion": e, "mix_ids": ids,
                              "mix": str(d / f"{key}_mix.wav"), "native_path": native[(it["tgt"], it["gender"])],
                              "mix_text": it["enroll_text"] + " " + " ".join(clips[c]["text"].strip() for c in ids)}
    (d / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (d / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    n_e = pd.Series([p["emotion"] for p in prompts.values() if p["emotion"]]).value_counts().to_dict()
    print(f"emo: {len(prompts)} items, {len(made)} distinct prompts, {len(jobs)} conversions; item emotions {n_e}")


def stage_mix(var=None):
    d = pvc_dir(var)
    prompts = json.loads((d / "pvc_prompts.json").read_text())
    n = 0
    seen = set()
    for p in prompts.values():
        if p["mix"] in seen:                 # emo: many items share one prompt
            continue
        seen.add(p["mix"])
        parts = []
        for cid in p["mix_ids"]:
            parts += [load24(d / "clips" / f"{p['stem']}_{cid}.wav"), GAP]
        sf.write(p["mix"], np.concatenate([load24(p["enroll"]), GAP] + parts[:-1]), SR, subtype="PCM_16")
        n += 1
    print(f"{n} pvc_mix prompts written to {d}")


if __name__ == "__main__":
    stage, *rest = sys.argv[1:]
    {"build": stage_build, "mix": stage_mix, "variant": stage_variant, "emo": stage_emo}[stage](*rest)
