"""Inference-pilot dev set "dev24" + the real-recording set for the Tamil scorer check (team-approved plan, 2026-11-29).

  python train/pilots/build_dev.py dev        -> outputs/dev24/{items.json, enroll/}       (CPU, decodes parquet audio)
  python train/pilots/build_dev.py realcheck  -> results/pilots/realcheck/{details.csv, wav/}

dev24: 24 NEW enrollees = 8 per enrollment language (hi, ta, en; 4 female + 4 male), from round 1's held-out dev
speakers, excluding the 12 v4 enrollees and v4's two native English voices; enrollment = that speaker's clips joined
with 0.3 s gaps to 10-25 s (round 1's v4 rule). Sentences: 5 per target language, 5-20 words, no digits (hi/ta: no
Latin), from OTHER held-out speakers, never a v4 / v4b sentence; Bhojpuri: 5 from held-out Vaani dev speakers in the
baseline manifest (as v4b), excluding v4b's 30 sentences, 2-3 with a Latin-script word. 24 x 4 x 5 = 480 items.
realcheck: 60 real Hindi + 60 real Tamil held-out recordings (2-15 s, transcribed, hi/ta without Latin), from speakers
not used in dev24 / v4 -> Part 4 pronunciation on REAL speech (does the scorer cap Tamil?).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from common import GAP, ROOT, SR, safe, sha  # noqa: E402
from train.paths import R1, R1_ROOT  # noqa: E402

OUT = ROOT / "outputs" / "dev24"
V4 = R1_ROOT / "assets" / "v4"
PER_GENDER, N_SENT, ENR_MIN, ENR_MAX = 4, 5, 10.0, 25.0


def hkey(s):
    return int(sha(s)[:12], 16)


def ok_sentence(t, lang):
    n = len(str(t).split())
    if not 5 <= n <= 20 or re.search(r"\d", str(t)):
        return False
    if lang in ("hi", "ta") and re.search(r"[A-Za-z]", str(t)):
        return False
    return True


def clip_wav(r):
    """round 1's v4 decoder (train/eval/build_evalset.py clip_wav): parquet row -> mono 24 kHz, peak-normalised"""
    import io
    import librosa
    import pyarrow.parquet as pq
    from common import DATA, peak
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
    parts, used, tot = [], [], 0.0
    for r in rows:
        if used and tot + r.duration > hi:
            continue
        parts += [clip_wav(r), GAP]
        used.append(r)
        tot += r.duration + 0.3
        if tot - 0.3 >= lo:
            break
    wav = np.concatenate(parts[:-1])
    if len(wav) / SR < lo:
        raise ValueError(f"{out.name}: only {len(wav) / SR:.1f} s")
    sf.write(out, wav, SR, subtype="PCM_16")
    return used, len(wav) / SR


def v4_exclusions():
    v4 = json.loads((V4 / "items.json").read_text())
    enr_spk = {it["speaker"] for it in v4}
    native = json.loads((V4 / "native_ref.json").read_text())
    nat_src = {v.get("source", "").split()[-1] for k, v in native.items() if k.startswith("en_")}
    v4b = json.loads((ROOT / "outputs" / "v4b" / "items.json").read_text())
    sents = {it["text"] for it in v4b} | {it.get("text_alt") for it in v4b if it.get("text_alt")}
    return enr_spk, nat_src, sents


def stage_dev():
    dev = pd.read_parquet(R1 / "manifests" / "dev.parquet")
    dev = dev[dev.transcribed & dev.duration.between(1.5, 15)]
    enr_stems, nat_src, v4_sents = v4_exclusions()
    stem_of = {s: s for s in dev.speaker.unique()}
    v4_spk = {s for s in stem_of if any(safe(s)[-10:] in e for e in enr_stems)} | nat_src
    spk = dev[~dev.speaker.isin(v4_spk)].groupby(["lang", "speaker"]).agg(
        dur=("duration", "sum"), gender=("gender", "first")).reset_index()
    chosen = {}
    for lang in ["hi", "ta", "en"]:
        for g in ["female", "male"]:
            c = spk[(spk.lang == lang) & (spk.gender == g) & (spk.dur >= ENR_MIN + 1)].speaker.tolist()
            c = sorted(c, key=lambda s: hkey(f"dev24|{s}"))
            if len(c) < PER_GENDER:
                sys.exit(f"FAIL: only {len(c)} {lang} {g} speakers")
            chosen.update({s: (lang, g) for s in c[:PER_GENDER]})
    used = set(chosen) | v4_spk
    sents = {}
    for lang in ["hi", "ta", "en"]:
        pool = sorted({t for t in dev[(dev.lang == lang) & ~dev.speaker.isin(used)].text
                       if ok_sentence(t, lang) and t not in v4_sents}, key=lambda t: hkey(f"dev24|s|{t}"))
        sents[lang] = [{"text": t, "text_alt": ""} for t in pool[:N_SENT]]
        assert len(sents[lang]) == N_SENT, (lang, len(pool))
    # Bhojpuri sentences (as v4b): held-out Vaani dev speakers in the baseline manifest, unseen text
    cbt, vg = ROOT / "cache" / "train_cbt", ROOT / "cache" / "train_vg"
    bdev = pd.read_parquet(cbt / "manifests" / "dev_all.parquet")
    base_ids = set(pd.read_parquet(vg / "census" / "bho.parquet").pair_id)
    seen = set(v4_sents)
    for r in (cbt, vg):
        for f in ("omni.parquet", "vc_bho.parquet"):
            d = pd.read_parquet(r / "manifests" / f)
            seen |= set(d.text) | set(d.text_alt)
    d = bdev[bdev.pair_id.isin(base_ids) & ~bdev.text.isin(seen)].copy()
    d["nw"] = d.text.str.split().str.len()
    d = d[d.nw.between(5, 20)]
    d["latin"] = d.text.str.contains(r"[A-Za-z]")
    d["h"] = [hkey(f"dev24|bho|{c}") for c in d.clip_id]
    d = d.sort_values("h").groupby("speaker").head(1)
    pick = pd.concat([d[d.latin].head(2), d[~d.latin].head(3)])
    assert len(pick) == N_SENT, len(pick)
    sents["bho"] = [{"text": r.text, "text_alt": r.text_alt or r.text} for r in pick.itertuples()]

    (OUT / "enroll").mkdir(parents=True, exist_ok=True)
    items, lines = [], []
    for s, (lang, g) in sorted(chosen.items()):
        rows = list(dev[dev.speaker == s].sort_values("clip_id").itertuples())
        stem = f"{lang}_{g[0]}_{safe(s)[-10:]}"
        path = OUT / "enroll" / f"{stem}.wav"
        u, sec = join(rows, ENR_MIN, ENR_MAX, path)
        etext = " ".join(r.text.strip() for r in u)
        lines.append(f"{stem}: {lang} {g}, {sec:.1f} s from {len(u)} clips ({rows[0].dataset})")
        for tgt in ["hi", "ta", "en", "bho"]:
            for i, t in enumerate(sents[tgt]):
                items.append({"key": f"{stem}|{lang}>{tgt}|{i:02d}", "speaker": stem, "gender": g, "src": lang,
                              "tgt": tgt, "dgroup": f"{lang}→{tgt}", "text": t["text"], "text_alt": t["text_alt"],
                              "ref_path": None, "enroll": str(path), "enroll_text": etext})
    (OUT / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    msg = "\n".join(lines) + f"\ndev24: {len(items)} items, {len(chosen)} enrollees"
    (OUT / "select.txt").write_text(msg + "\n")
    print(msg)


def stage_realcheck():
    dev = pd.read_parquet(R1 / "manifests" / "dev.parquet")
    dev = dev[dev.transcribed & dev.duration.between(2, 15) & dev.lang.isin(["hi", "ta"])]
    items = json.loads((OUT / "items.json").read_text())
    used = {it["speaker"] for it in items}
    dev = dev[[not any(safe(s)[-10:] in u for u in used) for s in dev.speaker]]
    dev = dev[[ok_sentence(t, l) for t, l in zip(dev.text, dev.lang)]]
    out = ROOT / "results" / "pilots" / "realcheck"
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    for lang in ["hi", "ta"]:
        d = dev[dev.lang == lang].copy()
        d["h"] = [hkey(f"realcheck|{c}") for c in d.clip_id]
        d = d.sort_values("h").groupby("speaker").head(2).head(60)
        for r in d.itertuples():
            p = out / "wav" / f"{safe(r.clip_id)}.wav"
            sf.write(p, clip_wav(r), SR, subtype="PCM_16")
            rows.append({"key": f"real|{lang}|{r.clip_id}", "tgt": lang, "path": str(p), "enroll": str(p),
                         "text": r.text, "speaker": r.speaker, "dataset": r.dataset})
    pd.DataFrame(rows).to_csv(out / "details.csv", index=False)
    print(f"realcheck: {len(rows)} real clips ({pd.DataFrame(rows).tgt.value_counts().to_dict()})")


if __name__ == "__main__":
    {"dev": stage_dev, "realcheck": stage_realcheck}[sys.argv[1]]()
