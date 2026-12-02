"""Converter evaluation for Track B (base vs fine-tuned Seed-VC), in three steps:

  python train/seedvc/eval_seedvc.py prep  --run NAME [--per_lang 40] [--census_smoke] [--limit 0]   (omni env, CPU)
  python pipeline/seedvc.py jobs results/NAME/vc_jobs.json [--checkpoint runs/b_ws/ema-70000.pth]   (svc env, GPU)
  python train/seedvc/eval_seedvc.py score --run NAME                                                (omni env, GPU)

Sets
  dev   real clips of held-out speakers (TRAIN/manifests/dev.parquet; --census_smoke: transcribed census clips)
        converted into ANOTHER held-out speaker of the same language (reference = up to 2 of their clips, <= 20 s).
        Measures the converter alone, on real speech: does it keep the words and take the target voice?
  v3    the v3 natzs outputs (outputs/v3/gen/natzs, if present) converted into the v3 enrollments: the cascade.
Metrics per conversion: Whisper-large-v3 CER (PS normalisation, language forced), ECAPA and WavLM-SV cosine to
the target reference, ECAPA to the source speaker (leakage; lower is better), and the source-vs-reference ECAPA
(how far apart the two voices were). Writes results/NAME/details.csv (source of truth) and summary.csv.
"""
import argparse
import json
import sys
from pathlib import Path

P2C = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P2C))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402

from common import DATA, RESULTS, V3_OUT, cer, load_v3_items, safe  # noqa: E402
from train.paths import TRAIN  # noqa: E402
from train.seedvc.data import SR, decode  # noqa: E402


def read_clip(row):
    col = pq.ParquetFile(DATA / row.parquet).read_row_group(int(row.rg), columns=[row.audio_col]).column(0)
    return decode(col[int(row.idx)].as_py()["bytes"])


def prep(a):
    out = RESULTS / a.run
    (out / "audio" / "src").mkdir(parents=True, exist_ok=True)
    (out / "audio" / "ref").mkdir(parents=True, exist_ok=True)
    if a.census_smoke:
        df = pd.concat([pd.read_parquet(f) for f in sorted((TRAIN / "census").glob("*.parquet"))])
        df = df[df.transcribed & df.duration.between(2, 15) & df.lang.isin(["hi", "ta", "en"])]
    else:
        # part2_codebook_train: round 1's hi/ta/en dev speakers + this root's Bhojpuri dev speakers (the same 50 for
        # both roots); Bhojpuri CER is scored against the all-Devanagari transcript (Whisper forced to "hi")
        from train.paths import R1
        df = pd.concat([pd.read_parquet(R1 / "manifests" / "dev.parquet"),
                        pd.read_parquet(TRAIN / "manifests" / "dev.parquet")], ignore_index=True)
        if "text_alt" in df:
            alt = df.text_alt.fillna("").astype(str)
            df["text"] = np.where((df.lang == "bho") & (alt != ""), alt, df.text)
    rng = np.random.default_rng(0)
    jobs, rows = [], []
    for lang, g in df.groupby("lang"):
        counts = g.speaker.value_counts()
        spk = sorted(counts[counts >= 3].index)
        rng.shuffle(spk)
        spk = spk[: max(4, a.per_lang // 2)]
        if len(spk) < 2:
            continue
        n = 0
        for i, s in enumerate(spk):
            tgt = spk[(i + 1) % len(spk)]
            src_rows = g[g.speaker == s].head(2)
            ref_rows = g[g.speaker == tgt].head(2)
            ref_path = out / "audio" / "ref" / f"{safe(tgt)}.wav"
            if not ref_path.exists():
                parts = [w for w in (read_clip(r) for r in ref_rows.itertuples()) if w is not None]
                if not parts:
                    continue
                sf.write(ref_path, np.concatenate(parts)[: 20 * SR], SR)
            for r in src_rows.itertuples():
                src_path = out / "audio" / "src" / f"{safe(r.clip_id)}.wav"
                if not src_path.exists():
                    w = read_clip(r)
                    if w is None:
                        continue
                    sf.write(src_path, w, SR)
                key = f"dev|{r.clip_id}->{tgt}"
                conv = out / "audio" / "conv" / f"{safe(key)}.wav"
                jobs.append({"src": str(src_path), "ref": str(ref_path), "out": str(conv)})
                rows.append({"set": "dev", "key": key, "lang": lang, "src": str(src_path), "ref": str(ref_path),
                             "out": str(conv), "text": r.text, "src_speaker": s, "tgt_speaker": tgt})
                n += 1
            if n >= a.per_lang:
                break
    natzs = V3_OUT / "gen" / "natzs"
    if natzs.exists():
        for it in load_v3_items():
            src = natzs / f"{safe(it['key'])}.wav"
            if src.exists():
                conv = out / "audio" / "conv" / f"v3_{safe(it['key'])}.wav"
                jobs.append({"src": str(src), "ref": it["enroll"], "out": str(conv)})
                rows.append({"set": "v3", "key": it["key"], "lang": it["tgt"], "src": str(src), "ref": it["enroll"],
                             "out": str(conv), "text": it["text"], "src_speaker": f"native_{it['tgt']}_{it['gender']}",
                             "tgt_speaker": it["speaker"]})
    if a.limit:
        jobs, rows = jobs[: a.limit], rows[: a.limit]
    (out / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    pd.DataFrame(rows).to_csv(out / "pairs.csv", index=False)
    print(f"{len(jobs)} conversions -> {out / 'vc_jobs.json'}", pd.DataFrame(rows).groupby(["set", "lang"]).size())


def score(a):
    from scoring.models import Speaker, Whisper
    out = RESULTS / a.run
    pairs = pd.read_csv(out / "pairs.csv")
    pairs = pairs[pairs.out.map(lambda p: Path(p).exists())]
    asr, spk = Whisper(), Speaker()
    rows = []
    for r in pairs.itertuples():
        hyp = asr(r.out, "hi" if r.lang == "bho" else r.lang)
        e_ref, w_ref = spk.sim(r.out, r.ref)
        e_src, _ = spk.sim(r.out, r.src)
        e_sr, _ = spk.sim(r.src, r.ref)
        rows.append({**r._asdict(), "hyp": hyp, "cer": cer(r.text, hyp), "ecapa": e_ref, "wavlm": w_ref,
                     "ecapa_src": e_src, "ecapa_src_ref": e_sr, "dur": sf.info(r.out).duration})
    d = pd.DataFrame(rows).drop(columns=["Index"])
    d["src_dur"] = d.src.map(lambda p: sf.info(p).duration)
    del asr, spk
    from scoring.utmos import UTMOS                # round-1 bar: "UTMOSv2 not lower" (predicted MOS)
    ut = UTMOS()
    d["utmos"] = [ut(p) for p in d.out]
    d.to_csv(out / "details.csv", index=False)     # every item, incl. the short ones (source of truth)
    short = d.src_dur < 1.0                        # one-word dev answers (0.3-0.45 s): no stable CER / speaker embedding
    print(f"excluded from the means: {int(short.sum())} items with a source clip < 1 s", flush=True)
    d = d[~short]
    s = d.groupby(["set", "lang"]).agg(n=("key", "size"), cer=("cer", "mean"), ecapa=("ecapa", "mean"),
                                       wavlm=("wavlm", "mean"), ecapa_src=("ecapa_src", "mean"),
                                       ecapa_src_ref=("ecapa_src_ref", "mean"), utmos=("utmos", "mean")).reset_index()
    s.to_csv(out / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "score"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--per_lang", type=int, default=40)
    ap.add_argument("--census_smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"prep": prep, "score": score}[a.stage](a)


if __name__ == "__main__":
    main()
