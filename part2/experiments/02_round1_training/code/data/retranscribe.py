"""Transcript check with indic-transcribe-flex (GPU): drop OmniVoice targets whose transcript the ASR disagrees with.

  python train/data/retranscribe.py [--datasets vaani] [--max_cer 0.15] [--part k --parts N] [--limit N]
  python train/data/retranscribe.py --apply        # after all parts: rewrite omni.parquet without the failures

Only the least-verified transcripts are checked by default (Vaani crowd transcripts): the wrapper decodes one
clip per call, so all ~1,900 h would cost tens of GPU-hours, and IndicVoices / IndicVoices-R carry their own
verification (report decision, dataset CER), filtered in select_clips.py. CER uses the PS normalisation.
Writes TRAIN/manifests/retranscribe/part_<k>.parquet (clip_id, hyp, cer_it); --apply keeps omni_unfiltered.parquet.
Model: models/indic-transcribe-flex (bodhan-ai, Indic Open Model License v1.0: research and fine-tuning allowed).
"""
import argparse
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import DATA, MODELS, cer  # noqa: E402
from train.paths import TRAIN  # noqa: E402

OUT = TRAIN / "manifests" / "retranscribe"


def apply(max_cer):
    omni = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    res = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("part_*.parquet"))])
    bad = set(res[res.cer_it > max_cer].clip_id)
    if not (TRAIN / "manifests" / "omni_unfiltered.parquet").exists():
        omni.to_parquet(TRAIN / "manifests" / "omni_unfiltered.parquet", index=False)
    kept = omni[~omni.clip_id.isin(bad)]
    kept.to_parquet(TRAIN / "manifests" / "omni.parquet", index=False)
    print(f"checked {len(res)} clips, median CER {res.cer_it.median():.3f}; dropped {len(bad)} (> {max_cer}); "
          f"omni {len(omni)} -> {len(kept)}")
    print(res.assign(bad=res.cer_it > max_cer).merge(omni[["clip_id", "dataset", "lang"]], on="clip_id")
          .groupby(["dataset", "lang"]).agg(n=("bad", "size"), dropped=("bad", "mean"),
                                            median_cer=("cer_it", "median")).round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["vaani"])
    ap.add_argument("--max_cer", type=float, default=0.15)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if args.apply:
        return apply(args.max_cer)

    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf
    sys.path.insert(0, str(MODELS / "indic-transcribe-flex"))
    from indic_transcribe import IndicTranscribe

    omni = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    df = omni[omni.dataset.isin(args.datasets)].iloc[args.part::args.parts]
    if args.limit:
        df = df.head(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"part_{args.part}.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["clip_id", "hyp", "cer_it"])
    df = df[~df.clip_id.isin(set(done.clip_id))]
    print(f"{len(done)} done, {len(df)} to check ({args.datasets})", flush=True)
    asr = IndicTranscribe.from_pretrained(str(MODELS / "indic-transcribe-flex"), device="cuda")
    sr_m = asr.fe.sample_rate
    rows, t0, secs = [], time.time(), 0.0
    for (parquet, rg, col), g in df.groupby(["parquet", "rg", "audio_col"]):
        audio = pq.ParquetFile(DATA / parquet).read_row_group(int(rg), columns=[col]).column(col)
        for r in g.itertuples():
            try:
                blob = audio[int(r.idx)].as_py()["bytes"]
                try:
                    wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
                    wav = wav.mean(1)
                except Exception:
                    wav, sr = librosa.load(io.BytesIO(blob), sr=None, mono=True)
                if sr != sr_m:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=sr_m)
                hyp = asr.transcribe(wav.astype(np.float32), lang=r.lang, mode="native")
                hyp = hyp if isinstance(hyp, str) else str(hyp)
                rows.append({"clip_id": r.clip_id, "hyp": hyp, "cer_it": cer(r.text, hyp)})
                secs += len(wav) / sr_m
            except Exception as e:
                print(f"failed {r.clip_id}: {e}", flush=True)
            if len(rows) % 500 == 0 and rows:
                el = time.time() - t0
                print(f"{len(rows)} clips, {len(rows) / el:.1f} clips/s, {secs / el:.0f}x real time", flush=True)
                pd.concat([done, pd.DataFrame(rows)]).to_parquet(out_path, index=False)
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                break
        if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
            print("time budget reached; re-run continues", flush=True)
            break
    res = pd.concat([done, pd.DataFrame(rows)])
    res.to_parquet(out_path, index=False)
    el = time.time() - t0
    print(f"part {args.part}: {len(rows)} new clips in {el:.0f} s ({len(rows) / max(el, 1e-9):.2f} clips/s, "
          f"{secs / max(el, 1e-9):.0f}x real time); median CER {res.cer_it.median():.3f}")


if __name__ == "__main__":
    main()
