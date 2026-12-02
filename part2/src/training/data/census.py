"""Census of every training source (CPU job): one metadata row per clip, no audio decoding.

  python -m src.training.data.census [--datasets a b ...] [--workers 15] [--limit_files N]

Writes <work>/training/shared/census/<dataset>.parquet with
  clip_id, dataset, lang, parquet (relative to data/), rg, idx, audio_col, speaker, gender, duration, text,
  transcribed, snr, c50, quality
and shared/census/census.csv (clips, hours, speakers per dataset x language x transcribed).
Durations come from the dataset's column where it has one, else from the audio header (soundfile.info on the
stored bytes; IndicTTS). Clip ids are stable: <dataset>|<lang>|<file stem>|<row group>|<row>.

Sources (hi / ta / en; no Part 1 language, never a Maithili folder), under P2_DATA_DIR:
  indicvoices hi/ta, indicvoices_r hi/ta, kathbath hi/ta, rasa hi/ta, svarah en, indictts_english en,
  vaani Hindi/Tamil (pinned revision), libritts_r en (non-Indian; Seed-VC only).
  IndicTTS hi/ta are NOT listed: their four artists are the evaluation native voices.
"""
import argparse
import ast
import io
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from include.seeding import seed_everything
from src.training import settings as S

DATA = S.DATA_DIR

LANG_DIR = {"hindi": "hi", "tamil": "ta", "Hindi": "hi", "Tamil": "ta"}
# IndicTTS-English file names carry the artist as <native language><gender>; the svarah
# file-name prefix identifies a recording session, used as a pseudo speaker id
ITTS_SPK = re.compile(r"(assamese|bengali|bodo|gujarati|hindi|kannada|malayalam|manipuri|marathi|odia|rajasthani|"
                      r"tamil|telugu)_?(male|female)", re.I)
BAD_TAG = re.compile(r"\[unintelligible\]|\[inaudible\]|<unknown_segment>", re.I)

SOURCES = {
    # name: (glob under data/, audio column, metadata columns)
    "indicvoices": ("indicvoices/*/*.parquet", "audio_filepath",
                    ["text", "duration", "speaker_id", "gender", "verification_report"]),
    "indicvoices_r": ("indicvoices_r/*/train-*.parquet", "audio",
                      ["text", "duration", "speaker_id", "gender", "snr", "c50", "cer"]),
    "kathbath": ("kathbath/*/*.parquet", "audio_filepath", ["text", "duration", "speaker_id", "gender"]),
    "rasa": ("rasa/*/*.parquet", "audio", ["text", "duration", "gender", "style", "language"]),
    "svarah": ("svarah/data/*.parquet", "audio_filepath", ["text", "duration", "gender"]),
    "indictts_english": ("indictts_english/data/*.parquet", "audio", ["text"]),
    "vaani": ("vaani/audio/{Hindi,Tamil}/*.parquet", "audio",
              ["language", "duration", "speakerID", "gender", "isTranscriptionAvailable", "transcript"]),
    "libritts_r": ("libritts_r/data/train.clean.360/*.parquet", "audio", ["text_normalized", "speaker_id"]),
}


def vaani_clean(t):
    """PS baseline transcript cleaning (steps 2-6): drop clips with unintelligible tags, strip <..> [..] {..} markup
    and '--', collapse whitespace."""
    if not t or BAD_TAG.search(t):
        return None
    t = re.sub(r"<[^>]*>|\[[^\]]*\]|\{[^}]*\}", " ", t).replace("--", " ")
    return " ".join(t.split()) or None


def expand(pattern):
    if "{" in pattern:
        head, rest = pattern.split("{", 1)
        alts, tail = rest.split("}", 1)
        return sorted(p for a in alts.split(",") for p in (DATA).glob(head + a + tail))
    return sorted(DATA.glob(pattern))


def header_duration(blob):
    import soundfile as sf
    try:
        i = sf.info(io.BytesIO(blob))
        return i.frames / i.samplerate
    except Exception:
        return float("nan")


def one_file(args):
    name, path, audio_col, cols = args
    rel = str(path.relative_to(DATA))
    pf = pq.ParquetFile(path)
    have = [c for c in cols if c in pf.schema_arrow.names]
    need_audio = name in ("indictts_english", "svarah", "libritts_r")  # durations / speaker from the stored path
    rows = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=have + ([audio_col] if need_audio else [])).to_pylist()
        for i, r in enumerate(t):
            a = r.get(audio_col) or {}
            lang = LANG_DIR.get(path.parent.name) or ("en" if name in ("svarah", "indictts_english", "libritts_r")
                                                     else None)
            text, transcribed, speaker = r.get("text"), True, r.get("speaker_id")
            dur = r.get("duration")
            snr = c50 = quality = None
            if name == "indicvoices":
                try:
                    quality = ast.literal_eval(r.get("verification_report") or "{}").get("decision")
                except Exception:
                    quality = None
            elif name == "indicvoices_r":
                snr, c50 = r.get("snr"), r.get("c50")
                m = re.findall(r"[\d.]+", str(r.get("cer")))
                quality = float(m[0]) if m else None  # dataset's own CER of its transcript
            elif name == "rasa":
                speaker = f"rasa_{lang}_{r.get('gender')}"
                quality = r.get("style")
            elif name == "svarah":
                p = os.path.basename(a.get("path") or "")
                speaker = "svarah_" + (p.split("_")[0] if "_" in p else p.split(".")[0])
                dur = r.get("duration") or header_duration(a.get("bytes"))
            elif name == "indictts_english":
                m = ITTS_SPK.search(os.path.basename(a.get("path") or ""))
                speaker = f"ittse_{m.group(1).lower()}{m.group(2).lower()}" if m else "ittse_unknown"
                dur = header_duration(a.get("bytes"))
            elif name == "vaani":
                lang = {"Hindi": "hi", "Tamil": "ta"}[path.parent.name]
                speaker = r.get("speakerID")
                text = vaani_clean(r.get("transcript")) if r.get("isTranscriptionAvailable") == "Yes" else None
                transcribed = text is not None
            elif name == "libritts_r":
                text, speaker = r.get("text_normalized"), f"libri_{r.get('speaker_id')}"
                dur = header_duration(a.get("bytes"))
            if name == "kathbath":
                speaker = f"kb_{lang}_{speaker}"
            rows.append({
                "clip_id": f"{name}|{lang}|{path.stem}|{rg}|{i}", "dataset": name, "lang": lang, "parquet": rel,
                "rg": rg, "idx": i, "audio_col": audio_col, "speaker": f"{speaker}",
                "gender": str(r.get("gender") or "").lower() or None, "duration": float(dur) if dur else float("nan"),
                "text": text if transcribed else None, "transcribed": bool(transcribed and text),
                "snr": float(snr) if snr is not None else None, "c50": float(c50) if c50 is not None else None,
                "quality": None if quality is None else str(quality),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(SOURCES))
    ap.add_argument("--workers", type=int, default=S.CENSUS_WORKERS)
    ap.add_argument("--limit-files", "--limit_files", type=int, default=0, help="smoke: first N files per dataset")
    args = ap.parse_args()
    seed_everything(0)                     # no random draw here; seeded for uniformity
    out = S.SHARED / "census"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in args.datasets:
        pattern, audio_col, cols = SOURCES[name]
        files = expand(pattern)
        if args.limit_files:
            files = files[: args.limit_files]
        print(f"{name}: {len(files)} files", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            rows = [r for part in ex.map(one_file, [(name, f, audio_col, cols) for f in files]) for r in part]
        df = pd.DataFrame(rows)
        if df.empty:
            print(f"  {name}: no rows (check the glob {pattern})", flush=True)
            continue
        df.to_parquet(out / f"{name}.parquet", index=False)
        g = df.groupby(["dataset", "lang", "transcribed"]).agg(
            clips=("clip_id", "size"), hours=("duration", lambda d: d.sum() / 3600), speakers=("speaker", "nunique"))
        summary.append(g.reset_index())
        print(g.round(1).to_string(), flush=True)
    s = pd.concat(summary)
    old = out / "census.csv"
    if old.exists() and set(args.datasets) != set(SOURCES):
        prev = pd.read_csv(old)
        s = pd.concat([prev[~prev.dataset.isin(args.datasets)], s])
    s.to_csv(old, index=False)
    print("\n" + s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
