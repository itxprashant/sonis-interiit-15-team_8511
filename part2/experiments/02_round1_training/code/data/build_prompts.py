"""Prompts for the OmniVoice training pairs (Track A).

For every target speaker X (TRAIN/manifests/omni.parquet):
  real_k  a real clip of X (k = 0, 1)                                         -> layouts plain/real-ref (cp0), mix
  nat_k   1-2 clips (<= 10 s) of a native donor Y (same language, same gender as X, k = 0, 1), converted into X's voice
  xl_0    1-2 clips (<= 10 s) of a donor Z of ANOTHER language (same gender), converted into X's voice
  mix_k   real_0 + 0.3 s + nat_k                                              -> the inference (pvc_mix) layout
Conversions use base Seed-VC in round 1 (pipeline/seedvc.py jobs), reference = X's real_0 + real_1 (<= 25 s).

Stages
  plan      CPU   choose clips and donors -> TRAIN/prompts/plan.parquet, export list, Seed-VC jobs split in N parts
  export    CPU   decode the needed clips from parquet to 24 kHz wav (TRAIN/wav/)          [--part k --parts N]
  (convert) GPU   python pipeline/seedvc.py jobs TRAIN/prompts/vc_jobs_<k>.json  (svc env)  [one job per part]
  assemble  CPU   concatenate into prompt wavs + texts -> TRAIN/prompts/prompts.parquet

  python train/data/build_prompts.py plan [--max_convert_speakers 2500] [--convert_parts 4]
  python train/data/build_prompts.py export [--part k --parts N]
  python train/data/build_prompts.py assemble
"""
import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import DATA, GAP, SR, load24, safe  # noqa: E402
from train.paths import TRAIN  # noqa: E402

P = TRAIN / "prompts"
WAV = TRAIN / "wav"
CONV = TRAIN / "conv"
DONOR_MAX_SEC = 10.0


def wav_path(clip_id):
    return WAV / f"{safe(clip_id)}.wav"


def pick_clips(g, rng, max_sec, n_max=2):
    g = g[g.duration <= max_sec].sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    out, tot = [], 0.0
    for r in g.itertuples():
        if out and tot + r.duration > max_sec:
            break
        out.append(r)
        tot += r.duration
        if len(out) >= n_max:
            break
    return out


def stage_plan(args):
    rng = np.random.default_rng(args.seed)
    omni = pd.read_parquet(TRAIN / "manifests" / "omni.parquet")
    omni["g"] = omni.gender.fillna("").str[0].replace({"": "u", "0": "f", "1": "m"})
    by_spk = {s: g for s, g in omni.groupby("speaker")}
    pool = defaultdict(list)          # (lang, gender) -> speakers with >= 2 clips <= 10 s
    for s, g in by_spk.items():
        if (g.duration <= DONOR_MAX_SEC).sum() >= 1:
            pool[(g.lang.iloc[0], g.g.iloc[0])].append(s)
    speakers = sorted(s for s, g in by_spk.items() if len(g) >= 3)   # real_0, real_1 and >= 1 target
    rng.shuffle(speakers)
    conv_set = set(speakers[: args.max_convert_speakers])

    rows, jobs, export = [], [], set()
    for s in speakers:
        g = by_spk[s]
        lang, gen = g.lang.iloc[0], g.g.iloc[0]
        reals = g.sort_values("duration").iloc[[len(g) // 3, 2 * len(g) // 3]]
        for k, r in enumerate(reals.itertuples()):
            rows.append({"prompt_id": f"{s}|real_{k}", "speaker": s, "lang": lang, "layout": "real", "k": k,
                         "parts": [r.clip_id], "converted": [False], "texts": [r.text], "prompt_lang": lang})
            export.add(r.clip_id)
        if s not in conv_set:
            continue
        ref_wav = str(P / "refs" / f"{safe(s)}.wav")
        donors = {}
        same = [d for d in pool.get((lang, gen), []) + (pool.get((lang, "u"), []) if gen == "u" else []) if d != s]
        other = [d for (lg, gg), ds in pool.items() if lg != lang and (gg == gen or gen == "u") for d in ds]
        if len(same) >= 2:
            for k, d in enumerate(rng.choice(same, 2, replace=False)):
                donors[f"nat_{k}"] = (d, lang)
        if other:
            d = other[int(rng.integers(len(other)))]
            donors["xl_0"] = (d, by_spk[d].lang.iloc[0])
        for name, (d, dlang) in donors.items():
            clips = pick_clips(by_spk[d], rng, DONOR_MAX_SEC)
            outs = []
            for j, c in enumerate(clips):
                out = str(CONV / f"{safe(s)}__{name}_{j}.wav")
                jobs.append({"src": str(wav_path(c.clip_id)), "ref": ref_wav, "out": out})
                export.add(c.clip_id)
                outs.append(out)
            layout, k = name.split("_")
            rows.append({"prompt_id": f"{s}|{name}", "speaker": s, "lang": lang, "layout": layout, "k": int(k),
                         "parts": outs, "converted": [True] * len(outs), "texts": [c.text for c in clips],
                         "prompt_lang": dlang, "donor": d})
            if layout == "nat":
                rows.append({"prompt_id": f"{s}|mix_{k}", "speaker": s, "lang": lang, "layout": "mix", "k": int(k),
                             "parts": [reals.iloc[0].clip_id] + outs, "converted": [False] + [True] * len(outs),
                             "texts": [reals.iloc[0].text] + [c.text for c in clips], "prompt_lang": lang,
                             "donor": d})
    P.mkdir(parents=True, exist_ok=True)
    plan = pd.DataFrame(rows)
    plan.to_parquet(P / "plan.parquet", index=False)
    pd.DataFrame({"clip_id": sorted(export)}).to_parquet(P / "export.parquet", index=False)
    refs = {s: [by_spk[s].sort_values("duration").iloc[[len(by_spk[s]) // 3, 2 * len(by_spk[s]) // 3]].clip_id.tolist()]
            for s in conv_set}
    (P / "refs.json").write_text(json.dumps({s: v[0] for s, v in refs.items()}))
    parts = np.array_split(np.arange(len(jobs)), args.convert_parts)
    for k, idx in enumerate(parts):
        (P / f"vc_jobs_{k}.json").write_text(json.dumps([jobs[i] for i in idx]))
    print(f"{len(speakers)} speakers, {len(conv_set)} with converted prompts; {len(plan)} prompts "
          f"({plan.layout.value_counts().to_dict()}); {len(export)} clips to export; {len(jobs)} conversions in "
          f"{args.convert_parts} parts")


def stage_export(args):
    import pyarrow.parquet as pq
    import soundfile as sf
    import librosa
    census = pd.concat([pd.read_parquet(p) for p in sorted((TRAIN / "census").glob("*.parquet"))])
    need = pd.read_parquet(P / "export.parquet").merge(census, on="clip_id")
    need = need.iloc[args.part::args.parts]
    need = need[[not wav_path(c).exists() for c in need.clip_id]]
    WAV.mkdir(parents=True, exist_ok=True)
    n = 0
    for (parquet, rg, col), g in need.groupby(["parquet", "rg", "audio_col"]):
        audio = pq.ParquetFile(DATA / parquet).read_row_group(int(rg), columns=[col]).column(col)
        for r in g.itertuples():
            try:
                blob = audio[int(r.idx)].as_py()["bytes"]
                try:
                    wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
                    wav = wav.mean(1)
                except Exception:  # m4a etc.: librosa / audioread
                    wav, sr = librosa.load(io.BytesIO(blob), sr=None, mono=True)
                if sr != SR:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
                wav = wav / (np.abs(wav).max() + 1e-7) * 0.9
                sf.write(wav_path(r.clip_id), wav.astype(np.float32), SR, subtype="PCM_16")
                n += 1
            except Exception as e:
                print(f"export failed {r.clip_id}: {e}", flush=True)
    print(f"exported {n} clips (part {args.part}/{args.parts})")
    # X's conversion reference: real_0 + real_1, <= 25 s
    if args.part == 0:
        import soundfile as sf
        (P / "refs").mkdir(parents=True, exist_ok=True)
        for s, clips in json.loads((P / "refs.json").read_text()).items():
            out = P / "refs" / f"{safe(s)}.wav"
            if out.exists() or not all(wav_path(c).exists() for c in clips):
                continue
            wav = np.concatenate([load24(wav_path(clips[0])), GAP, load24(wav_path(clips[1]))])[: 25 * SR]
            sf.write(out, wav, SR, subtype="PCM_16")


def stage_assemble(args):
    import soundfile as sf
    plan = pd.read_parquet(P / "plan.parquet")
    (P / "wav").mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for r in plan.itertuples():
        paths = [Path(p) if conv else wav_path(p) for p, conv in zip(r.parts, r.converted)]
        if not all(p.exists() for p in paths):
            missing += 1
            continue
        out = P / "wav" / f"{safe(r.prompt_id)}.wav"
        if not out.exists():
            parts = []
            for p in paths:
                parts += [load24(p), GAP]
            sf.write(out, np.concatenate(parts[:-1]), SR, subtype="PCM_16")
        rows.append({"prompt_id": r.prompt_id, "speaker": r.speaker, "lang": r.lang, "layout": r.layout, "k": r.k,
                     "prompt_lang": r.prompt_lang, "wav": str(out), "text": " ".join(t.strip() for t in r.texts),
                     "real_clip": None if r.layout in ("nat", "xl") else r.parts[0]})
    df = pd.DataFrame(rows)
    df.to_parquet(P / "prompts.parquet", index=False)
    print(f"{len(df)} prompts assembled ({df.layout.value_counts().to_dict()}), {missing} skipped (parts missing)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "export", "assemble"])
    ap.add_argument("--max_convert_speakers", type=int, default=100000)  # all speakers (2026-10-29)
    ap.add_argument("--convert_parts", type=int, default=16)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"plan": stage_plan, "export": stage_export, "assemble": stage_assemble}[a.stage](a)
