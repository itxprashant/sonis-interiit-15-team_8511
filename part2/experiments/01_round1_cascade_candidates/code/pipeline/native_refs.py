"""Rebuild the native IndicTTS references on this cluster (omni env, CPU).

The L4 run chose, per target language and gender, IndicTTS clips of 3–10 s (12–20 s in total, 0.3 s gaps,
no eval sentence): their ids are in ASSETS/v3/native_ref.json, their metadata in ASSETS/v3/clips.json.
Here the same clips are found by exact (normalised transcript, gender) match in the IndicTTS parquet mirrors
under data/, written to ASSETS/native/clips/, and joined into ASSETS/native/<lang>_<gender>.wav, with
ASSETS/native/{native_ref,clips}.json. Clips already on disk are skipped.

  python pipeline/native_refs.py
"""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa  # noqa: E402
import soundfile as sf  # noqa: E402

from common import DATA, NATIVE_DIR, SR, V3, norm_text, peak, write_concat  # noqa: E402

INDICTTS = {"hi": DATA / "indictts_hindi" / "data", "ta": DATA / "indictts_tamil" / "data"}


def main():
    import pyarrow.parquet as pq

    clips = {c["id"]: c for c in json.loads((V3 / "clips.json").read_text())}
    native_ref = json.loads((V3 / "native_ref.json").read_text())
    need = {cid: clips[cid] for ref in native_ref.values() for cid in ref["ids"]}
    (NATIVE_DIR / "clips").mkdir(parents=True, exist_ok=True)
    gender_id = {"female": 0, "male": 1}
    for lang, root in INDICTTS.items():
        want = {(norm_text(c["text"]), gender_id[c["gender"]]): cid for cid, c in need.items()
                if c["lang"] == lang and not (NATIVE_DIR / "clips" / f"{cid}.wav").exists()}
        for f in sorted(root.glob("*.parquet")):
            if not want:
                break
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                meta = pf.read_row_group(rg, columns=["text", "gender"]).to_pydict()
                hits = [(i, want[(norm_text(t), g)]) for i, (t, g) in enumerate(zip(meta["text"], meta["gender"]))
                        if (norm_text(t), g) in want]
                if not hits:
                    continue
                audio = pf.read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
                for i, cid in hits:
                    wav, sr = sf.read(io.BytesIO(audio[i]["bytes"]), dtype="float32")
                    if wav.ndim > 1:
                        wav = wav.mean(axis=-1)
                    wav = peak(librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav)
                    sf.write(NATIVE_DIR / "clips" / f"{cid}.wav", wav, SR, subtype="PCM_16")
                    print(f"  {cid}: {len(wav) / SR:.2f} s here, {need[cid]['duration']:.2f} s on the L4 ({f.name})")
                    want = {k: v for k, v in want.items() if v != cid}
        if want:
            raise SystemExit(f"no transcript match for {sorted(want.values())}")

    out = {}
    for artist, ref in native_ref.items():
        path = NATIVE_DIR / f"{artist}.wav"
        sec = write_concat([NATIVE_DIR / "clips" / f"{cid}.wav" for cid in ref["ids"]], path)
        out[artist] = {**ref, "path": str(path), "sec_here": round(sec, 2)}
        print(f"{artist}: {out[artist]['sec_here']} s here, {ref['sec']} s on the L4")
    (NATIVE_DIR / "native_ref.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    clip_rows = [{**need[cid], "path": str(NATIVE_DIR / "clips" / f"{cid}.wav"),
                  "duration": sf.info(str(NATIVE_DIR / "clips" / f"{cid}.wav")).duration} for cid in need]
    (NATIVE_DIR / "clips.json").write_text(json.dumps(clip_rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
