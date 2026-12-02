#!/usr/bin/env python3
"""Delivery evaluator (Part 4 optional direction): pace and question-by-pitch for Hindi and Tamil TTS.

  python -m delivery.score --input_manifest inputs/manifest.csv --output delivery.csv

Reads the Part 4 manifest (clip_id, audio_path, language, text; audio paths relative to the manifest's folder).
Optional columns: requested_pace (slow / normal / fast) and question (1 if the clip should be a question).
When 'question' is absent, a text whose last sentence ends in '?' is taken as a question.
Writes one row per clip:
  articulation_rate   syllables per second of active speech (pauses and silence removed)
  pace_label          slow / normal / fast against native read speech (FLEURS percentiles 10 / 90, params.json)
  pace_ok             1 / 0 when requested_pace is given, else empty
  final_rise_st       final pitch rise in semitones (last 200 ms of voiced speech vs the 500 ms before)
  ends_high           1 if final_rise_st is above the threshold chosen on dev data (params.json)
  question_expected   1 / 0;   prosody_ok  1 if ends_high matches question_expected
Nothing is trained; no model is downloaded. Every row gets an output: an unreadable clip is listed with empty
measures and the reason in 'note'. This file is separate from the Part 4 scores (the PS output contract has no
delivery criterion).
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import soundfile as sf

from .core import final_rise, pace

PARAMS = json.loads((Path(__file__).resolve().parent / "params.json").read_text())


def mono16(path):
    y, sr = sf.read(path, dtype="float64", always_2d=True)
    return y.mean(1), sr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    man_path = Path(a.input_manifest)
    m = pd.read_csv(man_path, dtype=str, keep_default_na=False)
    rows = []
    for r in m.to_dict("records"):
        lang = r.get("language", "")
        row = dict(clip_id=r["clip_id"], language=lang, articulation_rate="", pace_label="", pace_ok="",
                   final_rise_st="", ends_high="", question_expected="", prosody_ok="", note="")
        try:
            if lang not in PARAMS["norms"]:
                raise ValueError(f"language {lang!r} not supported")
            y, sr = mono16(man_path.parent / r["audio_path"])
            p = pace(y, sr, r.get("text", ""), lang, min_pause=PARAMS["min_pause_s"])
            n = PARAMS["norms"][lang]
            ar = p["articulation_rate"]
            if not math.isnan(ar):
                label = "slow" if ar < n["p10"] else "fast" if ar > n["p90"] else "normal"
                row.update(articulation_rate=round(ar, 3), pace_label=label)
                req = r.get("requested_pace", "").strip().lower()
                if req in ("slow", "normal", "fast"):
                    row["pace_ok"] = int(req == label)
            if p["n_other"]:
                row["note"] = f"{p['n_other']} non-script characters not counted"
            fr = final_rise(y, sr)
            q = r.get("question", "").strip()
            qe = int(q in ("1", "true", "yes")) if q else int(str(r.get("text", "")).strip().endswith("?"))
            row["question_expected"] = qe
            if not math.isnan(fr):
                hi = int(fr > PARAMS["rise_threshold_st"][lang])
                row.update(final_rise_st=round(fr, 3), ends_high=hi, prosody_ok=int(hi == qe))
            else:
                row["note"] = (row["note"] + "; " if row["note"] else "") + "too little voiced speech for pitch"
        except Exception as err:                              # never drop a row
            row["note"] = f"{type(err).__name__}: {err}"
        rows.append(row)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
