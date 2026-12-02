#!/usr/bin/env python3
"""Build a stress manifest from real Part 4 clips: every awkward input another team's set could contain.
Then run the scorer on it and check the contract (tests/check_stress.py).

  python -m pronunciation.tests.make_stress --source ../PART_FOUR_DATASET --out pronunciation/validation/stress
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.source), Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "inputs/audio").mkdir(parents=True)
    man = pd.read_csv(src / "inputs/manifest.csv", dtype=str, keep_default_na=False)
    hi = man[(man.language == "Hindi") & (man.target_word != "")].iloc[0]
    ta = man[(man.language == "Tamil") & (man.target_word != "")].iloc[0]
    hi_plain = man[(man.language == "Hindi") & (man.target_word == "")].iloc[0]
    rows = []

    def add(cid, audio, lang, text, tw="", ct="", expect="ok"):
        rows.append(dict(clip_id=cid, audio_path=audio, language=lang, text=text, reference_audio_path="",
                         target_word=tw, contrast=ct, expect=expect))

    def copy(r, name):
        shutil.copy(src / "inputs" / r.audio_path, out / "inputs/audio" / name)
        return f"audio/{name}"

    w_hi, w_ta, w_plain = copy(hi, "hi.wav"), copy(ta, "ta.wav"), copy(hi_plain, "hi_plain.wav")
    wav, sr = sf.read(src / "inputs" / hi.audio_path)
    # 48 kHz stereo float version of the same clip
    from scipy.signal import resample_poly
    w48 = resample_poly(wav, 2, 1) if sr == 24000 else wav
    sf.write(out / "inputs/audio/hi_48k_stereo.wav", np.stack([w48, w48], 1), 48000, subtype="FLOAT")
    # AAC (m4a) and FLAC versions
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(src / "inputs" / hi.audio_path),
                    str(out / "inputs/audio/hi.m4a")], check=True)
    sf.write(out / "inputs/audio/hi.flac", wav, sr)
    sf.write(out / "inputs/audio/tiny.wav", np.zeros(800), 16000)                 # 0.05 s
    sf.write(out / "inputs/audio/silence.wav", np.zeros(16000 * 3), 16000)        # 3 s of silence

    add("normal_hi", w_hi, "Hindi", hi.text, hi.target_word, hi.contrast)
    add("normal_ta", w_ta, "Tamil", ta.text, ta.target_word, ta.contrast)
    add("no_pair_hi", w_plain, "Hindi", hi_plain.text)
    add("lang_codes_hi", w_hi, " hi ", hi.text, hi.target_word, hi.contrast)
    add("lang_upper_ta", w_ta, "TAMIL", ta.text, ta.target_word, ta.contrast)
    add("lang_native_ta", w_ta, "தமிழ்", ta.text, ta.target_word, ta.contrast)
    add("swapped_pair_hi", w_hi, "Hindi", hi.text, hi.contrast, hi.target_word)  # contrast is in the text
    add("word_absent_hi", w_hi, "Hindi", hi.text, "कमल", "कामल")
    add("one_word_hi", w_hi, "Hindi", hi.text, hi.target_word, "")
    add("punct_target_hi", w_hi, "Hindi", hi.text, hi.target_word + "।", " " + hi.contrast + " ")
    add("digits_latin_hi", w_hi, "Hindi", hi.text + " 25 OTP", hi.target_word, hi.contrast)
    add("only_latin", w_hi, "Hindi", "hello world 123", expect="fallback")
    add("empty_text", w_hi, "Hindi", "", expect="fallback")
    add("stereo_48k", "audio/hi_48k_stereo.wav", "Hindi", hi.text, hi.target_word, hi.contrast)
    add("aac_m4a", "audio/hi.m4a", "Hindi", hi.text, hi.target_word, hi.contrast, expect="ok_or_fallback")
    add("flac", "audio/hi.flac", "Hindi", hi.text, hi.target_word, hi.contrast)
    add("tiny_audio", "audio/tiny.wav", "Hindi", hi.text, hi.target_word, hi.contrast, expect="fallback")
    add("silence", "audio/silence.wav", "Tamil", ta.text, ta.target_word, ta.contrast)
    add("missing_file", "audio/nope.wav", "Hindi", hi.text, hi.target_word, hi.contrast, expect="fallback")
    add("english", w_hi, "English", "hello", expect="fallback")
    add("dup_id", w_hi, "Hindi", hi.text)
    add("dup_id", w_ta, "Tamil", ta.text)
    m = pd.DataFrame(rows)
    m.drop(columns="expect").to_csv(out / "inputs/manifest.csv", index=False)
    m[["clip_id", "expect"]].to_csv(out / "expect.csv", index=False)
    print(f"wrote {len(m)} stress rows -> {out}")


if __name__ == "__main__":
    main()
