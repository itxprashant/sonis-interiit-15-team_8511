"""Score paired raw/denoised WAVs with Microsoft's DNSMOS P.835 ONNX model.

Uses the same 9.01-second repeated-audio windows, 1-second hop, and non-personalized
P.835 polynomial calibration as DNS-Challenge/DNSMOS/dnsmos_local.py. The separate
P.808 overall model is omitted because this trial only needs SIG, BAK, and OVRL.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly


HERE = Path(__file__).resolve().parent
EXPECTED_MODEL_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
SR = 16000
WINDOW_SAMPLES = int(9.01 * SR)
CALIBRATION = {
    "sig": [-0.08397278, 1.22083953, 0.0052439],
    "bak": [-0.13166888, 1.60915514, -0.39604546],
    "ovrl": [-0.06766283, 1.11546468, 0.04602535],
}
FIELDS = ["file", "sig_before", "bak_before", "ovrl_before",
          "sig_after", "bak_after", "ovrl_after",
          "delta_sig", "delta_bak", "delta_ovrl"]


def read_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != SR:
        divisor = math.gcd(sample_rate, SR)
        audio = resample_poly(audio, SR // divisor, sample_rate // divisor).astype(np.float32)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {path}")
    return audio


def score(audio, session):
    # The reference implementation repeats short clips to the model's window size.
    repeated = audio
    while len(repeated) < WINDOW_SAMPLES:
        repeated = np.concatenate((repeated, repeated))
    windows = int(np.floor(len(repeated) / SR) - 9.01) + 1
    if windows < 1:
        raise ValueError("No complete DNSMOS window")
    outputs = []
    input_name = session.get_inputs()[0].name
    for offset in range(windows):
        segment = repeated[offset * SR:offset * SR + WINDOW_SAMPLES]
        if len(segment) != WINDOW_SAMPLES:
            continue
        values = session.run(None, {input_name: segment[np.newaxis, :].astype(np.float32)})[0][0]
        outputs.append(values)
    if not outputs:
        raise ValueError("No DNSMOS predictions")
    raw_windows = np.asarray(outputs)
    return {name: float(np.mean(np.polyval(CALIBRATION[name], raw_windows[:, index])))
            for index, name in enumerate(("sig", "bak", "ovrl"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE)
    parser.add_argument("--denoised-dir", type=Path, default=HERE / "denoised_deepfilternet2")
    parser.add_argument("--model", type=Path, default=HERE / "models/sig_bak_ovr.onnx")
    parser.add_argument("--output", type=Path, default=HERE / "dnsmos_scores.csv")
    args = parser.parse_args()
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != EXPECTED_MODEL_SHA256:
        raise ValueError("DNSMOS model checksum differs from the verified trial model")
    inputs = sorted(args.input_dir.glob("*.wav"))
    if not inputs:
        raise ValueError("No WAV files in input directory")
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    rows = []
    for path in inputs:
        paired = args.denoised_dir / path.name
        if not paired.is_file():
            raise FileNotFoundError(paired)
        before, after = score(read_audio(path), session), score(read_audio(paired), session)
        row = {"file": path.name}
        row.update({f"{name}_before": before[name] for name in CALIBRATION})
        row.update({f"{name}_after": after[name] for name in CALIBRATION})
        row.update({f"delta_{name}": after[name] - before[name] for name in CALIBRATION})
        rows.append(row)
        print(f"{path.name}: BAK {before['bak']:.3f} -> {after['bak']:.3f}; "
              f"SIG {before['sig']:.3f} -> {after['sig']:.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} paired scores to {args.output}")


if __name__ == "__main__":
    main()
