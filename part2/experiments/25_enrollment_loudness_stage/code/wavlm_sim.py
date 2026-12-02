"""WavLM-SV speaker similarity after the loudness processing (amplitude study, 2026-12-01).

Metric = the project's definition (scoring/models.py Speaker): microsoft/wavlm-base-plus-sv x-vector embeddings of 16 kHz audio (clips under
1 s padded to 1 s), L2-normalised, similarity = cosine. Two ways of loading the audio:
  proj  as the project does (common.load16): mono 24 kHz, PEAK-NORMALISED to 0.9, resampled to 16 kHz  -> blind to the level of the file
  raw   the same without the peak normalisation (the amplitude as stored)                                 -> shows any sensitivity to level

Versions per file (the 24 Hindi and English enrollments): original, denoised, phrase stage v3, event stage v3 (the final before the make-up
gain), final v4 (with the make-up gain and limiter). Reported: cosine of each version to the original, and to the denoised version (which isolates
the loudness processing from the denoising); paired differences with 95 % bootstrap intervals over files (5,000 resamples, seed 0).
Controls: the original scaled by -6 and -12 dB (a pure gain; 8 files), and different-speaker pairs among the originals (for scale).

    <venv>/bin/python wavlm_sim.py --model <path>/wavlm-base-plus-sv
"""
import argparse
import csv
import itertools
import statistics as st
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoFeatureExtractor, WavLMForXVector

HERE = Path(__file__).parent
SR = 24000
VERS = {"original": "dn_src/original", "denoised": "dn_src/denoised", "phrase_stage": "dn_loudnessexa_v3",
        "event_stage": "dn_spike_v3", "final": "dn_final_v4"}


def peak(w):
    return (w / (np.max(np.abs(w)) + 1e-7) * 0.9).astype(np.float32)


def load16(path, mode, gain_db=0.0):
    w = librosa.load(str(path), sr=SR)[0] * 10 ** (gain_db / 20)
    if mode == "proj":
        w = peak(w)
    return librosa.resample(w, orig_sr=SR, target_sr=16000)


def boot(d, n=5000, seed=0):
    d = np.asarray(d, dtype=float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--langs", default="hi,en")
    a = ap.parse_args()
    for line in open(Path(a.model) / "README.md", encoding="utf-8"):
        if "threshold" in line.lower():
            print("model card:", line.strip()[:160])
            break
    feat = AutoFeatureExtractor.from_pretrained(a.model)
    sv = WavLMForXVector.from_pretrained(a.model).eval()
    print(f"torch threads: {torch.get_num_threads()}")

    @torch.inference_mode()
    def emb(wav):
        if len(wav) < 16000:
            wav = np.pad(wav, (0, 16000 - len(wav)))
        x = feat(wav, sampling_rate=16000, return_tensors="pt")
        return F.normalize(sv(**x).embeddings, dim=-1).squeeze(0).numpy()

    names = sorted(p.stem for p in (HERE / VERS["original"]).glob("*.wav") if p.stem[:2] in a.langs.split(","))
    E = {}
    for k, n in enumerate(names, 1):
        for mode in ("proj", "raw"):
            for v, d in VERS.items():
                E[(n, mode, v)] = emb(load16(HERE / d / f"{n}.wav", mode))
        print(f"  embedded {k}/{len(names)} {n}", flush=True)
    ctrl_files = names[::3]
    for n in ctrl_files:
        for mode in ("proj", "raw"):
            for g in (-6, -12):
                E[(n, mode, f"gain{g}")] = emb(load16(HERE / VERS["original"] / f"{n}.wav", mode, g))

    rows = []
    for n in names:
        for mode in ("proj", "raw"):
            for v in VERS:
                rows.append(dict(speaker=n, mode=mode, version=v, cos_to_original=float(E[(n, mode, v)] @ E[(n, mode, "original")]),
                                 cos_to_denoised=float(E[(n, mode, v)] @ E[(n, mode, "denoised")])))
    with open(HERE / "wavlm_similarity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

    rep = {r["speaker"]: r for r in csv.DictReader(open(HERE / "dn_final_v4_report.csv"))}
    print(f"\n{len(names)} files; cosine similarity of each version\n")
    for mode, label in (("proj", "proj (the project's loading: peak-normalised)"), ("raw", "raw (amplitude as stored)")):
        print(f"=== {label}")
        print(f"{'version':14} {'to the original: mean':>22} {'min':>7} {'p5':>7}   {'to the denoised: mean':>22} {'min':>7}")
        for v in VERS:
            co = np.array([E[(n, mode, v)] @ E[(n, mode, "original")] for n in names]); cd = np.array([E[(n, mode, v)] @ E[(n, mode, "denoised")] for n in names])
            print(f"{v:14} {co.mean():22.4f} {co.min():7.4f} {np.percentile(co, 5):7.4f}   {cd.mean():22.4f} {cd.min():7.4f}")
        print("paired difference in similarity to the original, version minus denoised (mean, 95% CI over files):")
        base = np.array([E[(n, mode, "denoised")] @ E[(n, mode, "original")] for n in names])
        for v in ("phrase_stage", "event_stage", "final"):
            d = np.array([E[(n, mode, v)] @ E[(n, mode, "original")] for n in names]) - base
            lo, hi = boot(d)
            print(f"  {v:14} {d.mean():+.5f}  [{lo:+.5f}, {hi:+.5f}]")
        print()
    print("=== controls")
    for mode in ("proj", "raw"):
        for g in (-6, -12):
            c = [E[(n, mode, f"gain{g}")] @ E[(n, mode, "original")] for n in ctrl_files]
            print(f"  pure gain {g:>3} dB, {mode:4}: cosine to the original min {min(c):.5f}, mean {np.mean(c):.5f} (n={len(c)})")
    pairs = {"same gender": [], "different gender": []}
    for x, y in itertools.combinations(names, 2):
        pairs["same gender" if x.split("_")[1] == y.split("_")[1] else "different gender"].append(float(E[(x, "proj", "original")] @ E[(y, "proj", "original")]))
    for k, v in pairs.items():
        print(f"  different speakers, {k:16} (n={len(v)}): mean {np.mean(v):.3f}, p95 {np.percentile(v, 95):.3f}, max {max(v):.3f}")

    print("\n=== files with the lowest similarity of the final to the original (proj)  [loudness-processing effect = to the denoised]")
    lo = sorted(names, key=lambda n: E[(n, "proj", "final")] @ E[(n, "proj", "original")])[:8]
    print(f"{'speaker':17} {'orig->denoised':>14} {'orig->final':>11} {'denoised->final':>15} {'final raw':>10} {'gain dB':>7} {'limiter GR dB':>13}")
    for n in lo:
        print(f"{n:17} {E[(n,'proj','denoised')] @ E[(n,'proj','original')]:14.4f} {E[(n,'proj','final')] @ E[(n,'proj','original')]:11.4f} "
              f"{E[(n,'proj','final')] @ E[(n,'proj','denoised')]:15.4f} {E[(n,'raw','final')] @ E[(n,'raw','original')]:10.4f} {float(rep[n]['gain_applied_db']):7.2f} {float(rep[n]['limiter_max_reduction_db']):13.2f}")
    x = [1 - E[(n, "proj", "final")] @ E[(n, "proj", "denoised")] for n in names]
    for key, lab in (("gain_applied_db", "make-up gain"), ("limiter_max_reduction_db", "limiter reduction")):
        r, pv = spearmanr([float(rep[n][key]) for n in names], x)
        print(f"Spearman, {lab} vs the similarity drop caused by the loudness processing (1 - cos(denoised, final)): rho {r:+.2f} (p={pv:.2f}, n={len(names)})")


if __name__ == "__main__":
    main()
