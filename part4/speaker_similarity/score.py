"""CLI: python -m speaker_similarity.score --input_manifest M.csv --output_scores S.csv [--method M] [--no_explain]

Writes one row per manifest row: clip_id,criterion,score with criterion == speaker_similarity.
A row is never skipped and the score is never NaN: unusable reference/clip -> neutral score + stderr line.
With the deployed methods (campp_ecapa default, campp_as) it also writes <S>_explanations.csv: per clip a
verdict, a calibrated match probability and how pitch level, pitch movement, voice tone and timbre compare
with the reference (speaker_similarity/final.py).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

from naturalness.common import load_audio_16k

from . import combined as comb
from . import final as fin
from .engine import Engine

CRITERION = "speaker_similarity"
MIN_REF_SECONDS = 0.5


def log(msg: str) -> None:
    print(f"[speaker_similarity] {msg}", file=sys.stderr)


def read_audio(path: Path) -> np.ndarray:
    """Any WAV/FLAC/OGG via soundfile, anything else via PyAV; mono 16 kHz float32."""
    try:
        return load_audio_16k(path)
    except Exception:
        import av
        from math import gcd

        from scipy.signal import resample_poly

        with av.open(str(path)) as c:
            st = c.streams.audio[0]
            parts = [f.to_ndarray().astype(np.float32) for f in c.decode(st)]
            sr = st.rate
        if not parts:
            raise ValueError("no audio frames")
        x = np.concatenate(parts, axis=1)
        if x.dtype.kind != "f":
            x = x / 32768.0
        x = x.mean(0)
        if sr != 16000:
            g = gcd(sr, 16000)
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        return x[: 30 * 16000]


def resolve(p: str, manifest: Path) -> Path | None:
    if not p or not p.strip():
        return None
    q = Path(p.strip())
    if q.is_absolute():
        return q if q.exists() else None
    for base in (manifest.parent, manifest.parent.parent, Path.cwd()):
        if (base / q).exists():
            return base / q
    return None


class Scorer:
    def __init__(self, method: str, device: str = "cpu", explain: bool = True):
        self.method = method
        self.final = None
        if method in fin.METHODS:  # deployed CAM++ (+ ECAPA) scorer with explanations
            self.final = fin.FinalScorer(method, explain=explain)
            self.engine = None
        else:
            self.engine = Engine(device=device)
            # AS-normed components need a cohort file built on development data; those files are not shipped, and a
            # blend without them would quietly lose components (or every clip would get the neutral score)
            missing = sorted({f"speaker_similarity/cohort_{c[:-3]}_r{int(self.engine.robust)}.npz"
                              for c in comb.components_for(method, self.engine.params)
                              if c.endswith("_as") and self.engine.cohort(c[:-3]) is None})
            if missing:
                raise SystemExit(f"--method {method} is a development method: it needs the AS-norm cohort file(s) "
                                 f"{', '.join(missing)}, which are not shipped. The system's method is campp_ecapa "
                                 "(the default); the other methods that run from shipped files are campp_as, "
                                 "melbin, wavlm_sv, unispeech_sv, ecapa, pitch, combined and ensemble.")
        self._audio: dict = {}
        self.last_explanation: dict | None = None

    def neutral(self) -> float:
        if self.final is not None:
            return self.final.neutral
        return float(self.engine.params["neutral"][self.method])

    # cached per path; None means unusable (reason logged once)
    def audio(self, path: Path | None, what: str):
        if path is None:
            return None
        key = str(path)
        if key not in self._audio:
            try:
                a = read_audio(path)
                if len(a) < int(MIN_REF_SECONDS * 16000) or not np.all(np.isfinite(a)) or np.abs(a).max() < 1e-5 or float(np.sqrt(np.mean(a * a))) < 1e-4:
                    log(f"{what} {path.name}: too short or silent")
                    a = None
                else:
                    idx = np.flatnonzero(np.abs(a) > 1e-4)
                    if len(idx):
                        pad = int(0.05 * 16000)
                        trimmed = a[max(0, int(idx[0]) - pad) : min(len(a), int(idx[-1]) + pad + 1)]
                        if len(trimmed) >= int(MIN_REF_SECONDS * 16000):
                            a = trimmed
            except Exception as e:  # unreadable / corrupt
                log(f"{what} {path.name}: unreadable ({type(e).__name__}: {e})")
                a = None
            self._audio[key] = a
        return self._audio[key]

    def score(self, clip: Path | None, ref: Path | None) -> tuple[float, str | None]:
        """Return (score, fallback_reason or None)."""
        ca = self.audio(clip, "clip")
        ra = self.audio(ref, "reference")
        self.last_explanation = None
        if ca is None:
            return self.neutral(), "clip unusable"
        if ra is None:
            return self.neutral(), "reference unusable"
        if self.final is not None:
            res = self.final.pair(str(ref), ra, str(clip), ca)
            if res is None:
                return self.neutral(), "embedding failed (too little speech)"
            self.last_explanation = res
            return float(res["score"]), None
        s = self.engine.pair(self.method, str(ref), ra, str(clip), ca)
        if s is None or not math.isfinite(s):
            return self.neutral(), "feature extraction failed (too little speech / voicing / model unavailable)"
        return float(s), None


EXPLAIN_COLS = ["clip_id", "verdict", "p_same", "models_agree", "f0_med_diff", "f0_med_label", "f0_range_diff",
                "f0_range_label", "tilt_diff", "tilt_label", "vtl_diff", "vtl_label", "summary"]


def run(input_manifest: str, output_scores: str, method: str, device: str = "cpu", explain: bool = True) -> int:
    mpath = Path(input_manifest).resolve()
    with open(mpath, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    scorer = Scorer(method, device, explain=explain)
    out = []
    expl = []
    n_fb = 0
    for i, r in enumerate(rows):
        cid = (r.get("clip_id") or "").strip() or f"row{i}"
        clip = resolve(r.get("audio_path") or "", mpath)
        ref = resolve(r.get("reference_audio_path") or "", mpath)
        try:
            s, why = scorer.score(clip, ref)
        except Exception as e:  # never lose a row
            s, why = scorer.neutral(), f"error {type(e).__name__}: {e}"
        if why:
            n_fb += 1
            if clip is None:
                why = f"audio_path missing/not found ({why})"
            elif ref is None:
                why = f"reference_audio_path empty/not found ({why})"
            log(f"{cid}: fallback neutral score {s} ({why})")
        out.append((cid, s))
        if scorer.final is not None and explain:
            ex = scorer.last_explanation or {}
            expl.append({"clip_id": cid, **{k: ex.get(k, "") for k in EXPLAIN_COLS[1:]},
                         **({"summary": f"No comparison: {why}."} if why else {})})
    Path(output_scores).parent.mkdir(parents=True, exist_ok=True)
    with open(output_scores, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "criterion", "score"])
        for cid, s in out:
            w.writerow([cid, CRITERION, f"{s:.6f}"])
    log(f"wrote {len(out)} rows ({n_fb} fallbacks) to {output_scores}")
    if expl:  # side file: the scores CSV keeps the exact Part 4 contract
        xp = explanations_path(output_scores)
        with open(xp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=EXPLAIN_COLS)
            w.writeheader()
            w.writerows(expl)
        log(f"wrote explanations to {xp}")
    return 0


def explanations_path(output_scores: str) -> Path:
    p = Path(output_scores)
    return p.with_name(p.stem + "_explanations.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_manifest", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--method", choices=list(comb.METHODS) + list(fin.METHODS),
                    default=comb.load_params().get("default_method", "wavlm_sv"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no_explain", action="store_true", help="skip the plain-language explanation side file")
    a = ap.parse_args(argv)
    return run(a.input_manifest, a.output_scores, a.method, a.device, explain=not a.no_explain)


if __name__ == "__main__":
    sys.exit(main())
