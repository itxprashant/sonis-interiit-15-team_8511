"""Deployed speaker-similarity scorer: CAM++ (+ ECAPA) with AS-norm, plus a plain-language explanation.

Score (the CLI's `score` column; higher = more likely the same voice):
  campp_as     WeSpeaker CAM++ cosine, AS-normed against a 440-clip cohort (top-50), z-scaled on dev trials
  campp_ecapa  campp_as + ECAPA (AS-normed the same way), each z-scaled on dev trials, summed  [default]
This is the configuration measured in S3/S5 (cross-recording top-1 85.3% CAM++, 85.6% fused; unseen corpora
93.8-99.5%). Cohort, z-scales and calibration come from speaker_similarity/models/, built by build_final.py on
SLR127/IndicVoices-R cohort and dev speakers only (never the test speakers).

Explanation (a side file next to the scores; it does NOT change the score):
  identity     calibrated probability that both clips are the same speaker (equal prior), and whether the
               two embedding models agree
  pitch level  median F0 difference (semitones)
  pitch range  difference in how much the pitch moves (5-95 % range, semitones)
  voice tone   long-term spectral tilt difference (dB/octave): brighter vs darker voice (also affected by
               microphone and channel)
  timbre       vocal-tract-length proxy from formants F1-F3 (cm)
Each trait is labelled "same" (within the median same-speaker difference on dev pairs), "similar" (within the
90th percentile) or "different", with a direction (higher/lower, brighter/darker, ...).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import voice

PKG = Path(__file__).resolve().parent
MODELS_DIR = PKG / "models"
COHORT = MODELS_DIR / "final_cohort.npz"
CALIB = MODELS_DIR / "final_calib.json"
TOPK = 50
METHODS = ("campp_as", "campp_ecapa")
TRAITS = {  # feature -> (label, unit, phrase if clip value is higher, phrase if lower)
    "f0_med": ("pitch level", "semitones", "higher pitch", "lower pitch"),
    "f0_range": ("pitch movement", "semitones", "more varied intonation", "flatter intonation"),
    "tilt": ("voice tone", "dB/octave", "brighter voice tone", "darker voice tone"),
    "vtl": ("timbre", "cm", "deeper timbre (longer vocal tract)", "lighter timbre (shorter vocal tract)"),
}


def asn(score: float, ca: np.ndarray, cb: np.ndarray) -> float:
    """Symmetric adaptive score normalisation; ca/cb = each side's scores against the cohort."""
    ta, tb = np.sort(ca)[-TOPK:], np.sort(cb)[-TOPK:]
    return 0.5 * ((score - ta.mean()) / (ta.std() + 1e-6) + (score - tb.mean()) / (tb.std() + 1e-6))


def verdict(p: float) -> str:
    if p >= 0.9:
        return "same speaker (strong match)"
    if p >= 0.6:
        return "probably the same speaker"
    if p > 0.4:
        return "uncertain"
    if p > 0.1:
        return "probably a different speaker"
    return "different speaker"


def describe_trait(feat: str, diff: float, thr: dict) -> tuple[str, str]:
    """diff = clip - reference. Returns (label word, phrase)."""
    label, unit, up, down = TRAITS[feat]
    a = abs(diff)
    word = "same" if a <= thr["p50"] else "similar" if a <= thr["p90"] else "different"
    if word == "same":
        return word, f"same {label} ({a:.1f} {unit} apart)"
    direction = up if diff > 0 else down
    return word, f"{'slightly' if word == 'similar' else 'clearly'} {direction} ({diff:+.1f} {unit})"


class FinalScorer:
    def __init__(self, method: str = "campp_ecapa", explain: bool = True):
        from .wespeaker_onnx import WeSpeakerONNX

        assert method in METHODS, method
        self.method, self.explain = method, explain
        self.calib = json.loads(CALIB.read_text(encoding="utf-8"))
        coh = np.load(COHORT)
        self.models = {"campp": WeSpeakerONNX("wespeaker_campp", threads=4)}  # first: real torchaudio before ECAPA
        self.cohort = {"campp": coh["campp"].astype(np.float32)}
        if method == "campp_ecapa":
            from .embedders import EcapaSB

            self.models["ecapa"] = EcapaSB()
            self.cohort["ecapa"] = coh["ecapa"].astype(np.float32)
        self._emb: dict = {}
        self._voice: dict = {}

    @property
    def neutral(self) -> float:
        return float(self.calib["neutral"][self.method])

    def emb(self, m: str, key: str, audio):
        k = (m, key)
        if k not in self._emb:
            e = self.models[m].embed(audio)
            self._emb[k] = None if e is None else (e, self.cohort[m] @ e)
        return self._emb[k]

    def voice_feat(self, key: str, audio):
        if key not in self._voice:
            try:
                self._voice[key] = voice.extract(audio)
            except Exception:
                self._voice[key] = None
        return self._voice[key]

    def pair(self, ka: str, aa, kb: str, ab) -> dict | None:
        """Reference (ka, aa) vs clip (kb, ab). None if an embedding cannot be computed."""
        comps = {}
        for m in self.models:
            ea, eb = self.emb(m, ka, aa), self.emb(m, kb, ab)
            if ea is None or eb is None:
                return None
            mu, sd = self.calib["z"][m]
            comps[m] = (asn(float(ea[0] @ eb[0]), ea[1], eb[1]) - mu) / sd
        score = comps["campp"] if self.method == "campp_as" else comps["campp"] + comps["ecapa"]
        out = {"score": float(score), "components": {k: round(float(v), 3) for k, v in comps.items()}}
        if self.explain:
            out.update(self.explanation(ka, aa, kb, ab, score, comps))
        return out

    def explanation(self, ka, aa, kb, ab, score, comps) -> dict:
        a, b = self.calib["logit"][self.method]
        p = float(1.0 / (1.0 + np.exp(-(a * score + b))))
        ex = {"p_same": round(p, 3), "verdict": verdict(p)}
        if len(comps) == 2:
            agree = (comps["campp"] > 0) == (comps["ecapa"] > 0)
            ex["models_agree"] = "yes" if agree else "no (borderline case)"
        fa, fb = self.voice_feat(ka, aa), self.voice_feat(kb, ab)
        phrases = []
        note = ""
        if fa is None or fb is None:
            note = " Too little voiced speech to describe pitch, tone and timbre."
        else:
            for f in TRAITS:
                d = float(fb[f] - fa[f])
                word, phrase = describe_trait(f, d, self.calib["traits"][f])
                ex[f"{f}_diff"] = round(d, 2)
                ex[f"{f}_label"] = word
                phrases.append(phrase)
            # flag disagreements between the identity verdict and the voice traits (worth a listen)
            pitch_far = abs(ex["f0_med_diff"]) > self.calib["traits"]["f0_med"]["diff_p50"]
            n_same = sum(ex[f"{f}_label"] == "same" for f in TRAITS)
            if p >= 0.6 and pitch_far:
                note = " Note: the voice embeddings match although the pitch level differs as much as between typical different speakers; worth a listen."
            elif p >= 0.6 and ex.get("f0_range_diff", 0.0) > 2.5:
                note = " Note: unusually wide pitch spread compared with the reference (possible overlapping speech or expressive shift); worth a listen."
            elif p <= 0.4 and n_same == len(TRAITS):
                note = " Note: pitch, tone and timbre all match although the voice embeddings do not; worth a listen."
        ex["summary"] = f"{ex['verdict'].capitalize()} (match probability {p:.0%})" + (": " + "; ".join(phrases) if phrases else "") + "." + note
        return ex
