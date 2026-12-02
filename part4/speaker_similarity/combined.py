"""Method definitions, saved development parameters, and fixed-weight blends of z-standardised components.

Every blended method is  sum_c w_c * (raw_c - mu_c) / sd_c  over components c (binarised-mel similarity, per-model
cosines, AS-normed cosines, pitch/voice similarity). mu/sd are the mean/std of the raw component over development
trial pairs and the weights are chosen on development data only (evaluate.py --stage fit). All of it is stored in
speaker_similarity/params.json, so the CLI reproduces exactly what evaluate.py measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mel import MelBinConfig

PKG = Path(__file__).resolve().parent
PARAMS_PATH = PKG / "params.json"
STATS_PATH = PKG / "melbin_stats.npz"

MODELS = ("wavlm_sv", "unispeech_sv", "ecapa")
SINGLE = ("melbin", "wavlm_sv", "unispeech_sv", "ecapa", "pitch")  # raw single-component methods
METHODS = ("melbin", "wavlm_sv", "unispeech_sv", "ecapa", "combined", "ensemble", "ensemble_asnorm",
           "pitch", "ensemble_pitch", "final")

DEFAULT_PARAMS = {
    "melbin": {"binarise": "global", "global_q": 60.0, "parts": ["rate", "coact", "runs"],
               "similarity": "cosine", "use_stats": False},
    "default_method": "wavlm_sv",  # CLI default until evaluate.py results justify another
    "robust": False,           # trim + loudness-normalise + 3 crops before embedding
    "asnorm": {"cohort_size": 100, "top_k": 30},
    "neutral": {m: 0.0 for m in METHODS},
    "z": {},                   # component -> [mu, sd]
    "blends": {
        "combined": {"melbin": 0.5, "wavlm_sv": 0.5},
        "ensemble": {"wavlm_sv": 1.0, "unispeech_sv": 1.0, "ecapa": 1.0},
        "ensemble_asnorm": {"wavlm_sv_as": 1.0, "unispeech_sv_as": 1.0, "ecapa_as": 1.0},
        "ensemble_pitch": {"wavlm_sv_as": 1.0, "unispeech_sv_as": 1.0, "ecapa_as": 1.0, "pitch": 1.0},
        "final": {"wavlm_sv_as": 1.0, "unispeech_sv_as": 1.0, "ecapa_as": 1.0, "pitch": 1.0, "melbin": 0.5},
    },
}


def load_params(path: Path = PARAMS_PATH) -> dict:
    p = json.loads(json.dumps(DEFAULT_PARAMS))
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(p.get(k), dict) and k != "blends":
                p[k].update(v)
            elif k == "blends":
                p["blends"].update(v)
            else:
                p[k] = v
    return p


def save_params(p: dict, path: Path = PARAMS_PATH) -> None:
    path.write_text(json.dumps(p, indent=1, sort_keys=True), encoding="utf-8")


def mel_config(params: dict) -> MelBinConfig:
    m = dict(params["melbin"])
    m.pop("use_stats", None)
    m["parts"] = tuple(m.get("parts", ("rate", "coact", "runs")))
    if "lags" in m:
        m["lags"] = tuple(m["lags"])
    return MelBinConfig(**m)


def load_stats(params: dict, path: Path = STATS_PATH):
    if not params["melbin"].get("use_stats") or not path.exists():
        return None
    z = np.load(path)
    return {p: (z[f"{p}_mu"], z[f"{p}_sd"]) for p in ("rate", "coact", "runs") if f"{p}_mu" in z}


def save_stats(stats: dict, path: Path = STATS_PATH) -> None:
    arrs = {}
    for p, (mu, sd) in stats.items():
        arrs[f"{p}_mu"], arrs[f"{p}_sd"] = mu, sd
    np.savez(path, **arrs)


def components_for(method: str, params: dict) -> dict:
    """component -> weight for a method (a single raw component has weight 1 and no standardisation)."""
    if method in SINGLE:
        return {method: 1.0}
    return dict(params["blends"][method])


def blend(raw: dict, weights: dict, params: dict) -> float | None:
    """Weighted sum of z-scores over the components that are available (renormalised); None if none are."""
    tot, wsum = 0.0, 0.0
    for c, w in weights.items():
        v = raw.get(c)
        if v is None or w == 0:
            continue
        mu, sd = params["z"].get(c, [0.0, 1.0])
        tot += w * (v - mu) / sd
        wsum += abs(w)
    return None if wsum == 0 else float(tot / wsum)
