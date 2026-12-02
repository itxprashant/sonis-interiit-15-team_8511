"""Shared scoring engine used by score.py (CLI) and evaluate.py: caches features per clip key and scores pairs."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from . import combined as comb
from . import mel as melmod
from . import robust, voice

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "speaker_similarity" / "cache"


def log(msg: str) -> None:
    print(f"[speaker_similarity] {msg}", file=sys.stderr)


class Engine:
    def __init__(self, device: str = "cpu", params: dict | None = None, use_disk_cache: bool = False):
        self.params = params or comb.load_params()
        self.cfg = comb.mel_config(self.params)
        self.stats = comb.load_stats(self.params)
        self.device = device
        self.robust = bool(self.params["robust"])
        self.models: dict = {}
        self.failed: set = set()
        self.cohorts: dict = {}
        self._mel: dict = {}
        self._voice: dict = {}
        self._emb: dict = {}
        self._cstat: dict = {}
        self.use_disk_cache = use_disk_cache
        self._dirty: set = set()
        if use_disk_cache:
            for m in comb.MODELS:
                p = self._cache_file(m)
                if p.exists():
                    with open(p, "rb") as f:  # our own file, written by this class
                        self._emb[m] = pickle.load(f)

    # ------------------------------------------------------------ models / cohorts
    def _cache_file(self, m: str) -> Path:
        return CACHE_DIR / f"emb_{m}_r{int(self.robust)}.pkl"

    def save_cache(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for m in self._dirty:
            with open(self._cache_file(m), "wb") as f:
                pickle.dump(self._emb[m], f)
        self._dirty.clear()

    def model(self, name: str):
        if name in self.failed:
            return None
        if name not in self.models:
            try:
                import torch

                torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
                from .embedders import MODEL_CLASSES

                self.models[name] = MODEL_CLASSES[name](device=self.device)
            except Exception as e:
                log(f"model {name} unavailable ({type(e).__name__}: {e}); it is left out of blends")
                self.failed.add(name)
                return None
        return self.models[name]

    def cohort(self, name: str):
        if name not in self.cohorts:
            p = comb.PKG / f"cohort_{name}_r{int(self.robust)}.npz"
            self.cohorts[name] = np.load(p)["emb"] if p.exists() else None
        return self.cohorts[name]

    # ------------------------------------------------------------ per-clip features
    def mel_desc(self, key, audio):
        if key not in self._mel:
            self._mel[key] = melmod.describe(audio, self.cfg)
        return self._mel[key]

    def voice_feat(self, key, audio):
        if key not in self._voice:
            try:
                self._voice[key] = voice.extract(robust.trim_silence(audio) if self.robust else audio)
            except Exception:
                self._voice[key] = None
        return self._voice[key]

    def emb(self, name, key, audio):
        cache = self._emb.setdefault(name, {})
        if key in cache:
            return cache[key]
        m = self.model(name)
        if m is None:
            return None
        e = robust.embed_robust(m, audio) if self.robust else m.embed(audio)
        cache[key] = e
        self._dirty.add(name)
        return e

    def _cohort_stat(self, name, key, e):
        k = (name, key)
        if k not in self._cstat:
            C = self.cohort(name)
            s = np.sort(C @ e)[::-1][: self.params["asnorm"]["top_k"]]
            self._cstat[k] = (float(s.mean()), float(max(s.std(), 1e-3)))
        return self._cstat[k]

    # ------------------------------------------------------------ pair scoring
    def raw_components(self, need, ka, aa, kb, ab) -> dict:
        """Raw component scores between reference (ka, aa) and candidate (kb, ab); None where unavailable."""
        out = {}
        for c in need:
            v = None
            if c == "melbin":
                da, db = self.mel_desc(ka, aa), self.mel_desc(kb, ab)
                if da is not None and db is not None:
                    v = melmod.similarity(da, db, self.cfg, self.stats)
            elif c == "pitch":
                fa, fb = self.voice_feat(ka, aa), self.voice_feat(kb, ab)
                if fa is not None and fb is not None:
                    v = voice.similarity(fa, fb)
            else:
                name = c[:-3] if c.endswith("_as") else c
                ea, eb = self.emb(name, ka, aa), self.emb(name, kb, ab)
                if ea is not None and eb is not None:
                    v = float(ea @ eb)
                    if c.endswith("_as"):
                        if self.cohort(name) is None:
                            v = None  # no cohort file: component unavailable
                        else:
                            ma, sa = self._cohort_stat(name, ka, ea)
                            mb, sb = self._cohort_stat(name, kb, eb)
                            v = 0.5 * ((v - ma) / sa + (v - mb) / sb)
            out[c] = v
        return out

    def pair(self, method: str, ka, aa, kb, ab) -> float | None:
        w = comb.components_for(method, self.params)
        raw = self.raw_components(list(w), ka, aa, kb, ab)
        if method in comb.SINGLE:
            return raw[method]
        return comb.blend(raw, w, self.params)
