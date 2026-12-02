"""Rescaled pronunciation ranker with minimal-pair GOP sensitivity."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .gop_core import apply_edit, base_text, ctc_loglik, gop_scores, ortho_edits
from .models import IndicConformerEngine, ctc_align

MODEL_JSON = Path(__file__).resolve().parent / "ranker_model.json"


def _expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


class PronunciationRanker:
    """Computes CTC acoustic/timing features + e31_raw naturalness, applies the trained
    ranker with gop_min minimal-pair sensitivity (w=0.05), and rescales listenable clips
    onto [0.5, 1.0] while keeping degraded/noise/unrelated clips < 0.5."""

    def __init__(self, models_dir: Path | None = None):
        self.cfg = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        self._nat_fn = None
        self._models_dir = models_dir or (Path(__file__).resolve().parents[1] / "models")

    def _nat_score(self, path: Path, language: str) -> float:
        if self._nat_fn is None:
            try:
                from naturalness.score import load_e10b_anc0_scorer
                self._nat_fn = load_e10b_anc0_scorer(self._models_dir, "e31_raw")
            except Exception:
                self._nat_fn = lambda w, l: 4.0
        try:
            from naturalness.common import load_audio_16k
            w = load_audio_16k(path)
            code = "hi" if language == "Hindi" else "ta"
            return float(self._nat_fn(w, code))
        except Exception:
            return 4.0

    def score(self, eng, path: Path, text: str, nat_override: float | None = None) -> tuple[float | None, int]:
        lp = eng.logp(path)
        if isinstance(eng, IndicConformerEngine):
            chars = list(base_text(text))
            ids = eng.ids(text)
            rivals = {}
            for e in ortho_edits(chars, eng.language):
                rv = tuple(eng.ids("".join(apply_edit(chars, e))))
                if rv != tuple(ids):
                    rivals.setdefault(e[0], set()).add(rv)
            flat = [(p, list(rv)) for p, rs in rivals.items() for rv in rs]
            if not ids or not flat:
                return None, 0
            ll = ctc_loglik(lp, [ids] + [rv for _, rv in flat], eng.blank)
            best = {}
            for (p, _), v in zip(flat, ll[1:]):
                best[p] = max(best.get(p, -np.inf), v)
            gop = np.array([ll[0] - v for v in best.values()], dtype=np.float64)
            ll_forced = ll[0]
        else:
            syms = eng.symbols(text)
            ids = [eng.vocab[s] for s in syms]
            edits = [
                (i, j, [eng.vocab[s] for s in rep], typ)
                for i, j, rep, typ in ortho_edits(syms, eng.language)
                if all(s in eng.vocab for s in rep)
            ]
            if not ids or not edits:
                return None, 0
            _, _, per_edit = gop_scores(lp, ids, edits, eng.blank)
            best = {}
            for e, g in zip(edits, per_edit):
                best[e[0]] = min(best.get(e[0], np.inf), g)
            gop = np.array(list(best.values()), dtype=np.float64)
            ll_forced = ctc_loglik(lp, [ids], eng.blank)[0]

        T = lp.shape[0]
        if path.exists():
            info = sf.info(str(path))
            dur = info.frames / info.samplerate
        else:
            dur = T * (0.08 if isinstance(eng, IndicConformerEngine) else 0.02)
        fs = dur / max(1, T)
        ll_best = float(lp.max(-1).values.sum())
        L = lp.numpy()
        starts, ends = ctc_align(L, ids, eng.blank)
        conf = np.array([L[s : max(e, s + 1), k].max() for s, e, k in zip(starts, ends, ids)], dtype=np.float64)
        on = starts * fs
        span = float(on[-1] - on[0]) if len(on) > 1 else 0.0
        if span > 2.5:
            w = np.arange(on[0], on[-1] - 2.0 + 1e-9, 0.5)
            counts = np.array([((on >= a) & (on < a + 2.0)).sum() for a in w], dtype=np.float64)
            rate_cv = float(counts.std() / counts.mean()) if counts.mean() > 0 else math.nan
        else:
            rate_cv = math.nan
        sym_rate = len(ids) / span if span > 0 else math.nan
        nat_rate = self.cfg["native_rate"][eng.language]
        pace_dev = abs(math.log(sym_rate / nat_rate)) if (sym_rate and sym_rate > 0 and math.isfinite(sym_rate)) else math.nan

        gop_clipped = np.clip(gop, -50.0, 50.0)
        nat_w = float(self.cfg["coef"].get("nat", 0.0))
        nat_val = (
            float(nat_override)
            if nat_override is not None
            else (4.0 if nat_w == 0.0 else self._nat_score(path, eng.language))
        )
        feats = {
            "nat": nat_val,
            "ll_gap_pf": (ll_forced - ll_best) / max(1, T),
            "sym_conf_mean": float(conf.mean()),
            "sym_conf_p10": float(np.percentile(conf, 10)),
            "gop_mean": float(gop_clipped.mean()),
            "gop_p10": float(np.percentile(gop_clipped, 10)),
            "pace_dev": pace_dev,
            "rate_cv": rate_cv,
        }
        st = self.cfg["stats"][eng.language]
        logit = 0.0
        for name in self.cfg["features"]:
            val = feats[name]
            if val is None or not math.isfinite(val):
                z = 0.0
            else:
                z = (val - st["mean"][name]) / st["sd"][name]
            logit += float(self.cfg["coef"][name]) * z

        gop_min = float(gop_clipped.min())
        ll_gap_pf = feats["ll_gap_pf"]
        noise_floor = 0.0
        if path.exists():
            try:
                w_raw, sr_raw = sf.read(str(path), dtype="float32")
                if w_raw.ndim > 1:
                    w_raw = w_raw.mean(axis=1)
                hop = max(1, int(0.02 * sr_raw))
                n_fr = len(w_raw) // hop
                if n_fr >= 5:
                    frm = w_raw[: n_fr * hop].reshape(n_fr, hop)
                    rms = np.sqrt(np.mean(frm * frm, axis=1))
                    p10, p90 = np.percentile(rms, [10, 90])
                    noise_floor = float(p10 / max(float(p90), 1e-9))
            except Exception:
                noise_floor = 0.0

        mismatch_pen = 2.5 * max(0.0, -ll_gap_pf - 0.8)
        noise_pen = 12.0 * max(0.0, noise_floor - 0.25)
        adj_logit = logit - 0.05 * max(0.0, -gop_min - 1.5) - mismatch_pen - noise_pen
        if adj_logit >= -5.0:
            score = 0.5 + 0.5 * _expit((adj_logit + 2.0) / 1.5)
        else:
            score = 0.5 * _expit(adj_logit + 5.0)
        return float(score), len(gop)
