"""Paths, text cleaning and timing features shared by the three steps. Seed 4."""
import os
import re
import unicodedata

import numpy as np

SEED = 4
DATA = os.environ.get("CONV_DATA", "data")
MODEL = os.environ.get("CONV_MMS", "facebook/mms-1b-all")
RAW = os.environ.get("CONV_RAW", "data/indicvoices_raw")    # uncut IndicVoices recordings (read only)
SR = 16000
LANGS = {"hi": ("hindi", "Hindi", "hin"), "ta": ("tamil", "Tamil", "tam")}

TAG = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}|--")


def words_of(text):
    """Spoken words of a transcript: tags removed, tokens with at least one letter or digit."""
    return [w for w in TAG.sub(" ", text or "").split() if any(unicodedata.category(c)[0] in "LN" for c in w)]


def syllables(word):
    """Approximate: Devanagari / Tamil letters not followed by virama, plus Latin vowel groups, plus digits."""
    n = 0
    for i, c in enumerate(word):
        o = ord(c)
        if 0x0900 <= o < 0x0980 or 0x0B80 <= o < 0x0C00:
            if " LETTER " in unicodedata.name(c, "") and not (i + 1 < len(word) and ord(word[i + 1]) in (0x094D, 0x0BCD)):
                n += 1
    n += len(re.findall(r"[aeiouy]+", word.lower())) + sum(c.isdigit() for c in word)
    return max(n, 1)


def silence_mask(wav, hop=0.01, win=0.025):
    """Energy silence detector, relative to the clip's own level range. True = silent frame (10 ms hop)."""
    h, w = int(SR * hop), int(SR * win)
    if len(wav) < w:
        return np.zeros(1, dtype=bool)
    fr = np.lib.stride_tricks.sliding_window_view(wav, w)[::h]
    db = 10 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-10)
    lo, hi = np.percentile(db, 5), np.percentile(db, 95)
    return db < max(hi - 35.0, lo + 0.25 * (hi - lo))


def _runs(mask):
    """[(start, end)] of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _cv(x):
    x = np.asarray(x, float)
    return float(x.std() / x.mean()) if len(x) > 1 and x.mean() > 0 else 0.0


def _npvi(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(x)) / ((x[1:] + x[:-1]) / 2 + 1e-9)))


def features(wav, words, spans, min_pause=0.15):
    """``spans``: (start_s, end_s) per word from the forced alignment. Returns a dict, or None if unusable.
    Everything is measured between the first and last sound of the clip, so edge silence and clip length do not count."""
    sil = silence_mask(wav)
    voiced = np.flatnonzero(~sil)
    if len(voiced) < 20 or len(words) < 4:
        return None
    a, b = voiced[0], voiced[-1] + 1                       # 10 ms frames
    sil = sil.copy()
    pauses = [(s, e) for s, e in _runs(sil[a:b]) if (e - s) * 0.01 >= min_pause]
    paused = np.zeros(b - a, dtype=bool)
    for s, e in pauses:
        paused[s:e] = True
    total = (b - a) * 0.01
    speech = total - paused.sum() * 0.01
    if speech < 0.5:
        return None
    syl = np.array([syllables(w) for w in words], float)
    nsyl = syl.sum()

    # per-word time: onset to next onset, minus the pause time inside (CTC offsets are short, onsets are reliable)
    onset = np.clip(np.array([s for s, _ in spans]) / 0.01 - a, 0, b - a).astype(int)
    edges = np.append(onset, b - a)
    edges[0] = 0
    dur = np.array([max((~paused[edges[i]:edges[i + 1]]).sum() * 0.01, 0.02) for i in range(len(words))])
    spw = dur / syl                                        # seconds per syllable, per word

    # local rate on the pause-free time line: syllables spread evenly over their word, 1.5 s windows
    t = np.concatenate([[0], np.cumsum(dur)])
    c = np.concatenate([[0], np.cumsum(syl)])
    W = min(1.5, t[-1])
    starts = np.arange(0, t[-1] - W + 1e-6, 0.25) if t[-1] > W else np.array([0.0])
    local = (np.interp(starts + W, t, c) - np.interp(starts, t, c)) / W
    wc = np.arange(len(words) + 1)
    local_w = (np.interp(starts + W, t, wc) - np.interp(starts, t, wc)) / W * 60

    # runs between pauses
    cuts = [0] + [(s + e) // 2 for s, e in pauses] + [b - a]
    run_syl, run_rate = [], []
    for s, e in zip(cuts[:-1], cuts[1:]):
        inside = (onset >= s) & (onset < e) if s else (onset < e)
        sec = (~paused[s:e]).sum() * 0.01
        if inside.any() and sec > 0.2:
            run_syl.append(syl[inside].sum())
            run_rate.append(syl[inside].sum() / sec)
    pdur = np.array([(e - s) * 0.01 for s, e in pauses])
    q = lambda x, p: float(np.percentile(x, p))
    med = lambda x: float(np.median(x)) + 1e-9
    return dict(
        # words per minute
        wpm=len(words) / total * 60, art_wpm=len(words) / speech * 60,
        wpm_local_std=float(local_w.std()), wpm_local_p10=q(local_w, 10), wpm_local_p90=q(local_w, 90),
        # syllable rate
        sps=nsyl / total, art_sps=nsyl / speech,
        # shape of the rate distribution (unchanged by uniform speed-up)
        loc_cv=_cv(local), loc_iqr=(q(local, 75) - q(local, 25)) / med(local),
        loc_p90_p10=(q(local, 90) - q(local, 10)) / med(local), loc_delta=float(np.mean(np.abs(np.diff(local)))) / med(local) if len(local) > 1 else 0.0,
        word_cv=_cv(spw), word_npvi=_npvi(spw), word_p90_med=q(spw, 90) / med(spw),
        first_len=float(spw[0] / med(spw)), last_len=float(spw[-1] / med(spw)),
        run_rate_cv=_cv(run_rate), run_len_cv=_cv(run_syl),
        # pauses (per syllable or as shares, so also unchanged by speed-up)
        pause_frac=float(paused.mean()), pause_per_syl=len(pauses) / nsyl, run_syl_mean=float(np.mean(run_syl)) if run_syl else float(nsyl),
        pause_cv=_cv(pdur), pause_max_share=float(pdur.max() / total) if len(pdur) else 0.0,
        pause_per_s=len(pauses) / total, pause_mean=float(pdur.mean()) if len(pdur) else 0.0,
        # kept for matching and reports, never a model input
        speech_dur=total, n_words=len(words),
    )


WPM = ["wpm", "art_wpm"]
WPM_DIST = WPM + ["wpm_local_std", "wpm_local_p10", "wpm_local_p90"]
SHAPE = ["loc_cv", "loc_iqr", "loc_p90_p10", "loc_delta", "word_cv", "word_npvi", "word_p90_med", "first_len", "last_len",
         "run_rate_cv", "run_len_cv"]
PAUSE = ["pause_frac", "pause_per_syl", "run_syl_mean", "pause_cv", "pause_max_share", "pause_per_s", "pause_mean"]
RATE = WPM_DIST + ["sps", "art_sps"]
SETS = {
    "wpm": ["wpm"],
    "wpm_dist": WPM_DIST,
    "rate": RATE,
    "rate_shape": RATE + SHAPE,
    "all": RATE + SHAPE + PAUSE,
    # "clean" sets use only words, syllables, speech length and detected silences: no per-word alignment times
    "clean_rate": ["wpm", "art_wpm", "sps", "art_sps"],
    "clean": ["wpm", "art_wpm", "sps", "art_sps"] + PAUSE,
    "no_edge": RATE + [c for c in SHAPE if c not in ("first_len", "last_len")] + PAUSE,
    "speed_free": SHAPE + ["pause_frac", "pause_per_syl", "run_syl_mean", "pause_cv", "pause_max_share"],
}


class Norm:
    """z-score per language with statistics from training data."""
    def __init__(self, d, cols):
        self.cols = cols
        self.stats = {l: (g[cols].mean(), g[cols].std() + 1e-9) for l, g in d.groupby("lang")}

    def __call__(self, d, borrow=None):
        out = np.zeros((len(d), len(self.cols)))
        for l in d.lang.unique():
            m = (d.lang == l).to_numpy()
            mu, sd = self.stats[borrow or l]
            out[m] = ((d.loc[m, self.cols] - mu) / sd).to_numpy()
        return np.clip(out, -8, 8)
