"""Core of the letter-GOP pronunciation scorer: text normalisation, the PS contrast
edits on Devanagari / Tamil letters, CTC log-likelihoods and audio loading."""
import math
import re
import unicodedata

import numpy as np

SR = 16000
PUNCT_RE = re.compile(r"[।॥,.!?;:\"'“”‘’()\[\]{}\-–—…]")


# ------------------------------------------------------------------ text
def base_text(text):
    """NFC, punctuation -> space, collapse spaces. Nukta is kept (espeak needs it)."""
    t = unicodedata.normalize("NFC", text)
    t = PUNCT_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def swap_word(text, target, contrast):
    """Intended text with every word that starts with `target` re-spelled with `contrast`
    (prefix swap keeps inflected endings, as in two_text_scorer.py). None if no hit."""
    t, c = base_text(target), base_text(contrast)
    out, hits = [], 0
    for tok in base_text(text).split():
        if tok.startswith(t):
            out.append(c + tok[len(t):]); hits += 1
        else:
            out.append(tok)
    return (" ".join(out), hits) if hits else (None, 0)


# ------------------------------------------------------------------ contrast edits
# An edit is (i, j, repl): replace seq[i:j] with list repl. Every edit is one of the
# PS contrasts: aspiration, retroflex vs dental, vowel length, nasal vowel, gemination.
def _pairs(typed_groups):
    """{type: [group, ...]} -> {char: [(alt, type), ...]}"""
    m = {}
    for typ, groups in typed_groups.items():
        for g in groups:
            for a in g:
                m.setdefault(a, [])
                m[a] += [(b, typ) for b in g if b != a and (b, typ) not in m[a]]
    return m


HI_CONS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह")
HI_SIGNS = set("ािीुूृेैोौॉ्ंँः़")
HI_SUB = _pairs({
    "aspiration": ["कख", "गघ", "चछ", "जझ", "टठ", "डढ", "तथ", "दध", "पफ", "बभ"],
    "place": ["टत", "ठथ", "डद", "ढध", "णन", "शस"],                 # retroflex vs dental
    "length": ["िी", "ुू", "इई", "उऊ", "अआ"]})
HI_STOPS = set("कगचजटडतदपब")
TA_CONS = set("கஙசஞடணதநபமயரலவழளறனஜஷஸஹ")
TA_SIGNS = set("ாிீுூெேைொோௌ்ௗ")
TA_SUB = _pairs({
    "place": ["லளழ", "னணந", "ரற", "டத"],                         # retroflex / alveolar / dental
    "length": ["ிீ", "ுூ", "ெே", "ொோ", "இஈ", "உஊ", "எஏ", "ஒஓ", "அஆ"]})
TA_STOPS = set("கசடதபற")
CONTRAST_TYPES = ["aspiration", "place", "length", "nasal", "gemination"]


def ortho_edits(seq, lang):
    """Contrast edits (i, j, repl, type) on a list of characters (Devanagari or Tamil)."""
    hi = lang == "Hindi"
    cons, signs, sub, stops = (HI_CONS, HI_SIGNS, HI_SUB, HI_STOPS) if hi else \
                              (TA_CONS, TA_SIGNS, TA_SUB, TA_STOPS)
    virama, long_a = ("्", "ा") if hi else ("்", "ா")
    edits = []
    n = len(seq)
    for i, c in enumerate(seq):
        nxt = i + 1
        if hi and nxt < n and seq[nxt] == "़":
            nxt += 1                                         # nukta belongs to the consonant
        for alt, typ in sub.get(c, []):
            edits.append((i, i + 1, [alt], typ))
        if c == long_a:
            edits.append((i, i + 1, [], "length"))           # long a -> short a
        if c in cons and (nxt >= n or seq[nxt] not in signs):
            edits.append((nxt, nxt, [long_a], "length"))     # inherent a -> long a
        if hi and c in "ंँ":
            edits.append((i, i + 1, [], "nasal"))            # drop nasalisation
        if hi and c in "ाीूेैोौ" and (i + 1 >= n or seq[i + 1] not in "ंँ"):
            edits.append((i + 1, i + 1, ["ं"], "nasal"))     # add nasalisation
        if c in cons and i + 2 < n and seq[i + 1] == virama and seq[i + 2] == c:
            edits.append((i, i + 2, [], "gemination"))       # geminate -> single
        if c in stops and i > 0 and seq[i - 1] not in (" ", "|", virama):
            edits.append((i, i, [c, virama], "gemination"))  # single -> geminate
    return edits


def apply_edit(seq, edit):
    i, j, repl = edit[:3]
    return seq[:i] + list(repl) + seq[j:]


# ------------------------------------------------------------------ CTC
def ctc_loglik(logp, seqs, blank, batch=96):
    """log P(seq | audio) under CTC for each id sequence. logp: (T, C) torch tensor."""
    import torch
    import torch.nn.functional as F
    T = logp.shape[0]
    out = []
    for s in range(0, len(seqs), batch):
        chunk = seqs[s:s + batch]
        lens = torch.tensor([len(x) for x in chunk])
        tgt = torch.zeros(len(chunk), max(1, int(lens.max())), dtype=torch.long)
        for b, x in enumerate(chunk):
            if x:
                tgt[b, :len(x)] = torch.tensor(x)
        lp = logp.unsqueeze(1).expand(T, len(chunk), logp.shape[1])
        nll = F.ctc_loss(lp, tgt, torch.full((len(chunk),), T), lens, blank=blank,
                         reduction="none", zero_infinity=False)
        out += [-v if math.isfinite(v) else -1e9 for v in nll.tolist()]
    return out


def gop_scores(logp, ids, edits, blank):
    """Per-position GOP = LL(canonical) - max LL(canonical with one contrast edit at that
    position). Positive: the intended sound fits the audio better than its contrast."""
    if not edits:
        return float("nan"), {}, []
    seqs = [ids] + [apply_edit(ids, e) for e in edits]
    ll = ctc_loglik(logp, seqs, blank)
    base, best = ll[0], {}
    for e, v in zip(edits, ll[1:]):
        best[e[0]] = max(best.get(e[0], -1e18), v)
    per_edit = [base - v for v in ll[1:]]                    # GOP against each single rival
    return base, {pos: base - v for pos, v in best.items()}, per_edit


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


# Input guards (heuristics for bad inputs, not tuned on accuracy). Recorded in the run info.
GUARD_MIN_SECONDS, GUARD_MIN_RMS = 0.1, 1e-4
GUARD_FRAME_SAMPLES = 320                      # 20 ms frames at 16 kHz for the stationarity check
GUARD_MIN_FRAMES, GUARD_MIN_LEVEL_STD, GUARD_MIN_LEVEL_SPREAD = 5, 0.06, 0.15
GUARDS = {"min_seconds": GUARD_MIN_SECONDS, "min_rms": GUARD_MIN_RMS, "finite_samples": True,
          "stationarity": f"{GUARD_FRAME_SAMPLES / 16000 * 1000:.0f} ms frame log-RMS: std < {GUARD_MIN_LEVEL_STD} or "
                          f"(p95 - p10) < {GUARD_MIN_LEVEL_SPREAD} (needs >= {GUARD_MIN_FRAMES} frames)"}


def validate_speech_audio(audio: np.ndarray) -> None:
    """Reject silence, very short audio and stationary signals before CTC scoring."""
    if len(audio) < SR // 10 or not np.all(np.isfinite(audio)) or float(np.sqrt(np.mean(audio * audio))) < GUARD_MIN_RMS:
        raise ValueError("audio shorter than 0.1 s or silent")
    hop = GUARD_FRAME_SAMPLES
    count = len(audio) // hop
    if count >= GUARD_MIN_FRAMES:
        frames = audio[: count * hop].reshape(count, hop)
        levels = np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-7)
        if float(np.std(levels)) < GUARD_MIN_LEVEL_STD or float(np.percentile(levels, 95) - np.percentile(levels, 10)) < GUARD_MIN_LEVEL_SPREAD:
            raise ValueError("non-speech stationary signal (flat envelope)")


def load_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g)
    audio = audio.astype(np.float32)
    validate_speech_audio(audio)
    return (audio - audio.mean()) / (audio.std() + 1e-7)
