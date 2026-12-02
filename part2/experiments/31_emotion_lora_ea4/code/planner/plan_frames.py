"""Frame-level helpers shared by the loudness/tilt conditioner, its plan builder and its scorer.

No torch here, so the logic can be tested without a GPU. librosa is imported only where audio is analysed.

Tilt is dB of log power 1-5 kHz minus 50-1000 Hz relative to the enrolled speaker's neutral clip, and pitch is
semitones relative to that clip's median. Loudness is the SHAPE of the dB contour over the utterance (its mean
removed), never its level: OmniVoice rescales every prompt and training target to RMS 0.1 before tokenising it and
rescales its output by the enrollment's RMS (omnivoice.py create_voice_clone_prompt / _decode_and_post_process),
so overall loudness is not something the model can represent. Level is a plain gain applied afterwards.
The STFT settings are those of prosody_targets.py, so the targets here and the planner's targets agree.
"""

import numpy as np

GRID = 64
LOUD_CLIP = 24.0
TILT_CLIP = 15.0
PITCH_CLIP = 15.0
ANALYSIS_SR, HOP, WIN, NFFT = 16000, 160, 400, 512      # prosody_targets.py
CODEC_SR = 24000


class Plan:
    """What the conditioner is told for one utterance. Any group may be None (not given)."""

    def __init__(self, pitch=None, loud=None, tilt=None):
        self.pitch = pitch          # (n, 2) float32: relative semitones, voiced flag
        self.loud = loud            # (n,) float32: dB relative to the enrollment clip
        self.tilt = tilt            # float: dB relative to the enrollment clip, constant over the utterance

    def __bool__(self):
        return self.pitch is not None or self.loud is not None


def frame_prosody(wave24):
    """Per 10 ms frame dB, tilt dB and an active mask for an already-trimmed 24 kHz waveform."""
    import librosa

    wave = librosa.resample(np.asarray(wave24, dtype=np.float32), orig_sr=CODEC_SR, target_sr=ANALYSIS_SR)
    power = np.abs(librosa.stft(wave, n_fft=NFFT, hop_length=HOP, win_length=WIN)) ** 2
    freqs = librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=NFFT)
    low = power[(freqs >= 50) & (freqs < 1000)].sum(0)
    high = power[(freqs >= 1000) & (freqs <= 5000)].sum(0)
    db = 10 * np.log10(power.sum(0) + 1e-10)
    tilt = 10 * np.log10((high + 1e-10) / (low + 1e-10))
    active = db > db.max() - 30
    if active.sum() < 8:
        raise ValueError("Fewer than eight active frames")
    return dict(db=db.astype(np.float32), tilt=tilt.astype(np.float32), active=active)


def reference_stats(frames):
    """Mean dB and mean tilt over active frames: the enrolled speaker's neutral level."""
    a = frames["active"]
    return float(frames["db"][a].mean()), float(frames["tilt"][a].mean())


def through_pauses(values, active):
    """Interpolate a per-frame track over inactive frames, as the planner's loudness targets do."""
    idx = np.arange(len(values))
    return np.interp(idx, idx[active], values[active])


def centred(shape):
    """Remove the utterance mean: the loudness feature carries shape only."""
    shape = np.clip(np.asarray(shape, dtype=float), -LOUD_CLIP, LOUD_CLIP)
    return (shape - shape.mean()).astype(np.float32)


def clip_loudness(frames, ref, count, clock_ms):
    """Real clip -> per-codec-frame loudness shape in dB (each codec frame averages the 10 ms frames it covers,
    pauses interpolated through, utterance mean removed) and a tilt scalar relative to the enrollment clip's tilt."""
    curve = through_pauses(frames["db"], frames["active"])
    per = max(1, int(round(clock_ms / 10)))
    centres = (np.arange(count)[:, None] * per + np.arange(per)[None, :] + .5)
    centres = np.clip(centres, 0, len(curve) - 1)
    out = np.interp(centres, np.arange(len(curve)), curve).mean(1)
    tilt = float(frames["tilt"][frames["active"]].mean() - ref[1])
    return centred(out), float(np.clip(tilt, -TILT_CLIP, TILT_CLIP))


def _grid(count):
    return (np.arange(count) + .5) / count, (np.arange(GRID) + .5) / GRID


def grid_pitch(rel, voiced, count):
    """64-point relative-pitch plan -> (count, 2) frames, zero where unvoiced, clipped like tracks.to_frames."""
    dst, src = _grid(count)
    v = np.interp(dst, src, np.asarray(voiced, dtype=float)) >= .5
    pitch = np.interp(dst, src, np.asarray(rel, dtype=float)) * v
    return np.stack((np.clip(pitch, -PITCH_CLIP, PITCH_CLIP), v.astype(float)), -1).astype(np.float32)


def grid_loudness(curve, count):
    """64-point loudness plan (any dB offset) -> (count,) shape with the utterance mean removed."""
    dst, src = _grid(count)
    return centred(np.interp(dst, src, np.asarray(curve, dtype=float)))


def build_plan(entry, pitch_source, loud_source, count, centre, ref):
    """entry: one item of plans.json. Sources are None, "avg", "plan" or "oracle".

    centre is the median semitone of the enrollment clip and ref its (mean dB, mean tilt). The stored plans are
    relative to the planner's own reference (the pooled neutral clips); the shifts below move pitch and tilt to the
    clip that is actually given to the TTS. Loudness keeps only its shape, so it needs no shift.
    """
    pitch = loud = tilt = None
    if pitch_source:
        e = entry[pitch_source]
        pitch = grid_pitch(np.asarray(e["pitch"]) + entry["register"] - centre, e["voiced"], count)
    if loud_source:
        e = entry[loud_source]
        loud = grid_loudness(e["loud"], count)
        tilt = float(np.clip(e["tilt"] + entry["ref_tilt"] - ref[1], -TILT_CLIP, TILT_CLIP))
    return Plan(pitch, loud, tilt)


def on_grid(frames, count=GRID):
    """Resample any 1-D track to the 64-point plan grid."""
    frames = np.asarray(frames, dtype=float)
    return np.interp((np.arange(count) + .5) / count * len(frames) - .5, np.arange(len(frames)), frames)
