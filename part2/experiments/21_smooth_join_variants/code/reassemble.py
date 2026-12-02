"""Re-assemble the bridge's multi-chunk clips from the existing audio, fixing the long breaks and the loudness change
at breaks, and measure every variant the same way (read-only on the mirror; CPU; no model needed).

Variants (each adds one fix to the previous):
  V0 original        the frozen recipe's clip as generated
  V1 trim            each chunk cut out, OmniVoice's 0.1 s pads and the chunk's quiet head / tail trimmed to a small
                     margin, re-joined with audible gaps at TARGET_GAP (from the model's own pause lengths), zero fill
  V2 trim+tone       V1, but the gap is filled with the clip's own background ("room tone"), cross-faded, instead of
                     digital zeros -> the hiss no longer cuts out and comes back
  V3 trim+tone+lvl   V2, plus a constant gain per chunk (speech level -> the clip's median chunk level, max +-MAX_GAIN dB)

Measures (same code for every variant, threshold from the ORIGINAL clip's background floor):
  gap      audible silence at the join: last speech frame before -> first speech frame after
  jump     speech level of the first JUMP_WIN s after the join - the last JUMP_WIN s before (dB)
  dropout  join whose gap holds >= 50 ms of exact digital zero while the clip's floor is above -60 dBFS (audible)
Baseline: the same jump measure across the model's own pauses (>= 0.15 s) inside chunks of the original clips.

    PYTHONUTF8=1 python reassemble.py                 -> out/reassemble_summary.md, out/reassemble_breaks.csv,
                                                          out/ab/<clip>/{V0..V3}.wav for a listening sample
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure_joins import FRAME, LISTEN, MAX_W, PAUSE, break_lines, frame_db, split_text, texts_of  # noqa: E402

OUT = HERE / "out"
AB = OUT / "ab"
KIND = {v: k for k, v in PAUSE.items()}

# audible gap targets (s): model's own pauses inside chunks are p50 0.12 / p75 0.24 / p90 0.51 (out/ measurement)
TARGET_GAP = {"major": 0.50, "minor": 0.25, "word": 0.10}
SPEECH_DB = 12.0        # a frame is speech if > clip floor + 12 dB
MARGIN_BEFORE = 0.04    # s of the chunk kept before its first speech frame
MARGIN_AFTER = 0.06     # s kept after its last speech frame (lets the final consonant / release decay)
XF = 0.020              # s, equal-power cross-fade at each side of a gap
MAX_GAIN = 6.0          # dB, cap on the per-chunk level correction
JUMP_WIN = 1.0          # s of speech each side for the jump measure
CLEAN_FLOOR = -65.0     # dBFS; below this the background is inaudible -> zero fill is fine
N_LISTEN = 8            # clips per selection group written as wavs
NATURAL_JUMP = 0.55     # dB, median jump across the model's own pauses (baseline, 1 s windows)
MAX_HALF = 3.0          # dB, cap on each side's share of the join correction (V4)
RAMP = 1.5              # s over which the join correction fades back to 0 dB (V4)
EVAL_WINS = (0.5, 1.0, 2.0)   # jump measured with these windows; V4 is tuned on 1.0 only
VARIANTS = ["V0_original", "V1_trim", "V2_trim_tone", "V3_trim_tone_level", "V4_trim_tone_smooth"]


# ---------------------------------------------------------------- helpers
def floor_of(db):
    nz = db[db > -100]
    return float(np.percentile(nz, 10)) if len(nz) else -120.0


def level_db(x):
    """speech-weighted level isn't needed here: called on already-selected speech samples"""
    return 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)


def speech_mask(x, sr, floor):
    return frame_db(x, sr) > floor + SPEECH_DB


def room_tone(x, sr, floor, speech, zero_spans):
    """Concatenate the clip's own non-speech, non-zero stretches (>= 30 ms) into one buffer; None if inaudible/none."""
    if floor < CLEAN_FLOOR:
        return None
    n = int(FRAME * sr)
    quiet = ~speech
    for s, e in zero_spans:
        quiet[int(s / FRAME) - 2:int(e / FRAME) + 2] = False
    a = np.concatenate([[False], quiet, [False]])
    d = np.diff(a.astype(np.int8))
    pieces = []
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= 3:
            seg = x[(s + 1) * n:(e - 1) * n]          # drop one frame each side (edges of speech)
            # 16-bit low-level noise has scattered exact-0 samples (6-12 %); reject only digital silence = a run of
            # >= 2 ms of zeros (OmniVoice pads, inserted pauses)
            if len(seg) and longest_zero_run(seg) < int(0.002 * sr):
                pieces.append(seg)
    if not pieces or sum(map(len, pieces)) < 0.2 * sr:
        return None
    k = int(0.005 * sr)
    buf = pieces[0].copy()
    for p in pieces[1:]:                                # 5 ms cross-fades between pieces
        if len(p) <= k or len(buf) <= k:
            buf = np.concatenate([buf, p]); continue
        w = np.linspace(0, 1, k, dtype=np.float32)
        buf = np.concatenate([buf[:-k], buf[-k:] * (1 - w) + p[:k] * w, p[k:]])
    return buf


def longest_zero_run(x):
    z = np.concatenate([[False], x == 0, [False]])
    d = np.diff(z.astype(np.int8))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((e - s).max()) if len(s) else 0


def take_tone(buf, n, rng):
    if buf is None or n <= 0:
        return np.zeros(max(n, 0), np.float32)
    reps = int(np.ceil((n + len(buf)) / len(buf)))
    t = np.tile(buf, reps)
    o = rng.integers(0, len(buf))
    return t[o:o + n].astype(np.float32)


def xfade_join(a, b, k):
    """overlap-add a's last k samples with b's first k (equal-power)"""
    k = min(k, len(a), len(b))
    if k <= 0:
        return np.concatenate([a, b])
    t = np.linspace(0, np.pi / 2, k, dtype=np.float32)
    return np.concatenate([a[:-k], a[-k:] * np.cos(t) + b[:k] * np.sin(t), b[k:]])


# ---------------------------------------------------------------- re-assembly
def cut_chunks(x, sr, breaks, floor):
    """[(trimmed chunk audio, speech level dB)] using the zero runs (breaks) as cut points"""
    dur = len(x) / sr
    edges = [0.0] + [v for b in breaks for v in b] + [dur]
    out = []
    for s, e in zip(edges[0::2], edges[1::2]):
        seg = x[int(s * sr):int(e * sr)]
        seg = seg[np.flatnonzero(seg != 0).min():np.flatnonzero(seg != 0).max() + 1] if np.any(seg != 0) else seg
        sp = speech_mask(seg, sr, floor)
        if not sp.any():
            out.append((seg, np.nan)); continue
        i0, i1 = np.flatnonzero(sp)[[0, -1]]
        a = max(0, int((i0 * FRAME - MARGIN_BEFORE) * sr))
        b = min(len(seg), int(((i1 + 1) * FRAME + MARGIN_AFTER) * sr))
        n = int(FRAME * sr)
        frames = seg[: (len(seg) // n) * n].reshape(-1, n)[sp[: len(seg) // n]]
        out.append((seg[a:b], level_db(frames)))
    return out


def edge_level(seg, sr, floor, head):
    """speech level (dB) of the first (head) / last JUMP_WIN s of speech frames in a chunk"""
    db = frame_db(seg, sr)
    i = np.flatnonzero(db > floor + SPEECH_DB)
    n = int(JUMP_WIN / FRAME)
    i = i[:n] if head else i[-n:]
    return 10 * np.log10(np.mean(10 ** (db[i] / 10))) if len(i) >= n // 2 else np.nan


def smooth_joins(chunks, sr, floor):
    """Local loudness correction: at each join, the jump (after - before, 1 s of speech each side) is pulled to
    NATURAL_JUMP; half the correction raises/lowers the END of chunk k, half the START of chunk k+1 (each capped at
    MAX_HALF dB), each ramping linearly (in dB) back to 0 over RAMP s. Returns new chunk list and the corrections."""
    out = [c.copy() for c, _ in chunks]
    corr = []
    for i in range(len(chunks) - 1):
        lb, la = edge_level(out[i], sr, floor, head=False), edge_level(out[i + 1], sr, floor, head=True)
        e = 0.0 if np.isnan(lb) or np.isnan(la) else (la - lb) - NATURAL_JUMP
        h = float(np.clip(e / 2, -MAX_HALF, MAX_HALF))
        corr.append(e)
        for seg, sign, at_end in ((out[i], +1, True), (out[i + 1], -1, False)):
            n = min(int(RAMP * sr), len(seg))
            ramp = np.linspace(0, 1, n, dtype=np.float32) if at_end else np.linspace(1, 0, n, dtype=np.float32)
            g = 10 ** (sign * h * ramp / 20)
            if at_end:
                seg[-n:] *= g
            else:
                seg[:n] *= g
    return [(c, l) for c, (_, l) in zip(out, chunks)], corr


def assemble(chunks, kinds, sr, tone, rng, fill_tone, level, smooth=False, floor=None):
    if smooth:
        chunks, _ = smooth_joins(chunks, sr, floor)
    lv = np.array([l for _, l in chunks], float)
    target = np.nanmedian(lv)
    gains = np.where(np.isnan(lv), 0.0, np.clip(target - lv, -MAX_GAIN, MAX_GAIN)) if level else np.zeros(len(lv))
    amp = 10 ** (gains / 20)
    k = int(XF * sr)
    y = chunks[0][0] * amp[0]
    joins = []
    for i, kind in enumerate(kinds):
        gap = TARGET_GAP[kind] - MARGIN_AFTER - MARGIN_BEFORE          # audible gap = margins + filler
        n_fill = max(int(round(gap * sr)), 0)
        nxt = chunks[i + 1][0] * amp[i + 1]
        if fill_tone and tone is not None:
            g = (amp[i] + amp[i + 1]) / 2
            fill = take_tone(tone, n_fill + 2 * k, rng) * g            # +2k: consumed by the two overlaps
            y = xfade_join(y, fill, k)
            joins.append(len(y) / sr - (n_fill + k) / sr / 2)
            y = xfade_join(y, nxt, k)
        else:
            joins.append(len(y) / sr + n_fill / sr / 2)
            y = np.concatenate([y, np.zeros(n_fill, np.float32), nxt])
    return y.astype(np.float32), joins, gains


# ---------------------------------------------------------------- measurement
def _jump(db, bef, aft, win):
    n = int(win / FRAME)
    b, a = bef[-n:], aft[:n]
    if len(b) < n // 2 or len(a) < n // 2:
        return np.nan
    return 10 * np.log10(np.mean(10 ** (db[a] / 10))) - 10 * np.log10(np.mean(10 ** (db[b] / 10)))


def measure(y, sr, floor, joins, kinds):
    db = frame_db(y, sr)
    act = db > floor + SPEECH_DB
    at = np.flatnonzero(act)
    zero = frame_db((y != 0).astype(np.float32), sr) < -100            # frame is entirely digital zero
    rows = []
    for t, kind in zip(joins, kinds):
        c = int(t / FRAME)
        bef, aft = at[at < c], at[at >= c]
        if not len(bef) or not len(aft):
            continue
        s, e = bef[-1] + 1, aft[0]
        rows.append(dict(kind=kind, gap=(e - s) * FRAME,
                         **{f"jump_{w}": _jump(db, bef, aft, w) for w in EVAL_WINS},
                         dropout=bool(floor > -60 and zero[s:e].sum() * FRAME >= 0.05)))
    return rows


def natural_jumps(x, sr, floor, zero_spans):
    db = frame_db(x, sr)
    act = db > floor + SPEECH_DB
    at = np.flatnonzero(act)
    a = np.concatenate([[True], act, [True]])
    d = np.diff(a.astype(np.int8))
    zs = [(int(s / FRAME) - 5, int(e / FRAME) + 5) for s, e in zero_spans]
    out = []
    for s, e in zip(np.flatnonzero(d == -1), np.flatnonzero(d == 1)):
        if (e - s) * FRAME < 0.15 or s == 0 or e >= len(act) or any(s <= be and e >= bs for bs, be in zs):
            continue
        out.append({f"jump_{w}": _jump(db, at[at < s], at[at >= e], w) for w in EVAL_WINS})
    return out


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    rows, nat, clips = [], [], []
    for tf in sorted(LISTEN.rglob("text.txt")):
        t = tf.read_text(encoding="utf-8")
        tx, br = texts_of(t), break_lines(t)
        for wav in sorted(tf.parent.glob("*_output_*.wav")):
            key = "raw" if "raw_text" in wav.name else "norm"
            ch = split_text(tx[key], MAX_W)
            breaks = br.get(wav.name) or []
            x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
            x = x[:, 0] if x.ndim > 1 else x
            floor = floor_of(frame_db(x, sr))
            nat += natural_jumps(x, sr, floor, breaks if len(ch) > 1 else [])
            if len(ch) < 2 or len(breaks) != len(ch) - 1 or any(b is None for b in breaks):
                continue
            kinds = [KIND[p] for _, p in ch[:-1]]
            clip_id = f"{tf.parent.name}__{wav.stem}"
            speech = speech_mask(x, sr, floor)
            tone = room_tone(x, sr, floor, speech, breaks)
            chunks = cut_chunks(x, sr, breaks, floor)
            outs = {"V0_original": (x, [(s + e) / 2 for s, e in breaks], np.zeros(len(ch)))}
            outs["V1_trim"] = assemble(chunks, kinds, sr, tone, rng, fill_tone=False, level=False)
            outs["V2_trim_tone"] = assemble(chunks, kinds, sr, tone, rng, fill_tone=True, level=False)
            outs["V3_trim_tone_level"] = assemble(chunks, kinds, sr, tone, rng, fill_tone=True, level=True)
            outs["V4_trim_tone_smooth"] = assemble(chunks, kinds, sr, tone, rng, fill_tone=True, level=False,
                                                   smooth=True, floor=floor)
            info = dict(clip=clip_id, folder=tf.parent.relative_to(LISTEN).as_posix(), wav=wav.name,
                        voice=wav.name.split("__")[0], floor=floor, has_tone=tone is not None)
            for v, (y, joins, gains) in outs.items():
                for k, r in enumerate(measure(y, sr, floor, joins, kinds)):
                    rows.append(dict(info, variant=v, k=k, dur=len(y) / sr, max_gain=float(np.abs(gains).max()), **r))
            clips.append((info, outs, sr, kinds))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "reassemble_breaks.csv", index=False)
    nat = pd.DataFrame(nat)

    # ---- listening sample: worst gaps, worst jumps, worst dropouts (original), random
    v0 = r[r.variant == "V0_original"].groupby("clip").agg(gap=("gap", "max"),
                                                           jump=("jump_1.0", lambda s: s.abs().max()),
                                                           drop=("dropout", "sum"))
    pick = []
    for col in ("gap", "jump", "drop"):
        pick += [c for c in v0.sort_values(col, ascending=False).index if c not in pick][:N_LISTEN]
    rest = [c for c in v0.index if c not in pick]
    pick += list(np.random.default_rng(1).choice(rest, size=min(N_LISTEN, len(rest)), replace=False))
    AB.mkdir(exist_ok=True)
    for info, outs, sr, kinds in clips:
        if info["clip"] not in pick:
            continue
        d = AB / info["clip"]
        d.mkdir(exist_ok=True)
        meta = dict(info, kinds=kinds, target_gap=TARGET_GAP, variants={})
        for v, (y, joins, gains) in outs.items():
            sf.write(str(d / f"{v}.wav"), y, sr)
            meta["variants"][v] = dict(dur=round(len(y) / sr, 2), join_times=[round(j, 2) for j in joins],
                                       chunk_gain_db=[round(float(g), 2) for g in gains])
        (d / "info.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- summary
    def dist(g):
        return pd.Series(dict(n=len(g), gap_med=g.gap.median(), gap_p90=g.gap.quantile(.9),
                              gap_gt1s=(g.gap > 1).mean(), dropout=g.dropout.mean()))

    def jdist(j):
        j = j.dropna()
        return f"{j.median():+.2f} / {(j.abs() > 3).mean():.0%} / {(j.abs() > 6).mean():.0%}"
    tbl = r.groupby("variant").apply(dist, include_groups=False).round(3)
    jt = pd.DataFrame({f"{w} s window": {v: jdist(g[f"jump_{w}"]) for v, g in r.groupby("variant")}
                       for w in EVAL_WINS})
    jt.loc["(baseline) model's own pauses"] = [jdist(nat[f"jump_{w}"]) for w in EVAL_WINS]
    by_kind = r.groupby(["kind", "variant"]).gap.agg(["median", lambda s: s.quantile(.9)]).round(2)
    by_kind.columns = ["gap_med", "gap_p90"]
    durs = r.drop_duplicates(["clip", "variant"]).pivot(index="clip", columns="variant", values="dur")
    md = ["# Re-assembly of the bridge's multi-chunk clips: long breaks and loudness at breaks", "",
          f"Clips: {r['clip'].nunique()}; breaks: {len(r) // len(VARIANTS)} per variant; "
          f"clips with usable room tone: {r.drop_duplicates('clip').has_tone.mean():.0%} "
          f"(others have an inaudible floor < {CLEAN_FLOOR} dBFS -> zero fill)", "",
          f"Target audible gaps: {TARGET_GAP} (model's own pauses: p50 0.12 / p75 0.24 / p90 0.51 s)", "",
          "## Gaps and dropouts, all breaks", "", tbl.to_string(), "",
          "## Loudness jump across the break: median dB / share |jump| > 3 dB / share > 6 dB", "",
          f"(V4 is tuned on the 1 s window only; 0.5 s and 2 s are held-out checks. Baseline n={len(nat)})", "",
          jt.to_string(), "",
          "## Gap by break kind (s)", "", by_kind.unstack("variant").to_string(), "",
          "## Clip length change vs original (s, median per clip)", "",
          " ".join(f"{v}: {np.median(durs[v] - durs['V0_original']):+.2f}" for v in VARIANTS[1:]), "",
          f"## Listening sample: {len(pick)} clips in out/ab/ (worst gap / worst jump / most dropouts / random, "
          f"{N_LISTEN} each); each folder has V0..V4 wavs + info.json (join times, chunk gains)", ""]
    (OUT / "reassemble_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
