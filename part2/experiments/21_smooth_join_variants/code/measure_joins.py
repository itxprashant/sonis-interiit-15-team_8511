"""Measure the long-text bridge's joins in the frozen listening set (read-only; CPU).

For every multi-chunk clip in mirror/part2_3_combined_listen:
  #1  gap at each break: exact-zero run, and the audible gap (last speech frame before -> first speech frame after)
  #5  each chunk's actual duration vs the bridge's estimate (weight x SPW)
  #4  each chunk's speech level (dB RMS over active frames) -> spread within the clip

Chunk texts / pauses come from the bridge's own split_text (imported from the mirror, unchanged); break positions
come from the "BRIDGE BREAKS" section that mark_breaks.py wrote into each text.txt.

    PYTHONUTF8=1 python measure_joins.py            -> out/joins_breaks.csv, out/joins_chunks.csv, out/joins_summary.md
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
MIRROR = HERE.parent / "mirror"
LISTEN = MIRROR / "part2_3_combined_listen"
sys.path.insert(0, str(MIRROR / "part2_codebook_train"))
from train.pilots.longform import MAX_W, PAUSE, SPW, split_text, weight  # noqa: E402

OUT = HERE / "out"
FRAME = 0.010            # s, activity frame
REL_DB = -35.0           # a frame is "speech" if within 35 dB of the clip's 95th-percentile frame level
KIND = {v: k for k, v in PAUSE.items()}


def texts_of(t):
    out = {}
    for key, pat in (("norm", r"normalised text[^\n]*:\n(.*?)(?:\n\n|\Z)"), ("raw", r"raw text:\n(.*?)(?:\n\n|\Z)")):
        m = re.search(pat, t, re.S)
        if m:
            out[key] = m.group(1).strip()
    return out


def break_lines(t):
    """{wav name: [(start, end) or None]} from the BRIDGE BREAKS section"""
    sec = t.split("=== BRIDGE BREAKS", 1)
    if len(sec) < 2:
        return {}
    out = {}
    for m in re.finditer(r"^\s+(\S+\.wav): (.*?)\s+\(clip", sec[1], re.M):
        items = [x.strip() for x in m.group(2).split(",")]
        if items == ["-"]:
            continue
        out[m.group(1)] = [tuple(map(float, x.split("-"))) if not x.startswith("~") else None for x in items]
    return out


def frame_db(x, sr):
    n = int(FRAME * sr)
    m = len(x) // n
    f = x[: m * n].reshape(m, n)
    return 10 * np.log10(np.mean(f.astype(np.float64) ** 2, axis=1) + 1e-12)


def main():
    OUT.mkdir(exist_ok=True)
    brows, crows, skipped = [], [], 0
    for tf in sorted(LISTEN.rglob("text.txt")):
        t = tf.read_text(encoding="utf-8")
        tx, br = texts_of(t), break_lines(t)
        for wav in sorted(tf.parent.glob("*.wav")):
            if "enrollment" in wav.name:
                continue
            key = "raw" if "raw_text" in wav.name else "norm"
            chunks = split_text(tx[key], MAX_W)
            if len(chunks) == 1:
                continue
            breaks = br.get(wav.name)
            if not breaks or len(breaks) != len(chunks) - 1 or any(b is None for b in breaks):
                skipped += 1
                continue
            x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x[:, 0]
            db = frame_db(x, sr)
            active = db > np.percentile(db, 95) + REL_DB
            act_t = np.where(active)[0] * FRAME
            dur = len(x) / sr
            # chunk spans: [0, b1.start], [b1.end, b2.start], ..., [bn.end, dur]
            edges = [0.0] + [v for b in breaks for v in b] + [dur]
            spans = list(zip(edges[0::2], edges[1::2]))
            for i, ((c, p), (s, e)) in enumerate(zip(chunks, spans)):
                lo, hi = int(s / FRAME), int(e / FRAME)
                a = active[lo:hi]
                lvl = 10 * np.log10(np.mean(10 ** (db[lo:hi][a] / 10))) if a.any() else np.nan
                crows.append(dict(folder=tf.parent.relative_to(LISTEN).as_posix(), wav=wav.name, text=key,
                                  lang=tf.parent.name[:2], voice=wav.name.split("__")[0], chunk=i, n_chunks=len(chunks),
                                  est_s=weight(c) * SPW, act_s=e - s, level_db=lvl,
                                  digits=sum(ch.isdigit() for ch in c)))
            for k, ((s, e), (_, p)) in enumerate(zip(breaks, chunks)):
                before = act_t[act_t < s]
                after = act_t[act_t >= e]
                gap = (after[0] if len(after) else e) - (before[-1] + FRAME if len(before) else s)
                brows.append(dict(folder=tf.parent.relative_to(LISTEN).as_posix(), wav=wav.name, text=key,
                                  lang=tf.parent.name[:2], break_k=k, kind=KIND.get(p, "?"), pause_s=p,
                                  zero_run_s=e - s, audible_gap_s=gap))
    b, c = pd.DataFrame(brows), pd.DataFrame(crows)
    b.to_csv(OUT / "joins_breaks.csv", index=False)
    c.to_csv(OUT / "joins_chunks.csv", index=False)
    c["ratio"] = c.act_s / c.est_s
    c["over10"] = c.act_s > 10.0
    spread = c.groupby(["folder", "wav"]).level_db.agg(lambda s: s.max() - s.min())

    md = ["# Bridge joins in part2_3_combined_listen (frozen recipe)", "",
          f"Multi-chunk clips measured: {c.groupby(['folder', 'wav']).ngroups}; breaks: {len(b)}; "
          f"clips skipped (breaks not located): {skipped}", "",
          "## #1 Gap at each break (seconds)", "",
          b.groupby("kind")[["pause_s", "zero_run_s", "audible_gap_s"]].agg(["count", "median"]).round(3)
          .to_string(), "",
          "Audible gap percentiles by kind (10 / 50 / 90):", ""]
    for k, g in b.groupby("kind"):
        md.append(f"- {k}: " + " / ".join(f"{q:.2f}" for q in np.percentile(g.audible_gap_s, [10, 50, 90])))
    md += ["", "## #5 Chunk length: actual vs the bridge's estimate", "",
           f"- chunks: {len(c)}; actual > 10 s: {c.over10.sum()} ({c.over10.mean():.0%}); "
           f"actual > 15 s: {(c.act_s > 15).sum()}; max {c.act_s.max():.1f} s",
           f"- actual / estimate, median {c.ratio.median():.2f} (10-90 %: {c.ratio.quantile(.1):.2f}-"
           f"{c.ratio.quantile(.9):.2f})", "",
           "By text form x language (median ratio, share of chunks > 10 s):", "",
           c.groupby(["text", "lang"]).agg(n=("ratio", "size"), median_ratio=("ratio", "median"),
                                          share_over10=("over10", "mean"), max_act_s=("act_s", "max"))
           .round(2).to_string(), "",
           "By enrollee voice (median ratio):", "",
           c.groupby("voice").agg(n=("ratio", "size"), median_ratio=("ratio", "median"),
                                  share_over10=("over10", "mean")).round(2).sort_values("median_ratio").to_string(),
           "", "Chunks with digits vs without (median ratio): "
           f"with {c[c.digits > 0].ratio.median():.2f} (n={int((c.digits > 0).sum())}), "
           f"without {c[c.digits == 0].ratio.median():.2f} (n={int((c.digits == 0).sum())})", "",
           "## #4 Loudness spread between chunks of one clip (max - min speech dB)", "",
           f"- clips: {len(spread)}; median {spread.median():.2f} dB; 90th pct {spread.quantile(.9):.2f} dB; "
           f"max {spread.max():.2f} dB; clips with spread > 3 dB: {(spread > 3).sum()}", ""]
    (OUT / "joins_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
