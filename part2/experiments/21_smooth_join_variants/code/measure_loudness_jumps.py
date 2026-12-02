"""Loudness across the bridge's breaks vs across the model's own pauses (read-only; CPU).

For every multi-chunk clip in mirror/part2_3_combined_listen:
  - bridge joins: speech level (dB, active frames) in the last WIN s of speech before the break vs the first WIN s after
  - natural pauses: same measure around each pause of >= MIN_PAUSE s that the model itself made inside a chunk
    (the baseline: how much level changes across a pause in this system's normal speech)
  - noise floor: level of the non-speech, non-zero frames inside chunks (what the bridge's exact zeros replace)

    PYTHONUTF8=1 python measure_loudness_jumps.py   -> out/loud_jumps.csv, out/loud_summary.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure_joins import FRAME, LISTEN, MAX_W, PAUSE, break_lines, frame_db, split_text, texts_of  # noqa: E402

OUT = HERE / "out"
WIN = 1.0            # s of active speech each side
MIN_PAUSE = 0.15     # s, natural pause = inactive run at least this long inside a chunk
REL_DB = -35.0
KIND = {v: k for k, v in PAUSE.items()}


def level(db_frames):
    return 10 * np.log10(np.mean(10 ** (db_frames / 10))) if len(db_frames) else np.nan


def around(db, active, s_frame, e_frame, n):
    """level of the last n active frames before s_frame and the first n active frames after e_frame"""
    bi = np.where(active[:s_frame])[0][-n:]
    ai = e_frame + np.where(active[e_frame:])[0][:n]
    return level(db[bi]), level(db[ai]), len(bi), len(ai)


def main():
    rows, floors = [], []
    n = int(WIN / FRAME)
    for tf in sorted(LISTEN.rglob("text.txt")):
        t = tf.read_text(encoding="utf-8")
        tx, br = texts_of(t), break_lines(t)
        for wav in sorted(tf.parent.glob("*.wav")):
            if "enrollment" in wav.name:
                continue
            key = "raw" if "raw_text" in wav.name else "norm"
            chunks = split_text(tx[key], MAX_W)
            breaks = br.get(wav.name, []) if len(chunks) > 1 else []
            if len(chunks) > 1 and (len(breaks) != len(chunks) - 1 or any(b is None for b in breaks)):
                continue
            x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x[:, 0]
            db = frame_db(x, sr)
            active = db > np.percentile(db, 95) + REL_DB
            nz = frame_db((x != 0).astype(np.float32), sr) > -100          # frame has any non-zero sample
            zero_frames = ~nz
            base = dict(folder=tf.parent.relative_to(LISTEN).as_posix(), wav=wav.name, text=key,
                        voice=wav.name.split("__")[0], n_chunks=len(chunks))
            # bridge joins
            bridge_spans = []
            for k, ((s, e), (_, p)) in enumerate(zip(breaks, chunks)):
                sf_, ef = int(s / FRAME), int(e / FRAME)
                bridge_spans.append((sf_, ef))
                lb, la, nb, na = around(db, active, sf_, ef, n)
                rows.append(dict(base, site="bridge", kind=KIND.get(p, "?"), t=s, before_db=lb, after_db=la,
                                 n_before=nb, n_after=na))
            # natural pauses: inactive runs >= MIN_PAUSE that do not overlap a bridge join or the clip edges
            a = np.concatenate([[True], active, [True]])
            d = np.diff(a.astype(np.int8))
            starts, ends = np.where(d == -1)[0], np.where(d == 1)[0]
            for s_, e_ in zip(starts, ends):
                if (e_ - s_) * FRAME < MIN_PAUSE or s_ == 0 or e_ >= len(active):
                    continue
                if any(s_ <= be + 5 and e_ >= bs - 5 for bs, be in bridge_spans):
                    continue
                lb, la, nb, na = around(db, active, s_, e_, n)
                rows.append(dict(base, site="natural", kind="pause", t=s_ * FRAME, before_db=lb, after_db=la,
                                 n_before=nb, n_after=na))
            # noise floor: inactive frames that are not exact digital zero
            fl = db[(~active) & (~zero_frames)]
            if len(fl):
                floors.append(dict(base, floor_db_median=np.median(fl), speech_db=level(db[active]),
                                   zero_s=zero_frames.sum() * FRAME))
    r, f = pd.DataFrame(rows), pd.DataFrame(floors)
    r = r[(r.n_before >= n // 2) & (r.n_after >= n // 2)].copy()           # enough speech on both sides
    r["jump_db"] = r.after_db - r.before_db
    r.to_csv(OUT / "loud_jumps.csv", index=False)
    f["floor_below_speech_db"] = f.speech_db - f.floor_db_median

    def dist(g):
        j = g.jump_db
        return pd.Series(dict(n=len(j), median=j.median(), mean_abs=j.abs().mean(), p10=j.quantile(.1),
                              p90=j.quantile(.9), share_abs_gt3=(j.abs() > 3).mean(), share_abs_gt6=(j.abs() > 6).mean()))

    md = ["# Loudness across breaks: bridge joins vs the model's own pauses", "",
          f"Level = mean power of the last / first {WIN:.0f} s of active speech each side; jump = after - before (dB).",
          f"Natural pauses = model-made silences >= {MIN_PAUSE} s inside a chunk (baseline).", "",
          "## Jump by type", "",
          r.groupby(["site", "kind"]).apply(dist, include_groups=False).round(2).to_string(), "",
          "## Bridge joins: jump by enrollee voice (mean |jump| dB)", "",
          r[r.site == "bridge"].groupby("voice").jump_db.agg(n="size", median="median",
                                                                mean_abs=lambda s: s.abs().mean())
          .round(2).sort_values("mean_abs", ascending=False).to_string(), "",
          "## Largest bridge jumps", "",
          r[r.site == "bridge"].assign(a=r.jump_db.abs()).sort_values("a", ascending=False).head(12)
          [["folder", "wav", "kind", "t", "before_db", "after_db", "jump_db"]].round(2).to_string(index=False), "",
          "## Background floor that the bridge's exact zeros replace", "",
          f"- clips: {len(f)}; model's own silence floor: median {f.floor_db_median.median():.1f} dBFS "
          f"(10-90 %: {f.floor_db_median.quantile(.1):.1f} to {f.floor_db_median.quantile(.9):.1f}); "
          f"{f.floor_below_speech_db.median():.1f} dB below speech",
          "- the bridge's inserted silence is exact digital zero (-inf dBFS)", ""]
    (OUT / "loud_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
