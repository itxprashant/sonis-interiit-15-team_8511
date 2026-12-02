"""Bridge join + voice-alignment pilot (team decision, 2026-11-30): the chunked clips of the combined listening set (current final
system, normalised text, breaks 0.25 / 0.15 / 0.075 s) re-joined with train/pilots/join.py. Post-processing only: each
clip is split at its bridge breaks (located exactly as in train/long/mark_breaks.py) and re-joined.

    PART=k PARTS=n python train/long/bridge_join.py run     (CPU) -> outputs/bridge_join/<variant>/, results/bridge_join/parts/
    python train/long/bridge_join.py assemble               (CPU) -> <listen root>/part2_3_bridge_join_listen/, results/bridge_join/REPORT.md

Variants: 1_current (as generated) | 2_smooth_join (trim model padding, fades, room tone in the pause) |
3_smooth_join+level+timbre | 4_smooth_join+level+timbre+pitch.
Measures per clip, over its chunks (lower = more consistent voice): F0 spread (std of chunk median F0, cents), loudness
spread (std of chunk active RMS, dB), timbre spread (mean RMS deviation of the chunk's 24-band spectrum from the clip mean,
dB), and the gap floor (level of the quietest 10 ms in each pause; -180 dB = digital silence).
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ROOT, safe  # noqa: E402
from train.pilots import join as J  # noqa: E402
from train.pilots.longform import MAX_W, PAUSE, SPW, split_text, weight  # noqa: E402

GL = ROOT / "outputs" / "gold_listen"
GEN = GL / "gen_dev24_lf"
OUT = ROOT / "outputs" / "bridge_join"
RES = ROOT / "results" / "bridge_join"
LISTEN = ROOT.parent / "part2_3_bridge_join_listen"
VARIANTS = {"2_smooth_join": {}, "3_smooth_join+level+timbre": {"level": True, "timbre": True},
            "4_smooth_join+level+timbre+pitch": {"level": True, "timbre": True, "pitch": True}}


def locate(x, sr, chunks):
    """[(start, end)] sample indices of each break's zero run (None if not found), as mark_breaks.break_times"""
    z = np.concatenate([[False], x == 0.0, [False]])
    d = np.diff(z.astype(np.int8))
    runs = [(s, e) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if e - s >= (min(PAUSE.values()) - 0.005) * sr]
    ws, ps = [weight(c) for c, _ in chunks], [p for _, p in chunks]
    dur = len(x) / sr
    scale = max(dur - sum(ps), 1e-3) / max(sum(ws), 1e-3)
    out, t = [], 0.0
    for k in range(len(chunks) - 1):
        t += ws[k] * scale
        cand = [(abs(s / sr - t), (s, e)) for s, e in runs if (e - s) / sr >= ps[k] - 0.005 and all(s >= o[1] for o in out)]
        if not cand or min(cand)[0] > 6.0:
            return None
        r = min(cand)[1]
        out.append(r)
        t = r[1] / sr
    return out


def spreads(st):
    f0 = np.array([s["f0"] for s in st])
    f0 = f0[np.isfinite(f0)]
    b = np.array([s["bands"] for s in st])
    return {"f0_spread_cents": float(np.std(1200 * np.log2(f0 / np.median(f0)))) if len(f0) > 1 else np.nan,
            "loud_spread_db": float(np.std([s["rms_db"] for s in st])),
            "timbre_spread_db": float(np.mean(np.sqrt(((b - b.mean(0)) ** 2).mean(1))))}


def gap_floor(y, sr, gaps):
    hop = int(0.01 * sr)
    v = []
    for a, b in gaps:
        seg = y[a:b]
        if len(seg) >= hop:
            r = [np.sqrt(np.mean(seg[i:i + hop] ** 2)) for i in range(0, len(seg) - hop + 1, hop)]
            v.append(20 * np.log10(min(r) + 1e-9))
    return float(np.mean(v)) if v else np.nan


def items():
    its = json.loads((GL / "items.json").read_text())
    return [it for it in its if len(split_text(it["norm"], MAX_W)) > 1 and (GEN / f"{safe(it['key'])}__norm.wav").exists()]


def stage_run():
    part, parts = int(os.environ.get("PART", 0)), int(os.environ.get("PARTS", 1))
    its = items()[part::parts]
    rows, keep = [], {}
    for it in its:
        k = safe(it["key"])
        x, sr = sf.read(str(GEN / f"{k}__norm.wav"), dtype="float32")
        ch = split_text(it["norm"], MAX_W)
        br = locate(x, sr, ch)
        if br is None:
            rows.append({"key": it["key"], "status": "breaks not located"})
            continue
        bounds = [0] + [v for r in br for v in r] + [len(x)]
        segs = [x[bounds[2 * i]:bounds[2 * i + 1]] for i in range(len(ch))]
        trimmed = [J.trim(s, sr) for s in segs]
        base = J.stats(trimmed, sr)
        row = {"key": it["key"], "group": it["group"], "tgt": it["tgt"], "n_chunks": len(ch), "status": "ok",
               "dur_current": len(x) / sr, "gap_floor_current": gap_floor(x, sr, br)}
        row.update({f"current_{m}": v for m, v in spreads(base).items()})
        (OUT / "1_current").mkdir(parents=True, exist_ok=True)
        shutil.copy2(GEN / f"{k}__norm.wav", OUT / "1_current" / f"{k}.wav")
        per = {"current": base}
        for name, kw in VARIANTS.items():
            y, applied = J.join_chunks(segs, [p for _, p in ch], sr, seed=len(k), **kw)
            (OUT / name).mkdir(parents=True, exist_ok=True)
            sf.write(OUT / name / f"{k}.wav", y, sr)
            al = J.align([J.trim(s, sr) for s in segs], sr, **kw)[0] if kw else trimmed
            st = J.stats(al, sr)
            per[name] = st
            tag = name.split("_", 1)[0]
            row.update({f"v{tag}_{m}": v for m, v in spreads(st).items()})
            row[f"v{tag}_dur"] = len(y) / sr
            row[f"v{tag}_applied"] = json.dumps(applied)
            # gap floor of the re-joined clip: the pause sits after each trimmed chunk
            pos, gaps = 0, []
            for i, c in enumerate(al[:-1]):
                pos += len(c)
                n = int(round(ch[i][1] * sr))
                gaps.append((pos, pos + n))
                pos += n
            row[f"v{tag}_gap_floor"] = gap_floor(y, sr, gaps)
        rows.append(row)
        if it["group"] == "longest" and it["rank"] < 3:
            keep[k] = {v: [{"f0_frames": s["f0_frames"].tolist(), "bands": s["bands"].tolist(), "rms_db": s["rms_db"]}
                           for s in st] for v, st in per.items()}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "parts").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "parts" / f"part{part}of{parts}.csv", index=False)
    (RES / "parts" / f"plotdata{part}of{parts}.json").write_text(json.dumps(keep))
    print(f"part {part}/{parts}: {len(rows)} clips, {sum(r.get('status') == 'ok' for r in rows)} ok")


def plots(data, dst):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dst.mkdir(parents=True, exist_ok=True)
    centers = np.sqrt(J.BANDS[:-1] * J.BANDS[1:])
    for k, per in data.items():
        fig, ax = plt.subplots(2, 3, figsize=(16, 8))
        for row, v in enumerate(["current", "4_smooth_join+level+timbre+pitch"]):
            for i, s in enumerate(per[v]):
                f = np.array(s["f0_frames"])
                if len(f):
                    ax[row, 0].hist(f, bins=40, range=(60, 400), histtype="step", label=f"chunk {i + 1}")
                ax[row, 1].semilogx(centers, s["bands"], label=f"chunk {i + 1}")
            ax[row, 2].bar(range(1, len(per[v]) + 1), [s["rms_db"] for s in per[v]])
            ax[row, 0].set_title(f"{'before' if row == 0 else 'after (level+timbre+pitch)'}: F0 distribution per chunk (Hz)")
            ax[row, 1].set_title("long-term spectrum per chunk (dB)")
            ax[row, 2].set_title("active-speech loudness per chunk (dB)")
            ax[row, 0].legend(fontsize=7)
        fig.suptitle(k)
        fig.tight_layout()
        fig.savefig(dst / f"{k}.png", dpi=80)
        plt.close(fig)


def stage_assemble():
    d = pd.concat([pd.read_csv(f) for f in sorted((RES / "parts").glob("part*.csv"))])
    d.to_csv(RES / "details.csv", index=False)
    ok = d[d.status == "ok"]
    its = {it["key"]: it for it in json.loads((GL / "items.json").read_text())}
    if LISTEN.exists():                       # never delete: an older build is moved aside
        import time
        shutil.move(str(LISTEN), str(LISTEN) + "_prev_" + time.strftime("%H%M%S"))
    names = ["1_current"] + list(VARIANTS)
    for r in ok.itertuples():
        it = its[r.key]
        k = safe(r.key)
        f = LISTEN / it["group"] / f"{it['tgt']}_{it['rank'] + 1:02d}__{safe(it['id'])}"
        f.mkdir(parents=True, exist_ok=True)
        p = f"{it['speaker']}__"
        shutil.copy2(it["enroll"], f / f"{p}0_enrollment_{it['enroll_lang']}.wav")
        for n in names:
            shutil.copy2(OUT / n / f"{k}.wav", f / f"{p}{n}.wav")
        ch = split_text(it["norm"], MAX_W)
        lines = [f"normalised text:\n{it['norm']}\n", f"bridge chunks ({len(ch)}):"]
        lines += [f"  [{i}] {c}" + (f"   || {p:.3f} s" if p else "") for i, (c, p) in enumerate(ch, 1)]
        (f / "text.txt").write_text("\n".join(lines) + "\n")
    data = {}
    for fj in sorted((RES / "parts").glob("plotdata*.json")):
        data.update(json.loads(fj.read_text()))
    plots(data, LISTEN / "plots")
    cols = [("current", "1 current"), ("v2", "2 smooth join"), ("v3", "3 + level + timbre"), ("v4", "4 + pitch")]
    md = ["# Bridge joins and chunk-to-chunk voice consistency (current final system, chunked clips)", "",
          f"{len(ok)} clips with >= 2 chunks (of {len(d)}; breaks not located: {(d.status != 'ok').sum()}), normalised text, "
          "4 dev-set voices per sentence. Lower spread = chunks sound more like one voice. Gap floor = level of the "
          "quietest 10 ms inside the pauses (-180 dB = digital silence, the audible dropout).", "",
          "| measure | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for m, lab in (("f0_spread_cents", "F0 spread between chunks (cents)"), ("loud_spread_db", "loudness spread (dB)"),
                   ("timbre_spread_db", "timbre spread (dB)"), ("gap_floor", "gap floor (dB)"), ("dur", "clip length (s)")):
        vals = []
        for c, _ in cols:
            col = f"{c}_{m}" if c != "current" or m not in ("gap_floor", "dur") else {"gap_floor": "gap_floor_current", "dur": "dur_current"}[m]
            if c == "current" and m in ("gap_floor", "dur"):
                col = {"gap_floor": "gap_floor_current", "dur": "dur_current"}[m]
            vals.append(f"{ok[col].mean():.2f}" if col in ok else "")
        md.append(f"| {lab} | " + " | ".join(vals) + " |")
    md += ["", "Per-chunk F0 histograms, spectra and loudness before / after: plots/ in the listening folder."]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "REPORT.md").write_text("\n".join(md) + "\n")
    (LISTEN / "README.txt").write_text(
        "Bridge joins (team decision, 2026-11-30): the current final system's chunked clips (texts > 10 s), re-joined. Per voice:\n"
        "  0_enrollment, 1_current (as generated: breaks 0.25 / 0.15 s of digital silence + ~0.2 s model padding),\n"
        "  2_smooth_join (model padding trimmed, 10 ms fades, the pause filled with the clip's own room tone; pause = "
        "0.25 s after a full stop / 0.15 s after a comma),\n  3_smooth_join+level+timbre (each chunk's loudness and "
        "average spectrum nudged toward the clip's average: at most 4 dB / 3 dB per band),\n  4_smooth_join+level+timbre+pitch "
        "(also each chunk's median pitch moved toward the clip's median, at most 1 semitone).\n"
        "Words are never changed or regenerated. Numbers: results/bridge_join/REPORT.md; plots/ = per-chunk pitch "
        "distributions, spectra and loudness, before vs after.\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    {"run": stage_run, "assemble": stage_assemble}[sys.argv[1]]()
