"""Apply the frozen join to finished clips (team decision, 2026-11-30: "remove blend, keep the join version"; also trim the
sentence's starting pause). Same result as long_generate(join=JOIN) at generation time, applied after the fact so every
system of this round is treated identically, whatever code version generated it.

postjoin(x, sr, text) -> (y, breaks, chunks): the clip split at its bridge breaks (exact-zero runs, train/long/bridge_join.
    locate), re-joined with train/pilots/join.join_chunks (+ level / timbre / pitch alignment of the chunks): each chunk trimmed to its
    speech (also the clip's start and end), 10 ms fades, room tone so the HEARD gap = the bridge pause. One-call clips
    are only trimmed. breaks = [(start_s, end_s)] of each gap in the output.
joinify_folder(folder): every output wav of a listening sentence folder rewritten in place with postjoin (enrollment
    clips untouched), and the "=== BRIDGE BREAKS" section of its text.txt rewritten with the chunks and the gap times.

    python train/long/postjoin.py <listen root or sentence folder> ...
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from train.long.bridge_join import locate  # noqa: E402
from train.long.mark_breaks import KIND, TAG, texts_of  # noqa: E402
from train.pilots.join import join_chunks  # noqa: E402
from train.pilots.longform import MAX_W, SPW, split_text, weight  # noqa: E402

JOIN = {}   # frozen (team decision, 2026-11-30 16:10): smooth join only; alignment (no pitch) is a separate step (align_folder.py)


_W = None


def word_list(segs, sr, lang):
    """[[(word start, word end), ...]] per segment from whisper-large-v3 word timestamps"""
    global _W
    if _W is None:
        from train.pilots.joined_prompt import Words
        _W = Words()
    return [[(w[1], w[2]) for w in _W(np.asarray(s, dtype=np.float32), lang) if w[1] is not None and w[2] is not None]
            for s in segs]


def word_bounds(segs, sr, lang):
    """[(first word start, last word end)] per segment (POSTJOIN_WORDS=1, smooth join v2 / v3)"""
    return [(ws[0][0], ws[-1][1]) if ws else (0.0, len(s) / sr) for s, ws in zip(segs, word_list(segs, sr, lang))]


def postjoin(x, sr, text, seed=0, lang=None):
    ch = split_text(text, MAX_W)
    if len(ch) > 1 and not (x == 0.0).any():
        return x, None, ch                      # already joined (no digital silence left): leave as is
    br = locate(x, sr, ch) if len(ch) > 1 else []
    if br is None:
        return x, None, ch
    b = [0] + [v for r in br for v in r] + [len(x)]
    segs = [x[b[2 * i]:b[2 * i + 1]] for i in range(len(ch))]
    if os.environ.get("POSTJOIN_V4") == "1" and lang:      # v4: Whisper words + Silero VAD, long inner pauses shortened
        y, _, breaks = join_chunks(segs, [p for _, p in ch], sr, seed=seed, return_breaks=True,
                                   speech=word_list(segs, sr, lang), **JOIN)
        return y, breaks, ch
    wb = word_bounds(segs, sr, lang) if os.environ.get("POSTJOIN_WORDS") == "1" and lang else None
    y, _, breaks = join_chunks(segs, [p for _, p in ch], sr, seed=seed, return_breaks=True, words=wb, **JOIN)
    return y, breaks, ch


def joinify_folder(f):
    f = Path(f)
    full = (f / "text.txt").read_text()
    keep = ""                                    # an alignment section (align_folder.py) is kept at the end
    if "\n=== CHUNK ALIGNMENT" in full:
        full, keep = full.split("\n=== CHUNK ALIGNMENT", 1)
        keep = "\n=== CHUNK ALIGNMENT" + keep
    t = full.split("\n" + TAG)[0].rstrip("\n")
    tx = texts_of(t)
    how = (("smooth join v4: each chunk cut to its speech (Whisper words + Silero VAD)" if os.environ.get("JOIN_SPEECH") == "union"
            else "smooth join v5: each chunk cut to its speech (Silero VAD; a Whisper word only if the VAD missed it entirely)")
           + ", non-speech inside a chunk longer than 0.30 s shortened to 0.30 s" if os.environ.get("POSTJOIN_V4") == "1" else
           "smooth join v3: chunks cut at their words, nothing louder than -30 dB re speech cut")
    sec, bad = ["", f"{TAG} (chunks <= 10 s cut at punctuation; {how}; start / end silence trimmed) ==="], 0
    for key, label in (("norm", "normalised text"), ("raw", "raw text")):
        wavs = sorted(w for w in f.glob("*.wav") if "enrollment" not in w.name and ("raw_text" in w.name) == (key == "raw"))
        if key not in tx or not wavs:
            continue
        ch = split_text(tx[key], MAX_W)
        sec.append(f"{label}: {len(ch)} chunk(s); estimated length {weight(' '.join(tx[key].split())) * SPW:.1f} s")
        if len(ch) == 1:
            sec.append("  no break: generated in ONE call")
        for i, (c, p) in enumerate(ch, 1):
            if len(ch) > 1:
                sec.append(f"  [{i}] (~{weight(c) * SPW:.1f} s) {c}" + (f"   || {p:.3f} s gap ({KIND.get(p, '?')})" if p else "   (end)"))
        if len(ch) > 1:
            sec.append("  inline: " + "".join(c + (f"  ||{p:.2f}s||  " if p else "") for c, p in ch))
            sec.append("  gaps in each clip (start-end, seconds):")
        for w in wavs:
            x, sr = sf.read(str(w), dtype="float32")
            y, breaks, _ = postjoin(x, sr, tx[key], seed=len(w.name), lang=f.name.split("_")[0])   # 2026-12-01: "bho_.." folders gave "bh" (Whisper rejects it)
            if breaks is None:
                bad += 1
                if len(ch) > 1:
                    sec.append(f"    {w.name}: breaks not located - left as generated")
                continue
            sf.write(str(w), y, sr)
            if len(ch) > 1:
                sec.append(f"    {w.name}: {', '.join(f'{a:.2f}-{b:.2f}' for a, b in breaks)}   (clip {len(y) / sr:.1f} s)")
        sec.append("")
    (f / "text.txt").write_text(t + "\n" + "\n".join(sec) + "\n" + keep)
    return bad


def main(paths):
    from train.pilots import join as J
    for p in map(Path, paths):
        fs = sorted({q.parent for q in p.rglob("text.txt")}) if not (p / "text.txt").exists() else [p]
        fs = fs[int(os.environ.get("PART", 0))::int(os.environ.get("PARTS", 1))]
        if os.environ.get("SKIP_DONE") == "1":      # resume: leave sentence folders this version already processed
            tag = "smooth join v4" if os.environ.get("JOIN_SPEECH") == "union" else "smooth join v5"
            fs = [f for f in fs if tag not in (f / "text.txt").read_text()]
        J.TRIM_LOG.clear()
        J.GAP_LOG.clear()
        J.V4_LOG.clear()
        J.RESCUED.clear()
        bad = sum(joinify_folder(f) for f in fs)
        tl = np.array([x[:3] for x in J.TRIM_LOG if np.isfinite(x[2])]) if J.TRIM_LOG else np.zeros((0, 3))
        print(f"{p}: {len(fs)} folders joined; clips left as generated: {bad}")
        if len(tl):
            print(f"  trim over {len(J.TRIM_LOG)} chunks: cut at start median {np.median(tl[:, 0]):.3f} s, at end median "
                  f"{np.median(tl[:, 1]):.3f} s; loudest frame cut (dB re speech level): median {np.median(tl[:, 2]):.1f}, "
                  f"max {tl[:, 2].max():.1f}; chunks with a cut frame louder than -40 dB: {(tl[:, 2] > -40).sum()}, "
                  f"louder than -30 dB: {(tl[:, 2] > -30).sum()}")
        g = [x for x in J.TRIM_LOG if len(x) > 3]
        if g:
            v2 = np.array([x[4] for x in g])
            print(f"  speech guard widened {int(sum(x[3] for x in g))} of {len(g)} chunks (v2 rule would have cut a frame "
                  f"louder than -30 dB in {(v2 > -30).sum()}, louder than -20 dB in {(v2 > -20).sum()})")
        if J.V4_LOG:
            v = np.array([r[:4] for r in J.V4_LOG])
            ld = np.array([r[4] for r in J.V4_LOG if np.isfinite(r[4])])
            print(f"  v4 trim over {len(v)} chunks: cut at start median {np.median(v[:, 0]):.3f} s (max {v[:, 0].max():.2f}), "
                  f"at end median {np.median(v[:, 1]):.3f} s (max {v[:, 1].max():.2f}); inner non-speech removed: "
                  f"{v[:, 2].sum():.1f} s in {int(v[:, 3].sum())} pauses ({(v[:, 3] > 0).mean() * 100:.0f} % of chunks); "
                  f"loudest removed frame dB re speech: median {np.median(ld) if len(ld) else float('nan'):.1f}, "
                  f"max {ld.max() if len(ld) else float('nan'):.1f}; Whisper words rescued (VAD missed them): {sum(J.RESCUED)} in "
                  f"{sum(1 for r in J.RESCUED if r)} chunks")
        if J.GAP_LOG:
            gl = np.array(J.GAP_LOG)
            for pz in sorted(set(gl[:, 0])):
                h = gl[gl[:, 0] == pz, 1]
                print(f"  heard gap at {pz:.3f} s breaks ({len(h)}): median {np.median(h):.3f} s, mean {h.mean():.3f}, "
                      f"90th pct {np.percentile(h, 90):.3f}, max {h.max():.3f}; equal to the pause in "
                      f"{(h <= pz + 1e-3).mean() * 100:.0f} %")


if __name__ == "__main__":
    main(sys.argv[1:])
