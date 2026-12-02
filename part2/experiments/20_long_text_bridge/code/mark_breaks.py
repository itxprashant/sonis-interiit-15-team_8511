"""Mark the long-text bridge's breaks in every listening folder's text.txt (team decision, 2026-11-30).

    python train/long/mark_breaks.py [<listen root> ...]      (default: the combined listen folder + round-3 folders)

For each sentence folder: the chunks the bridge cut the text into (train/pilots/longform.split_text, max 10 s = the frozen
recipe; deterministic from the text alone, so the same for every voice and every model), the silence held after each
chunk, the text with the breaks marked inline, and for every output wav the time (s) where each break's silence starts.
Break times are found exactly: the bridge inserts digital silence (exact zeros) of 0.50 / 0.30 / 0.15 s, so a run of
exact zeros of >= 0.145 s (and <= 3 s; a chunk's own trailing zeros can lengthen it) is a break. Re-running replaces the section (idempotent).
"""
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from train.pilots.longform import MAX_W, PAUSE, SPW, split_text, weight  # noqa: E402

LISTEN_ROOT = Path(__file__).resolve().parents[3]
ROOTS = [LISTEN_ROOT / "part2_3_combined_listen", LISTEN_ROOT / "part2_3_round3_listen_interim_25k", LISTEN_ROOT / "part2_3_round3_listen"]
TAG = "=== BRIDGE BREAKS"
KIND = {PAUSE["major"]: "full stop", PAUSE["minor"]: "comma", PAUSE["word"]: "between words (over-long phrase)"}


def texts_of(t):
    """{'norm': ..., 'raw': ...} from either text.txt layout"""
    out = {}
    for key, pat in (("norm", r"normalised text[^\n]*:\n(.*?)(?:\n\n|\Z)"), ("raw", r"raw text:\n(.*?)(?:\n\n|\Z)")):
        m = re.search(pat, t, re.S)
        if m:
            out[key] = m.group(1).strip()
    return out


def zero_runs(path):
    """[(start_s, end_s)] of exact-zero runs >= 0.145 s, and the clip length"""
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    z = np.concatenate([[False], x == 0.0, [False]])
    d = np.diff(z.astype(np.int8))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lo = (min(PAUSE.values()) - 0.005) * sr
    return [(s / sr, e / sr) for s, e in zip(starts, ends) if e - s >= lo], len(x) / sr


def break_times(path, chunks):
    """Each bridge break = the exact-zero run nearest to where the break should fall. The model's own pauses can also be
    exact zeros, so runs are not simply counted: the expected time of break k comes from the chunk weights scaled to
    the clip's speech length (OmniVoice sets each chunk's length from its text weight), and the run must be at least as
    long as the inserted silence."""
    runs, dur = zero_runs(path)
    ws = [weight(c) for c, _ in chunks]
    ps = [p for _, p in chunks]
    scale = max(dur - sum(ps), 1e-3) / max(sum(ws), 1e-3)
    out, t = [], 0.0
    for k in range(len(chunks) - 1):
        t += ws[k] * scale
        cand = [(abs(r[0] - t), r) for r in runs if r[1] - r[0] >= ps[k] - 0.005]
        if cand and min(cand)[0] <= 6.0:
            r = min(cand)[1]
            out.append(f"{r[0]:.2f}-{r[1]:.2f}")
            t = r[1]
        else:
            out.append(f"~{t:.2f}?")
            t += ps[k]
    return out, dur, len(runs)


def section(label, text):
    ch = split_text(text, MAX_W)
    lines = [f"{label}: {len(ch)} chunk(s); estimated length {weight(' '.join(text.split())) * SPW:.1f} s "
             f"(bridge cuts only texts over {MAX_W * SPW:.0f} s, at punctuation)"]
    if len(ch) == 1:
        lines.append("  no break: generated in ONE call")
        return lines, 0
    for i, (c, p) in enumerate(ch, 1):
        tail = f"   || {p:.2f} s silence ({KIND.get(p, '?')})" if p > 0 else "   (end)"
        lines.append(f"  [{i}] (~{weight(c) * SPW:.1f} s) {c}{tail}")
    inline = "".join(c + (f"  ||{p:.2f}s||  " if p > 0 else "") for c, p in ch)
    lines.append(f"  inline: {inline}")
    return lines, len(ch) - 1


def mark(folder):
    tf = folder / "text.txt"
    t = tf.read_text()
    t = t.split("\n" + TAG)[0].rstrip("\n")
    tx = texts_of(t)
    wavs = sorted(w for w in folder.glob("*.wav") if "enrollment" not in w.name)
    out, nbad = ["", f"{TAG} (long-text bridge, frozen recipe: chunks <= 10 s, cut at punctuation) ==="], 0
    for key, label in (("norm", "normalised text"), ("raw", "raw text")):
        if key not in tx:
            continue
        mine = [w for w in wavs if ("raw_text" in w.name) == (key == "raw")]
        if not mine:
            continue
        lines, nb = section(label, tx[key])
        out += lines
        out.append(f"  break times in each clip (silence start-end in seconds; '~t?' = no silence found near the expected time t):")
        ch = split_text(tx[key], MAX_W)
        for w in mine:
            if nb == 0:
                out.append(f"    {w.name}: -   (clip {sf.info(str(w)).duration:.1f} s)")
                continue
            hits, dur, nr = break_times(w, ch)
            bad = sum(h.endswith("?") for h in hits)
            nbad += bad > 0
            out.append(f"    {w.name}: {', '.join(hits)}   (clip {dur:.1f} s)" + (f"   [{bad} not located]" if bad else ""))
        out.append("")
    tf.write_text(t + "\n" + "\n".join(out) + "\n")
    return nbad


def main(roots):
    for r in roots:
        if not r.exists():
            print(f"{r}: missing, skipped")
            continue
        fs = sorted(p.parent for p in r.rglob("text.txt"))
        bad = sum(mark(f) for f in fs)
        print(f"{r}: {len(fs)} folders marked; clips whose found breaks != expected: {bad}")


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]] or ROOTS)
