"""Does the cluster's step 0 reproduce the a team member's shipped denoised enrollments (enroll_clean/)? Per file: correlation and
level difference between the cluster output and the shipped file.   python check_stage0_repro.py <cluster out dir>"""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
ref = Path(__file__).resolve().parent / "enroll_clean"
rows = []
for f in sorted(Path(sys.argv[1]).glob("*.wav")):
    a, _ = sf.read(f, dtype="float32"); b, _ = sf.read(ref / f.name, dtype="float32")
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    c = float(np.corrcoef(a, b)[0, 1]); d = 20 * np.log10((np.sqrt(np.mean((a - b) ** 2)) + 1e-9) / (np.sqrt(np.mean(b ** 2)) + 1e-9))
    rows.append((f.name, c, d))
c = np.array([r[1] for r in rows]); d = np.array([r[2] for r in rows])
print(f"{len(rows)} files: correlation min {c.min():.4f} median {np.median(c):.4f}; difference re signal: max {d.max():.1f} dB, median {np.median(d):.1f} dB")
for r in sorted(rows, key=lambda r: r[1])[:3]:
    print(f"  lowest: {r[0]} corr {r[1]:.4f} diff {r[2]:.1f} dB")
