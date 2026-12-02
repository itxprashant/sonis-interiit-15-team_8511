"""Make-up stage: one constant gain so the integrated loudness (BS.1770, gated) is at least the ORIGINAL enrollment's,
then a look-ahead peak limiter at MAKEUP_CEILING. The gain is the smallest (bisection) whose limited result is not
quieter than the original, never below the plain loudness difference, 0 dB if already as loud. If the target is not
reachable within MAKEUP_MAX_EXTRA_GAIN_DB the best effort is returned (info["reachable"] False)."""
import numpy as np

from include import config as C
from src.inference.loudness.helpers import limit


def makeup_stage(x, x_original, sr):
    """x: after the event stage; x_original: the original enrollment (same rate) -> (y, info)."""
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    Lo, Lf = meter.integrated_loudness(x_original), meter.integrated_loudness(x)
    G0 = max(0.0, Lo - Lf)

    def after(G):
        y, g = limit((x * 10 ** (G / 20)).astype(np.float32), sr, C.MAKEUP_CEILING)
        return y, g, meter.integrated_loudness(y)

    y, g, L = after(G0)
    G, reachable = G0, True
    if L < Lo - C.MAKEUP_TOLERANCE_LU:
        lo, hi = G0, G0 + C.MAKEUP_MAX_EXTRA_GAIN_DB
        y, g, L = after(hi)
        if L < Lo - C.MAKEUP_TOLERANCE_LU:
            reachable, G = False, hi
        else:
            for _ in range(C.MAKEUP_BISECTION_STEPS):
                mid = (lo + hi) / 2
                ym, gm, Lm = after(mid)
                if Lm >= Lo - C.MAKEUP_TOLERANCE_LU:
                    hi, y, g, L = mid, ym, gm, Lm
                else:
                    lo = mid
            G = hi
    assert float(np.abs(y).max()) <= C.MAKEUP_CEILING + 1e-6, 'limiter exceeded the ceiling'
    return y, dict(gain_db=G, plain_gain_needed_db=G0, lufs_original=float(Lo), lufs_input=float(Lf),
                   lufs_final=float(L), peak_final=float(np.abs(y).max()), reachable=reachable)
