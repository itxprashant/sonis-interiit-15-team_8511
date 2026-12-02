"""Fast evaluation benchmark for naturalness micro-experiments.

Reports 5 metrics per language (Hindi 'hi' and Tamil 'ta'):
  1. clean_agree_tts: Leave-one-TTS-system-out (FS2, VITS, ST2) Spearman on 300 clean TTS clips
  2. clean_pair_tts:  Pairwise accuracy on same-sentence clean TTS-vs-TTS pairs (both listener halves agree)
  3. noisy_agree_tts: Leave-one-TTS-system-out Spearman on 120 noisy TTS test clips (20-28 dB SNR)
  4. mango_ref_above_tts: Share of same-sentence pairs where MANGO REF > TTS (FS2, VITS, ST2)
  5. own_human_above_tts: Share of 36 Tamil texts where phone-recorded human > (mms, indic_parler, sarvam)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from naturalness.common import spearman
from naturalness.robust import noisy_subset, own_items, sub_meta
from naturalness.strategies import TTS, evaluate, load, strict_pairs

CACHE = Path("data/cache")


class FastBench:
    def __init__(self):
        self.data, self.meta = load()
        self.noisy_idx = noisy_subset(self.meta)
        self.sub = sub_meta(self.meta, self.noisy_idx)
        self.pairs_clean = strict_pairs(self.meta)
        self.pairs_noisy = strict_pairs(self.sub)

        self.own = own_items()
        self.own_keys = [f"own/{r['clip_id']}" for r in self.own]
        self.by_own = {(r["text_id"], r["system"]): i for i, r in enumerate(self.own)}
        self.ta_texts = sorted({r["text_id"] for r in self.own if r["system"] == "human"})

    def evaluate_method(self, name: str, clean_pred: np.ndarray, noisy_pred: np.ndarray, own_pred: np.ndarray) -> list[dict]:
        """
        clean_pred: (1000,)
        noisy_pred: (400,) or full (1000,) indexed by noisy_idx
        own_pred: (250,) matching self.own
        """
        if len(noisy_pred) == len(self.meta["mos"]):
            noisy_eval = noisy_pred[self.noisy_idx]
        else:
            noisy_eval = noisy_pred

        rows = []
        for lang in ("hi", "ta"):
            ec = evaluate(clean_pred, self.meta, self.pairs_clean, lang)
            en = evaluate(noisy_eval, self.sub, self.pairs_noisy, lang)

            # own_human_above_tts for Tamil
            if lang == "ta":
                human_wins = []
                for t in self.ta_texts:
                    for tts in ("mms", "indic_parler", "sarvam_bulbul_v3"):
                        if (t, "human") in self.by_own and (t, tts) in self.by_own:
                            human_wins.append(own_pred[self.by_own[(t, "human")]] > own_pred[self.by_own[(t, tts)]])
                own_human_above = float(np.mean(human_wins))
            else:
                own_human_above = float("nan")

            rows.append({
                "method": name,
                "language": lang,
                "clean_agree_tts": round(float(ec["agree_tts"]), 4),
                "clean_pair_tts": round(float(ec["pair_tts"]), 4),
                "noisy_agree_tts": round(float(en["agree_tts"]), 4),
                "mango_ref_above_tts": round(float(ec["ref_vs_tts"]), 4),
                "own_human_above_tts": round(own_human_above, 4),
            })
        return rows


def get_baseline_predictions():
    bench = FastBench()
    ut_clean = bench.data["utmos"]
    un = np.load(CACHE / "utmos_noisy.npz")
    ids = [r["clip_id"] for r in bench.meta["table"]]
    ut_noisy = np.array([float(un[f"noisy/{ids[i]}"]) for i in bench.noisy_idx])
    ut_own_dict = {k: float(v) for k, v in np.load(CACHE / "utmos_ownset.npz").items() if k.startswith("own/")}
    ut_own = np.array([ut_own_dict[k] for k in bench.own_keys])
    return bench, ut_clean, ut_noisy, ut_own


if __name__ == "__main__":
    bench, ut_clean, ut_noisy, ut_own = get_baseline_predictions()
    res = bench.evaluate_method("utmos (baseline)", ut_clean, ut_noisy, ut_own)
    for r in res:
        print(r)

