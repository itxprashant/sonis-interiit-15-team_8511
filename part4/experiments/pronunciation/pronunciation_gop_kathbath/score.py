#!/usr/bin/env python3
"""Version B (letter GOP) scorer, copied from ../pronunciation_gop/score.py and cut down to B.

Devanagari / Tamil letters scored with facebook/mms-1b-all (hin / tam adapters), no LM.
For each clip, from one forward pass (CTC log-posteriors):
  GOP_i  = log P(intended | audio) - max log P(intended with one contrast edit at i | audio)
  score  = mean_i sigmoid(GOP_i)                       (criterion = pronunciation)
New here: per contrast type, the number of single-rival edits and how many had GOP < 0
(on correctly read speech those are false alarms). The ASR-CER baseline is recomputed
from the same greedy decode.

  .venv/bin/python score.py --manifest data/manifest.csv --tag native
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from common import (CONTRAST_TYPES, base_text, bl_score, gop_scores, load_audio,
                    ortho_edits, sigmoid, SR)

MODEL = ("facebook/mms-1b-all", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd")
MMS_ADAPTER = {"Hindi": "hin", "Tamil": "tam"}


class Scorer:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        torch.manual_seed(0)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL[0], revision=MODEL[1]).eval()
        self.proc = AutoProcessor.from_pretrained(MODEL[0], revision=MODEL[1])
        self.lang, self.cache = None, {}

    def set_language(self, lang):
        if lang != self.lang:
            self.proc.tokenizer.set_target_lang(MMS_ADAPTER[lang])
            self.model.load_adapter(MMS_ADAPTER[lang], revision=MODEL[1])
            self.vocab = self.proc.tokenizer.get_vocab()
            self.cache = {}
        self.lang = lang

    def symbols(self, text):
        syms = ["|" if ch == " " else ch for ch in base_text(text) if ch != "़"]
        kept = [s for s in syms if s in self.vocab]
        return kept, len(syms) - len(kept)

    def ids(self, syms):
        return [self.vocab[s] for s in syms]

    def logp(self, path):
        import torch
        if path not in self.cache:
            x = self.proc(load_audio(path), sampling_rate=SR, return_tensors="pt").input_values
            with torch.inference_mode():
                lg = self.model(x).logits.float()
            self.cache = {path: torch.log_softmax(lg, -1)[0]}       # keep only the latest clip
        return self.cache[path]

    def score_row(self, r, audio_path):
        lp = self.logp(audio_path)
        syms, dropped = self.symbols(r.text)
        ed = [(i, j, self.ids(rep), typ) for i, j, rep, typ in ortho_edits(syms, self.lang)
              if all(s in self.vocab for s in rep)]
        ll, gop, per_edit = gop_scores(lp, self.ids(syms), ed, self.vocab["<pad>"])
        sig = [sigmoid(g) for g in gop.values()]
        worst = sorted(gop.items(), key=lambda kv: kv[1])[:3]
        out = {"clip_id": r.clip_id, "language": r.language,
               "score": sum(sig) / len(sig) if sig else float("nan"),
               "n_symbols": len(syms), "n_positions": len(gop), "dropped_symbols": dropped,
               "ll_intended": ll, "n_frames": lp.shape[0],
               "worst_positions": " ".join(f"{syms[p] if p < len(syms) else '#'}@{p}:{g:.1f}"
                                           for p, g in worst)}
        for typ in CONTRAST_TYPES:
            g = [v for e, v in zip(ed, per_edit) if e[3] == typ]
            out[f"n_{typ}"], out[f"neg_{typ}"] = len(g), sum(v < 0 for v in g)
        greedy = self.proc.decode(lp.argmax(-1))
        out["greedy"], out["bl_score"] = greedy, bl_score(greedy, r.text)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tag", required=True, help="name of this run, used in output file names")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    man = Path(a.manifest)
    df = pd.read_csv(man, dtype=str).fillna("")
    if a.limit:
        df = df.groupby("language").head(a.limit)
    df = df.sort_values(["language", "audio_path"])          # keeps the logit cache warm
    sc = Scorer()
    rows, t0 = [], time.time()
    for k, r in enumerate(df.itertuples(index=False), 1):
        sc.set_language(r.language)
        rows.append(sc.score_row(r, str(man.parent / r.audio_path)))
        if k % 50 == 0 or k == len(df):
            print(f"[{a.tag}] {k}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    det = pd.DataFrame(rows)
    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)
    det.to_csv(out_dir / f"details_{a.tag}.csv", index=False)
    det.assign(criterion="pronunciation")[["clip_id", "criterion", "score"]] \
       .to_csv(out_dir / f"scores_{a.tag}.csv", index=False)
    print(f"dropped symbols: {det.dropped_symbols.sum()} of {det.n_symbols.sum() + det.dropped_symbols.sum()}")


if __name__ == "__main__":
    main()
