#!/usr/bin/env python3
"""Pronunciation baseline declared to the judges: CTC GOP from AI4Bharat IndicConformer.

  python -m baselines.pron_indicconformer_gop --input_manifest inputs/manifest.csv --output_scores scores.csv \
      [--details details.csv]

Declared (specs-native-key/docs/baselines.md): "Pronunciation + predicted_word: CTC GOP from AI4Bharat
IndicConformer (Hindi and Tamil public checkpoints). For minimal pairs, predicted_word is target_word or
contrast by higher CTC log-likelihood, or unclear if the gap is below a frozen threshold."

Model: ai4bharat/indic-conformer-600m-multilingual @ 2a77d305 (MIT; gated, accept the terms on the Hub).
  Its own ONNX parts are run directly: preprocessor.ts -> encoder.onnx -> ctc_decoder.onnx, the language's
  257 outputs (language_masks.json), log-softmax: frame log-probabilities over 256 BPE pieces + blank (256).
  Text -> pieces with the model's own SentencePiece tokenizers (AI4Bharat/IndicVoices @ 1d4c3cf3,
  artifacts/tokenizers/<lang>_256), whose 256 pieces equal the model's vocabulary one to one.
Recipe (classic GOP, the plain version of ours):
  GOP_i  = log P(intended text | audio) - max over the PS-contrast rivals at i of log P(rival | audio)
           (the same contrast rivals as the system: gop_core.ortho_edits; a rival with the same pieces dropped)
  score  = mean of sigmoid(GOP_i) over every checked sound
  word   = target if log P(text with target) > log P(text with contrast), contrast if lower, unclear if equal
           (frozen threshold tau = 0), unclear if the word is not found. Word matching as in the system.
One row per manifest row; a clip that cannot be scored gets the median of its language (0.5 if none).
"""
import argparse
import datetime
import hashlib
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from pronunciation.models import aggregate
from pronunciation.gop_core import apply_edit, base_text, ctc_loglik, ortho_edits, sigmoid
from pronunciation.score import language_of, resolve, sha256
from pronunciation.words import pair_texts

MODEL_ID, MODEL_REV = "ai4bharat/indic-conformer-600m-multilingual", "2a77d305038dfc502fd9464e7d028b90381976cb"
TOK_COMMIT = "1d4c3cf3842760e6a03c7f8bac5de30a2740a956"
TOK_URL = ("https://raw.githubusercontent.com/AI4Bharat/IndicVoices/" + TOK_COMMIT +
           "/artifacts/tokenizers/{lang}_256/tokenizer_spe_bpe_v256/tokenizer.model")
TOK_SHA = {"hi": "e6b66ffd63ffdf4700680297aea6d477f33f59e78354c4b7c72d3337396c8efd",
           "ta": "aa3d0faad52f823fbde45f10be5104dd96cf42670d27bbadefb9d64638c6dddf"}
CODE = {"Hindi": "hi", "Tamil": "ta"}
BLANK, SR, NEUTRAL_DEFAULT = 256, 16000, 0.5
CACHE = Path(__file__).resolve().parent / ".cache" / "tok"


def tokenizer_path(lang):
    """The pinned SentencePiece model, downloaded once and checked against its SHA-256."""
    p = CACHE / f"{lang}.model"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOK_URL.format(lang=lang), p)
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != TOK_SHA[lang]:
        raise RuntimeError(f"tokenizer {p} has SHA-256 {got}, expected {TOK_SHA[lang]}")
    return p


class IndicConformerCTC:
    def __init__(self):
        import onnxruntime as ort
        import sentencepiece as spm
        import torch
        from huggingface_hub import snapshot_download
        torch.manual_seed(0)
        self.torch = torch
        assets = Path(snapshot_download(MODEL_ID, revision=MODEL_REV)) / "assets"
        self.pre = torch.jit.load(str(assets / "preprocessor.ts"), map_location="cpu")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(str(assets / "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(assets / "ctc_decoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.masks = json.loads((assets / "language_masks.json").read_text())
        vocab = json.loads((assets / "vocab.json").read_text())
        self.sp = {}
        for lang in CODE.values():
            sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path(lang)))
            if [sp.id_to_piece(i) for i in range(sp.get_piece_size())] != vocab[lang][:BLANK]:
                raise RuntimeError(f"tokenizer pieces differ from the model vocabulary ({lang})")
            self.sp[lang] = sp
        self._cache = {}

    def logp(self, path, lang):
        key = (str(path), lang)
        if key not in self._cache:
            import soundfile as sf
            from scipy.signal import resample_poly
            self._cache = {}
            w, sr = sf.read(str(path), dtype="float32", always_2d=True)
            w = w.mean(1)
            if sr != SR:
                g = np.gcd(sr, SR)
                w = resample_poly(w, SR // g, sr // g).astype(np.float32)
            self._cache[key] = self.logp_wave(w, lang)
        return self._cache[key]

    def logp_wave(self, w, lang):
        """Frame log-probabilities (T, 257) for a 16 kHz mono float32 waveform."""
        if len(w) < SR // 10:
            raise ValueError("audio shorter than 0.1 s")
        wav = self.torch.tensor(np.asarray(w, dtype=np.float32))[None]
        with self.torch.inference_mode():
            a, n = self.pre(input_signal=wav, length=self.torch.tensor([wav.shape[-1]]))
        out, _ = self.enc.run(["outputs", "encoded_lengths"], {"audio_signal": a.numpy(), "length": n.numpy()})
        lp = self.ctc.run(["logprobs"], {"encoder_output": out})[0]
        return self.torch.from_numpy(lp[:, :, self.masks[lang]]).log_softmax(-1)[0].float()

    def ids(self, text, lang):
        return self.sp[lang].encode(base_text(text), out_type=int)

    def score(self, path, text, language, how="mean"):
        """how = "mean" (the declared baseline) or "worst10" (our aggregation, for controlled comparisons)."""
        lang = CODE[language]
        lp = self.logp(path, lang)
        chars = list(base_text(text))
        base = self.ids(text, lang)
        rivals = {}
        for e in ortho_edits(chars, language):
            r = tuple(self.ids("".join(apply_edit(chars, e)), lang))
            if r != tuple(base):
                rivals.setdefault(e[0], set()).add(r)
        flat = [(p, list(r)) for p, rs in rivals.items() for r in rs]
        if not base or not flat:
            return None, 0, lp
        ll = ctc_loglik(lp, [base] + [r for _, r in flat], BLANK)
        best = {}
        for (p, _), v in zip(flat, ll[1:]):
            best[p] = max(best.get(p, -1e18), v)
        conf = [sigmoid(ll[0] - v) for v in best.values()]
        return aggregate(conf, how), len(conf), lp

    def decide(self, lp, text_t, text_c, language):
        lang = CODE[language]
        a, b = self.ids(text_t, lang), self.ids(text_c, lang)
        if a == b:
            return 0.0
        la, lb = ctc_loglik(lp, [a, b], BLANK)
        return float(la - lb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--details", default=None)
    a = ap.parse_args(argv)
    manifest = Path(a.input_manifest)
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    for col in ("target_word", "contrast", "text"):
        if col not in df.columns:
            df[col] = ""
    df = df.assign(order_=range(len(df)), lang_=df.language.map(language_of).fillna("~"))
    model, res, t0 = None, {}, time.time()
    for n, r in enumerate(df.sort_values(["lang_", "audio_path", "order_"], kind="stable").itertuples(index=False), 1):
        pair = bool(r.target_word.strip() and r.contrast.strip())
        d = {"n_sounds": 0, "margin": "", "word_method": ""}
        try:
            if r.lang_ not in CODE:
                raise ValueError(f"unsupported language {r.language!r}")
            model = model or IndicConformerCTC()
            path = resolve(r.audio_path, manifest)
            s, d["n_sounds"], lp = model.score(path, r.text, r.lang_)
            status = "ok" if s is not None else "fallback: no checkable sound"
            pw = ""
            if pair:
                tt, tc, _, method = pair_texts(r.text, r.target_word, r.contrast)
                d["word_method"] = method
                if tt is None:
                    pw = "unclear"
                else:
                    m = model.decide(lp, tt, tc, r.lang_)
                    d["margin"] = round(m, 4)
                    pw = r.target_word if m > 0 else r.contrast if m < 0 else "unclear"
        except Exception as err:
            s, pw = None, "unclear" if pair else ""
            status = f"fallback: {type(err).__name__}: {err}"[:300]
        if not pair and (r.target_word.strip() or r.contrast.strip()):
            pw = r.target_word if r.target_word.strip() else r.contrast
        res[r.order_] = (s, pw, status, r.lang_, d)
        if n % 25 == 0 or n == len(df):
            print(f"{n}/{len(df)} clips  {time.time() - t0:.0f}s", flush=True)

    by_lang = {}
    for s, _, _, lang, _ in res.values():
        if s is not None:
            by_lang.setdefault(lang, []).append(s)
    neutral = {k: float(np.median(v)) for k, v in by_lang.items()}
    out, det, fallbacks = [], [], []
    for i, r in enumerate(df.itertuples(index=False)):
        s, pw, status, lang, d = res[i]
        if s is None:
            s = neutral.get(lang, NEUTRAL_DEFAULT)
            fallbacks.append({"clip_id": r.clip_id, "reason": status, "neutral_score": round(s, 6)})
        out.append({"clip_id": r.clip_id, "criterion": "pronunciation", "score": f"{s:.6f}", "predicted_word": pw})
        det.append({"clip_id": r.clip_id, "language": lang, "score": f"{s:.6f}", "predicted_word": pw,
                    "status": status, **d})
    Path(a.output_scores).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.output_scores, index=False)
    if a.details:
        pd.DataFrame(det).to_csv(a.details, index=False)
    import onnxruntime
    import torch
    info = {"system": "Part 4 pronunciation baseline: IndicConformer CTC GOP (declared baseline)",
            "model": f"{MODEL_ID}@{MODEL_REV}", "tokenizers": {k: f"IndicVoices@{TOK_COMMIT} sha256 {v}"
                                                               for k, v in TOK_SHA.items()},
            "score": "mean of sigmoid(GOP) over PS-contrast sounds", "unclear": "margin == 0 (tau = 0) or word not found",
            "manifest": str(manifest), "manifest_sha256": sha256(manifest), "rows": len(out),
            "fallbacks": fallbacks, "neutral_by_language": neutral,
            "command": " ".join([Path(sys.executable).name, "-m", "baselines.pron_indicconformer_gop"] + list(argv or sys.argv[1:])),
            "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0], "torch": torch.__version__, "onnxruntime": onnxruntime.__version__,
            "platform": platform.platform(), "seconds": round(time.time() - t0, 1)}
    Path(a.output_scores).with_suffix(".run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"wrote {len(out)} rows -> {a.output_scores}" + (f"; {len(fallbacks)} fallbacks" if fallbacks else ""))


if __name__ == "__main__":
    main()
