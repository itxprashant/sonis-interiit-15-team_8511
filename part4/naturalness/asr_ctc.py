"""IndicConformer-600M (multilingual) greedy CTC transcription + text-match features, CPU only.

Model: ai4bharat/indic-conformer-600m-multilingual (MIT, gated), pinned revision fd8f3422 (2026-02-07).
We do not use the repo's trust_remote_code model class; this re-implements only its CTC path
(model_onnx.py at that revision): TorchScript mel preprocessor -> ONNX encoder -> ONNX CTC decoder
-> language mask -> log_softmax -> greedy collapse. CTC cannot invent fluent text that is not in
the audio, which is why it is preferred over Whisper for detecting skipped / extra words.

Features (intelligibility_features): character error rate against the manifest text, and its
insertion / deletion / substitution shares, word error rate, mean CTC confidence on non-blank
frames, and characters per second of the hypothesis vs the reference. The reference is normalised
(Unicode NFC, punctuation and danda removed); digits and Latin-script spans are dropped from the
reference because the ASR writes numbers and English words out in the native script.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

REPO, REV = "ai4bharat/indic-conformer-600m-multilingual", "fd8f34220a2838ef80c6d2d63df09686e149dd0d"
BLANK_ID = 256


class IndicCTC:
    def __init__(self, threads: int = 8):
        import onnxruntime as ort
        import torch
        from huggingface_hub import snapshot_download

        self.torch = torch
        root = Path(snapshot_download(REPO, revision=REV, allow_patterns=["config.json", "assets/*"],
                                      ignore_patterns=["assets/joint_*", "assets/rnnt_decoder.onnx"]))
        a = root / "assets"
        self.pre = torch.jit.load(str(a / "preprocessor.ts"), map_location="cpu").eval()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.enc = ort.InferenceSession(str(a / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(a / "ctc_decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.vocab = json.loads((a / "vocab.json").read_text(encoding="utf-8"))
        self.masks = json.loads((a / "language_masks.json").read_text(encoding="utf-8"))

    def logprobs(self, wav: np.ndarray, lang: str) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None]
        with torch.inference_mode():
            sig, length = self.pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
        out, _ = self.enc.run(["outputs", "encoded_lengths"], {"audio_signal": sig.numpy(), "length": length.numpy()})
        lp = self.ctc.run(["logprobs"], {"encoder_output": out})[0][0][:, self.masks[lang]]
        lp = lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)  # log_softmax over the language's tokens
        return lp  # (T, V_lang)

    def transcribe(self, wav: np.ndarray, lang: str):
        lp = self.logprobs(wav, lang)
        idx = lp.argmax(axis=-1)
        keep = np.r_[True, idx[1:] != idx[:-1]] & (idx != BLANK_ID)
        hyp = "".join(self.vocab[lang][i] for i in idx[keep]).replace("▁", " ").strip()
        nb = idx != BLANK_ID
        conf = float(np.exp(lp.max(axis=-1)[nb]).mean()) if nb.any() else 0.0
        return hyp, {"conf": conf, "blank_frac": float(1 - nb.mean()), "frames": int(len(idx))}


# ------------------------------------------------------------------ text matching
_LATIN_DIGIT = re.compile(r"[A-Za-z0-9]+")


def norm_text(s: str, drop_latin_digits: bool = True) -> str:
    s = unicodedata.normalize("NFC", s or "")
    if drop_latin_digits:
        s = _LATIN_DIGIT.sub(" ", s)
    s = "".join(ch if not unicodedata.category(ch).startswith(("P", "S")) else " " for ch in s)
    s = s.replace("।", " ").replace("॥", " ")  # danda, double danda
    return " ".join(s.split())


def edit_ops(ref: list, hyp: list):
    """Levenshtein alignment counts (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, Dl, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            Dl, i = Dl + 1, i - 1
        else:
            I, j = I + 1, j - 1
    return S, Dl, I


FEATURES = ("cer", "ins", "del", "sub", "wer", "conf", "rate_ratio")


def intelligibility_features(ref_text: str, hyp: str, stats: dict, dur_s: float) -> np.ndarray:
    r, h = norm_text(ref_text), norm_text(hyp, drop_latin_digits=False)
    rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
    if len(rc) < 5:
        return np.full(len(FEATURES), np.nan)
    S, Dl, I = edit_ops(rc, hc)
    n = len(rc)
    rw, hw = r.split(), h.split()
    ws, wd, wi = edit_ops(rw, hw)
    rate_ratio = (len(hc) / max(dur_s, 0.1)) / (n / max(dur_s, 0.1)) if n else np.nan  # = len(hyp)/len(ref)
    return np.array([(S + Dl + I) / n, I / n, Dl / n, S / n, (ws + wd + wi) / max(len(rw), 1),
                     stats["conf"], rate_ratio], dtype=np.float64)
