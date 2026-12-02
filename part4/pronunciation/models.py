"""The acoustic engines of the frozen pronunciation scorer. All share one recipe:

  GOP_i  = log P(intended text | audio) - max log P(text with one PS-contrast swap at i | audio)
  score  = sigmoid(GOP) of the single worst checked sound ("worst1", frozen 2026-11-28, phase 3b);
           ablations: "worst10" (mean of the lowest 10%, at least 3: the earlier system), "mean"
  word   = whichever of (text with target_word, text with contrast) fits the audio better

  IndicConformerEngine  Hindi (frozen). ai4bharat/indic-conformer-600m-multilingual, BPE pieces, the
                 same model, tokenizers and GOP as the declared baseline baselines/pron_indicconformer_gop.py
                 (only the aggregation differs). Rivals with the same pieces as the intended text are dropped.
  LetterEngine   Tamil (frozen; and the Hindi letters ablation). facebook/mms-1b-all with the hin / tam
                 adapter, letters as CTC symbols. Same as ../pronunciation_scorer/pron_scorer.py.
  PhonemeEngine  Hindi ablation (the earlier system). xnpx/wav2vec2-large-xlsr-ipa-phonemes;
                 Devanagari -> IPA with g2p_hi. Same as ../pronunciation_phoneme_hindi/score_phon.py.

No engine uses a language model; the CTC posteriors are read directly.
"""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

from .g2p_hi import word_g2p
from .gop_core import SR, apply_edit, base_text, ctc_loglik, gop_scores, load_audio, ortho_edits, sigmoid, validate_speech_audio

MMS_ID, MMS_REV = "facebook/mms-1b-all", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
XNPX_ID, XNPX_REV = "xnpx/wav2vec2-large-xlsr-ipa-phonemes", "b49467edc29244a0deb63afeca52f137f88ecc90"
IC_ID, IC_REV = "ai4bharat/indic-conformer-600m-multilingual", "2a77d305038dfc502fd9464e7d028b90381976cb"
IC_TOK_COMMIT = "1d4c3cf3842760e6a03c7f8bac5de30a2740a956"
IC_TOK_URL = ("https://raw.githubusercontent.com/AI4Bharat/IndicVoices/" + IC_TOK_COMMIT +
              "/artifacts/tokenizers/{lang}_256/tokenizer_spe_bpe_v256/tokenizer.model")
IC_TOK_SHA = {"hi": "e6b66ffd63ffdf4700680297aea6d477f33f59e78354c4b7c72d3337396c8efd",
              "ta": "aa3d0faad52f823fbde45f10be5104dd96cf42670d27bbadefb9d64638c6dddf"}
IC_CODE, IC_BLANK, IC_FRAME_S = {"Hindi": "hi", "Tamil": "ta"}, 256, 0.08   # 80 ms frames (stride 8 x 10 ms)
TAIL_FRACTION, TAIL_MIN = 0.10, 3
EXPLAIN_GOP, EXPLAIN_TOP, EDGE = -2.0, 3, 2
FRAME_S = 0.02                              # wav2vec2 frame stride: 320 samples at 16 kHz
AGGREGATES = ("worst1", "worst10", "mean")


def aggregate(conf, how):
    """Clip score from per-sound confidences sigmoid(GOP)."""
    if not len(conf):
        return None
    conf = np.sort(np.asarray(conf, dtype=np.float64))
    if how == "worst1":                     # frozen: the single worst checked sound
        return float(conf[0])
    if how == "mean":                       # ablation: plain mean over every checked sound
        return float(conf.mean())
    if how == "worst10":                    # ablation (earlier system): mean of the lowest 10%, at least 3
        return float(conf[:max(TAIL_MIN, int(np.ceil(TAIL_FRACTION * len(conf))))].mean())
    raise ValueError(f"unknown aggregate {how!r}")


def ctc_align(lp, ids, blank):
    """Viterbi CTC alignment -> (start, end) frame per symbol."""
    T, L = lp.shape[0], len(ids)
    ext = np.array([blank] + [x for i in ids for x in (i, blank)])
    S = len(ext)
    emit = lp[:, ext]
    skip = np.zeros(S, bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    delta = np.full(S, -np.inf)
    delta[0], delta[1] = emit[0, 0], emit[0, 1]
    back = np.zeros((T, S), np.int32)
    for t in range(1, T):
        cand = np.stack([delta, np.r_[-np.inf, delta[:-1]],
                         np.where(skip, np.r_[-np.inf, -np.inf, delta[:-2]], -np.inf)])
        arg = cand.argmax(0)
        back[t] = np.arange(S) - arg
        delta = cand.max(0) + emit[t]
    s = S - 1 if delta[S - 1] >= delta[S - 2] else S - 2
    starts, last = np.full(L, -1), np.full(L, -1)
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            starts[s // 2] = t
            if last[s // 2] < 0:
                last[s // 2] = t
        s = back[t, s]
    ends = np.r_[starts[1:], last[-1] + 1]
    return starts, ends


def describe(syms, i, j, rep):
    """Readable form of one contrast edit: (intended letters, rival letters, first, last symbol
    index of the span). Insertions and deletions are shown with the neighbouring letter."""
    n = len(syms)
    rep = "".join(rep)
    if j > i and rep:                                # substitution: फ -> प
        return "".join(syms[i:j]), rep, i, j - 1
    if j > i:                                        # deletion
        if j < n and syms[i] == syms[j]:             # त्त -> त (double consonant made single)
            return "".join(syms[i:j + 1]), syms[j], i, j
        k = max(i - 1, 0)                            # का -> क (long vowel made short)
        return syms[k] + "".join(syms[i:j]), syms[k], k, j - 1
    if rep and i < n and rep[0] == syms[i]:          # insertion before a consonant: त -> त्त
        return syms[i], rep + syms[i], i, i
    k = max(i - 1, 0)                                # insertion after a letter: क -> का, पा -> पां
    return syms[k], syms[k] + rep, k, k


def _word_index(syms):
    """Word number of every symbol ('|' belongs to the word before it)."""
    w_of, w = [], 0
    for s in syms:
        w_of.append(w)
        w += s == "|"
    return w_of


class _Engine:
    """Shared: one forward pass per clip, cached while rows of the same audio follow each other."""

    def __init__(self, device):
        import torch
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        self.torch, self.device, self._cache = torch, device, {}

    def logp(self, path):
        key = str(path)
        if key not in self._cache:
            self._cache = {}
            x = self.proc(load_audio(path), sampling_rate=SR, return_tensors="pt").input_values
            if x.shape[-1] < SR // 10:
                raise ValueError("audio shorter than 0.1 s")
            with self.torch.inference_mode():
                logits = self.model(x.to(self.device)).logits.float()
            self._cache[key] = self.torch.log_softmax(logits, -1)[0].cpu()
        return self._cache[key]

    def decide(self, lp, text_t, text_c):
        """CTC log-likelihood margin of the text with the target word over the text with the contrast.
        None when the two texts give the same symbol sequence (the model cannot tell them apart)."""
        a, b = self.ids(text_t), self.ids(text_c)
        if a == b:
            return None
        la, lb = ctc_loglik(lp, [a, b], self.blank)
        return float(la - lb)


class PhonemeEngine(_Engine):
    language = "Hindi"

    def __init__(self, device="cpu"):
        super().__init__(device)
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.proc = Wav2Vec2Processor.from_pretrained(XNPX_ID, revision=XNPX_REV)
        self.model = Wav2Vec2ForCTC.from_pretrained(XNPX_ID, revision=XNPX_REV).to(device).eval()
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.vocab["<pad>"]
        self.sep = self.vocab["<unk>"]           # the model emits <unk> between words (REPORT T0)

    def ids_words(self, text):
        """Phoneme ids of a text and the word number of every id."""
        ids, words = [], []
        for w_i, w in enumerate(base_text(text).split()):
            if w_i:
                ids.append(self.sep); words.append(w_i - 1)
            for p in word_g2p(w):
                if p in self.vocab:
                    ids.append(self.vocab[p]); words.append(w_i)
        return ids, words

    def ids(self, text):
        return self.ids_words(text)[0]

    def score(self, path, text, how="worst1", explain=False):
        lp = self.logp(path)
        chars = ["|" if c == " " else c for c in base_text(text)]
        base, base_words = self.ids_words(text)
        rivals = {}                                  # position -> {rival ids: edit}
        for e in ortho_edits(chars, "Hindi"):
            r = tuple(self.ids("".join(apply_edit(chars, e)).replace("|", " ")))
            if r != tuple(base):
                rivals.setdefault(e[0], {}).setdefault(r, e)
        flat = [(p, list(r), e) for p, rs in rivals.items() for r, e in rs.items()]
        ll = ctc_loglik(lp, [base] + [r for _, r, _ in flat], self.blank) if flat else [0.0]
        best = {}                                    # position -> (strongest rival LL, its edit)
        for (p, _, e), v in zip(flat, ll[1:]):
            if p not in best or v > best[p][0]:
                best[p] = (v, e)
        gop = {p: ll[0] - v for p, (v, _) in best.items()}
        score = aggregate([sigmoid(g) for g in gop.values()], how)
        expl = []
        if explain:
            flagged = sorted((g, p) for p, g in gop.items()
                             if g < EXPLAIN_GOP and EDGE <= p < len(chars) - EDGE)[:EXPLAIN_TOP]
            if flagged and base:
                starts, ends = ctc_align(lp.numpy(), base, self.blank)
                words, w_of = "".join(chars).split("|"), _word_index(chars)
                for rank, (g, p) in enumerate(flagged, 1):
                    i, j, rep, typ = best[p][1]
                    intended, rival, a, _ = describe(chars, i, j, rep)
                    w = w_of[a]
                    span = [k for k, x in enumerate(base_words) if x == w and base[k] != self.sep]
                    expl.append({"rank": rank, "word": words[w], "intended": intended, "closer_to": rival,
                                 "contrast": typ, "gop": round(float(g), 2),
                                 "start_s": round(float(starts[span[0]]) * FRAME_S, 2) if span else "",
                                 "end_s": round(float(ends[span[-1]]) * FRAME_S, 2) if span else ""})
        return score, len(gop), expl


class LetterEngine(_Engine):
    def __init__(self, adapter, device="cpu"):
        super().__init__(device)
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        self.language = {"hin": "Hindi", "tam": "Tamil"}[adapter]
        self.proc = AutoProcessor.from_pretrained(MMS_ID, revision=MMS_REV)
        self.model = Wav2Vec2ForCTC.from_pretrained(MMS_ID, revision=MMS_REV)
        self.proc.tokenizer.set_target_lang(adapter)
        self.model.load_adapter(adapter, revision=MMS_REV)
        self.model.to(device).eval()
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.vocab["<pad>"]

    def symbols(self, text):
        syms = ["|" if ch == " " else ch for ch in base_text(text) if ch != "़"]
        return [s for s in syms if s in self.vocab]

    def ids(self, text):
        return [self.vocab[s] for s in self.symbols(text)]

    def score(self, path, text, how="worst1", explain=False):
        lp = self.logp(path)
        syms = self.symbols(text)
        ids = [self.vocab[s] for s in syms]
        edits = [(i, j, rep, typ) for i, j, rep, typ in ortho_edits(syms, self.language)
                 if all(s in self.vocab for s in rep)]
        _, _, per_edit = gop_scores(lp, ids, [(i, j, [self.vocab[s] for s in rep], typ)
                                              for i, j, rep, typ in edits], self.blank)
        best = {}                                    # position -> (GOP against its strongest rival, edit)
        for e, g in zip(edits, per_edit):
            if g < best.get(e[0], (np.inf,))[0]:
                best[e[0]] = (g, e)
        score = aggregate([sigmoid(g) for g, _ in best.values()], how)
        expl = []
        if explain:
            flagged = sorted((g, p, e) for p, (g, e) in best.items()
                             if g < EXPLAIN_GOP and EDGE <= p < len(syms) - EDGE)[:EXPLAIN_TOP]
            if flagged:
                starts, ends = ctc_align(lp.numpy(), ids, self.blank)
                words, w_of = "".join(syms).split("|"), _word_index(syms)
                for rank, (g, p, (i, j, rep, typ)) in enumerate(flagged, 1):
                    intended, rival, a, b = describe(syms, i, j, rep)
                    expl.append({"rank": rank, "word": words[w_of[a]], "intended": intended,
                                 "closer_to": rival, "contrast": typ, "gop": round(float(g), 2),
                                 "start_s": round(float(starts[a]) * FRAME_S, 2),
                                 "end_s": round(float(ends[b]) * FRAME_S, 2)})
        return score, len(best), expl


def ic_tokenizer_path(lang):
    """The pinned IndicConformer SentencePiece model, downloaded once and checked against its SHA-256."""
    cache = Path(__file__).resolve().parent / ".cache" / "tok"
    p = cache / f"{lang}.model"
    if not p.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(IC_TOK_URL.format(lang=lang), p)
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != IC_TOK_SHA[lang]:
        raise RuntimeError(f"tokenizer {p} has SHA-256 {got}, expected {IC_TOK_SHA[lang]}")
    return p


class IndicConformerEngine:
    """IndicConformer CTC with the declared baseline's exact front end (its own ONNX parts, raw 16 kHz audio into
    its own preprocessor, its own tokenizers). GOP positions are characters of the text; rivals are made on the
    characters and re-encoded into pieces, as in baselines/pron_indicconformer_gop.py."""

    def __init__(self, language, device="cpu"):
        import onnxruntime as ort
        import sentencepiece as spm
        import torch
        from huggingface_hub import snapshot_download
        torch.manual_seed(0)
        self.torch, self.language, self.code, self._cache = torch, language, IC_CODE[language], {}
        self.blank = IC_BLANK
        try:
            cached = snapshot_download(IC_ID, revision=IC_REV, local_files_only=True)
        except Exception:
            cached = snapshot_download(IC_ID, revision=IC_REV)
        assets = Path(cached) / "assets"
        self.pre = torch.jit.load(str(assets / "preprocessor.ts"), map_location="cpu")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(str(assets / "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(assets / "ctc_decoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.mask = json.loads((assets / "language_masks.json").read_text())[self.code]
        vocab = json.loads((assets / "vocab.json").read_text())[self.code][:IC_BLANK]
        self.sp = spm.SentencePieceProcessor(model_file=str(ic_tokenizer_path(self.code)))
        if [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())] != vocab:
            raise RuntimeError(f"tokenizer pieces differ from the model vocabulary ({self.code})")

    def logp(self, path):
        key = str(path)
        if key not in self._cache:
            import soundfile as sf
            from scipy.signal import resample_poly
            self._cache = {}
            w, sr = sf.read(str(path), dtype="float32", always_2d=True)
            w = w.mean(1)
            if sr != SR:
                g = np.gcd(sr, SR)
                w = resample_poly(w, SR // g, sr // g).astype(np.float32)
            validate_speech_audio(w)
            wav = self.torch.tensor(np.asarray(w, dtype=np.float32))[None]
            with self.torch.inference_mode():
                a, n = self.pre(input_signal=wav, length=self.torch.tensor([wav.shape[-1]]))
            out, _ = self.enc.run(["outputs", "encoded_lengths"], {"audio_signal": a.numpy(), "length": n.numpy()})
            lp = self.ctc.run(["logprobs"], {"encoder_output": out})[0]
            self._cache[key] = self.torch.from_numpy(lp[:, :, self.mask]).log_softmax(-1)[0].float()
        return self._cache[key]

    def ids(self, text):
        return self.sp.encode(base_text(text), out_type=int)

    def decide(self, lp, text_t, text_c):
        a, b = self.ids(text_t), self.ids(text_c)
        if a == b:
            return None
        la, lb = ctc_loglik(lp, [a, b], self.blank)
        return float(la - lb)

    def score(self, path, text, how="worst1", explain=False):
        lp = self.logp(path)
        chars = list(base_text(text))
        base = self.ids(text)
        rivals = {}                                   # position -> {rival pieces: edit}
        for e in ortho_edits(chars, self.language):
            r = tuple(self.ids("".join(apply_edit(chars, e))))
            if r != tuple(base):
                rivals.setdefault(e[0], {}).setdefault(r, e)
        flat = [(p, list(r), e) for p, rs in rivals.items() for r, e in rs.items()]
        if not base or not flat:
            return None, 0, []
        ll = ctc_loglik(lp, [base] + [r for _, r, _ in flat], self.blank)
        best = {}                                     # position -> (strongest rival LL, its edit)
        for (p, _, e), v in zip(flat, ll[1:]):
            if p not in best or v > best[p][0]:
                best[p] = (v, e)
        gop = {p: ll[0] - v for p, (v, _) in best.items()}
        score = aggregate([sigmoid(g) for g in gop.values()], how)
        expl = []
        if explain:
            flagged = sorted((g, p) for p, g in gop.items()
                             if g < EXPLAIN_GOP and EDGE <= p < len(chars) - EDGE)[:EXPLAIN_TOP]
            if flagged:
                syms = ["|" if c == " " else c for c in chars]
                words, w_of = "".join(syms).split("|"), _word_index(syms)
                starts, ends = ctc_align(lp.numpy(), base, self.blank)
                piece_word, w = [], -1                # word number of every piece ('▁' starts a word)
                for piece in self.sp.encode(base_text(text), out_type=str):
                    w += piece.startswith("▁") or w < 0
                    piece_word.append(w)
                for rank, (g, p) in enumerate(flagged, 1):
                    i, j, rep, typ = best[p][1]
                    intended, rival, a, _ = describe(syms, i, j, rep)
                    wi = w_of[a]
                    span = [k for k, x in enumerate(piece_word) if x == wi]
                    expl.append({"rank": rank, "word": words[wi], "intended": intended, "closer_to": rival,
                                 "contrast": typ, "gop": round(float(g), 2),
                                 "start_s": round(float(starts[span[0]]) * IC_FRAME_S, 2) if span else "",
                                 "end_s": round(float(ends[span[-1]]) * IC_FRAME_S, 2) if span else ""})
        return score, len(gop), expl
