"""Tamil clip scorer "P6": three Tamil CTC models, scaled and averaged GOP, per-type shift, worst-3% mean log q.

Used by score.py for Tamil when --tamil_method p6 (the default). Hindi never touches this module.
Source: pronunciation_p6/METHOD.md and p6_eval.py / p6_gop.py / p6_exp_clip.py of the P6 study. The constants
are frozen in p6_tamil_choice.json (a verbatim copy of results/p6_choice_ta.json); nothing is re-tuned here.

  models   mms_tam  facebook/mms-1b-all, `tam` adapter, letters           (also decides predicted_word)
           cdac_ta  cdactvm/w2v-bert-tamil_new, Tamil letters
           conf_ta  IndicConformer-600m CTC head, Tamil, word pieces (greedy longest match, as P6 cached them)
  GOP      per edit e: log P(intended symbols) - log P(symbols of the text with e), per model; an edit a model's
           symbols cannot tell from the intended text is skipped for that model
  combine  every model's GOP is divided by its typical scale and multiplied by the mean scale, then averaged
           over the models that see the edit
  position GOP_pos = min over the edits at that position of (GOP + shift[type]); q = sigmoid(GOP_pos / T)
  clip     mean of log q over the k worst positions, k = max(1, ceil(0.03 N))

score() returns exp(mean log q), a monotone map of P6's score into (0, 1] so that it fits the Part 4 range [0, 1]
(AUC and every ranking are unchanged). Rivals are P6's own (see README, "Tamil rivals"): edits are made on the
characters including word separators and then encoded per model, instead of dropping out-of-vocabulary letters first.

Models are loaded one at a time and freed before the next one (laptop RAM): prepare(paths) caches the CTC
log-posteriors of every Tamil clip per model, then score() only does CTC arithmetic.
"""
import gc
import json
import math
import os
from pathlib import Path

import numpy as np

from .gop_core import SR, apply_edit, base_text, ctc_loglik, load_audio, ortho_edits, validate_speech_audio

HERE = Path(__file__).resolve().parent
CHOICE = json.loads((HERE / "p6_tamil_choice.json").read_text(encoding="utf-8"))
MODELS = CHOICE["models"]                                       # mms_tam, cdac_ta, conf_ta
SCALES, CFG = CHOICE["scales"], CHOICE["cfg"]
CDAC_ID, CDAC_REV = "cdactvm/w2v-bert-tamil_new", "e21e77a7dd38161a2bb90be07dcaeabb1767bb28"
IC_ID = "ai4bharat/indic-conformer-600m-multilingual"
IC_REVS = ("fd8f34220a2838ef80c6d2d63df09686e149dd0d",         # revision of the P6 study (cache and scales)
           "2a77d305038dfc502fd9464e7d028b90381976cb")         # revision pinned by freeze.txt; same CTC files
IC_ENV = "PRON_IC_SNAPSHOT"                                    # optional: folder of a local IndicConformer snapshot
IC_BLANK, IC_FRAME_S, FRAME_S = 256, 0.08, 0.02
EXPLAIN_GOP, EXPLAIN_TOP, EDGE = -2.0, 3, 2


class ModelUnavailable(RuntimeError):
    """A model of the Tamil P6 scorer cannot be loaded (message says what to do)."""


# ------------------------------------------------------------------ scoring arithmetic (no model)
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def chars_of(text):
    return ["|" if c == " " else c for c in base_text(text)]


class Letters:
    """Script characters ('|' = word gap) -> letter ids of a letter model; characters it cannot write are dropped."""

    def __init__(self, vocab, blank):
        self.vocab, self.blank = vocab, blank

    def __call__(self, chars):
        return tuple(self.vocab[c] for c in chars if c != "़" and c in self.vocab)


class Pieces:
    """IndicConformer pieces: per word greedy longest match of '▁' + word against the piece list."""

    def __init__(self, vocab_list, blank=IC_BLANK):
        self.blank = blank
        self.pieces = {t: i for i, t in enumerate(vocab_list) if i != blank and t not in ("<unk>", "<blank>")}
        self.maxlen = max(len(t) for t in self.pieces)

    def __call__(self, chars):
        ids = []
        for w in base_text("".join(chars).replace("|", " ")).split():
            s, i = "▁" + w, 0
            while i < len(s):
                for n in range(min(self.maxlen, len(s) - i), 0, -1):
                    if s[i:i + n] in self.pieces:
                        ids.append(self.pieces[s[i:i + n]])
                        i += n
                        break
                else:
                    i += 1
        return tuple(ids)


def edit_table(lp, text, conv):
    """One model: (number of symbols, [(anchor, key, type, GOP)]) for every contrast edit its symbols can see.
    lp: (T, V) torch tensor of log-probabilities."""
    chars = chars_of(text)
    base = conv(chars)
    recs, seqs = [], []
    for e in ortho_edits(chars, "Tamil"):
        r = conv(apply_edit(chars, e))
        if r != base:
            recs.append((e[0], f"{e[0]}:{e[1]}:{''.join(e[2])}:{e[3]}", e[3]))
            seqs.append(list(r))
    ll = ctc_loglik(lp, [list(base)] + seqs, conv.blank)
    return len(base), [(a, k, t, ll[0] - v) for (a, k, t), v in zip(recs, ll[1:])]


def combine(tables, models=None, scales=None):
    """Ensemble GOP per edit {(anchor, key, type): gop}: each model's GOP times (unit / its scale), averaged over
    the models that see the edit. tables: {model: [(anchor, key, type, gop)]}."""
    models, scales = models or MODELS, scales or SCALES
    unit = float(np.mean([scales[m] for m in models]))
    acc = {}
    for m in models:
        for a, k, t, g in tables.get(m, ()):
            s = acc.setdefault((a, k, t), [0.0, 0])
            s[0] += g * (unit / scales[m])
            s[1] += 1
    return {key: s[0] / s[1] for key, s in acc.items()}


def positions(edits, shift=None):
    """{anchor: (GOP, type, key)}: the most dangerous rival at each position, after the per-type shift."""
    shift = CFG["shift"] if shift is None else shift
    best = {}
    for (a, k, t), g in edits.items():
        g = g + shift.get(t, 0.0)
        if a not in best or g < best[a][0]:
            best[a] = (g, t, k)
    return best


def clip_log_q(gops, T=None, frac=None, kmin=None):
    """Mean log q of the k worst positions; None if there is no position."""
    T = CFG["T"] if T is None else T
    frac = CFG["frac"] if frac is None else frac
    kmin = CFG["kmin"] if kmin is None else kmin
    if not len(gops):
        return None
    q = np.sort(sigmoid(np.asarray(gops, dtype=np.float64) / T), kind="stable")
    k = int(max(kmin, np.ceil(frac * len(q))))
    return float(np.log(np.clip(q[:k], 1e-12, None)).mean())


# ------------------------------------------------------------------ models (loaded one at a time)
def _wav16(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    validate_speech_audio(x)
    return x.astype(np.float32)


class _Mms:
    name = "mms_tam"

    def __init__(self, device):
        from .models import LetterEngine
        self.eng = LetterEngine("tam", device)
        self.conv = Letters(self.eng.vocab, self.eng.blank)

    def logp(self, path):
        return self.eng.logp(path)


class _Cdac:
    name = "cdac_ta"

    def __init__(self, device):
        import torch
        from transformers import AutoProcessor, Wav2Vec2BertForCTC
        torch.manual_seed(0)
        self.torch, self.device = torch, device
        try:
            self.proc = AutoProcessor.from_pretrained(CDAC_ID, revision=CDAC_REV)
            self.model = Wav2Vec2BertForCTC.from_pretrained(CDAC_ID, revision=CDAC_REV).to(device).eval()
        except Exception as err:
            raise ModelUnavailable(f"cannot load {CDAC_ID}@{CDAC_REV[:8]} (public model; needs the Hugging Face cache "
                                   f"or a network connection once): {type(err).__name__}: {err}") from err
        n_out = self.model.config.vocab_size
        vocab = {s: i for s, i in self.proc.tokenizer.get_vocab().items() if i < n_out}
        self.conv = Letters(vocab, self.proc.tokenizer.pad_token_id)

    def logp(self, path):
        x = self.proc(_wav16(path), sampling_rate=SR, return_tensors="pt")["input_features"]
        with self.torch.inference_mode():
            lg = self.model(x.to(self.device)).logits[0].float()
        return self.torch.log_softmax(lg, -1).cpu()


def ic_assets_dir():
    """Folder `assets/` of a LOCAL IndicConformer snapshot (gated model: never downloaded, no token used)."""
    tried = []
    env = os.environ.get(IC_ENV)
    cands = [Path(env)] if env else []
    try:
        from huggingface_hub import snapshot_download
        for rev in IC_REVS:
            try:
                cands.append(Path(snapshot_download(IC_ID, revision=rev, local_files_only=True)))
            except Exception:
                tried.append(rev[:8])
    except ImportError:
        pass
    for c in cands:
        a = c / "assets" if (c / "assets").is_dir() else c
        if all((a / f).exists() for f in ("preprocessor.ts", "encoder.onnx", "ctc_decoder.onnx", "language_masks.json",
                                         "vocab.json")):
            return a
    raise ModelUnavailable(
        f"the Tamil P6 scorer needs a local snapshot of the gated model {IC_ID} (assets/preprocessor.ts, encoder.onnx, "
        f"ctc_decoder.onnx, language_masks.json, vocab.json). None found in the Hugging Face cache (revisions "
        f"{', '.join(r[:8] for r in IC_REVS)}). Accept the model terms on the Hub and download it once, or set "
        f"{IC_ENV} to a local snapshot folder; or run with --tamil_method optionc (MMS letters only).")


class _Conf:
    name = "conf_ta"

    def __init__(self, device):
        import onnxruntime as ort
        import torch
        a = ic_assets_dir()
        self.torch = torch
        self.pre = torch.jit.load(str(a / "preprocessor.ts"), map_location="cpu").eval()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(str(a / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(a / "ctc_decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.mask = json.loads((a / "language_masks.json").read_text(encoding="utf-8"))["ta"]
        self.conv = Pieces(json.loads((a / "vocab.json").read_text(encoding="utf-8"))["ta"])

    def logp(self, path):
        x = self.torch.from_numpy(_wav16(path))[None]
        with self.torch.inference_mode():
            sig, n = self.pre(input_signal=x, length=self.torch.tensor([x.shape[-1]]))
        out, _ = self.enc.run(["outputs", "encoded_lengths"], {"audio_signal": sig.numpy(), "length": n.numpy()})
        lp = self.ctc.run(["logprobs"], {"encoder_output": out})[0][0][:, self.mask]
        lp = lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)
        return self.torch.from_numpy(np.ascontiguousarray(lp, dtype=np.float32))


LOADERS = {"mms_tam": _Mms, "cdac_ta": _Cdac, "conf_ta": _Conf}


# ------------------------------------------------------------------ the engine used by score.py
class TamilP6Engine:
    """Same interface as the other engines (logp / score / decide); needs prepare(paths) first."""
    language = "Tamil"

    def __init__(self, device="cpu"):
        self.device = device
        ic_assets_dir()                                  # gated snapshot check FIRST: fails before MMS / cdac load
        self.post = {m: {} for m in MODELS}              # model -> audio path -> (T, V) log-probs
        self.conv = {}                                   # model -> symbol converter
        self.errors = {}                                 # audio path -> exception
        self.lang = "Tamil"

    def prepare(self, paths, log=print):
        paths = list(dict.fromkeys(str(p) for p in paths))
        for name in MODELS:
            model = LOADERS[name](self.device)           # raises ModelUnavailable
            self.conv[name] = model.conv
            for p in paths:
                if p in self.errors:
                    continue
                try:
                    self.post[name][p] = model.logp(p)
                except Exception as err:                 # that clip gets the neutral score
                    self.errors[p] = err
            log(f"pronunciation: Tamil P6 model {name} done on {len(paths)} clips")
            del model
            gc.collect()

    def _lp(self, name, path):
        key = str(path)
        if key in self.errors:
            raise self.errors[key]
        return self.post[name][key]

    def logp(self, path):                                 # the mms_tam posteriors decide predicted_word
        return self._lp("mms_tam", path)

    def decide(self, lp, text_t, text_c):
        conv = self.conv["mms_tam"]
        a, b = conv(chars_of(text_t)), conv(chars_of(text_c))
        if a == b:
            return None
        la, lb = ctc_loglik(lp, [list(a), list(b)], conv.blank)
        return float(la - lb)

    def score(self, path, text, how="worst1", explain=False):
        tables, nsym = {}, {}
        for m in MODELS:
            nsym[m], tables[m] = edit_table(self._lp(m, path), text, self.conv[m])
        pos = positions(combine(tables))
        lq = clip_log_q([g for g, _, _ in pos.values()])
        if lq is None:
            return None, 0, []
        return float(np.exp(lq)), len(pos), self.explain(path, text, pos) if explain else []

    def explain(self, path, text, pos):
        from .models import _word_index, ctc_align, describe
        chars = chars_of(text)
        flagged = sorted((g, a, t, k) for a, (g, t, k) in pos.items()
                         if g < EXPLAIN_GOP and EDGE <= a < len(chars) - EDGE)[:EXPLAIN_TOP]
        if not flagged:
            return []
        conv = self.conv["mms_tam"]
        ids = list(conv(chars))
        kept = np.cumsum([1 if (c != "़" and c in conv.vocab) else 0 for c in chars]) - 1   # char index -> id index
        starts, ends = ctc_align(self._lp("mms_tam", path).numpy(), ids, conv.blank)
        words, w_of = "".join(chars).split("|"), _word_index(chars)
        out = []
        for rank, (g, a, t, k) in enumerate(flagged, 1):
            i, j, rep = (int(k.split(":")[0]), int(k.split(":")[1]), list(k.split(":")[2]))
            intended, rival, lo, hi = describe(chars, i, j, rep)
            row = {"rank": rank, "word": words[w_of[lo]], "intended": intended, "closer_to": rival, "contrast": t,
                   "gop": round(float(g), 2), "start_s": "", "end_s": ""}
            if ids and 0 <= kept[lo] < len(ids) and 0 <= kept[hi] < len(ids):
                row["start_s"] = round(float(starts[kept[lo]]) * FRAME_S, 2)
                row["end_s"] = round(float(ends[kept[hi]]) * FRAME_S, 2)
            out.append(row)
        return out
