#!/usr/bin/env python3
"""Phase 2 of docs/pronunciation_roadmap.md: score every clip ONCE per ear and store every checked sound, so
the phase 3 studies (ear choice, percentage sweep, categories, controlled comparisons, explanations) are
re-analysis, not re-runs.

  python dump.py --ear xnpx|ic|vak|mms --lang Hindi|Tamil [--sets D1,D2,...]

Ears (all CTC, no language model; the same GOP recipe as the frozen system):
  xnpx  xnpx/wav2vec2-large-xlsr-ipa-phonemes @ b49467ed, IPA phonemes (Hindi; our current Hindi ear)
  mms   facebook/mms-1b-all @ 3d33597e, letters, hin / tam adapter (Tamil; our current Tamil ear)
  ic    ai4bharat/indic-conformer-600m-multilingual @ 2a77d305, BPE pieces (the declared baseline's ear)
  vak   Harveenchadha/vakyansh-wav2vec2-{hindi-him-4200 @ e2568c3f, tamil-tam-250 @ 0bd7c7d8}, letters
GOP per checked position = LL(intended) - max LL(rival with one PS-contrast edit at that position), exactly as
pronunciation.models / baselines.pron_indicconformer_gop compute it. A self-check asserts that the worst-10%
of the dumped GOPs equals each engine's own score on the first clips.

Sets (manifests in the Part 4 input format; audio paths relative to the manifest's folder):
  D1 FLEURS validation, errors in the text        D2 FLEURS validation, MMS-TTS spoken errors
  D3 PART_FOUR_DATASET (our set)                  T1 FLEURS test + our speakers, errors in the text
  T2 FLEURS test, MMS-TTS spoken errors           T4 synthetic word ID (FLEURS test, MMS-TTS)
  T5 Kathbath Tamil real-speech word ID (Tamil)   KH Kathbath Hindi real-speech word ID (Hindi, primary items)
Writes results/<ear>_<lang>_sounds.csv.gz (one row per checked sound), _rows.csv (one row per manifest row:
LL of the text, n sounds, minimal-pair margin) and _wordid.csv (T5 / KH items: margin).
"""
import argparse
import glob
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "TTSCOMP"))
from baselines.pron_indicconformer_gop import BLANK as IC_BLANK, IndicConformerCTC  # noqa: E402
from pronunciation.gop_core import SR, apply_edit, base_text, ctc_loglik, load_audio, ortho_edits, sigmoid  # noqa: E402
from pronunciation.models import FRAME_S, LetterEngine, PhonemeEngine, _Engine, aggregate, ctc_align  # noqa: E402
from pronunciation.words import pair_texts  # noqa: E402

SETS = {"D1": R / "pronunciation_data_v2/data/d1_manifest.csv", "D2": R / "pronunciation_data_v2/data/d2_manifest.csv",
        "D3": R / "pronunciation_data_v2/data/d3_manifest.csv", "T1": R / "pronunciation_baseline_unseen/data/manifest.csv",
        "T2": R / "pronunciation_audio_errors/data/manifest.csv", "T4": R / "pronunciation_data_v2/data/t4_manifest.csv"}
VAK = {"Hindi": ("Harveenchadha/vakyansh-wav2vec2-hindi-him-4200", "e2568c3f7868d8aa3aaabcf28fa100d10d54c170"),
       "Tamil": ("Harveenchadha/vakyansh-wav2vec2-tamil-tam-250", "0bd7c7d87da18a71b246ce3e543244bdba983e36")}
KB = Path.home() / ".cache/huggingface/hub/datasets--ai4bharat--Kathbath/snapshots/5b9e92849222026d9141acba4e8434fe816396bf"


class VakEngine(LetterEngine):
    """Vakyansh wav2vec2 letter model: the letter recipe of LetterEngine without an MMS adapter."""

    def __init__(self, language, device="cpu"):
        _Engine.__init__(self, device)
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        mid, rev = VAK[language]
        self.language = language
        self.proc = Wav2Vec2Processor.from_pretrained(mid, revision=rev)
        self.model = Wav2Vec2ForCTC.from_pretrained(mid, revision=rev).to(device).eval()
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.model.config.pad_token_id


# ---------------------------------------------------------------- per-sound records, one function per ear family
def word_spans(starts, ends, words_of_ids, n_words):
    """(start_s, end_s) of every word from the aligned ids and the word number of each id."""
    out = {}
    for k, w in enumerate(words_of_ids):
        if w is None:
            continue
        s, e = float(starts[k]) * FRAME_S, float(ends[k]) * FRAME_S
        a, b = out.get(w, (s, e))
        out[w] = (min(a, s), max(b, e))
    return [out.get(w, (np.nan, np.nan)) for w in range(n_words)]


def sounds_letters(eng, lp, text):
    syms = eng.symbols(text)
    ids = [eng.vocab[s] for s in syms]
    edits = [(i, j, rep, typ) for i, j, rep, typ in ortho_edits(syms, eng.language) if all(s in eng.vocab for s in rep)]
    if not ids:
        return [], None
    seqs = [ids] + [ids[:i] + [eng.vocab[s] for s in rep] + ids[j:] for i, j, rep, _ in edits]
    ll = ctc_loglik(lp, seqs, eng.blank)
    best = {}
    for e, v in zip(edits, ll[1:]):
        if e[0] not in best or v > best[e[0]][0]:
            best[e[0]] = (v, e, best.get(e[0], (0, 0, 0))[2] + 1)
        else:
            best[e[0]] = (best[e[0]][0], best[e[0]][1], best[e[0]][2] + 1)
    w_of, w = [], 0
    for s in syms:
        w_of.append(w); w += s == "|"
    words = "".join(syms).split("|")
    starts, ends = ctc_align(lp.numpy(), ids, eng.blank)
    spans = word_spans(starts, ends, [w_of[k] if syms[k] != "|" else None for k in range(len(syms))], len(words))
    wi = lambda p: w_of[min(p, len(w_of) - 1)]       # an edit can sit just after the last symbol (insertion at the end)
    recs = [dict(pos=p, word_idx=wi(p), word=words[wi(p)], type=e[3], gop=ll[0] - v, n_rivals=n,
                 start_s=spans[wi(p)][0], end_s=spans[wi(p)][1]) for p, (v, e, n) in best.items()]
    return recs, ll[0]


def sounds_chars(lp, text, language, ids_words, sep, blank):
    """xnpx and IndicConformer: rivals are made on the characters, then converted to the ear's units."""
    chars = ["|" if c == " " else c for c in base_text(text)]
    base, base_words = ids_words(text)
    if not base:
        return [], None
    rivals = {}
    for e in ortho_edits(chars, language):
        r = tuple(ids_words("".join(apply_edit(chars, e)).replace("|", " "))[0])
        if r != tuple(base):
            rivals.setdefault(e[0], {}).setdefault(r, e)
    flat = [(p, list(r), e) for p, rs in rivals.items() for r, e in rs.items()]
    ll = ctc_loglik(lp, [base] + [r for _, r, _ in flat], blank) if flat else [ctc_loglik(lp, [base], blank)[0]]
    best = {}
    for (p, _, e), v in zip(flat, ll[1:]):
        if p not in best or v > best[p][0]:
            best[p] = (v, e, best.get(p, (0, 0, 0))[2] + 1)
        else:
            best[p] = (best[p][0], best[p][1], best[p][2] + 1)
    w_of, w = [], 0
    for c in chars:
        w_of.append(w); w += c == "|"
    words = "".join(chars).split("|")
    starts, ends = ctc_align(lp.numpy(), base, blank)
    spans = word_spans(starts, ends, [None if (sep is not None and b == sep) else x for b, x in zip(base, base_words)],
                       len(words))
    wi = lambda p: w_of[min(p, len(w_of) - 1)]       # an edit can sit just after the last symbol (insertion at the end)
    recs = [dict(pos=p, word_idx=wi(p), word=words[wi(p)], type=e[3], gop=ll[0] - v, n_rivals=n,
                 start_s=spans[wi(p)][0], end_s=spans[wi(p)][1]) for p, (v, e, n) in best.items()]
    return recs, ll[0]


class Ear:
    def __init__(self, name, lang):
        self.name, self.lang = name, lang
        if name == "xnpx":
            self.e = PhonemeEngine()
        elif name == "mms":
            self.e = LetterEngine({"Hindi": "hin", "Tamil": "tam"}[lang])
        elif name == "vak":
            self.e = VakEngine(lang)
        elif name == "ic":
            self.e = IndicConformerCTC()
            self.code = {"Hindi": "hi", "Tamil": "ta"}[lang]
        if name == "ic":
            global FRAME_S                      # IndicConformer frames are 80 ms (preprocessor stride 8 x 10 ms)
            FRAME_S = 0.08

    def logp_path(self, path):
        return self.e.logp(path, self.code) if self.name == "ic" else self.e.logp(path)

    def logp_wave(self, w):
        if self.name == "ic":
            return self.e.logp_wave(w, self.code)
        x = self.e.proc((w - w.mean()) / (w.std() + 1e-7), sampling_rate=SR, return_tensors="pt").input_values
        with torch.inference_mode():
            return torch.log_softmax(self.e.model(x).logits.float(), -1)[0].cpu()

    def ic_ids_words(self, text):
        ids, words = [], []
        for w_i, w in enumerate(base_text(text).split()):
            piece_ids = self.e.sp[self.code].encode(("" if w_i == 0 else " ") + w, out_type=int) if False else None
            ids_w = self.e.sp[self.code].encode(w, out_type=int)
            ids += ids_w; words += [w_i] * len(ids_w)
        return ids, words

    def sounds(self, lp, text):
        if self.name in ("mms", "vak"):
            return sounds_letters(self.e, lp, text)
        if self.name == "xnpx":
            return sounds_chars(lp, text, "Hindi", self.e.ids_words, self.e.sep, self.e.blank)
        # IndicConformer: pieces of the whole sentence (as the baseline scores it); word spans from per-word encoding
        full = lambda t: (self.e.ids(t, self.code), self.ic_ids_words(t)[1])
        return sounds_chars(lp, text, self.lang, lambda t: (self.e.ids(t, self.code),
                                                             self._align_words(t)), None, IC_BLANK)

    def _align_words(self, text):
        """Word number of every piece of the sentence encoding ('▁' starts a new word)."""
        pieces = self.e.sp[self.code].encode(base_text(text), out_type=str)
        out, w = [], -1
        for p in pieces:
            if p.startswith("▁") or w < 0:
                w += 1
            out.append(w)
        return out

    def margin(self, lp, text_t, text_c):
        if self.name == "ic":
            return self.e.decide(lp, text_t, text_c, self.lang)
        m = self.e.decide(lp, text_t, text_c)
        return 0.0 if m is None else m

    def own_score(self, path, text):
        if self.name == "ic":
            return self.e.score(path, text, self.lang, how="worst10")[0]
        return self.e.score(path, text, how="worst10")[0]


def kathbath_wave(lang, shard, row, cache={}):
    if lang not in cache:
        import pyarrow.parquet as pq
        fs = sorted(glob.glob(str(KB / lang.lower() / "valid-*.parquet")))
        cache[lang] = [pq.read_table(f, columns=["audio_filepath"]) for f in fs]
    b = cache[lang][int(shard)].column("audio_filepath")[int(row)].as_py()["bytes"]
    w, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ear", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--sets", default="D1,D2,D3,T1,T2,T4,T5,KH")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per set (smoke test)")
    a = ap.parse_args()
    torch.set_num_threads(3)
    ear = Ear(a.ear, a.lang)
    tag = f"{a.ear}_{a.lang}"
    sounds, rows, wid, t0, checked = [], [], [], time.time(), 0
    for s in a.sets.split(","):
        if s in SETS:
            man = pd.read_csv(SETS[s], dtype=str, keep_default_na=False)
            man = man[man.language == a.lang].sort_values("audio_path", kind="stable")
            man = man.head(a.limit) if a.limit else man
            for n, r in enumerate(man.itertuples(index=False), 1):
                path = (SETS[s].parent / r.audio_path).resolve()
                lp = ear.logp_path(path)
                recs, llb = ear.sounds(lp, r.text)
                for x in recs:
                    sounds.append(dict(set=s, clip_id=r.clip_id, **x))
                row = dict(set=s, clip_id=r.clip_id, n_sounds=len(recs), ll_text=llb, dur_s=lp.shape[0] * FRAME_S)
                if r.target_word.strip() and r.contrast.strip():
                    tt, tc, intended, method = pair_texts(r.text, r.target_word, r.contrast)
                    row.update(word_method=method, intended=intended,
                               margin=ear.margin(lp, tt, tc) if tt is not None else 0.0)
                rows.append(row)
                if checked < 5 and recs:                          # self-check against the engine's own score
                    own = ear.own_score(path, r.text)
                    mine = aggregate([sigmoid(x["gop"]) for x in recs], "worst10")
                    assert abs(own - mine) < 1e-6, (r.clip_id, own, mine)
                    checked += 1
                if n % 100 == 0 or n == len(man):
                    print(f"{tag} {s}: {n}/{len(man)} rows  {time.time() - t0:.0f}s", flush=True)
        elif (s, a.lang) in (("T5", "Tamil"), ("KH", "Hindi")):
            if s == "T5":
                clips = pd.read_csv(R / "pronunciation_data_v2/data/t5_clips.csv").set_index("clip")
                items = pd.read_csv(R / "pronunciation_data_v2/data/t5_items.csv")
            else:
                W = R / "pronunciation_wordid_kathbath/data"
                clips = pd.read_csv(W / "clips.csv").set_index("clip")
                items = pd.read_csv(W / "items.csv")
                items = items[items.primary]
            groups = list(items.groupby("clip", sort=False))[:a.limit or None]
            for n, (clip, g) in enumerate(groups, 1):
                c = clips.loc[clip]
                lp = ear.logp_wave(kathbath_wave(a.lang, c.shard, c.row))
                words = base_text(c.text).split()
                for r in g.itertuples():
                    w = list(words); w[r.pos] = r.partner
                    wid.append(dict(set=s, item=r.Index, margin=ear.margin(lp, " ".join(words), " ".join(w))))
                if n % 200 == 0 or n == len(groups):
                    print(f"{tag} {s}: {n}/{len(groups)} clips  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(sounds).to_csv(f"results/{tag}_sounds.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(f"results/{tag}_rows.csv", index=False)
    if wid:
        pd.DataFrame(wid).to_csv(f"results/{tag}_wordid.csv", index=False)
    print(f"{tag}: wrote {len(sounds)} sounds, {len(rows)} rows, {len(wid)} word-ID items; self-check on {checked} clips OK",
          flush=True)


if __name__ == "__main__":
    main()
