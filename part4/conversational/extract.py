"""Step 2: forced alignment (MMS-1B CTC, local weights) and timing features. Resumable: one output file per input file group."""
import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import time

import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.signal
import soundfile as sf
import torch
import torchaudio
from transformers import AutoTokenizer, Wav2Vec2ForCTC, WavLMModel

from common import LANGS, MODEL, SEED, SR, features, silence_mask, words_of

AUDIO_COL = {"iv": "audio_filepath", "rasa": "audio", "vaani": "audio", "kathbath": "audio_filepath"}


def decode(b, start=None, end=None):
    y, sr = sf.read(io.BytesIO(b) if isinstance(b, bytes) else b, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if start is not None and not np.isnan(start):
        y = y[int(start * sr):int(end * sr)]
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


AUG = 10_000_000                                            # uid offset of augmented copies
ENCODER = os.environ.get("CONV_WAVLM", "microsoft/wavlm-large")
WAVLM_REV = os.environ.get("CONV_WAVLM_REV", "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c")   # pinned (frozen 30 Nov)
MMS_REV = os.environ.get("CONV_MMS_REV", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd")       # pinned (frozen 30 Nov)
LAYERS = (4, 8, 12, 16)


def augment(y, uid):
    """Same random recipe for both classes: speed 0.7-1.5, sometimes an 8 kHz line, noise, gain."""
    rng = np.random.default_rng([SEED, int(uid)])
    rate = float(np.exp(rng.uniform(np.log(0.7), np.log(1.5))))
    y = librosa.effects.time_stretch(y, rate=rate)
    if rng.random() < 0.4:
        y = librosa.resample(librosa.resample(y, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR)
    if rng.random() < 0.5:
        snr = rng.uniform(12, 35)
        y = y + rng.standard_normal(len(y)) * np.sqrt(np.mean(y ** 2) / 10 ** (snr / 10))
    return np.asarray(y * 10 ** (rng.uniform(-8, 4) / 20), np.float32), rate


def trim(y):
    v = np.flatnonzero(~silence_mask(y))
    if len(v) < 2:
        return y
    return y[max(int((v[0] * 0.01 - 0.1) * SR), 0):int((v[-1] * 0.01 + 0.1) * SR)]


LOWPASS = scipy.signal.butter(8, 400, "lowpass", fs=SR, output="sos")


def lowpass(y):
    """Keeps rhythm, pitch and loudness; removes most of what identifies words."""
    return np.asarray(scipy.signal.sosfiltfilt(LOWPASS, y), np.float32)


class Encoder:
    def __init__(self, device):
        self.model = WavLMModel.from_pretrained(ENCODER, revision=WAVLM_REV).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, wavs):
        """-> [n, len(LAYERS) * 2 * 1024]: mean and s.d. over time of a few hidden layers, per clip."""
        lens = torch.tensor([len(w) for w in wavs])
        x = torch.zeros(len(wavs), int(lens.max()))
        for i, w in enumerate(wavs):
            x[i, :len(w)] = torch.from_numpy((w - w.mean()) / np.sqrt(w.var() + 1e-7))
        mask = (torch.arange(x.shape[1])[None] < lens[:, None]).long()
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            hs = self.model(x.to(self.device), attention_mask=mask.to(self.device), output_hidden_states=True).hidden_states
        out = self.model._get_feat_extract_output_lengths(lens)
        m = (torch.arange(hs[0].shape[1])[None] < out[:, None]).to(self.device)[..., None]
        n = m.sum(1)
        parts = []
        for k in LAYERS:
            h = hs[k].float()
            mu = (h * m).sum(1) / n
            parts += [mu, (((h - mu[:, None]) ** 2 * m).sum(1) / n).sqrt()]
        return torch.cat(parts, 1).cpu().numpy().astype(np.float16)


def load_group(source, path, g):
    """-> [(row dict, waveform)] for the manifest rows of one file."""
    out = []
    if source == "iv_raw":
        for r in g.to_dict("records"):
            out.append((r, decode(path, r["start"], r["end"])))
    else:
        pf = pq.ParquetFile(path)
        want = dict()
        for r in g.to_dict("records"):
            want.setdefault(int(r["row"]), []).append(r)
        base = 0
        for k in range(pf.num_row_groups):
            n = pf.metadata.row_group(k).num_rows
            idx = [i for i in want if base <= i < base + n]
            if idx:
                col = pf.read_row_group(k, columns=[AUDIO_COL[source]]).column(0)
                for i in idx:
                    v = col[i - base].as_py()
                    y = decode(v["bytes"] if isinstance(v, dict) else v)
                    out += [(r, y) for r in want[i]]
            base += n
    done = []
    for r, y in out:
        y = np.asarray(y, np.float32)
        if r["speed"] != 1.0:
            y = np.asarray(librosa.effects.time_stretch(y, rate=r["speed"]), np.float32)
        done.append((dict(r, aug=0), y))
        if r["split"] == "train" and len(y) >= SR:
            z, rate = augment(y, r["uid"])
            done.append((dict(r, aug=1, uid=r["uid"] + AUG, speed=rate), z))
    return done


class Aligner:
    def __init__(self, code, device):
        self.tok = AutoTokenizer.from_pretrained(MODEL, target_lang=code, revision=MMS_REV)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL, target_lang=code, ignore_mismatched_sizes=True, revision=MMS_REV)
        self.model.load_adapter(code, revision=MMS_REV)
        self.model = self.model.to(device).eval()
        self.vocab, self.blank, self.device = self.tok.get_vocab(), self.tok.pad_token_id, device

    @torch.inference_mode()
    def emissions(self, wavs):
        lens = torch.tensor([len(w) for w in wavs])
        x = torch.zeros(len(wavs), int(lens.max()))
        for i, w in enumerate(wavs):
            x[i, :len(w)] = torch.from_numpy((w - w.mean()) / np.sqrt(w.var() + 1e-7))
        mask = (torch.arange(x.shape[1])[None] < lens[:, None]).long()
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            logits = self.model(x.to(self.device), attention_mask=mask.to(self.device)).logits
        out = self.model._get_feat_extract_output_lengths(lens)
        lp = logits.float().log_softmax(-1).cpu()
        return [lp[i, :int(n)] for i, n in enumerate(out)]

    def align(self, lp, words, seconds, speech_end=None, tail_frames=3):
        """(start_s, end_s) per word. Characters the vocabulary lacks (Latin words, digits) align to a wildcard column."""
        step = seconds / lp.shape[0]
        if speech_end is not None:                          # the model emits a token on the very last frames whatever is there
            keep = max(min(lp.shape[0] - tail_frames, int((speech_end + 0.1) / step) + 1), 1)
            lp = lp[:keep]
        star = lp.shape[1]
        non_blank = lp.clone()
        non_blank[:, self.blank] = -1e9
        em = torch.cat([lp, non_blank.max(dim=1, keepdim=True).values], dim=1)
        ids, owner = [], []
        for k, w in enumerate(words):
            chars = [self.vocab.get(c, self.vocab.get(c.lower())) for c in w if c.isalnum() or c in self.vocab]
            chars = [star if c is None else c for c in chars if c != self.blank] or [star]
            sep = self.vocab.get("|")
            if k and sep is not None:
                ids.append(sep); owner.append(-1)
            ids += chars; owner += [k] * len(chars)
        if len(ids) * 2 >= em.shape[0]:
            return None, None
        path, score = torchaudio.functional.forced_align(em[None], torch.tensor([ids], dtype=torch.int32), blank=self.blank)
        tokens = torchaudio.functional.merge_tokens(path[0], score[0].exp(), blank=self.blank)
        if len(tokens) != len(ids):
            return None, None
        spans = [[None, None] for _ in words]
        conf = []
        for t, k in zip(tokens, owner):
            if k < 0:
                continue
            if spans[k][0] is None:
                spans[k][0] = t.start * step
            spans[k][1] = t.end * step
            conf.append(t.score)
        return spans, float(np.mean(conf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch-seconds", type=float, default=200)
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    man = pd.read_parquet(a.manifest)
    man = man[man.uid % n == i]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0, total, failed = time.time(), 0, 0
    pool = cf.ThreadPoolExecutor(8)
    for lang, ml in man.groupby("lang"):
        al = Aligner(LANGS[lang][2], device)
        enc = Encoder(device)
        groups = []
        for (source, path), g in ml.groupby(["source", "file"]):
            if source == "iv_raw":                                   # one wav per recording: bundle them
                continue
            groups.append((source, path, g))
        rg = ml[ml.source == "iv_raw"]
        bundles = [[x] for x in groups]
        files = list(rg.groupby("file"))
        bundles += [[("iv_raw", p, g) for p, g in files[k:k + 100]] for k in range(0, len(files), 100)]

        def out_path(b):
            key = hashlib.sha1("|".join(p for _, p, _ in b).encode()).hexdigest()[:16]
            return f"{a.out}/{lang}_{i}_{key}.parquet"
        todo = [b for b in bundles if not os.path.exists(out_path(b))]
        loaded = pool.map(lambda b: (b, [x for s, p, g in b for x in load_group(s, p, g)]), todo[:], chunksize=1)
        for k, (b, items) in enumerate(loaded):
            items.sort(key=lambda x: len(x[1]))
            rows, batch, full, low = [], [], [], []

            def flush():
                nonlocal failed
                if not batch:
                    return
                cut = [trim(y) for _, y in batch]
                e_full, e_low = enc(cut), enc([lowpass(y) for y in cut])
                for j, ((r, y), lp) in enumerate(zip(batch, al.emissions([y for _, y in batch]))):
                    words = words_of(r["text"])
                    voiced = np.flatnonzero(~silence_mask(y))
                    spans, conf = al.align(lp, words, len(y) / SR, speech_end=voiced[-1] * 0.01 if len(voiced) else None)
                    f = features(y, words, spans) if spans and all(s[0] is not None for s in spans) else None
                    if f is None:
                        failed += 1
                        continue
                    rows.append(dict({k: r[k] for k in ("uid", "source", "lang", "style", "speaker", "split", "task", "speed", "duration", "aug")}, align_score=conf,
                                     spans=json.dumps([[round(a, 3), round(b, 3)] for a, b in spans]), **f))
                    full.append(e_full[j]); low.append(e_low[j])
                batch.clear()
            for r, y in items:
                if len(y) < SR:
                    failed += 1
                    continue
                if batch and (len(batch) + 1) * len(y) / SR > a.batch_seconds:
                    flush()
                batch.append((r, y))
            flush()
            np.savez(out_path(b)[:-8] + ".npz", uid=np.array([r["uid"] for r in rows], np.int64), full=np.array(full), low=np.array(low))
            tmp = out_path(b) + ".tmp"
            pd.DataFrame(rows).to_parquet(tmp)
            os.replace(tmp, out_path(b))
            total += len(rows)
            if k % 10 == 0:
                print(f"{lang} {k + 1}/{len(todo)} files, {total} clips, {failed} failed, {time.time() - t0:.0f}s", flush=True)
        del al, enc
        torch.cuda.empty_cache()
    print(f"DONE shard {a.shard}: {total} clips, {failed} failed, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
