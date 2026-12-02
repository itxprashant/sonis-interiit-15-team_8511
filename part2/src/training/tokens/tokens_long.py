"""Higgs Audio V2 tokens of the LONG targets of the final system (GPU; resumable; --part k --parts N).

  python -m src.training.tokens.tokens_long [--part k --parts N] [--cleaned]
      -> final/long/tokens/target_long[_clean]/p<k>_<j>.pt
Same preprocessing as the short targets: every part decoded (or read from its processed WAV with --cleaned), mono ->
24 kHz; parts joined with 0.35 s of digital silence; peak 0.9; feature extractor; encode. Targets under 1 s skipped.
--cleaned reads final/long/manifests/omni_long_clean.parquet.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import decode, row_group_column
from src.training.tokens.tokens import set_clean_maps

SR = S.SR
GAP = S.LONG_GAP
OUT = S.system_root("final") / "long"


def join_parts(pieces):
    """Mono 24 kHz parts -> one wave with GAP s of silence between parts, peak 0.9."""
    out = []
    for w in pieces:
        if out:
            out.append(np.zeros(int(GAP * SR), dtype=np.float32))
        out.append(w.astype(np.float32))
    wav = np.concatenate(out)
    return (wav / (np.abs(wav).max() + 1e-7) * S.TARGET_PEAK).astype(np.float32)


class Stream(IterableDataset):
    def __init__(self, df):
        self.df = df

    def __iter__(self):
        import librosa
        wi = get_worker_info()
        rows = list(self.df.itertuples())
        rows = rows[wi.id::wi.num_workers] if wi else rows
        cache = {}
        from src.training.cleaning.cleanmap import by_loc, read_clean
        cm = by_loc()                          # processed WAVs when CLEAN_MAP is set (else {})
        for r in rows:
            try:
                pieces = []
                for f, rg, idx, col in json.loads(r.parts):
                    ck = (f, int(rg), int(idx), col)
                    if ck in cm:
                        wav, sr = read_clean(cm[ck])
                    else:
                        k = (f, rg, col)
                        if k not in cache:
                            if len(cache) > 4:
                                cache.clear()
                            cache[k] = row_group_column(f, rg, col)
                        wav, sr = decode(cache[k][int(idx)].as_py()["bytes"])
                    if sr != SR:
                        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
                    pieces.append(wav)
                wav = join_parts(pieces)
                yield r.clip_id, torch.from_numpy(wav[None])
            except Exception as e:
                print(f"decode error {r.clip_id}: {e}", flush=True)
                yield r.clip_id, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save-every", "--save_every", type=int, default=1000)
    ap.add_argument("--cleaned", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_everything(a.seed)
    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel
    tag = "_clean" if a.cleaned else ""
    if a.cleaned:
        set_clean_maps()
    df = pd.read_parquet(OUT / "manifests" / f"omni_long{tag}.parquet")
    df = df.sort_values(["dataset", "parts"]).iloc[a.part::a.parts]     # nearby parts share row groups
    out = OUT / "tokens" / f"target_long{tag}"
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"p{a.part}_*.pt"):
        done |= set(torch.load(f).keys())
    df = df[~df.clip_id.isin(done)]
    print(f"part {a.part}/{a.parts}: {len(done)} done, {len(df)} to encode", flush=True)
    if df.empty:
        return
    tok_dir = str(S.AUDIO_TOKENIZER)
    tok = HiggsAudioV2TokenizerModel.from_pretrained(tok_dir, device_map="cuda").eval()
    fe = AutoFeatureExtractor.from_pretrained(tok_dir)
    loader = DataLoader(Stream(df), batch_size=None, num_workers=a.workers)
    j = len(list(out.glob(f"p{a.part}_*.pt")))
    buf, n_ok, n_bad, secs, t0 = {}, 0, 0, 0.0, time.time()
    with torch.inference_mode():
        for cid, wav in loader:
            if wav is None or wav.shape[-1] < int(SR * S.LONG_MIN_S):
                n_bad += 1
                continue
            inp = fe(raw_audio=wav.squeeze(0).numpy(), sampling_rate=SR, return_tensors="pt").to("cuda")
            codes = tok.encode(inp["input_values"]).audio_codes.squeeze(0)
            assert codes.dim() == 2 and codes.size(0) == 8, codes.shape
            buf[cid] = codes.to(torch.int16).cpu()
            n_ok += 1
            secs += wav.shape[-1] / SR
            if len(buf) >= a.save_every:
                torch.save(buf, out / f"p{a.part}_{j:03d}.pt")
                buf, j = {}, j + 1
            if n_ok % 500 == 0:
                print(f"{n_ok}/{len(df)} {secs / (time.time() - t0):.0f}x real time", flush=True)
    if buf:
        torch.save(buf, out / f"p{a.part}_{j:03d}.pt")
    print(f"part {a.part}: ok {n_ok} bad {n_bad} audio_h {secs / 3600:.2f} wall_s {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
