"""Higgs Audio V2 tokens for the OmniVoice pairs (GPU; resumable, splittable into parts).

  python train/data/tokens.py --role target|prompt [--part k --parts N] [--limit N] [--max_minutes M]
                             [--manifest omni_new.parquet]   (target role: another manifest under TRAIN/manifests)

target : TRAIN/manifests/omni.parquet clips, decoded from the parquet bytes;
         mono -> 24 kHz -> peak 0.9 -> feature extractor -> encode     (upstream training preprocessing)
prompt : TRAIN/prompts/prompts.parquet wavs;
         mono -> 24 kHz -> RMS raised to 0.1 if lower -> remove_silence(200/100/200 ms) -> trim to a hop multiple
         -> encode                                                      (OmniVoice.create_voice_clone_prompt)
Writes TRAIN/tokens/<role>/p<k>_<j>.pt = {id: int16 [8, T]} and stats.txt (clips/s, frame rate).
"""
import argparse
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, get_worker_info  # noqa: E402

from common import DATA, MODELS, SR  # noqa: E402
from train.paths import TRAIN  # noqa: E402


def decode(blob):
    import soundfile as sf
    try:
        wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        return wav.mean(1), sr
    except Exception:
        import librosa
        return librosa.load(io.BytesIO(blob), sr=None, mono=True)


class Stream(IterableDataset):
    def __init__(self, df, role):
        self.df, self.role = df, role

    def __iter__(self):
        import librosa
        import pyarrow.parquet as pq
        from omnivoice.utils.audio import remove_silence
        wi = get_worker_info()
        if self.role == "target":
            groups = [g for _, g in self.df.groupby(["parquet", "rg", "audio_col"])]
            groups = groups[wi.id::wi.num_workers] if wi else groups
            for g in groups:
                r0 = g.iloc[0]
                col = pq.ParquetFile(DATA / r0.parquet).read_row_group(int(r0.rg), columns=[r0.audio_col]).column(0)
                for r in g.itertuples():
                    try:
                        wav, sr = decode(col[int(r.idx)].as_py()["bytes"])
                        if sr != SR:
                            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
                        wav = (wav / (np.abs(wav).max() + 1e-7) * 0.9).astype(np.float32)
                        yield r.clip_id, torch.from_numpy(wav[None])
                    except Exception as e:
                        print(f"decode error {r.clip_id}: {e}", flush=True)
                        yield r.clip_id, None
        else:
            rows = list(self.df.itertuples())
            rows = rows[wi.id::wi.num_workers] if wi else rows
            for r in rows:
                try:
                    wav, sr = librosa.load(r.wav, sr=SR, mono=True)
                    wav = wav[None].astype(np.float32)
                    rms = float(np.sqrt(np.mean(wav ** 2)))
                    if 0 < rms < 0.1:
                        wav = wav * 0.1 / rms
                    wav = remove_silence(wav, SR, mid_sil=200, lead_sil=100, trail_sil=200)
                    yield r.prompt_id, torch.from_numpy(np.ascontiguousarray(wav))
                except Exception as e:
                    print(f"prompt error {r.prompt_id}: {e}", flush=True)
                    yield r.prompt_id, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["target", "prompt"], required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--manifest", default="omni.parquet")
    args = ap.parse_args()
    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

    if args.role == "target":
        df = pd.read_parquet(TRAIN / "manifests" / args.manifest)
        key = "clip_id"
    else:
        df = pd.read_parquet(TRAIN / "prompts" / "prompts.parquet")
        key = "prompt_id"
    df = df.iloc[args.part::args.parts]
    if args.limit:
        df = df.groupby("lang" if "lang" in df else key, group_keys=False).head(args.limit)
    out = TRAIN / "tokens" / args.role
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"p{args.part}_*.pt"):
        done |= set(torch.load(f).keys())
    df = df[~df[key].isin(done)]
    print(f"part {args.part}/{args.parts}: {len(done)} done, {len(df)} to encode", flush=True)
    if df.empty:
        return
    tok_dir = str(MODELS / "omnivoice" / "audio_tokenizer")
    tok = HiggsAudioV2TokenizerModel.from_pretrained(tok_dir, device_map="cuda").eval()
    fe = AutoFeatureExtractor.from_pretrained(tok_dir)
    hop = tok.config.hop_length
    loader = DataLoader(Stream(df, args.role), batch_size=None, num_workers=args.workers)
    j = len(list(out.glob(f"p{args.part}_*.pt")))
    buf, n_ok, n_bad, secs, frames, t0 = {}, 0, 0, 0.0, 0, time.time()
    with torch.inference_mode():
        for cid, wav in loader:
            if wav is None or wav.shape[-1] < SR // 2:
                n_bad += 1
                continue
            if args.role == "target":
                inp = fe(raw_audio=wav.squeeze(0).numpy(), sampling_rate=SR, return_tensors="pt").to("cuda")
                codes = tok.encode(inp["input_values"]).audio_codes.squeeze(0)
            else:
                c = wav.shape[-1] % hop
                wav = wav[:, :-c] if c else wav
                codes = tok.encode(wav.cuda().unsqueeze(0)).audio_codes.squeeze(0)
            assert codes.dim() == 2 and codes.size(0) == 8, codes.shape
            buf[cid] = codes.to(torch.int16).cpu()
            n_ok += 1
            secs += wav.shape[-1] / SR
            frames += codes.size(1)
            late = args.max_minutes and time.time() - t0 > args.max_minutes * 60
            if len(buf) >= args.save_every or late:
                torch.save(buf, out / f"p{args.part}_{j:03d}.pt")
                buf, j = {}, j + 1
            if late:
                print(f"time budget reached after {n_ok}; re-run continues", flush=True)
                break
            if n_ok % 1000 == 0:
                el = time.time() - t0
                print(f"{n_ok}/{len(df)}  {n_ok / el:.1f} clips/s  {secs / el:.0f}x real time", flush=True)
    if buf:
        torch.save(buf, out / f"p{args.part}_{j:03d}.pt")
    el = time.time() - t0
    msg = (f"role={args.role} part={args.part} ok={n_ok} bad={n_bad} audio_h={secs / 3600:.2f} "
           f"frame_rate={frames / max(secs, 1e-9):.3f}Hz clips_per_s={n_ok / max(el, 1e-9):.2f} wall_s={el:.0f}")
    print(msg, flush=True)
    with open(out / "stats.txt", "a") as f:
        f.write(msg + "\n")


if __name__ == "__main__":
    main()
