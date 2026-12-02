"""Higgs Audio V2 tokens (OmniVoice's audio tokenizer) of the training targets and prompts (GPU; resumable; parts).

  python -m src.training.tokens.tokens --role target --scope shared                [--part k --parts N]
        hi / ta / en targets (shared/manifests/omni.parquet)            -> shared/tokens/target/
  python -m src.training.tokens.tokens --role target --system S                    Bhojpuri targets of system S
        (<S>/manifests/omni.parquet)                                     -> <S>/tokens/target/
  python -m src.training.tokens.tokens --role prompt --system S                    prompts (<S>/prompts/prompts.parquet,
        every layout except `mix`)                                        -> <S>/tokens/prompt/
  --cleaned (final system, round 4): targets from final/manifests/omni_clean.parquet (all four languages) and prompts,
        both read from their PROCESSED audio (final/clean/map.parquet, prompt_map.parquet) -> tokens/<role>_clean/

target : decoded from the parquet bytes (or the processed WAV); mono -> 24 kHz -> peak 0.9 -> feature extractor ->
         encode (upstream training preprocessing); clips under 0.5 s are skipped
prompt : mono -> 24 kHz -> RMS raised to 0.1 if lower -> remove_silence(200/100/200 ms) -> trim to a hop multiple ->
         encode (OmniVoice.create_voice_clone_prompt)
Writes p<k>_<j>.pt = {id: int16 [8, T]} and stats.txt.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import decode, row_group_column

SR = S.SR


def set_clean_maps():
    """Point the loaders at the round-4 processed audio."""
    clean = S.system_root('final') / 'clean'
    os.environ['CLEAN_MAP'] = str(clean / 'map.parquet')
    os.environ['PROMPT_MAP'] = str(clean / 'prompt_map.parquet')


def target_wave(wav, sr):
    import librosa
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return (wav / (np.abs(wav).max() + 1e-7) * S.TARGET_PEAK).astype(np.float32)


class Stream(IterableDataset):
    def __init__(self, df, role):
        self.df, self.role = df, role

    def __iter__(self):
        import librosa
        from omnivoice.utils.audio import remove_silence
        wi = get_worker_info()
        if self.role == "target":
            groups = [g for _, g in self.df.groupby(["parquet", "rg", "audio_col"])]
            groups = groups[wi.id::wi.num_workers] if wi else groups
            from src.training.cleaning.cleanmap import by_loc, read_clean
            cm = by_loc()                      # processed WAVs when CLEAN_MAP is set (else {})
            for g in groups:
                r0 = g.iloc[0]
                keys = [(r.parquet, int(r.rg), int(r.idx), r.audio_col) for r in g.itertuples()]
                col = None if all(k in cm for k in keys) else row_group_column(r0.parquet, r0.rg, r0.audio_col)
                for r, key in zip(g.itertuples(), keys):
                    try:
                        wav = target_wave(*(read_clean(cm[key]) if key in cm else
                                            decode(col[int(r.idx)].as_py()["bytes"])))
                        yield r.clip_id, torch.from_numpy(wav[None])
                    except Exception as e:
                        print(f"decode error {r.clip_id}: {e}", flush=True)
                        yield r.clip_id, None
        else:
            rows = list(self.df.itertuples())
            rows = rows[wi.id::wi.num_workers] if wi else rows
            for r in rows:
                try:
                    from src.training.cleaning.cleanmap import prompt_map
                    wav, sr = librosa.load(prompt_map().get(r.wav, r.wav), sr=SR, mono=True)
                    wav = wav[None].astype(np.float32)
                    rms = float(np.sqrt(np.mean(wav ** 2)))
                    if 0 < rms < S.PROMPT_MIN_RMS:
                        wav = wav * S.PROMPT_MIN_RMS / rms
                    mid, lead, trail = S.PROMPT_SILENCE_MS
                    wav = remove_silence(wav, SR, mid_sil=mid, lead_sil=lead, trail_sil=trail)
                    yield r.prompt_id, torch.from_numpy(np.ascontiguousarray(wav))
                except Exception as e:
                    print(f"prompt error {r.prompt_id}: {e}", flush=True)
                    yield r.prompt_id, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["target", "prompt"], required=True)
    ap.add_argument("--scope", choices=["shared", "system"], default="system",
                    help="target role: shared = hi/ta/en targets, system = the system's Bhojpuri targets")
    S.add_system_argument(ap)
    ap.add_argument("--cleaned", action="store_true", help="round 4 (final system): processed audio, filtered clips")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save-every", "--save_every", type=int, default=5000)
    ap.add_argument("--max-minutes", "--max_minutes", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed_everything(args.seed)
    from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel
    root = S.SHARED if (args.role == "target" and args.scope == "shared" and not args.cleaned) \
        else S.system_root("final" if args.cleaned else args.system)
    if args.cleaned:
        set_clean_maps()
    if args.role == "target":
        df = pd.read_parquet(root / "manifests" / ("omni_clean.parquet" if args.cleaned else "omni.parquet"))
        key = "clip_id"
    else:
        df = pd.read_parquet(root / "prompts" / "prompts.parquet")
        df = df[df.layout != "mix"]            # the joined layout is listed in the plan but never used by the pairs
        key = "prompt_id"
    df = df.iloc[args.part::args.parts]
    if args.limit:
        df = df.groupby("lang" if "lang" in df else key, group_keys=False).head(args.limit)
    out = root / "tokens" / (args.role + ("_clean" if args.cleaned else ""))
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"p{args.part}_*.pt"):
        done |= set(torch.load(f).keys())
    df = df[~df[key].isin(done)]
    print(f"part {args.part}/{args.parts}: {len(done)} done, {len(df)} to encode", flush=True)
    if df.empty:
        return
    tok_dir = str(S.AUDIO_TOKENIZER)
    tok = HiggsAudioV2TokenizerModel.from_pretrained(tok_dir, device_map="cuda").eval()
    fe = AutoFeatureExtractor.from_pretrained(tok_dir)
    hop = tok.config.hop_length
    loader = DataLoader(Stream(df, args.role), batch_size=None, num_workers=args.workers)
    j = len(list(out.glob(f"p{args.part}_*.pt")))
    buf, n_ok, n_bad, secs, frames, t0 = {}, 0, 0, 0.0, 0, time.time()
    with torch.inference_mode():
        for cid, wav in loader:
            if wav is None or wav.shape[-1] < int(SR * S.TARGET_MIN_S):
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
