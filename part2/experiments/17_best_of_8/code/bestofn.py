"""Pilot C: best-of-N selection with NON-judge scorers (team-approved plan, 2026-11-29).

  EVALSET=dev24 P2C_SYSTEMS=... python train/pilots/bestofn.py --system SYS [--part k --parts N]

For every item of SYS (a system with "nbest": N), its N candidates gen/<SYS>__cands/<key>__<j>.wav are scored by
  intelligibility: CER vs the item text (Bhojpuri: vs the all-Devanagari text) with indic-transcribe-flex (hi, ta),
                   indic-transcribe-core (bho) - Part_1_Final's CanaryBeamASR, 10 beams - and MMS-1b-all (eng adapter,
                   greedy CTC) for English. (Not Whisper: Whisper-large-v3 is the PS judge.)
  voice:           cosine to the enrollment with Seed-VC's own CAM++ (campplus_cn_common, fbank-80, mean-removed),
                   which is not the Part 4 judge's CAM++ (WeSpeaker VoxCeleb) nor ECAPA / WavLM-SV.
Rule: keep the candidates whose CER <= (best CER among the N) + 0.02, take the one with the highest CAM++ cosine;
copy it to gen/<SYS>/<key>.wav. Per-candidate scores -> results/eval_<EVALSET>/bestofn_<SYS>_<part>.csv.
Candidate 0 uses the item's standard seed, i.e. it IS the single-sample output of the same configuration.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import MODELS, SEED_VC_DIR, W, cer, load16, safe  # noqa: E402
from train.eval.eval_cbt import OUT, RES, cfg, gen_dir, items  # noqa: E402

TOL = 0.02


def too_short(p):
    """Empty / near-empty candidates (a rare OmniVoice output) cannot be transcribed: CER 1, never chosen."""
    import soundfile as sf
    try:
        return sf.info(str(p)).frames < 1600
    except Exception:
        return True


class Cam:
    def __init__(self):
        import torch
        if str(SEED_VC_DIR) not in sys.path:
            sys.path.append(str(SEED_VC_DIR))
        from modules.campplus.DTDNN import CAMPPlus
        self.m = CAMPPlus(feat_dim=80, embedding_size=192)
        self.m.load_state_dict(torch.load(MODELS / "campplus" / "campplus_cn_common.bin", map_location="cpu"))
        self.m = self.m.eval().to("cuda")
        self.cache = {}

    def __call__(self, path):
        import torch
        import torch.nn.functional as F
        import torchaudio
        if path in self.cache:
            return self.cache[path]
        wav = load16(path)
        if len(wav) < 16000:
            wav = np.pad(wav, (0, 16000 - len(wav)))
        x = torch.tensor(wav, dtype=torch.float32)[None].to("cuda")
        with torch.inference_mode():
            fb = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
            e = F.normalize(self.m((fb - fb.mean(0, keepdim=True))[None]).squeeze(0), dim=-1).cpu().numpy()
        self.cache[path] = e
        return e


class MmsEn:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        p = MODELS / "mms-1b-all"
        self.proc = AutoProcessor.from_pretrained(str(p), target_lang="eng")
        self.m = Wav2Vec2ForCTC.from_pretrained(str(p), target_lang="eng", ignore_mismatched_sizes=True).to("cuda")
        self.m.eval()
        self.torch = torch

    def __call__(self, path):
        x = self.proc(load16(path), sampling_rate=16000, return_tensors="pt").input_values.to("cuda")
        with self.torch.inference_mode():
            ids = self.m(x).logits.argmax(-1)[0]
        return self.proc.decode(ids)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    s = cfg()["systems"][a.system]
    n = int(s["nbest"])
    cand_dir = OUT / "gen" / f"{a.system}__cands"
    its = items()[a.part::a.parts]
    sys.path.insert(0, str(W / "Part_1_Final" / "scripts"))
    from part1.asr import CanaryBeamASR
    rows = []
    for model, langs in (("indic-transcribe-flex", ("hi", "ta")), ("indic-transcribe-core", ("bho",))):
        sel = [it for it in its if it["tgt"] in langs]
        if not sel:
            continue
        asr = CanaryBeamASR(MODELS / model)
        for it in sel:
            ref = it["text_alt"] if it["tgt"] == "bho" and it.get("text_alt") else it["text"]
            for j in range(n):
                p = cand_dir / f"{safe(it['key'])}__{j}.wav"
                h = "" if too_short(p) else asr.transcribe(str(p), it["tgt"])["hypothesis"]
                rows.append({"key": it["key"], "tgt": it["tgt"], "j": j, "path": str(p), "hyp": h, "cer": cer(ref, h)})
        del asr
        torch.cuda.empty_cache()
    en = [it for it in its if it["tgt"] == "en"]
    if en:
        mms = MmsEn()
        for it in en:
            for j in range(n):
                p = cand_dir / f"{safe(it['key'])}__{j}.wav"
                h = "" if too_short(p) else mms(str(p))
                rows.append({"key": it["key"], "tgt": "en", "j": j, "path": str(p), "hyp": h, "cer": cer(it["text"], h)})
        del mms
        torch.cuda.empty_cache()
    cam = Cam()
    by = {it["key"]: it for it in its}
    for r in rows:
        r["cam"] = -1.0 if too_short(r["path"]) else float(cam(r["path"]) @ cam(by[r["key"]]["enroll"]))
    df = pd.DataFrame(rows)
    out = gen_dir(a.system)
    out.mkdir(parents=True, exist_ok=True)
    pick = []
    for key, g in df.groupby("key"):
        ok = g[g.cer <= g.cer.min() + TOL]
        best = ok.loc[ok.cam.idxmax()]
        shutil.copy2(best.path, out / f"{safe(key)}.wav")
        pick.append({"key": key, "chosen": int(best.j), "cer_chosen": best.cer, "cam_chosen": best.cam,
                     "cer_cand0": float(g[g.j == 0].cer.iloc[0]), "cam_cand0": float(g[g.j == 0].cam.iloc[0])})
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / f"bestofn_{a.system}_cands_{a.part}.csv", index=False)
    pk = pd.DataFrame(pick)
    pk.to_csv(RES / f"bestofn_{a.system}_{a.part}.csv", index=False)
    print(f"{a.system} part {a.part}: {len(pk)} items; chosen candidate counts {pk.chosen.value_counts().to_dict()}; "
          f"selector CER cand0 {pk.cer_cand0.mean():.3f} -> chosen {pk.cer_chosen.mean():.3f}; "
          f"selector CAM++ cand0 {pk.cam_cand0.mean():.3f} -> chosen {pk.cam_chosen.mean():.3f}")


if __name__ == "__main__":
    main()
