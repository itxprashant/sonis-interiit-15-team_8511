"""Direct cascade listening clips (team decision, 2026-11-30): no prompt mixing, no smooth join. Seed-VC converts the native donor
into the enrollee's voice (the final system's converted-donor anchor, current bank), and that converted clip ALONE is
OmniVoice's voice prompt: plain `model.generate` (num_step 32, denoise), same OmniVoice weights as the final system
(GOP checkpoint, blend-back 0.75). Long texts cut by the frozen bridge into chunks (<= 10 s) joined with plain silence
(0.25 / 0.15 / 0.075 s). Seed per chunk = the final system's (seed_for(key) + i).

    python train/long/direct_listen.py       (GPU) -> <round-3 interim listen folder>/<sentence>/seedvc_direct/
Sentences: the 3 longest Hindi and 3 longest Tamil gold sentences of the listening set, each with its 4 enrollees.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ROOT, safe, seed_for  # noqa: E402

FINAL = "P_G_beta075_g_lf"
LISTEN = ROOT.parent / "part2_3_round3_listen_interim_25k"
N_PER_LANG = 3


def main():
    import torch
    from train.eval.eval_cbt import anchor_for, cfg
    from train.pilots.guide import load_model_beta
    from train.pilots.longform import MAX_W, SR, split_text
    its = [it for it in json.loads((ROOT / "outputs" / "gold_listen" / "items.json").read_text())
           if it["group"] == "longest" and it["rank"] < N_PER_LANG]
    s = cfg()["systems"][FINAL]
    model = load_model_beta(s["ckpt"], float(s["lora_beta"]))
    model.eval()
    for it in its:
        d = LISTEN / f"{it['tgt']}_{it['rank'] + 1:02d}__{safe(it['id'])}" / "seedvc_direct"
        d.mkdir(parents=True, exist_ok=True)
        apath, atext = anchor_for(FINAL, it)
        vcp = model.create_voice_clone_prompt(ref_audio=apath, ref_text=atext)
        out = []
        ch = split_text(it["norm"], MAX_W)
        for i, (t, p) in enumerate(ch):
            torch.manual_seed(seed_for(it["key"]) + i)
            with torch.inference_mode():
                w = model.generate(text=t, language=it["tgt"], voice_clone_prompt=vcp, denoise=True, num_step=32)[0]
            out.append(np.asarray(w, dtype=np.float32).squeeze())
            if p > 0:
                out.append(np.zeros(int(round(p * SR)), dtype=np.float32))
        sf.write(d / f"{it['speaker']}__seedvc_direct.wav", np.concatenate(out), SR)
        sf.write(d / f"{it['speaker']}__seedvc_converted_donor_prompt.wav", sf.read(apath)[0], SR)
        print(f"{d.parent.name} {it['speaker']}: {len(ch)} chunks", flush=True)


if __name__ == "__main__":
    main()
