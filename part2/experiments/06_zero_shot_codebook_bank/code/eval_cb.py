"""Generate and score the v4 eval set (360 items) with codebook prompts, against the current IndicTTS-donor prompt.

  python eval_cb.py --prompts mix cb_rand [--name base] [--ckpt runs/...] [--limit 4]

Prompt sets: mix = part2_cascade's pvc_mix (IndicTTS artist donor, read only); cb_rand / cb_nn / cb_top5 = this
folder's (prompts.py). Generation exactly as part2_cascade/train/omnivoice/eval_omni.py: same model loader, texts,
seeds sha1("42|key"), fp16, 32 steps, denoise. Writes outputs/eval_v4/<name>/<prompt>/<key>.wav and
results/eval_v4/<name>/details_<prompt>.csv:
  cer (Whisper-large-v3, PS normalisation), lid_tgt / lid_src (MMS-LID), sim (WavLM-SV, the PS metric) and ecapa to
  the enrollment; leakage to the donor's native part: ecapa_nat / sim_nat, the enrollment's own similarity to that
  donor ecapa_enr_nat / sim_enr_nat, and the excess (output minus enrollment) ecapa_nat_x / sim_nat_x — a donor chosen
  to resemble the enrollee raises plain leakage by construction.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from paths import OUT, PVC, RES, V4_ITEMS, V4_MIX  # noqa: E402
from common import ISO3, SR, cer, safe, seed_for  # noqa: E402


def prompt_json(prompt):
    return V4_MIX if prompt == "mix" else PVC / f"pvc_{prompt}" / "pvc_prompts.json"


def entry(mix, it):
    return mix[f"{Path(it['enroll']).stem}_{it['tgt']}"]


def generate(args, items, mixes):
    import torch
    from train.omnivoice.eval_omni import load_model
    model = load_model(args.ckpt)
    cache = {}
    for prompt in args.prompts:
        out = OUT / "eval_v4" / args.name / prompt
        out.mkdir(parents=True, exist_ok=True)
        for it in items:
            path = out / f"{safe(it['key'])}.wav"
            if path.exists():
                continue
            p = entry(mixes[prompt], it)
            if p["mix"] not in cache:
                cache[p["mix"]] = model.create_voice_clone_prompt(ref_audio=p["mix"], ref_text=p["mix_text"])
            torch.manual_seed(seed_for(it["key"]))
            wav = model.generate(text=it["text"], language=it["tgt"], voice_clone_prompt=cache[p["mix"]],
                                 denoise=True, num_step=32)
            sf.write(path, np.asarray(wav[0], dtype=np.float32).squeeze(), SR)
        print(f"generated {args.name}/{prompt}", flush=True)
    del model
    torch.cuda.empty_cache()


def score(args, items, mixes):
    import torch
    from scoring.models import LID, Speaker, Whisper
    asr, lid = Whisper(), LID()
    rows = []
    for prompt in args.prompts:
        for it in items:
            path = OUT / "eval_v4" / args.name / prompt / f"{safe(it['key'])}.wav"
            hyp = asr(path, it["tgt"])
            pr = lid(path)
            p = entry(mixes[prompt], it)
            rows.append({"system": f"{args.name}/{prompt}", "name": args.name, "prompt": prompt, "key": it["key"],
                         "speaker": it["speaker"], "src": it["src"], "tgt": it["tgt"], "dgroup": it["dgroup"],
                         "cer": cer(it["text"], hyp), "lid_tgt": pr[lid.label[ISO3[it["tgt"]]]].item(),
                         "lid_src": pr[lid.label[ISO3[it["src"]]]].item(), "dur": sf.info(str(path)).duration,
                         "donor": p.get("donor") or p.get("artist"), "donor_rank": p.get("donor_rank"),
                         "donor_score": p.get("donor_score"), "conv_score": p.get("conv_score"),
                         "native_path": p["native_path"], "enroll": it["enroll"],
                         "hyp": hyp, "text": it["text"], "path": str(path)})
    del asr, lid
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        r["ecapa"], r["sim"] = spk.sim(r["path"], r["enroll"])
        r["ecapa_nat"], r["sim_nat"] = spk.sim(r["path"], r["native_path"])
        r["ecapa_enr_nat"], r["sim_enr_nat"] = spk.sim(r["enroll"], r["native_path"])
        r["ecapa_nat_x"], r["sim_nat_x"] = r["ecapa_nat"] - r["ecapa_enr_nat"], r["sim_nat"] - r["sim_enr_nat"]
    df = pd.DataFrame(rows)
    out = RES / "eval_v4" / args.name
    out.mkdir(parents=True, exist_ok=True)
    cols = ["cer", "sim", "ecapa", "lid_tgt", "lid_src", "ecapa_nat", "ecapa_nat_x", "sim_nat_x"]
    for prompt, g in df.groupby("prompt"):
        g.to_csv(out / f"details_{prompt}.csv", index=False)
        s = g.groupby(["system", "tgt"])[cols].mean().join(g.groupby(["system", "tgt"]).size().rename("n"))
        s.to_csv(out / f"summary_{prompt}.csv")
        print(s.round(4).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", required=True,
                    help="mix | cb_rand | cb_nn | cb_top5 | cb_nn_<guard> | cb_top5_<guard> (outputs/v4/pvc_<name>)")
    ap.add_argument("--name", default="base")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_gen", action="store_true")
    args = ap.parse_args()
    items = json.loads(V4_ITEMS.read_text())
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)][: args.limit]
    mixes = {p: json.loads(prompt_json(p).read_text()) for p in args.prompts}
    if not args.skip_gen:
        generate(args, items, mixes)
    score(args, items, mixes)


if __name__ == "__main__":
    main()
