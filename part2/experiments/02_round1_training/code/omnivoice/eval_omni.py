"""Evaluate an OmniVoice adapter checkpoint (or the base model) on the 120 v3 Hindi/Tamil items.

  python train/omnivoice/eval_omni.py --name base                       # no adapter
  python train/omnivoice/eval_omni.py --name a_full_s20000 --ckpt runs/a_full/checkpoint-20000 [--prompts zs mix]
  python train/omnivoice/eval_omni.py --name ... --limit 4               # smoke

Prompts: zs = the enrollment; mix = pvc_mix (enrollment + 0.3 s + <= 10 s native clips converted into the enrolled
voice), built by experiments/lcg_sweep.py (stages prompts, convert, mix) under OUTPUTS/lcg/pvc_prompts.
Same texts, seeds (sha1("42|key")) and OmniVoice settings (fp16, 32 steps, denoise) as every v3 system.
Writes OUTPUTS/eval_omni/<name>/<prompt>/<key>.wav and results/eval_omni/<name>/{details.csv,summary.csv}:
Whisper-large-v3 CER, MMS-LID p(target)/p(source), WavLM-SV and ECAPA to the enrollment and to the native voice.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from common import ASSETS, ISO3, MODELS, NATIVE_DIR, OUTPUTS, RESULTS, SR, cer, load_v3_items, safe, seed_for  # noqa: E402

# eval sets: v3 = the inherited 120 Hindi/Tamil-target items (60 PS-valid: English enrollment);
#            v4 = PS-conformant 3 x 3 (enrollment hi/ta/en x target hi/ta/en, 360 items; train/eval/build_evalset.py)
SETS = {"v3": {"pvc": OUTPUTS / "lcg" / "pvc_prompts", "native": NATIVE_DIR / "native_ref.json", "tag": "eval_omni"},
        "v4": {"pvc": OUTPUTS / "v4" / "pvc_prompts", "native": ASSETS / "v4" / "native_ref.json", "tag": "eval_omni_v4"}}
PVC = SETS["v3"]["pvc"]
# prompt names: zs (enrollment), mix (pvc_mix, base Seed-VC), mix_ws / mix_it (pvc_mix converted by fine-tuned B-ws / B-it)
VARIANT_DIR = {"mix": "", "mix_ws": "_b_ws", "mix_it": "_b_it", "mix_ez": "_ez",    # mix_ez: prompts converted by EZ-VC
               "mix_emo": "_emo",   # mix_emo (v4): native part = Rasa clips of the sentence's emotion, keyed per item
               "mix_emo_ws": "_emo_b_ws", "mix_emo_it": "_emo_b_it",   # the same, converted by B-ws / B-it
               "mix_emo_ez": "_emo_ez"}                                # the same, converted by EZ-VC


def pvc_json(evalset, prompt):
    base = SETS[evalset]["pvc"]
    return base.parent / f"{base.name}{VARIANT_DIR[prompt]}" / "pvc_prompts.json"


def mix_entry(mix, it):
    """pvc_prompts.json entry of an item: per item key (mix_emo) or per enrollment x target language (the others)."""
    return mix.get(it["key"]) or mix[f"{Path(it['enroll']).stem}_{it['tgt']}"]


def listen_subset(items, per_dir=2):
    """The items viz/listen_cascade.py shows: per direction, per_dir items spread over the speakers."""
    out = []
    for dg in dict.fromkeys(it["dgroup"] for it in items):
        sel = [it for it in items if it["dgroup"] == dg]
        out += sel[:: max(1, len(sel) // per_dir)][:per_dir]
    return out


def load_items(evalset):
    if evalset == "v3":
        return load_v3_items()
    return json.loads((ASSETS / evalset / "items.json").read_text())


def load_model(ckpt):
    import torch
    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda", dtype=torch.float16,
                                      load_asr=False)
    if ckpt:
        ckpt = Path(ckpt)
        if (ckpt / "adapter").exists():
            from peft import PeftModel
            model.llm = PeftModel.from_pretrained(model.llm, str(ckpt / "adapter")).merge_and_unload()
        if (ckpt / "prompts").exists():
            from train.omnivoice.prompts import LanguagePrompts, install
            install(model, LanguagePrompts.load(ckpt / "prompts", model))
    return model


def generate(args, items):
    import torch
    model = load_model(args.ckpt)
    mixes = {p: json.loads(pvc_json(args.evalset, p).read_text()) for p in args.prompts if p != "zs"}
    cache = {}
    for prompt in args.prompts:
        out = OUTPUTS / SETS[args.evalset]["tag"] / args.name / prompt
        out.mkdir(parents=True, exist_ok=True)
        for it in items:
            path = out / f"{safe(it['key'])}.wav"
            if path.exists():
                continue
            if prompt == "zs":
                audio, text = it["enroll"], it["enroll_text"]
            else:
                p = mix_entry(mixes[prompt], it)
                audio, text = p["mix"], p["mix_text"]
            if audio not in cache:
                cache[audio] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
            torch.manual_seed(seed_for(it["key"]))
            wav = model.generate(text=it["text"], language=it["tgt"], voice_clone_prompt=cache[audio],
                                 denoise=True, num_step=32)
            sf.write(path, np.asarray(wav[0], dtype=np.float32).squeeze(), SR)
        print(f"generated {args.name}/{prompt}", flush=True)
    del model
    torch.cuda.empty_cache()


def score(args, items):
    import torch
    from scoring.models import LID, Speaker, Whisper
    nat = json.loads(SETS[args.evalset]["native"].read_text())
    mixes = {p: json.loads(pvc_json(args.evalset, p).read_text()) for p in args.prompts if p != "zs"}
    asr, lid = Whisper(), LID()
    rows = []
    for prompt in args.prompts:
        for it in items:
            path = OUTPUTS / SETS[args.evalset]["tag"] / args.name / prompt / f"{safe(it['key'])}.wav"
            hyp = asr(path, it["tgt"])
            pr = lid(path)
            rows.append({"system": f"{args.name}/{prompt}", "name": args.name, "prompt": prompt, "key": it["key"],
                         "speaker": it["speaker"], "src": it["src"], "tgt": it["tgt"], "dgroup": it["dgroup"],
                         "cer": cer(it["text"], hyp), "lid_tgt": pr[lid.label[ISO3[it["tgt"]]]].item(),
                         "lid_src": pr[lid.label[ISO3[it["src"]]]].item(), "dur": sf.info(str(path)).duration,
                         "hyp": hyp, "text": it["text"], "path": str(path)})
    del asr, lid
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        it = next(i for i in items if i["key"] == r["key"])
        r["ecapa"], r["sim"] = spk.sim(r["path"], it["enroll"])
        native = nat[f"{it['tgt']}_{it['gender']}"]["path"]
        if r["prompt"].startswith("mix_emo"):         # leakage against the voice actually in the prompt (Rasa for hi/ta)
            e = mix_entry(mixes[r["prompt"]], it)
            native, r["emotion"] = e["native_path"], e["emotion"]
        r["ecapa_nat"], r["sim_nat"] = spk.sim(r["path"], native)
    df = pd.DataFrame(rows)
    out = RESULTS / SETS[args.evalset]["tag"] / args.name
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.evalset == "v3" else "_" + "-".join(args.prompts) + ("_listen" if args.subset == "listen" else "")   # one file per job: parallel jobs never clash
    df.to_csv(out / f"details{tag}.csv", index=False)
    cols = ["cer", "sim", "ecapa", "ecapa_nat", "sim_nat", "lid_tgt", "lid_src"]
    summ = df.groupby(["system", "tgt"])[cols].mean().join(df.groupby(["system", "tgt"]).size().rename("n"))
    summ.to_csv(out / f"summary{tag}.csv")
    print(summ.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--prompts", nargs="*", default=["zs", "mix"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_gen", action="store_true")
    ap.add_argument("--evalset", choices=list(SETS), default="v3")
    ap.add_argument("--subset", choices=["all", "listen"], default="all",
                    help="listen = only the items of the listening page (2 per direction), for a quick look")
    args = ap.parse_args()
    items = load_items(args.evalset)
    if args.subset == "listen":
        items = listen_subset(items)
    if args.limit:
        items = items[: args.limit]
    if not args.skip_gen:
        generate(args, items)
    score(args, items)


if __name__ == "__main__":
    main()
