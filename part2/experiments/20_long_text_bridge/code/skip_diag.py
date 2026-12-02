"""Where do the skipped words in a chunked long text come from? (2026-11-29, one gold item; inference only.)

  EVALSET=dev24 python train/pilots/skip_diag.py [KEY_PREFIX SPEAKER VARIANT]

Regenerates each chunk of the item separately with the final system (same seeds as longform.long_generate: seed + i),
at speed 1.0 (= what the listening folder has) and at speed 0.8 (more frames per chunk), saves every chunk wav, and
transcribes each with Whisper-large-v3 in the item's language. Also transcribes the v1 one-call output and the v2
chunked output. Per chunk: duration, words in the text, words Whisper heard, CER. -> logs/probes/skip_diag/<item>/
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from common import ROOT, cer, safe, seed_for  # noqa: E402
from train.eval.eval_cbt import anchor_for, cfg  # noqa: E402
from train.pilots.guide import load_model_beta, quad_generate  # noqa: E402
from train.pilots.longform import split_text  # noqa: E402

prefix = sys.argv[1] if len(sys.argv) > 1 else "ta|longest|02|"
spk = sys.argv[2]   # enrollee id of the item (the run used one Tamil male dev-set enrollee)
var = sys.argv[3] if len(sys.argv) > 3 else "norm"
OUT = ROOT / "outputs" / "gold_listen"
it = [i for i in json.loads((OUT / "items.json").read_text()) if i["key"].startswith(prefix) and i["speaker"] == spk][0]
D = ROOT / "logs" / "probes" / "skip_diag" / safe(it["key"] + "__" + var)
D.mkdir(parents=True, exist_ok=True)
s = cfg()["systems"]["P_G_beta075_g_lf"]
inf = s["infer"]
model = load_model_beta(s["ckpt"], float(s["lora_beta"]))
model.eval()
e = model.create_voice_clone_prompt(ref_audio=it["enroll"], ref_text=it["enroll_text"])
ap, at = anchor_for("P_G_beta075_g_lf", it)
d = model.create_voice_clone_prompt(ref_audio=ap, ref_text=at)
rows = []
for sp in (1.0, 0.8):
    for i, (t, _) in enumerate(split_text(it[var])):
        torch.manual_seed(seed_for(it["key"]) + i)
        with torch.inference_mode():
            w = quad_generate(model, t, it["tgt"], e, d, float(inf["w_text"]), float(inf["w_voice"]),
                              float(inf["w_donor"]), float(inf.get("donor_frac", 1.0)), speed=sp)
        w = np.asarray(w, dtype=np.float32).squeeze()
        p = D / f"chunk{i}_speed{sp}.wav"
        sf.write(p, w, 24000)
        rows.append({"what": f"chunk {i}, speed {sp}", "path": str(p), "text": t, "dur": len(w) / 24000})
del model
torch.cuda.empty_cache()
for name, f in (("v1 one call", OUT / "gen_dev24" / f"{safe(it['key'])}__{var}.wav"),
                ("v2 chunked (listening folder)", OUT / "gen_dev24_lf" / f"{safe(it['key'])}__{var}.wav")):
    rows.append({"what": name, "path": str(f), "text": it[var], "dur": sf.info(str(f)).duration})
from scoring.models import Whisper  # noqa: E402
asr = Whisper()
lines = [f"item {it['key']} ({var}); language {it['tgt']}", ""]
for r in rows:
    h = asr(r["path"], it["tgt"])
    r.update(hyp=h, cer=cer(r["text"], h))
    lines += [f"== {r['what']}: {r['dur']:.1f} s, CER {r['cer']:.3f}", f"   text: {r['text']}", f"   heard: {h}", ""]
(D / "report.txt").write_text("\n".join(lines))
print("\n".join(lines))
