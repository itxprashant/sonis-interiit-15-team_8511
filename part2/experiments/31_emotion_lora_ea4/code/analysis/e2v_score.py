"""Independent emotion check: emotion2vec+ large's own 9-way head (not trained on our data, not used in training) on the 72-pair
panel renders. python e2v_score.py OUT.json label=dir [label=dir ...]; each dir holds <key>.flac."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch, torchaudio, yaml
R = Path("<ROOT>")
MODEL = R / "models/emotion2vec-plus-large"
sys.path.insert(0, str(R / "t1_bench/emo_eval/vendor"))
from funasr.models.emotion2vec.model import Emotion2vec
torch.set_num_threads(16)
labels = [l.strip().split("/")[-1] for l in open(MODEL / "tokens.txt", encoding="utf-8") if l.strip()]
cfg = yaml.safe_load(open(MODEL / "config.yaml", encoding="utf-8"))
ck = torch.load(MODEL / "model.pt", map_location="cpu", weights_only=False)
sd = {k.removeprefix("d2v_model."): v for k, v in ck["model"].items()}
net = Emotion2vec(model_conf=cfg["model_conf"], vocab_size=len(labels)).eval()
miss, extra = net.load_state_dict(sd, strict=False)
assert not [k for k in miss if "decoder" not in k] and not extra
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = net.to(dev)
print("labels", labels, "device", dev, flush=True)
out = {"labels": labels, "systems": {}}
for spec in sys.argv[2:]:
    name, folder = spec.split("=", 1)
    res = {}
    for p in sorted(Path(folder).glob("*.flac")):
        y, sr = sf.read(p, dtype="float32")
        y = y.mean(1) if y.ndim == 2 else y
        y = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000)[: 30 * 16000]
        with torch.inference_mode():
            s = torch.nn.functional.layer_norm(y, y.shape).view(1, -1).to(dev)
            x = net.extract_features(s, padding_mask=None)["x"].mean(1)
            pr = torch.softmax(net.proj(x), -1)[0].float().cpu().numpy()
        res[p.stem] = [round(float(v), 6) for v in pr]
    out["systems"][name] = res
    print(name, len(res), "clips", flush=True)
Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf-8")
