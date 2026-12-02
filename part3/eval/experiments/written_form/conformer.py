"""IndicConformer-600m (AI4Bharat) CTC transcripts of finished runs, on CPU (the second label recogniser).

    <python with onnxruntime> -m eval.experiments.written_form.conformer --runs wf_f1_a wf_f1_b --out {out}

No environment on the cluster has a GPU build of onnxruntime, so the model's ONNX encoder runs on the allocation's CPUs
(the TorchScript preprocessor and the ONNX CTC head as the model card's ``model_onnx.py`` uses them; greedy CTC in the
reply's language). Only the standard library, numpy, torch and onnxruntime are imported. Reads another run's clips in
place (same workspace), writes one line per clip to ``--out/conformer.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import wave
from pathlib import Path

import numpy as np


def read_jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []


def read_wav16k(path):
    import torch
    import torchaudio.functional as AF
    with wave.open(str(path), "rb") as w:
        rate, n, width, ch = w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    if width == 2:
        y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        y = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: {width}-byte samples")
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    x = torch.from_numpy(np.ascontiguousarray(y))
    return AF.resample(x, rate, 16000) if rate != 16000 else x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    import onnxruntime as ort
    import torch
    torch.set_num_threads(a.threads)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    workspace = Path(manifest["remote_workspace"])
    root = Path(manifest["models"]["conformer"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    pre = torch.jit.load(str(root / "assets" / "preprocessor.ts"), map_location="cpu")
    enc = ort.InferenceSession(str(root / "assets" / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
    ctc = ort.InferenceSession(str(root / "assets" / "ctc_decoder.onnx"), so, providers=["CPUExecutionProvider"])
    vocab = json.loads((root / "assets" / "vocab.json").read_text(encoding="utf-8"))
    masks = json.loads((root / "assets" / "language_masks.json").read_text(encoding="utf-8"))
    blank = 256
    a.out.mkdir(parents=True, exist_ok=True)
    sink_path = a.out / "conformer.jsonl"
    done = {(r["run"], r["id"]) for r in read_jsonl(sink_path)}
    t0, total = time.time(), 0
    with open(sink_path, "a", encoding="utf-8") as sink:
        for run in a.runs:
            out = workspace / "runs" / run / "out"
            tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
            reqs = [r for r in read_jsonl(out / "requests.jsonl") if r["id"] in tts and tts[r["id"]].get("error") is None
                    and (run, r["id"]) not in done]
            print(json.dumps({"run": run, "todo": len(reqs)}), flush=True)
            for n, r in enumerate(reqs):
                lang = r["language"]
                x = read_wav16k(out / "wav" / f"{r['id']}.wav")[None, :]
                with torch.inference_mode():
                    sig, length = pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
                eo, _el = enc.run(["outputs", "encoded_lengths"], {"audio_signal": sig.numpy(), "length": length.numpy()})
                lp = ctc.run(["logprobs"], {"encoder_output": eo})[0][0][:, masks[lang]]
                ids = lp.argmax(-1)
                keep = [int(i) for k, i in enumerate(ids) if i != blank and (k == 0 or i != ids[k - 1])]
                text = "".join(vocab[lang][i] for i in keep).replace("▁", " ").strip()
                sink.write(json.dumps({"run": run, "id": r["id"], "text": text}, ensure_ascii=False, sort_keys=True) + "\n")
                sink.flush()
                total += 1
                if n % 200 == 0:
                    print(json.dumps({"run": run, "done": n, "of": len(reqs), "elapsed": round(time.time() - t0, 1)}), flush=True)
    report = {"runs": a.runs, "clips": total, "seconds": round(time.time() - t0, 1), "model": str(root), "decoding": "greedy CTC",
                  "threads": a.threads, "job_id": os.environ.get("JOB_ID"), "host": socket.gethostname(), "python": sys.executable}
    (a.out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
