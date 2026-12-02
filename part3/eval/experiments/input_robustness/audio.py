"""A1: what the Part 2 voice does with format debris, and what the sanitizer is worth after the voice.

    python -m eval.experiments.input_robustness.audio table --src RUN_DIR/holdout --system regex --out table.jsonl  (CPU)
    python -m eval.experiments.input_robustness.audio run --table table.jsonl --out {out}                          (GPU)
    python -m eval.experiments.input_robustness.audio score --table table.jsonl --run RUN_DIR                       (CPU)

Texts are the frontend's own outputs on the ``holdout`` fuzz (T1): ``clean`` = the sanitized clean reply's output (the
reference); ``emoji_raw`` and ``bullets_raw`` = the unsanitized outputs of those perturbations, whose words equal the
clean output's but which still carry emoji or list marks for the TTS (residue only); ``chatbot_raw`` / ``chatbot_san``,
``bold_raw``, ``zw_raw`` = the end-to-end view (what the voice says today, and with the sanitizer). One voice per
language (the Part 2 speaker's ``pvc_mix`` prompt), OmniVoice package defaults, fp16, batch 1, a seed per reply and
voice shared by every arm (``sha256(reply|voice)``), so arms of one reply differ only by their text. Transcripts:
Indic-Transcribe core, native mode (the evaluation's recogniser; reporting only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = {"clean": ("clean", "san"), "emoji_raw": ("emoji", "raw"), "bullets_raw": ("bullets", "raw"),
        "chatbot_raw": ("chatbot", "raw"), "chatbot_san": ("chatbot", "san"), "bold_raw": ("bold_facts", "raw"),
        "zw_raw": ("zero_width", "raw")}


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def seed_for(base, voice):
    return int.from_bytes(hashlib.sha256(f"{base}|{voice}".encode()).digest()[:4], "big")


def table(a):
    d = Path(a.src)
    with open(d / "items.json", encoding="utf-8") as _fh:
        its = {i["id"]: i for i in json.load(_fh)["items"]}
    with open(d / f"outputs_{a.system}.json", encoding="utf-8") as _fh:
        out = json.load(_fh)["outputs"]
    bases = sorted({i["base"] for i in its.values()})
    if a.per_pair:
        keep = []
        for pair in ("hi-en", "ta-en"):
            pool = [b for b in bases if its[f"{b}~clean~raw"]["pair"] == pair]
            keep += pool[:a.per_pair]
        bases = keep
    rows = []
    for b in bases:
        pair = its[f"{b}~clean~raw"]["pair"]
        lang = pair[:2]
        voice = f"member_k_pvcmix_{lang}"
        for arm, (pert, side) in ARMS.items():
            key = f"{b}~{pert}~{side}"
            if key not in out:
                continue
            rows.append({"id": f"{b}~{arm}", "base": b, "arm": arm, "pair": pair, "language": lang, "voice": voice, "item": key,
                             "text": out[key], "seed": seed_for(b, voice)})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} clips over {len(bases)} replies")


# -------------------------------------------------------------------------------------------------------------- GPU
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read16k(path):
    import soundfile as sf
    import torch
    import torchaudio
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        y = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000).numpy()
    return y


def done_ids(p):
    return {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if p.exists() else set()


def stage_tts(out, rows, manifest):
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    led = out / "tts.jsonl"
    have = done_ids(led)
    todo = [r for r in rows if r["id"] not in have and not r.get("from")]   # "from": the raw twin of a traced request
    if not todo:
        return
    (out / "wav").mkdir(exist_ok=True)
    model = OmniVoice.from_pretrained(manifest["models"]["tts"], device_map="cuda:0", dtype=torch.float16)
    rate = int(model.sampling_rate)
    with open(HERE / "voices.json") as _fh:
        V = json.load(_fh)["voices"]
    prompts = {}
    for vid in sorted({r["voice"] for r in todo}):
        root = Path(os.environ["RESEARCH_MANIFEST"]).parent / "code" if V[vid].get("root") == "code" else Path(manifest["data"]["voices"])
        path = root / V[vid]["file"]
        if sha(path) != V[vid]["sha256"]:
            raise SystemExit(f"voice {vid}: digest differs from voices.json")
        prompts[vid] = model.create_voice_clone_prompt(ref_audio=str(path), ref_text=V[vid]["text"])
    with open(led, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo):
            torch.manual_seed(r["seed"]); np.random.seed(r["seed"]); random.seed(r["seed"])
            t0 = time.time()
            info = {}
            try:
                extra = {"duration": r["duration"]} if r.get("duration") else {}
                if r.get("traced"):                                 # the waveform before the package's post-processing too
                    from eval.experiments.prosody_research.job import (
                        generation_config,
                        traced_generate,
                    )
                    wav, raw, facts = traced_generate(model, r["text"], r["language"], prompts[r["voice"]], generation_config({}),
                                                      duration=r.get("duration"))
                    wav = wav.reshape(-1)
                    info = {"frames": facts["frames"], "raw_seconds": round(raw.size / rate, 3),
                                "raw_rms": round(float(np.sqrt(np.mean(raw ** 2))) if raw.size else 0.0, 5)}
                    if raw.size and np.isfinite(raw).all():
                        sf.write(out / "wav" / f"{(r['id'] + '@raw').replace('/', '_')}.wav", raw, rate)
                else:
                    wav = np.asarray(model.generate(text=r["text"], language=r["language"], voice_clone_prompt=prompts[r["voice"]],
                                                    **extra)[0], dtype=np.float32).reshape(-1)
                err = None if wav.size and np.isfinite(wav).all() else "empty or non-finite"
            except Exception as e:                                  # one bad text must not stop the table  # noqa: BLE001 - broad catch kept as in the run
                wav, err = np.zeros(0, dtype=np.float32), f"{type(e).__name__}: {e}"
            if err is None:
                sf.write(out / "wav" / f"{r['id'].replace('/', '_')}.wav", wav, rate)
            rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
            f.write(json.dumps(dict(id=r["id"], seconds=round(wav.size / rate, 3), gen_seconds=round(time.time() - t0, 3),
                                    rms=round(rms, 5), error=err, **info), sort_keys=True) + "\n")
            f.flush()
            if n % 100 == 0:
                print(json.dumps({"stage": "tts", "done": n, "of": len(todo)}), flush=True)
    del model
    torch.cuda.empty_cache()


def stage_judge(out, rows, manifest):
    led = out / "judge.jsonl"
    have = done_ids(led)
    tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
    wav_of = lambda r: out / "wav" / f"{r['id'].replace('/', '_')}.wav"
    todo = [r for r in rows if r["id"] not in have and ((r["id"] in tts and tts[r["id"]].get("error") is None)
                                                        or (r.get("from") and wav_of(r).exists()))]
    if not todo:
        return
    d = manifest["models"]["judge"]
    sys.path.insert(0, d)
    from indic_transcribe import IndicTranscribe
    from long_form import transcribe_long
    asr = IndicTranscribe.from_pretrained(d, device="cuda")
    with open(led, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo):
            wav = read16k(out / "wav" / f"{r['id'].replace('/', '_')}.wav")
            text = transcribe_long(asr, wav, lang=r["language"], mode="native") if len(wav) > 40 * 16000 else \
                asr.transcribe(wav, lang=r["language"], mode="native")
            f.write(json.dumps({"id": r["id"], "text": text.strip()}, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            if n % 200 == 0:
                print(json.dumps({"stage": "judge", "done": n, "of": len(todo)}), flush=True)


def run(a):
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(a.table if Path(a.table).is_absolute() else Path(os.environ["RESEARCH_MANIFEST"]).parent / "code" / a.table)
    for st in a.stages.split(","):
        t0 = time.time()
        {"tts": stage_tts, "judge": stage_judge}[st](out, rows, manifest)
        print(json.dumps({"stage": st, "seconds": round(time.time() - t0, 1)}), flush=True)


def pipeline(a):
    """tts in the Part 2 env (omnivoice), judge in the eval env (indic_transcribe): each stage as a subprocess"""
    import subprocess
    m = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())["models"]
    for st, py in (("tts", m["env_omni"]), ("judge", m["env_eval"])):
        r = subprocess.run([py, "-u", "-m", "eval.experiments.input_robustness.audio", "run", "--table", a.table, "--out", a.out,
                            "--stages", st], check=False)
        if r.returncode:
            raise SystemExit(f"stage {st} failed ({r.returncode})")


# ------------------------------------------------------------------------------------------------------------- score
def boot_ci(diffs, n=2000, seed=4):
    rng = np.random.default_rng(seed)
    x = np.asarray(diffs, dtype=float)
    if not len(x):
        return (float("nan"),) * 3
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(a):
    from eval.runner.score import Judge
    from shared.paths import EVAL_DATA
    J = Judge()
    rows = read_jsonl(a.table)
    run_dir = Path(a.run)
    tts = {r["id"]: r for r in read_jsonl(run_dir / "tts.jsonl")}
    heard = {r["id"]: r["text"] for r in read_jsonl(run_dir / "judge.jsonl")}
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        gold = {json.loads(l)["id"]: json.loads(l) for l in _fh}
    per = {}
    for r in rows:
        g = gold.get(r["base"], {"facts": []})                     # malformed inputs have no gold facts
        h = heard.get(r["id"])
        t = tts.get(r["id"], {})
        rec = {"arm": r["arm"], "base": r["base"], "pair": r["pair"], "failed": h is None, "seconds": t.get("seconds"),
                   "error": t.get("error"), "text_in": r["text"]}
        if h is not None:
            oks = []
            for f in g["facts"]:
                acc, bad = J.strict(f, r["text"])
                text_ok = acc and not bad
                oks.append(J.heard(f, h) or (text_ok and bool(J.value(f, h, digits=True))))
            rec.update(facts=len(oks), heard=sum(oks), text=h)
        per[r["id"]] = rec
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    lines = ["| arm | clips | failed | facts heard | vs clean (paired, 95% CI) | seconds vs clean |", "|---|---|---|---|---|---|"]
    for arm in arms:
        recs = [v for v in per.values() if v["arm"] == arm]
        if not recs:
            continue
        ok = [v for v in recs if not v["failed"]]
        rate = sum(v["heard"] for v in ok) / max(sum(v["facts"] for v in ok), 1)
        diffs, dur = [], []
        for v in ok:
            c = per.get(f"{v['base']}~clean")
            if c and not c["failed"] and v["facts"]:
                diffs.append(v["heard"] / v["facts"] - c["heard"] / c["facts"])
            if c and not c["failed"] and c["seconds"]:
                dur.append(v["seconds"] / c["seconds"])
        m, lo, hi = boot_ci(diffs)
        lines.append(f"| {arm} | {len(recs)} | {sum(v['failed'] for v in recs)} | {100 * rate:.1f} | "
                     f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {np.median(dur) if dur else float('nan'):.3f} |")
    md = "\n".join(lines)
    (run_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    with open(run_dir / "per_clip.json", "w", encoding="utf-8") as _fh:
        json.dump(per, _fh, ensure_ascii=False)
    print(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table"); t.add_argument("--src", required=True); t.add_argument("--system", default="regex")
    t.add_argument("--per-pair", type=int, default=0); t.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("--table", required=True); r.add_argument("--out", required=True)
    r.add_argument("--stages", default="tts,judge")
    s = sub.add_parser("score"); s.add_argument("--table", required=True); s.add_argument("--run", required=True)
    q = sub.add_parser("pipeline"); q.add_argument("--table", required=True); q.add_argument("--out", required=True)
    a = p.parse_args()
    {"table": table, "run": run, "score": score, "pipeline": pipeline}[a.cmd](a)


if __name__ == "__main__":
    main()
