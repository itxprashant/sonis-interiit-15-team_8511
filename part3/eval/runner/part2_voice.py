"""Part 2's final system speaks the bench's texts (stage tts with TTS_VOICE=part2, eval/runner/audio.py). It runs in Part 2's Python
env with their code first on PYTHONPATH (eval/jobs/part2_voice.sh) and imports nothing of ours. Their folder is read, never written:
the converted-donor anchors must already be in their prompt set.

    part2_voice.py JOBS WAV_DIR RESULTS   JOBS = {"system": their systems_pilot.json entry, "jobs": [{key, text, lang, seed, enroll,
                                          enroll_text, anchor, anchor_text}]}; writes WAV_DIR/<key>.wav and RESULTS (resumable: a clip
                                          whose wav exists is skipped)
    part2_voice.py --check                imports their generation code and exits

Per clip as their train/eval/eval_cbt.py stage_gen does it: torch seeded with the clip's seed, then train.pilots.longform.long_generate
(a text over ~10 s cut into phrase chunks, chunk i seeded seed + i, joined with digital silence: the unjoined form their test-set
metrics use) over train.pilots.guide.quad_generate, the enrollment and the converted-donor anchor as separate references. The model:
their load_model_beta(ckpt, lora_beta), fp16.

Our side (our env, stdlib only): ``system_config`` reads a system's entry from their folder, ``run`` speaks a jobs file through
part2_voice.sh. Callers: the bench's tts stage (audio._tts_part2) and the end-term outputs (generate.py)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SH = Path(__file__).resolve().parents[1] / "jobs" / "part2_voice.sh"


def system_config(root, name: str) -> dict:
    """Part 2's system ``name`` as their train/pilots/systems_pilot.json declares it (``root`` = their folder, P2C; read only)"""
    return json.loads((Path(root) / "train" / "pilots" / "systems_pilot.json").read_text(encoding="utf-8"))["systems"][name]


def run(jobs_path, wav_dir, res_path) -> tuple[int, dict]:
    """Speak a jobs file through Part 2's system in its own env (part2_voice.sh -> ``main``, P2C / P2_PY / P2_W from the env)
    -> (exit code, results {clips: {key: {dur, chunks, generation_seconds}}, failed: {key: error}, sr, load_seconds})"""
    rc = subprocess.run(["bash", str(SH), str(jobs_path), str(wav_dir), str(res_path)], env=os.environ.copy(), check=False).returncode
    res = Path(res_path)
    return rc, (json.loads(res.read_text(encoding="utf-8")) if res.is_file() else {"clips": {}, "failed": {}})


def main(argv):
    from common import SR
    from train.pilots.guide import load_model_beta
    from train.pilots.longform import long_generate
    if argv[1:] == ["--check"]:
        print("part2 voice: imports ok"); return 0
    import numpy as np
    import soundfile as sf
    import torch
    jobs_path, wav_dir, res_path = map(Path, argv[1:4])
    spec = json.loads(jobs_path.read_text(encoding="utf-8"))
    s = spec["system"]; inf = s["infer"]
    assert inf["mode"] == "guide4" and s.get("longform"), "only the final system's decoding (guide4 + longform) is wired"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {"clips": {}, "failed": {}}
    todo = [j for j in spec["jobs"] if not (wav_dir / f"{j['key']}.wav").is_file() or j["key"] not in res["clips"]]
    print(f"part2 voice: {len(todo)} of {len(spec['jobs'])} clips to make; ckpt {s['ckpt']}, lora_beta {s['lora_beta']}, {inf}", flush=True)

    def dump():
        res["sr"] = SR
        res_path.write_text(json.dumps(res, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    if not todo:
        dump(); return 0
    t0 = time.time()
    model = load_model_beta(s["ckpt"], float(s["lora_beta"]))
    model.eval()
    res["load_seconds"] = round(time.time() - t0, 1)
    cache = {}

    def vcp(audio, text):
        if audio not in cache:
            cache[audio] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
        return cache[audio]
    wav_dir.mkdir(parents=True, exist_ok=True)
    for i, j in enumerate(todo):
        try:
            t = time.time()
            torch.manual_seed(j["seed"])
            wav, chunks = long_generate(model, j["text"], j["lang"], vcp(j["enroll"], j["enroll_text"]),
                                        vcp(j["anchor"], j["anchor_text"]) if float(inf["w_donor"]) else None, inf, j["seed"])
            a = np.asarray(wav, dtype=np.float32).reshape(-1)
            if a.size == 0 or not np.isfinite(a).all():
                raise ValueError("empty or non-finite audio")
            sf.write(wav_dir / f"{j['key']}.wav", a, SR)
            res["clips"][j["key"]] = {"dur": a.size / SR, "chunks": len(chunks), "generation_seconds": round(time.time() - t, 3)}
            res["failed"].pop(j["key"], None)
        except Exception as e:                           # one bad text must not lose the run  # noqa: BLE001 - the failure is recorded and the run goes on
            res["failed"][j["key"]] = f"{type(e).__name__}: {e}"
        if i % 25 == 0:
            print(f"  part2 voice {i + 1}/{len(todo)}", flush=True); dump()
    dump()
    print(f"part2 voice: {len(res['clips'])} clips, {len(res['failed'])} failed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
