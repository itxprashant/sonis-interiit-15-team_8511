"""Speaker similarity of finished clips to their voice's prompt as served, by Part 2's own measure.

    <Part 2 python> -m eval.experiments.prosody_research.speaker_check embed --runs RUN [RUN ...] --out {out}   # GPU job
    python -m eval.experiments.prosody_research.speaker_check table <speaker.jsonl> [--base A]                   # CPU

``embed``: ECAPA-TDNN (speechbrain ``spkrec-ecapa-voxceleb``, the model Part 2's verify step thresholds at 0.5), run in
the Part 2 environment inside an allocation, over the clips of finished runs of this study. For every clip the cosine
between its embedding and the embedding of its voice's prompt audio as Part 2 serves it; for an edited prompt the cosine
between the edited audio and the served audio, and every clip of that voice is also compared with the edited audio (a
reference without pauses). Loading and level are Part 2's (16 kHz, peak 0.9).
``--enrollment VOICE=OTHER`` adds the cosine to another pinned voice file: for the Part 2 speaker the enrollment alone
(``member_k_pvcmix_ta=member_k_zeroshot``), which is the reference Part 2's verify step uses.

``table``: per voice and arm the mean similarity, the clips under Part 2's 0.5 bar, and the paired difference to the
base arm (repeats averaged within a reply, bootstrap over replies).

A diagnostic. A speaker embedding cannot say that a listener hears the same person.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
from pathlib import Path

import numpy as np

ECAPA_BAR = 0.5
SINGLE = ("fact", "control")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------------------- embed
def embed(a):
    import librosa
    import torch
    import torch.nn.functional as F
    from speechbrain.inference.speaker import EncoderClassifier
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    workspace = Path(manifest["remote_workspace"]).resolve()
    if not a.out.resolve().is_relative_to(workspace):
        raise SystemExit("outputs must stay inside the study's own workspace")
    a.out.mkdir(parents=True, exist_ok=True)
    source = str(Path(manifest["models"]["tts"]).parent / "spkrec-ecapa-voxceleb")
    cache = Path(os.environ["XDG_CACHE_HOME"]) / "ecapa"            # the job's own cache folder, inside the workspace
    cache.mkdir(parents=True, exist_ok=True)
    ecapa = EncoderClassifier.from_hparams(source=source, savedir=str(cache), overrides={"pretrained_path": source}, run_opts={"device": "cuda"})

    def vector(path):
        wave = librosa.load(str(path), sr=16000)[0]
        wave = wave / (np.max(np.abs(wave)) + 1e-7) * 0.9
        with torch.inference_mode():
            return F.normalize(ecapa.encode_batch(torch.tensor(wave)[None].to("cuda")).squeeze(), dim=-1)

    from eval.experiments.prosody_research import design as D
    enrollment = {}
    for pair in a.enrollment or []:
        voice, other = pair.split("=")
        enrollment[voice] = vector(Path(manifest["data"]["voices"]) / D.voices()[other]["file"])
    rows, prompts = [], []
    for run in a.runs:
        out = workspace / "runs" / run / "out"
        bind = json.loads((out / "bind.json").read_text(encoding="utf-8"))
        served = {v: vector(info["path"]) for v, info in bind["voices"].items() if "path" in info}
        edited = {}                                                 # voice -> the embedding of its edited prompt audio
        for key, info in sorted(bind["voices"].items()):
            if info.get("edit"):
                edited[info["of"]] = vector(out / "prompts" / f"{key}.flac")
                prompts.append({"run": run, "prompt": key, "of": info["of"], "similarity": float(edited[info["of"]] @ served[info["of"]])})
        requests = [r for r in read_jsonl(out / "requests.jsonl") if r["kind"] == "reply"
                    and (not a.arms or r["arm"] in a.arms) and (not a.voices or r["voice"] in a.voices)]
        todo = sorted(requests, key=lambda r: bool(r.get("same_as")))      # a request that is another's clip takes that clip's figures
        kinds = {c["id"]: c["kind"] for c in json.loads((out / "cases.json").read_text(encoding="utf-8")).values()}
        vectors = {}
        for n, r in enumerate(todo):
            audio = r.get("same_as") or r["id"]
            if audio not in vectors:
                vectors[audio] = vector(out / "wav" / f"{audio}.wav")
            clip = vectors[audio]
            row = {"run": run, "id": r["id"], "voice": r["voice"], "arm": r["arm"], "case": r["case"], "rep": r["rep"], "kind": kinds[r["case"]],
                       "similarity": round(float(clip @ served[r["voice"]]), 5)}
            if r.get("same_as"):
                row["same_as"] = r["same_as"]
            if r["voice"] in enrollment:
                row["similarity_enrollment"] = round(float(clip @ enrollment[r["voice"]]), 5)
            if r["voice"] in edited:
                row["similarity_edited"] = round(float(clip @ edited[r["voice"]]), 5)
            rows.append(row)
            if n % 200 == 0:
                print(json.dumps({"run": run, "done": n, "of": len(todo)}), flush=True)
    (a.out / "speaker.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    (a.out / "speaker_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    report = {"runs": a.runs, "clips": len(rows), "prompts": len(prompts), "model": source, "job_id": os.environ.get("JOB_ID"), "enrollment": a.enrollment or [],
                  "hostname": socket.gethostname(), "python": sys.executable, "measure": "ECAPA cosine to the prompt audio as served"}
    (a.out / "report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


# ------------------------------------------------------------------------------------------------------------- table
def summary(rows, base="A", kinds=SINGLE, field="similarity") -> list[dict]:
    """Per (run, voice, arm): clips, mean similarity, clips under Part 2's bar, and the paired difference to ``base``."""
    from eval.experiments.prosody_research.measure import bootstrap
    out = []
    for run, voice in sorted({(r["run"], r["voice"]) for r in rows}):
        mine = [r for r in rows if (r["run"], r["voice"]) == (run, voice) and r["kind"] in kinds and field in r]
        by = {}
        for r in mine:
            by.setdefault(r["arm"], {}).setdefault(r["case"], {})[r["rep"]] = r[field]
        for arm in sorted(by):
            vals = [s for reps in by[arm].values() for s in reps.values()]
            row = {"run": run, "voice": voice, "arm": arm, "clips": len(vals), "mean": round(statistics.fmean(vals), 4), "under_bar": sum(v < ECAPA_BAR for v in vals)}
            if arm != base and base in by:
                diffs = []
                for case in sorted(set(by[arm]) & set(by[base])):
                    reps = sorted(set(by[arm][case]) & set(by[base][case]))
                    if reps:
                        diffs.append(statistics.fmean(by[arm][case][k] - by[base][case][k] for k in reps))
                row["difference"] = bootstrap(diffs, f"speaker|{field}|{run}|{voice}|{arm}|{base}")
            out.append(row)
    return out


REFERENCE = {"similarity": "the served prompt", "similarity_enrollment": "the enrollment alone",
                 "similarity_edited": "the prompt with its pauses cut short"}


def table(rows, base="A", kinds=SINGLE, field="similarity") -> str:
    to = REFERENCE[field]
    lines = [f"| run | voice | arm | clips | mean similarity to {to} | clips under {ECAPA_BAR} | arm − {base}, per reply |", "|---|---|---|---:|---:|---:|---|"]
    for r in summary(rows, base, kinds, field):
        d = r.get("difference")
        cell = f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" if d and d.get("n") else "–"
        lines.append(f"| {r['run']} | {r['voice']} | {r['arm']} | {r['clips']} | {r['mean']:.4f} | {r['under_bar']} | {cell} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--arms", nargs="*")
    e.add_argument("--voices", nargs="*")
    e.add_argument("--enrollment", nargs="*", help="VOICE=OTHER: also compare a voice's clips with another pinned voice file")
    t = sub.add_parser("table")
    t.add_argument("speaker", type=Path)
    t.add_argument("--base", default="A")
    t.add_argument("--all-lengths", action="store_true", help="include the 15-25 s and over-length messages")
    a = p.parse_args()
    if a.cmd == "embed":
        return embed(a)
    rows = read_jsonl(a.speaker)
    kinds = SINGLE + ("medium", "long") if a.all_lengths else SINGLE
    for field in REFERENCE:
        if any(field in r for r in rows):
            print(table(rows, a.base, kinds, field))
    prompts = a.speaker.with_name("speaker_prompts.json")
    if prompts.exists():
        for row in json.loads(prompts.read_text(encoding="utf-8")):
            print(f"{row['prompt']}: similarity of the edited prompt audio to the served one {row['similarity']:.4f}")


if __name__ == "__main__":
    main()
