"""A second, independent recogniser over the clips that hold a spelled code (fifth stage, step 2).

    <Part 2 python> -m eval.experiments.prosody_research.second_asr transcribe --runs RUN [RUN ...] --out {out}   # GPU job
    python -m eval.experiments.prosody_research.second_asr table outputs/prosody_research <whisper.jsonl>         # CPU

``transcribe``: Whisper large-v3 (the recogniser Part 2's verify step uses, loaded as Part 2 loads it, in Part 2's
environment inside an allocation) over every clip of the named runs whose reply holds a code. One line per clip with
the raw transcript; nothing is scored there.

``table``: every (clip, code) read by both recognisers. Indic-Transcribe writes names in Tamil or Devanagari; Whisper
writes digits and Latin letters as often as names, so its transcript is first spread out (``TN22`` -> ``T N 2 2``) and
then read by the same matcher. Agreement between two recognisers is not truth: a person writing down the code heard
(``code_sheet.py``) is the check that counts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
from pathlib import Path

MODEL = "whisper-large-v3"
CODES = ("ID", "PHONE")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# -------------------------------------------------------------------------------------------------------- transcribe
def transcribe(a):
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    workspace = Path(manifest["remote_workspace"]).resolve()
    if not a.out.resolve().is_relative_to(workspace):
        raise SystemExit("outputs must stay inside the study's own workspace")
    a.out.mkdir(parents=True, exist_ok=True)
    source = str(Path(manifest["models"]["tts"]).parent / MODEL)
    processor = WhisperProcessor.from_pretrained(source)
    model = WhisperForConditionalGeneration.from_pretrained(source, dtype=torch.float16).to("cuda").eval()
    done = {r["key"] for r in read_jsonl(a.out / "whisper.jsonl")} if (a.out / "whisper.jsonl").exists() else set()
    total = 0
    with torch.inference_mode(), open(a.out / "whisper.jsonl", "a", encoding="utf-8") as sink:
        for run in a.runs:
            out = workspace / "runs" / run / "out"
            cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
            singles = [c for c in cases.values() if c["kind"] == "fact"]
            coded = {cid for cid, c in cases.items() if any(f["cls"] in CODES for f in c["facts"])
                     or (not c["facts"] and any(s["raw"] in c["raw"] and any(f["cls"] in CODES for f in s["facts"]) for s in singles))}
            todo = [r for r in read_jsonl(out / "requests.jsonl") if r["kind"] == "reply" and not r.get("same_as") and (a.all or r["case"] in coded)
                    and (not a.arms or r["arm"] in a.arms) and (not a.kinds or cases[r["case"]]["kind"] in a.kinds)]
            if a.limit:
                todo = todo[:a.limit]
            print(json.dumps({"run": run, "clips": len(todo)}), flush=True)
            for n, r in enumerate(todo):
                key = f"{run}/{r['id']}"
                if key in done:
                    continue
                wave = librosa.load(str(out / "wav" / f"{r['id']}.wav"), sr=16000)[0]
                features = processor(wave, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
                ids = model.generate(input_features=features, language=r["language"], task="transcribe", max_new_tokens=220)
                text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
                sink.write(json.dumps({"key": key, "run": run, "id": r["id"], "language": r["language"], "seconds": round(wave.size / 16000, 2), "text": text},
                                      ensure_ascii=False, sort_keys=True) + "\n")
                sink.flush()
                total += 1
                if n % 100 == 0:
                    print(json.dumps({"run": run, "done": n, "of": len(todo)}), flush=True)
    report = {"runs": a.runs, "clips": total, "model": source, "job_id": os.environ.get("JOB_ID"), "hostname": socket.gethostname(), "python": sys.executable,
                  "settings": "language of the request, task transcribe, max_new_tokens 220, fp16; a clip longer than 30 s is cut by the model's window"}
    (a.out / "report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


# ------------------------------------------------------------------------------------------------------------- table
def spread(text: str) -> str:
    """Whisper's digits and Latin letter runs as separate symbols: ``TN22CK4071`` -> ``T N 2 2 C K 4 0 7 1``; a run of
    capitals of up to six letters is spelled out, an ordinary word is left as it is. An ending written straight onto
    a code (``4521க்கு``) is set apart from it."""
    def one(m):
        tok = m.group(0)
        if any(c.isdigit() for c in tok) or (tok.isupper() and len(tok) <= 6):
            return " ".join(tok)
        return tok
    text = re.sub(r"([A-Za-z0-9])(?=[^\x00-\x7f])", r"\1 ", text.replace("-", " "))
    return re.sub(r"[A-Za-z0-9]+", one, text)


def table(a):
    from eval.experiments.prosody_research import code_time as C
    from eval.experiments.prosody_research import secondary as S
    from eval.experiments.prosody_research import transcript as T
    from eval.experiments.prosody_research.measure import Run
    second = {r["key"]: r["text"] for path in a.whisper for r in read_jsonl(path)}
    rows = []
    for run_name in sorted({k.split("/")[0] for k in second}):
        run = Run(Path(a.root) / "runs" / run_name / "out")
        for rid, req in run.requests.items():
            key = f"{run_name}/{rid}"
            if key not in second or rid not in run.asr:
                continue
            case = run.cases[req["case"]]
            for g in C.code_groups(case, S.facts_of(run, req["case"])):
                ending = S.ending_on_code(case, g["chars"])
                first = T.code_heard(g["chars"], run.asr[rid]["text"], ending=ending, split=True)
                other = T.code_heard(g["chars"], spread(second[key]), ending=ending, split=True)
                unit = C.unit_of(run, rid, case, g["tokens"])
                rows.append({"run": run_name, "id": rid, "voice": req["voice"], "lang": case["pair"][:2], "arm": req["arm"], "case": req["case"], "chars": g["chars"],
                                 "doubled": any(x == y for x, y in zip(g["chars"], g["chars"][1:])), "plan": bool(unit and unit["plan"]),
                                 "first": first["exact"], "second": other["exact"], "first_heard": first["heard"], "second_heard": other["heard"],
                                 "second_text": second[key]})
    if a.write:
        import csv
        with open(a.write, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    lines = [f"# Two recognisers on {len(rows)} (clip, code) pairs", "",
             "| language | both exact | only Indic-Transcribe | only Whisper | neither | agreement |", "|---|---:|---:|---:|---:|---:|"]
    for lang in sorted({r["lang"] for r in rows}):
        rs = [r for r in rows if r["lang"] == lang]
        n = lambda f, s, rs=rs: sum(r["first"] == f and r["second"] == s for r in rs)
        lines.append(f"| {lang} | {n(True, True)} | {n(True, False)} | {n(False, True)} | {n(False, False)} | {(n(True, True) + n(False, False)) / len(rs):.2f} |")
    lines += ["", "| language | code | clips | exact by Indic-Transcribe | exact by Whisper | both | neither |", "|---|---|---:|---:|---:|---:|---:|"]
    for lang, chars in sorted({(r["lang"], r["chars"]) for r in rows}):
        rs = [r for r in rows if (r["lang"], r["chars"]) == (lang, chars)]
        lines.append(f"| {lang} | `{chars}` | {len(rs)} | {sum(r['first'] for r in rs)} | {sum(r['second'] for r in rs)} | "
                     f"{sum(r['first'] and r['second'] for r in rs)} | {sum(not r['first'] and not r['second'] for r in rs)} |")
    print("\n".join(lines))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--arms", nargs="*")
    t.add_argument("--kinds", nargs="*", help="reply kinds to transcribe (fact, medium, long); all when omitted")
    t.add_argument("--limit", type=int, help="at most this many clips per run (a smoke test)")
    t.add_argument("--all", action="store_true", help="every reply clip, not only replies that hold a code (L1: facts heard under both recognisers)")
    b = sub.add_parser("table")
    b.add_argument("root", type=Path)
    b.add_argument("whisper", nargs="+", type=Path)
    b.add_argument("--write", type=Path)
    a = p.parse_args()
    return transcribe(a) if a.cmd == "transcribe" else table(a)


if __name__ == "__main__":
    main()
