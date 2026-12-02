"""Rescore a finished bench run against the current eval gold, in a copy: python -m eval.experiments.gold_rescore.rescore <src> <dst>"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from shared import jsonl
from shared.paths import EVAL_DATA

REWRITTEN = {"rows", "joined.jsonl", "REPORT.md"}  # what the score stage writes: never carried over


def copy_run(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=False)
    for p in src.iterdir():
        if p.name in REWRITTEN: continue
        if p.is_dir(): (dst / p.name).symlink_to(p.resolve())          # wav/, part4*/: read only, linked
        else: shutil.copy2(p, dst / p.name)


def spoken(src: Path) -> list[str]:
    """the systems the run sent to the voice: tts.json's record, else (runs older than that record) the systems with a heard
    reply score in the run's own rows; never the default list, which would score systems that were not spoken"""
    tts = src / "tts.json"
    if tts.exists() and json.loads(tts.read_text(encoding="utf-8")).get("audio"):
        return sorted(json.loads(tts.read_text(encoding="utf-8"))["audio"])
    rows = src / "rows" / "replies.csv"
    if not rows.exists(): return []
    with rows.open(encoding="utf-8") as f:
        return sorted({r["system"] for r in csv.DictReader(f) if (r.get("reply_core_native") or "").strip()})


def regold(dst: Path, keep_oracle: bool) -> dict:
    """keep_oracle: the run spoke the gold text, so the oracle row keeps the text its audio was made from (the old gold text)
    and is scored against the new facts; a new gold text was never spoken and has no audio"""
    doc = json.loads((dst / "items.json").read_text(encoding="utf-8"))
    gold = {r["id"]: r for r in jsonl.read(EVAL_DATA / doc["set"] / "final.jsonl")}
    changed = 0
    for it in doc["items"]:
        r = gold[it["id"]]
        assert r["text"] == it["text"], f"{it['id']}: the reply text changed"
        new = {"facts": r["facts"], "others": r["others"], "names": r["names"], "flags": r.get("flags", []),
                   "oracle": it["oracle"] if keep_oracle else r["normalised"]}
        changed += any(it.get(k) != v for k, v in new.items())
        it.update(new)
    (dst / "items.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return {"set": doc["set"], "split": doc["split"], "n": len(doc["items"]), "changed": changed}


def sanitize_of(src: Path) -> str:
    for m in sorted(src.glob("meta_*@e2e.json")):
        s = json.loads(m.read_text(encoding="utf-8")).get("settings") or {}
        if "sanitize" in s: return "1" if s["sanitize"] else "0"
    return "1"


def main(src: str, dst: str):
    src, dst = Path(src), Path(dst)
    copy_run(src, dst)
    audio = spoken(src)
    info = regold(dst, keep_oracle="oracle" in audio)
    env = dict(os.environ, OUT_DIR=str(dst), SET=info["set"], SPLIT=info["split"], SANITIZE=sanitize_of(src))
    env.pop("AUDIO", None)
    if audio: env["AUDIO"] = "+".join(audio)
    print(f"{src.name}: {info['n']} items, gold changed on {info['changed']}; SANITIZE={env['SANITIZE']}; spoken {audio or 'none'}", flush=True)
    subprocess.run([sys.executable, "-m", "eval.runner.bench", "score"], env=env, check=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
