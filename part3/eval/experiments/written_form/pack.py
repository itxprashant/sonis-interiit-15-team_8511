"""Blinded A/B listening packs (CPU), from pulled runs. Nothing here is scored by a machine.

    python -m eval.experiments.written_form.pack e1 --runs wf_e1_a --voice member_k_pvcmix --n 25

For each pair: ``n`` E1 replies (seed 4), the rep-0 clips of arms L and N in one voice, A/B order drawn per reply.
Writes ``outputs/written_form/packs/e1_<pair>/`` (``index.html`` + wav files named by a code) and the private key
``outputs/written_form/packs/key_e1_<pair>.json`` (keep it away from listeners). The page asks, per reply: which version
says the English words the way an Indian English speaker would (A / B / no difference), and the word that sounded
wrong; playback speed is fixed and each clip has a play counter. Answers download as JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

from shared.paths import outputs_for
from shared.rng import rng_for, seeded_take

RUNS = outputs_for("written_form") / "runs"
PACKS = outputs_for("written_form") / "packs"
HERE = Path(__file__).resolve().parent

PAGE = """<!doctype html><meta charset="utf-8"><title>Listening test __NAME__</title>
<style>body{font-family:sans-serif;max-width:900px;margin:2em auto}div.item{border:1px solid #ccc;padding:1em;margin:1em 0}
.text{color:#444;margin:.5em 0}label{margin-right:1.5em}</style>
<h2>Listening test __NAME__</h2>
<p>Each reply is spoken twice (A and B), by the same voice. Listen to both at normal speed, as many times as you need.
Then answer: <b>which version says the English words the way an Indian English speaker would?</b> Choose "no difference" if
you cannot tell. If one version says an English word wrongly, write that word. Work alone; do not share notes.</p>
<p>Your name: <input id="who"> &nbsp; Languages you speak natively: <input id="native"></p>
__ITEMS__
<button onclick="save()">Download answers</button>
<script>
const plays={};
document.querySelectorAll('audio').forEach(a=>{a.playbackRate=1;a.addEventListener('ratechange',()=>{a.playbackRate=1});
 a.addEventListener('play',()=>{plays[a.dataset.k]=(plays[a.dataset.k]||0)+1})});
function save(){const out={test:'__NAME__',who:document.getElementById('who').value,native:document.getElementById('native').value,
 exported_at:new Date().toISOString(),answers:[]};
 document.querySelectorAll('div.item').forEach(d=>{const c=d.dataset.code;const ch=d.querySelector('input[type=radio]:checked');
  out.answers.push({code:c,choice:ch?ch.value:null,word:d.querySelector('input.word').value,playsA:plays[c+'A']||0,playsB:plays[c+'B']||0})});
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});const u=URL.createObjectURL(b);
 const l=document.createElement('a');l.href=u;l.download='answers___NAME__.json';l.click()}
</script>"""

ITEM = """<div class="item" data-code="__CODE__"><div class="text">__N__. __TEXT__</div>
A <audio controls preload="none" data-k="__CODE__A" src="__CODE___A.wav"></audio>
B <audio controls preload="none" data-k="__CODE__B" src="__CODE___B.wav"></audio><br>
<label><input type="radio" name="q__CODE__" value="A">A</label><label><input type="radio" name="q__CODE__" value="B">B</label>
<label><input type="radio" name="q__CODE__" value="same">no difference</label>
Word said wrongly: <input class="word" size="20"></div>"""


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def e1(a):
    if a.cmd == "c1":
        replies = {r["id"]: r for r in read_jsonl(HERE / "inputs" / "replies_c1.jsonl")}
        other, prefix = "X", "c1"
    else:
        replies = {r["id"]: r for r in read_jsonl(HERE / "inputs" / "replies.jsonl") if r["set"] == "e1"}
        other, prefix = "N", "e1"
    clips = {}
    for rid in a.runs:
        out = RUNS / rid / "out"
        tts = {r["id"]: r for r in read_jsonl(out / "tts.jsonl")}
        for q in read_jsonl(out / "requests.jsonl"):
            if q["voice"].startswith(a.voice + "_") and q["rep"] == 0 and tts.get(q["id"], {}).get("error") is None and q["id"] in tts:
                clips[(q["reply"], q["arm"])] = out / "wav" / f"{q['id']}.wav"
    for pair in ("hi-en", "ta-en"):
        pool = [{"id": r} for r in replies if replies[r]["pair"] == pair and (r, "L") in clips and (r, other) in clips]
        pick = [x["id"] for x in seeded_take(pool, a.n, rng_for("written_form", f"pack_{prefix}", pair))]
        rng = rng_for("written_form", f"pack_{prefix}_order", pair)
        name = f"{prefix}_{pair}"
        folder = PACKS / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        items, key = [], []
        for n, rid in enumerate(pick, 1):
            code = hashlib.sha1(f"{name}|{rid}".encode()).hexdigest()[:8]
            first = rng.random() < 0.5
            order = ("L", other) if first else (other, "L")
            for side, arm in zip("AB", order):
                shutil.copy(clips[(rid, arm)], folder / f"{code}_{side}.wav")
            items.append(ITEM.replace("__CODE__", code).replace("__N__", str(n)).replace("__TEXT__", html.escape(replies[rid]["raw"])))
            key.append({"code": code, "reply": rid, "A": order[0], "B": order[1], "voice": a.voice})
        (folder / "index.html").write_text(PAGE.replace("__NAME__", name).replace("__ITEMS__", "\n".join(items)), encoding="utf-8")
        (PACKS / f"key_{name}.json").write_text(json.dumps({"pack": name, "runs": a.runs, "items": key}, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"pack": str(folder), "items": len(key)}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("e1", "c1"):
        e = sub.add_parser(cmd)
        e.add_argument("--runs", nargs="+", required=True)
        e.add_argument("--voice", default="member_k_pvcmix")
        e.add_argument("--n", type=int, default=25)
    a = p.parse_args(argv)
    e1(a)


if __name__ == "__main__":
    main()
