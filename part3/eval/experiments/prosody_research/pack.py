"""A blinded A/B listening pack from a pulled run, and its scorer.

    python -m eval.experiments.prosody_research.pack build <run out> --name ta_01 --left A --right C \
        --voice member_k_pvcmix_ta --rep 0 --dest outputs/prosody_research/packs --note "what is compared"
    python -m eval.experiments.prosody_research.pack score <pack dir> answers1.json answers2.json

``build`` writes
  <dest>/<name>/public/index.html + audio/<code>.wav   what a listener gets: whole replies, two versions each, in a
                                                       random order with random sides; the text stays hidden until the
                                                       heard fact and the three judgements are entered
  <dest>/<name>/private/key.json                       which code is which arm (never leaves the team)

Per reply the page asks, in this order: what was heard for the fact (written, per version), which version is more
fluent, which has the better pause timing, whether each stays one speaker, and whether a clip cannot be rated. Ties
are an answer. Replies whose two arms are one identical clip are left out. The pack's name is shown to the listener,
so it should say nothing about the comparison (``--note`` goes into the private key). The voice is a team member's:
the pack is private, not for publication. ``score`` reports paired preferences per reply with a bootstrap interval; with no
answers there is nothing to claim.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research.measure import Run, bootstrap
from shared.rng import rng_for

QUESTIONS = {"fluent": "Which version sounds more like a fluent bilingual speaker?",
                 "pauses": "Which version pauses in better places (pauses where a speaker would pause, none where not)?"}


def blind(pack: str, clip: str) -> str:
    return hashlib.sha256(f"4|prosody-pack|{pack}|{clip}".encode()).hexdigest()[:10]


def trials(run: Run, pack: str, left: str, right: str, voice: str, rep: int, kinds=("fact", "control")) -> list[dict]:
    by = {(r["case"], r["arm"]): r for r in run.requests.values() if r["kind"] == "reply" and r["voice"] == voice and r["rep"] == rep}
    out = []
    for case_id, case in sorted(run.cases.items()):
        if case["kind"] not in kinds or (case_id, left) not in by or (case_id, right) not in by:
            continue
        a, b = run.source(by[(case_id, left)]["id"]), run.source(by[(case_id, right)]["id"])
        sha_a, sha_b = run.tts.get(a, {}).get("wav_sha256"), run.tts.get(b, {}).get("wav_sha256")
        if a == b or (sha_a and sha_a == sha_b):
            continue                                               # one identical clip (or two identical waveforms): nothing to compare
        rng = rng_for("prosody_pack", pack, case_id)
        first, second = ((left, a), (right, b)) if rng.random() < 0.5 else ((right, b), (left, a))
        out.append({"trial": case_id, "raw": case["raw"], "facts": [f["surface"] for f in case["facts"]],
                        "versions": [{"code": blind(pack, first[1]), "arm": first[0], "clip": first[1]},
                                  {"code": blind(pack, second[1]), "arm": second[0], "clip": second[1]}]})
    rng_for("prosody_pack", pack, "order").shuffle(out)
    return out


PAGE = """<!doctype html><meta charset="utf-8"><title>Listening pack __PACK__</title>
<style>body{font-family:sans-serif;max-width:52em;margin:1.5em auto;line-height:1.45}fieldset{margin:1.2em 0;padding:.8em 1em}
legend{font-weight:bold}label{margin-right:1.2em}.text{background:#f4f4f4;padding:.5em;white-space:pre-wrap}.v{margin:.4em 0}
input[type=text]{width:30em}small{color:#555}</style>
<h2>Listening pack __PACK__</h2>
<p>Each item is one reply spoken twice. Listen to both versions once (replay only after a playback problem). Then answer
in the order shown. The text appears only after your answers are in. "No difference" is a valid answer. Private: please
do not share the audio.</p>
<p>Your initials <input id="who" type="text" style="width:8em"> Native language <input id="native" type="text" style="width:10em"></p>
<div id="items"></div>
<p><button onclick="save()">Download my answers</button> <small id="left"></small></p>
<script>
const TRIALS = __TRIALS__, Q = __QUESTIONS__, plays = {};
const el = (t, a, ...kids) => { const e = document.createElement(t); Object.assign(e, a || {}); kids.forEach(k => e.append(k)); return e; };
function radio(name, value, text) { const l = el('label'); l.append(el('input', {type: 'radio', name, value}), ' ' + text); return l; }
TRIALS.forEach((t, n) => {
  const box = el('fieldset', {id: 'item' + n}, el('legend', {}, 'Item ' + (n + 1) + ' of ' + TRIALS.length));
  t.versions.forEach((v, k) => {
    const audio = el('audio', {controls: true, preload: 'none', src: 'audio/' + v + '.wav'});
    audio.addEventListener('play', () => { plays[v] = (plays[v] || 0) + 1; });
    box.append(el('div', {className: 'v'}, 'Version ' + (k + 1) + ' ', audio, ' ', el('a', {href: 'audio/' + v + '.wav', download: v + '.wav'}, 'download')));
  });
  if (t.facts) box.append(el('p', {}, 'Write the amount, date, time or number you heard, as words, for each version (leave empty if there was none):'),
    el('div', {}, 'Version 1 ', el('input', {type: 'text', id: 'heard' + n + '_0'})), el('div', {}, 'Version 2 ', el('input', {type: 'text', id: 'heard' + n + '_1'})));
  Object.entries(Q).forEach(([key, text]) => box.append(el('p', {}, text), radio(key + n, '1', 'Version 1'), radio(key + n, '2', 'Version 2'), radio(key + n, 'same', 'No difference')));
  [0, 1].forEach(k => box.append(el('p', {}, 'Version ' + (k + 1) + ': does the voice stay the same person throughout?'), radio('same' + n + '_' + k, 'yes', 'Yes'), radio('same' + n + '_' + k, 'no', 'No')));
  box.append(el('p', {}, radio('rate' + n, 'ok', 'I could rate this item'), radio('rate' + n, 'no', 'I could not rate it (say why below)')));
  const text = el('div', {className: 'text', hidden: true}, t.raw);
  const show = el('button', {}, 'Show the text');
  show.onclick = () => { if (!answered(n)) { alert('Answer the questions above first.'); return; } text.hidden = false; };
  box.append(el('p', {}, show), text, el('p', {}, 'Comment ', el('input', {type: 'text', id: 'note' + n})));
  document.getElementById('items').append(box);
});
const pick = name => { const r = document.querySelector('input[name="' + name + '"]:checked'); return r ? r.value : null; };
function answered(n) { return Object.keys(Q).every(k => pick(k + n)) && pick('same' + n + '_0') && pick('same' + n + '_1'); }
function save() {
  const rows = TRIALS.map((t, n) => ({item: n, codes: t.versions, heard: [0, 1].map(k => (document.getElementById('heard' + n + '_' + k) || {}).value || ''),
    fluent: pick('fluent' + n), pauses: pick('pauses' + n), same_speaker: [pick('same' + n + '_0'), pick('same' + n + '_1')],
    ratable: pick('rate' + n), note: document.getElementById('note' + n).value}));
  const out = {pack: '__PACK__', who: document.getElementById('who').value, native: document.getElementById('native').value,
               exported_at: new Date().toISOString(), plays, answers: rows};
  const a = el('a', {href: URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'})), download: '__PACK___' + (out.who || 'answers') + '.json'});
  a.click();
}
</script>
"""


def build(a):
    run = Run(a.run)
    dest = Path(a.dest) / a.name
    made = trials(run, a.name, a.left, a.right, a.voice, a.rep, tuple(a.kinds.split(",")))
    if not made:
        raise SystemExit("no pair of different clips for these arms")
    (dest / "public" / "audio").mkdir(parents=True, exist_ok=True)
    (dest / "private").mkdir(parents=True, exist_ok=True)
    for t in made:
        for v in t["versions"]:
            shutil.copyfile(run.out / "wav" / f"{v['clip']}.wav", dest / "public" / "audio" / f"{v['code']}.wav")
    public = [{"raw": t["raw"], "facts": bool(t["facts"]), "versions": [v["code"] for v in t["versions"]]} for t in made]
    page = (PAGE.replace("__PACK__", html.escape(a.name)).replace("__TRIALS__", json.dumps(public, ensure_ascii=False))
            .replace("__QUESTIONS__", json.dumps(QUESTIONS)))
    (dest / "public" / "index.html").write_text(page, encoding="utf-8")
    key = {"pack": a.name, "run": str(run.out), "design": run.bind.get("design"), "git_sha": run.bind.get("git_sha"), "left": a.left, "right": a.right,
               "voice": a.voice, "rep": a.rep, "ratings": 0, "trials": made, "compares": a.note,
               "note": "private: maps blind codes to arms; the audio is a team member's cloned voice and is not for publication"}
    (dest / "private" / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pack": a.name, "trials": len(made), "public": str(dest / "public"), "private": str(dest / "private" / "key.json"), "ratings": 0}, indent=1))


def score(a):
    key = json.loads((Path(a.pack) / "private" / "key.json").read_text(encoding="utf-8"))
    arm_of = {v["code"]: v["arm"] for t in key["trials"] for v in t["versions"]}
    trial_of = {tuple(v["code"] for v in t["versions"]): t["trial"] for t in key["trials"]}
    per = {q: {} for q in QUESTIONS}
    listeners, unratable = set(), 0
    for path in a.answers:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc["pack"] != key["pack"]:
            raise SystemExit(f"{path}: answers of another pack")
        listeners.add(doc.get("who") or str(path))
        for row in doc["answers"]:
            if row.get("ratable") == "no":
                unratable += 1
                continue
            trial = trial_of[tuple(row["codes"])]
            for q in QUESTIONS:
                if row.get(q) is None:
                    continue
                value = 0.0 if row[q] == "same" else (1.0 if arm_of[row["codes"][int(row[q]) - 1]] == key["right"] else -1.0)
                per[q].setdefault(trial, []).append(value)
    out = {"pack": key["pack"], "left": key["left"], "right": key["right"], "listeners": len(listeners), "unratable": unratable}
    for q, by_trial in per.items():
        means = [float(np.mean(v)) for _, v in sorted(by_trial.items())]
        out[q] = dict(bootstrap(means, f"pack|{key['pack']}|{q}"), meaning=f"+1 = every listener prefers {key['right']}, -1 = {key['left']}")
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("run", type=Path)
    b.add_argument("--name", required=True)
    b.add_argument("--left", required=True)
    b.add_argument("--right", required=True)
    b.add_argument("--voice", required=True)
    b.add_argument("--rep", type=int, default=0)
    b.add_argument("--kinds", default="fact,control")
    b.add_argument("--dest", type=Path, required=True)
    b.add_argument("--note", default="", help="what the pack compares; stored only in the private key")
    s = sub.add_parser("score")
    s.add_argument("pack", type=Path)
    s.add_argument("answers", nargs="+")
    a = p.parse_args()
    (build if a.mode == "build" else score)(a)


if __name__ == "__main__":
    main()
