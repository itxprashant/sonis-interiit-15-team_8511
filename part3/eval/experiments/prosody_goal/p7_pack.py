"""P7 disagreement pack (README "P7"): replies where P's plan and the rule plan cut at different places, both versions, blinded A/B.

    python -m eval.experiments.prosody_goal.p7_pack build <p6 run out> --dest <folder> --key <private key.json> [--voices V ..] [--max-items 30]
    python -m eval.experiments.prosody_goal.p7_pack score <answers.json> <private key.json>

``build`` reads a finished ``p6_hi_v1`` run (``requests.jsonl``, ``cases.json``, ``wav/``): for each reply whose ``PP`` and ``R`` requests record
different ``planned_cuts``, one item per (reply, voice) at repeat 0: the two clips (the same seed), shown as "Version 1" / "Version 2" in a
random order, the question "Which version pauses in more natural places?" with Version 1 / Version 2 / no difference, and the text of the reply
(hidden until the item is answered). Items are drawn by a seeded hash ranking (``--max-items``, 30 by default, about 15 minutes). One
self-contained HTML file per language (here Hindi: P6 is Hindi only), audio inlined (``selfcontained.inline_html``); the page holds codes only, never
an arm name or a request id. The private key (code -> case, voice, which arm is Version 1 / 2, clip ids) is written to ``--key``, apart from
``--dest``. Also written to ``--dest``: ``p7_disagreement.json`` and ``.md``: per boundary type the share of boundaries where exactly one of the
two plans cuts (over all replies of the run), with who cuts. ``score`` joins an export with the key: wins of P, of the rule, no difference.
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
from collections import defaultdict
from pathlib import Path

from eval.experiments.prosody_goal.selfcontained import PackError, inline_html, js_json
from eval.experiments.prosody_research import design as D  # noqa: F401 - module or torch import kept as it was (side effects)
from eval.experiments.prosody_research import measure as M
from shared.rng import rng_for

ARMS = ("R", "PP")
QUESTION = "Which version pauses in more natural places?"
PAGE = """<!doctype html><meta charset="utf-8"><title>Listening pack __NAME__</title>
<style>body{font-family:sans-serif;max-width:52em;margin:1.5em auto;line-height:1.45}fieldset{margin:1.2em 0;padding:.8em 1em}
legend{font-weight:bold}label{margin-right:1.2em}.text{background:#f4f4f4;padding:.5em;white-space:pre-wrap}
input[type=text]{width:30em}small{color:#555}</style>
<h2>Listening pack __NAME__</h2>
<p>Each item has two versions of the same reply. Listen to both (in any order, as often as you like), then say which one pauses in more natural
places: where you would breathe or stop when reading it aloud, and not elsewhere. Pace and voice are not the question. The text appears only after
your answer. Private: please do not share the audio.</p>
<p>Your initials <input id="who" type="text" style="width:8em"> Native language <input id="native" type="text" style="width:10em"></p>
<div id="items"></div>
<p><button id="export-btn" onclick="save()">Export answers (JSON)</button> <small>Answers are kept in this browser.</small></p>
<script>
const TRIALS = __TRIALS__, QUESTION = __QUESTION__, plays = {};
const el = (t, a, ...kids) => { const e = document.createElement(t); Object.assign(e, a || {}); kids.forEach(k => e.append(k)); return e; };
const field = (name, value, text) => { const l = el('label'); l.append(el('input', {type: 'radio', name, value}), ' ' + text); return l; };
TRIALS.forEach((t, n) => {
  const box = el('fieldset', {id: 'item' + n}, el('legend', {}, 'Item ' + (n + 1) + ' of ' + TRIALS.length));
  [['a', 'Version 1'], ['b', 'Version 2']].forEach(([side, label]) => {
    const audio = el('audio', {controls: true, preload: 'none', src: 'audio/' + t.code + '_' + side + '.wav'});
    audio.addEventListener('play', () => { const k = t.code + side; plays[k] = (plays[k] || 0) + 1; });
    box.append(el('p', {}, label + ' ', audio));
  });
  box.append(el('p', {}, QUESTION), field('pick' + n, 'a', 'Version 1'), field('pick' + n, 'b', 'Version 2'), field('pick' + n, 'same', 'No difference'));
  const text = el('div', {className: 'text', hidden: true}, t.text);
  const show = el('button', {}, 'Show the text');
  show.onclick = () => { if (!pick(n)) { alert('Answer the question first.'); return; } text.hidden = false; };
  box.append(el('p', {}, show), text, el('p', {}, 'Comment ', el('input', {type: 'text', id: 'note' + n})));
  document.getElementById('items').append(box);
});
const pick = n => { const r = document.querySelector('input[name="pick' + n + '"]:checked'); return r ? r.value : null; };
const val = id => (document.getElementById(id) || {}).value || '';
function save() {
  const rows = TRIALS.map((t, n) => ({code: t.code, pick: pick(n), note: val('note' + n)}));
  const out = {pack: __NAME_JS__, kind: 'ab', question: QUESTION, who: val('who'), native: val('native'), exported_at: new Date().toISOString(), plays, answers: rows};
  const a = el('a', {href: URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'})), download: __NAME_JS__ + '_answers.json'});
  a.click();
}
</script>
"""


def blind(pack: str, case: str, voice: str) -> str:
    return hashlib.sha256(f"4|p7|{pack}|{case}|{voice}".encode()).hexdigest()[:10]


def clip_path(out: Path, requests: dict, rid: str) -> Path:
    return out / "wav" / f"{requests[rid].get('same_as') or rid}.wav"


def disagreeing(requests: dict, voice: str, rep: int = 0) -> list[dict]:
    """[{case, ids: {arm: request id}, cuts: {arm: sorted indices}}] for the replies whose two plans cut at different places."""
    by = defaultdict(dict)
    for r in requests.values():
        if r["kind"] == "reply" and r["arm"] in ARMS and r["voice"] == voice and r["rep"] == rep:
            by[r["case"]][r["arm"]] = r
    out = []
    for case, arms in sorted(by.items()):
        if set(arms) == set(ARMS) and set(arms["R"].get("planned_cuts") or []) != set(arms["PP"].get("planned_cuts") or []):
            out.append({"case": case, "ids": {a: arms[a]["id"] for a in ARMS}, "cuts": {a: sorted(arms[a].get("planned_cuts") or []) for a in ARMS}})
    return out


def disagreement(requests: dict, cases: dict, voice: str, rep: int = 0) -> dict:
    """Per boundary type (``measure.boundary_class``): boundaries, cut by both, only by R, only by P; share = the two 'only' over all boundaries."""
    by = defaultdict(dict)
    for r in requests.values():
        if r["kind"] == "reply" and r["arm"] in ARMS and r["voice"] == voice and r["rep"] == rep:
            by[r["case"]][r["arm"]] = set(r.get("planned_cuts") or [])
    t = defaultdict(lambda: {"boundaries": 0, "both": 0, "only_rule": 0, "only_p": 0})
    for case, arms in by.items():
        if set(arms) != set(ARMS):
            continue
        for b in cases[case]["boundaries"]:
            row, i = t[M.boundary_class(b)], b["index"]
            row["boundaries"] += 1
            row["both"] += i in arms["R"] and i in arms["PP"]
            row["only_rule"] += i in arms["R"] and i not in arms["PP"]
            row["only_p"] += i in arms["PP"] and i not in arms["R"]
    for row in t.values():
        row["share_disagree"] = round((row["only_rule"] + row["only_p"]) / row["boundaries"], 4) if row["boundaries"] else None
    tot = {"boundaries": sum(r["boundaries"] for r in t.values()), "both": sum(r["both"] for r in t.values()),
               "only_rule": sum(r["only_rule"] for r in t.values()), "only_p": sum(r["only_p"] for r in t.values())}
    tot["share_disagree"] = round((tot["only_rule"] + tot["only_p"]) / tot["boundaries"], 4) if tot["boundaries"] else None
    return {"by_type": dict(sorted(t.items())), "all": tot, "replies": len([a for a in by.values() if set(a) == set(ARMS)])}


def build(out: Path, dest: Path, key_path: Path, voices: list[str] | None = None, max_items: int = 30, name: str = "p7_hi") -> dict:
    out, dest, key_path = Path(out), Path(dest), Path(key_path)
    if dest.resolve() in key_path.resolve().parents or key_path.parent.resolve() == dest.resolve():
        raise PackError("the private key must live outside the pack folder")
    requests = {r["id"]: r for r in M.read_jsonl(out / "requests.jsonl")}
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    voices = voices or sorted({r["voice"] for r in requests.values() if r["voice"].startswith("member_k_pvcmix")})
    items = [dict(it, voice=v) for v in voices for it in disagreeing(requests, v)]
    rank = lambda it: hashlib.sha256(f"4|p7|rank|{it['case']}|{it['voice']}".encode()).hexdigest()
    items = sorted(items, key=rank)[:max_items]
    files, public, key = {}, [], {}
    for it in items:
        code = blind(name, it["case"], it["voice"])
        first = rng_for("pgoal", "p7", "side", it["case"], it["voice"]).random() < 0.5
        order = ARMS if first else ARMS[::-1]
        for side, arm in zip("ab", order):
            wav = clip_path(out, requests, it["ids"][arm])
            if not wav.is_file():
                raise PackError(f"missing audio: {wav}")
            files[f"audio/{code}_{side}.wav"] = wav.read_bytes()
        public.append({"code": code, "text": cases[it["case"]]["texts"]["current"]})
        key[code] = {"case": it["case"], "voice": it["voice"], "a": order[0], "b": order[1], "ids": {a: it["ids"][a] for a in ARMS}, "cuts": it["cuts"]}
    if not public:
        raise PackError("no reply where P and the rule cut differently")
    rng_for("pgoal", "p7", "order", name).shuffle(public)
    page = (PAGE.replace("__NAME_JS__", js_json(name)).replace("__NAME__", html_lib.escape(name)).replace("__TRIALS__", js_json(public))
            .replace("__QUESTION__", js_json(QUESTION)))
    html = inline_html(page, files.get, sorted(files), name)
    dest.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    (dest / f"{name}.html").write_text(html, encoding="utf-8")
    key_path.write_text(json.dumps({"pack": name, "question": QUESTION, "items": key}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    rep = disagreement(requests, cases, voices[0])
    (dest / "p7_disagreement.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"P7 disagreement (voice {voices[0]}, repeat 0; {rep['replies']} replies): share of boundaries where exactly one plan cuts\n",
             "| boundary type | boundaries | both cut | only rule | only P | share disagreeing |\n|---|---|---|---|---|---|"]
    for k, v in {**rep["by_type"], "all": rep["all"]}.items():
        lines.append(f"| {k} | {v['boundaries']} | {v['both']} | {v['only_rule']} | {v['only_p']} | {v['share_disagree']} |")
    (dest / "p7_disagreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"html": dest / f"{name}.html", "items": len(public), "candidates": sum(len(disagreeing(requests, v)) for v in voices), "disagreement": rep}


def score(answers: dict, key: dict) -> dict:
    """Wins of P / the rule / no difference over the answered items (a blind export joined with the private key)."""
    tally = {"P": 0, "rule": 0, "same": 0, "unanswered": 0}
    for a in answers["answers"]:
        k = key["items"][a["code"]]
        if a["pick"] is None:
            tally["unanswered"] += 1
        elif a["pick"] == "same":
            tally["same"] += 1
        else:
            tally["P" if k[a["pick"]] == "PP" else "rule"] += 1
    decided = tally["P"] + tally["rule"]
    return dict(tally, decided=decided, p_share_of_decided=round(tally["P"] / decided, 3) if decided else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--dest", type=Path, required=True)
    b.add_argument("--key", type=Path, required=True)
    b.add_argument("--voices", nargs="+")
    b.add_argument("--max-items", type=int, default=30)
    s = sub.add_parser("score")
    s.add_argument("answers", type=Path)
    s.add_argument("key", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "build":
        r = build(a.out, a.dest, a.key, a.voices, a.max_items)
        print(json.dumps({"html": str(r["html"]), "items": r["items"], "candidates": r["candidates"], "share_disagree": r["disagreement"]["all"]["share_disagree"]}))
    else:
        print(json.dumps(score(json.loads(a.answers.read_text(encoding="utf-8")), json.loads(a.key.read_text(encoding="utf-8"))), indent=1))


if __name__ == "__main__":
    main()
