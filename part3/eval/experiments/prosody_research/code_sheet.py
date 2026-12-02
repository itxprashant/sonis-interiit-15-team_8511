"""A sheet on which a person writes down the code heard in a clip (fifth stage: the check on the recognisers).

    python -m eval.experiments.prosody_research.code_sheet build outputs/prosody_research --name codes_01 --dest outputs/prosody_research/packs
    python -m eval.experiments.prosody_research.code_sheet score <sheet dir> answers_1.json [answers_2.json ...]

``build``: a fixed, seeded sample of clips that each hold exactly one spelled code, in strata chosen for what the
recognisers disagree about or what the mining found. The page plays a clip and has one box for the letters and digits
heard; it never shows the reply's text or the code. The key (what each clip should say, its arm and voice, what each
reading of the transcript said) stays in ``private/``. Codes are English letters and digits, so the listener need not
know Tamil or Hindi.

``score``: per stratum, how often the person wrote the code exactly, against each reading of the recogniser's
transcript; and the clips where they differ.

Built with no entries. A filled sheet is one listener's hearing of a cloned voice, not a rating of anything.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
from pathlib import Path

from eval.experiments.prosody_research import code_time as C
from shared.rng import rng_for

# stratum -> (clips to draw, what it is for)
STRATA = {
    "alone_plan": (18, "a doubled code in a plan phrase that is mostly that code"),
    "alone_one": (12, "a doubled code, the same replies spoken in one call"),
    "aitch": (8, "the code whose letter H one recogniser writes as 'eight'"),
    "fused": (8, "letter names the recogniser wrote together (exact only when they are split)"),
    "missed": (10, "a code with nothing doubled that neither reading finds exact"),
    "exact": (10, "codes both readings find exact")}

PAGE = """<!doctype html><meta charset="utf-8"><title>__NAME__</title>
<style>body{font:16px/1.5 system-ui;max-width:46rem;margin:2rem auto;padding:0 1rem}li{margin:1.1rem 0}input[type=text]{font:inherit;width:16rem}</style>
<h1>__NAME__</h1>
<p>Each clip says one code: letters and digits spelled one by one (a booking ID, a number read digit by digit). Play it
as often as you like and type the letters and digits you hear, in order, with no spaces (for example <code>AB1203</code>).
If a part cannot be made out, type <code>?</code> for it. The rest of the sentence does not matter.</p>
<p>Your name or initials: <input type="text" id="who"></p>
<ol id="items"></ol>
<button onclick="save()">Download my answers</button>
<script>
const items = __ITEMS__;
const list = document.getElementById('items');
for (const code of items) {
  const li = document.createElement('li');
  li.innerHTML = '<audio controls preload="none" src="audio/' + code + '.wav"></audio><br><input type="text" id="t_' + code + '" autocomplete="off">';
  list.appendChild(li);
}
function save() {
  const out = {sheet: '__NAME__', who: document.getElementById('who').value, exported_at: new Date().toISOString(),
               answers: items.map(code => ({code, typed: document.getElementById('t_' + code).value}))};
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  a.download = '__NAME___' + (out.who || 'answers') + '.json';
  a.click();
}
</script>
"""


def stratum_of(r: dict) -> str | None:
    """Where a (clip, code) row belongs, or None when it is in no stratum."""
    doubled, slow = r["doubled"] > 0, r["voice"].startswith("v3_")
    if r["chars"] == "hb770319":
        return "aitch" if r["lang"] == "ta" else None
    if doubled and slow and r["plan"] and r["code_syllable_share"] >= 0.5:
        return "alone_plan"
    if doubled and slow and not r["plan"] and r["chars"] == "tn22ck4071":
        return "alone_one"
    if r["split"] and not r["declared"]:
        return "fused"
    if not r["split"] and not doubled:
        return "missed"
    return "exact" if r["split"] and r["declared"] else None


def sample(rows: list[dict], name: str) -> list[dict]:
    """The sheet's clips: per stratum a seeded draw, single replies with one code only, at most one clip per
    (reply, voice, arm) so that seeds of one cell do not fill a stratum."""
    one_code = {}
    for r in rows:
        one_code.setdefault((r["run"], r["id"]), []).append(r)
    pool = {}
    for (run, rid), rs in sorted(one_code.items()):
        r = rs[0]
        if len(rs) != 1 or r["kind"] != "fact":
            continue
        s = stratum_of(r)
        if s:
            pool.setdefault(s, []).append(r)
    out = []
    for s, (n, _) in STRATA.items():
        rng = rng_for("prosody_code_sheet", f"{name}|{s}")
        cands = sorted(pool.get(s, []), key=lambda r: (r["run"], r["id"]))
        rng.shuffle(cands)
        seen, picked = set(), []
        for r in cands:
            cell = (r["case"], r["voice"], r["arm"])
            if cell in seen:
                continue
            seen.add(cell)
            picked.append(dict(r, stratum=s))
            if len(picked) == n:
                break
        out += picked
    return out


def blind(name: str, r: dict) -> str:
    return hashlib.sha1(f"{name}|{r['run']}|{r['id']}".encode()).hexdigest()[:10]


def build(a):
    rows = C.load(a.root)
    picked = sample(rows, a.name)
    dest = Path(a.dest) / a.name
    (dest / "public" / "audio").mkdir(parents=True, exist_ok=True)
    (dest / "private").mkdir(parents=True, exist_ok=True)
    order = sorted(picked, key=lambda r: blind(a.name, r))                    # the page's order says nothing about arm or stratum
    for r in order:
        shutil.copyfile(Path(a.root) / "runs" / r["run"] / "out" / "wav" / f"{r['id']}.wav", dest / "public" / "audio" / f"{blind(a.name, r)}.wav")
    page = PAGE.replace("__NAME__", html.escape(a.name)).replace("__ITEMS__", json.dumps([blind(a.name, r) for r in order]))
    (dest / "public" / "index.html").write_text(page, encoding="utf-8")
    key = {"sheet": a.name, "entries": 0, "strata": {s: {"clips": sum(r["stratum"] == s for r in picked), "wanted": n, "what": what} for s, (n, what) in STRATA.items()},
               "items": [{"code": blind(a.name, r), "run": r["run"], "id": r["id"], "voice": r["voice"], "lang": r["lang"], "arm": r["arm"], "case": r["case"], "stratum": r["stratum"],
                           "truth": r["chars"], "declared": r["declared"], "split": r["split"], "judged": r["judged"], "recogniser_heard": r["heard"], "plan": r["plan"]} for r in order],
               "note": "private: what each clip should say and what the recogniser wrote; the audio is cloned voice and is not for publication"}
    (dest / "private" / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"sheet": a.name, "clips": len(picked), "strata": {s: v["clips"] for s, v in key["strata"].items()}, "entries": 0, "public": str(dest / "public")}, indent=1))


def typed_code(text: str) -> str:
    """What a person typed, as symbols: letters and digits in order, a question mark kept for a part not made out."""
    return re.sub(r"[^a-z0-9?]", "", text.lower())


def score(a):
    key = json.loads((Path(a.sheet) / "private" / "key.json").read_text(encoding="utf-8"))
    item = {x["code"]: x for x in key["items"]}
    lines = [f"# Sheet {key['sheet']}", ""]
    for path in a.answers:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = [dict(item[x["code"]], typed=typed_code(x["typed"])) for x in got["answers"] if x["code"] in item and x["typed"].strip()]
        lines += [f"**{got.get('who') or path}**: {len(rows)} of {len(item)} clips answered", "",
                  "| stratum | clips | written exactly | recogniser exact, as declared | recogniser exact, names split | judge hears the fact | person and split reading agree |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for s in STRATA:
            rs = [r for r in rows if r["stratum"] == s]
            if rs:
                ok = [r["typed"] == r["truth"] for r in rs]
                lines.append(f"| {s} | {len(rs)} | {sum(ok)} | {sum(r['declared'] for r in rs)} | {sum(r['split'] for r in rs)} | {sum(r['judged'] for r in rs)} | "
                             f"{sum(o == r['split'] for o, r in zip(ok, rs))} |")
        differ = [r for r in rows if (r["typed"] == r["truth"]) != r["split"]]
        lines += ["", "Where the person and the split reading differ:", ""] + [
            f"- `{r['code']}` {r['voice']} {r['arm']} {r['case']}: should say `{r['truth']}`, person wrote `{r['typed']}`, recogniser `{r['recogniser_heard']}`" for r in differ] + [""]
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("root", type=Path)
    b.add_argument("--name", required=True)
    b.add_argument("--dest", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("sheet", type=Path)
    s.add_argument("answers", nargs="+", type=Path)
    a = p.parse_args()
    return build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
