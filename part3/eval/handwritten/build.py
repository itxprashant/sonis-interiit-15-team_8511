"""Hand-written mid-term eval rows (slice `midterm_eval`): no model in the loop.

Each row is a compact spec in rows_pass*.py; this module expands it into the `final.jsonl` row layout (see
eval/data/README.md), runs the same code checks as the Gemma pipeline (eval.generator.validate.check_gold) plus
token/tag alignment checks, and writes eval/data/handwritten/

    final.jsonl                      one row per reply, same keys as the other sets (ids midterm_eval:<pair>:<nn>)
    submission/inputs/<pair>.jsonl   the PS bundle: {id: "<pair>:<n>", text}
    submission/answers/<pair>.jsonl  per reply: facts [{span, start, end, readings}] (no class), names [{span, start, end, recording}]
    submission/answers/names/        the name recordings (to be made)
    viewer.html                      self-contained page: spans highlighted, readings, normalised text, tags

Passes (provenance, kept apart on purpose):
    rows_pass1  written blind, before looking at the Gemma eval set or the frontend
    rows_pass2  written after reading the Gemma set (data/raw) to cover what it lacks
    rows_pass3  written while attacking the frontends (each row names the failure it provoked)
    rows_pass4  rows 26-50 of each pair: situations the first 25 never touch (coding agent, smart home, sport, weather,
                fitness, recipe, markets, EV, Meet codes, chess, helpdesk, almanac, elections, recalls, radio, HR, legal)

Run:  python -m eval.handwritten.build [--check]
"""
import json
import re
import sys

from eval.curation.native_numbers import native_numbers
from eval.generator.validate import base_kind
from shared.paths import EVAL_DATA
from shared.semiotic import TAGGER_CLASSES, TAGGER_LANGS

OUT = EVAL_DATA / "handwritten"
SLICE = "midterm_eval"
FACT_DEFAULTS = {"dropped": [], "suggested": [], "verdicts": [], "note": ""}
DIGIT = re.compile(r"[0-9]")


def expand(spec):
    """compact spec -> final.jsonl row"""
    text = spec["text"]
    tokens = text.split()
    tags, langs = spec["tags"].split(), spec["langs"].split()
    facts = []
    for f in spec["facts"]:
        d = dict(FACT_DEFAULTS, **f)
        d.setdefault("forbidden", [])
        d.setdefault("preferred", d["readings"][0])
        if d["cls"] in ("ID", "PHONE"): d.setdefault("generated", [])
        facts.append(d)
    others = []
    for o in spec.get("others", []):
        d = dict(o)
        d["kind"] = base_kind(d)                                  # the tagger's 14 classes
        d.setdefault("forbidden", []); d.setdefault("note", "")
        d.setdefault("preferred", d["readings"][0])
        others.append(d)
    names = [{"surface": n["surface"], "native": n["native"], "ref_wav": None} for n in spec.get("names", [])]
    row = {
        "id": spec["id"], "slice": SLICE, "split": "midterm", "pair": spec["pair"], "source": "handwritten_claude",
        "trap": spec["trap"], "text": text, "tokens": tokens, "tags": tags, "langs": langs,
        "facts": facts, "others": others, "names": names, "normalised": spec["normalised"],
        "status": "ok", "errors": [], "flags": [], "notes": [spec["note"]] if spec.get("note") else [], "human": None,
    }
    native_numbers(row)                                           # numbers said in the reply's language (eval/curation/native_numbers.py)
    return row


def check_alignment(row):
    """errors our spec format can introduce: token/tag/lang misalignment, digits left PLAIN, names untagged"""
    errs, tokens, tags, langs = [], row["tokens"], row["tags"], row["langs"]
    if not (len(tokens) == len(tags) == len(langs)):
        return [f"length mismatch: {len(tokens)} tokens, {len(tags)} tags, {len(langs)} langs"]
    if len(tokens) > 40: errs.append(f"{len(tokens)} words > 40")
    other_lang = "ta" if row["pair"] == "hi-en" else "hi"
    for i, (tok, tag, lang) in enumerate(zip(tokens, tags, langs)):
        if tag not in TAGGER_CLASSES: errs.append(f"token {i} {tok!r}: unknown tag {tag}")
        if lang not in TAGGER_LANGS or lang == other_lang: errs.append(f"token {i} {tok!r}: bad lang {lang}")
        if DIGIT.search(tok) and tag in ("PLAIN", "NAME", "LETTERS", "ABBREVIATION"): errs.append(f"token {i} {tok!r}: digits but tag {tag}")
        if tag in ("ID", "PHONE", "EMAIL", "LETTERS") and lang != "en": errs.append(f"token {i} {tok!r}: {tag} must be en")
        if tag == "NAME" and lang != ("hi" if row["pair"] == "hi-en" else "ta"): errs.append(f"token {i} {tok!r}: NAME lang")
    name_tokens = " ".join(t for t, g in zip(tokens, tags) if g == "NAME")
    for n in row["names"]:
        for w in n["surface"].split():
            if w not in name_tokens: errs.append(f"name word {w!r} has no NAME token")
    for f in row["facts"]:
        if f["cls"] == "RANGE": continue
        v = f["value"]
        if f["cls"] == "MONEY" and not re.fullmatch(r"-?\d+(\.\d+)?", v["amount"]): errs.append(f"{f['surface']}: amount {v['amount']!r}")
        if f["cls"] in ("ID", "PHONE", "EMAIL") and not v.get("chars"): errs.append(f"{f['surface']}: no chars")
        if f["cls"] == "DATETIME" and v.get("kind") not in ("date", "time", "year", "datetime"): errs.append(f"{f['surface']}: kind")
    # every fact surface must be tagged with its class on at least one token
    for f in row["facts"]:
        first = f["surface"].split()[0]
        hit = [g for t, g in zip(tokens, tags) if first in t]
        if f["cls"] not in hit: errs.append(f"fact {f['surface']!r} ({f['cls']}): no token carries that tag (got {hit})")
    return errs


def main(write=True):
    from eval.generator.validate import check_gold
    from eval.scoring.p3bridge import parser_flags

    from .rows_pass1 import ROWS as R1
    try:
        from .rows_pass2 import ROWS as R2
    except ImportError:
        R2 = []
    try:
        from .rows_pass3 import ROWS as R3
    except ImportError:
        R3 = []
    try:
        from .rows_pass4 import ROWS as R4
    except ImportError:
        R4 = []
    specs = R1 + R2 + R3 + R4
    ids = [s["id"] for s in specs]
    assert len(ids) == len(set(ids)), "duplicate ids"
    rows, bad = [], 0
    for s in specs:
        row = expand(s)
        errs, flags = check_gold({"pair": row["pair"], "text": row["text"], "slice": SLICE}, row)
        errs += check_alignment(row)
        try: flags += parser_flags(row)
        except Exception as e: flags.append(f"parser_flags_crashed:{e!r}")  # noqa: BLE001 - the failure is recorded and the run goes on
        row["errors"], row["flags"] = errs, flags
        if errs:
            bad += 1
            print(f"\n{row['id']}  {row['text']}")
            for e in errs: print("   ERR", e)
        if flags: print(f"{row['id']}  flags: {flags}")
        rows.append(row)
    from collections import Counter
    print(f"\n{len(rows)} rows, {bad} with errors; per pair {Counter(r['pair'] for r in rows)}")
    print("facts per class", Counter(f["cls"] for r in rows for f in r["facts"]))
    print("words: min/max", min(len(r['tokens']) for r in rows), max(len(r['tokens']) for r in rows))
    if write and not bad:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "final.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        write_submission(rows)
        write_viewer(rows)
        print(f"wrote {OUT / 'final.jsonl'}, {SUBMISSION}/, {OUT / 'viewer.html'}")
    return bad


# ---------------------------------------------------------------------------------------------------- PS submission bundle
SUBMISSION = OUT / "submission"


def short_id(row):
    """midterm_eval:hi-en:07 -> hi-en:7"""
    pair, n = row["id"].split(":")[1:]
    return f"{pair}:{int(n)}"


def locate(row, surface, tag_ok):
    """(start, end) of `surface` in the text: the occurrence that begins inside a token whose tag satisfies tag_ok"""
    text, starts, pos = row["text"], [], 0
    for tok in row["tokens"]:
        pos = text.index(tok, pos); starts.append(pos); pos += len(tok)
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(surface), text)]
    for st, en in spans:
        i = max(k for k, s in enumerate(starts) if s <= st)
        if tag_ok(row["tags"][i]): return st, en
    return spans[0]


# names written only in Tamil script have no Latin letters to slug
LATIN_NAME = {"ரவி": "ravi", "ஜான் பீட்டர்": "john peter", "கனிமொழி": "kanimozhi", "கோயம்பேடு": "koyambedu"}


def name_slug(pair, n, surface):
    return f"{pair}-{n}-" + re.sub(r"[^a-z0-9]+", "_", LATIN_NAME.get(surface, surface).lower()).strip("_")


def write_submission(rows):
    """inputs/<pair>.jsonl = {id, text}; answers/<pair>.jsonl = the readings per span (no class), names with the recording path.
    Nothing in answers/ is needed to produce an output (PS §6.2); the recordings go in answers/names/ once made."""
    (SUBMISSION / "inputs").mkdir(parents=True, exist_ok=True)
    (SUBMISSION / "answers" / "names").mkdir(parents=True, exist_ok=True)
    for pair in ("hi-en", "ta-en"):
        rs = [r for r in rows if r["pair"] == pair]
        with open(SUBMISSION / "inputs" / f"{pair}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": short_id(r), "text": r["text"]}, ensure_ascii=False) + "\n" for r in rs)
        with open(SUBMISSION / "answers" / f"{pair}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                sid = short_id(r)
                facts = []
                for x in r["facts"]:
                    st, en = locate(r, x["surface"], lambda t, c=x["cls"]: t == c)
                    facts.append({"span": x["surface"], "start": st, "end": en, "readings": x["readings"]})
                names = []
                for n in r["names"]:
                    st, en = locate(r, n["surface"], lambda t: t == "NAME")
                    names.append({"span": n["surface"], "start": st, "end": en, "recording": f"names/{name_slug(pair, sid.split(':')[1], n['surface'])}.wav"})
                f.write(json.dumps({"id": sid, "facts": sorted(facts, key=lambda d: d["start"]), "names": sorted(names, key=lambda d: d["start"])}, ensure_ascii=False) + "\n")
    (SUBMISSION / "README.md").write_text(
        "# Part 3 mid-term test set\n\n"
        "- `inputs/<pair>.jsonl`: one reply per line, `{id, text}`. hi-en is Latin-script Hinglish; ta-en is Tamil script with English in Latin.\n"
        "- `answers/<pair>.jsonl`: per reply, `facts` (every amount, date, time and ID: `span`, its `start`/`end` character offsets in `text`, and\n"
        "  the accepted `readings` under Appendix B, in either language) and `names` (`span`, offsets, and the `recording` of the accepted pronunciation).\n"
        "- `answers/names/`: the name recordings (WAV), consent on the Appendix D template kept by the team.\n"
        "- Reading policy: script, spelling, spacing and punctuation never matter; a reading not listed is still correct if it follows Appendix B.\n",
        encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------- HTML viewer
VIEWER = """<!doctype html><html><head><meta charset="utf-8"><title>Mid-term rows</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header input{padding:6px 8px;font-size:14px;width:260px}
main{max-width:1100px;margin:0 auto;padding:16px}
.row{background:#fff;border:1px solid #e2e2de;border-radius:8px;padding:14px 18px;margin-bottom:14px}
.id{font:12px monospace;color:#777}.trap{font:12px monospace;color:#999;margin-left:8px}
.text{font-size:19px;line-height:1.7;margin:8px 0 10px}
mark{border-radius:3px;padding:1px 3px}
.MONEY{background:#ffe8a3}.DATETIME{background:#bfe3ff}.ID{background:#e0d4ff}.PHONE{background:#e0d4ff}.EMAIL{background:#e0d4ff}.RANGE{background:#c9f2c9}.NAME{background:#ffc9c9}
.other{background:#eee}
table{border-collapse:collapse;font-size:14px;width:100%}td{vertical-align:top;padding:4px 8px;border-top:1px solid #eee}
td.k{white-space:nowrap;font-weight:600;width:1%}td.c{color:#888;font:12px monospace;width:1%}
.rd span{display:inline-block;background:#f0f0ee;border-radius:4px;padding:1px 6px;margin:2px 3px 2px 0}
.rd .forb span{background:#fde8e8;text-decoration:line-through}
.norm{font-size:15px;color:#444;margin-top:8px}.note{font-size:13px;color:#777;margin-top:6px;font-style:italic}
.legend span{font-size:12px;margin-right:8px;padding:1px 6px;border-radius:3px}
details summary{cursor:pointer;font-size:13px;color:#666;margin-top:6px}
</style></head><body>
<header><b>Mid-term hand-written rows</b> <span id="count"></span>
<select id="pair"><option value="">both pairs</option><option>hi-en</option><option>ta-en</option></select>
<input id="q" placeholder="filter: id, text, trap, reading…">
<label><input type="checkbox" id="others"> show others</label>
<span class="legend"><span class="MONEY">MONEY</span><span class="DATETIME">DATETIME</span><span class="ID">ID/PHONE/EMAIL</span><span class="RANGE">RANGE</span><span class="NAME">NAME</span></span>
</header><main id="main"></main>
<script>
const ROWS = __ROWS__;
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function mark(r, showOthers){
  const spans = r.facts.map(f => [f.start, f.end, f.cls]).concat(r.names.map(n => [n.start, n.end, "NAME"]));
  if (showOthers) for (const o of r.others) spans.push([o.start, o.end, "other"]);
  spans.sort((a,b)=>a[0]-b[0]);
  let out = "", pos = 0;
  for (const [s,e,c] of spans){ if (s < pos) continue; out += esc(r.text.slice(pos,s)) + `<mark class="${c}" title="${c}">` + esc(r.text.slice(s,e)) + "</mark>"; pos = e; }
  return out + esc(r.text.slice(pos));
}
function readings(x){ return `<div class="rd">${x.readings.map(a=>`<span>${esc(a)}</span>`).join("")}${x.forbidden.length?`<span class="forb">${x.forbidden.map(a=>`<span>${esc(a)}</span>`).join("")}</span>`:""}</div>`; }
function render(){
  const pair = document.getElementById("pair").value, q = document.getElementById("q").value.toLowerCase(), so = document.getElementById("others").checked;
  const rows = ROWS.filter(r => (!pair || r.pair === pair) && (!q || JSON.stringify(r).toLowerCase().includes(q)));
  document.getElementById("count").textContent = `${rows.length} / ${ROWS.length}`;
  document.getElementById("main").innerHTML = rows.map(r => `<div class="row">
    <span class="id">${r.id}</span><span class="trap">${esc(r.trap)}</span><span class="trap">${r.words} words</span>
    <div class="text">${mark(r, so)}</div>
    <table>${r.facts.map(f=>`<tr><td class="k"><mark class="${f.cls}">${esc(f.span)}</mark></td><td class="c">${f.cls}</td><td>${readings(f)}${f.note?`<div class="note">${esc(f.note)}</div>`:""}</td></tr>`).join("")}
    ${r.names.map(n=>`<tr><td class="k"><mark class="NAME">${esc(n.span)}</mark></td><td class="c">NAME</td><td>${esc(n.native)} <span class="c">${esc(n.recording)}</span></td></tr>`).join("")}
    ${so ? r.others.map(o=>`<tr><td class="k"><mark class="other">${esc(o.span)}</mark></td><td class="c">${o.kind}</td><td>${readings(o)}</td></tr>`).join("") : ""}</table>
    <details><summary>normalised · tags</summary><div class="norm">${esc(r.normalised)}</div><div class="note">${esc(r.tagged)}</div></details>
    ${r.note?`<div class="note">${esc(r.note)}</div>`:""}</div>`).join("");
}
for (const id of ["pair","q","others"]) document.getElementById(id).addEventListener("input", render);
render();
</script></body></html>"""


def write_viewer(rows):
    """a single self-contained page: every row with its spans highlighted, readings (accepted / forbidden), normalised text and tags"""
    data = []
    for r in rows:
        def span(x, tag_ok, r=r):
            st, en = locate(r, x["surface"], tag_ok); return {"span": x["surface"], "start": st, "end": en}
        facts = [dict(span(x, lambda t, c=x["cls"]: t == c), cls=x["cls"], readings=x["readings"], forbidden=x["forbidden"], note=x["note"]) for x in r["facts"]]
        names = [dict(span(n, lambda t: t == "NAME"), native=n["native"], recording=f"names/{name_slug(r['pair'], short_id(r).split(':')[1], n['surface'])}.wav") for n in r["names"]]
        others = [dict(span(o, lambda t: True), kind=o["kind"], readings=o["readings"], forbidden=o["forbidden"]) for o in r["others"]]
        data.append({"id": short_id(r), "pair": r["pair"], "trap": r["trap"], "text": r["text"], "words": len(r["tokens"]), "facts": facts, "names": names,
                     "others": others, "normalised": r["normalised"], "note": " ".join(r["notes"]),
                     "tagged": " ".join(f"{t}/{g}/{l}" for t, g, l in zip(r["tokens"], r["tags"], r["langs"]))})
    html = VIEWER.replace("__ROWS__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (OUT / "viewer.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(1 if main(write="--check" not in sys.argv) else 0)
