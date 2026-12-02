"""Build the listening pages (one per listener) and the private key.

    python -m eval.experiments.endterm_listening.build MANIFEST REPLIES_DIR ANSWERS_DIR OUT --seed 4 --listeners 5

MANIFEST is the `generate` out dir's manifest.csv; REPLIES_DIR / ANSWERS_DIR hold `<pair>.jsonl` in the PS format. `--listeners N`
is per pair. Writes OUT/listeners/<pair>-<k>.html with its audio in OUT/listeners/audio/ (send the folder), and OUT/private/key.json.

The audio stays in a sibling folder (not embedded): the same bytes serve every listener, nothing is transcoded, and a page
stays small. Clip files are named by the opaque clip id, so a name leaks nothing."""
from __future__ import annotations

import argparse
import hashlib
import html
import shutil
from pathlib import Path

from . import common as C
from .mixing import listening_order

HERE = Path(__file__).parent
PAIR_NAMES = {"hi-en": "Hindi–English", "ta-en": "Tamil–English"}


def segments(text: str, facts: list[dict], names: list[dict]):
    """Cut the reply into plain / fact / name pieces by the answer rows' offsets; facts and names are numbered separately."""
    marks = sorted([("fact", i, f) for i, f in enumerate(facts, 1)] + [("name", i, f) for i, f in enumerate(names, 1)],
                   key=lambda m: m[2]["start"])
    out, at = [], 0
    for kind, n, m in marks:
        if m["start"] < at or text[m["start"]:m["end"]] != m["span"]:
            raise ValueError(f"span {m['span']!r} does not sit at {m['start']}:{m['end']} (or overlaps) in {text!r}")
        if m["start"] > at:
            out.append({"t": text[at:m["start"]], "kind": "plain"})
        out.append({"t": m["span"], "kind": kind, "n": n})
        at = m["end"]
    if at < len(text):
        out.append({"t": text[at:], "kind": "plain"})
    return out


def instructions() -> str:
    q = "".join(f"<li><b>{html.escape(t)}:</b> {html.escape(b)}</li>" for _, t, b in C.QUESTIONS).replace("*", "")
    quotes = "".join(f"<blockquote>{html.escape(s)}</blockquote>" for s in C.QUOTES)
    return quotes + f'<ol class="q">{q}</ol>'


def build(manifest, replies_dir, answers_dir, out, seed=4, listeners=5):
    out = Path(out)
    lis, priv, aud = out / "listeners", out / "private", out / "listeners" / "audio"
    (aud / "names").mkdir(parents=True, exist_ok=True); priv.mkdir(parents=True, exist_ok=True)
    rows = C.read_manifest(manifest)
    clips, by_pair = {}, {}
    for r in rows:
        code = C.blind_code(seed, r["pooled_id"], r["system"])
        if code in clips:
            raise ValueError(f"duplicate clip {r['pooled_id']} / {r['system']}")
        clips[code] = {"system": r["system"], "pair": r["pair"], "pooled_id": r["pooled_id"], "wav": r["wav"]}
        by_pair.setdefault(r["pair"], {}).setdefault(r["pooled_id"], set()).add(r["system"])
    for items in by_pair.values():
        for pid, s in items.items():
            if s != set(C.SYSTEMS):
                raise ValueError(f"{pid} has {sorted(s)}, both systems are needed")
    for code, c in clips.items():
        shutil.copyfile(c["wav"], aud / f"{code}.wav")
    tmpl = (HERE / "listen.tmpl.html").read_text(encoding="utf-8")
    key = {"seed": seed, "systems": list(C.SYSTEMS),
               "clips": {k: {f: v for f, v in c.items() if f != "wav"} for k, c in sorted(clips.items())}, "listeners": {}}
    pages = {}
    for pair, items in sorted(by_pair.items()):
        replies, answers = C.load_replies(replies_dir, pair), C.load_answers(answers_dir, pair)
        C.check_item_ids(items, answers); C.check_item_ids(items, replies)
        card = {}
        for pid in items:
            a = C.row_of(answers, pid)
            names = []
            for k, nm in enumerate(a["names"], 1):
                dst = f"names/{C.sha(pair, pid, nm['recording'], n=12)}.wav"
                shutil.copyfile(Path(answers_dir) / nm["recording"], aud / dst)
                names.append({"n": k, "audio": "audio/" + dst})
            card[pid] = {"segments": segments(C.row_of(replies, pid), a["facts"], a["names"]), "names": names,
                             "facts": len(a["facts"])}
        reply_of = {k: c["pooled_id"] for k, c in clips.items() if c["pair"] == pair}
        for k in range(1, listeners + 1):
            lid = f"{pair}-{k:02d}"
            order = listening_order(seed, lid, reply_of)
            key["listeners"][lid] = {"pair": pair, "order": order}
            pages[lid] = (pair, order, card)
    version = hashlib.sha256(C.js(key).encode("utf-8")).hexdigest()[:8]
    key["version"] = version
    for lid, (pair, order, card) in pages.items():
        data = {"listener": lid, "pair": pair, "version": version, "questions": [[k, t, b.replace("*", "")] for k, t, b in C.QUESTIONS],
                    "clips": [dict(code=c, audio=f"audio/{c}.wav", **{f: card[clips[c]["pooled_id"]][f]
                                                                   for f in ("segments", "names", "facts")}) for c in order]}
        page = (tmpl.replace("__PAIR_NAME__", PAIR_NAMES.get(pair, pair)).replace("__N__", str(len(order)))
                .replace("__INSTRUCTIONS__", instructions()).replace("__DATA__", C.js(data)))
        (lis / f"{lid}.html").write_text(page, encoding="utf-8")
    C.dump(priv / "key.json", key)
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("manifest"); ap.add_argument("replies"); ap.add_argument("answers"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=4); ap.add_argument("--listeners", type=int, default=5)
    a = ap.parse_args()
    key = build(a.manifest, a.replies, a.answers, a.out, a.seed, a.listeners)
    print(f"{len(key['listeners'])} pages in {a.out}/listeners, key in {a.out}/private/key.json (version {key['version']})")


if __name__ == "__main__":
    main()
