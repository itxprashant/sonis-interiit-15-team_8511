"""Punctuation audit of the Part 3 frontend (see README.md).

    python -m eval.experiments.punct_audit.audit [--limit N]

Writes outputs/punct_audit/{summary.md, tables.json, events.jsonl, sentence_losses.jsonl, by_set_mark.tsv, by_cause.tsv}.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import re
import sys
import traceback

from shared import jsonl
from shared.paths import EVAL_DATA, LABELS_V7
from shared.paths import ROOT as ROOT_

SENT = set(".!?।॥")
CLAUSE = set(",;:—–-")
BRACKET = set("()[]{}\"“”‘’'")
MARKS = SENT | CLAUSE | BRACKET | {"…"}
TITLES = {"dr", "mr", "mrs", "ms", "st", "sr", "jr", "shri", "smt", "kum", "prof", "no", "nos", "rs", "vs", "pvt", "ph", "col", "capt"}


def cat(m: str) -> str:
    if m == "...":
        return "ellipsis"
    c = m[0]
    return "sentence" if c in SENT else "clause" if c in CLAUSE else "ellipsis" if c == "…" else "bracket"


def norm(m: str) -> str:
    """the literal that decides 'kept': . and । and ॥ are one full stop (the language's own); smart quotes fold; dashes fold"""
    if len(m) > 1 and set(m) <= set("!?"):      # '???' -> '?': a repeat collapsed is not a loss
        return m[0]
    return {"।": ".", "॥": ".", "“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."}.get(m, m)


def edge_marks(w: str):
    """a whitespace word -> (lead marks, core, trail marks); a word of marks only is (marks, '', '')."""
    a, b = 0, len(w)
    while a < b and w[a] in MARKS:
        a += 1
    while b > a and w[b - 1] in MARKS:
        b -= 1
    lead, core, trail = w[:a], w[a:b], w[b:]
    if core.endswith("/") and trail.startswith("-"):          # Rs 500/-: the dash is the amount's
        trail = trail[1:]
    if lead.endswith("-") and re.match(r"[\d₹$€£]", core):       # -1.8%, -₹4,320: a minus sign, read as a word
        lead = lead[:-1]
    if lead.startswith("'") and re.match(r"\d\d(?!\d)", core):  # '26: an apostrophe year
        lead = lead[1:]
    return lead, core, trail


def runs(s: str):
    """'),' -> [')', ','];  '...' and '…' and '..' are one ellipsis mark"""
    out = []
    for m in re.finditer(r"\.{2,}|…+|[!?]{2,}|.", s):
        t = m.group(0)
        out.append("..." if t.startswith(("..", "…")) else t)
    return out


_MODIFIERS = {"pvt", "tab", "tabs", "dept", "asst", "addl", "mfg"}
# abbreviations that end a phrase (nothing follows them as complement): a dot after them before a new sentence is a full stop too
_TERMINAL = {"p.a", "a.m", "p.m", "etc", "ltd", "govt", "inc", "corp", "co", "mins", "min", "hrs", "secs", "kms", "kgs", "yrs", "ltr",
             "gm", "mg", "ml", "ft", "sq.ft", "pa", "am", "pm", "cr"}
_CONTINUES = {"ने", "को", "से", "में", "पर", "का", "की", "के", "तक", "भी", "ही", "है", "हैं", "था", "थी", "थे", "और", "या", "व", "एवं",
              "लिए", "बाद", "पहले", "बीच", "द्वारा", "वाला", "वाली", "वाले", "तो", "जो", "कि", "भर", "மற்றும்", "அல்லது", "பின்", "பிறகு",
              "முன்", "வரை", "முதல்", "தான்", "கூட", "உம்"}      # the audit's own copy: an oracle independent of the code under test


def _before():
    """abbreviations that stand before a name or a noun (no full stop after them): the name_titles table + modifiers + TITLES"""
    from shared.paths import FRONTEND_DATA
    rows = (ln.split("\t")[0] for ln in (FRONTEND_DATA / "name_titles.tsv").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#"))
    return {r.lower().rstrip(".") for r in rows} | _MODIFIERS | TITLES


def abbr_keys():
    from frontend.common import short_forms as sf
    exact, _ = sf.load()
    keys = {k[0][3:].lower() if k[0].startswith("cs:") else k[0] for k in exact}
    return {k.rstrip(".") for k in keys} | _before()


def starts_sentence(nxt):
    """the audit's own reading: end of reply, a capitalised Latin word, or a native word that is no continuation"""
    if nxt is None:
        return True
    w = nxt.lstrip("([{\"'“‘«")
    if not w:
        return False
    c = w[0]
    if c.isascii():
        return c.isalpha() and c.isupper()
    if "\u0900" <= c <= "\u0dff":
        return w.rstrip(",!?;:)]}\"'”’»…|.।") not in _CONTINUES
    return c.isalpha() and c.isupper()


def word_marks(words, labels=None, side="in"):
    """-> per word: (core_lower, [mark dicts]). For the input side a mark that belongs to a fact (inside a span, or the dot of
    an abbreviation that does not end a sentence) gets ``fact=True`` and is left out of the tables (counted apart)."""
    ak = abbr_keys() if side == "in" else None
    _bn = _before()
    span_of = {}
    if labels is not None:
        i = 0
        n = len(words)
        while i < n:
            l = labels[i]
            if l[:2] in ("B-", "I-") or (l[:2] == "B-"):
                j = i + 1
                while j < n and labels[j].startswith("I-"):
                    j += 1
                span_of.update({k: (i, j, l[2:].split(".")[0].split("~")[0]) for k in range(i, j)})
                i = j
            else:
                i += 1
    out = []
    for k, w in enumerate(words):
        lead, core, trail = edge_marks(w)
        ms = []
        sp = span_of.get(k)
        for pos, s in (("lead", lead), ("trail", trail)):
            for m in runs(s):
                d = {"mark": m, "cat": cat(m), "pos": pos, "wi": k, "fact": None, "solo": not core, "core": core.lower()}
                if side == "in":
                    if sp and ((pos == "lead" and k > sp[0]) or (pos == "trail" and k < sp[1] - 1)):
                        d["fact"] = "span-internal"
                    leaf = sp[2] if sp else "PLAIN"
                    if d["fact"] is None and pos == "trail" and m == "." and core and not any(x["pos"] == "trail" for x in ms):
                        key = core.lower().rstrip(".")
                        dotted = bool(re.search(r"[^\W\d_]\.[^\W\d_]", core)) or (len(core) == 1 and core.isalpha())
                        if key in ak or key in _TERMINAL or dotted or leaf in ("TITLE", "SHORT"):
                            if len(trail) > 1 and trail != "..":      # 'p.a.,' 'Govt.!': the dot is the abbreviation's, another mark follows
                                d["fact"] = "abbr-dot+mark"
                                ms.append(d)
                                continue
                            nxt = words[k + 1] if k + 1 < len(words) else None
                            if key in _TERMINAL and not (leaf == "TITLE" or key in _bn - _TERMINAL) and starts_sentence(nxt):
                                d["abbr_stop"] = True       # p.a. / mins. / Ltd. then a new sentence: the dot is also the full stop
                            else:
                                d["fact"] = "abbr-dot"      # Dr. Mehta, Dt. Madurai, Qty. Rs: before what it modifies, not a stop
                                d["ambiguous"] = key not in _bn and starts_sentence(nxt)   # a stop if a sentence follows: not counted
                    if d["fact"] is None and not core and pos == "lead" and len(lead) and m in "-–—" and words[k:k + 1] == [w]:
                        pass
                    d["span"] = sp[2] if sp else "PLAIN"
                    d["last"] = k == len(words) - 1 and pos == "trail"
                ms.append(d)
        out.append((core.lower(), ms))
    return out


def align(a_words, b_words):
    ac = [c for c, _ in a_words]
    bc = [c for c, _ in b_words]
    sm = difflib.SequenceMatcher(None, ac, bc, autojunk=False)
    events = []

    def compare(ain, bout, anchored):
        for m in ain:
            if m["fact"] is not None:
                events.append(dict(m, kind="excluded", to=None, anchored=anchored))
        ain = [m for m in ain if m["fact"] is None]
        sm2 = difflib.SequenceMatcher(None, [norm(m["mark"]) for m in ain], [norm(m["mark"]) for m in bout], autojunk=False)
        for op, i0, i1, j0, j1 in sm2.get_opcodes():
            if op == "equal":
                for x, y in zip(ain[i0:i1], bout[j0:j1]):
                    events.append(dict(x, kind="kept", to=y["mark"], anchored=anchored))
            elif op == "delete":
                for x in ain[i0:i1]:
                    events.append(dict(x, kind="lost", to=None, anchored=anchored))
            elif op == "insert":
                for y in bout[j0:j1]:
                    events.append(dict(y, kind="added", to=y["mark"], anchored=anchored, fact=None, span=None))
            else:
                n = min(i1 - i0, j1 - j0)
                for x, y in zip(ain[i0:i0 + n], bout[j0:j0 + n]):
                    events.append(dict(x, kind="changed", to=y["mark"], anchored=anchored))
                for x in ain[i0 + n:i1]:
                    events.append(dict(x, kind="lost", to=None, anchored=anchored))
                for y in bout[j0 + n:j1]:
                    events.append(dict(y, kind="added", to=y["mark"], anchored=anchored, fact=None, span=None))

    for op, i0, i1, j0, j1 in sm.get_opcodes():
        if op == "equal":
            for x, y in zip(a_words[i0:i1], b_words[j0:j1]):
                # lead and trail marks of an anchored word are compared as one sequence
                compare(x[1], y[1], True)
        else:
            compare([m for _, ms in a_words[i0:i1] for m in ms], [m for _, ms in b_words[j0:j1] for m in ms], False)
    # a mark the renderer moved is not lost: set apart from its word ("mins…" -> "mins …"), or carried to another word of the
    # same reading ("15th." -> "fifteenth August."). Pair a lost with an added mark of the same literal, nearest in relative position
    # (within 0.15 of the reply), solo marks first.
    n_in, n_out = max(len(a_words), 1), max(len(b_words), 1)
    adds = [e for e in events if e["kind"] == "added"]
    for l in [e for e in events if e["kind"] == "lost"]:
        cands = [a for a in adds if a["kind"] == "added" and norm(a["mark"]) == norm(l["mark"]) and l["cat"] != "bracket"
                 and abs(l["wi"] / n_in - a["wi"] / n_out) <= 0.15]
        if not cands:
            continue
        a = min(cands, key=lambda a: (not a.get("solo"), abs(l["wi"] / n_in - a["wi"] / n_out)))
        l["kind"], l["to"], l["moved"] = "kept", a["mark"], True
        a["kind"] = "moved_dup"
    abbr_cores = {m["core"] for _, ms in a_words for m in ms if str(m.get("fact", "")).startswith("abbr-dot")}
    for a in events:                           # an abbreviation's own dot the output still writes ("Inv." kept as "Inv.")
        if a["kind"] == "added" and a["cat"] == "sentence" and a.get("core") in abbr_cores:
            a["kind"] = "moved_dup"
    return [e for e in events if e["kind"] != "moved_dup"]


def reading_cover(out, recs):
    """output word indexes inside the reading of a fact span (records' text, matched in order as a word run)"""
    ow = out.split()
    cover, cur = set(), 0
    for x in recs:
        rw = x.get("text", "").split()
        if not rw:
            continue
        for a in range(cur, len(ow) - len(rw) + 1):
            if all(re.sub(r"[^\w]", "", ow[a + t]) == re.sub(r"[^\w]", "", rw[t]) for t in range(len(rw))):
                cover.update(range(a, a + len(rw)))
                cur = a + len(rw)
                break
    return cover


def events_for(text, labels, out, side_labels=True):
    aw = word_marks(text.split(), labels, "in" if labels is not None else "out")
    bw = word_marks(out.split(), None, "out")
    return align(aw, bw)


def load_rows():
    txt = {}
    for p in ("clean", "devr", "handwritten"):
        for r in jsonl.read(EVAL_DATA / p / "final.jsonl"):
            txt[r["id"]] = r["text"]
    from eval.runner.data import gold_labels, v7_tags
    sets = {}
    for s in ("val", "test", "devr", "hw"):
        rows = []
        for r in jsonl.read(LABELS_V7 / f"{s}.jsonl"):
            text = " ".join(r["tokens"])
            rows.append({"id": r["id"], "pair": r["pair"], "text": text, "labels": v7_tags(r)["labels"]})
        sets[s] = rows
    rows = []
    for r in jsonl.read(EVAL_DATA / "bhojpuri" / "final.jsonl"):
        if r.get("split") != "validation":
            continue
        rows.append({"id": r["id"], "pair": r["pair"], "text": " ".join(r["text"].split()), "labels": gold_labels(r)})
    sets["bho"] = rows
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from frontend.common.sanitize import sanitize
    from frontend.planner import render as plan_render
    from frontend.renderer.render import render as span_render
    from shared.paths import ROOT
    out_dir = ROOT / "outputs" / "punct_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = load_rows()
    allev, errs = [], collections.Counter()
    labels_c = None
    for sname, rows in sets.items():
        if args.limit:
            rows = rows[:args.limit]
        for r in rows:
            text, labels, pair = r["text"], r["labels"], r["pair"]
            base = {"set": sname, "id": r["id"]}
            # stage 1: the sanitizer alone
            try:
                san = sanitize(text)
                for e in events_for(text, None, san):
                    allev.append(dict(e, **base, stage="sanitizer", input=text, output=san))
            except Exception:  # noqa: BLE001 - broad catch kept as in the run
                errs["sanitize"] += 1
            # stage 2: the renderer (no planner) and the planner + renderer, gold labels, raw text
            outs = {}
            for stage, fn in (("render", span_render), ("plan", plan_render)):
                try:
                    tr = {}
                    o = fn(text, labels, pair, None, None, trace=tr) if stage == "render" else fn(text, labels, pair, None, None, trace=tr)  # noqa: RUF034 - both branches kept as written
                    outs[stage] = (o, tr)
                except Exception:  # noqa: BLE001 - broad catch kept as in the run
                    errs[stage] += 1
                    if errs[stage] < 3:
                        traceback.print_exc()
            try:                                   # stand-in tagger: the rule chunker marks the facts (no gold), the planner + renderer read them
                from eval.experiments.bhojpuri.local_run import labels_for
                cl = labels_for(text)[1]
                if pair.startswith("ta"):
                    cl = [l.replace(".hi", ".ta").replace("HI", "TA") for l in cl]
                tr = {}
                outs["chunker"] = (plan_render(text, cl, pair, None, None, trace=tr), tr)
                labels_c = cl
            except Exception:  # noqa: BLE001 - broad catch kept as in the run
                errs["chunker"] += 1
                labels_c = None
            for stage, (o, tr) in outs.items():
                recs = {(x["i"], x["j"]): x for x in tr.get("rendered", [])}
                cover = reading_cover(o, tr.get("rendered", []))
                for e in events_for(text, labels_c if stage == "chunker" else labels, o):
                    if e["kind"] == "added":
                        e["in_reading"] = e["wi"] in cover
                    link = None
                    if e.get("span") not in (None, "PLAIN") and stage == "render":
                        for (i, j), x in recs.items():
                            if i <= e["wi"] < j:
                                link = x.get("link")
                    allev.append(dict(e, **base, stage=stage, input=text, output=o, link=link))
    print(len(allev), "events", dict(errs), file=sys.stderr)
    analyse(allev, {k: len(v) for k, v in sets.items()}, out_dir)


def cause_of(e, planner_only):
    """a lost / changed mark -> a cause label (the stage that dropped it, as far as the trace and the span show)"""
    if planner_only:
        return "planner rewrite (lost only with the planner)"
    sp, link, pos, c = e.get("span"), e.get("link"), e["pos"], e["cat"]
    if sp not in (None, "PLAIN"):
        where = "span end" if pos == "trail" else "span start"
        return f"fact span {where}: {sp} via {link or 'span reader'}"
    if c == "bracket" and pos == "lead":
        return "plain word: leading bracket/quote dropped"
    if c == "bracket":
        return "plain word: trailing bracket/quote dropped"
    return f"plain word: trailing {c} mark dropped"


def analyse(allev, sizes, out_dir):
    import subprocess
    code = subprocess.run(["git", "-C", str(ROOT_), "diff", "--stat"], capture_output=True, text=True, check=False).stdout
    h = subprocess.run(f"git -C {ROOT_} diff -- frontend | sha1sum", shell=True, capture_output=True, text=True, check=False).stdout.split()[0]
    head = subprocess.run(["git", "-C", str(ROOT_), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    key = lambda e: (e["set"], e["id"], e["wi"], e["mark"], e["kind"])
    lost_render = {key(e) for e in allev if e["stage"] == "render" and e["kind"] in ("lost", "changed")}
    for e in allev:
        e["cause"] = None
        if e["kind"] == "excluded" and e.get("ambiguous") and e["stage"] == "plan":
            ws = e["input"].split()
            nxt = ws[e["wi"] + 1] if e["wi"] + 1 < len(ws) else ""
            kept = bool(nxt) and bool(re.search(r"[.।!?]\s*" + re.escape(nxt.strip(",.!?;:।")), e["output"]))
            e["ambiguous_kept"] = kept
    amb = [e for e in allev if e["kind"] == "excluded" and e.get("ambiguous") and e["stage"] == "plan"]
    tab = collections.defaultdict(lambda: collections.Counter())
    for e in allev:
        st, k = e["stage"], e["kind"]
        c = e["mark"]
        if k == "added":
            k = "added_in_reading" if e.get("in_reading") else "added_other"
        if k == "excluded":
            k = "excluded:" + str(e.get("fact"))
        tab[(st, e["set"], c)][k] += 1
    kinds = ["kept", "lost", "changed", "added_other", "added_in_reading", "excluded:abbr-dot", "excluded:abbr-dot+mark", "excluded:span-internal"]
    with open(out_dir / "by_set_mark.tsv", "w", encoding="utf-8") as f:
        f.write("stage\tset\tmark\tcat\t" + "\t".join(kinds) + "\n")
        for (st, sname, m), c in sorted(tab.items()):
            f.write(f"{st}\t{sname}\t{m}\t{cat(m)}\t" + "\t".join(str(c.get(k, 0)) for k in kinds) + "\n")
    # per set x category summary + affected replies
    summ = collections.defaultdict(lambda: collections.Counter())
    rows_aff = collections.defaultdict(lambda: collections.defaultdict(set))
    for e in allev:
        k = e["kind"]
        ctg = e["cat"]
        summ[(e["stage"], e["set"], ctg)][k if k != "added" else ("added_in_reading" if e.get("in_reading") else "added_other")] += 1
        if k in ("lost", "changed"):
            rows_aff[(e["stage"], e["set"])][ctg].add(e["id"])
            rows_aff[(e["stage"], e["set"])]["any"].add(e["id"])
    causes = collections.defaultdict(list)
    sent_loss = []
    for e in allev:
        if e["stage"] not in ("plan", "chunker") or e["kind"] not in ("lost", "changed"):
            continue
        if e["kind"] == "changed" and e["cat"] == cat(e["to"]):
            continue
        po = e["stage"] == "plan" and key(dict(e, kind=e["kind"])) not in lost_render
        e["cause"] = cause_of(e, po)
        causes[(e["stage"], e["cat"], e["cause"])].append(e)
        if e["cat"] == "sentence":
            sent_loss.append(e)
    with open(out_dir / "sentence_losses.jsonl", "w", encoding="utf-8") as f:
        for e in sent_loss:
            f.write(json.dumps({"stage": e["stage"], "set": e["set"], "id": e["id"], "mark": e["mark"], "kind": e["kind"], "to": e["to"], "cause": e["cause"], "span": e["span"],
                                    "last": e.get("last"), "abbr_stop": e.get("abbr_stop"), "word": e["input"].split()[e["wi"]], "input": e["input"], "output": e["output"]},
                               ensure_ascii=False, sort_keys=True) + "\n")
    L = [f"# punct_audit run\n\ncode state: HEAD {head}, `git diff -- frontend | sha1sum` = {h}\n\n```\n{code}```\n"]
    L.append("## per set (stage `plan` = shipped planner + renderer, gold labels, raw text; `render` = renderer alone; `sanitizer` = sanitize() alone)\n")
    for st in ("plan", "chunker", "render", "sanitizer"):
        L.append(f"### stage {st}\n\n| set | rows | category | kept | lost | changed | added (not a fact reading) | added (inside a fact reading) | replies with a loss/change | excluded (fact-internal) |\n|---|---|---|---|---|---|---|---|---|---|")
        for sname, n in sizes.items():
            for ctg in ("sentence", "clause", "bracket", "ellipsis"):
                c = summ[(st, sname, ctg)]
                ex = sum(v for kk, v in c.items() if kk == "excluded")
                L.append(f"| {sname} | {n} | {ctg} | {c['kept']} | {c['lost']} | {c['changed']} | {c['added_other']} | {c['added_in_reading']} | {len(rows_aff[(st, sname)][ctg])} | {ex} |")
            L.append(f"| {sname} | {n} | any | | | | | | {len(rows_aff[(st, sname)]['any'])} | |")
        L.append("")
    L.append("## causes of lost / changed marks (stage plan), ranked by lost sentence marks then by count\n")
    order = sorted(causes.items(), key=lambda kv: (-sum(1 for e in kv[1] if e["cat"] == "sentence"), -len(kv[1])))
    L.append("| stage | mark class | cause | lost/changed | of which sentence marks | replies |\n|---|---|---|---|---|---|")
    for (stg, ctg, cz), es in order:
        L.append(f"| {stg} | {ctg} | {cz} | {len(es)} | {sum(1 for e in es if e['cat'] == 'sentence')} | {len({(e['set'], e['id']) for e in es})} |")
    L.append("\n## three examples per cause\n")
    random_ = __import__("random").Random(4)
    for (stg, ctg, cz), es in order:
        L.append(f"### [{stg}] {ctg}: {cz} ({len(es)})\n")
        for e in random_.sample(es, min(3, len(es))):
            w = e["input"].split()[e["wi"]]
            L.append(f"- [{e['set']}] mark `{e['mark']}` ({e['kind']}{' -> ' + e['to'] if e['to'] else ''}) on `{w}` span {e['span']}\n  - in: {e['input'][:300]}\n  - out: {e['output'][:300]}")
        L.append("")
    L.append(f"## ambiguous abbreviation dots (not counted above; stage plan)\n\nAn abbreviation dot before a word that could start a sentence (the dot may be a full stop): {len(amb)} of which the output still has a full stop before the next word: {sum(1 for e in amb if e['ambiguous_kept'])}, dropped: {sum(1 for e in amb if not e['ambiguous_kept'])}.\n")
    for e in [e for e in amb if not e["ambiguous_kept"]][:12]:
        L.append(f"- [{e['set']}] `{e['input'].split()[e['wi']]}` ({e['span']}): {e['input'][:160]}  =>  {e['output'][:160]}")
    L.append("")
    L.append("## replies where a SENTENCE mark is lost or changed (stage plan)\n")
    for stg in ("plan", "chunker"):
        sl = [e for e in sent_loss if e["stage"] == stg]
        L.append(f"- stage {stg}: {len(sl)} marks in {len({(e['set'], e['id']) for e in sl})} replies (list in sentence_losses.jsonl)")
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out_dir / "events.jsonl", "w", encoding="utf-8") as f:
        for e in allev:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
    print("summary ->", out_dir / "summary.md", file=sys.stderr)


if __name__ == "__main__":
    main()
