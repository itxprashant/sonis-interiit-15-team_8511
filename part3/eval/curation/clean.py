"""Build the clean set from the raw Gemma build: data/raw/final.jsonl -> data/clean/.

  1. human reviews  data/reviews/*.json (exported from review.html): verdict "drop" removes the row, ok/fix is recorded
  2. patches        data/clean/patches.jsonl: hand / audit fixes, one JSON per line, applied in order
                      {"id", "why", "drop": true}                                  remove the row
                      {"id", "why", "text"?, "facts"?, "others"?, "names"?, "normalised"?}   replace those fields whole
  3. rules          deterministic repairs over every row (see RULES)
  4. validate       validate.check_gold on every changed row; an error a change introduces stops the build

python -m eval.curation.clean                  # writes data/clean/{final.jsonl,stats.md,review.csv,changes.jsonl}
python -m eval.curation.clean check FILE       # validate a patch file instead of data/clean/patches.jsonl (no write)
"""
import argparse
import collections
import copy
import json
import re
import sys
from pathlib import Path

from eval.generator.const import CLEAN_TEST_SHARE, SEED
from eval.generator.validate import base_kind, check_gold
from eval.scoring.text import _range_unit, fold_words, norm
from shared import jsonl
from shared.paths import EVAL_DATA
from shared.rng import rng_for

from .export import review, stats
from .latin_codes import latin_codes, ms_title
from .native_numbers import native_numbers

CLOCK_HI = re.compile(r"^(\s+)(बजे|बजकर|baje|bajey)(?![\w\u0900-\u097f])")
CLOCK_TA = re.compile(r"^(\s+)(மணிக்கு|மணியளவில்|மணி|mani|manikku)(?![஀-௿])")


def rd(p):
    return jsonl.read(p)


def wr(p, rows):
    jsonl.write(p, rows)


def ans_of(r): return {"facts": r["facts"] or [], "others": r["others"] or [], "names": r["names"] or [], "normalised": r["normalised"] or ""}


def is_time(f):
    v = f.get("value") or {}
    if f["cls"] == "DATETIME": return v.get("kind") == "time" or v.get("hour") is not None
    if f["cls"] == "RANGE": return any(isinstance(v.get(k), dict) and (v[k].get("kind") == "time" or v[k].get("hour") is not None) for k in ("from", "to"))
    return False


def _with_clock(reading, word, tamil):
    """readings of a time span that now also covers the following clock word (बजे / மணிக்கு)"""
    r = reading.strip()
    if not re.search(r"[\u0900-\u0bff]", r):                  # English: valid alone; bare clocks also mix ("eight ten बजे")
        return [r] if re.search(r"\b([ap] ?m|o clock|morning|afternoon|evening|night|noon|hours?|hrs|baje|bajkar|bajke)\b", r) else [r, f"{r} {word}"]
    if tamil:
        r = re.sub(r"நிமிட(ம்|ங்கள்)\s+மணிக்கு$", "நிமிடத்துக்கு", r)          # v1 wrote "பத்து மணி ஐந்து நிமிடம் மணிக்கு"
        if "மணி" not in r: return [f"{r} {word}"]
        if word == "மணிக்கு" and r.endswith("மணி"): return [r + "க்கு"]
        if word == "மணிக்கு" and re.search(r"நிமிட(ம்|ங்கள்)$", r): return [re.sub(r"நிமிட(ம்|ங்கள்)$", "நிமிடத்துக்கு", r)]
        return [r]
    if re.search(r"बजे|बजकर|बज के|बजके", r):                      # already has its clock word ("चार बजकर पाँच मिनट सुबह")
        return [r, f"{r} पर"] if r.endswith("मिनट") else [r]
    return [f"{r} {word}"]


def rule_clock_word(r):
    """The clock word after a time belongs to the time span ("10:30PM बजे", "7 மணிக்கு"); v1 often left it outside, so the
    rewrite said it twice ("चार बजकर पाँच मिनट बजे"). Extend the span, its readings and the rewrite."""
    changed, text = False, r["text"]
    for f in r["facts"] or []:
        if not is_time(f) or f["surface"] not in text: continue
        end = text.index(f["surface"]) + len(f["surface"])
        m = (CLOCK_TA if r["pair"] == "ta-en" else CLOCK_HI).match(text[end:])
        if not m: continue
        word = m.group(2); tamil = r["pair"] == "ta-en" and bool(re.search(r"[஀-௿]", word))
        native_word = word if re.search(r"[ऀ-௿]", word) else ("बजे" if r["pair"] == "hi-en" else "மணிக்கு")
        old_pref = f["preferred"]
        f["surface"] = text[text.index(f["surface"]):end + len(m.group(0))]
        out = []
        for x in f["readings"]:
            for y in _with_clock(x, native_word, tamil):
                if norm(y) not in {norm(z) for z in out}: out.append(y)
        f["readings"] = out
        new_pref = _with_clock(old_pref, native_word, tamil)[-1]
        f["preferred"] = new_pref
        nz = r["normalised"]
        for after in (f" {native_word}", f" {word}", ""):            # the rewrite had "<old preferred> <clock word>"
            if after == "" and new_pref in nz: break                  # already right ("நாலு மணிக்கு"): no "மணிக்குக்கு"
            if old_pref + after in nz: r["normalised"] = nz.replace(old_pref + after, new_pref, 1); break
        if new_pref not in r["normalised"]: f["preferred"] = old_pref    # could not place it: keep v1's (still a reading?)
        if norm(f["preferred"]) not in {norm(z) for z in f["readings"]}: f["readings"].insert(0, f["preferred"])
        f.setdefault("note", ""); f["note"] = (f["note"] + " " if f["note"] else "") + "clock word moved into span (v2)"
        changed = True
    return changed


def rule_base_kinds(r):
    """v1 "other" kinds (ABBREV, CODE, PRODUCT, SCORE, SYMBOL, ROMAN, VERSION) -> the tagger's 14 classes (validate.base_kind)"""
    changed = False
    for o in r["others"] or []:
        k = base_kind(o)
        if k != o["kind"]: o.setdefault("kind_v1", o["kind"]); o["kind"] = k; changed = True
    return changed


def _same_words(a, b):
    return fold_words(norm(a).split()) == fold_words(norm(b).split())


def rule_forbidden_overlap(r):
    """A forbidden reading is a MISreading. Some were generated word-for-word equal to an accepted one (audit 2026-11-06: 55 spans, e.g. a
    year whose accepted AND forbidden reading is "two zero one three"; 3 only differ by Tamil sandhi). The scorer let the accepted reading
    win, so the entry never did anything; remove it so the gold does not contradict itself."""
    changed = False
    for s in (r["facts"] or []) + (r["others"] or []):
        keep = [fb for fb in s.get("forbidden", []) if not any(_same_words(fb, a) for a in s.get("readings", []))]
        if len(keep) != len(s.get("forbidden", [])): s["forbidden"] = keep; changed = True
    return changed


_GENERIC_CONNECTOR = {"to", "से", "முதல்"}
_SOURCE_CONNECTOR = {"se": "se", "to": "to", "முதல்": "முதல்", "லிருந்து": "லிருந்து"}


def rule_keep_source_range_words(r):
    """A rewrite must keep the words the reply already says: `10 am se 2 pm` is read `ten a m se two p m`, not `... to ...`; `2-3 days` keeps `days`.
    For every RANGE fact add the readings that carry the surface's own connector (se / to / முதல் / -லிருந்து), its unit word (days, din, hrs, kg)
    and a trailing `tak`, next to the existing ones. Nothing is removed. (Audit 2026-11-06: the gold had translated them, so a frontend
    that left the source word alone was marked wrong.)"""
    changed = False
    for f in r["facts"] or []:
        if f["cls"] != "RANGE": continue
        toks = norm(f["surface"]).split()
        conn = next((_SOURCE_CONNECTOR[t] for t in toks if t in _SOURCE_CONNECTOR), None)
        if conn is None and re.search(r"\d\s*-?\s*லிருந்து", f["surface"]): conn = "லிருந்து"
        unit = next((t for t in toks if _range_unit(t).startswith("§") and _range_unit(t) != "§rupee"), None)
        tak = bool(toks) and toks[-1] in ("tak", "तक")
        have = {norm(x) for x in f["readings"]}
        for x in list(f["readings"]):
            w = x.split()
            variants = []
            if conn:
                variants.append([conn if norm(t) in _GENERIC_CONNECTOR else t for t in w])
            if unit:
                variants.append([unit if _range_unit(norm(t)) == _range_unit(unit) and norm(t) != unit else t for t in w])
            if conn and unit:
                variants.append([unit if _range_unit(norm(t)) == _range_unit(unit) and norm(t) != unit else (conn if norm(t) in _GENERIC_CONNECTOR else t) for t in w])
            if tak and norm(w[-1]) not in ("tak", "तक", "வரை"): variants.append(w + ["tak"])
            for v in variants:
                y = " ".join(v)
                if y != x and norm(y) not in have: have.add(norm(y)); f["readings"].append(y); changed = True
    return changed


# Spoken as a word, a UPI handle is unreadable (okhdfcbank, oksbi, even upi): only spelled forms are right. paytm is a name and stays.
_SPELLED = {"upi": ["u p i"], "ybl": ["y b l"], "ibl": ["i b l"], "axl": ["a x l"], "apl": ["a p l"],
            "oksbi": ["ok s b i", "o k s b i"], "okaxis": ["ok axis", "o k axis"], "okicici": ["ok i c i c i", "o k i c i c i"],
            "okhdfcbank": ["ok h d f c bank", "o k h d f c bank"], "okhdfc": ["ok h d f c", "o k h d f c"]}


def rule_upi_handle_spelled(r):
    """A UPI handle said as one word (`at okhdfcbank`, `at upi`) is wrong; only spelled forms are accepted (decision 2026-11-06; the gold accepted
    run-together forms in ~190 readings and forbade them elsewhere). Each such reading becomes its spelled forms, the run-together one goes to
    `forbidden`, and the gold sentence says the spelled handle."""
    changed = False
    for f in r["facts"] or []:
        if f["cls"] != "EMAIL" or "@" not in f["surface"]: continue
        new, moved = [], []
        for x in f["readings"]:
            m = re.search(r"\b(?:at|rate|of) ([A-Za-z]+)\s*$", x)
            if m and m.group(1).lower() in _SPELLED:
                moved.append(x)
                for sp in _SPELLED[m.group(1).lower()]:
                    y = x[:m.start(1)] + sp
                    if norm(y) not in {norm(z) for z in new}: new.append(y)
            else: new.append(x)
        if not moved: continue
        seen = set(); new = [x for x in new if not (norm(x) in seen or seen.add(norm(x)))]
        old_pref = f["preferred"]; f["readings"] = new
        if old_pref in moved:
            m = re.search(r"\b(?:at|rate|of) ([A-Za-z]+)\s*$", old_pref)
            f["preferred"] = old_pref[:m.start(1)] + _SPELLED[m.group(1).lower()][0]
            r["normalised"] = r["normalised"].replace(old_pref, f["preferred"], 1)
        fb = {norm(x) for x in f.get("forbidden", [])}
        f["forbidden"] = list(f.get("forbidden", [])) + [x for x in moved if norm(x) not in fb]
        changed = True
    return changed


def rule_native_numbers(r):
    """numbers said in the reply's own language (eval/curation/native_numbers.py): preferred + normalised only"""
    return native_numbers(r)


def rule_latin_codes(r):
    """ID / LETTERS spans: Latin letters with native digits also accepted (eval/curation/latin_codes.py): readings only"""
    return latin_codes(r) | ms_title(r)


RULES = [rule_clock_word, rule_base_kinds, rule_keep_source_range_words, rule_upi_handle_spelled, rule_forbidden_overlap,
         rule_native_numbers, rule_latin_codes]


def span_classes(r):
    return [f["cls"] for f in r["facts"] or []] + [o["kind"] for o in r["others"] or []] + (["NAME"] if r["names"] else [])


def finalise(rows, changes):
    """Failed, flagged and near-duplicate (dedupe.json) rows leave the set; every other row is kept and split into "test" (CLEAN_TEST_SHARE, the frozen benchmark)
    and "validation". Rows listed in data/clean/splits.json keep their split, so a new batch never moves test. New rows:
    greedy iterative stratification over (span class x pair): labels are visited rarest first, and
    each still-unassigned row holding the label goes to test while that label's test share of spans is below the
    target, so ORDINAL / PLAIN / RANGE / EMAIL are split ~70/30 like DATETIME. Rows without spans follow (slice x pair).
    Seeded; deterministic."""
    dedupe = json.loads(DEDUPE.read_text(encoding="utf-8"))["drop"] if DEDUPE.exists() else {}      # eval.curation.diversity proposes it
    keep = []
    for r in rows:
        if r["status"] != "ok": changes.append({"id": r["id"], "change": "exclude", "why": "failed checks: " + "; ".join(r["errors"][:2])})
        elif r["flags"]: changes.append({"id": r["id"], "change": "exclude", "why": "flagged: " + "; ".join(r["flags"][:3])})   # decided 2026-11-05: no flagged rows
        elif r["id"] in dedupe: changes.append({"id": r["id"], "change": "exclude", "why": f"near-duplicate (cluster {dedupe[r['id']]}): another row of the same template is kept"})
        else: keep.append(r)
    labels = {r["id"]: collections.Counter((c, r["pair"]) for c in span_classes(r)) for r in keep}
    total = sum(labels.values(), collections.Counter())
    pinned = json.loads(PINNED.read_text(encoding="utf-8")) if PINNED.exists() else {}
    split = {r["id"]: pinned[r["id"]] for r in keep if r["id"] in pinned}
    split.update({r["id"]: "test" for r in keep if r["id"].startswith(TEST_ONLY)})     # forced, and counted in in_test below
    in_test = sum((labels[i] for i, s in split.items() if s == "test"), collections.Counter())
    order = sorted(keep, key=lambda r: r["id"]); rng_for("eval_set", "clean_split", seed=SEED).shuffle(order)
    for lab, _ in sorted(total.items(), key=lambda kv: (kv[1], kv[0])):                 # rarest label first
        for r in order:
            if r["id"] in split or not labels[r["id"]][lab]: continue
            split[r["id"]] = "test" if in_test[lab] < CLEAN_TEST_SHARE * total[lab] else "validation"
            if split[r["id"]] == "test": in_test.update(labels[r["id"]])
    rest = collections.defaultdict(list)
    for r in order:
        if r["id"] not in split: rest[(r["slice"], r["pair"])].append(r)
    for rs in rest.values():
        for k, r in enumerate(rs): split[r["id"]] = "test" if k < round(CLEAN_TEST_SHARE * len(rs)) else "validation"
    for r in keep: r["split"] = split[r["id"]]
    return keep


def apply_patch(r, p):
    for k in ("text", "facts", "others", "names", "normalised"):
        if k in p: r[k] = copy.deepcopy(p[k])
    if "text" in p:                                             # keep the v3e token tags only if the tokens still line up
        toks = p["text"].split()
        if r.get("tokens") and len(toks) == len(r["tokens"]): r["tokens"] = toks
        else: r["tokens"], r["tags"], r["langs"] = toks, None, None; r["flags"] = list(r["flags"]) + ["tags_stale"]
    for f in r["facts"] or []:
        f.setdefault("dropped", []); f.setdefault("verdicts", []); f.setdefault("suggested", []); f.setdefault("note", "")
    for n in r["names"] or []: n.setdefault("ref_wav", None)


RAW, RAW_BALANCE, RAW_EXTRA, CLEAN, REVIEWS = (EVAL_DATA / x for x in ("raw", "raw_balance", "raw_extra", "clean", "reviews"))
TEST_ONLY = ("extra:",)                                           # id prefixes that always go to test (the extra slice, BALANCE_PLAN.md)
DEDUPE = CLEAN / "dedupe.json"                                    # rows over the per-template cap: decided from dedupe_proposal.json
PINNED = CLEAN / "splits.json"                                    # id -> split of every row already split: never moves


def build(patches=None, write=True):
    rows = rd(RAW / "final.jsonl")
    for extra in (RAW_BALANCE, RAW_EXTRA):                          # optional frozen slices: read only when present
        if (extra / "final.jsonl").exists(): rows += rd(extra / "final.jsonl")
    by = {r["id"]: r for r in rows}
    before = {r["id"]: set(check_gold(r, ans_of(r))[0]) for r in rows}     # only errors a change introduces stop the build
    changes, touched, dropped = [], set(), set()
    for f in sorted(REVIEWS.glob("*.json")):
        with open(f, encoding="utf-8") as opened:
            for rid, v in json.load(opened)["reviews"].items():
                if rid not in by: sys.exit(f"{f.name}: unknown id {rid}")
                if v.get("verdict") == "drop": dropped.add(rid); changes.append({"id": rid, "change": "drop", "why": f"review {f.name}: {v.get('comment') or 'drop'}"})
                elif v.get("verdict") in ("ok", "fix"): by[rid]["human"] = {"verdict": v["verdict"], "comment": (v.get("comment") or "").strip(), "review": f.name}
    plist = rd(patches or CLEAN / "patches.jsonl") if (patches or (CLEAN / "patches.jsonl").exists()) else []
    for p in plist:
        if p["id"] not in by: sys.exit(f"patch for unknown id {p['id']}")
        if p.get("drop"): dropped.add(p["id"]); changes.append({"id": p["id"], "change": "drop", "why": p.get("why", "")}); continue
        apply_patch(by[p["id"]], p); touched.add(p["id"]); changes.append({"id": p["id"], "change": "patch", "fields": sorted(set(p) - {"id", "why"}), "why": p.get("why", "")})
    for r in rows:
        if r["id"] in dropped: continue
        for rule in RULES:
            if rule(r): touched.add(r["id"]); changes.append({"id": r["id"], "change": rule.__name__})
    bad = []
    for rid in sorted(touched - dropped):
        r = by[rid]; errs, _flags = check_gold(r, ans_of(r))
        new = [e for e in errs if e not in before[rid]]
        if new: bad.append((rid, new))
        r["errors"] = errs; r["status"] = "ok" if not errs else r["status"]
        r["flags"] = [x for x in r["flags"] if not x.startswith(("check_error", "check_failed"))] if r["human"] or rid in {p["id"] for p in plist} else r["flags"]
    for rid, errs in bad: print(f"  {rid}: " + " | ".join(errs[:4]), file=sys.stderr)
    if bad:
        print(f"raw -> clean: invalid {len(bad)}", file=sys.stderr); sys.exit(1)
    final = finalise([r for r in rows if r["id"] not in dropped], changes)
    c = collections.Counter((r["pair"], r["split"]) for r in final)
    print(f"raw -> clean: {len(rows)} rows, dropped {len(dropped)}, changed {len(touched - dropped)}, kept {len(final)}: "
          + ", ".join(f"{p} {s} {n}" for (p, s), n in sorted(c.items())), file=sys.stderr)
    if write:
        for f in CLEAN.glob("midterm.*.jsonl"): f.unlink()        # the mid-term set is data/handwritten
        wr(CLEAN / "final.jsonl", final); wr(CLEAN / "changes.jsonl", changes)
        stats(final, CLEAN); review(final, CLEAN)
    return final, changes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["build", "check"], default="build")
    ap.add_argument("patches", nargs="?", help="check: the patch file to validate")
    a = ap.parse_args(argv)
    if a.cmd == "check": build(patches=Path(a.patches), write=False)
    else: build()


if __name__ == "__main__":
    main()
