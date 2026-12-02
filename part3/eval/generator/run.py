"""Build the Part 3 eval set. Stages (each reads the previous stage's file in $EVAL_SET_OUT and writes its own):

  prepare    seeds.jsonl (real + legacy) and briefs.jsonl (grid + trap + abbr)                         no model
  write      written.jsonl: Gemma WRITE per brief, placeholder checks, one FIX turn                     Gemma
  vet        vetted.jsonl (--set devr only): realism critic + blind meaning check, up to 2 rewrites      Gemma
  assemble   rows.jsonl: seeds + written replies, dedupe (each other + training templates), splits      no model
  tag        tags.jsonl: gold token tags with Member B's frozen prompt v3e (const.TAG_PROMPT)              Gemma
  normalise  gold.jsonl: Gemma NORMALISE, code checks, one FIX turn, parser flags                       Gemma
  check      checked.jsonl: Gemma CHECK verdicts applied (non-ok readings moved to `dropped`)           Gemma
  export     final.jsonl, stats.md, review.csv, midterm/{inputs,answers}/                               no model

  python -m eval.generator.run all [--fake] [--limit N] [--url http://127.0.0.1:8000/v1] [--workers 64]

--limit N keeps N items per (slice, pair) for a smoke run. --fake uses a stand-in model (shape test only).
Every Gemma call is cached (llm.py), so rerunning a stage or `all` after a crash only does the missing calls.
"""
import argparse
import collections
import importlib.util
import json
import os
import re
import sys

from eval.curation.export import midterm, review, stats
from eval.scoring.p3bridge import parser_flags
from eval.scoring.text import malayalam_to_tamil, norm
from shared import jsonl
from shared.paths import EVAL_DATA
from shared.rng import rng_for

from . import devr as DV
from . import prompts as P
from .balance import build as build_balance
from .briefs import build as build_briefs
from .const import (
    GEMMA_V1,
    MIDTERM_SLICES,
    OUT,
    SEED,
    SPLIT_SHARE,
    TAG_PROMPT,
    TRAIN_TEMPLATES,
    VLLM_URL,
)
from .contrasts import family_options, meaning
from .extra import build as build_extra
from .llm import Client, Fake, parse_json
from .readings import settle_row
from .select_seeds import jaccard, select, style_pool, trigrams
from .validate import check_gold, fill
from .values import expand_id, heard_matches, parts_match, policy_violation


def rd(name):
    return jsonl.read(OUT / name)


def wr(name, rows):
    tmp = OUT / (name + ".tmp")
    jsonl.write(tmp, rows)
    os.replace(tmp, OUT / name); print(f"  wrote {name}: {len(rows)} rows", flush=True)


def limit(rows, n):
    """n items per (slice, pair), spread evenly over each stratum (so a smoke run sees many traps, not just the first)"""
    if not n: return rows
    strata = collections.defaultdict(list)
    for r in rows: strata[(r["slice"], r["pair"])].append(r)
    keep = set()
    for rs in strata.values():
        step = len(rs) / min(n, len(rs))
        keep |= {id(rs[int(i * step)]) for i in range(min(n, len(rs)))}
    return [r for r in rows if id(r) in keep]


# ----------------------------------------------------------------------------------------------------------- stages
def limit_groups(rows, n):
    """dev-R smoke: n contrast groups / rows per (slice, pair), keeping both replies of a group"""
    if not n: return rows
    first = {}
    for r in rows: first.setdefault(r["group"], r)
    keep = {g["group"] for g in limit(list(first.values()), n)}
    return [r for r in rows if r["group"] in keep]


def prepare(a, llm):
    if a.set == "devr":                                         # generated rows only; style refs avoid every eval row
        used = {r["id"] for r in existing_rows()}
        wr("seeds.jsonl", []); wr("briefs.jsonl", limit_groups(DV.build(), a.limit)); wr("style.jsonl", style_pool(GEMMA_V1, used))
        return
    if a.set == "balance":                                      # generated rows only; style refs still avoid every seed in the set
        used = {r["id"] for r in existing_rows() if r["source"] != "gemma"}
        wr("seeds.jsonl", []); wr("briefs.jsonl", limit(build_balance(), a.limit)); wr("style.jsonl", style_pool(GEMMA_V1, used))
        return
    if a.set == "extra":                                        # test-only slice (BALANCE_PLAN.md): avoids every eval row, raw_balance included
        used = {r["id"] for r in existing_rows(EXISTING_SETS) if r["source"] != "gemma"}
        wr("seeds.jsonl", []); wr("briefs.jsonl", limit(build_extra(), a.limit)); wr("style.jsonl", style_pool(GEMMA_V1, used))
        return
    all_seeds = select(GEMMA_V1)
    seeds, briefs = limit(all_seeds, a.limit), limit(build_briefs(), a.limit)
    wr("seeds.jsonl", seeds); wr("briefs.jsonl", briefs)
    wr("style.jsonl", style_pool(GEMMA_V1, {s["id"] for s in all_seeds}))


EXISTING_SETS = ("raw", "raw_balance")          # an extra run must also avoid the balance rows (a balance run sees raw only, as before)


def existing_rows(sets=("raw",)):
    """the rows already in the eval set (a balance / extra run must not duplicate them)"""
    out = []
    for name in sets:
        p = EVAL_DATA / name / "final.jsonl"
        if p.exists():
            out += jsonl.read(p)
    return out


NORMALISE_FIXES = 2                             # repair turns after a NORMALISE answer that fails the hard checks: a row that
                                                # still fails drops out, and hard rows fail most, so give them two chances
WRITE_FIXES = 2                                 # repair turns after a WRITE that fails the placeholder checks
N_STYLE = 3                                     # real style references per WRITE call


def style_refs(briefs):
    style = collections.defaultdict(list)
    for s in rd("style.jsonl"): style[s["pair"]].append(s["text"])
    return {b["id"]: rng_for("eval_set", "style_pick", b["id"], seed=SEED).sample(style[b["pair"]], min(N_STYLE, len(style[b["pair"]])))
            for b in briefs}


def write(a, llm):
    briefs = rd("briefs.jsonl"); refs_of = style_refs(briefs)

    def attempt(b, msgs):
        reply = llm.chat(msgs, max_tokens=300); text, errs = fill(b, reply)
        return reply, text, errs

    def one(b, extra=None):
        """extra = (previous reply, problems) for a diversity rewrite"""
        refs = refs_of[b["id"]]
        msgs = P.write_messages(b, refs) if extra is None else P.write_fix_messages(b, extra[0], extra[1], refs)
        reply, text, errs = attempt(b, msgs); tries = [{"reply": reply, "errors": errs}]
        for _ in range(WRITE_FIXES):
            if not errs: break
            reply, text, errs = attempt(b, P.write_fix_messages(b, reply, errs, refs)); tries.append({"reply": reply, "errors": errs})
        return {"id": b["id"], "slice": b["slice"], "pair": b["pair"], "text": text, "reply": reply, "status": "ok" if not errs else "failed", "tries": tries}

    def run(items):
        res = llm.map(lambda x: one(*x), items)
        return [r if isinstance(r, dict) else {"id": x[0]["id"], "slice": x[0]["slice"], "pair": x[0]["pair"], "text": "", "reply": "",
                                                   "status": "error", "tries": [repr(r)]} for x, r in zip(items, res)]

    by_id = {b["id"]: b for b in briefs}
    out = {r["id"]: r for r in run([(b, None) for b in briefs])}
    for rnd in range(DIVERSITY_ROUNDS):                         # rewrite replies that look like others, then re-check
        bad = diversity_problems(list(out.values()), refs_of)
        print(f"  diversity round {rnd + 1}: {len(bad)} replies too similar to others", flush=True)
        if not bad: break
        for r in run([(by_id[i], (out[i]["reply"], probs)) for i, probs in bad.items()]):
            r["rewrites"] = out[r["id"]].get("rewrites", 0) + 1
            if r["status"] == "ok": out[r["id"]] = r
    for i, probs in diversity_problems(list(out.values()), refs_of).items(): out[i]["low_diversity"] = probs
    out = [out[b["id"]] for b in briefs]
    assert len(out) == len(briefs)
    wr("written.jsonl", out); report("write", out)


DIVERSITY_ROUNDS = 2
OPENER_CAP = 2                    # at most 2 replies per pair may share their first three words (placeholders ignored)
SIM_LIMIT = 0.4                   # word-trigram Jaccard with an earlier reply or with its own style references


def _shape(reply):
    return re.sub(r"\{[FXAN]\d+\}", "<p>", reply.lower())


def diversity_problems(rows, refs_of):
    """-> {id: [problem, ...]} for replies whose opening is overused or whose trigrams overlap an earlier reply"""
    bad = collections.defaultdict(list)
    for pair in ("hi-en", "ta-en"):
        openers, kept = collections.Counter(), []
        for r in sorted((r for r in rows if r["pair"] == pair and r["status"] == "ok"), key=lambda r: r["id"]):
            s = _shape(r["reply"]); op = " ".join(re.sub(r"[^\w<> ]", " ", s).split()[:3]); g = trigrams(s)
            if openers[op] >= OPENER_CAP: bad[r["id"]].append(f'{openers[op]} other replies already start with "{op}": open differently')
            sim = [o for o, og in kept if jaccard(g, og) >= SIM_LIMIT]
            if sim: bad[r["id"]].append(f'too similar to another reply: "{sim[0][:160]}"; use a different structure and wording')
            ref_sim = [x for x in refs_of[r["id"]] if jaccard(g, trigrams(x.lower())) >= SIM_LIMIT]
            if ref_sim: bad[r["id"]].append(f'copies a style reference: "{ref_sim[0][:160]}"; write your own sentence')
            openers[op] += 1; kept.append((r["reply"], g))
    return dict(bad)


VET_ROUNDS = 2                    # dev-R: rewrites after a failed critic / blind check; then the reply drops
VET_MIN = 4                       # every critic axis must score at least this
N_EXEMPLARS = 4                   # hand-written rows shown to the critic as the standard


def exemplars():
    rows = jsonl.read(EVAL_DATA / "handwritten" / "final.jsonl")
    out = {}
    for pair in ("hi-en", "ta-en"):
        rs = sorted(r["text"] for r in rows if r["pair"] == pair and len(r["text"].split()) >= 18)
        rng_for("devr", "exemplars", pair, seed=SEED).shuffle(rs); out[pair] = rs[:N_EXEMPLARS]
    return out


def blind_options(b, p):
    """shuffled meanings of the planted item's family + 'cannot tell'; -> (options, index of the true one)"""
    keys = [k for k in family_options(p["meaning"]) if b["pair"] in meaning(k)["pairs"]]
    if p["meaning"] not in keys: return [], -1                  # a single: no family to choose from
    rng_for("devr", "blind", b["id"], p["key"], seed=SEED).shuffle(keys)
    return [meaning(k)["what"] for k in keys] + ["cannot tell from the message"], keys.index(p["meaning"])


def vet(a, llm):
    """dev-R gates G2 (realism critic) and G3 (blind meaning check). A reply with any critic axis below VET_MIN, or a planted
    contrast item that a fresh reader assigns to another meaning (or 'cannot tell'), is rewritten with the problems, at most
    VET_ROUNDS times; then it drops (status vet_failed)."""
    if a.set != "devr": return
    briefs = {b["id"]: b for b in rd("briefs.jsonl")}; refs_of = style_refs(list(briefs.values())); ex = exemplars()

    def judge(b, text):
        probs, info = [], {}
        try:
            c = parse_json(llm.chat(P.critic_messages(b["pair"], b["domain"], b["register"], text, ex[b["pair"]], b.get("english_only", False)), max_tokens=300, json_mode=True))
            sc = {k: int(c.get(k, 0)) for k in ("agent", "mixing", "formats", "clarity")}
        except Exception as e:  # noqa: BLE001 - the failure is recorded and the run goes on
            c, sc = {"problem": f"critic unparsable: {e!r}"[:80]}, {}
        info["critic"] = dict(sc, problem=c.get("problem", ""))
        low = [k for k in ("agent", "mixing", "formats", "clarity") if sc.get(k, 0) < VET_MIN]
        if low: probs.append(f"a reviewer scored it low on {', '.join(low)}: {c.get('problem') or 'make it read like a real agent message'}")
        info["blind"] = []
        for p in b.get("planted") or []:
            opts, true = blind_options(b, p)
            if len(opts) < 3: continue                          # a single with no family: nothing to choose between
            try: got = int(parse_json(llm.chat(P.blind_messages(b["pair"], text, p["surface"], opts), max_tokens=200, json_mode=True)).get("choice", 0)) - 1
            except Exception: got = -1  # noqa: BLE001 - the failure is recorded and the run goes on
            info["blind"].append({"surface": p["surface"], "want": true, "got": got, "ok": got == true})
            if got != true:
                probs.append(f'a reader could not tell that "{p["surface"]}" is {meaning(p["meaning"])["what"]}'
                             + (f' (they read it as: {opts[got]})' if 0 <= got < len(opts) - 1 else "")
                             + ". Make it clear from the topic and the words around it, the way a real agent message would, without explaining the notation")
        return probs, info

    def one(w):
        if w["status"] != "ok": return dict(w, vet=None)
        b, hist = briefs[w["id"]], []
        for rnd in range(VET_ROUNDS + 1):
            probs, info = judge(b, w["text"]); hist.append(info)
            if not probs: return dict(w, vet=hist, vet_rounds=rnd)
            if rnd == VET_ROUNDS: return dict(w, vet=hist, vet_rounds=rnd, status="vet_failed")
            msgs = P.write_fix_messages(b, w["reply"], probs, refs_of[b["id"]]); reply = llm.chat(msgs, max_tokens=300); text, errs = fill(b, reply)
            if errs:                                            # one placeholder repair, as in WRITE
                reply = llm.chat(P.write_fix_messages(b, reply, errs, refs_of[b["id"]]), max_tokens=300); text, errs = fill(b, reply)
            if errs: return dict(w, vet=hist, vet_rounds=rnd, status="vet_failed", vet_errors=errs)
            w = dict(w, reply=reply, text=text)
    written = rd("written.jsonl"); res = llm.map(one, written)
    out = [x if isinstance(x, dict) else dict(w, status="error", vet=[repr(x)]) for w, x in zip(written, res)]
    wr("vetted.jsonl", out); report("vet", out)
    rounds = collections.Counter((r["slice"], r.get("vet_rounds")) for r in out if r.get("vet"))
    print("  vet rounds by slice:", dict(sorted(rounds.items(), key=str)), flush=True)


def eval_texts():
    """every eval / hand-written reply (dev-R must not repeat any of them)"""
    out = []
    for name in ("raw/final.jsonl", "raw_balance/final.jsonl", "clean/final.jsonl", "handwritten/final.jsonl"):
        p = EVAL_DATA / name
        if p.exists():
            with open(p, encoding="utf-8") as handle:
                out += [json.loads(l)["text"] for l in handle if l.strip()]
    extra = os.environ.get("DEVR_DEDUPE", "")                  # ":"-separated jsonl[.gz] files with "text" (submit -v splits on commas)
    for path in [x for x in extra.split(":") if x]:
        import gzip
        with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
            out += [json.loads(l).get("text", "") for l in f if l.strip()]
    return out


def assemble(a, llm):
    seeds, briefs = rd("seeds.jsonl"), {b["id"]: b for b in rd("briefs.jsonl")}
    rows = [dict(s, brief=None) for s in seeds]
    for w in rd("vetted.jsonl" if a.set == "devr" else "written.jsonl"):
        b = briefs[w["id"]]
        rows.append({"id": w["id"], "slice": w["slice"], "pair": w["pair"], "source": "gemma", "gemma_split": None, "text": w["text"],
                         "brief": b, "status": w["status"]})
    train = []
    with open(TRAIN_TEMPLATES, encoding="utf-8") as handle:
        for line in handle:
            m = json.loads(line)["markup"]; train.append(trigrams(re.sub(r"\{[^}]*\}|[\[\]]", " ", m)))
    kept = []
    grams = [trigrams(r["text"]) for r in existing_rows(EXISTING_SETS if a.set == "extra" else ("raw",))] if a.set in ("balance", "extra") else []
    outside = [trigrams(t) for t in eval_texts()] if a.set == "devr" else []
    if a.set == "devr":                                         # inverted index: only candidates sharing a trigram are compared
        index = collections.defaultdict(set)
        for k, g in enumerate(outside):
            for t in g: index[t].add(k)
    for r in rows:
        if r.get("status", "ok") != "ok": r["drop"] = "write_failed" if r.get("status") != "vet_failed" else "vet_failed"
        else:
            g = trigrams(r["text"])
            hits = collections.Counter(k for t in g for k in index.get(t, ())) if a.set == "devr" else {}
            near_out = any(jaccard(g, outside[k]) >= 0.5 for k, h in hits.items() if 2 * h >= len(g))   # J >= .5 needs half of g shared
            if any(jaccard(g, t) >= 0.5 for t in train): r["drop"] = "near_training_template"
            elif near_out: r["drop"] = "near_eval_or_training"
            elif any(jaccard(g, o) >= 0.5 for o in grams): r["drop"] = "near_duplicate"
            else: grams.append(g)
        kept.append(r)
    split = (DV.assign_splits if a.set == "devr" else assign_splits)([r for r in kept if not r.get("drop")])
    for r in kept: r["split"] = split.get(r["id"])
    wr("rows.jsonl", kept)
    print("  dropped:", dict(collections.Counter(r.get("drop") for r in kept if r.get("drop"))), flush=True)


def assign_splits(rows):
    out, strata = {}, collections.defaultdict(list)
    for r in rows: strata[(r["slice"], r["pair"])].append(r)
    for (sl, pair), rs in sorted(strata.items()):
        rs = sorted(rs, key=lambda r: r["id"]); rng_for("eval_set", "split", sl, pair, seed=SEED).shuffle(rs)
        forced = [r for r in rs if r.get("gemma_split") == "dev"]; free = [r for r in rs if r.get("gemma_split") != "dev"]
        for r in forced: out[r["id"]] = "dev"
        n_mid = round(SPLIT_SHARE["midterm"] * len(rs)) if sl in MIDTERM_SLICES else 0
        n_dev = max(0, round(SPLIT_SHARE["dev"] * len(rs)) - len(forced))
        for k, r in enumerate(free): out[r["id"]] = "midterm" if k < n_mid else ("dev" if k < n_mid + n_dev else "test")
    return out


def live(rows):
    return [r for r in rows if not r.get("drop")]


def augment(ans, pair):
    """add the mechanical single-digit readings of every ID / phone fact (validate.expand_id); recorded in `generated`.
    ta-en: repair Tamil written in Malayalam letters (validate.malayalam_to_tamil)."""
    if pair == "ta-en":
        fix = malayalam_to_tamil
        ans["normalised"] = fix(ans.get("normalised") or "")
        for s in (ans.get("facts") or []) + (ans.get("others") or []):
            s["preferred"] = fix(s.get("preferred") or ""); s["readings"] = [fix(r) for r in s.get("readings") or []]
    for s in ans.get("facts") or []:
        if s.get("cls") in ("ID", "PHONE") and isinstance(s.get("value"), dict) and s["value"].get("chars"):
            gen = [g for g in expand_id(s["value"]["chars"], pair) if norm(g) not in {norm(r) for r in s.get("readings") or []}]
            s["readings"] = list(s.get("readings") or []) + gen; s["generated"] = gen
    return ans


def dedupe(ans):
    """drop repeated readings (same words after listener normalisation), keeping the first"""
    for s in (ans.get("facts") or []) + (ans.get("others") or []):
        seen, out = set(), []
        for r in s.get("readings") or []:
            if norm(r) not in seen: seen.add(norm(r)); out.append(r)
        s["readings"] = out
    return ans


def tag(a, llm):
    rows = live(rd("rows.jsonl"))
    if a.fake: tp = None
    elif not os.path.exists(TAG_PROMPT):
        print(f"WARNING: tagging prompt not found at {TAG_PROMPT}; gold tags skipped", flush=True); wr("tags.jsonl", []); return
    else:
        spec = importlib.util.spec_from_file_location("tag_prompt_v3e", TAG_PROMPT); tp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tp)
    def one(r):
        toks = r["text"].split(); item = {"id": r["id"], "pair": r["pair"], "tokens": toks}
        msgs = tp.build_messages(item) if tp else [{"role": "system", "content": "tag"}, {"role": "user", "content": "\n".join(f"{i + 1} {t}" for i, t in enumerate(toks))}]
        out = llm.chat(msgs, max_tokens=14 * len(toks) + 64)
        if tp: tags, langs, st = tp.parse(out, len(toks))
        else: tags, langs, st = ["PLAIN"] * len(toks), ["en"] * len(toks), "ok"
        return {"id": r["id"], "tokens": toks, "tags": tags, "langs": langs, "status": st}
    res = llm.map(one, rows)
    out = [x if isinstance(x, dict) else {"id": r["id"], "status": "error", "error": repr(x)} for r, x in zip(rows, res)]
    assert len(out) == len(rows)
    wr("tags.jsonl", out); report("tag", out)


def normalise(a, llm):
    rows = live(rd("rows.jsonl"))
    def one(r):
        item = {"pair": r["pair"], "text": r["text"], "note": (r["brief"] or {}).get("note"), "abbrs": (r["brief"] or {}).get("abbrs")}
        raw = llm.chat(P.normalise_messages(item), max_tokens=6000, json_mode=True); tries = []
        for attempt in range(NORMALISE_FIXES + 1):
            try:
                ans = dedupe(augment(parse_json(raw), r["pair"])); errs, flags = check_gold(r, ans)
                planted = DV.gold_problems(r["brief"], ans) if (r.get("brief") or {}).get("planted") else []
            except Exception as e: ans, errs, flags, planted = None, [f"not valid JSON: {e}"], [], []  # noqa: BLE001 - the failure is recorded and the run goes on
            tries.append({"errors": errs, "planted": planted})
            if not (errs + planted) or attempt == NORMALISE_FIXES: break
            raw = llm.chat(P.normalise_fix_messages(item, raw, errs + planted), max_tokens=6000, json_mode=True)
        flags = flags + [f"planted:{x}"[:200] for x in planted]     # dev-R: our regexes check the gold, they do not define it
        notes = []
        if ans and not errs:                                   # our parser: a value disagreement routes to a person;
            pf = parser_flags(ans)                             # readings it cannot parse are only noted (Tamil, pairs)
            flags += [f for f in pf if f.startswith("value_vs_parser")]; notes = [f for f in pf if not f.startswith("value_vs_parser")]
        return {"id": r["id"], "gold": ans, "status": "ok" if ans and not errs else "failed", "errors": errs, "flags": flags, "notes": notes,
                    "tries": tries, "raw": None if not errs else raw[:4000]}
    res = llm.map(one, rows)
    out = [x if isinstance(x, dict) else {"id": r["id"], "gold": None, "status": "error", "errors": [repr(x)], "flags": []} for r, x in zip(rows, res)]
    assert len(out) == len(rows)
    wr("gold.jsonl", out); report("normalise", out)


def check(a, llm):
    """Gemma transcribes each reading back to a written value ("heard"); CODE compares it with the gold value and applies
    the clear-cut policy rules. A reading is dropped only by those two objective tests. Gemma's own verdicts
    (policy / unnatural) are stored for the human pass but never drop anything: the smoke run showed them right only
    about half the time."""
    rows = {r["id"]: r for r in live(rd("rows.jsonl"))}; gold = rd("gold.jsonl")
    def one(g):
        if g["status"] != "ok": return dict(g, check=None)
        ans, flags, notes = g["gold"], list(g["flags"]), list(g.get("notes") or [])
        facts = [s for s in ans["facts"] if s.get("readings")]
        for s in facts:                                         # 1) mechanical policy filter
            bad = [(r, policy_violation(s, r)) for r in s["readings"]]
            s["dropped"] = [{"reading": r, "why": w} for r, w in bad if w]
            s["readings"] = [r for r, w in bad if not w] or [s["preferred"]]
        if not facts: return dict(g, gold=ans, flags=flags, notes=notes, check="no_facts")
        try:
            obj = parse_json(llm.chat(P.check_messages(rows[g["id"]], facts), max_tokens=4000, json_mode=True))
            res = obj.get("facts") or obj.get("spans") or next((x for x in obj.values() if isinstance(x, list)), [])
            res = [v for v in res if isinstance(v, dict)]
        except Exception as e: return dict(g, gold=ans, check=None, flags=flags + [f"check_failed:{e!r}"[:80]], notes=notes)  # noqa: BLE001 - any failure maps to the fallback value
        by_surface = {str(v.get("surface", "")).strip(): v for v in res if isinstance(v, dict)}
        pairs = [(s, by_surface.get(s["surface"].strip())) for s in facts]           # match by surface, never by position
        if any(v is None for _, v in pairs):
            if len(res) == len(facts): pairs = list(zip(facts, res))                 # surfaces re-typed but count agrees
            else: notes.append("check_unmatched"); pairs = [(s, v) for s, v in pairs if v is not None]
        results, disputed = {}, []                              # phase A: first look ("heard")
        for s, v in pairs:
            heard, verdicts = v.get("heard") or [], v.get("verdicts") or []
            if len(heard) != len(s["readings"]): notes.append(f"check_heard_count:{s['surface']}"); continue
            res_s = []
            for r, h in zip(s["readings"], heard):
                ok = heard_matches(s, h)
                if ok is None: notes.append(f"heard_unparsed:{s['surface']}")
                if ok is False and s["cls"] in ("ID", "PHONE", "MONEY"): disputed.append((s, r, h)); ok = "disputed"
                res_s.append([r, h, ok])
            results[id(s)] = (s, v, verdicts, res_s)
        second = {}                                             # phase B: step-by-step second look at disputed readings
        if disputed:
            try:
                items = parse_json(llm.chat(P.recheck_messages([(s, r) for s, r, _ in disputed]), max_tokens=3000, json_mode=True)).get("items") or []
                by_n = {int(x.get("n", 0)): x.get("parts") or [] for x in items if isinstance(x, dict)}
                for k, (s, r, _) in enumerate(disputed): second[(id(s), r)] = parts_match(s, by_n.get(k + 1, []))
            except Exception as e:  # noqa: BLE001 - the failure is recorded and the run goes on
                notes.append(f"recheck_failed:{e!r}"[:80])
        for s, v, verdicts, res_s in results.values():          # phase C: decide; drop only if BOTH looks disagree
            keep = []
            for r, h, ok in res_s:
                if ok == "disputed":
                    ok = second.get((id(s), r))
                    if ok: notes.append(f"kept_by_recheck:{s['surface']}")
                    ok = ok if ok is not None else False        # second look unparseable: keep the first verdict
                if ok is False: s["dropped"].append({"reading": r, "why": "value", "heard": h})
                else: keep.append(r)
            s["verdicts"] = [{"reading": r, "verdict": x} for (r, _, _), x in zip(res_s, verdicts) if x != "ok"]
            if any(d["reading"] == s["preferred"] for d in s["verdicts"]): flags.append(f"preferred_disputed:{s['surface']}")
            if s["preferred"] not in keep: flags.append(f"preferred_dropped:{s['surface']}"); keep = [s["preferred"]] + keep
            s["readings"] = keep
            if len(keep) < 3: flags.append(f"few_readings_left:{s['surface']}")
            s["suggested"] = [m for m in (v.get("missing") or []) if m not in keep]
            if s["dropped"]: notes.append(f"dropped:{s['surface']}:{len(s['dropped'])}")
        flags += settle_row({"facts": ans["facts"], "others": ans["others"],          # phase D: code reads the number words
                                 "planted": ((rows.get(g["id"]) or {}).get("brief") or {}).get("planted") or []})  # (readings.py)
        st = "no_reading" if any(f.startswith("no_reading_left") for f in flags) else g["status"]
        return dict(g, gold=ans, flags=flags, notes=notes, check="done", status=st)
    out = llm.map(one, gold)
    out = [x if isinstance(x, dict) else dict(g, check=None, flags=g["flags"] + [f"check_error:{x!r}"[:80]]) for g, x in zip(gold, out)]
    assert len(out) == len(gold)
    wr("checked.jsonl", out)


def export(a, llm):
    rows = {r["id"]: r for r in live(rd("rows.jsonl"))}
    tags = {t["id"]: t for t in rd("tags.jsonl")} if os.path.exists(OUT / "tags.jsonl") else {}
    final = []
    for g in rd("checked.jsonl"):
        r = rows[g["id"]]; t = tags.get(g["id"], {})
        flags = list(g.get("flags") or [])
        if t.get("tags") and g.get("gold"):                    # a v3e fact token that no gold span (fact or other) covers
            spans = [s["surface"] for s in g["gold"]["facts"] + g["gold"]["others"]]
            for tok, tg in zip(t["tokens"], t["tags"]):
                core = re.sub(r"-?[\u0b80-\u0bff]+$", "", tok.strip(".,;:!?()[]\"'"))   # drop a glued Tamil suffix
                if tg in ("MONEY", "DATETIME", "PHONE", "EMAIL", "ID", "RANGE") and re.search(r"\d", core) and \
                        not any(core in s or s in core for s in spans):
                    flags.append(f"tag_fact_not_in_gold:{tok}"); break
        final.append(dict(id=r["id"], slice=r["slice"], split=r["split"], pair=r["pair"], source=r["source"],
                          trap=(r["brief"] or {}).get("trap"), text=r["text"], tokens=t.get("tokens"), tags=t.get("tags"),
                          langs=t.get("langs"), facts=(g["gold"] or {}).get("facts"), others=(g["gold"] or {}).get("others"),
                          names=[dict(n, ref_wav=None) for n in (g["gold"] or {}).get("names", [])],
                          normalised=(g["gold"] or {}).get("normalised"), status=g["status"], errors=g.get("errors"),
                          flags=flags, notes=g.get("notes", []), human=None,
                          **({"english_only": True} if (r["brief"] or {}).get("english_only") else {}),
                          **({} if a.set != "devr" else {"group": r["brief"]["group"], "domain": r["brief"]["domain"], "register": r["brief"]["register"],
                                                             "planted": [{k: p[k] for k in ("surface", "meaning", "family", "decisions", "want")}
                                                                      for p in r["brief"]["planted"]]})))
    assert len(final) == len(rows), (len(final), len(rows))
    wr("final.jsonl", final); stats(final, OUT); review(final, OUT); midterm(final, OUT)


def report(stage, out):
    print(f"  {stage}: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(r.get("status") for r in out).items()), flush=True)


STAGES = {"prepare": prepare, "write": write, "vet": vet, "assemble": assemble, "tag": tag, "normalise": normalise, "check": check, "export": export}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["all"]); ap.add_argument("--fake", action="store_true")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--url", default=VLLM_URL); ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--set", choices=["main", "balance", "devr", "extra"], default="main",
                    help="balance: the scarce-class slice (BALANCE_PLAN.md); extra: the small test-only slice (English-only and thin-class replies); devr: the renderer dev set (DEVR_PLAN.md)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    llm = Fake() if a.fake else Client(a.url, OUT / "cache.jsonl", workers=a.workers)
    print(f"eval.generator: out={OUT} fake={a.fake} limit={a.limit} url={a.url}", flush=True)
    for name in ([s for s in STAGES if s != "vet" or a.set == "devr"] if a.stage == "all" else [a.stage]):
        print(f"== {name}", flush=True); STAGES[name](a, llm)
    print(f"done; model calls this run: {llm.calls}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
