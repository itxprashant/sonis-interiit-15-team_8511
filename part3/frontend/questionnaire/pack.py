"""A renderer pack compiled from answers: recognisers (written -> fact) and case lists (fact -> spoken) per family and
reading language, with the answer IDs behind every rule.

    pack = Pack.build(answers)              # answers: dicts id, family, lang, written, meaning, spoken
    out = pack.read("4.30 baje", "time", "hi")
    out.text, out.reason, out.trace

Commit rule: the span must match at least one recogniser in full; all matching recognisers must extract the same fact;
the language's case list must have a case that produces words. Otherwise ``text`` is None and ``reason`` is
``miss`` / ``ambiguous`` / ``reader_gap`` (the fallback's input).
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field

from frontend.questionnaire import spoken as S
from frontend.questionnaire import written as W
from frontend.questionnaire.core import (
    conjunctions,
    derived,
    normalise_fact,
    predicate,
    within,
)


@dataclass
class Reading:
    text: str | None
    reason: str | None = None
    trace: dict = field(default_factory=dict)


@dataclass
class Pack:
    written: dict                      # family -> WrittenModel
    cases: dict                        # (family, lang) -> [(predicate, template, support ids, envelope)]
    rejected: list                     # (answer id, reason)
    stats: dict
    answers: dict = field(default_factory=dict)    # answer id -> {family, lang, written, meaning, spoken}

    @classmethod
    def build(cls, answers, min_precision=1.0, faithful=True, min_support=1, written_tests=True):
        """``faithful``: an answer's meaning must equal what its own written form yields under the induced recognisers;
        answers that add a value the written form does not carry (context or invention) teach no case."""
        by_fam = collections.defaultdict(list)
        rejected = []
        for a in answers:
            f = normalise_fact(a["family"], a.get("meaning") or {})
            if f is None or not (a.get("written") or "").strip() or not (a.get("spoken") or "").strip():
                rejected.append((a["id"], "malformed"))
                continue
            by_fam[a["family"]].append((a, f))
        written, cases = {}, {}
        for fam, items in by_fam.items():
            model, rej = W.induce(fam, [(a["id"], a["written"], f, derived(fam, f)) for a, f in items])
            rejected += rej
            written[fam] = model
            bad = {r[0] for r in rej}
            by_lang = collections.defaultdict(list)
            for a, f in items:
                if a["id"] in bad:
                    continue
                shape, f2 = W.shape_of(fam, a["written"], f, derived(fam, f))
                if faithful:
                    got = {tuple(sorted((k, str(v)) for k, v in h[1].items())) for h in model.match(a["written"])}
                    want = tuple(sorted((k, str(v)) for k, v in f2.items()))
                    if got != {want}:
                        rejected.append((a["id"], "meaning not carried by the written form"))
                        continue
                ww = [s for (k, _), s in zip([x for x in shape.skeleton if x[0] != "slot"], shape.surfaces) if k == "word"]
                by_lang[a["lang"]].append((a["id"], derived(fam, f2), ww, a["spoken"]))
            for lang, ex in by_lang.items():
                cs, unused = S.learn_cases(fam, lang, ex, min_precision=min_precision, min_support=min_support,
                                             written_tests=written_tests)
                cases[(fam, lang)] = cs
                rejected += [(u, "no consistent case") for u in unused]
        stats = {"answers": len(answers), "rejected": len(rejected),
                 "recognisers": sum(len(m.recognisers) for m in written.values()),
                 "cases": sum(len(c) for c in cases.values())}
        index = {a["id"]: {"family": a["family"], "lang": a["lang"], "written": a.get("written"),
                           "meaning": {k: (None if v is None else str(v)) for k, v in (a.get("meaning") or {}).items()},
                           "spoken": a.get("spoken")} for a in answers}
        return cls(written, cases, rejected, stats, index)

    def read(self, text, family, lang) -> Reading:
        model = self.written.get(family)
        if model is None:
            return Reading(None, "miss")
        hits = model.match(text)
        if not hits:
            return Reading(None, "miss")
        facts = {tuple(sorted((k, str(v)) for k, v in f.items())) for _, f, _ in hits}
        if len(facts) > 1:
            return Reading(None, "ambiguous", {"recognisers": [h[0] for h in hits], "facts": [h[1] for h in hits]})
        rid, fact, ww = hits[0]
        d = dict(derived(family, fact), nw=len(ww))
        preds = conjunctions(family)
        for p, t, sup, env in self.cases.get((family, lang), []):
            fn = preds.get(p) or predicate(p, family)
            if fn(d) and within(env, family, d):
                out = S.produce(t, family, lang, d, ww)
                if out:
                    return Reading(out, None, {"recogniser": rid, "fact": fact, "case": p, "template": S.template_text(t),
                                               "answers": sup[:8]})
        return Reading(None, "reader_gap", {"recogniser": rid, "fact": fact})

    def describe(self) -> str:
        lines = []
        for fam, m in self.written.items():
            lines.append(f"## {fam}: {len(m.recognisers)} recognisers")
            for r in m.recognisers:
                lines.append(f"  {r.id}  {W.pattern_text(r, m.tables)}  ({len(r.support)} answers)")
            if m.defaults:
                lines.append(f"  defaults {m.defaults}")
            for c, t in m.tables.items():
                if len(t) > 1 or any(t.values()):
                    lines.append(f"  @{c} = " + " | ".join(f"{s}{'→' + str(v) if v else ''}" for s, v in sorted(t.items())))
        for (fam, lang), cs in self.cases.items():
            lines.append(f"## {fam} / {lang}: {len(cs)} cases")
            for p, t, sup, env in cs:
                e = " ".join(f"{k}={'/'.join(sorted(map(str, v)))}" for k, v in sorted((env or {}).items()))
                lines.append(f"  when {p:22s} say {S.template_text(t):40s} ({len(sup)} answers; seen {e})")
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------ JSON export
HOW_TO_READ = {
    "normalise": "NFC; Devanagari and Tamil digits to ASCII; zero-width characters removed; en/em dashes to '-'; "
                 "whitespace collapsed; lowercase",
    "match": "full-match every recogniser regex on the normalised span. Slot groups: h, m -> int; v -> the number "
             "without grouping commas (decimal). Table groups: look the matched text up in the table; its 'values' set "
             "fields (ap, scale, cur). Unset word fields take 'defaults'; time minutes default to 0",
    "commit": "no regex matches -> miss; matches give different facts -> ambiguous; otherwise read the fact. A miss or "
              "ambiguous span goes to the fallback",
    "read": "cases for (family, reading language), in order: the first whose 'when' holds and whose fact categories "
            "are inside 'seen' (null = no limit) speaks its template; none -> reader_gap (fallback)",
    "when": "atomic conditions joined by ' & ', optional ' @h12 in a,b'. Fields: h, m, ap, h12 (12-hour hour), h24, nh "
            "(next hour), hm (h12 + m/60 for m in 0/15/30/45); v, scale, cur, full (v x scale), vint, fullint; nw "
            "(number of written words). See frontend/questionnaire/core.py PREDICATES",
    "seen": "categories of the answers behind a case: time (ap, mclass 0/q/other, clock 12/24); amount (scale, cur, "
            "vclass int/frac). A case never applies outside them",
    "template": "items: ['lit', word] | ['copy', k] (the k-th written word) | ['atom', name, field]. Atoms (number "
                "words of the reading language): card (cardinal), qty (idiomatic quantity: dhai, saade ...), dec "
                "(decimal reading), hourw / halfw (Tamil attributive hour forms)",
}


def to_json(pack, meta=None) -> dict:
    """The pack as plain JSON: every regex with its tables, defaults, dropped words, every case, and the answers behind
    each of them (ids resolve in 'answers')."""
    from frontend.questionnaire import written as W
    fams = {}
    for fam, m in pack.written.items():
        fams[fam] = {
            "defaults": m.defaults,
            "tables": {cid: [{"surface": s, "values": v, "answers": m.support.get((cid, s), [])}
                             for s, v in sorted(t.items())] for cid, t in sorted(m.tables.items())},
            "recognisers": [{"id": r.id, "pattern": W.pattern_text(r, m.tables), "regex": r.regex.pattern,
                             "groups": [{"group": f"g{k}", "slot": x} if kind == "slot"
                                        else {"group": f"g{k}", "kind": kind, "table": r.classes[x]}
                                        for k, (kind, x) in enumerate(r.skeleton)],
                             "answers": r.support} for r in m.recognisers],
            "dropped_words": m.dropped,
        }
    cases = {f"{fam}/{lang}": [{"when": p if isinstance(p, str) else repr(p), "say": S.template_text(t),
                                "template": [list(i) for i in t], "answers": sup,
                                "seen": None if env is None else {k: sorted(v, key=str) for k, v in env.items()}}
                               for p, t, sup, env in cs] for (fam, lang), cs in pack.cases.items()}
    return {"format": "questionnaire-pack/1", "meta": meta or {}, "how_to_read": HOW_TO_READ, "stats": pack.stats,
            "families": fams, "cases": cases, "rejected_answers": [{"id": a, "reason": r} for a, r in pack.rejected],
            "answers": pack.answers}


def from_json(d) -> Pack:
    """Rebuild a working pack from to_json output (no answers needed)."""
    from frontend.questionnaire import written as W
    written = {}
    for fam, f in d["families"].items():
        tables = {cid: {e["surface"]: e["values"] for e in es} for cid, es in f["tables"].items()}
        recs = []
        for r in f["recognisers"]:
            skel, classes = [], []
            for g in r["groups"]:
                if "slot" in g:
                    skel.append(("slot", g["slot"]))
                else:
                    skel.append((g["kind"], len(classes)))
                    classes.append(g["table"])
            recs.append(W.Recogniser(id=r["id"], family=fam, skeleton=tuple(skel), classes=classes,
                                     support=r["answers"], regex=re.compile(r["regex"])))
        written[fam] = W.WrittenModel(fam, recs, tables, f["defaults"],
                                      support={(cid, e["surface"]): e["answers"] for cid, es in f["tables"].items()
                                               for e in es}, dropped=f["dropped_words"])
    cases = {}
    for key, cs in d["cases"].items():
        fam, lang = key.split("/")
        cases[(fam, lang)] = [(c["when"], tuple(tuple(i) for i in c["template"]), c["answers"],
                               None if c["seen"] is None else {k: set(v) for k, v in c["seen"].items()}) for c in cs]
    return Pack(written, cases, [(r["id"], r["reason"]) for r in d["rejected_answers"]], d["stats"], d["answers"])
