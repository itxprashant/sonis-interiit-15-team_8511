"""Run 4: the agentic questionnaire loop. One model, loaded once, asks and answers; rules are compiled after every
round; the rules' failures on corpus text decide the next questions; the model also proposes questions itself.

    <vllm python> -m eval.experiments.questionnaire.loop --model M --tok T --surfaces corpus_surfaces.jsonl --out DIR

No gold and no eval set is read here: approval is the answer checks plus agreement with the model's own samples;
approved answers become the seeds of later questions. Corpus surfaces come from gemma_v1 TRAIN only.

Round 0 (core): the designed probes (pair's native language and English) and the most frequent corpus forms.
Rounds 1..R, per pair, the triggers and their quota of questions (v1 = run 4; v2 and v3 = runs 5 and 6):
    trigger    v1  v2/v3  what it asks
    residual   12   10    a written shape with many corpus spans no recogniser matches: its most frequent unasked form
    gap         8    6    forms the rules match but cannot read (a fact category no case covers): one per category
    choice      4    2    forms two recognisers read as different facts: asked with both meanings offered
    exception   6    4    neighbour values of a thinly supported case (does 1:30's reading hold for 2:30?)
    retry       4    4    answers that disagreed with their own samples, asked again with seeds
    agent       6    6    written forms the model proposes after seeing the current rules and forms they miss
    audit       -    8    forms the rules already read, thinnest cases first (catches over-generalisation)
Unfilled quota goes to residual. v2 also records declined shapes: a stable answer saying a corpus shape is not this
family (a date asked as a time) removes the shape from the residual pool. v3 shows four native-approved seeds
(simulated by devr_tune gold) in every question instead of the model's own, and asks to keep attached endings.
Approval: the six answer checks and agreement with >= 2 of 3 samples (T = 0.8). Outputs in DIR: questions.jsonl
(every question: round, trigger, prompt, answers, checks, approved), rounds.jsonl (per round and pair: pack stats,
corpus coverage incl. declined share, questions by trigger), packs/ (each round's pack as text).
"""
from __future__ import annotations

import enum

if not hasattr(enum, "StrEnum"):          # the vLLM env is Python 3.10; shared/semiotic.py uses 3.11's StrEnum
    class _StrEnum(str, enum.Enum):
        def __str__(self):
            return str(self.value)

        @staticmethod
        def _generate_next_value_(name, start, count, last_values):
            return name.lower()

    enum.StrEnum = _StrEnum

import argparse
import collections
import json
import re
import time
from pathlib import Path

from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire import vllm_gen  # noqa: F401  (hides flash_attn before vllm is imported)
from eval.experiments.questionnaire.answers import as_pack_answers, check
from eval.experiments.questionnaire.probes import PROBES
from frontend.questionnaire.core import category, derived
from frontend.questionnaire.pack import Pack
from frontend.questionnaire.spoken import words

REQUIRE = ("parsed", "kind_ok", "fact_ok", "digits_ok", "aligned", "script_ok")
QUOTA = {"residual": 12, "gap": 8, "choice": 4, "exception": 6, "retry": 4, "agent": 6}
# loop v2 (run 5): audit questions on forms the rules already read; declined shapes leave the residual pool
QUOTA_V2 = {"residual": 10, "gap": 6, "choice": 2, "exception": 4, "retry": 4, "agent": 6, "audit": 8}
KINDS = {"time": ("time",), "amount": ("money",)}
ENDING = ("If a grammatical ending is attached to the written form (joined to it or after a hyphen), keep that ending "
          "in the reading.")
SAMPLES = 3
FAMS = ("time", "amount")


def _byte_bpe_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTES = _byte_bpe_decoder()


def clean(s):
    """Sarvam via vLLM can return byte-level BPE symbols; drop anything before </think>."""
    if s and ("Ġ" in s or "Ċ" in s) and all(ch in _BYTES for ch in s):
        s = bytes(_BYTES[ch] for ch in s).decode("utf-8", "replace")
    s = (s or "").strip().split("</think>")[-1]
    for tag in ("</s>", "<|eot_id|>", "<eos>"):
        s = s.replace(tag, "")
    return s.strip()


class Gen:
    def __init__(self, model, tok, util):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(tok)
        self.llm = LLM(model=model, tokenizer=tok, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=util,
                       seed=4)

    def __call__(self, prompts, n=1, temperature=0.0, max_tokens=256):
        from vllm import SamplingParams
        if not prompts:
            return []
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) for p in prompts]
        sp = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0, max_tokens=max_tokens,
                            seed=4)
        return [[clean(c.text) for c in o.outputs] for o in self.llm.generate(texts, sp, use_tqdm=False)]


def shape_key(s):
    return re.sub(r"\d+", "D", s.lower())


def seed_json(a):
    m = a["meaning"]
    if a["family"] == "time":
        return json.dumps({"kind": "time", "hour": m["h"], "minute": m["m"], "period": m["ap"], "spoken": a["spoken"]},
                          ensure_ascii=False)
    return json.dumps({"kind": "money", "value": str(m["v"]), "scale": m["scale"] or "none",
                       "currency": m["cur"] or "none", "spoken": a["spoken"]}, ensure_ascii=False)


def fact_text(family, f):
    if family == "time":
        return f"hour {f['h']}, minute {f['m']}" + (f", {f['ap']}" if f.get("ap") else "")
    return f"amount {f['v']}" + (f" {f['scale']}" if f.get("scale") else "") + (f" {f['cur']}" if f.get("cur") else "")


class Loop:
    def __init__(self, gen, model, surfaces, out, version=1):
        self.gen, self.model, self.out = gen, model, Path(out)
        self.version = version
        self.quota = QUOTA_V2 if version >= 2 else QUOTA
        self.declined = set()                  # (pair, family, corpus shape) a stable answer says is not this family
        self.native = {}
        if version >= 3:                       # simulated native-approved seeds (devr_tune gold, never scored here)
            from eval.experiments.questionnaire.items import seed_answers
            self.native = {k: [(s, a) for _, s, a in v] for k, v in seed_answers().items()}
        self.surfaces = surfaces
        self.asked = set()
        self.answers = []
        self.by_id = {}
        self.retried = set()
        self.n = 0
        (self.out / "packs").mkdir(parents=True, exist_ok=True)
        self.qlog = open(self.out / "questions.jsonl", "w", encoding="utf-8")  # noqa: SIM115 - handle kept open or lazy (frozen study)
        self.rlog = open(self.out / "rounds.jsonl", "w", encoding="utf-8")  # noqa: SIM115 - handle kept open or lazy (frozen study)

    # ------------------------------------------------------------------------------------------------ asking
    def seeds(self, pair, family, lang):
        native = self.native.get((pair, family, lang), [])[:4]
        if native:
            return native
        pool = [a for a in self.answers if a["approved"] and (a["pair"], a["family"], a["lang"]) == (pair, family, lang)]
        pool.sort(key=lambda a: (-a["self"], a["round"], a["qid"]))
        out, shapes = [], set()
        for a in pool:
            k = shape_key(a["surface"])
            if k in shapes:
                continue
            shapes.add(k)
            out.append((a["surface"], seed_json(a)))
            if len(out) == 4:
                break
        return out

    def ask(self, qs, rnd):
        """qs: dicts pair, family, lang, surface, text, trigger, [extra]. Asks greedy + samples, checks, logs."""
        qs = [q for q in qs if (q["pair"], q["family"], q["lang"], q["surface"].lower()) not in self.asked
              or q["trigger"] == "retry"]
        if not qs:
            return []
        prompts = []
        for q in qs:
            sd = self.seeds(q["pair"], q["family"], q["lang"]) if (rnd > 0 or self.native) else []
            fmt = "I5" if len(sd) >= 2 else "I4"
            q["fmt"] = fmt
            p = P.instance(fmt, q["family"], q["pair"], q["lang"], q["surface"], q.get("text"), seeds=sd)
            extra = " ".join(x for x in (q.get("extra"), ENDING if self.version >= 3 else None) if x)
            if extra:
                p = p.replace("Answer with one JSON object only", extra + "\nAnswer with one JSON object only")
            prompts.append(p)
        greedy = self.gen(prompts)
        samples = self.gen(prompts, n=SAMPLES, temperature=0.8)
        out = []
        for q, p, g, s in zip(qs, prompts, greedy, samples):
            self.n += 1
            c = check(q["family"], q["lang"], q["surface"], g[0])
            sp = [check(q["family"], q["lang"], q["surface"], t)["spoken"] for t in s]
            selfc = sum(bool(x) and words(x) == words(c["spoken"] or "") for x in sp) / len(sp)
            a = {"model": self.model, "qid": f"q{self.n:05d}", "key": f"q{self.n:05d}", "round": rnd, "trigger": q["trigger"],
                     "pair": q["pair"], "family": q["family"], "lang": q["lang"], "surface": q["surface"], "text": q.get("text"),
                     "fmt": q["fmt"], "prompt": p, "raw": g[0], "samples": s, "self": selfc, "set": "loop"}
            a.update({k: v for k, v in c.items() if k != "obj"})
            a["approved"] = all(a[k] for k in REQUIRE) and selfc >= 2 / 3
            a["shape"] = q.get("shape")
            if (self.version >= 2 and a["parsed"] and not a["kind_ok"] and a["kind"] and selfc >= 2 / 3
                    and q.get("shape")):
                self.declined.add((q["pair"], q["family"], q["shape"]))
            self.asked.add((q["pair"], q["family"], q["lang"], q["surface"].lower()))
            self.answers.append(a)
            self.by_id[f"{self.model}:{a['key']}"] = a
            rec = {k: (str(v) if k == "meaning" and v is not None else v) for k, v in a.items()}
            rec["meaning"] = None if a["meaning"] is None else {k: str(v) if k == "v" else v for k, v in a["meaning"].items()}
            self.qlog.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.append(a)
        self.qlog.flush()
        return out

    # --------------------------------------------------------------------------------------------- compiling
    def pack(self, pair):
        ok = [a for a in self.answers if a["pair"] == pair and a["approved"]]
        return Pack.build(as_pack_answers(ok, require=REQUIRE), min_precision=0.7, min_support=2)

    def diagnose(self, pair, pack):
        rows = [r for r in self.surfaces if r["pair"] == pair]
        tot = collections.Counter()
        com = collections.Counter()
        miss = collections.defaultdict(list)
        gaps = collections.defaultdict(list)
        amb = []
        reads = collections.defaultdict(list)
        dec = collections.Counter()
        for r in rows:
            fam = r["family"]
            tot[fam] += r["count"]
            rd = pack.read(r["surface"], fam, r["lang"] if r["lang"] in ("hi", "ta", "en") else "en")
            if rd.text is not None:
                com[fam] += r["count"]
                reads[(fam, r["lang"], rd.trace["case"], rd.trace["template"])].append(r)
            elif (pair, fam, r["shape"]) in self.declined:
                dec[fam] += r["count"]
            elif rd.reason == "miss":
                miss[(fam, r["shape"])].append(r)
            elif rd.reason == "reader_gap":
                d = derived(fam, rd.trace["fact"])
                gaps[(fam, r["lang"], category(fam, d))].append(r)
            elif rd.reason == "ambiguous":
                amb.append((r, rd.trace["facts"]))
        cov = {f: com[f] / max(1, tot[f]) for f in FAMS}
        cov.update({f + "_declined": dec[f] / max(1, tot[f]) for f in FAMS})
        self._reads = reads
        return miss, gaps, amb, cov

    # ----------------------------------------------------------------------------------------- question makers
    def residual(self, pair, miss, k):
        out = []
        for (fam, shp), rs in sorted(miss.items(), key=lambda kv: -sum(r["count"] for r in kv[1])):
            if (pair, fam, shp) in self.declined:
                continue
            r = next((r for r in rs if (pair, fam, r["lang"], r["surface"].lower()) not in self.asked), None)
            if r:
                out.append({"pair": pair, "family": fam, "lang": r["lang"], "surface": r["surface"], "text": r["text"],
                                "trigger": "residual", "shape": shp})
            if len(out) >= k:
                break
        return out

    def gap(self, pair, gaps, k):
        out = []
        for (fam, _lang, _cat), rs in sorted(gaps.items(), key=lambda kv: -sum(r["count"] for r in kv[1])):
            r = next((r for r in rs if (pair, fam, r["lang"], r["surface"].lower()) not in self.asked), None)
            if r:
                out.append({"pair": pair, "family": fam, "lang": r["lang"], "surface": r["surface"], "text": r["text"],
                                "trigger": "gap", "shape": r["shape"]})
            if len(out) >= k:
                break
        return out

    def choice(self, pair, amb, k):
        out = []
        for r, facts in sorted(amb, key=lambda x: -x[0]["count"]):
            if (pair, r["family"], r["lang"], r["surface"].lower()) in self.asked:
                continue
            opts = []
            for f in facts:
                t = fact_text(r["family"], f)
                if t not in opts:
                    opts.append(t)
            extra = ("This written form could mean: " + " OR ".join(opts) + ". Put the meaning used in this reply in "
                     "the JSON fields.")
            out.append({"pair": pair, "family": r["family"], "lang": r["lang"], "surface": r["surface"], "text": r["text"],
                            "trigger": "choice", "extra": extra, "shape": r["shape"]})
            if len(out) >= k:
                break
        return out

    def exception(self, pair, pack, k):
        """Neighbour values of thinly supported cases: same written form with other numbers."""
        out = []
        for (fam, lang), cases in pack.cases.items():
            for _p, _t, sup, _env in cases:
                if len(sup) > 3:
                    continue
                a = self.by_id.get(sup[0])
                if not a:
                    continue
                for new in neighbours(fam, a["surface"]):
                    if (pair, fam, lang, new.lower()) in self.asked:
                        continue
                    out.append({"pair": pair, "family": fam, "lang": lang, "surface": new, "text": None, "trigger": "exception"})
                    if len(out) >= k:
                        return out
        return out

    def audit(self, pair, pack, k):
        """Forms the rules already read, one per case, thinnest cases first: does the model agree with the rule?
        The answers join the data, so a wrong generalisation is outvoted at the next compile."""
        sup = {}
        for (fam, lang), cases in pack.cases.items():
            for p, t, ids, _env in cases:
                from frontend.questionnaire.spoken import template_text
                sup[(fam, lang, p, template_text(t))] = len(ids)
        out = []
        for key, rs in sorted(self._reads.items(), key=lambda kv: (sup.get(kv[0], 0), -sum(r["count"] for r in kv[1]))):
            fam, lang, _, _ = key
            r = next((r for r in sorted(rs, key=lambda r: -r["count"])
                      if (pair, fam, r["lang"], r["surface"].lower()) not in self.asked), None)
            if r:
                out.append({"pair": pair, "family": fam, "lang": r["lang"], "surface": r["surface"], "text": r["text"],
                                "trigger": "audit", "shape": r["shape"]})
            if len(out) >= k:
                break
        return out

    def retry(self, pair, k):
        out = []
        for a in self.answers:
            if (a["pair"] == pair and not a["approved"] and a["parsed"] and a["kind_ok"] and a["qid"] not in self.retried
                    and a["self"] < 2 / 3):
                self.retried.add(a["qid"])
                out.append({"pair": pair, "family": a["family"], "lang": a["lang"], "surface": a["surface"], "text": a["text"],
                                "trigger": "retry"})
                if len(out) >= k:
                    break
        return out

    def agent(self, pair, miss, k):
        """The model proposes written forms to ask about, after seeing what the rules read and what they miss."""
        native = pair[:2]
        out, prompts, fams = [], [], []
        for fam in FAMS:
            covered = [a["surface"] for a in self.answers if a["pair"] == pair and a["family"] == fam and a["approved"]][-12:]
            missed = [r["surface"] for (f, _), rs in sorted(miss.items(), key=lambda kv: -sum(r["count"] for r in kv[1]))
                      if f == fam for r in rs[:1]][:12]
            prompts.append(
                f"You are building a questionnaire that teaches a speech system how {P.PAIR_NAME[pair]} speakers write "
                f"and say {P.WHAT[fam]}s in text messages and voice-agent replies.\n"
                f"Forms it can already read: {', '.join(covered) or '(none yet)'}\n"
                f"Forms seen in real text that it cannot read yet: {', '.join(missed) or '(none)'}\n"
                f"Propose up to {k // 2} NEW written forms to ask a native speaker about next: forms people really write, "
                f"that differ from the ones above in a way that could change how they are said (other words, symbols, "
                f"endings, spellings, spacing, or kinds of value). Each must contain digits.\n"
                'Answer with one JSON object only: {"questions": [{"written": "<the form>", "why": "<what it tests>"}]}')
            fams.append(fam)
        replies = self.gen(prompts, max_tokens=500)
        for fam, rep in zip(fams, replies):
            obj = P.parse(rep[0]) or {}
            for q in (obj.get("questions") or [])[: k // 2]:
                w = q.get("written") if isinstance(q, dict) else None
                if not isinstance(w, str) or not re.search(r"\d", w) or len(w) > 30 or len(w.split()) > 4:
                    continue
                if (pair, fam, native, w.lower()) in self.asked:
                    continue
                out.append({"pair": pair, "family": fam, "lang": native, "surface": w.strip(), "text": None, "trigger": "agent",
                                "why": str(q.get("why", ""))[:200]})
        self.qlog.write(json.dumps({"kind": "agent_proposals", "pair": pair, "prompts": prompts,
                                        "replies": [r[0] for r in replies]}, ensure_ascii=False) + "\n")
        return out

    # ---------------------------------------------------------------------------------------------- the loop
    def core(self, pair):
        native = pair[:2]
        qs = []
        for fam, fn in PROBES.items():
            for s in fn():
                for lang in (native, "en"):
                    qs.append({"pair": pair, "family": fam, "lang": lang, "surface": s, "text": None, "trigger": "core_probe"})
        for fam in FAMS:
            for lang, k in ((native, 15), ("en", 5)):
                shapes = set()
                for r in self.surfaces:
                    if (r["pair"], r["family"], r["lang"]) == (pair, fam, lang) and r["shape"] not in shapes:
                        shapes.add(r["shape"])
                        qs.append({"pair": pair, "family": fam, "lang": lang, "surface": r["surface"], "text": r["text"],
                                       "trigger": "core_corpus", "shape": r["shape"]})
                        if len(shapes) >= k:
                            break
        return qs

    def run(self, pairs, rounds):
        for pair in pairs:
            t0 = time.time()
            self.ask(self.core(pair), 0)
            for rnd in range(1, rounds + 1):
                pack = self.pack(pair)
                miss, gaps, amb, cov = self.diagnose(pair, pack)
                (self.out / "packs" / f"{pair}_r{rnd - 1}.txt").write_text(pack.describe(), encoding="utf-8")
                qs, used = [], collections.Counter()
                makers = [("gap", lambda k: self.gap(pair, gaps, k)), ("choice", lambda k: self.choice(pair, amb, k)),  # noqa: B023 - closure left as written (frozen study)
                          ("exception", lambda k: self.exception(pair, pack, k)), ("retry", lambda k: self.retry(pair, k)),  # noqa: B023 - closure left as written (frozen study)
                          ("agent", lambda k: self.agent(pair, miss, k))]  # noqa: B023 - closure left as written (frozen study)
                if self.version >= 2:
                    makers.append(("audit", lambda k: self.audit(pair, pack, k)))  # noqa: B023 - closure left as written (frozen study)
                for name, fn in makers:
                    got = fn(self.quota[name])
                    qs += got
                    used[name] = len(got)
                k = sum(self.quota.values()) - len(qs)
                res = self.residual(pair, miss, k)
                qs += res
                used["residual"] = len(res)
                self.rlog.write(json.dumps({"pair": pair, "round": rnd - 1, "pack": pack.stats, "corpus_commit": cov,
                                                "asked_next": used, "answers": len(self.answers),
                                                "approved": sum(a["approved"] for a in self.answers if a["pair"] == pair),
                                                "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
                self.rlog.flush()
                print(pair, "round", rnd - 1, pack.stats, {f: round(v, 3) for f, v in cov.items()}, dict(used), flush=True)
                self.ask(qs, rnd)
            pack = self.pack(pair)
            miss, gaps, amb, cov = self.diagnose(pair, pack)
            (self.out / "packs" / f"{pair}_r{rounds}.txt").write_text(pack.describe(), encoding="utf-8")
            self.rlog.write(json.dumps({"pair": pair, "round": rounds, "pack": pack.stats, "corpus_commit": cov,
                                            "answers": len(self.answers), "final": True}, ensure_ascii=False) + "\n")
            self.rlog.flush()
            print(pair, "final", pack.stats, {f: round(v, 3) for f, v in cov.items()}, flush=True)


def neighbours(family, surface):
    """Two written forms like ``surface`` with other numbers (the hour, or the first digit of an amount)."""
    runs = list(re.finditer(r"\d+", surface))
    if not runs:
        return []
    r0 = runs[0]
    out = []
    if family == "time":
        h = int(r0.group())
        for nh in ((h % 12) + 1, ((h + 4) % 12) + 1):
            out.append(surface[:r0.start()] + str(nh).zfill(len(r0.group())) + surface[r0.end():])
    else:
        d = int(r0.group()[0])
        for nd in ((d % 9) + 1, ((d + 3) % 9) + 1):
            out.append(surface[:r0.start()] + str(nd) + r0.group()[1:] + surface[r0.end():])
    return [o for o in out if o != surface]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="model name for ids")
    p.add_argument("--path", required=True)
    p.add_argument("--tok", required=True)
    p.add_argument("--surfaces", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--pairs", default="hi-en,ta-en")
    p.add_argument("--util", type=float, default=0.88)
    p.add_argument("--version", type=int, default=1)
    a = p.parse_args()
    with open(a.surfaces, encoding="utf-8") as _fh:
        surfaces = [json.loads(l) for l in _fh]
    gen = Gen(a.path, a.tok, a.util)
    Loop(gen, a.model, surfaces, a.out, version=a.version).run(a.pairs.split(","), a.rounds)
    print("done", flush=True)


if __name__ == "__main__":
    main()
