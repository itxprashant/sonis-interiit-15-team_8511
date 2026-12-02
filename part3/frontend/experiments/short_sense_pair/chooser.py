"""The phase-3 pick as one chooser loaded from saved weights (README "Result, phase 3", reproduction check). Study code; B
(README "Added 1 Dec ~14:15") is wired in as ``frontend/planner/sense_pair.py``, and ``runtime`` checks that module.

    python -m frontend.experiments.short_sense_pair.chooser parity --parts DIR:HEAD ... --llm <E4B dir> --out <json>
    python -m frontend.experiments.short_sense_pair.chooser score --set evalv --parts DIR:HEAD ... --llm <E4B dir> \
        --l2r <MuRIL dir> --out <dir>                    # README "Added 1 Dec ~11:45": scores on the eval validation forms
    python -m frontend.experiments.short_sense_pair.chooser runtime --weights <SENSE_PAIR dir> --out <jsonl>   # the wired B
    python -m frontend.experiments.short_sense_pair.chooser soup --parts DIR:proto ... --out <run dir>   # phase 4b: weights averaged
    python -m frontend.experiments.short_sense_pair.chooser teacher --parts DIR:HEAD ... --data <jsonl> ... [--transfer <jsonl> ...] \
        --out <scores jsonl>                             # phase 4b: the parts' mix on the train rows, the students' soft target

A part is a run dir with its weights (``best_<head>/``; ``sweep3.sh`` with ``TAG=_w EXTRA=SAVE=1``) and a head: ``proto`` / ``lin``
(span arch, finetune.py), ``cos`` / ``cls`` (pair arch), ``llm`` (the E4B LoRA adapter, llm_ft.py, on the base model ``--llm``).
Every part scores each candidate of a form as in training (finetune.py's views and heads, llm_ft's two option orders); a
meaning's score is its best spelling's; the mix is the mean over parts of the log-probability over the form's meanings
(report2's ``_scores``), and the chooser reads the top meaning (``alone``: no margin, no prior).

``parity`` checks the loaded weights against the scores the run wrote while training (dev-R tune only; dev-S and dev-R hold
are not read): per part, the largest score difference and the forms whose top meaning differs; for the mix, the forms whose
pick differs from the mix of the run dirs' score files. It also times each part at one form per call (the voice path) and
in batches of 16, and an LLM part again with its adapter merged into the base weights.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import evalsets
from .finetune import PairScorer, SpanScorer, _views, score_views


def _logp(e: dict[str, float]) -> dict[str, float]:
    z = max(e.values())
    lse = z + math.log(sum(math.exp(v - z) for v in e.values()))
    return {s: v - lse for s, v in e.items()}


def _by_sense(views, scores) -> dict[str, dict[str, float]]:
    out, k = {}, 0
    for v in views:
        e = out.setdefault(v["id"], {})
        for c in v["cands"]:
            e[c["sense"]] = max(e.get(c["sense"], -math.inf), float(scores[k]))
            k += 1
    return out


class Part:
    """one trained scorer loaded from its run dir"""

    def __init__(self, run: Path, head: str, device: str, llm: str | None = None):
        import torch
        self.run, self.head, self.device = Path(run), head, device
        mp = self.run / "meta.json"                        # written at the end of a run; only the MuRIL parts need it
        assert head == "llm" or mp.exists(), f"{mp} missing: the MuRIL views need its 'mark'"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        self.mark = bool(meta.get("mark"))
        if head == "llm":
            from peft import PeftModel

            from .llm_ft import Chooser
            ch = Chooser.__new__(Chooser)                  # llm_ft's scorer, the adapter loaded instead of a fresh LoRA
            from transformers import AutoTokenizer

            from frontend.fallback.propose import _load_causal
            ch.torch, ch.dev = torch, device
            ch.tok = AutoTokenizer.from_pretrained(llm)
            base = _load_causal(llm, torch.bfloat16, device, attn="sdpa")
            ch.model = PeftModel.from_pretrained(base, str(self.run / "best_llm")).eval()
            from .llm_choose import LETTERS
            ch.letters = [ch.tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
            ch.pad = ch.tok.pad_token_id if ch.tok.pad_token_id is not None else ch.tok.eos_token_id
            self.model, self.one = ch, True
            return
        d = self.run / f"best_{head}"
        state = torch.load(d / "heads.pt", map_location=device, weights_only=False)
        lora = state.get("lora")                           # phase 5: the folder holds an adapter; the encoder is its base
        src = lora["base"] if lora else str(d)
        if state["arch"] == "span":
            m = SpanScorer(src, device, state["pool"], state["mask_form"])
            assert m.senses == state["senses"], "the meaning order differs from training"
            m.lin.load_state_dict(state["lin"])
            with torch.no_grad():
                m.proto.copy_(state["proto"].to(device))
                m.log_scale.copy_(state["log_scale"].to(device))
            self.one = True
        else:
            m = PairScorer(src, device, state["arch"])
            m.head.load_state_dict(state["head"])
            with torch.no_grad():
                m.log_scale.copy_(state["log_scale"].to(device))
            self.one = state["arch"] != "pair"
        if lora:
            from peft import PeftModel
            m.bert = PeftModel.from_pretrained(m.bert, str(d))
        m.bert.eval()
        self.model = m

    def views(self, items):
        return _views(items, self.one, self.mark and self.head != "llm")

    def scores(self, items, batch: int = 16) -> dict[str, dict[str, float]]:
        """{item id: {meaning: its best spelling's score}}"""
        views = self.views(items)
        if self.head == "llm":
            sc = self.model.score(views, batch)
            self.model.model.eval()                        # llm_ft's score() leaves the model in train mode
        else:
            sc = score_views(self.model, views, batch)[self.head]
            self.model.bert.eval()
        return _by_sense(views, sc)


def mix(parts: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    ids = set.intersection(*(set(p) for p in parts))
    lp = [{i: _logp(p[i]) for i in ids} for p in parts]
    return {i: {s: sum(e[i][s] for e in lp) / len(lp) for s in lp[0][i]} for i in sorted(ids)}


def _written(run: Path, head: str, ids: set[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for line in (run / f"scores_{head}_devr.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in ids:
            e = out.setdefault(r["id"], {})
            e[r["sense"]] = max(e.get(r["sense"], -math.inf), float(r["score"]))
    return out


def _timed(part, items) -> tuple[dict, float, float]:
    """(scores in batches of 16, ms per form batched, ms per form one form per call over the first 50 forms)"""
    t = time.time()
    new = part.scores(items, 16)
    ms16 = 1000 * (time.time() - t) / len(items)
    t = time.time()
    for it in items[:50]:
        part.scores([it], 1)
    return new, ms16, 1000 * (time.time() - t) / min(50, len(items))


def _top(e):
    return max(e, key=e.get)


def _check(new, old, gold) -> dict:
    common = sorted(set(new) & set(old))
    return dict(forms=len(common), max_abs_diff=round(max(abs(new[i][s] - old[i][s]) for i in common for s in old[i]), 5),
                top_differs=[i for i in common if _top(new[i]) != _top(old[i])],
                right_loaded=sum(_top(new[i]) == gold[i] for i in common), right_written=sum(_top(old[i]) == gold[i] for i in common))


def parity(specs: list[str], llm: str | None, out: Path):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = [it for it in evalsets.devr() if it["split"] == "tune"]
    ids = {it["id"] for it in items}
    gold = {it["id"]: it["sense"] for it in items}
    rep, new_all, old_all = dict(device=dev, forms=len(items), parts={}), [], []
    for spec in specs:
        run, head = spec.rsplit(":", 1)
        t = time.time()
        part = Part(Path(run), head, dev, llm)
        load_s = time.time() - t
        new, ms16, ms1 = _timed(part, items)
        old = _written(Path(run), head, ids)
        r = rep["parts"][spec] = dict(_check(new, old, gold), load_s=round(load_s, 1), ms_per_form_batch16=round(ms16, 2),
                                      ms_per_form_single=round(ms1, 2))
        if head == "llm":                                 # the adapter merged into the base weights (one adapter per model copy)
            part.model.model = part.model.model.merge_and_unload().eval()
            m, ms16, ms1 = _timed(part, items)
            r["merged"] = dict(_check(m, old, gold), ms_per_form_batch16=round(ms16, 2), ms_per_form_single=round(ms1, 2))
        print(json.dumps({spec: r}), flush=True)
        new_all.append(new); old_all.append(old)
        del part
        if dev == "cuda":
            torch.cuda.empty_cache()
    a, b = mix(new_all), mix(old_all)
    rep["mix"] = dict(forms=len(a), pick_differs=[i for i in a if i in b and _top(a[i]) != _top(b[i])],
                      right_loaded=sum(_top(a[i]) == gold[i] for i in a), right_written=sum(_top(b[i]) == gold[i] for i in b))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep["mix"]), flush=True)


def l2r_scores(ranker, items) -> dict[str, dict[str, float]]:
    """the shipped reader's scores (``frontend/planner/sense_mlm.py``: every spelling put in place of the form, PLL l2r sum over
    a window of 40 words a side), for every meaning, the form forced to a short-form tag; {id: {meaning: best spelling's}}"""
    from frontend.planner.sense_mlm import WINDOW, _shape, _target, families
    cands, meta = [], []
    for it in items:
        words, i = it["words"], it["i"]
        labels = ["O"] * len(words)
        labels[i] = "B-SHORT.en"
        t = _target(words, labels, i)
        if t is None:
            continue
        key, pre, core, _dot, rest = t
        lo, hi = max(0, i - WINDOW), min(len(words), i + WINDOW + 1)
        head = " ".join(words[lo:i]) + (" " if i > lo else "") + pre
        tail = rest + (" " if i + 1 < hi else "") + " ".join(words[i + 1: hi])
        for sense, spellings in families()[key].items():
            for sp in spellings:
                w = _shape(sp, core)
                cands.append((head + w + tail, len(head), len(head) + len(w)))
                meta.append((it["id"], sense))
    out: dict[str, dict[str, float]] = {}
    for (i, s), v in zip(meta, ranker.score(cands)):
        e = out.setdefault(i, {})
        e[s] = max(e.get(s, -math.inf), float(v))
    return out


def _write(path: Path, sc: dict[str, dict[str, float]], gold: dict[str, str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i in sorted(sc):
            for s in sorted(sc[i]):
                fh.write(json.dumps(dict(id=i, sense=s, score=sc[i][s], gold=gold[i]), ensure_ascii=False, sort_keys=True) + "\n")


SETS = dict(evalv=evalsets.evalv, devr=evalsets.devr, devs=evalsets.devs)


def score_set(specs: list[str], llm: str | None, l2r: str | None, set_name: str, out: Path):
    """every part's scores on a set's forms (README "Added 1 Dec ~11:45"): ``out/<run dir name>/scores_<head>_<set>.jsonl``,
    the shipped l2r reader's in ``out/l2r_ref/scores_l2r_<set>.jsonl``; no number is computed here"""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = SETS[set_name]()
    gold = {it["id"]: it["sense"] for it in items}
    print(json.dumps(dict(set=set_name, forms=len(items), device=dev)), flush=True)
    for spec in specs:
        run, head = spec.rsplit(":", 1)
        t = time.time()
        part = Part(Path(run), head, dev, llm)
        sc = part.scores(items, 16)
        _write(out / Path(run).name / f"scores_{head}_{set_name}.jsonl", sc, gold)
        print(json.dumps(dict(part=spec, forms=len(sc), seconds=round(time.time() - t, 1))), flush=True)
        del part
        if dev == "cuda":
            torch.cuda.empty_cache()
    if l2r:
        from frontend.planner.sense_mlm import SenseRanker
        t = time.time()
        sc = l2r_scores(SenseRanker.load(l2r, device=dev), items)
        _write(out / "l2r_ref" / f"scores_l2r_{set_name}.jsonl", sc, gold)
        print(json.dumps(dict(part="l2r", forms=len(sc), seconds=round(time.time() - t, 1))), flush=True)


def soup(specs: list[str], out: Path):
    """README phase 4b ``soup``: the uniform average of span runs' weights (encoder, linear head, prototypes, log scale), written
    as a run dir (``out/best_proto/``, ``out/meta.json`` = the first run's, plus the runs averaged) that ``Part`` loads"""
    import torch
    parts = [Part(Path(r), h, "cpu") for r, h in (x.rsplit(":", 1) for x in specs)]
    assert all(p.head == "proto" and isinstance(p.model, SpanScorer) for p in parts), "soup: span runs, proto head"
    m = parts[0].model
    with torch.no_grad():
        sds = [p.model.bert.state_dict() for p in parts]
        avg = {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v for k, v in sds[0].items()}
        m.bert.load_state_dict(avg)
        lins = [p.model.lin.state_dict() for p in parts]
        m.lin.load_state_dict({k: sum(sd[k] for sd in lins) / len(lins) for k in lins[0]})
        m.proto.copy_(sum(p.model.proto for p in parts) / len(parts))
        m.log_scale.copy_(sum(p.model.log_scale for p in parts) / len(parts))
    d = out / "best_proto"
    d.mkdir(parents=True, exist_ok=True)
    m.bert.save_pretrained(d)
    m.tok.save_pretrained(d)
    torch.save(m.state(), d / "heads.pt")
    src = Path(specs[0].rsplit(":", 1)[0])
    meta = json.loads((src / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps(dict(meta, soup=specs), indent=1), encoding="utf-8")
    sj = json.loads((src / "best_proto" / "scorer.json").read_text())
    (d / "scorer.json").write_text(json.dumps(dict(sj, step=None, val_macro=None, soup=specs, scale=m.log_scale.exp().item())),
                                   encoding="utf-8")
    print(json.dumps(dict(soup=specs, out=str(out), scale=m.log_scale.exp().item())), flush=True)


def teacher(specs: list[str], data_paths: list[str], transfer: list[str], out: Path):
    """README phase 4b ``kd`` / ``kdX``: the parts' mix (mean log-probability over the form's meanings, as B reads) on the
    train rows of ``data_paths`` and on every row of ``transfer``; ``out`` = {id, sense, score} lines (finetune.py ``_teacher``)"""
    import torch

    from . import data
    from .finetune import _items
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [r for p in data_paths for r in data.load("train", Path(p))] + [r for p in transfer for r in data.load(None, Path(p))]
    items = _items(rows)
    assert len({it["id"] for it in items}) == len(items), "teacher: duplicate row ids"
    gold = {it["id"]: it["sense"] for it in items}
    each = []
    for spec in specs:
        run, head = spec.rsplit(":", 1)
        t = time.time()
        part = Part(Path(run), head, dev)
        each.append(part.scores(items, 32))
        print(json.dumps(dict(part=spec, forms=len(each[-1]), seconds=round(time.time() - t, 1))), flush=True)
        del part
        if dev == "cuda":
            torch.cuda.empty_cache()
    mixed = mix(each)
    _write(out, mixed, gold)
    top = {i: _top(e) for i, e in mixed.items()}
    rep = dict(parts=specs, data=data_paths, transfer=transfer, rows=len(items), scored=len(mixed),
               agrees_with_label=sum(top[i] == gold[i] for i in top), mean_top_p=sum(math.exp(max(_logp(e).values())) for e in mixed.values()) / len(mixed))
    out.with_suffix(".meta.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep), flush=True)


def runtime(weights: str | None, out: Path):
    """the wired B or L12 (``frontend/planner/sense_pair.py``, README "Added 1 Dec ~14:25"; the folder's manifest says which) on the forms the study scored it on: dev-R
    tune and the eval validation forms. Each reply is tagged as the study tagged it (the rules-only tagger, the form forced to
    SHORT) and read by the rules first (the planner and the span renderer, with a trace); per form: the runtime's mix, the
    rules' meaning off the trace, its pick, and the ms of one form's mix (one reply per call). The comparison with the study's
    stored scores and picks is ``wire_check.py`` (no model)."""
    import torch

    from frontend.planner import render
    from frontend.planner.sense_mlm import _target, rules_sense
    from frontend.planner.sense_pair import SensePair
    from tagger.rule_tagger import rule_labels
    cuda = torch.cuda.is_available()
    t = time.time()
    sp = SensePair.load(weights)
    head = dict(load_s=round(time.time() - t, 1), parts=len(sp.parts), margin=sp.margin, cuda=cuda,
                embeddings=len({id(p.bert.embeddings) for p in sp.parts}), groups=[[g.start, g.stop] for g in sp.groups])
    print(json.dumps(head), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    ms = []
    with out.open("w", encoding="utf-8") as fh:
        for set_name, items in (("devr", [it for it in evalsets.devr() if it["split"] == "tune"]), ("evalv", evalsets.evalv())):
            for it in items:
                words, i, pair = list(it["words"]), it["i"], it["pair"]
                labels = rule_labels(list(words), pair)
                labels[i] = "B-SHORT.en"
                if i + 1 < len(labels) and labels[i + 1].startswith("I-"):
                    labels[i + 1] = "B-" + labels[i + 1][2:]
                tr: dict = {}
                render(" ".join(words), labels, pair, trace=tr)
                tg = _target(words, labels, i)
                rec = dict(set=set_name, id=it["id"], gold=it["sense"], rules=rules_sense(tr, i, words[i]), target=tg is not None)
                if tg is not None:
                    if cuda:
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    mixed, word = sp.read(words, {i: tg})[i]
                    if cuda:
                        torch.cuda.synchronize()
                    ms.append(1000 * (time.perf_counter() - t))
                    p = sp.pick(words, labels, pair, keep=lambda k: k == i, trace=tr).get(i)
                    rec.update(mixed=mixed, word=word, pick=p and p["sense"], written=p and p["word"])
                fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    # the eval validation forms again as the study's `score` stage read them (batches of 16, in evalsets order), per part:
    # the bf16 padding of a batch moves a score a little, so this separates the port from the batch shape
    from frontend.planner.sense_pair import _view
    ev, views = evalsets.evalv(), []
    for it in ev:
        labels = ["O"] * len(it["words"])
        labels[it["i"]] = "B-SHORT.en"
        views.append(_view(list(it["words"]), it["i"], _target(list(it["words"]), labels, it["i"])))
    with out.with_suffix(".parts.jsonl").open("w", encoding="utf-8") as fh:
        for k, part in enumerate(sp.parts):
            for s in range(0, len(views), 16):
                for it, (by, _sp) in zip(ev[s: s + 16], part.scores(views[s: s + 16])):
                    fh.write(json.dumps(dict(id=it["id"], part=k, scores=by), sort_keys=True) + "\n")
    if sp.groups:                                          # the same batches through the grouped forward ``read`` runs
        with out.with_suffix(".groups.jsonl").open("w", encoding="utf-8") as fh:
            for s in range(0, len(views), 16):
                for k, each in enumerate(sp._each(views[s: s + 16])):
                    for it, (by, _sp) in zip(ev[s: s + 16], each):
                        fh.write(json.dumps(dict(id=it["id"], part=k, scores=by), sort_keys=True) + "\n")
    ms.sort()
    head.update(forms=len(ms), ms_mean=round(sum(ms) / len(ms), 1), ms_p50=round(ms[len(ms) // 2], 1),
                ms_p95=round(ms[int(0.95 * (len(ms) - 1))], 1),
                gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None)
    out.with_suffix(".meta.json").write_text(json.dumps(head, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(head), flush=True)


def stack_check(weights: str | None, out: Path, cpu_forms: int = 32):
    """L12's grouped forward (``SensePair._each``: one forward per group of parts) against each part alone, on the eval
    validation forms (README "Stacked engine"). Per part, the largest score difference and the forms whose top meaning
    differs from the part alone in the study's batches of 16 (bf16, the study's scores): the part alone one form per call,
    the grouped forward in batches of 16 and one form per call; then on the CPU in fp32 (no bf16 rounding), the grouped
    forward against each part alone on the first ``cpu_forms`` forms, which separates the math from the rounding."""
    from frontend.planner.sense_mlm import _target
    from frontend.planner.sense_pair import SensePair, _view
    ev, views = evalsets.evalv(), []
    for it in ev:
        labels = ["O"] * len(it["words"])
        labels[it["i"]] = "B-SHORT.en"
        views.append(_view(list(it["words"]), it["i"], _target(list(it["words"]), labels, it["i"])))

    def alone(sp, vs, b):
        return [[x for s in range(0, len(vs), b) for x in p.scores(vs[s: s + b])] for p in sp.parts]

    def grouped(sp, vs, b):
        each = [[] for _ in sp.parts]
        for s in range(0, len(vs), b):
            for k, e in enumerate(sp._each(vs[s: s + b])):
                each[k] += e
        return each

    def diff(a, b):
        top = lambda e: max(e, key=e.get)
        return [dict(max_abs_diff=round(max(abs(x[0][m] - y[0][m]) for x, y in zip(pa, pb) for m in x[0]), 5),
                     top_differs=[ev[i]["id"] for i, (x, y) in enumerate(zip(pa, pb)) if top(x[0]) != top(y[0])])
                for pa, pb in zip(a, b)]

    sp = SensePair.load(weights)
    ref = alone(sp, views, 16)
    rep = dict(groups=[[g.start, g.stop] for g in sp.groups], forms=len(views),
               alone_1=diff(alone(sp, views, 1), ref), grouped_16=diff(grouped(sp, views, 16), ref),
               grouped_1=diff(grouped(sp, views, 1), ref))
    del sp
    cpu = SensePair.load(weights, device="cpu")
    vs = views[:cpu_forms]
    rep["cpu_fp32"] = dict(forms=len(vs), grouped_16=diff(grouped(cpu, vs, 16), alone(cpu, vs, 16)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k in ("groups", "forms")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("parity", "score", "runtime", "soup", "teacher", "stack"))
    ap.add_argument("--parts", nargs="+", help="RUN_DIR:HEAD (parity, score)")
    ap.add_argument("--weights", help="runtime: the SENSE_PAIR folder (default $SENSE_PAIR)")
    ap.add_argument("--llm", help="the E4B base model dir (for an llm part)")
    ap.add_argument("--l2r", help="score: the MuRIL MLM dir for the shipped l2r reader (the reference)")
    ap.add_argument("--set", nargs="+", default=["evalv"], choices=tuple(SETS), help="score: the item sets")
    ap.add_argument("--data", nargs="+", default=[], help="teacher: contraction-format files (their train rows)")
    ap.add_argument("--transfer", nargs="*", default=[], help="teacher: contraction-format files (every row)")
    ap.add_argument("--out", required=True, help="parity: the report json; score: the output dir")
    a = ap.parse_args()
    if a.stage == "runtime":
        runtime(a.weights, Path(a.out))
        return
    if a.stage == "stack":
        stack_check(a.weights, Path(a.out))
        return
    if not a.parts:
        ap.error("--parts is needed for parity and score")
    if a.stage == "parity":
        parity(a.parts, a.llm, Path(a.out))
    elif a.stage == "soup":
        soup(a.parts, Path(a.out))
    elif a.stage == "teacher":
        teacher(a.parts, a.data, a.transfer, Path(a.out))
    else:
        for name in a.set:
            score_set(a.parts, a.llm, a.l2r if name == "evalv" else None, name, Path(a.out))


if __name__ == "__main__":
    main()
