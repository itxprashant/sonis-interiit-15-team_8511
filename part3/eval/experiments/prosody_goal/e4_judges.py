"""E4 learned judges on the E1 defect bench (README "E4"): one metric JSONL per judge for ``bench_score``.

    python -m eval.experiments.prosody_goal.e4_judges plan BENCH_DIR [--cost judge=sec ...]
    python -m eval.experiments.prosody_goal.e4_judges wavlist BENCH_DIR OUT.txt          # wavs of every judge's subset (for the upload)
    python -m eval.experiments.prosody_goal.e4_judges run --judge NAME[,NAME] --bench DIR --out DIR [--shard i/N] [--limit N]
    python -m eval.experiments.prosody_goal.e4_judges merge --judge NAME --out DIR        # shards -> <judge>.jsonl

Judges (GPU, submit only: ``cluster_e4.sh``):
  absolute  utmosv2, audiobox (``audiobox_pq``; CE/CU/PC extras), indicmos (base head; hi-head extra), ridge_head (the team's MMS ridge head,
            ``voice_quality``; the six axes as extras; Hindi-trained, so hi only by default), part4_judge (``member_d/judge/judge.py`` naturalness)
  pairwise  qwen (``llm_pairwise_qwen``), gemma (``llm_pairwise_gemma``): twin vs damaged wav, both orders, A/B read from the next-token logits
  wavlm     ``wavlm_defect_head``: frozen WavLM-large mean-pooled last layer, logistic per family fit on split == fit (doses 0 vs 1+3), scored on test
            (all four doses, so dose 2 is unseen). Clean and null wavs use the pooled head (all families together).

Output: ``<out>/<metric>.jsonl`` holds only the metrics declared in ``bench_metrics.json`` (pass these to ``bench_score score``);
extras go to ``<out>/<judge>.extra.jsonl`` (bench_score refuses undeclared metrics). Rows: ``{wav_id, metric, value}``, ``ensure_ascii=False``,
``sort_keys=True``. Resumable: a wav (or pair) already in the output / ledger is skipped.

Pairwise value convention (so that ``bench_score.paired_auc`` with better = higher equals the share of pairs where the twin is preferred,
ties 0.5): every dose-0 twin / clean wav row carries the reference 0.5; a damaged wav carries ``1 - twin_pref`` where ``twin_pref`` is 1 when
the twin was judged better in BOTH orders, 0 when the damaged wav was judged better in both, else 0.5 (orders disagree or the logits tie).
So the damaged value reads "how often this wav won against its twin": 0 (lost), 0.5 (tie), 1 (won). Raw per-order answers are in
``<judge>.pairs.jsonl``.

Subset (the bench is ~1,488 clips x ~34 wavs; the cap is 3 GPU-h): ``select`` takes, per (family, lang, stratum) on split == test, the
first N clips of one global hash ranking (``rng_for`` seed 4) that are complete for the family (doses 0-3; D1/D2 also the C control), so the
clips are shared across families and a cell has N twins (bench_score's cell needs >= 100: default N = 110). Nulls: the first N_NULL clips.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from shared.rng import rng_for

R = os.environ.get("CLUSTER_ROOT", "/path/to/workdir")
METRICS_JSON = Path(__file__).with_name("bench_metrics.json")
SEED = 4
DAMAGE = ("D1", "D2", "D3", "D4", "D5", "D6", "C")
NULLS = ("N_opus32", "N_gain_p1", "N_gain_m1", "N_stretch3", "N_world")
PAUSE = ("D1", "D2", "C")                     # C is the D1/D2 specificity control, bench_score needs it for those cells
PROMPT = ("Two recordings of the same sentence. Which one has an unnatural pause, or sounds more unnatural? "
          "Answer A or B.")

# profile per judge: families, n clips per (family, lang, stratum), n_null clips per null, langs (None = all), seconds per item
# (wall; UNMEASURED except where noted: 'plan' recomputes with --cost, a debug smoke measures the real one).
PROFILES = {
    "audiobox": {"kind": "abs", "families": DAMAGE, "n": 110, "n_null": 110, "langs": None, "s": 0.025},   # 0.022 s/clip measured (member_d S1a, GPU)
    "indicmos": {"kind": "abs", "families": DAMAGE, "n": 110, "n_null": 110, "langs": None, "s": 0.035},   # 0.032 s/clip measured
    "utmosv2": {"kind": "abs", "families": DAMAGE, "n": 110, "n_null": 110, "langs": None, "s": 0.16},     # 1.25 s/clip measured, CPU-bound: 8 shard procs
    "ridge_head": {"kind": "abs", "families": DAMAGE, "n": 110, "n_null": 110, "langs": ("hi",), "s": 0.12},  # Hindi-trained head; ta only if asked
    "part4_judge": {"kind": "abs", "families": PAUSE, "n": 110, "n_null": 60, "langs": None, "s": 0.4},    # 0.3-0.5 s/clip per its model card
    "qwen": {"kind": "pair", "families": PAUSE, "n": 110, "n_null": 40, "langs": None, "s": 0.8},          # 2 prefill passes per pair, 7B omni
    "gemma": {"kind": "pair", "families": PAUSE, "n": 110, "n_null": 40, "langs": None, "s": 0.6},         # 2 passes, e4b
    "wavlm_defect_head": {"kind": "wavlm", "families": DAMAGE, "n": 110, "n_null": 110, "n_fit": 40, "langs": None, "s": 0.06},
}
JUDGE_METRIC = {"utmosv2": "utmosv2", "audiobox": "audiobox_pq", "indicmos": "indicmos", "ridge_head": "ridge_head",
                "part4_judge": "part4_judge", "qwen": "llm_pairwise_qwen", "gemma": "llm_pairwise_gemma",
                "wavlm_defect_head": "wavlm_defect_head"}
LLM_PATH = {"qwen": "models/qwen2.5-omni-7b", "gemma": "models/gemma-4-e4b-it"}


# --------------------------------------------------------------------------------------------------------- selection (CPU)
def clip_rank(clip_id: str) -> float:
    return rng_for("prosody_goal_e4", "rank", str(clip_id), seed=SEED).random()


def load_bench(path) -> list[dict]:
    p = Path(path)
    p = p / "bench.jsonl" if p.is_dir() else p
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _complete(by_fam, fam) -> bool:
    d = by_fam.get(fam, {})
    return all(k in d for k in (0, 1, 2, 3))


def select(rows, families, n, n_null=None, split="test", langs=None, doses=(0, 1, 2, 3)):
    """-> (wav rows of the subset, sorted by wav_id; {(family, lang, stratum): [clip ids]}). Deterministic, input-order independent."""
    n_null = n if n_null is None else n_null
    clean = {r["wav_id"]: r for r in rows if r["family"] == "clean"}
    by_clip = defaultdict(lambda: defaultdict(dict))
    meta = {}
    for r in rows:
        if r["split"] != split or (langs and r["lang"] not in langs):
            continue
        by_clip[r["clip_id"]][r["family"]][r["dose_level"]] = r
        meta[r["clip_id"]] = (r["lang"], r["stratum"])
    order = sorted(by_clip, key=lambda c: (clip_rank(c), c))
    chosen: dict[tuple, list] = {}
    for fam in list(families) + [f for f in NULLS if f in families or "N" in families]:
        isnull = fam in NULLS
        for cid in order:
            lang_st = meta[cid]
            fams = by_clip[cid]
            if isnull:
                ok = 1 in fams.get(fam, {}) and fams[fam][1]["twin_of"] in clean
            else:
                ok = _complete(fams, fam) and (fam not in ("D1", "D2") or "C" not in families or _complete(fams, "C"))
            if not ok:
                continue
            lst = chosen.setdefault((fam,) + lang_st, [])
            if len(lst) < (n_null if isnull else n):
                lst.append(cid)
    for (fam, lang, st), cids in list(chosen.items()):              # the D1 / D2 control level must exist for every chosen D1 / D2 clip
        if fam in ("D1", "D2") and "C" in families:
            c = chosen.setdefault(("C", lang, st), [])
            c.extend(x for x in cids if x not in c)
    wavs = {}
    for (fam, lang, st), cids in chosen.items():
        for cid in cids:
            for lvl, r in by_clip[cid][fam].items():
                if fam in NULLS or lvl in doses:
                    wavs[r["wav_id"]] = r
                if fam in NULLS:
                    wavs[r["twin_of"]] = clean[r["twin_of"]]
    return [wavs[k] for k in sorted(wavs)], {k: sorted(v) for k, v in sorted(chosen.items())}


def select_for(rows, judge, split="test"):
    p = PROFILES[judge]
    fams = tuple(p["families"]) + (("N",) if p["n_null"] else ())
    return select(rows, fams, p["n"], p["n_null"], split=split, langs=p["langs"])[0]


def select_fit(rows, judge="wavlm_defect_head"):
    p = PROFILES[judge]
    return select(rows, p["families"], p["n_fit"], 0, split="fit", langs=p["langs"], doses=(0, 1, 3))[0]


def shard(items, spec):
    """``"i/N"`` -> items[i::N] of the sorted list (every shard deterministic)."""
    if not spec:
        return list(items)
    i, k = map(int, spec.split("/"))
    return list(items)[i::k]


def pairs_of(sel_rows):
    """[(twin wav_id, damaged wav_id)] for the damaged / null wavs whose twin is in the subset, sorted by damaged id."""
    ids = {r["wav_id"] for r in sel_rows}
    out = [(r["twin_of"], r["wav_id"]) for r in sel_rows
           if (r["family"] in NULLS or (r["family"] in DAMAGE and r["dose_level"] >= 1)) and r["twin_of"] in ids]
    return sorted(out, key=lambda p: p[1])


# ------------------------------------------------------------------------------------------------ pairwise aggregation (CPU)
def twin_pref(ab: str, ba: str) -> float:
    """1 twin better, 0 damaged better, 0.5 tie. ``ab`` = answer with A = twin, B = damaged; ``ba`` = A = damaged, B = twin.
    The answer names the clip judged MORE UNNATURAL; anything but "A"/"B" counts as no preference."""
    bad_ab = {"B": "damaged", "A": "twin"}.get(ab)
    bad_ba = {"A": "damaged", "B": "twin"}.get(ba)
    if bad_ab == bad_ba == "damaged":
        return 1.0
    if bad_ab == bad_ba == "twin":
        return 0.0
    return 0.5


def answer_from_logits(la: float, lb: float, tie_eps: float = 1e-6) -> str:
    return "?" if abs(la - lb) <= tie_eps else ("A" if la > lb else "B")


def pair_metric_rows(ledger, metric, pair_list=None):
    """Ledger rows ``{twin, damaged, ab, ba}`` -> metric rows. Twin / clean reference 0.5; damaged ``1 - twin_pref``."""
    out, seen_ref = [], set()
    for rec in sorted(ledger, key=lambda r: r["damaged"]):
        v = 1.0 - twin_pref(rec["ab"], rec["ba"])
        out.append({"wav_id": rec["damaged"], "metric": metric, "value": v})
        if rec["twin"] not in seen_ref:
            seen_ref.add(rec["twin"])
            out.append({"wav_id": rec["twin"], "metric": metric, "value": 0.5})
    return out


def margin_rows(ledger, metric):
    """Report-only, position-bias-free continuous variant. m_ab = logit(B) - logit(A) with A = twin; m_ba = logit(A) - logit(B) with A = damaged:
    both are evidence that the DAMAGED clip is the unnatural one, and a constant preference for one slot adds +b to m_ab and -b to m_ba, so the
    mean cancels it. damaged value = -(m_ab + m_ba) / 2 (higher = better, like the twin's reference 0)."""
    out, seen = [], set()
    for rec in sorted(ledger, key=lambda r: r["damaged"]):
        out.append({"wav_id": rec["damaged"], "metric": metric, "value": -(rec["margin_ab"] + rec["margin_ba"]) / 2})
        if rec["twin"] not in seen:
            seen.add(rec["twin"])
            out.append({"wav_id": rec["twin"], "metric": metric, "value": 0.0})
    return out


def answer_shares(ledger):
    """Share of A / B / ? answers per order (the position-bias check)."""
    n = max(len(ledger), 1)
    return {o: {a: sum(r[o] == a for r in ledger) / n for a in "AB?"} for o in ("ab", "ba")}


def log_bias(ledger, log=print):
    log("answer shares per order (ab: A=twin; ba: A=damaged):", json.dumps(answer_shares(ledger)))


def fmt_row(wav_id, metric, value):
    v = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else float(value)
    return {"wav_id": wav_id, "metric": metric, "value": v}


def dumps(r) -> str:
    return json.dumps(r, ensure_ascii=False, sort_keys=True)


def read_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


# ------------------------------------------------------------------------------------------------- clips for the cluster bench (CPU)
CLUSTER_W = "/path/to/workdir/member_a"
PATH_MAP = {                                                    # local prefix -> the cluster prefix (the clip records were made locally)
    "outputs/prosody_research/runs/": f"{CLUSTER_W}/member_c_part3_prosody/runs/",
    "outputs/prosody_goal/p_align/bench/wav/": f"{CLUSTER_W}/prosody_goal/p_align/bench/wav/",
}


def prepare_clips(clips, n_test=150, n_fit=45, path_map=None):
    """Clip records -> the subset worth building on the cluster, wav paths rewritten. Per (lang, stratum, split) the first n clips of the same
    hash ranking ``select`` uses (n_test above the 110 of E4-1 so clips with no eligible D1 / D2 / D3 site do not leave a cell short; n_fit
    feeds the WavLM head). Sorted by clip_id, deterministic."""
    path_map = PATH_MAP if path_map is None else path_map
    groups = defaultdict(list)
    for c in clips:
        groups[(c["lang"], c["stratum"], c["split"])].append(c)
    out = []
    for (lang, st, split), cs in sorted(groups.items()):
        cs = sorted(cs, key=lambda c: (clip_rank(c["clip_id"]), c["clip_id"]))[: n_test if split == "test" else n_fit]
        for c in cs:
            c = dict(c)
            for pre, new in path_map.items():
                if c["wav_path"].startswith(pre):
                    c["wav_path"] = new + c["wav_path"][len(pre):]
                    break
            out.append(c)
    return sorted(out, key=lambda c: c["clip_id"])


# ------------------------------------------------------------------------------------------------------------------- plan
def plan(rows, costs=None):
    costs = costs or {}
    tot, lines = 0.0, []
    for j, p in PROFILES.items():
        s = costs.get(j, p["s"])
        if p["kind"] == "pair":
            items = len(pairs_of(select_for(rows, j)))
        else:
            items = len(select_for(rows, j))
            if p["kind"] == "wavlm":
                items += len(select_fit(rows, j))
        h = items * s / 3600
        tot += h
        lines.append(f"{j:18s} {p['kind']:6s} items {items:6d}  s/item {s:5.2f}  {h:5.2f} GPU-h")
    lines.append(f"{'total':18s} {'':6s} {'':18s} {'':5s}  {tot:5.2f} GPU-h (cap 3.0; s/item unmeasured except audiobox/indicmos/utmosv2/part4 per their cards)")
    return "\n".join(lines), tot


# ------------------------------------------------------------------------------------------------------------ audio (GPU side)
def load16(path):
    import soundfile as sf
    import torch
    import torchaudio
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    t = torch.from_numpy(np.ascontiguousarray(x.mean(1)))
    return torchaudio.functional.resample(t, sr, 16000) if sr != 16000 else t


def _write(fp, rows):
    for r in rows:
        fp.write(dumps(r) + "\n")
    fp.flush()


def _paths(bench_dir, sel):
    return {r["wav_id"]: Path(bench_dir) / r["wav"] for r in sel}


def drop_missing(sel, bench_dir, log=print):
    """Rows whose wav is not on disk are dropped and counted (a partial upload must not crash a judge or silently shrink a cell)."""
    ok = [r for r in sel if (Path(bench_dir) / r["wav"]).exists()]
    if len(ok) < len(sel):
        log(f"WARNING: {len(sel) - len(ok)} of {len(sel)} wavs missing under {bench_dir} (e.g. {[r['wav_id'] for r in sel if r not in ok][:3]}); upload incomplete?")
    return ok


def _done_ids(*paths):
    s = set()
    for p in paths:
        s |= {r["wav_id"] for r in read_jsonl(p)}
    return s


def _outname(out, judge, spec, extra=False):
    tag = "" if not spec else "." + spec.replace("/", "of")
    return Path(out) / f"{judge}{'.extra' if extra else ''}{tag}.jsonl"


def run_absolute(judge, rows, bench_dir, out, spec="", limit=0, log=print):
    sel = shard(select_for(rows, judge), spec)
    sel = sel[:limit] if limit else sel
    sel = drop_missing(sel, bench_dir, log)
    paths = _paths(bench_dir, sel)
    main_p, extra_p = _outname(out, JUDGE_METRIC[judge], spec), _outname(out, judge, spec, extra=True)
    done = _done_ids(main_p)
    todo = [r for r in sel if r["wav_id"] not in done]
    log(f"{judge}: {len(sel)} wavs, {len(todo)} to do")
    if judge == "part4_judge":
        return _run_part4(todo, paths, main_p, extra_p, log)
    score = make_scorer(judge)
    t0, fails = time.time(), 0
    with open(main_p, "a", encoding="utf-8") as fm, open(extra_p, "a", encoding="utf-8") as fe:
        for i, r in enumerate(todo, 1):
            try:
                m, ex = score(paths[r["wav_id"]], r)
            except Exception as exc:                                        # one bad wav never stops the run  # noqa: BLE001 - a failure is handled or skipped as before
                fails += 1
                if fails <= 5:
                    log(f"FAIL {r['wav_id']}: {type(exc).__name__}: {str(exc)[:200]}")
                m, ex = None, {}
            _write(fm, [fmt_row(r["wav_id"], JUDGE_METRIC[judge], m)])
            _write(fe, [fmt_row(r["wav_id"], k, v) for k, v in sorted(ex.items())])
            if i % 200 == 0 or i == len(todo):
                log(f"{time.strftime('%T')} {i}/{len(todo)} {(time.time() - t0) / i:.3f} s/wav fails {fails}")


def make_scorer(judge):
    """-> f(path, row) -> (main value, {extra metric: value}). Imports the team's code from the shared tree (read-only)."""
    if judge in ("audiobox", "indicmos", "utmosv2"):
        sys.path.insert(0, f"{R}/member_d/metric3")
        import score_external as S
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if judge == "audiobox":
            fn = S.make_audiobox(dev)
            return lambda p, r: _split(fn(load16(p), None), "audiobox_PQ", "audiobox_")
        if judge == "indicmos":
            fn = S.make_indicmos(dev)
            return lambda p, r: _split(fn(load16(p)), "indicmos_base", "indicmos_")
        fn = S.make_utmosv2(dev, [0])
        return lambda p, r: _split(fn(load16(p)), "utmosv2_f0", "utmosv2_")
    if judge == "ridge_head":
        sys.path.insert(0, f"{R}/naturalness_judge")
        from head import HeadScorer
        hs = HeadScorer()

        def f(p, r):
            d = hs.score_wav(p)
            return d["voice_quality"], {f"ridge_head_{k}": v for k, v in d.items()}
        return f
    raise ValueError(judge)


def _split(d, main_key, prefix):
    """{key: v} -> (v of main_key, extras: every key, lower-cased, never the main one)."""
    main = d.get(main_key)
    return main, {k.lower(): v for k, v in d.items() if k != main_key}


def _run_part4(todo, paths, main_p, extra_p, log, chunk=1500):
    """The Part 4 CLI (conda main, one GPU) on a manifest of wav, language, text; naturalness -> metric, pronunciation proxy -> extra."""
    import csv
    import subprocess
    work = main_p.parent / "part4_work"
    work.mkdir(parents=True, exist_ok=True)
    todo = sorted(todo, key=lambda r: (r["lang"][:2], r["wav_id"]))   # judge.py splits by language and expects features in manifest order
    starts = []
    for i, r in enumerate(todo):                                      # one language per chunk
        if i == 0 or r["lang"][:2] != todo[i - 1]["lang"][:2] or i - starts[-1] >= chunk:
            starts.append(i)
    for c0, c1 in zip(starts, starts[1:] + [len(todo)]):
        part = todo[c0:c1]
        man, outc = work / f"man_{c0:06d}.csv", work / f"scores_{c0:06d}.csv"
        with open(man, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "audio_path", "language", "text"])
            for r in part:
                w.writerow([r["wav_id"], str(paths[r["wav_id"]]), r["lang"][:2], " ".join(x["word"] for x in r["words"])])
        if not outc.exists():
            errp = work / f"judge_{c0:06d}.err"
            with open(errp, "w", encoding="utf-8") as ef:
                rc = subprocess.run([sys.executable, f"{R}/member_d/judge/judge.py", "--manifest", str(man), "--out", str(outc),
                                     "--work", str(work / f"w_{c0:06d}")], stderr=ef, check=False).returncode
            if rc:
                tail = errp.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                raise SystemExit(f"judge.py exit {rc}; stderr in {errp}:\n" + "\n".join(tail))
        got = defaultdict(dict)
        with open(outc, encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                got[rec["clip_id"]][rec["criterion"]] = float(rec["score"])
        with open(main_p, "a", encoding="utf-8") as fm, open(extra_p, "a", encoding="utf-8") as fe:
            for r in part:
                g = got.get(r["wav_id"], {})
                _write(fm, [fmt_row(r["wav_id"], "part4_judge", g.get("naturalness"))])
                _write(fe, [fmt_row(r["wav_id"], "part4_pronunciation", g.get("pronunciation"))])
        log(f"{time.strftime('%T')} part4 chunk {c0}: {len(part)} wavs")


# ---------------------------------------------------------------------------------------------------------- pairwise (GPU)
def make_pair_model(judge):
    """-> ask(wav_a (16 kHz tensor), wav_b) -> (logit of "A", logit of "B") at the first answer token."""
    import torch
    path = f"{R}/{LLM_PATH[judge]}"
    if judge == "gemma":
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        proc = AutoProcessor.from_pretrained(path)
        model = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
        tok = proc.tokenizer

        def build(a, b):
            msgs = [{"role": "user", "content": [
                {"type": "text", "text": "Recording A:"}, {"type": "audio", "audio": a.numpy()},
                {"type": "text", "text": "Recording B:"}, {"type": "audio", "audio": b.numpy()},
                {"type": "text", "text": PROMPT}]}]
            return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        net = model
    else:                                                                    # qwen2.5-omni-7b: the thinker only (no talker, no speech output)
        from transformers import (
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniProcessor,
        )
        proc = Qwen2_5OmniProcessor.from_pretrained(path)
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
        if hasattr(model, "disable_talker"):
            model.disable_talker()
        tok = proc.tokenizer
        sysmsg = {"role": "system", "content": [{"type": "text", "text": (
            "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, "
            "as well as generating text and speech.")}]}

        def build(a, b):
            msgs = [sysmsg, {"role": "user", "content": [
                {"type": "text", "text": "Recording A:"}, {"type": "audio", "audio": a.numpy()},
                {"type": "text", "text": "Recording B:"}, {"type": "audio", "audio": b.numpy()},
                {"type": "text", "text": PROMPT}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            try:
                return proc(text=text, audio=[a.numpy(), b.numpy()], sampling_rate=16000, return_tensors="pt", padding=True)
            except TypeError:                                                  # older processors name it ``audios``
                return proc(text=text, audios=[a.numpy(), b.numpy()], sampling_rate=16000, return_tensors="pt", padding=True)
        net = getattr(model, "thinker", model)
    ida, idb = tok.encode("A", add_special_tokens=False)[-1], tok.encode("B", add_special_tokens=False)[-1]

    def ask(a, b):
        inp = build(a, b).to(model.device)
        with torch.no_grad():
            lg = net(**inp).logits[0, -1].float()
        return float(lg[ida]), float(lg[idb])
    return ask


def run_pairwise(judge, rows, bench_dir, out, spec="", limit=0, log=print):
    pairs = shard(pairs_of(select_for(rows, judge)), spec)
    pairs = pairs[:limit] if limit else pairs
    paths = {r["wav_id"]: Path(bench_dir) / r["wav"] for r in rows}
    n0 = len(pairs)
    pairs = [p for p in pairs if paths[p[0]].exists() and paths[p[1]].exists()]
    if len(pairs) < n0:
        log(f"WARNING: {n0 - len(pairs)} of {n0} pairs dropped, a wav is missing under {bench_dir} (upload incomplete?)")
    if not pairs:
        raise SystemExit("no pair has both wavs on disk")
    ledger_p = _outname(out, judge + ".pairs", spec)
    done = {r["damaged"] for r in read_jsonl(ledger_p)}
    todo = [p for p in pairs if p[1] not in done]
    log(f"{judge}: {len(pairs)} pairs, {len(todo)} to do")
    ask = make_pair_model(judge)
    cache: dict = {}

    def wav(i):
        if i not in cache:
            if len(cache) > 256:
                cache.pop(next(iter(cache)))
            cache[i] = load16(paths[i])
        return cache[i]
    t0 = time.time()
    with open(ledger_p, "a", encoding="utf-8") as f:
        for k, (tw, dm) in enumerate(todo, 1):
            try:
                a1, b1 = ask(wav(tw), wav(dm))                                  # A = twin, B = damaged
                a2, b2 = ask(wav(dm), wav(tw))                                  # A = damaged, B = twin
                rec = {"twin": tw, "damaged": dm, "ab": answer_from_logits(a1, b1), "ba": answer_from_logits(a2, b2),
                           "margin_ab": b1 - a1, "margin_ba": a2 - b2}
            except Exception as exc:  # noqa: BLE001 - a failure is handled or skipped as before
                log(f"FAIL {dm}: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            f.write(dumps(rec) + "\n")
            f.flush()
            if k % 10 == 0 or k == len(todo):
                log(f"{time.strftime('%T')} {k}/{len(todo)} {(time.time() - t0) / k:.2f} s/pair")
    finalize_pairwise(judge, out, spec)


def finalize_pairwise(judge, out, spec=""):
    led = read_jsonl(_outname(out, judge + ".pairs", spec))
    main_p = _outname(out, JUDGE_METRIC[judge], spec)
    main_p.write_text("".join(dumps(r) + "\n" for r in pair_metric_rows(led, JUDGE_METRIC[judge])), encoding="utf-8")
    _outname(out, judge, spec, extra=True).write_text("".join(dumps(r) + "\n" for r in margin_rows(led, JUDGE_METRIC[judge] + "_margin")), encoding="utf-8")
    log_bias(led)


# ---------------------------------------------------------------------------------------------------------------- WavLM head
def run_wavlm(rows, bench_dir, out, spec="", limit=0, log=print):
    """Extract (cached) mean-pooled WavLM-large features of the fit + test subsets, fit the per-family logistic heads, score the test wavs."""
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    j = "wavlm_defect_head"
    sel = {r["wav_id"]: r for r in select_for(rows, j) + select_fit(rows, j)}
    if limit:                      # smoke: half from each split, so the fit side is not empty
        ids = [i for sp in ("fit", "test") for i in sorted(k for k in sel if sel[k]["split"] == sp)[:max(limit // 2, 1)]]
    else:
        ids = sorted(sel)
    ids = [i for i in ids if (Path(bench_dir) / sel[i]["wav"]).exists()]
    nfit = sum(sel[i]["split"] == "fit" for i in ids)
    log(f"wavlm: {nfit} fit wavs, {len(ids) - nfit} test wavs on disk")
    if not nfit:
        raise SystemExit("no split == fit wavs in the subset: nothing to fit the heads on")
    feats_p = Path(out) / "wavlm_feats.npz"
    have = {}
    if feats_p.exists():
        z = np.load(feats_p, allow_pickle=False)
        have = dict(zip(z["ids"].tolist(), z["X"]))
    todo = [i for i in ids if i not in have]
    log(f"wavlm: {len(ids)} wavs, {len(todo)} to extract")
    if todo:
        path = f"{R}/models/wavlm-large"
        fe = AutoFeatureExtractor.from_pretrained(path)
        model = WavLMModel.from_pretrained(path).to("cuda").eval()
        t0 = time.time()
        for k, i in enumerate(todo, 1):
            x = load16(Path(bench_dir) / sel[i]["wav"]).numpy()
            inp = fe(x, sampling_rate=16000, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = model(**inp).last_hidden_state[0].float().mean(0).cpu().numpy()
            have[i] = h
            if k % 500 == 0 or k == len(todo):
                np.savez(feats_p, ids=np.array(sorted(have)), X=np.stack([have[a] for a in sorted(have)]))
                log(f"{time.strftime('%T')} {k}/{len(todo)} {(time.time() - t0) / k:.3f} s/wav")
    values = fit_and_score({i: have[i] for i in ids if i in have}, sel)
    log(f"wavlm: scored {sum(sel[i]['split'] == 'test' for i in values)} test wavs; families with a head: "
        f"{sorted({sel[i]['family'] for i in values if sel[i]['family'] in DAMAGE and sel[i]['split'] == 'test'})}")
    p = _outname(out, "wavlm_defect_head", spec)
    p.write_text("".join(dumps(fmt_row(i, "wavlm_defect_head", values.get(i))) + "\n" for i in sorted(values) if sel[i]["split"] == "test"),
                 encoding="utf-8")


def fit_and_score(feats: dict, sel: dict, C: float = 0.05) -> dict:
    """Per-family logistic heads on split == fit (label: damaged dose 1 or 3 = 1, dose 0 = 0; dose 2 never seen); the pooled head for the rest.
    Standardised with the fit statistics; C fixed (not tuned). -> {wav_id: P(defect)} for every wav in ``feats`` (test wavs of the family
    get the family head; clean and null wavs the pooled head)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit(ids):
        if not ids:
            return None
        X = np.stack([feats[i] for i in ids])
        y = np.array([0 if sel[i]["dose_level"] == 0 else 1 for i in ids])
        if len(set(y)) < 2:
            return None
        sc = StandardScaler().fit(X)
        return sc, LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y)
    fit_ids = [i for i in feats if sel[i]["split"] == "fit" and sel[i]["family"] in DAMAGE and sel[i]["dose_level"] in (0, 1, 3)]
    heads = {fam: fit([i for i in fit_ids if sel[i]["family"] == fam]) for fam in DAMAGE}
    pooled = fit(fit_ids)
    out = {}
    for i, x in feats.items():
        h = heads.get(sel[i]["family"]) if sel[i]["family"] in DAMAGE else pooled
        if h is not None:
            out[i] = float(h[1].predict_proba(h[0].transform(x[None]))[0, 1])
    return out


# ------------------------------------------------------------------------------------------------------------------- merge
def merge(judge, out):
    """Shard files <metric>.<i>of<N>.jsonl -> <metric>.jsonl (the extra file likewise)."""
    out = Path(out)
    for stem in (JUDGE_METRIC[judge], judge + ".extra"):
        rows, seen = [], set()
        for p in sorted(out.glob(f"{stem}.*of*.jsonl")):
            for r in read_jsonl(p):
                k = (r["wav_id"], r["metric"])
                if k not in seen:
                    seen.add(k)
                    rows.append(r)
        if rows:
            (out / f"{stem}.jsonl").write_text("".join(dumps(r) + "\n" for r in sorted(rows, key=lambda r: (r["metric"], r["wav_id"]))),
                                                encoding="utf-8")
    if judge in LLM_PATH:
        led = [r for p in sorted(out.glob(f"{judge}.pairs.*of*.jsonl")) for r in read_jsonl(p)]
        if led:
            (out / f"{JUDGE_METRIC[judge]}.jsonl").write_text(
                "".join(dumps(r) + "\n" for r in pair_metric_rows(led, JUDGE_METRIC[judge])), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("bench")
    p.add_argument("--cost", action="append", default=[], help="judge=seconds per item")
    cl = sub.add_parser("clips", help="select + rewrite clip records for the bench built on the cluster")
    cl.add_argument("inputs", nargs="+")
    cl.add_argument("--out", required=True)
    cl.add_argument("--n-test", type=int, default=150)
    cl.add_argument("--n-fit", type=int, default=45)
    w = sub.add_parser("wavlist")
    w.add_argument("bench")
    w.add_argument("out")
    r = sub.add_parser("run")
    r.add_argument("--judge", required=True)
    r.add_argument("--bench", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--shard", default="")
    r.add_argument("--limit", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("--judge", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "plan":
        text, _ = plan(load_bench(a.bench), {k: float(v) for k, v in (c.split("=") for c in a.cost)})
        print(text)
    elif a.cmd == "clips":
        recs = [json.loads(l) for f in a.inputs for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
        sub_ = prepare_clips(recs, a.n_test, a.n_fit)
        Path(a.out).write_text("".join(dumps(c) + "\n" for c in sub_), encoding="utf-8")
        cnt = defaultdict(int)
        for c in sub_:
            cnt[(c["lang"], c["stratum"], c["split"])] += 1
        print(len(sub_), "clips", dict(sorted(cnt.items())))
    elif a.cmd == "wavlist":
        rows = load_bench(a.bench)
        keep = set()
        for j, pr in PROFILES.items():
            keep |= {x["wav"] for x in select_for(rows, j)}
            if pr["kind"] == "wavlm":
                keep |= {x["wav"] for x in select_fit(rows, j)}
        Path(a.out).write_text("".join(f"{k}\n" for k in sorted(keep)), encoding="utf-8")
        print(len(keep), "wavs")
    elif a.cmd == "merge":
        merge(a.judge, a.out)
    else:
        if not os.environ.get("JOB_ID") and not os.environ.get("E4_ALLOW_LOCAL"):
            raise SystemExit("e4_judges run needs a GPU job (submit cluster_e4.sh), never a login node")
        rows = load_bench(a.bench)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for j in a.judge.split(","):
            if j not in PROFILES:
                raise SystemExit(f"unknown judge {j!r}; one of {sorted(PROFILES)}")
            kind = PROFILES[j]["kind"]
            if kind == "abs":
                run_absolute(j, rows, a.bench, a.out, a.shard, a.limit)
            elif kind == "pair":
                run_pairwise(j, rows, a.bench, a.out, a.shard, a.limit)
            else:
                run_wavlm(rows, a.bench, a.out, a.shard, a.limit)


if __name__ == "__main__":
    main()
