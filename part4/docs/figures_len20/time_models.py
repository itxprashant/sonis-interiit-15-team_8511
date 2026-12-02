"""Measure seconds per clip of the Part 4 scorers on the laptop CPU, with one fixed protocol.

PROTOCOL (fixed before any model was timed)

Hardware and threads
  Same laptop for every model (CPU name, logical cores and RAM are written to docs/compute_and_pareto.md). Every
  model runs on CPU with 4 threads: OMP_NUM_THREADS = MKL_NUM_THREADS = 4, torch.set_num_threads(4), and the ONNX
  sessions of the repo already use 4 intra-op threads (IndicConformer, CAM++, ResNet34). Batch size 1, no GPU, no
  batching, no caching across clips.

Clips
  Per language (Hindi, Tamil) a fixed set of 12 clips of about 10 s, built by `make_clips` from public Kathbath
  recordings that are already local: each clip joins two whole source recordings (0.1 s of silence between them) so
  that its length is between 9.5 s and 10.5 s and its text is the two source texts joined by a space. Selection uses
  random.Random(0), so the set is reproducible; the list of source files and clip lengths is
  docs/figures/timing_clip_set.csv. Clip 0 is the warm-up (not counted), clips 1 to 10 are timed, clip 11 is the
  reference recording of the speaker-similarity pair. No private recording is used.

What counts as time
  Model loading (weights, tokenizer, adapter, session creation) is timed separately and reported as load_s, never
  inside seconds per clip. The timed region is the scorer's own function on an already decoded 16 kHz waveform (for
  the pronunciation scorers, which take a path, the call that reads the file, runs the network and does the scoring
  arithmetic, as the CLI does) and nothing else; time.perf_counter, wall clock.
    Naturalness: UTMOS22 .score(wave); e31_raw score function (first 7 MMS-300m layers + ridge head); the parts of
      E52 that can run here: signal statistics, DSP vector, Audiobox Aesthetics (separate environment); E52 total =
      the sum of those parts and of e31_raw and UTMOS22 for the same clip (the E52 head arithmetic is negligible and
      is not timed; UTMOSv2 is not installed here and is not timed).
    Speaker similarity: the scoring of ONE clip against ONE reference recording, both 10 s, both embedded afresh
      (no embedding cache): two forward passes + cosine; for CAM++ alone and CAM++ + ECAPA this is the CLI's
      FinalScorer.pair with AS-norm against the 440-clip cohort and explain=False (the deployed score).
    Pronunciation: forced-CTC scoring of one clip with its text including the rival texts (the scorer's own
      score(path, text)), plus the minimal-pair decision between the text and one rival text (decide), as the CLI does
      for a clip with one minimal-pair word. For the Tamil P6 ensemble the three members' (forward pass + rival
      table) times are measured per clip in one process, one model after the other as the CLI does, and added to the
      time of the ensemble arithmetic.
  Peak RAM is the process peak working set after the timed batch.

Repetitions and statistics
  One warm-up clip, then the 10 timed clips, each timed once (10 samples per language; naturalness and speaker
  similarity use both languages, 20 samples, and the pooled median is reported). Reported: median seconds per clip,
  10th and 90th percentile, and the clip length. Raw per-clip values: timing_results.csv (model, language, clip,
  seconds, run_id); load time, peak RAM and the machine state: timing_load.csv; the statistics: timing_summary.csv
  (`summarize`).

Quiet machine
  Before each timed batch the script samples total CPU use for 3 s and waits (polling) until it is below 30 % (up
  to 2 minutes); after the batch it estimates the CPU share used by other processes = machine CPU over the timed
  window minus this process's own CPU time. A run with more than 25 % foreign CPU is flagged `contaminated` in
  timing_load.csv and is repeated. Machine CPU use before the batch and the foreign share are recorded (Windows has
  no load average).
  Deviation, decided after the first trial runs: other jobs (not model jobs) kept the laptop at 20 to 100 % CPU for
  hours, so the thresholds were first 12 %/10 %, then relaxed to 30 %/25 % with a 2-minute wait cap (4 of the 8 cores stay free for the timed
  process up to that load). Runs before the change used the stricter rule and are marked in timing_load.csv by their
  contaminated flag as recorded at that time.

Run discipline
  Every model-loading call is run under the repository's heavy-compute lock, one model per process, so the peak
  RAM of a row belongs to that model alone (the three Tamil P6 members share one process, loaded one at a time).

Usage (from the repository root, with the project's Python)
    python docs/figures/time_models.py make_clips --data_root <folder with manifest.csv> --out_dir <folder>
    python docs/figures/time_models.py run <model> --clips <folder> --run_id <id>
    python docs/figures/time_models.py summarize
Models: utmos22 e31_raw e52_signal_stats e52_dsp e52_audiobox utmosv2_5fold (separate environment) | wavlm_sv unispeech_sv ecapa campp_as r34
        campp_ecapa | xnpx_hi ic_hi mms_ta_optionc p6_ta
"""

from __future__ import annotations

import os

THREADS = 4
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = str(THREADS)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import csv
import gc
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "timing_results.csv"
LOADS = HERE / "timing_load.csv"
SUMMARY = HERE / "timing_summary.csv"
CLIPSET = HERE / "timing_clip_set.csv"
LANGS = ("Hindi", "Tamil")
N_PER_LANG = 12          # 0 warm-up, 1..10 timed, 11 reference
QUIET_PCT, FOREIGN_PCT, MAX_WAIT_S = 30.0, 25.0, 120
SR = 16000

NAT = ["utmos22", "e31_raw", "e52_signal_stats", "e52_dsp", "e52_audiobox", "utmosv2_5fold"]
SPK = ["wavlm_sv", "unispeech_sv", "ecapa", "campp_as", "r34", "campp_ecapa"]
PRON = ["xnpx_hi", "ic_hi", "mms_ta_optionc", "p6_ta"]

try:
    import psutil
except ImportError:  # the Audiobox environment may not ship psutil
    psutil = None


# ------------------------------------------------------------------------------------------ clips
def make_clips(data_root: Path, out_dir: Path) -> None:
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((data_root / "manifest.csv").open(encoding="utf-8", newline="")))
    listing = []
    for lang in LANGS:
        pool = [r for r in rows if r["language"] == lang]
        rng = random.Random(0)
        rng.shuffle(pool)
        used, made = set(), []
        for i, a in enumerate(pool):
            if len(made) == N_PER_LANG:
                break
            if i in used:
                continue
            for j in range(i + 1, len(pool)):
                if j in used:
                    continue
                total = float(a["duration"]) + float(pool[j]["duration"]) + 0.1
                if 9.5 <= total <= 10.5:
                    used |= {i, j}
                    made.append((a, pool[j]))
                    break
        if len(made) < N_PER_LANG:
            raise SystemExit(f"only {len(made)} {lang} clips of 10 s could be built")
        for k, (a, b) in enumerate(made):
            parts = []
            for r in (a, b):
                w, sr = sf.read(str(data_root / r["audio_path"]), dtype="float32", always_2d=True)
                assert sr == SR, sr
                parts.append(w.mean(1))
            wave = np.concatenate([parts[0], np.zeros(int(0.1 * SR), np.float32), parts[1]])
            cid = f"{lang[:2].lower()}_{k:02d}"
            sf.write(str(out_dir / f"{cid}.wav"), wave, SR, subtype="PCM_16")
            listing.append({"clip": cid, "language": lang,
                            "role": "warm-up" if k == 0 else "reference" if k == N_PER_LANG - 1 else "timed",
                            "duration_s": round(len(wave) / SR, 3), "text": a["text"] + " " + b["text"],
                            "sources": "|".join(Path(r["audio_path"]).as_posix() for r in (a, b))})
    with (out_dir / "clip_set.csv").open("w", encoding="utf-8", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(listing[0]))
        wr.writeheader()
        wr.writerows(listing)
    with CLIPSET.open("w", encoding="utf-8", newline="") as h:  # the committed list: no text, sources relative
        cols = ["clip", "language", "role", "duration_s", "sources"]
        wr = csv.DictWriter(h, fieldnames=cols)
        wr.writeheader()
        wr.writerows({c: r[c] for c in cols} for r in listing)
    print(f"wrote {len(listing)} clips to {out_dir}")


def read_clips(clips: Path) -> list[dict]:
    rows = list(csv.DictReader((clips / "clip_set.csv").open(encoding="utf-8", newline="")))
    for r in rows:
        r["path"] = clips / f"{r['clip']}.wav"
        r["duration_s"] = float(r["duration_s"])
    return rows


# ------------------------------------------------------------------------------------- machine state
def wait_quiet() -> tuple[float, float, bool]:
    """Wait until the machine is below QUIET_PCT CPU. Returns (seconds waited, last CPU %, quiet reached)."""
    if psutil is None:
        return 0.0, float("nan"), True
    t0 = time.time()
    while True:
        pct = psutil.cpu_percent(interval=3.0)
        if pct < QUIET_PCT:
            return time.time() - t0, pct, True
        if time.time() - t0 > MAX_WAIT_S:
            return time.time() - t0, pct, False
        print(f"machine busy ({pct:.0f} % CPU), waiting", file=sys.stderr, flush=True)
        time.sleep(20)


class Window:
    """Machine CPU use and this process's CPU time over the timed batch -> foreign CPU share."""

    def __enter__(self):
        self.proc = psutil.Process() if psutil else None
        if self.proc:
            psutil.cpu_percent(interval=None)
            c = self.proc.cpu_times()
            self.cpu0 = c.user + c.system
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        wall = time.perf_counter() - self.t0
        if not self.proc:
            self.machine = self.own = self.foreign = float("nan")
            return
        self.machine = psutil.cpu_percent(interval=None)
        c = self.proc.cpu_times()
        self.own = 100.0 * (c.user + c.system - self.cpu0) / (wall * psutil.cpu_count())
        self.foreign = max(0.0, self.machine - self.own)


def peak_ram_mb() -> float:
    if not psutil:
        return float("nan")
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 0)


def append_csv(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(rows[0]))
        if new:
            wr.writeheader()
        wr.writerows(rows)


def timed_batch(model: str, items: list[dict], fn, run_id: str, load_s: float, note: str = "") -> None:
    """items[0] is the warm-up. fn(item) does the scoring. Appends per-clip seconds and the load/state row."""
    waited, quiet_pct, quiet = wait_quiet()
    avail = round(psutil.virtual_memory().available / 2**20) if psutil else ""
    fn(items[0])  # warm-up, not counted
    out, lengths = [], []
    with Window() as win:
        for it in items[1:]:
            t0 = time.perf_counter()
            fn(it)
            dt = time.perf_counter() - t0
            out.append({"model": model, "language": it["language"], "clip": it["clip"], "seconds": f"{dt:.4f}", "run_id": run_id})
            lengths.append(it["duration_s"])
    append_csv(RESULTS, out)
    contaminated = (not quiet) or (win.foreign > FOREIGN_PCT)
    append_csv(LOADS, [{
        "run_id": run_id, "model": model, "load_s": f"{load_s:.2f}", "peak_ram_mb": peak_ram_mb(),
        "clip_len_median_s": round(float(np.median(lengths)), 2), "n_timed": len(out), "threads": THREADS,
        "machine_cpu_pct_before": round(quiet_pct, 1), "waited_for_quiet_s": round(waited), "ram_available_mb_before": avail,
        "machine_cpu_pct_during": round(win.machine, 1), "own_cpu_pct_during": round(win.own, 1),
        "foreign_cpu_pct_during": round(win.foreign, 1), "contaminated": contaminated, "note": note}])
    ts = [float(r["seconds"]) for r in out]
    print(f"{model}: median {np.median(ts):.3f} s  p10 {np.percentile(ts, 10):.3f}  p90 {np.percentile(ts, 90):.3f}  "
          f"load {load_s:.1f} s  foreign CPU {win.foreign:.1f} %  contaminated={contaminated}", flush=True)


def ordered(rows: list[dict], langs=LANGS) -> list[dict]:
    """Warm-up first (clip 0 of the first language), then the timed clips of each language."""
    keep = [r for r in rows if r["language"] in langs]
    warm = [r for r in keep if r["role"] == "warm-up"][:1]
    return warm + [r for r in keep if r["role"] == "timed"]


def set_threads():
    import torch

    torch.set_num_threads(THREADS)
    return torch


# ------------------------------------------------------------------------------------------ models
def run_nat(model: str, rows: list[dict], run_id: str) -> None:
    if model == "e52_audiobox":
        return run_audiobox(rows, run_id)
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    set_threads()
    from naturalness.common import load_audio_16k

    waves = {r["clip"]: load_audio_16k(r["path"]) for r in rows}
    lang_code = {"Hindi": "hi", "Tamil": "ta"}
    t0 = time.perf_counter()
    if model == "utmos22":
        from naturalness.models import UtmosScorer

        s = UtmosScorer()
        fn = lambda it: s.score(waves[it["clip"]])
    elif model == "e31_raw":
        from naturalness.score import load_e10b_anc0_scorer

        f = load_e10b_anc0_scorer(Path("models"), "e31_raw")
        fn = lambda it: f(waves[it["clip"]], lang_code[it["language"]])
    elif model == "e52_signal_stats":
        from naturalness.exp_e1_signal_stats import compute_signal_stats

        fn = lambda it: compute_signal_stats(waves[it["clip"]])
    elif model == "e52_dsp":
        from naturalness.exp_e42_dsp import extract_dsp_vec

        fn = lambda it: extract_dsp_vec(waves[it["clip"]])
    else:
        raise SystemExit(model)
    load_s = time.perf_counter() - t0
    timed_batch(model, ordered(rows), fn, run_id, load_s)


def run_audiobox(rows: list[dict], run_id: str) -> None:
    """Audiobox Aesthetics (PC, PQ) as the E52 scorer calls it; needs the separate environment that has the package."""
    import soundfile as sf
    import torch
    from audiobox_aesthetics.infer import initialize_predictor

    torch.set_num_threads(THREADS)
    waves = {}
    for r in rows:
        w, _ = sf.read(str(r["path"]), dtype="float32", always_2d=True)
        waves[r["clip"]] = torch.from_numpy(np.ascontiguousarray(w.mean(1), np.float32))[None]
    t0 = time.perf_counter()
    pred = initialize_predictor()
    load_s = time.perf_counter() - t0
    fn = lambda it: pred.forward([{"path": waves[it["clip"]], "sample_rate": SR}])
    timed_batch("e52_audiobox", ordered(rows), fn, run_id, load_s, note="separate environment, torch " + torch.__version__)


def run_utmosv2(rows: list[dict], run_id: str) -> None:
    """UTMOSv2 as E52 uses it: five folds of fusion_stage3, one clip at a time, 1 repetition, CPU; needs the separate
    environment with the `utmosv2` package (not the scorer's environment: it upgrades torch)."""
    import torch
    import utmosv2

    torch.set_num_threads(THREADS)
    t0 = time.perf_counter()
    models = [utmosv2.create_model(pretrained=True, fold=f, device="cpu") for f in range(5)]
    load_s = time.perf_counter() - t0

    def fn(it):
        for m in models:
            m.predict(input_path=str(it["path"]), num_repetitions=1, device="cpu", verbose=False)

    timed_batch("utmosv2_5fold", ordered(rows), fn, run_id, load_s, note="separate environment, torch " + torch.__version__)


def run_spk(model: str, rows: list[dict], run_id: str) -> None:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    set_threads()
    from naturalness.common import load_audio_16k

    waves = {r["clip"]: load_audio_16k(r["path"]) for r in rows}
    ref = {r["language"]: r["clip"] for r in rows if r["role"] == "reference"}
    counter = [0]
    t0 = time.perf_counter()
    if model in ("campp_as", "campp_ecapa"):
        from speaker_similarity.final import FinalScorer

        sc = FinalScorer(model, explain=False)

        def fn(it):
            counter[0] += 1
            n = counter[0]  # fresh cache keys: both embeddings are computed every call
            res = sc.pair(f"ref{n}", waves[ref[it["language"]]], f"clip{n}", waves[it["clip"]])
            assert res is not None

    else:
        if model == "wavlm_sv":
            from speaker_similarity.wavlm_sv import WavLMSV

            emb = WavLMSV()
        elif model == "unispeech_sv":
            from speaker_similarity.embedders import UniSpeechSATSV

            emb = UniSpeechSATSV()
        elif model == "ecapa":
            import speaker_similarity.wespeaker_onnx  # noqa: F401  (real torchaudio is imported before ECAPA stubs it)
            from speaker_similarity.embedders import EcapaSB

            emb = EcapaSB()
        elif model == "r34":
            from speaker_similarity.wespeaker_onnx import WeSpeakerONNX

            emb = WeSpeakerONNX("wespeaker_r34", threads=THREADS)
        else:
            raise SystemExit(model)

        def fn(it):
            a = emb.embed(waves[ref[it["language"]]])
            b = emb.embed(waves[it["clip"]])
            assert a is not None and b is not None
            float(np.dot(a, b))

    load_s = time.perf_counter() - t0
    timed_batch(model, ordered(rows), fn, run_id, load_s, note="one clip against one reference, both 10 s, two forward passes")


def rival_text(text: str, language: str) -> str | None:
    """One rival text: the intended text with one contrast edit applied (stands for a minimal-pair word)."""
    from pronunciation.gop_core import apply_edit, base_text, ortho_edits

    chars = ["|" if c == " " else c for c in base_text(text)]
    edits = ortho_edits(chars, language)
    if not edits:
        return None
    return "".join(apply_edit(chars, edits[len(edits) // 2])).replace("|", " ")


def run_pron(model: str, rows: list[dict], run_id: str) -> None:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    set_threads()
    lang = "Hindi" if model in ("xnpx_hi", "ic_hi") else "Tamil"
    items = ordered(rows, (lang,))
    for it in items:
        it["rival"] = rival_text(it["text"], lang)
        assert it["rival"], it["clip"]
    if model == "p6_ta":
        return run_p6_tamil(items, run_id)
    t0 = time.perf_counter()
    if model == "xnpx_hi":
        from pronunciation.models import PhonemeEngine

        eng = PhonemeEngine("cpu")
    elif model == "ic_hi":
        from pronunciation.models import IndicConformerEngine

        eng = IndicConformerEngine("Hindi", "cpu")
    elif model == "mms_ta_optionc":
        from pronunciation.models import LetterEngine

        eng = LetterEngine("tam", "cpu")
    else:
        raise SystemExit(model)
    load_s = time.perf_counter() - t0

    def fn(it):
        score, _, _ = eng.score(it["path"], it["text"], how="worst1", explain=False)
        eng.decide(eng.logp(it["path"]), it["text"], it["rival"])  # the forward pass is cached, as in the CLI
        assert score is not None

    timed_batch(model, items, fn, run_id, load_s, note="score(path,text) with rivals + decide(text, one rival text)")


def run_p6_tamil(items: list[dict], run_id: str) -> None:
    """Three members one after the other (as TamilP6Engine.prepare does), per-clip times, then the ensemble arithmetic."""
    from pronunciation import p6_tamil as p6
    from pronunciation.gop_core import ctc_loglik

    p6.ic_assets_dir()  # raises if the gated snapshot is not local
    tables: dict[str, dict[str, list]] = {}
    labels = {"mms_tam": "mms_ta_p6member", "cdac_ta": "cdac_ta_p6member", "conf_ta": "conf_ta_p6member"}
    for name in p6.MODELS:
        t0 = time.perf_counter()
        m = p6.LOADERS[name]("cpu")
        load_s = time.perf_counter() - t0
        tables[name] = {}

        def fn(it, m=m, name=name):
            lp = m.logp(it["path"])
            tables[name][it["clip"]] = p6.edit_table(lp, it["text"], m.conv)[1]
            if name == "mms_tam":  # the CLI's word decision uses the mms_tam posteriors
                a, b = m.conv(p6.chars_of(it["text"])), m.conv(p6.chars_of(it["rival"]))
                ctc_loglik(lp, [list(a), list(b)], m.conv.blank)

        timed_batch(labels[name], items, fn, run_id, load_s, note="forward pass + rival table (+ word decision for mms_tam)")
        del m, fn
        gc.collect()

    def combine_fn(it):
        pos = p6.positions(p6.combine({n: tables[n][it["clip"]] for n in p6.MODELS}))
        p6.clip_log_q([g for g, _, _ in pos.values()])

    timed_batch("p6_ta_ensemble_arithmetic", items, combine_fn, run_id, 0.0, note="combine + positions + clip score")


# ------------------------------------------------------------------------------------------- summary
def summarize() -> None:
    res = list(csv.DictReader(RESULTS.open(encoding="utf-8")))
    loads = list(csv.DictReader(LOADS.open(encoding="utf-8")))
    clips = {r["clip"]: r for r in csv.DictReader(CLIPSET.open(encoding="utf-8"))}
    chosen = {}  # per model: the last run that is not contaminated (else the last run)
    for l in loads:
        if l["contaminated"] != "True" or l["model"] not in chosen or chosen[l["model"]]["contaminated"] == "True":
            chosen[l["model"]] = l
    by: dict[str, dict[str, dict[str, float]]] = {}
    for r in res:
        if r["model"] in chosen and r["run_id"] == chosen[r["model"]]["run_id"]:
            by.setdefault(r["model"], {}).setdefault(r["language"], {})[r["clip"]] = float(r["seconds"])

    comps = {"e52_total_timed_parts": ["e31_raw", "utmos22", "e52_signal_stats", "e52_dsp", "e52_audiobox"],
             "p6_ta_total": ["mms_ta_p6member", "cdac_ta_p6member", "conf_ta_p6member", "p6_ta_ensemble_arithmetic"]}
    for tot, parts in comps.items():
        if all(p in by for p in parts):
            by[tot] = {}
            for lang in LANGS:
                ids = set.intersection(*(set(by[p].get(lang, {})) for p in parts))
                if ids:
                    by[tot][lang] = {c: sum(by[p][lang][c] for p in parts) for c in ids}
            chosen[tot] = {"run_id": "sum of " + "+".join(parts), "load_s": "", "peak_ram_mb": "", "contaminated": "False"}
    out = []
    for model, langs in by.items():
        for key in ["all", *langs]:
            vals = [v for k, d in langs.items() if key in ("all", k) for v in d.values()]
            lens = [float(clips[c]["duration_s"]) for k, d in langs.items() if key in ("all", k) for c in d]
            ch = chosen[model]
            out.append({"model": model, "language": key, "n": len(vals),
                        "median_s": round(float(np.median(vals)), 3), "p10_s": round(float(np.percentile(vals, 10)), 3),
                        "p90_s": round(float(np.percentile(vals, 90)), 3), "clip_len_median_s": round(float(np.median(lens)), 2),
                        "load_s": ch["load_s"], "peak_ram_mb": ch["peak_ram_mb"], "run_id": ch["run_id"],
                        "contaminated": ch["contaminated"]})
    with SUMMARY.open("w", encoding="utf-8", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    for r in out:
        if r["language"] == "all":
            print(r["model"], r["median_s"], r["p10_s"], r["p90_s"], r["load_s"], r["peak_ram_mb"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make_clips")
    mk.add_argument("--data_root", type=Path, required=True)
    mk.add_argument("--out_dir", type=Path, required=True)
    rn = sub.add_parser("run")
    rn.add_argument("model", choices=NAT + SPK + PRON)
    rn.add_argument("--clips", type=Path, required=True)
    rn.add_argument("--run_id", required=True)
    sub.add_parser("summarize")
    a = ap.parse_args()
    if a.cmd == "make_clips":
        make_clips(a.data_root, a.out_dir)
    elif a.cmd == "summarize":
        summarize()
    else:
        rows = read_clips(a.clips)
        {**{m: run_nat for m in NAT if m not in ("e52_audiobox", "utmosv2_5fold")}, "e52_audiobox": lambda m, r, i: run_audiobox(r, i), "utmosv2_5fold": lambda m, r, i: run_utmosv2(r, i), **{m: run_spk for m in SPK}, **{m: run_pron for m in PRON}}[a.model](a.model, rows, a.run_id)


if __name__ == "__main__":
    main()
