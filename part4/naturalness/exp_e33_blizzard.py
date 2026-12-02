"""Experiment E33: naturalness on a never-seen, listener-rated corpus (Blizzard Challenge 2015, Indian tasks).

Data: the public "wavs and scores" release of the 2015 Blizzard Challenge (academic / non-commercial
research use, no redistribution; kept under data/blizzard/, gitignored). Hindi and Tamil tasks:
  IH1 "RD"  read news-style sentences, 10 systems (A = natural speech of the voice talent)
  IH1 "SUS" semantically unpredictable sentences, same systems
  IH2 "ML"  sentences mixing Hindi/Tamil with English words
Each paid native listener rated one clip per system for naturalness (1-5). The release gives ratings
per listener x system, not per sentence, so the test is at SYSTEM level, plus natural vs TTS per clip.

Nothing here was used for training or for choosing any setting; the systems (2015 unit-selection /
HMM / early DNN voices) are of a kind no model of ours has seen.

Metrics per test:
  sys_srcc_all   Spearman of system mean score vs system mean MOS, all systems incl. natural
  sys_srcc_tts   same, TTS systems only
  sys_pair_tts   share of TTS system pairs ordered as listeners did
  nat_auc        AUC that a natural-speech clip outscores a TTS clip

    python -m naturalness.exp_e33_blizzard extract     (MMS early features + UTMOS, cached, <= 55 min)
    python -m naturalness.exp_e33_blizzard eval
"""

from __future__ import annotations

import csv
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path("data/blizzard/ex/Blizzard_2015_02December")
CACHE, RESULTS, LOGS, MODELS = Path("data/cache"), Path("results"), Path("logs"), Path("models")
STORE = CACHE / "e33_blizzard.npz"
TASKS = {("hi", "RD"): ("IH1.2", "Hindi"), ("hi", "SUS"): ("IH1.2", "Hindi"), ("hi", "ML"): ("IH2.2", "Hindi"),
         ("ta", "RD"): ("IH1.5", "Tamil"), ("ta", "SUS"): ("IH1.5", "Tamil"), ("ta", "ML"): ("IH2.5", "Tamil")}
LANGNAME = {"hi": "hindi", "ta": "tamil"}
PER_SYSTEM = 20  # clips per system x test (hash-fixed; same file stems across systems), keeps extraction < 1 h


def mos_table(L, sec):
    """System letter -> list of listener ratings, or None if the test file is missing."""
    task = "IH2" if sec == "ML" else "IH1"
    p = ROOT / "test_results" / LANGNAME[L] / "paid" / task / sec / "mos" / "mos.csv_anonymized"
    if not p.exists():
        return None
    rows = list(csv.reader(open(p, encoding="utf-8", errors="replace"), delimiter="|"))
    head = [h.strip() for h in rows[0]]
    out = {}
    for j, h in enumerate(head):
        if "_" in h and h.split("_")[0].isdigit():
            vals = [r[j].strip() for r in rows[1:] if j < len(r)]
            out[h.split("_")[1]] = [float(v) for v in vals if v not in ("", "NULL")]
    return out


def clips(per_system: int = PER_SYSTEM):
    """[(key, path, lang, section, system)]: Hindi/Tamil RD/SUS/ML wavs of the 2015 tasks only (some
    systems also ship their 2013/2014 entries), a hash-fixed sample of `per_system` clips per system x test."""
    import hashlib

    out = []
    for sysdir in sorted((ROOT / "systems").iterdir()):
        if not sysdir.is_dir():
            continue
        for (L, sec), (task, lname) in TASKS.items():
            for d in sysdir.rglob(f"2015-{task}*{lname}"):
                w = d / sec / "wav"
                if w.is_dir():
                    fs = sorted(w.glob("*.wav"), key=lambda f: hashlib.sha256(f"e33|{L}|{sec}|{f.stem}".encode()).hexdigest())
                    for f in fs[:per_system]:
                        out.append((f"{L}/{sec}/{sysdir.name}/{f.stem}", str(f), L, sec, sysdir.name))
    return out


def stage_extract(budget_min: float = 55.0) -> None:
    import torch

    from naturalness.common import load_audio_16k
    from naturalness.extract_early import EarlyMms
    from naturalness.models import UtmosScorer

    from naturalness.keepawake import keep_awake

    keep_awake()
    started = time.time()
    torch.set_num_threads(8)
    store = dict(np.load(STORE)) if STORE.exists() else {}
    items = clips()
    todo = [c for c in items if f"early/{c[0]}" not in store]
    print(f"{len(items)} clips, {len(todo)} to extract", flush=True)
    ex, ut = EarlyMms(), UtmosScorer()
    for i, (key, path, *_rest) in enumerate(todo, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1}", flush=True)
            break
        try:
            w = load_audio_16k(path)
        except Exception as e:  # unreadable file: skip, reported
            print(f"  skip {key}: {e}", flush=True)
            continue
        store[f"early/{key}"] = ex(w)
        store[f"utmos/{key}"] = np.array(ut.score(w))
        if i % 50 == 0 or i == len(todo):
            np.savez(STORE, **store)
            print(f"  {i}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    np.savez(STORE, **store)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def stage_eval() -> None:
    from scipy.stats import spearmanr

    from naturalness.train_e10b_anc0 import score_arrays

    started = time.time()
    st = np.load(STORE)
    models = {}
    for name in ("e31_raw", "e10b_anc0"):
        save = dict(np.load(MODELS / f"naturalness_{name}.npz"))
        zs = json.loads((MODELS / f"naturalness_{name}_meta.json").read_text(encoding="utf-8"))["z"]
        models[name + (" (default)" if name == "e31_raw" else "")] = (lambda s, z: lambda E, L, U: score_arrays(s, z, E, L))(save, zs)
    models["UTMOS"] = lambda E, L, U: U
    items = [c for c in clips() if f"early/{c[0]}" in st.files]
    rows, sysrows = [], []
    rng = np.random.default_rng(0)
    for (L, sec) in TASKS:
        mos = mos_table(L, sec)
        its = [c for c in items if c[2] == L and c[3] == sec]
        if not mos or not its:
            print(f"[{L} {sec}] skipped (mos file {'found' if mos else 'missing'}, {len(its)} clips)", flush=True)
            continue
        systems = sorted({c[4] for c in its} & set(mos))
        its = [c for c in its if c[4] in systems]
        E = np.stack([st[f"early/{c[0]}"] for c in its]).astype(np.float64)
        U = np.array([float(st[f"utmos/{c[0]}"]) for c in its])
        sysarr = np.array([c[4] for c in its])
        m = np.array([np.mean(mos[s]) for s in systems])
        tts = [i for i, s in enumerate(systems) if s != "A"]
        print(f"[{L} {sec}] {len(its)} clips, systems {systems}, MOS {dict(zip(systems, np.round(m, 2)))}", flush=True)
        for name, f in models.items():
            sc = f(E, L, U)
            sm = np.array([sc[sysarr == s].mean() for s in systems])
            pairs = [(a, b) for a, b in combinations(tts, 2)]
            pair_ok = np.mean([(sm[a] > sm[b]) == (m[a] > m[b]) for a, b in pairs])
            nat = sc[sysarr == "A"]
            syn = sc[sysarr != "A"]
            # bootstrap over TTS systems for the TTS-only Spearman
            boots = []
            for _ in range(2000):
                k = rng.choice(tts, len(tts))
                if len(set(k)) > 2:
                    boots.append(spearmanr(sm[k], m[k]).statistic)
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            row = {"lang": L, "test": sec, "model": name, "n_clips": len(its), "n_systems": len(systems),
                   "sys_srcc_all": spearmanr(sm, m).statistic, "sys_srcc_tts": spearmanr(sm[tts], m[tts]).statistic,
                   "tts_ci": f"[{lo:.2f}, {hi:.2f}]", "sys_pair_tts": pair_ok,
                   "nat_auc": auc(nat, syn) if len(nat) else float("nan")}
            rows.append(row)
            for s, a, b in zip(systems, sm, m):
                sysrows.append({"lang": L, "test": sec, "model": name, "system": s, "mean_score": round(float(a), 3), "mos": round(float(b), 3)})
            print("   " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k not in ("lang", "test")), flush=True)
    RESULTS.mkdir(exist_ok=True)
    for path, rr in ((RESULTS / "exp_e33_blizzard.csv", rows), (RESULTS / "exp_e33_blizzard_systems.csv", sysrows)):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rr])
    # summary: mean over the tests per model
    for name in models:
        r = [x for x in rows if x["model"] == name]
        print(f"MEAN {name:22s} sys_srcc_all {np.mean([x['sys_srcc_all'] for x in r]):.3f}  sys_srcc_tts {np.mean([x['sys_srcc_tts'] for x in r]):.3f}"
              f"  sys_pair_tts {np.mean([x['sys_pair_tts'] for x in r]):.3f}  nat_auc {np.nanmean([x['nat_auc'] for x in r]):.3f}", flush=True)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e33_blizzard", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])


if __name__ == "__main__":
    {"extract": stage_extract}.get(sys.argv[1] if len(sys.argv) > 1 else "", stage_eval)()
