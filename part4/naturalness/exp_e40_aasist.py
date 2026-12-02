"""Experiment E40: an anti-spoofing countermeasure (SSL-AASIST) as a measured baseline on our tests.

Question: prior work says countermeasures detect synthetic speech but cannot rank TTS by naturalness. Until
now the report only quoted published AASIST numbers from another paper; this scores the released SSL-AASIST
checkpoints, used exactly as released (no tuning), on the same items as the existing table rows:

  real_<corpus>   AUC that unseen real speech outscores the SpeechArenaBench exam TTS clips of the same
                  language (Kathbath-Hi, LAHAJA, Vaani-Hi, Kathbath-Ta; 50 clips each, one per speaker;
                  exactly the items of naturalness/scoreboard.py)
  arena_<lang>    agreement with the native listener's single overall pick on the exam pairs (pair_acc as in
                  scoreboard.py); vq_<lang> the voice-quality (naturalness) axis
95% bootstrap CIs: auc_ci (exp_e18_ood) for AUCs, Appendix A draws (exp_e19_arena_train.ci) for pairs.

Model and port: naturalness/e40_sslaasist.py. Checkpoints (both from the repo README's Google Drive folder):
  df  Best_LA_model_for_DF.pth  (ASVspoof 2021 DF track; RawBoost algo 3)   <- PRIMARY, fixed before any
      test scoring: the DF condition (compressed audio, many vocoders) is closest to our clips
  la  LA_model.pth              (ASVspoof 2021 LA track; RawBoost algo 5)   <- secondary
Score per window = bona fide logit (the repo's eval output); per clip = mean over the windows of
e40_sslaasist.windows (whole clip, 30 s cap as for every other row); 'first' = window 0 only, i.e. exactly
the repo's eval input (first 64,600 samples, shorter clips tiled). The window mean was declared primary
before scoring, but under the shared heavy-compute lock (~3.6 s per window with the machine paging) only the
first-window pass could be completed for every clip; eval reports each protocol wherever it is complete, and
results/exp_e40_summary.md reports the first-window (repo protocol) rows.

    python -m naturalness.exp_e40_aasist download                    (both checkpoints, SHA-256 checked)
    python -m naturalness.exp_e40_aasist fetch_asv                   (public ASVspoof 2021 LA eval sample)
    python -m naturalness.exp_e40_aasist extract_audio               (light: decode arena + Blizzard clips once)
    python -m naturalness.exp_e40_aasist verify --ckpt df            (port checks; heavy-lock)
    python -m naturalness.exp_e40_aasist chain --ckpt df --budget_min 52   (verify -> gate -> score, one lock)
    python -m naturalness.exp_e40_aasist score --ckpt df [--pass both] [--sets real,arena_hi,arena_ta] [--budget_min 50]
        resumable (data/cache/e40_scores_<ckpt>.npz); pass 'first' scores window 0 of every clip, 'rest' the
        remaining windows, 'both' (default) one after the other; repeat until nothing is left to score
    python -m naturalness.exp_e40_aasist score --ckpt df --sets blizzard      (optional Blizzard 2015 test)
    python -m naturalness.exp_e40_aasist eval
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
WDIR = CACHE / "e40_sslaasist"
SRC = "github.com/TakHemlata/SSL_Anti-spoofing (MIT); checkpoints from the README's Google Drive folder 1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB"
CKPTS = {
    "df": {"file": WDIR / "dl_df" / "Best_LA_model_for_DF.pth", "gdrive": "1JHBClArVdM-Cr1b8In1iakTV_TvC3HvG",
           "sha256": "1cf904f1d84c867c278cd42161df5367939d61cc28bfefd239bc995af59c2804", "bytes": 1271642081},
    "la": {"file": WDIR / "dl_la" / "LA_model.pth", "gdrive": "11vFBNKzYUtWqdK358_JEygawFzmmaZjO",
           "sha256": "bd6f36097259fe54e7004eb983651e5304d807be81156dbd04faccb70d91e10c", "bytes": 1271633441},
}
PRIMARY = "df"
ASV_REPO, ASV_REV = "SpeechAntiSpoofingBenchmarks/ASVspoof2021_LA", "944cca2a475fa9a6f858c8bc1f3a5e848c63ed00"
ASV_STORE = CACHE / "e40_asv21la_sample.npz"
ASV_PER_CLASS = 25


def store_path(ckpt: str) -> Path:
    return CACHE / f"e40_scores_{ckpt}.npz"


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def log_run(name: str, started: float) -> None:
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%d %H:%M"), name, "CPU", 0, round((time.time() - started) / 60, 2), "ok"])


def save_npz(path: Path, d: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **d)
    os.replace(tmp, path)


def sha256_file(p: Path) -> str:
    m = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            m.update(b)
    return m.hexdigest()


# ------------------------------------------------------------------ download (no lock needed)
def stage_download() -> None:
    import urllib.request

    for name, c in CKPTS.items():
        p = c["file"]
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://drive.usercontent.google.com/download?id={c['gdrive']}&export=download&confirm=t"
            print(f"[{name}] downloading {url}", flush=True)
            urllib.request.urlretrieve(url, p)
        got = sha256_file(p)
        print(f"[{name}] {p} {p.stat().st_size} bytes sha256 {got} {'OK' if got == c['sha256'] else 'MISMATCH'}", flush=True)


# ------------------------------------------------------------------ public sanity sample (no lock needed)
def stage_fetch_asv() -> None:
    """ASVspoof 2021 LA eval (ODC-By, labels public), a fixed small sample read by HTTP range requests:
    one hash-chosen shard, row groups in file order until ASV_PER_CLASS bona fide clips are found, then
    ASV_PER_CLASS bona fide + ASV_PER_CLASS spoof chosen by hash of the utterance id."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    shard = sorted(range(24), key=lambda i: h(f"e40_asv|{i}"))[0]
    p = f"datasets/{ASV_REPO}@{ASV_REV}/data/test-{shard:05d}-of-00024.parquet"
    rows = []
    with HfFileSystem().open(p, "rb", block_size=1 << 20) as fh:
        pf = pq.ParquetFile(fh)
        for g in range(pf.metadata.num_row_groups):
            rows += pf.read_row_group(g, columns=["path", "audio", "label", "notes"], use_threads=False).to_pylist()
            if sum(r["label"] == 0 for r in rows) >= ASV_PER_CLASS:
                break
    pick = []
    for lab in (0, 1):  # ClassLabel: 0 = bonafide, 1 = spoof
        rs = sorted([r for r in rows if r["label"] == lab], key=lambda r: h(f"e40_asvclip|{r['path']}"))[:ASV_PER_CLASS]
        pick += rs
    store, meta = {}, []
    for r in pick:
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        assert sr == 16000
        store[f"audio/{r['path']}"] = x.mean(axis=1)
        notes = json.loads(r["notes"])
        meta.append({"path": r["path"], "bonafide": int(r["label"] == 0), "attack": notes.get("attack_id"),
                     "codec": notes.get("codec"), "transmission": notes.get("transmission"), "sec": round(len(x) / sr, 2)})
    store["meta"] = np.array(json.dumps({"source": f"{ASV_REPO}@{ASV_REV} {p}", "rows_read": len(rows), "clips": meta}))
    save_npz(ASV_STORE, store)
    print(f"shard {shard}: read {len(rows)} rows, kept {sum(m['bonafide'] for m in meta)} bona fide + "
          f"{sum(1 - m['bonafide'] for m in meta)} spoof -> {ASV_STORE}", flush=True)


# ------------------------------------------------------------------ test items
def real_items() -> list[dict]:
    """The scoreboard's real clips: pick_real filtered to the clips cached in e18_real.npz (50 per corpus)."""
    from naturalness.exp_e18_ood import STORE, pick_real

    st = np.load(STORE)
    return [r for r in pick_real(10**6) if f"early/{r['clip_id']}" in st.files]


def arena_ids(L: str) -> list[str]:
    from naturalness.exp_e19_arena_train import load_arena

    return load_arena(L, "exam")["ids"]


AUDIO = CACHE / "e40_audio"  # pre-decoded float32 16 kHz waveforms (stage extract_audio), one .npy per clip


def audio_file(set_name: str, cid: str) -> Path:
    return AUDIO / set_name / (cid.replace("/", "__") + ".npy")


def iter_audio(set_name: str, keys: set, use_cache: bool = True):
    """Yield (clip_id, 16 kHz float32 waveform capped at 30 s) for the requested clips, decoded exactly as
    the other rows' extraction did (E18 for real speech, E16 decode for the arena, E33 for Blizzard).
    Arena and Blizzard clips are read from the pre-decoded cache when present (bit-identical arrays);
    this keeps 130 MB parquet row groups out of the scoring process, which was paging the model out."""
    import soundfile as sf

    if use_cache and set_name != "real":
        cached = [c for c in sorted(keys) if audio_file(set_name, c).exists()]
        for c in cached:
            yield c, np.load(audio_file(set_name, c))
        keys = set(keys) - set(cached)
        if not keys:
            return
    if set_name == "blizzard":  # E33's loader: load_audio_16k (mono, resample_poly to 16 kHz, 30 s cap)
        from naturalness.common import load_audio_16k

        for c in blizzard_items():
            if c[0] in keys:
                yield c[0], load_audio_16k(c[1])
        return
    if set_name == "real":
        for r in real_items():
            if r["clip_id"] in keys:
                w, sr = sf.read(r["path"], dtype="float32", always_2d=True)
                assert sr == 16000, r["path"]
                yield r["clip_id"], w.mean(axis=1)[: 30 * 16000]
        return
    import pyarrow.parquet as pq

    from naturalness.exp_e16_speecharena import decode, shard_files

    L = set_name.split("_")[1]
    left = set(keys)
    for f in shard_files(L):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=8, columns=["audio_a", "audio_b"], use_threads=False):
            for col in ("audio_a", "audio_b"):
                for a in b.column(col).to_pylist():
                    if a is not None and a["path"] in left:
                        left.discard(a["path"])
                        yield a["path"], decode(a["bytes"])
            if not left:
                return


def blizzard_items() -> list[tuple]:
    """E33/E34's Blizzard 2015 clips: (key, path, lang, section, system), those cached in e33_blizzard.npz."""
    from naturalness.exp_e33_blizzard import STORE as BZ, clips

    st = np.load(BZ)
    return [c for c in clips() if f"early/{c[0]}" in st.files]


def set_ids(set_name: str) -> list[str]:
    if set_name == "blizzard":
        return [c[0] for c in blizzard_items()]
    return [r["clip_id"] for r in real_items()] if set_name == "real" else arena_ids(set_name.split("_")[1])


def stage_extract_audio(sets=("arena_hi", "arena_ta", "blizzard")) -> None:
    """Light (no model): decode the arena exam and Blizzard clips once into AUDIO/<set>/<clip>.npy."""
    started = time.time()
    for s in sets:
        ids = set_ids(s)
        todo = {c for c in ids if not audio_file(s, c).exists()}
        (AUDIO / s).mkdir(parents=True, exist_ok=True)
        n = 0
        for cid, x in iter_audio(s, todo, use_cache=False):
            np.save(audio_file(s, cid), np.asarray(x, dtype=np.float32))
            n += 1
        print(f"{s}: {len(ids)} clips, {n} decoded now ({time.time() - started:.0f}s)", flush=True)
    log_run("exp_e40_aasist extract_audio (light)", started)


# ------------------------------------------------------------------ verify (heavy)
def eer(pos, neg) -> float:
    s = np.concatenate([pos, neg])
    best = 1.0
    for t in np.unique(s):
        frr, far = np.mean(pos < t), np.mean(neg >= t)
        best = min(best, max(frr, far))
    return float(best)


def stage_verify(ckpt: str, threads: int) -> None:
    import torch

    from naturalness import e40_sslaasist as M
    from naturalness.exp_e18_ood import auc_ci

    started = time.time()
    c = CKPTS[ckpt]
    got = sha256_file(c["file"])
    assert got == c["sha256"], (got, c["sha256"])
    model, rep = M.load(c["file"], threads)
    print(f"[{ckpt}] loaded in {time.time() - started:.0f}s; {rep['n_tensors']} checkpoint tensors: {rep['n_front']} -> HF "
          f"front end, {rep['n_back']} -> back end, {len(rep['unused'])} unused (pretraining heads), unmapped {rep['unmapped']}, "
          f"shape mismatches {rep['shape_mismatch']}, front-end params left unset {rep['missing_front']}", flush=True)
    print(f"  unused: {rep['unused']}", flush=True)
    print(f"  attention implementation: {model.front.config._attn_implementation}; params used {rep['n_params_used']:,}", flush=True)
    st = np.load(ASV_STORE)
    meta = json.loads(str(st["meta"]))["clips"]
    wins = np.stack([M.pad(st[f"audio/{m['path']}"]) for m in meta])  # the repo's eval input
    t0 = time.time()
    a = M.score_windows(model, wins, batch=4)
    per_win = (time.time() - t0) / len(wins)
    b = M.score_windows(model, wins[:8], batch=4)  # same batches again
    c1 = M.score_windows(model, wins[:6], batch=1)
    det = float(np.abs(a[:8] - b).max())
    bat = float(np.abs(a[:6] - c1).max())
    from naturalness import e40_crosscheck as X

    xc = X.run(model, c["file"], np.ascontiguousarray(wins[[0, ASV_PER_CLASS]]))  # one bona fide, one spoof window
    print(f"  cross-check: repo's own back-end code vs ours, max |logit diff| {xc['backend_vs_repo_logit_maxdiff']:.2e}; "
          f"fairseq-style front end vs transformers, max |feature diff| {xc['front_vs_fairseq_ref_maxdiff']:.2e} "
          f"(features up to {xc['front_feature_absmax']:.1f})", flush=True)
    lab = np.array([m["bonafide"] for m in meta])
    s = a[:, 1]
    auc, lo, hi = auc_ci(s[lab == 1], s[lab == 0], f"e40/asv/{ckpt}")
    acc = float(np.mean((a[:, 1] > a[:, 0]) == (lab == 1)))
    e = eer(s[lab == 1], s[lab == 0])
    print(f"  determinism: max |diff| same batch twice {det:.2e}; batch 4 vs batch 1 {bat:.2e}", flush=True)
    print(f"  ASVspoof 2021 LA eval sample ({int(lab.sum())} bona fide / {int((1 - lab).sum())} spoof): AUC {auc:.3f} "
          f"[{lo:.3f},{hi:.3f}], EER {100 * e:.1f}%, argmax accuracy {acc:.3f}; mean bona fide logit "
          f"bona fide {s[lab == 1].mean():+.2f} / spoof {s[lab == 0].mean():+.2f}; {per_win:.2f} s per window", flush=True)
    for m, x in zip(meta, a):
        if (x[1] > x[0]) != bool(m["bonafide"]):
            print(f"    misclassified {m}: logits {x.round(2)}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "exp_e40_verify.csv"
    rows = list(csv.DictReader(open(out, encoding="utf-8"))) if out.exists() else []
    rows = [r for r in rows if r["ckpt"] != ckpt] + [{
        "ckpt": ckpt, "file": c["file"].name, "sha256": c["sha256"], "n_tensors": rep["n_tensors"], "n_front": rep["n_front"],
        "n_back": rep["n_back"], "unused_pretraining_heads": " ".join(k.replace(M.PREFIX, "") for k in rep["unused"]),
        "unmapped": len(rep["unmapped"]), "shape_mismatch": len(rep["shape_mismatch"]), "front_missing": len(rep["missing_front"]),
        "det_maxdiff": f"{det:.2e}", "batch_maxdiff": f"{bat:.2e}",
        "backend_vs_repo_maxdiff": f"{xc['backend_vs_repo_logit_maxdiff']:.2e}",
        "front_vs_fairseq_ref_maxdiff": f"{xc['front_vs_fairseq_ref_maxdiff']:.2e}",
        "front_feature_absmax": round(xc["front_feature_absmax"], 3), "asv_n_bona": int(lab.sum()), "asv_n_spoof": int((1 - lab).sum()),
        "asv_auc": round(auc, 4), "asv_auc_lo": round(lo, 4), "asv_auc_hi": round(hi, 4), "asv_eer": round(e, 4),
        "asv_argmax_acc": round(acc, 4), "sec_per_window": round(per_win, 2)}]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[-1]))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS / f"exp_e40_asv_scores_{ckpt}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["utterance", "bonafide", "attack", "codec", "transmission", "sec", "logit_spoof", "logit_bonafide"])
        for m, x in zip(meta, a):
            w.writerow([m["path"], m["bonafide"], m["attack"], m["codec"], m["transmission"], m["sec"], round(float(x[0]), 4), round(float(x[1]), 4)])
    log_run(f"exp_e40_aasist verify {ckpt}", started)


def gate(ckpt: str) -> None:
    """Fixed before any test scoring: score the test sets only if the port verifies. Structural mapping clean,
    the repo's own back-end code reproduces ours, outputs deterministic, and the public ASVspoof 2021 LA sample
    separates (AUC >= 0.9; the published EERs are 0.82% LA / 2.85% DF). The fairseq-style front-end
    reference is reported, not gated (it is our own re-derivation of fairseq's graph)."""
    r = [r for r in csv.DictReader(open(RESULTS / "exp_e40_verify.csv", encoding="utf-8")) if r["ckpt"] == ckpt][0]
    checks = {"mapping": int(r["unmapped"]) == 0 and int(r["shape_mismatch"]) == 0 and int(r["front_missing"]) == 0,
              "repo_backend": float(r["backend_vs_repo_maxdiff"]) < 1e-4, "deterministic": float(r["det_maxdiff"]) <= 1e-5,
              "asv_sanity": float(r["asv_auc"]) >= 0.9}
    print(f"[{ckpt}] gate: {checks}", flush=True)
    if not all(checks.values()):
        raise SystemExit(f"verification gate failed for {ckpt}: {checks}")


def stage_chain(ckpt: str, budget_min: float, threads: int, batch: int, sets) -> None:
    """verify -> gate -> score (both passes) in one process, i.e. one heavy-lock acquisition."""
    started = time.time()
    stage_verify(ckpt, threads)
    gate(ckpt)
    stage_score(ckpt, "both", budget_min - (time.time() - started) / 60, threads, batch, sets)


# ------------------------------------------------------------------ score (heavy, resumable)
SETS = ("real", "arena_hi", "arena_ta")


def stage_score(ckpt: str, which: str, budget_min: float, threads: int, batch: int, sets=SETS, plan=None) -> None:
    """plan: ordered (pass, set) steps; default = 'first' over all sets, then 'rest' over all sets."""
    import torch

    from naturalness import e40_sslaasist as M

    started = time.time()
    torch.set_num_interop_threads(1)
    sp = store_path(ckpt)
    store = dict(np.load(sp)) if sp.exists() else {}
    model, rep = M.load(CKPTS[ckpt]["file"], threads)
    assert not rep["unmapped"] and not rep["shape_mismatch"]
    print(f"[{ckpt}] pass={which}, model loaded ({time.time() - started:.0f}s), cache has {sum(k.startswith('win/') for k in store)} windows", flush=True)
    queue, done, last_save, stop = [], 0, time.time(), False

    def flush():
        nonlocal queue, done
        if queue:
            out = M.score_windows(model, np.stack([q[1] for q in queue]), batch=batch)
            for (k, _), o in zip(queue, out):
                store[k] = o
            done += len(queue)
            queue = []

    if plan is None:  # first: window 0 of every clip; rest: the other windows
        plan = [(p, s) for p in (("first", "rest") if which == "both" else (which,)) for s in sets]
    for p, set_name in plan:
        ids = set_ids(set_name)
        need = set()
        for cid in ids:
            n = store.get(f"nwin/{set_name}/{cid}")
            if p == "first" and f"win/{set_name}/{cid}/0" not in store:
                need.add(cid)
            if p == "rest" and (n is None or any(f"win/{set_name}/{cid}/{j}" not in store for j in range(1, int(n[0])))):
                need.add(cid)
        print(f"  pass {p}, {set_name}: {len(ids)} clips, {len(need)} with windows to score", flush=True)
        if not need:
            continue
        for cid, x in iter_audio(set_name, need):
            wins = M.windows(x)
            store[f"nwin/{set_name}/{cid}"] = np.array([len(wins), len(x)])
            for j in ([0] if p == "first" else range(1, len(wins))):
                if f"win/{set_name}/{cid}/{j}" not in store:
                    queue.append((f"win/{set_name}/{cid}/{j}", wins[j]))
                if len(queue) >= batch:
                    flush()
            if time.time() - last_save > 120:
                save_npz(sp, store)
                last_save = time.time()
                el = time.time() - started
                print(f"    {done} windows in {el / 60:.1f} min ({el / max(done, 1):.2f} s/window incl. load)", flush=True)
            if time.time() - started > budget_min * 60:
                stop = True
                break
        flush()
        save_npz(sp, store)
        if stop:
            print(f"  time budget reached during pass {p}, {set_name}", flush=True)
            break
    save_npz(sp, store)
    print(f"done: {done} windows in {(time.time() - started) / 60:.1f} min", flush=True)
    log_run(f"exp_e40_aasist score {ckpt} {which} ({done} windows)", started)


# ------------------------------------------------------------------ eval (light)
def clip_scores(st, set_name: str, ids: list[str], protocol: str):
    """-> bona fide logit per clip (np.nan if not complete) and argmax-bona-fide flag."""
    s, flag = [], []
    for cid in ids:
        n = st.get(f"nwin/{set_name}/{cid}")
        if protocol == "first":
            ks = [f"win/{set_name}/{cid}/0"]
        else:
            ks = [f"win/{set_name}/{cid}/{j}" for j in range(int(n[0]))] if n is not None else ["missing"]
        if all(k in st for k in ks):
            L = np.stack([st[k] for k in ks])
            s.append(float(L[:, 1].mean()))
            flag.append(float(L[:, 1].mean() > L[:, 0].mean()))
        else:
            s.append(np.nan)
            flag.append(np.nan)
    return np.array(s), np.array(flag)


def blizzard_metrics(st, ckpt: str, protocol: str):
    """E34's Blizzard test (exp_e34_deconfound.blizzard): per test (hi/ta x RD/SUS/ML), Spearman of TTS-system
    mean score vs system MOS (natural speech 'A' excluded) and AUC natural > TTS clips; means over the 6 tests.
    95% CIs: Appendix A bootstrap, resampling TTS systems (Spearman) or clips (AUC) within every test."""
    from naturalness.common import bootstrap_draws, spearman
    from naturalness.exp_e33_blizzard import TASKS, auc, mos_table

    items = blizzard_items()
    s_all, _ = clip_scores(st, "blizzard", [c[0] for c in items], protocol)
    if np.isnan(s_all).any():
        return None
    per, reps_sr, reps_nat = [], [], []
    for (L, sec) in TASKS:
        mos = mos_table(L, sec)
        idx = [i for i, c in enumerate(items) if c[2] == L and c[3] == sec and mos and c[4] in mos]
        s, sysa = s_all[idx], np.array([items[i][4] for i in idx])
        tts = [x for x in sorted(set(sysa)) if x != "A"]
        sm, mm = np.array([s[sysa == x].mean() for x in tts]), np.array([np.mean(mos[x]) for x in tts])
        nat, syn = s[sysa == "A"], s[sysa != "A"]
        per.append({"test": f"{L}/{sec}", "sr": spearman(sm, mm), "nat": auc(nat, syn), "n_sys": len(tts), "n": len(idx)})
        d = bootstrap_draws(0, f"e40/bz/{L}/{sec}/{ckpt}/{protocol}/sys", len(tts))
        reps_sr.append([spearman(sm[r], mm[r]) for r in d])
        dn = bootstrap_draws(0, f"e40/bz/{L}/{sec}/{ckpt}/{protocol}/nat", len(nat))
        ds = bootstrap_draws(0, f"e40/bz/{L}/{sec}/{ckpt}/{protocol}/syn", len(syn))
        reps_nat.append([auc(nat[a], syn[b]) for a, b in zip(dn, ds)])
    sr_ci = np.percentile(np.mean(reps_sr, axis=0), [2.5, 97.5])
    nat_ci = np.percentile(np.mean(reps_nat, axis=0), [2.5, 97.5])
    return per, (float(np.mean([p["sr"] for p in per])), *map(float, sr_ci)), (float(np.mean([p["nat"] for p in per])), *map(float, nat_ci))


def blizzard_refs() -> dict:
    """UTMOS22 and e31_raw on the same Blizzard test (exp_e33_blizzard.csv / exp_e34_test.csv)."""
    out = {}
    try:
        r33 = [r for r in csv.DictReader(open(RESULTS / "exp_e33_blizzard.csv", encoding="utf-8")) if r["model"] == "UTMOS"]
        out["utmos"] = (round(np.mean([float(r["sys_srcc_tts"]) for r in r33]), 4), round(np.mean([float(r["nat_auc"]) for r in r33]), 4))
        r34 = [r for r in csv.DictReader(open(RESULTS / "exp_e34_test.csv", encoding="utf-8")) if r["model"] == "e31_raw (default)"][0]
        out["e31"] = (round(float(r34["bz_tts_srcc"]), 4), round(float(r34["bz_nat_auc"]), 4))
    except (OSError, IndexError, KeyError):
        pass
    return out


def subset_rows(st, ckpt: str, real: list, exam: dict) -> list[dict]:
    """Sensitivity of the protocol choice when the window pass is incomplete: both protocols on exactly the same
    clips, namely those with every window scored (all real clips; the TTS clips done so far). Descriptive check;
    the TTS subset is whatever the resumable pass reached (cache order), not a designed sample."""
    from naturalness.exp_e18_ood import CORPORA, LANG, auc_ci
    from naturalness.exp_e19_arena_train import ci, pair_acc, single_winner

    def complete(s, cid):
        n = st.get(f"nwin/{s}/{cid}")
        return n is not None and all(f"win/{s}/{cid}/{j}" in st for j in range(int(n[0])))

    rows = []
    rid = [r["clip_id"] for r in real]
    for L in ("hi", "ta"):
        A = exam[L]
        keep = np.array([complete(f"arena_{L}", c) for c in A["ids"]])
        if keep.sum() < 20:
            continue
        sc = {p: clip_scores(st, f"arena_{L}", A["ids"], p)[0] for p in ("first", "mean")}
        rs = {p: clip_scores(st, "real", rid, p)[0] for p in ("first", "mean")}
        for corpus, language in CORPORA:
            if LANG[language] != L:
                continue
            idx = [i for i, r in enumerate(real) if r["corpus"] == corpus and r["lang"] == L]
            for p in ("first", "mean"):
                a, lo, hi = auc_ci(rs[p][idx], sc[p][keep], f"e40/subset/{corpus}/{L}/{ckpt}/{p}")
                rows.append({"model": f"SSL-AASIST {ckpt.upper()} ({p}; complete-window subset)", "ckpt": ckpt, "protocol": f"{p}_subset",
                             "test": f"real_{corpus}_{L}", "n": f"{len(idx)} real / {int(keep.sum())} of {len(keep)} TTS",
                             "value": round(a, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "utmos22": "", "e31_raw": "",
                             "real_flagged_bonafide": "", "tts_flagged_bonafide": ""})
        ok = set(np.array(A["ids"])[keep])
        sub = [q for q in A["pairs"] if q["id_a"] in ok and q["id_b"] in ok]
        for p in ("first", "mean"):
            v = pair_acc(np.nan_to_num(sc[p]), A, sub, "overall")
            lo, hi = ci(v, f"e40/subset/{L}/{ckpt}/{p}")
            rows.append({"model": f"SSL-AASIST {ckpt.upper()} ({p}; complete-window subset)", "ckpt": ckpt, "protocol": f"{p}_subset",
                         "test": f"arena_{L}", "n": f"{len(v)} pairs (both clips complete)", "value": round(float(v.mean()), 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "utmos22": "", "e31_raw": "",
                         "real_flagged_bonafide": "", "tts_flagged_bonafide": ""})
    return rows


def stage_eval() -> None:
    from naturalness.exp_e18_ood import CORPORA, LANG, auc_ci
    from naturalness.exp_e19_arena_train import ci, load_arena, pair_acc

    started = time.time()
    ref = {r["model"]: r for r in csv.DictReader(open(RESULTS / "naturalness_scoreboard.csv", encoding="utf-8"))}
    ut, ours = ref["utmos"], ref["e31_raw (default)"]
    real = real_items()
    exam = {L: load_arena(L, "exam") for L in ("hi", "ta")}
    rows, sysrows = [], []
    for ckpt in CKPTS:
        if not store_path(ckpt).exists():
            continue
        z = np.load(store_path(ckpt))
        st = {k: z[k] for k in z.files}
        for protocol in ("mean", "first"):
            tts, tflag = {}, {}
            for L in ("hi", "ta"):
                tts[L], tflag[L] = clip_scores(st, f"arena_{L}", exam[L]["ids"], protocol)
            rs_all, rflag_all = clip_scores(st, "real", [r["clip_id"] for r in real], protocol)
            label = f"SSL-AASIST {ckpt.upper()} ({'mean over windows' if protocol == 'mean' else 'first 64600 samples'})"
            base = {"model": label, "ckpt": ckpt, "protocol": protocol}
            reals = []
            for corpus, language in CORPORA:
                L = LANG[language]
                idx = [i for i, r in enumerate(real) if r["corpus"] == corpus and r["lang"] == L]
                pos, neg = rs_all[idx], tts[L]
                if np.isnan(pos).any() or np.isnan(neg).any():
                    print(f"[{label}] {corpus} {L}: incomplete ({np.isnan(pos).sum()} real / {np.isnan(neg).sum()} TTS missing)", flush=True)
                    continue
                a, lo, hi = auc_ci(pos, neg, f"e40/{corpus}/{L}/{ckpt}/{protocol}")
                col = f"real_{corpus}_{L}"
                reals.append(a)
                rows.append({**base, "test": col, "n": f"{len(pos)} real / {len(neg)} TTS", "value": round(a, 4),
                             "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "utmos22": ut[col], "e31_raw": ours[col],
                             "real_flagged_bonafide": round(float(np.mean(rflag_all[idx])), 3),
                             "tts_flagged_bonafide": round(float(np.mean(tflag[L])), 3)})
            for L in ("hi", "ta"):
                A = exam[L]
                if np.isnan(tts[L]).any():
                    continue
                for axis, col in (("overall", f"arena_{L}"), ("vq", f"vq_{L}")):
                    v = pair_acc(tts[L], A, A["pairs"], axis)
                    lo, hi = ci(v, f"e40/{L}/{axis}/{ckpt}/{protocol}")
                    rows.append({**base, "test": col, "n": f"{len(v)} pairs", "value": round(float(v.mean()), 4),
                                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "utmos22": ut[col], "e31_raw": ours[col],
                                 "real_flagged_bonafide": "", "tts_flagged_bonafide": round(float(np.mean(tflag[L])), 3)})
                sm, wr = [], []
                for s_ in sorted(set(A["sys"])):
                    k = A["sys"] == s_
                    wins = [p for p in A["pairs"] if p["preference"] in (p["model_a"], p["model_b"]) and s_ in (p["model_a"], p["model_b"])]
                    sysrows.append({"model": label, "lang": L, "system": s_, "n_clips": int(k.sum()),
                                    "mean_bonafide_logit": round(float(tts[L][k].mean()), 3),
                                    "flagged_bonafide": round(float(tflag[L][k].mean()), 3),
                                    "listener_win_rate": round(float(np.mean([p["preference"] == s_ for p in wins])), 3) if wins else ""})
                    if len(wins) >= 5:  # systems with at least 5 single-winner pairs (drops Ta 'Speech 2.8 HD', 1 clip)
                        sm.append(float(tts[L][k].mean()))
                        wr.append(float(np.mean([p["preference"] == s_ for p in wins])))
                from naturalness.common import spearman

                rows.append({**base, "test": f"arena_{L}_system_srcc", "n": f"{len(sm)} systems (descriptive, no CI)",
                             "value": round(spearman(sm, wr), 4), "ci_lo": "", "ci_hi": "", "utmos22": "", "e31_raw": "",
                             "real_flagged_bonafide": "", "tts_flagged_bonafide": ""})
            bz = blizzard_metrics(st, ckpt, protocol)
            if bz is not None:
                per, (sr, sr_lo, sr_hi), (nat, nat_lo, nat_hi) = bz
                bref = blizzard_refs()
                for test, v, lo, hi, k in (("blizzard_tts_sys_srcc", sr, sr_lo, sr_hi, 0), ("blizzard_nat_auc", nat, nat_lo, nat_hi, 1)):
                    ns = [p["n_sys"] for p in per]
                    rows.append({**base, "test": test, "n": f"{len(per)} tests, {sum(p['n'] for p in per)} clips, {min(ns)}-{max(ns)} TTS systems per test",
                                 "value": round(v, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                                 "utmos22": bref.get("utmos", ("", ""))[k], "e31_raw": bref.get("e31", ("", ""))[k],
                                 "real_flagged_bonafide": "", "tts_flagged_bonafide": ""})
                for p in per:
                    print(f"  [{label}] blizzard {p['test']}: TTS-system Spearman {p['sr']:+.3f} ({p['n_sys']} systems), natural>TTS AUC {p['nat']:.3f}", flush=True)
            have = {r["test"]: r["value"] for r in rows if r["model"] == label}
            if len(reals) == 4 and "arena_hi" in have and "arena_ta" in have:
                g = float(np.mean([have["arena_hi"], have["arena_ta"], np.mean(reals)]))
                rows.append({**base, "test": "GEN", "n": "", "value": round(g, 4), "ci_lo": "", "ci_hi": "", "utmos22": ut["GEN"],
                             "e31_raw": ours["GEN"], "real_flagged_bonafide": round(float(np.nanmean(rflag_all)), 3), "tts_flagged_bonafide": ""})
        if not any(r["ckpt"] == ckpt and r["protocol"] == "mean" and r["test"] == "GEN" for r in rows):
            rows += subset_rows(st, ckpt, real, exam)  # window pass incomplete: matched-clip protocol comparison
    for r in rows:
        print(f"  {r['model']:48s} {r['test']:20s} {r['value']:.3f} [{r['ci_lo']}, {r['ci_hi']}]  n={r['n']}  "
              f"(UTMOS22 {r['utmos22']}, e31_raw {r['e31_raw']})", flush=True)
    RESULTS.mkdir(exist_ok=True)
    if rows:
        with open(RESULTS / "exp_e40_aasist.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if sysrows:
        with open(RESULTS / "exp_e40_arena_systems.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sysrows[0]))
            w.writeheader()
            w.writerows(sysrows)
    log_run("exp_e40_aasist eval", started)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["download", "fetch_asv", "extract_audio", "verify", "score", "chain", "eval"])
    ap.add_argument("--ckpt", choices=list(CKPTS), default=PRIMARY)
    ap.add_argument("--pass", dest="which", choices=["first", "rest", "both"], default="both")
    ap.add_argument("--budget_min", type=float, default=50.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--sets", default=",".join(SETS), help="comma list of real, arena_hi, arena_ta, blizzard")
    ap.add_argument("--plan", default=None, help="ordered pass:set steps, e.g. rest:real,rest:arena_hi,first:blizzard")
    a = ap.parse_args()
    plan = [tuple(s.split(":")) for s in a.plan.split(",")] if a.plan else None
    if a.stage == "download":
        stage_download()
    elif a.stage == "fetch_asv":
        stage_fetch_asv()
    elif a.stage == "extract_audio":
        stage_extract_audio()
    elif a.stage == "verify":
        stage_verify(a.ckpt, a.threads)
    elif a.stage == "score":
        stage_score(a.ckpt, a.which, a.budget_min, a.threads, a.batch, tuple(a.sets.split(",")), plan)
    elif a.stage == "chain":
        stage_chain(a.ckpt, a.budget_min, a.threads, a.batch, tuple(a.sets.split(",")))
    else:
        stage_eval()
