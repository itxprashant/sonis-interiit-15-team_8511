"""Experiment E19: teach the naturalness model modern TTS systems with SpeechArenaBench preferences,
and measure it only on systems it was not trained on.

Why: on SpeechArenaBench (modern systems, native listeners) every model trained on MANGO's older
systems is near chance for Hindi (E18: E17 0.507, UTMOS 0.587). The goal of Part 4 is to score
unseen systems, so the arena should be both a training signal and the yardstick -- with whole systems
held out. Prior work: PrefNet (Valentini-Botinhao et al., Interspeech 2022) trains a predictor on
pairwise preferences and generalises to unseen synthesisers.

Data (ai4bharat/SpeechArenaBench, revision fdd26e85, MIT, gated):
  final exam   the 2 shards per language already used by E16/E18 -- never used for training or for
               choosing any setting
  training     3 further shards per language (next in the same hash order), pairs with a single
               overall winner, both clips extracted (MMS early layers, prosody, SNR/bandwidth)

Model: E10b ridge heads with MANGO Hindi ANC dropped (+ E17's Hindi real-speech-distance head; E17's
Tamil prosody head is NOT used -- E18 showed it flips real>TTS on unseen Kathbath Tamil), plus arena pairs as extra ranking constraints in the ridge fit: (x_winner - x_loser) @ w -> GAP,
with relative weight SCALE^2. Grid over (GAP, SCALE) chosen by leave-one-arena-system-out on the
TRAINING shards only. Every reported arena number is for a system whose pairs were not in training.

    python -m naturalness.exp_e19_arena_train extract [--pairs_per_lang 400] [--budget_min 55] [--threads 3]
    python -m naturalness.exp_e19_arena_train eval
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CACHE, RESULTS, LOGS = Path("data/cache"), Path("results"), Path("logs")
ROOT = Path("data/speecharena")
REPO, REV = "ai4bharat/SpeechArenaBench", "fdd26e85ff051036e3eb49d7053d2b8f15c14ec0"
N_SHARDS = {"hi": 70, "ta": 68}
EXAM_SHARDS, TRAIN_SHARDS = 2, 3
TRAIN_CROP_S = 10.0  # training clips: first 10 s only (features are time-pooled; arena clips run to 30 s)
GRID = [(5.0, 1.0), (2.0, 1.0), (10.0, 1.0), (5.0, 0.5), (5.0, 2.0)]  # (GAP in MUSHRA points, SCALE)


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def shard_ids(lang: str) -> tuple[list[int], list[int]]:
    """Same hash order as E16: the first EXAM_SHARDS are the final exam, the next TRAIN_SHARDS train."""
    order = sorted(range(N_SHARDS[lang]), key=lambda i: h(f"e16_shard|{lang}|{i}"))
    return order[:EXAM_SHARDS], order[EXAM_SHARDS:EXAM_SHARDS + TRAIN_SHARDS]


def single_winner(p) -> bool:
    return p["preference"] in (p["model_a"], p["model_b"])


# ------------------------------------------------------------------ extract
def stage_extract(pairs_per_lang: int, budget_min: float, threads: int) -> None:
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download

    from naturalness.exp_e1_signal_stats import compute_signal_stats
    from naturalness.exp_e8_extract_spec_bw import bandwidth_features
    from naturalness.exp_e16_speecharena import decode
    from naturalness.extract_early import EarlyMms

    started = time.time()
    torch.set_num_threads(threads)
    work = []  # (lang, pair, audio_a, audio_b)
    for lang in ("hi", "ta"):
        pairs, audio = [], {}
        for s in shard_ids(lang)[1]:
            fn = f"{lang}/val-{s:05d}-of-{N_SHARDS[lang]:05d}.parquet"
            p = Path(hf_hub_download(REPO, fn, repo_type="dataset", revision=REV))
            for r in pq.read_table(p).to_pylist():
                if r["audio_a"] is None or r["audio_b"] is None:
                    continue
                fg = r["fine_grained_eval"] or {}
                ra, rb = fg.get("detailed_ratings_a") or {}, fg.get("detailed_ratings_b") or {}
                pr = {"id_a": r["audio_a"]["path"], "id_b": r["audio_b"]["path"], "model_a": r["model_a"],
                      "model_b": r["model_b"], "preference": r["preference_model"], "vq_a": ra.get("voice_quality"),
                      "vq_b": rb.get("voice_quality"), "sentence": r["sentence"], "user": r["user_id"], "shard": s}
                if single_winner(pr):
                    pairs.append(pr)
                    audio[pr["id_a"]], audio[pr["id_b"]] = r["audio_a"]["bytes"], r["audio_b"]["bytes"]
        pairs.sort(key=lambda p: h(f"e19|{p['id_a']}|{p['id_b']}"))
        pairs = pairs[:pairs_per_lang]
        (ROOT / f"e19_train_pairs_{lang}.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
        work += [(lang, p, audio[p["id_a"]], audio[p["id_b"]]) for p in pairs]
        print(f"[{lang}] {len(pairs)} single-winner training pairs from shards {shard_ids(lang)[1]}", flush=True)
    work.sort(key=lambda w: h(f"e19ord|{w[1]['id_a']}"))  # interleave languages
    stores = {L: (dict(np.load(CACHE / f"e19_{L}.npz")) if (CACHE / f"e19_{L}.npz").exists() else {}) for L in ("hi", "ta")}
    todo = [w for w in work if not all(f"early/{w[1][k]}" in stores[w[0]] for k in ("id_a", "id_b"))]
    print(f"{len(work)} pairs, {len(todo)} with clips still to extract", flush=True)
    ex = EarlyMms()
    for i, (lang, p, ba, bb) in enumerate(todo, 1):
        if time.time() - started > budget_min * 60:
            print(f"time budget reached after {i - 1} pairs", flush=True)
            break
        for k, b in (("id_a", ba), ("id_b", bb)):
            cid = p[k]
            if f"early/{cid}" in stores[lang]:
                continue
            w = decode(b)[: int(TRAIN_CROP_S * 16000)]
            stores[lang][f"early/{cid}"] = ex(w)  # no Praat prosody: the E19 model does not use it
            stores[lang][f"sig/{cid}"] = np.array([compute_signal_stats(w)[0], float(bandwidth_features(w)[0])])
        if i % 20 == 0 or i == len(todo):
            for L, st in stores.items():
                if st:
                    np.savez(CACHE / f"e19_{L}.npz", **st)
            print(f"  {i}/{len(todo)} pairs ({time.time() - started:.0f}s)", flush=True)
    for L, st in stores.items():
        if st:
            np.savez(CACHE / f"e19_{L}.npz", **st)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ eval
def load_arena(lang: str, which: str):
    """which='train' (E19 shards) or 'exam' (E16 shards). Returns pairs with both clips cached + arrays."""
    if which == "train":
        pairs = json.loads((ROOT / f"e19_train_pairs_{lang}.json").read_text(encoding="utf-8"))
        st = np.load(CACHE / f"e19_{lang}.npz")
    else:
        pairs = json.loads((ROOT / f"pairs_{lang}.json").read_text(encoding="utf-8"))
        st = np.load(CACHE / f"e16_{lang}.npz")
    pairs = [p for p in pairs if f"early/{p['id_a']}" in st.files and f"early/{p['id_b']}" in st.files]
    ids = sorted({p[k] for p in pairs for k in ("id_a", "id_b")})
    pos = {c: i for i, c in enumerate(ids)}
    early = np.stack([st[f"early/{c}"] for c in ids]).astype(np.float64)
    pros = np.stack([st[f"pros/{c}"] if f"pros/{c}" in st.files else np.full(15, np.nan) for c in ids])
    ut = np.array([float(st[f"utmos/{c}"]) for c in ids]) if which == "exam" else None
    sig = np.stack([st[f"sig/{c}"] for c in ids])
    sysname = {}
    for p in pairs:
        sysname[p["id_a"]], sysname[p["id_b"]] = p["model_a"], p["model_b"]
    return {"pairs": pairs, "ids": ids, "pos": pos, "early": early, "pros": pros, "ut": ut, "sig": sig,
            "sys": np.array([sysname[c] for c in ids])}


def pair_acc(score, A, pairs, axis="overall"):
    if axis == "overall":
        use = [p for p in pairs if single_winner(p)]
        ok = [(score[A["pos"][p["id_a"]]] > score[A["pos"][p["id_b"]]]) == (p["preference"] == p["model_a"]) for p in use]
    else:
        use = [p for p in pairs if p["vq_a"] is not None and p["vq_b"] is not None and p["vq_a"] != p["vq_b"]]
        ok = [(score[A["pos"][p["id_a"]]] > score[A["pos"][p["id_b"]]]) == (p["vq_a"] > p["vq_b"]) for p in use]
    return np.array(ok, float)


def ci(v, tag):
    from naturalness.common import bootstrap_draws, ci_from_replicates

    if len(v) == 0:
        return float("nan"), float("nan")
    d = bootstrap_draws(0, tag, len(v))
    return ci_from_replicates([v[i].mean() for i in d])


class Model:
    """E17 with optional arena ranking constraints. fit(train_pairs) -> score(early, pros, lang)."""

    def __init__(self, S):
        self.S = S  # naturalness.exp_e18_ood.Scorers (E17 pieces fit on all MANGO data)

    def fit(self, arena_by_lang: dict, gap: float, scale: float):
        S, e10, e15 = self.S, self.S.e10, self.S.e15
        d = S.d
        base = {**e10.VARIANTS["V3 pairs + rows"], "drop_hi_anc": True}

        def extra(B):
            blocks = []
            for L, (A, pairs) in arena_by_lang.items():
                if not pairs:
                    continue
                X = e10.feats(A["early"], B)
                diffs = []
                for p in pairs:
                    w, l = (p["id_a"], p["id_b"]) if p["preference"] == p["model_a"] else (p["id_b"], p["id_a"])
                    diffs.append(X[A["pos"][w]] - X[A["pos"][l]])
                blocks.append((scale * np.stack(diffs), scale * gap, L))
            return blocks
        v = {**base, "extra_pairs": extra} if scale > 0 else base
        all_rows = np.arange(len(d.pool_y))
        self.fits = {hn: e10.run_variant(d, vv, all_rows, None)
                     for hn, vv in (("joint", v), ("per", {**v, "per_lang": True, "native_w": e15.NATIVE_W}))}
        self.z = {}
        for hn, (pred, B) in self.fits.items():
            p = pred(e10.feats(d.clean, B), d.meta["lang"])
            for L in ("hi", "ta"):
                k = d.meta["lang"] == L
                self.z[(hn, L)] = (p[k].mean(), p[k].std() + 1e-9)
        return self

    def score(self, early, pros, L):
        S, e10 = self.S, self.S.e10
        z = {}
        for hn, (pred, B) in self.fits.items():
            mu, sd = self.z[(hn, L)]
            z[hn] = (pred(e10.feats(early, B), np.array([L] * len(early))) - mu) / sd
        e10b = z["per"] if L == "ta" else z["joint"] + S.e15.G_HINDI * z["per"]
        if L == "hi":
            return e10b + 0.1 * (S.D_head(S.dfeat(early, "hi")) - S.zD[0]) / S.zD[1]
        return e10b  # Tamil: no prosody head (E18)


def loso(S, train, systems_by_lang, gap, scale, eval_sets):
    """For each arena system: fit without any training pair that involves it, score eval pairs that
    involve it. Returns {(set, lang): {pair key: correct}} over all held-out systems."""
    out = {}
    for L, systems in systems_by_lang.items():
        for sysname in systems:
            arena = {}
            for LL in ("hi", "ta"):
                A = train[LL]
                keep = [p for p in A["pairs"] if not (LL == L and sysname in (p["model_a"], p["model_b"]))]
                arena[LL] = (A, keep)
            m = Model(S).fit(arena, gap, scale)
            for set_name, E in eval_sets.items():
                A = E[L]
                sc = m.score(A["early"], A["pros"], L)
                for axis in ("overall", "vq"):
                    held = [p for p in A["pairs"] if sysname in (p["model_a"], p["model_b"])]
                    acc = pair_acc(sc, A, held, axis)
                    key = (set_name, L, axis)
                    out.setdefault(key, []).extend(acc.tolist())
    return {k: np.array(v) for k, v in out.items()}


def stage_eval() -> None:
    from naturalness.exp_e18_ood import Scorers

    started = time.time()
    S = Scorers()
    train = {L: load_arena(L, "train") for L in ("hi", "ta")}
    exam = {L: load_arena(L, "exam") for L in ("hi", "ta")}
    for L in ("hi", "ta"):
        print(f"[{L}] train pairs {len(train[L]['pairs'])} ({len(set(train[L]['sys']))} systems); "
              f"exam pairs {len(exam[L]['pairs'])}", flush=True)
    systems = {L: sorted(set(train[L]["sys"])) for L in ("hi", "ta")}
    rows = []

    # 1) choose (GAP, SCALE) by leave-one-system-out on the TRAINING shards (train pairs scored as eval)
    sel = []
    for gap, scale in GRID:
        res = loso(S, train, systems, gap, scale, {"train": train})
        m = {L: float(res[("train", L, "overall")].mean()) for L in ("hi", "ta")}
        sel.append((np.mean(list(m.values())), gap, scale, m))
        print(f"  dev LOSO gap={gap} scale={scale}: hi={m['hi']:.3f} ta={m['ta']:.3f} ({time.time() - started:.0f}s)", flush=True)
    ref = Model(S).fit({}, 0.0, 0.0)  # same model without arena pairs
    base_m = {L: float(pair_acc(ref.score(train[L]["early"], train[L]["pros"], L), train[L], train[L]["pairs"]).mean())
              for L in ("hi", "ta")}
    print(f"  dev reference, no arena pairs: hi={base_m['hi']:.3f} ta={base_m['ta']:.3f}", flush=True)
    sel.sort(key=lambda t: -t[0])
    _, gap, scale, _ = sel[0]
    print(f"chosen gap={gap} scale={scale}", flush=True)

    # 2) final exam: E19 scored per held-out system (honest), plus fixed baselines
    res = loso(S, train, systems, gap, scale, {"exam": exam})
    for L in ("hi", "ta"):
        A = exam[L]
        base = S.all(A["early"], A["pros"], A["ut"], A["sig"], L)
        base["e10b+anc0 (no arena)"] = ref.score(A["early"], A["pros"], L)
        for axis in ("overall", "vq"):
            for mname, s in base.items():
                v = pair_acc(s, A, A["pairs"], axis)
                lo, hi_ = ci(v, f"e19/{L}/{axis}/{mname}")
                rows.append({"set": "exam", "language": L, "axis": axis, "method": mname, "acc": round(v.mean(), 4),
                             "ci_lo": round(lo, 4), "ci_hi": round(hi_, 4), "n_pairs": len(v)})
            v = res[("exam", L, axis)]
            lo, hi_ = ci(v, f"e19/{L}/{axis}/e19")
            rows.append({"set": "exam", "language": L, "axis": axis, "method": f"e19 (gap {gap}, scale {scale}; LOSO)",
                         "acc": round(v.mean(), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi_, 4), "n_pairs": len(v)})
    for r in rows:
        print(f"  {r['language']} {r['axis']:7s} {r['method']:34s} {r['acc']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] n={r['n_pairs']}", flush=True)
    for sc, g, s_, m in sel:
        rows.append({"set": "dev_loso", "language": "hi+ta", "axis": "overall", "method": f"gap {g} scale {s_}",
                     "acc": round(sc, 4), "ci_lo": "", "ci_hi": "", "n_pairs": json.dumps({k: round(v, 4) for k, v in m.items()})})
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp_e19_arena_train.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(LOGS / "runs.csv", "a", encoding="utf-8", newline="\n") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e19_arena_train", "CPU", 0, round((time.time() - started) / 60, 2), "ok"])
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "eval"])
    ap.add_argument("--pairs_per_lang", type=int, default=400)
    ap.add_argument("--budget_min", type=float, default=55.0)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    if a.stage == "extract":
        stage_extract(a.pairs_per_lang, a.budget_min, a.threads)
    else:
        stage_eval()
