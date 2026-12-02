"""Noise-robust naturalness: does training with added background noise fix the
failure on noisy human recordings, without losing the ability to rank TTS?

Why: our Tamil recordings sit only ~24 dB above their noise floor (TTS: 43-70 dB),
and UTMOS scores every one of them below the MMS-TTS version of the same text.

Strategy tested: augment MANGO training clips with coloured background noise
(speech-to-floor 15-40 dB), same labels, so noise cannot be used as a cue.
(Assumes listeners' scores are unchanged by moderate noise; this trades some
sensitivity to noise for robustness, and is stated as a limit in the report.)

Tests (all heads: leave-one-TTS-system-out, see strategies.py):
  clean     the clean MANGO clips
  noisy     the same clips with noise at 20-28 dB (40 sentences per language)
  own set   our Tamil recordings vs three TTS versions of the same texts

Stages (each caches its features, safe to stop and resume):
  python -m naturalness.robust own | noisy | aug | eval
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from naturalness.common import load_audio_16k, sha_int, spearman
from naturalness.extract_early import EarlyMms, cached_early
from naturalness.strategies import (
    N_FOLDS, TTS, Fit, evaluate, inner_choice, load, strict_pairs,
)

CACHE, RESULTS = Path("data/cache"), Path("results")
NOISY_PER_LANG = 40
AUG_PER_LANG = 40  # balanced subset for quick runs: 40 sentences x 5 versions per language
from naturalness.noise import TEST_SNR, TRAIN_SNR, add_noise  # noqa: F401  (re-exported)
AUG_ALL = False


# ------------------------------------------------------------------ noise



def noisy_subset(meta) -> np.ndarray:
    """Hash-fixed 40 sentences per language, all five versions each."""
    keep = []
    for lang in ("hi", "ta"):
        sents = sorted({s for s, l in zip(meta["sent"], meta["lang"]) if l == lang}, key=lambda s: sha_int(f"noisy_subset|{s}"))
        keep += sents[:NOISY_PER_LANG]
    return np.where(np.isin(meta["sent"], keep))[0]


def aug_subset(meta) -> np.ndarray:
    """Hash-fixed 40 sentences per language (different hash from the noisy test subset), all five versions."""
    keep = []
    for lang in ("hi", "ta"):
        sents = sorted({s for s, l in zip(meta["sent"], meta["lang"]) if l == lang}, key=lambda s: sha_int(f"aug_subset|{s}"))
        keep += sents[:AUG_PER_LANG]
    return np.where(np.isin(meta["sent"], keep))[0]


def own_items():
    with open("inputs/manifest.csv", encoding="utf-8-sig", newline="") as h:
        manifest = {r["clip_id"]: r for r in csv.DictReader(h)}
    with open("answers/clip_metadata.csv", encoding="utf-8-sig", newline="") as h:
        meta = list(csv.DictReader(h))
    return [{"clip_id": m["clip_id"], "system": m["system_id"], "text_id": m["text_id"], "lang": m["text_id"][:2],
             "path": manifest[m["clip_id"]]["audio_path"]} for m in meta]


# ------------------------------------------------------------------ stages
def stage_features(stage: str, subset_only: bool = False) -> None:
    data, meta = load()
    table = meta["table"]
    ex = EarlyMms()
    if stage == "own":
        items = [(f"own/{r['clip_id']}", r["path"]) for r in own_items()]
        cached_early("own", items, load_audio_16k, ex)
    elif stage == "noisy":
        idx = noisy_subset(meta)
        waves = [(f"noisy/{table[i]['clip_id']}", add_noise(load_audio_16k(table[i]["audio_path"]), table[i]["clip_id"], "test", TEST_SNR)) for i in idx]
        cached_early("noisy", waves, None, ex)
        # UTMOS on the same noisy clips (baseline under noise)
        from naturalness.models import UtmosScorer
        path = CACHE / "utmos_noisy.npz"
        store = dict(np.load(path)) if path.exists() else {}
        scorer = None
        for n, (key, wave) in enumerate(waves, 1):
            if key not in store:
                scorer = scorer or UtmosScorer()
                store[key] = np.array(scorer.score(wave))
            if n % 25 == 0:
                np.savez(path, **store); print(f"  utmos_noisy {n}/{len(waves)}", flush=True)
        np.savez(path, **store)
    elif stage == "aug":
        # balanced subset first, so a stopped run is still usable; the rest only without --subset-only
        first = list(aug_subset(meta))
        order = first + ([] if subset_only else [i for i in range(len(table)) if i not in set(first)])
        done = set(np.load(CACHE / "early_aug.npz").files) if (CACHE / "early_aug.npz").exists() else set()
        items = [(f"aug/{table[i]['clip_id']}", table[i]) for i in order]
        items = [(k, r["audio_path"] if k in done else add_noise(load_audio_16k(r["audio_path"]), r["clip_id"], "train", TRAIN_SNR)) for k, r in items]
        cached_early("aug", items, load_audio_16k, ex)


# ------------------------------------------------------------------ evaluation
def loso(train_f, train_meta, test_f, n_orig, mode):
    """Leave-one-TTS-system-out (REF/ANC: sentence-grouped), as in strategies.py.
    train_* may hold clean + augmented copies (indices >= n_orig are copies); test_f has n_orig rows."""
    y, pred = train_meta["mos"], np.empty(n_orig)
    first = np.arange(len(y)) < n_orig
    folds = [(np.where(train_meta["system"] != s)[0], np.where(first & (train_meta["system"] == s))[0]) for s in TTS]
    for k in range(N_FOLDS):
        folds.append((np.where(train_meta["fold"] != k)[0],
                      np.where(first & (train_meta["fold"] == k) & np.isin(train_meta["system"], ("REF", "ANC")))[0]))
    for tr, te in folds:
        layer, alpha = inner_choice(train_f, y, train_meta, tr, mode)
        fit = Fit(train_f[tr, layer], y[tr], {k: v[tr] for k, v in train_meta.items() if k != "table"}, mode)
        pred[te] = fit.predict(test_f[te, layer], alpha)
    return pred


def sub_meta(meta, idx):
    out = {k: v[idx] for k, v in meta.items() if k != "table"}
    out["table"] = [meta["table"][i] for i in idx]
    return out


def stage_eval() -> None:
    started = time.time()
    data, meta = load()
    n = len(meta["mos"])
    clean = data["mms"][:, :4]  # layers 2,3,4,6
    noisy_idx = noisy_subset(meta)
    own = own_items()
    e_own = np.load(CACHE / "early_own.npz")
    e_noisy = np.load(CACHE / "early_noisy.npz")
    e_aug = np.load(CACHE / "early_aug.npz")
    ids = [r["clip_id"] for r in meta["table"]]
    # noisy training copies: the balanced subset (or every copy available with --aug all)
    have = set(e_aug.files)
    pool = range(n) if AUG_ALL else aug_subset(meta)
    aug_idx = np.array([i for i in pool if f"aug/{ids[i]}" in have])
    print(f"noise-augmented training copies used: {len(aug_idx)}", flush=True)
    aug = np.stack([e_aug[f"aug/{ids[i]}"] for i in aug_idx])
    noisy_test = clean.copy()
    for i in noisy_idx:
        noisy_test[i] = e_noisy[f"noisy/{ids[i]}"]
    both_f = np.concatenate([clean, aug])
    both_meta = {k: np.concatenate([v, v[aug_idx]]) for k, v in meta.items() if k != "table"}
    clean_meta = {k: v for k, v in meta.items() if k != "table"}
    ut_noisy = np.array(data["utmos"])
    un = np.load(CACHE / "utmos_noisy.npz")
    for i in noisy_idx:
        ut_noisy[i] = float(un[f"noisy/{ids[i]}"])

    models = {}
    for mode in ("raw", "nap"):
        for trainname, (tf, tm) in {"clean": (clean, clean_meta), "noise-aug": (both_f, both_meta)}.items():
            t = time.time()
            models[(mode, trainname)] = {"clean": loso(tf, tm, clean, n, mode), "noisy": loso(tf, tm, noisy_test, n, mode)}
            print(f"loso {mode} {trainname}: {time.time() - t:.0f}s", flush=True)

    def z(p, ref, lang_mask):
        return (p - ref[lang_mask].mean()) / ref[lang_mask].std()

    def zl(p, ref):
        out = np.empty_like(p)
        for L in ("hi", "ta"):
            m = meta["lang"] == L
            out[m] = (p[m] - ref[m].mean()) / ref[m].std()
        return out

    scorers = {"utmos": (data["utmos"], ut_noisy)}
    for (mode, tn), d in models.items():
        scorers[f"{mode} head ({tn}-trained)"] = (d["clean"], d["noisy"])
    for tn in ("clean", "noise-aug"):
        nc, nn = models[("nap", tn)]["clean"], models[("nap", tn)]["noisy"]
        scorers[f"utmos + nap head ({tn}-trained)"] = (zl(data["utmos"], data["utmos"]) + zl(nc, nc),
                                                       zl(ut_noisy, data["utmos"]) + zl(nn, nc))

    sub = sub_meta(meta, noisy_idx)
    pairs_clean, pairs_sub = strict_pairs(meta), strict_pairs(sub)
    rows = []
    for name, (pc, pn) in scorers.items():
        for lang in ("hi", "ta"):
            rc = evaluate(pc, meta, pairs_clean, lang)
            rn = evaluate(pn[noisy_idx], sub, pairs_sub, lang)
            rc_sub = evaluate(pc[noisy_idx], sub, pairs_sub, lang)
            rows.append([name, lang, rc["agree_tts"], rc["pair_tts"], rc["ref_vs_tts"], rc_sub["agree_tts"], rn["agree_tts"], rn["pair_tts"], rn["ref_vs_tts"]])

    # own set: head trained on all of MANGO (clean or noise-augmented)
    keys = [f"own/{r['clip_id']}" for r in own]
    own_f = np.stack([e_own[k] for k in keys])
    own_utmos = {k: float(v) for k, v in np.load(CACHE / "utmos_ownset.npz").items() if k.startswith("own/")}
    ut_own = np.array([own_utmos[k] for k in keys])
    final = {}
    for mode in ("raw", "nap"):
        for tn, (tf, tm) in {"clean": (clean, clean_meta), "noise-aug": (both_f, both_meta)}.items():
            tr = np.arange(len(tm["mos"]))
            layer, alpha = inner_choice(tf, tm["mos"], tm, tr, mode)
            fit = Fit(tf[tr, layer], tm["mos"][tr], tm, mode)
            final[(mode, tn)] = (fit.predict(own_f[:, layer], alpha), layer, alpha)
    own_scores = {"utmos": ut_own}
    for (mode, tn), (p, _, _) in final.items():
        own_scores[f"{mode} head ({tn}-trained)"] = p
    for tn in ("clean", "noise-aug"):
        nc = models[("nap", tn)]["clean"]
        ta = meta["lang"] == "ta"
        own_scores[f"utmos + nap head ({tn}-trained)"] = ((ut_own - data["utmos"][ta].mean()) / data["utmos"][ta].std()
                                                         + (final[("nap", tn)][0] - nc[ta].mean()) / nc[ta].std())
    by = {(r["text_id"], r["system"]): i for i, r in enumerate(own)}
    ta_texts = sorted({r["text_id"] for r in own if r["system"] == "human"})
    own_rows = []
    for name, s in own_scores.items():
        cells = [name]
        for tts in ("mms", "indic_parler", "sarvam_bulbul_v3"):
            wins = [s[by[(t, "human")]] > s[by[(t, tts)]] for t in ta_texts if (t, tts) in by]
            cells.append(float(np.mean(wins)))
        own_rows.append(cells)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "naturalness_robust_mango.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["scorer", "language", "clean_agree_tts", "clean_pair_tts", "clean_ref_vs_tts", "sub_clean_agree_tts",
                    "noisy_agree_tts", "noisy_pair_tts", "noisy_ref_vs_tts"])
        w.writerows([[r[0], r[1], *(f"{x:.4f}" for x in r[2:])] for r in rows])
    with open(RESULTS / "naturalness_robust_ownset.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["scorer", "human_above_mms", "human_above_indic_parler", "human_above_sarvam"])
        w.writerows([[r[0], *(f"{x:.4f}" for x in r[1:])] for r in own_rows])
    (RESULTS / "naturalness_robust_settings.json").write_text(json.dumps({
        "train_snr_db": TRAIN_SNR, "test_snr_db": TEST_SNR, "noisy_sentences_per_language": NOISY_PER_LANG,
        "final_head_choices": {f"{m}|{t}": [int(v[1]), float(v[2])] for (m, t), v in final.items()},
        "minutes": round((time.time() - started) / 60, 1)}, indent=2))
    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["own", "noisy", "aug", "eval"])
    parser.add_argument("--subset-only", action="store_true", help="aug: only the balanced 40-sentence subset")
    parser.add_argument("--aug", choices=["subset", "all"], default="subset", help="eval: which noisy training copies to use")
    args = parser.parse_args()
    AUG_ALL = args.aug == "all"
    stage_eval() if args.stage == "eval" else stage_features(args.stage, args.subset_only)
