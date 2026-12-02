"""Farthest-point codebook bank (part2_codebook_bank_fps; team decision, 2026-11-28) + the filtered donor pool for
part2_codebook_indep.

Candidates = the SAME native-filtered pool part2_codebook_train's bank was cut from (read only): part2_codebook's
hi / ta / en candidates (region-filtered natives: Hindi-belt / Tamil Nadu + Puducherry / Svarah + IndicTTS-English)
and part2_codebook_train's Bhojpuri candidates (Vaani, dev speakers removed); each with its native part (clips 3-10 s,
<= 10 s total, >= 6 s), UTMOSv2 and (current-pipeline) ECAPA. 9,081 speakers.

Stages
  cer     [main env, GPU]  main-ASR CER of every native part vs its own transcript: indic-transcribe-flex (hi, ta),
                           indic-transcribe-core (bho, vs the all-Devanagari text where it exists), Whisper-large-v3 (en);
                           PS text normalisation                       --part k --parts N -> cache/bank_fps/cer_<k>.parquet
  emb     [part4 venv, GPU] the Part 4 speaker-similarity judge's own embedders (the team's Part 4 evaluator, part4/: WeSpeaker
                           VoxCeleb CAM++ ONNX + speechbrain ECAPA) of every native part, the 12 v4 enrollments and a
                           fixed 2,000-speaker sample of training-speaker references (diagnostics)
                                                                       --part k --parts N -> cache/bank_fps/emb_<k>.npz
  select  [CPU]  per language x gender: drop the worst 30 % by UTMOSv2, drop CER > 0.15, then greedy FARTHEST-POINT
                 sampling to 500 (all if fewer), starting from the most central speaker, in the combined space
                 z = [unit(campp - mu_campp) , unit(ecapa - mu_ecapa)] / sqrt(2)  (z.z' = mean of the two centred cosines;
                 means = the language's filtered-pool means) -> cache/bank_fps/{bank.parquet, emb_ecapa.npy (current
                 ECAPA, for the same-person guard), emb_comb.npy, means.json, select.txt, diag.txt}
  pool    [CPU]  the filtered pool itself (UTMOSv2 floor + CER <= 0.15, no farthest-point cut) in bank format for
                 part2_codebook_indep's random training donors -> ../part2_codebook_indep/cache/train_indep/bank/
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, W, cer  # noqa: E402

P2CT = W / "round2"
CB = W / "codebook_zero_shot"
OUT = ROOT / "cache" / "bank_fps"
INDEP_BANK = W / "codebook_indep" / "cache" / "train_indep" / "bank"
PER_GENDER, FLOOR, MAX_CER = 500, 0.30, 0.15
GUARD = {"hi": ("hi", "far0.1"), "ta": ("ta", "far0.1"), "en": ("en", "eer"), "bho": ("hi", "far0.1")}
TTS = W / "part4_evaluator"


def hkey(s):
    return zlib.crc32(str(s).encode())


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def candidates():
    """(table, current-pipeline ECAPA [N, 192]) of all 9,081 candidates, with utmos."""
    com = pd.read_parquet(CB / "cache" / "bank" / "bank.parquet")
    com["texts_alt"] = [[""] * len(t) for t in com.texts]
    com_emb = np.load(CB / "cache" / "bank" / "emb_ecapa.npz")["raw"]
    sc = pd.concat([pd.read_parquet(f) for f in sorted((P2CT / "cache" / "bank_common").glob("score_*.parquet"))])
    com = com.merge(sc[["speaker", "lang", "utmos"]], on=["speaker", "lang"], how="left")
    bb = P2CT / "cache" / "train_cbt" / "bank"
    bho = pd.read_parquet(bb / "bho_cand.parquet")
    sb = pd.concat([pd.read_parquet(f) for f in sorted(bb.glob("score_bho_*.parquet"))])
    bho = bho.merge(sb, on=["speaker", "lang"], how="left")
    bho_emb = np.stack([np.asarray(e, np.float32) if e is not None else np.full(192, np.nan, np.float32)
                        for e in bho.ecapa])
    bho = bho.drop(columns=["ecapa"])
    cand = pd.concat([com, bho], ignore_index=True)
    return cand, np.concatenate([com_emb, bho_emb]).astype(np.float32)


def ref_text(r):
    if r.lang == "bho":       # core ASR writes Devanagari: compare with the all-Devanagari form where it exists
        return " ".join((a or t) for t, a in zip(r.texts, r.texts_alt))
    return " ".join(r.texts)


def stage_cer(a):
    import torch
    sys.path.insert(0, str(W / "part1" / "scripts"))
    from part1.asr import CanaryBeamASR
    from common import MODELS
    cand, _ = candidates()
    cand = cand[[hkey(s) % a.parts == a.part and (hkey(s) // a.parts) % a.subs == a.sub for s in cand.speaker]]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, langs in (("indic-transcribe-flex", ("hi", "ta")), ("indic-transcribe-core", ("bho",))):
        asr = CanaryBeamASR(MODELS / model)
        for r in cand[cand.lang.isin(langs)].itertuples():
            h = asr.transcribe(r.raw, r.lang)["hypothesis"] if Path(r.raw).exists() else None
            rows.append({"speaker": r.speaker, "lang": r.lang, "asr": model, "hyp": h,
                         "cer": cer(ref_text(r), h) if h is not None else np.nan})
        del asr
        torch.cuda.empty_cache()
    from scoring.models import Whisper
    wh = Whisper()
    for r in cand[cand.lang == "en"].itertuples():
        h = wh(r.raw, "en") if Path(r.raw).exists() else None
        h = h if isinstance(h, str) or h is None else h.get("text", "")
        rows.append({"speaker": r.speaker, "lang": r.lang, "asr": "whisper-large-v3", "hyp": h,
                     "cer": cer(ref_text(r), h) if h is not None else np.nan})
    tag = f"{a.part}" if a.subs == 1 else f"{a.part}_{a.sub}of{a.subs}"
    pd.DataFrame(rows).to_parquet(OUT / f"cer_{tag}.parquet", index=False)
    print(f"part {a.part}/{a.parts}: {len(rows)} CERs, mean {np.nanmean([x['cer'] for x in rows]):.3f}")


def diag_refs(n=2000):
    """A fixed sample of training-speaker conversion references (part2_codebook_train prompts) + the 12 enrollments."""
    refs = json.loads((P2CT / "cache" / "train_cbt" / "prompts" / "refs.json").read_text())
    reals = pd.read_parquet(P2CT / "cache" / "train_cbt" / "prompts" / "reals.parquet")[["speaker", "lang", "g"]]
    reals = reals.drop_duplicates("speaker")
    reals = reals[reals.speaker.isin(refs)]
    reals = reals.iloc[np.argsort([hkey("diag|" + s) for s in reals.speaker])][:n]
    out = [{"key": f"train|{r.speaker}", "lang": r.lang, "g": r.g, "path": refs[r.speaker]["ref"]}
           for r in reals.itertuples()]
    items = json.loads((P2CT / "outputs" / "v4b" / "items.json").read_text())
    seen = set()
    for it in items:
        if it["enroll"] not in seen:
            seen.add(it["enroll"])
            out.append({"key": f"enroll|{Path(it['enroll']).stem}", "lang": it["src"], "g": "u", "path": it["enroll"]})
    return pd.DataFrame(out)


def stage_emb(a):
    sys.path.insert(0, str(TTS))
    from speaker_similarity.final import FinalScorer
    import soundfile as sf
    import librosa
    fs = FinalScorer("campp_ecapa", explain=False)
    cand, _ = candidates()
    jobs = [("cand|" + s, p) for s, p in zip(cand.speaker, cand.raw)]
    d = diag_refs()
    jobs += list(zip(d.key, d.path))
    jobs = [j for j in jobs if hkey(j[0]) % a.parts == a.part]
    keys, cam, eca = [], [], []
    for k, p in jobs:
        if not Path(p).exists():
            continue
        x, sr = sf.read(p, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        c, e = fs.models["campp"].embed(x), fs.models["ecapa"].embed(x)
        if c is None or e is None:
            continue
        keys.append(k)
        cam.append(np.asarray(c, np.float32))
        eca.append(np.asarray(e, np.float32))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"emb_{a.part}.npz", keys=np.array(keys), campp=np.stack(cam), ecapa=np.stack(eca))
    print(f"part {a.part}/{a.parts}: {len(keys)} of {len(jobs)} embedded")


def load_p4_emb():
    z = [np.load(f) for f in sorted(OUT.glob("emb_*.npz"))]
    keys = np.concatenate([x["keys"] for x in z])
    return ({k: i for i, k in enumerate(keys)}, np.concatenate([x["campp"] for x in z]),
            np.concatenate([x["ecapa"] for x in z]))


def filtered():
    """Candidates passing UTMOSv2 floor (per language x gender) + CER <= 0.15, with the Part 4 embeddings."""
    cand, ecapa_cur = candidates()
    c = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("cer_*.parquet"))])
    cand = cand.merge(c[["speaker", "lang", "cer", "hyp"]], on=["speaker", "lang"], how="left")
    idx, cam, eca = load_p4_emb()
    cand["p4i"] = [idx.get("cand|" + s, -1) for s in cand.speaker]
    ok = (cand.utmos.notna() & cand.cer.notna() & (cand.p4i >= 0) & ~np.isnan(ecapa_cur).any(1)).values
    lines = [f"candidates {len(cand)}, usable (UTMOSv2 + CER + Part 4 embeddings + ECAPA) {int(ok.sum())}"]
    keep = np.zeros(len(cand), bool)
    for (lang, g), grp in cand[ok].groupby(["lang", "gender"]):
        thr = np.quantile(grp.utmos, FLOOR)
        k1 = grp.utmos >= thr
        k2 = k1 & (grp.cer <= MAX_CER)
        keep[grp.index[k2]] = True
        lines.append(f"{lang} {g}: {len(grp)} -> UTMOSv2 >= {thr:.2f}: {int(k1.sum())} -> CER <= {MAX_CER}: "
                     f"{int(k2.sum())} (median CER of the UTMOS-passing {grp.cer[k1].median():.3f})")
    return cand, ecapa_cur, cam, eca, keep, lines


def comb_space(cand, cam, eca, sel_mask):
    """Combined unit vectors for all rows of cand, centred by the filtered pool's language means."""
    z = np.zeros((len(cand), cam.shape[1] + eca.shape[1]), np.float32)
    means = {}
    for lang in cand.lang.unique():
        m = (cand.lang == lang).values
        rows = cand.p4i.values[m & sel_mask]
        mc, me = cam[rows].mean(0), eca[rows].mean(0)
        means[lang] = {"campp": mc.tolist(), "ecapa": me.tolist()}
        r = cand.p4i.values[m]
        ok = r >= 0
        zz = np.zeros((m.sum(), z.shape[1]), np.float32)
        zz[ok] = np.concatenate([unit(cam[r[ok]] - mc), unit(eca[r[ok]] - me)], 1) / np.sqrt(2)
        z[m] = zz
    return z, means


def fps(x, k):
    """Greedy farthest-point (k-center) on unit vectors, distance = 1 - cosine; start = the most central point."""
    if len(x) <= k:
        return np.arange(len(x))
    c = unit(x.mean(0))
    first = int(np.argmax(x @ c))
    chosen = [first]
    best = 1 - x @ x[first]
    for _ in range(k - 1):
        j = int(np.argmax(best))
        chosen.append(j)
        best = np.minimum(best, 1 - x @ x[j])
    return np.array(chosen)


def stage_select(a):
    cand, ecapa_cur, cam, eca, keep, lines = filtered()
    z, means = comb_space(cand, cam, eca, keep)
    pick = []
    for (lang, g), grp in cand[keep].groupby(["lang", "gender"]):
        idx = grp.index.values
        sel = idx[fps(z[idx], PER_GENDER)]
        pick += list(sel)
        lines.append(f"{lang} {g}: farthest-point kept {len(sel)} of {len(idx)}")
    pick = np.array(sorted(pick))
    bank = cand.loc[pick].reset_index(drop=True)
    choice = json.loads((CB / "results" / "eer" / "choice.json").read_text())
    guard = {lg: choice["thr"][src][kind] for lg, (src, kind) in GUARD.items()}
    ecapa_means = {lg: ecapa_cur[pick][(bank.lang == lg).values].mean(0).tolist() for lg in bank.lang.unique()}
    OUT.mkdir(parents=True, exist_ok=True)
    bank.to_parquet(OUT / "bank.parquet", index=False)
    np.save(OUT / "emb_ecapa.npy", ecapa_cur[pick])
    np.save(OUT / "emb_comb.npy", z[pick])
    (OUT / "means.json").write_text(json.dumps({"means": ecapa_means, "guard": guard, "model": "ecapa", "center": True,
                                                "comb_means": means, "retrieval": "comb"}))
    lines.append(f"bank: {len(bank)} {bank.groupby('lang').size().to_dict()}")
    lines += diagnostics(cand, z, keep, bank, means, cam, eca)
    msg = "\n".join(lines)
    print(msg)
    (OUT / "select.txt").write_text(msg + "\n")


def diagnostics(cand, z, keep, bank, means, cam, eca):
    """Nearest-donor combined similarity (same language, same gender where known) for training speakers and the 12
    enrollments: farthest-point bank vs part2_codebook_train's current bank (both in this combined space)."""
    idx, _, _ = load_p4_emb()
    cur = pd.read_parquet(P2CT / "cache" / "train_cbt" / "bank" / "bank.parquet")
    key = dict(zip(zip(cand.speaker, cand.lang), range(len(cand))))
    cur_rows = np.array([key[(s, l)] for s, l in zip(cur.speaker, cur.lang) if (s, l) in key])
    new_rows = np.array([key[(s, l)] for s, l in zip(bank.speaker, bank.lang)])
    d = diag_refs()
    out = ["", "nearest-donor combined similarity (mean of centred CAM++ and ECAPA cosines), same gender where known:",
           "query set | target lang | current bank mean / p5 | farthest-point bank mean / p5"]
    for qset in ("train", "enroll"):
        q = d[d.key.str.startswith(qset)]
        for lang in ["hi", "ta", "en", "bho"]:
            res = {}
            for name, rows in (("cur", cur_rows), ("new", new_rows)):
                rows = rows[(cand.lang.values[rows] == lang)]
                best = []
                for r in q.itertuples():
                    i = idx.get(r.key)
                    if i is None:
                        continue
                    mc, me = np.asarray(means[lang]["campp"]), np.asarray(means[lang]["ecapa"])
                    qz = np.concatenate([unit(cam[i] - mc), unit(eca[i] - me)]) / np.sqrt(2)
                    rr = rows if r.g not in ("m", "f") else rows[cand.gender.values[rows] == r.g]
                    if len(rr):
                        best.append(float((z[rr] @ qz).max()))
                res[name] = (np.mean(best), np.percentile(best, 5), len(best)) if best else (np.nan, np.nan, 0)
            out.append(f"{qset} (n={res['cur'][2]}) | {lang} | {res['cur'][0]:.3f} / {res['cur'][1]:.3f} | "
                       f"{res['new'][0]:.3f} / {res['new'][1]:.3f}")
    return out


def stage_pool(a):
    cand, ecapa_cur, cam, eca, keep, lines = filtered()
    pool = cand[keep].reset_index(drop=True)
    pe = ecapa_cur[keep]
    choice = json.loads((CB / "results" / "eer" / "choice.json").read_text())
    guard = {lg: choice["thr"][src][kind] for lg, (src, kind) in GUARD.items()}
    means = {lg: pe[(pool.lang == lg).values].mean(0).tolist() for lg in pool.lang.unique()}
    INDEP_BANK.mkdir(parents=True, exist_ok=True)
    pool.drop(columns=["p4i"]).to_parquet(INDEP_BANK / "bank.parquet", index=False)
    np.save(INDEP_BANK / "emb_ecapa.npy", pe)
    (INDEP_BANK / "means.json").write_text(json.dumps({"means": means, "guard": guard, "model": "ecapa",
                                                       "center": True}))
    lines.append(f"donor pool for part2_codebook_indep: {len(pool)} {pool.groupby('lang').size().to_dict()}")
    msg = "\n".join(lines)
    print(msg)
    (INDEP_BANK / "pool.txt").write_text(msg + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cer", "emb", "select", "pool"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0)      # cer only: split a part further (short-job sized pieces)
    ap.add_argument("--subs", type=int, default=1)
    a = ap.parse_args()
    {"cer": stage_cer, "emb": stage_emb, "select": stage_select, "pool": stage_pool}[a.stage](a)
