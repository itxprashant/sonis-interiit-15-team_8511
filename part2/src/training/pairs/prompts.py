"""OmniVoice training prompts with retrieved (bank) donors, for one system.

For every training speaker X (shared hi/ta/en targets + the system's Bhojpuri targets, >= 3 clips):
  real_k        a real clip of X (k = 0, 1: the clips at 1/3 and 2/3 of X's sorted durations)
  nn  nat_k     the native part of a bank speaker drawn from X's 5 NEAREST same-language bank speakers (k = 0, 1, two
                distinct donors), converted into X's voice
  rand nat_k    the native part of a RANDOM same-language bank speaker (control arm; built for the final system)
  xl_0          the native part of a random bank speaker of another enrollment language (hi/ta/en minus X's),
                converted into X's voice; shared by both arms
  <arm> mix_k   real_0 + 0.3 s + <arm> nat_k (listed in the plan; not used by the pairs)
Donors come from the system's own donor bank (src.training.bank.bank --system S). Same gender as X (both genders if
unknown). Retrieval = language-mean-centred ECAPA cosine, the query being X's
conversion reference (real_0 + 0.3 s + real_1, <= 25 s); X itself and candidates above the same-person guard are
excluded. Each donor clip is converted separately with the system's Seed-VC (src.training.seedvc.convert).

  python -m src.training.pairs.prompts reals    --system S             CPU  real clips + references
  python -m src.training.pairs.prompts export   --system S --part k --parts N   CPU  decode real clips, write references
  python -m src.training.pairs.prompts embed    --system S             GPU  ECAPA of every reference
  python -m src.training.pairs.prompts plan     --system S [--arms nn,rand | nn]   CPU  donors + conversion job lists
  python -m src.training.pairs.prompts assemble --system S             CPU  prompt wavs + texts -> prompts/prompts.parquet
Arms: final = nn,rand (as trained); voice_gain_baseline = nn (only the system's arm).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import GAP, decode24, hkey, load24, row_group_column, safe, unit, wav_cache
from src.training.data.targets import targets as all_targets

SR = S.SR
ENROLL_LANGS = list(S.CB_LANGS)
TOPK = S.PROMPT_TOPK


def paths(system):
    root = S.system_root(system)
    return root / "prompts", root / "conv", root / "bank"   # the system's own donor bank


wav_of = wav_cache


def pick_reals(g):
    """A speaker's two real clips: at 1/3 and 2/3 of its clips sorted by duration."""
    return g.sort_values("duration").iloc[[len(g) // 3, 2 * len(g) // 3]]


def stage_reals(a):
    P, _, _ = paths(a.system)
    t = all_targets(a.system)
    rows, refs = [], {}
    for s, g in t.groupby("speaker"):
        if len(g) < 3:
            continue
        reals = pick_reals(g)
        for k, r in enumerate(reals.itertuples()):
            rows.append({"speaker": s, "lang": r.lang, "g": r.g, "k": k, "clip_id": r.clip_id, "text": r.text,
                         "text_alt": r.text_alt, "duration": r.duration})
        refs[s] = {"clips": reals.clip_id.tolist(), "ref": str(P / "refs" / f"{safe(s)}.wav")}
    reals = pd.DataFrame(rows)
    P.mkdir(parents=True, exist_ok=True)
    reals.to_parquet(P / "reals.parquet", index=False)
    (P / "refs.json").write_text(json.dumps(refs))
    need = set(reals.clip_id)
    exp = t[t.clip_id.isin(need)][["clip_id", "parquet", "rg", "idx", "audio_col", "speaker"]]
    exp = exp[[not wav_of(c).exists() for c in exp.clip_id]]
    exp.to_parquet(P / "export.parquet", index=False)
    print(f"{reals.speaker.nunique()} speakers ({reals.groupby('lang').speaker.nunique().to_dict()}); "
          f"{len(need)} real clips, {len(exp)} to decode")


def stage_export(a):
    import soundfile as sf
    from src.training.bank.candidates import export_clips
    P, _, _ = paths(a.system)
    exp = pd.read_parquet(P / "export.parquet")
    exp = exp[[hkey(s) % a.parts == a.part for s in exp.speaker]]
    n, bad = export_clips(exp)
    refs = json.loads((P / "refs.json").read_text())
    (P / "refs").mkdir(parents=True, exist_ok=True)
    m = 0
    for s, v in refs.items():
        if hkey(s) % a.parts != a.part or Path(v["ref"]).exists():
            continue
        paths = [wav_of(c) for c in v["clips"]]
        if all(p.exists() for p in paths):
            wav = np.concatenate([load24(paths[0]), GAP, load24(paths[1])])[: 25 * SR]
            sf.write(v["ref"], wav, SR, subtype="PCM_16")
            m += 1
    print(f"part {a.part}/{a.parts}: decoded {n} ({bad} failed), wrote {m} references", flush=True)


def stage_embed(a):
    from src.training.models import Ecapa
    P, _, _ = paths(a.system)
    refs = json.loads((P / "refs.json").read_text())
    ec = Ecapa()
    names, vecs, miss = [], [], 0
    for s, v in sorted(refs.items()):
        if not Path(v["ref"]).exists():
            miss += 1
            continue
        names.append(s)
        vecs.append(ec(v["ref"]))
    np.savez(P / "spk_emb.npz", speakers=np.array(names), emb=np.stack(vecs))
    print(f"embedded {len(names)} references, {miss} missing", flush=True)


def stage_plan(a):
    P, CONV, BANK = paths(a.system)
    rng = np.random.default_rng(a.seed)
    arms = [x for x in (a.arms or ("nn,rand" if a.system == "final" else "nn")).replace(":", ",").split(",") if x]
    bank = pd.read_parquet(BANK / "bank.parquet")
    bemb = np.load(BANK / "emb_ecapa.npy")
    meta = json.loads((BANK / "means.json").read_text())
    mu = {k: np.asarray(v, np.float32) for k, v in meta["means"].items()}
    guard = meta["guard"]
    alt = pd.read_parquet(S.SHARED / "alt_text" / "alt_hi_ta.parquet").set_index("clip_id").text_alt.to_dict()
    reals = pd.read_parquet(P / "reals.parquet")
    refs = json.loads((P / "refs.json").read_text())
    z = np.load(P / "spk_emb.npz")
    qemb = dict(zip(z["speakers"], z["emb"]))
    bc = {lg: unit(bemb[(bank.lang == lg).values] - mu[lg]) for lg in mu}
    bidx = {lg: np.where((bank.lang == lg).values)[0] for lg in mu}

    def donor_part(b):
        """bank row -> (clip wavs, native texts, alt texts)"""
        texts = list(b.texts)
        alts = [x if x else alt.get(c, "") for c, x in zip(b.clips, list(b.texts_alt))]
        return [str(wav_of(c)) for c in b.clips], texts, [x or t for x, t in zip(alts, texts)]

    rows, jobs, stats = [], [], {"no_emb": 0, "few_cand": 0}
    top1 = []
    for s, g in reals.groupby("speaker"):
        lang, gen = g.lang.iloc[0], g.g.iloc[0]
        g = g.sort_values("k")
        for r in g.itertuples():
            rows.append({"prompt_id": f"{s}|real_{r.k}", "speaker": s, "lang": lang, "arm": "both", "layout": "real",
                         "k": r.k, "parts": [r.clip_id], "converted": [False], "texts": [r.text],
                         "texts_alt": [r.text_alt or r.text], "prompt_lang": lang, "donor": None, "donor_rank": None})
        if s not in qemb:
            stats["no_emb"] += 1
            continue
        sel = bidx[lang]
        ok = np.ones(len(sel), bool) if gen == "u" else (bank.gender.values[sel] == gen)
        ok &= bank.speaker.values[sel] != s
        sc = bc[lang] @ unit(qemb[s] - mu[lang])
        ok &= sc < guard[lang]
        cand = np.where(ok)[0]
        if len(cand) < 2:
            stats["few_cand"] += 1
            continue
        order = cand[np.argsort(-sc[cand])]
        top = order[:TOPK]
        top1.append(float(sc[top[0]]))
        donors = {}
        if "nn" in arms:
            pick = rng.choice(len(top), 2, replace=False)
            for k, j in enumerate(pick):
                donors[f"nn|nat_{k}"] = (sel[top[j]], int(j) + 1, float(sc[top[j]]))
        if "rand" in arms:
            for k, j in enumerate(rng.choice(cand, 2, replace=False)):
                donors[f"rand|nat_{k}"] = (sel[j], int(np.where(order == j)[0][0]) + 1, float(sc[j]))
        others = [i for i in range(len(bank)) if bank.lang.iat[i] in ENROLL_LANGS and bank.lang.iat[i] != lang
                  and (gen == "u" or bank.gender.iat[i] == gen)]
        donors["both|xl_0"] = (others[int(rng.integers(len(others)))], None, None)
        for name, (bi, rank, score) in donors.items():
            arm, lay = name.split("|")
            b = bank.iloc[bi]
            srcs, texts, alts = donor_part(b)
            outs = []
            for j, src in enumerate(srcs):
                out = str(CONV / f"{safe(s)}__{arm}_{lay}_{j}.wav")
                jobs.append({"src": src, "ref": refs[s]["ref"], "out": out})
                outs.append(out)
            layout, k = lay.split("_")
            rows.append({"prompt_id": f"{s}|{arm}|{lay}", "speaker": s, "lang": lang, "arm": arm, "layout": layout,
                         "k": int(k), "parts": outs, "converted": [True] * len(outs), "texts": texts,
                         "texts_alt": alts, "prompt_lang": b.lang, "donor": b.speaker, "donor_rank": rank})
            if layout == "nat":
                r0 = g.iloc[0]
                rows.append({"prompt_id": f"{s}|{arm}|mix_{k}", "speaker": s, "lang": lang, "arm": arm,
                             "layout": "mix", "k": int(k), "parts": [r0.clip_id] + outs,
                             "converted": [False] + [True] * len(outs), "texts": [r0.text] + texts,
                             "texts_alt": [r0.text_alt or r0.text] + alts, "prompt_lang": lang, "donor": b.speaker,
                             "donor_rank": rank})
    plan = pd.DataFrame(rows)
    plan.to_parquet(P / "plan.parquet", index=False)
    uniq = list({j["out"]: j for j in jobs}.values())
    for f in P.glob("vc_jobs_*.json"):
        f.unlink()
    parts = np.array_split(np.arange(len(uniq)), a.convert_parts)
    for k, idx in enumerate(parts):
        (P / f"vc_jobs_{k}.json").write_text(json.dumps([uniq[i] for i in idx]))
    msg = (f"arms {arms}: {plan.speaker.nunique()} speakers, {len(plan)} prompts "
           f"{plan.groupby(['arm', 'layout']).size().to_dict()}; {len(uniq)} conversions in {a.convert_parts} parts; "
           f"skipped: {stats}; nearest-donor centred ECAPA mean {np.mean(top1):.3f}; donor rank of nn picks "
           f"{plan[plan.arm == 'nn'].donor_rank.value_counts().sort_index().to_dict()}; rand picks' median rank "
           f"{plan[plan.arm == 'rand'].donor_rank.median() if 'rand' in arms else '-'}")
    print(msg)
    (P / "plan.txt").write_text(msg + "\n")


def stage_assemble(a):
    import soundfile as sf
    P, _, _ = paths(a.system)
    plan = pd.read_parquet(P / "plan.parquet")
    (P / "wav").mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for r in plan.itertuples():
        paths = [Path(p) if conv else wav_of(p) for p, conv in zip(r.parts, r.converted)]
        if not all(p.exists() for p in paths):
            missing += 1
            continue
        out = P / "wav" / f"{safe(r.prompt_id)}.wav"
        if not out.exists():
            parts = []
            for p in paths:
                parts += [load24(p), GAP]
            sf.write(out, np.concatenate(parts[:-1]), SR, subtype="PCM_16")
        rows.append({"prompt_id": r.prompt_id, "speaker": r.speaker, "lang": r.lang, "arm": r.arm,
                     "layout": r.layout, "k": r.k, "prompt_lang": r.prompt_lang, "wav": str(out),
                     "text": " ".join(str(t).strip() for t in r.texts),
                     "text_alt": " ".join(str(t).strip() for t in r.texts_alt),
                     "real_clip": None if r.layout in ("nat", "xl") else r.parts[0], "donor": r.donor,
                     "donor_rank": r.donor_rank})
    df = pd.DataFrame(rows)
    df.to_parquet(P / "prompts.parquet", index=False)
    msg = f"{len(df)} prompts assembled ({df.groupby(['arm', 'layout']).size().to_dict()}), {missing} skipped (parts missing)"
    print(msg)
    (P / "assemble.txt").write_text(msg + "\n")
    if missing > 0.01 * len(plan):
        sys.exit(f"FAIL: {missing} of {len(plan)} prompts have missing parts (> 1 %): resubmit the conversions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["reals", "export", "embed", "plan", "assemble"])
    S.add_system_argument(ap)
    ap.add_argument("--arms", default=None, help="default: nn,rand (final) | nn (voice_gain_baseline)")
    ap.add_argument("--convert-parts", "--convert_parts", type=int, default=S.CONVERT_PARTS)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=S.PROMPT_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    {"reals": stage_reals, "export": stage_export, "embed": stage_embed, "plan": stage_plan,
     "assemble": stage_assemble}[a.stage](a)
