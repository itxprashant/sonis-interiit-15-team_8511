"""Listening folder: the FINAL Part 2 system on Part 3 gold sentences, raw text vs Part 3-normalised text (the team,
2026-11-29). Inference only.

  python train/pilots/gold_listen.py build              (CPU) pick sentences + random enrollees -> outputs/gold_listen/items.json
  python train/pilots/gold_listen.py gen                (GPU, GEN_PART/GEN_PARTS) final system on raw and normalised text
  python train/pilots/gold_listen.py assemble           (CPU) -> <listen root>/part2_3_combined_listen/

Sentences: <test sentences>/gold_sentences.csv; per language pair, the 10 longest and 10 shortest by normalised length and 10
random others (seed 0). Language = the first part of `pair` (hi-en -> hi). Enrollee: one of the 12 v4b enrollees
4 enrollees (2 f + 2 m) of the 24-enrollee dev set drawn per sentence (seed 0) whose bank donor exists for that language. Final system = P_G_beta075_g
(GOP-loss OmniVoice, blend-back 0.75, guidance enrollment 3 / donor 0.5, trained Seed-VC donor, current bank);
same seed for the raw and the normalised version of a sentence.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT, safe, seed_for  # noqa: E402

GOLD = ROOT.parent / "gold_sentences.csv"
OUT = ROOT / "outputs" / "gold_listen"
import os  # noqa: E402
LISTEN = ROOT.parent / os.environ.get("LISTEN_NAME", "part2_3_combined_listen")   # team decision 2026-11-29 (LISTEN_NAME: another folder)
FINAL = "P_G_beta075_g_lf"        # 2026-11-29 18:00: final system + long-text phrase chunking (train/pilots/longform.py)
N = 20                            # team decision 2026-11-29: 20 longest / 20 shortest / 20 random per language
SPK = 4
ES = os.environ.get("EVALSET", "dev24")   # team decision 2026-11-29: enrollees from the 24-enrollee dev set, not the 12 main-set ones
GEN_1CALL = OUT / f"gen_{ES}"      # v1 (one call per text; listen copy archived in <listen root>/part2_3_combined_listen_archive/)
GEN_V2 = OUT / f"gen_{ES}_lf"      # v2 (long texts chunked, all chunks at speed 1.0; archived too)
# FROZEN = v2 (team decision, 2026-11-29 23:05): chunks <= 10 s, gen_{ES}_lf. v3 (gen_{ES}_lf2, code floor, archived) was worse.
# 2026-11-29 23:10: shorter-chunk test, LF_MAX_SEC=6 / 4 -> gen_{ES}_lf_6s / _4s; a clip whose split is identical to
# v2's is copied from v2 (identical computation).
MAX_SEC = float(os.environ.get("LF_MAX_SEC", "10"))
GEN = OUT / (f"gen_{ES}_lf" if MAX_SEC == 10 else f"gen_{ES}_lf_{MAX_SEC:g}s")
# 2026-11-30 round 3: GOLD_SYSTEM=<system> generates the long / digit comparison clips (normalised text only,
# train/pilots/skip_compare.clips) with another system into gen_<ES>_lf__<system>
if os.environ.get("FINAL_SYSTEM"):          # 2026-11-30: the main listening set with another system (e.g. P_J_lf)
    FINAL = os.environ["FINAL_SYSTEM"]
    GEN = OUT / f"gen_{ES}_lf__full__{FINAL}"
if os.environ.get("GOLD_SYSTEM"):
    FINAL = os.environ["GOLD_SYSTEM"]
    GEN = OUT / f"gen_{ES}_lf__{FINAL}"


def stage_build():
    d = pd.read_csv(GOLD, encoding="utf-8-sig")
    d = d[d.text.notna() & d.normalised.notna()].copy()
    d["tgt"] = d["pair"].astype(str).str.split("-").str[0]
    d["nlen"] = d.normalised.str.len()
    its = json.loads((ROOT / "outputs" / ES / "items.json").read_text())
    plan = json.loads((ROOT / "outputs" / ES / "psets" / "ours_new_nn" / "plan.json").read_text())
    enr = {}
    for it in its:
        enr.setdefault(it["speaker"], (it["enroll"], it["enroll_text"], it["src"], it["gender"]))
    rng = np.random.default_rng(0)
    out = []
    for tgt, g in d.groupby("tgt"):
        ok_spk = [s for s, (e, _, _, _) in sorted(enr.items()) if f"{Path(e).stem}_{tgt}" in plan]
        if not ok_spk:
            print(f"skip language {tgt}: no bank donor for any enrollee")
            continue
        g = g.sort_values("nlen")
        short = g.head(N)
        long_ = g.tail(N).iloc[::-1]
        rest = g.drop(short.index.union(long_.index))
        rand = rest.iloc[rng.permutation(len(rest))[:N]]
        fem = [s for s in ok_spk if enr[s][3].startswith("f")]
        mal = [s for s in ok_spk if enr[s][3].startswith("m")]
        for grp, sel in (("longest", long_), ("shortest", short), ("random", rand)):
            for i, r in enumerate(sel.itertuples()):
                # team decision 2026-11-29: 3-4 enrollees per sentence -> 4 distinct, 2 female + 2 male where available
                if len(fem) >= 2 and len(mal) >= 2:
                    spks = list(rng.choice(fem, 2, replace=False)) + list(rng.choice(mal, 2, replace=False))
                else:
                    spks = list(rng.choice(ok_spk, min(SPK, len(ok_spk)), replace=False))
                for s in spks:
                    e, et, el, _ = enr[s]
                    out.append({"key": f"{tgt}|{grp}|{i:02d}|{r.id}|{s}", "group": grp, "rank": i, "id": r.id,
                                "tgt": tgt, "pair": r.pair, "raw": r.text, "norm": r.normalised, "nlen": int(r.nlen),
                                "speaker": str(s), "enroll": e, "enroll_text": et, "enroll_lang": el})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"{len(out)} sentences: " + ", ".join(f"{t}: {sum(o['tgt'] == t for o in out)}" for t in sorted({o['tgt'] for o in out})))


def stage_gen():
    import soundfile as sf
    import torch
    from train.eval.eval_cbt import anchor_for, cfg, prompt_for
    from train.pilots.guide import load_model_beta
    from train.pilots.longform import SPW, long_generate, split_text
    its = json.loads((OUT / "items.json").read_text())
    part, parts = int(os.environ.get("GEN_PART", 0)), int(os.environ.get("GEN_PARTS", 1))
    GEN.mkdir(parents=True, exist_ok=True)
    jobs = []
    if os.environ.get("GOLD_SYSTEM"):
        from train.pilots.skip_compare import clips
        keep = {c["key"] for c in clips()}
        its = [it for it in its if it["key"] in keep]
        for it in its[part::parts]:
            if not (GEN / f"{safe(it['key'])}__norm.wav").exists():
                jobs.append((it, "norm"))
    for it in ([] if os.environ.get("GOLD_SYSTEM") else its[part::parts]):
        for v in ("raw", "norm"):
            dst = GEN / f"{safe(it['key'])}__{v}.wav"
            if dst.exists():
                continue
            old = GEN_V2 / f"{safe(it['key'])}__{v}.wav"
            if GEN != GEN_V2 and not os.environ.get("FINAL_SYSTEM") and \
                    split_text(it[v], MAX_SEC / SPW) == split_text(it[v], 10.0 / SPW) and old.exists():   # same split = v2
                shutil.copy2(old, dst)
                oc = GEN_V2 / f"{safe(it['key'])}__{v}.chunks.json"
                if oc.exists():
                    shutil.copy2(oc, GEN / oc.name)
                continue
            jobs.append((it, v))
    print(f"part {part}/{parts}: {len(jobs)} to generate (chunked)", flush=True)
    if not jobs:
        return
    s = cfg()["systems"][FINAL]
    inf = s["infer"]
    model = load_model_beta(s["ckpt"], float(s["lora_beta"]))
    model.eval()
    cache = {}

    def vcp(audio, text):
        if audio not in cache:
            cache[audio] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
        return cache[audio]
    for it, v in jobs:
        if inf.get("mode") == "joined":
            from train.pilots.joined_prompt import joined_prompt     # round-1 cut: each part <= 7.5 s
            ja, jt = joined_prompt(it)
            pe, pd_ = vcp(ja, jt), None
        else:
            apath, atext = anchor_for(FINAL, it)
            pe, pd_ = vcp(it["enroll"], it["enroll_text"]), vcp(apath, atext)
        wav, chunks = long_generate(model, it[v], it["tgt"], pe, pd_,
                                    inf, seed_for(it["key"]), max_sec=MAX_SEC)
        sf.write(GEN / f"{safe(it['key'])}__{v}.wav", wav, 24000)
        (GEN / f"{safe(it['key'])}__{v}.chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
        print(f"  {it['key']} {v}: {len(chunks)} chunks", flush=True)


def stage_assemble():
    its = json.loads((OUT / "items.json").read_text())
    miss = 0
    spk_of = {}
    for it in its:
        d = LISTEN / it["group"] / f"{it['tgt']}_{it['rank'] + 1:02d}__{safe(it['id'])}"
        d.mkdir(parents=True, exist_ok=True)
        p = f"{it['speaker']}__"
        shutil.copy2(it["enroll"], d / f"{p}1_enrollment_{it['enroll_lang']}.wav")
        for v, name in (("raw", "2_output_raw_text.wav"), ("norm", "3_output_normalised_text.wav")):
            src = GEN / f"{safe(it['key'])}__{v}.wav"
            if src.exists():
                shutil.copy2(src, d / f"{p}{name}")
            else:
                miss += 1
        spk_of.setdefault(d, (it, []))[1].append(f"{it['speaker']} (enrollment in {it['enroll_lang']})")
    for d, (it, spks) in spk_of.items():
        (d / "text.txt").write_text(f"raw text:\n{it['raw']}\n\nnormalised text:\n{it['norm']}\n\n"
                                    f"language: {it['tgt']} ({it['pair']}); gold id: {it['id']}\n"
                                    f"enrollees: {', '.join(spks)}\n")
    sysnote = ""
    if os.environ.get("FINAL_SYSTEM"):
        s = json.loads((ROOT / "train" / "pilots" / "systems_pilot.json").read_text())["systems"].get(FINAL, {})
        sysnote = f"SYSTEM {FINAL}: {s.get('label', '')}\n{s.get('infer', {}).get('prompt', '')}\n\n"
    (LISTEN / "README.txt").write_text(sysnote +
        "2026-11-30 (frozen recipe): texts longer than ~10 s are cut at full stops / commas into chunks of <= 10 s, each "
        "generated separately and joined with silences of 0.25 s after a full stop / 0.15 s after a comma / 0.075 s between "
        "words (team decision, 2026-11-30: halved; was 0.50 / 0.30 / 0.15 s, archived in part2_3_combined_listen_archive/); shorter texts are one call. Where each "
        "break falls (text and seconds in every clip) is at the end of each text.txt.\n"
        "Final Part 2 system (GOP-loss OmniVoice + adapter blend-back 0.75 + separate guidance; trained Seed-VC "
        "native donor from the current bank) on Part 3 gold sentences.\n"
        "One folder per sentence; for each of its 4 enrollees (2 female + 2 male, drawn with seed 0): "
        "<enrollee>__1_enrollment_<lang>.wav, <enrollee>__2_output_raw_text.wav, "
        "<enrollee>__3_output_normalised_text.wav; text.txt has both texts.\n"
        f"longest / shortest = the {N} longest / shortest sentences by normalised length per language; random = {N} "
        "others drawn with seed 0.\n")
    print(f"{len(spk_of)} sentence folders, {len(its)} enrollee rows in {LISTEN}; missing outputs: {miss}")


if __name__ == "__main__":
    {"build": stage_build, "gen": stage_gen, "assemble": stage_assemble}[sys.argv[1]]()
