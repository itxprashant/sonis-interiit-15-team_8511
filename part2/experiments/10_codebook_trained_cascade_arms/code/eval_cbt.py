"""Evaluation of part2_codebook_train: eval set v4b = v4 (360 hi/ta/en items) + 12 v4 enrollees x 30 held-out
Bhojpuri sentences (360 items); every system x every item; per-item details; listening files.

Stages (env in brackets; all resumable, finished items are skipped):
  build              [omni, CPU]  outputs/v4b/items.json. Bhojpuri sentences: 30 clips of the held-out dev speakers
                                  that are in the BASELINE manifest (human transcripts), 5-20 words, one per speaker,
                                  15 with a Latin-script English word and 15 without (seed 0), text not in any training
                                  manifest of either root. text = romanized (PS format), text_alt = all Devanagari.
  picks              [omni, GPU]  ECAPA of the 12 enrollments; per bank root (cbt, vg) x enrollee x target language:
                                  nearest (top-1) and random bank donor (centred ECAPA, guard, as training)
  prep  --pset P     [omni, CPU]  Seed-VC job list of prompt set P (each donor clip converted with the enrollment as
                                  reference, as part2_codebook)   -> outputs/v4b/psets/<P>/vc_jobs.json
  (convert)          [svc, GPU]   python pipeline/seedvc.py jobs .../vc_jobs.json [--checkpoint <ema>]
  mix   --pset P     [omni, CPU]  enrollment + 0.3 s + converted parts -> pvc_prompts.json
  gen   --system S   [omni, GPU]  OmniVoice (base or checkpoint), fp16, 32 steps, denoise, seed sha1("42|key");
                                  systems.json "infer": join (one joined prompt, default) or blend lambda
                                  (blend_listen.dual_generate: enrollment alone vs converted donor alone)
  score --system S   [omni, GPU]  Whisper-large-v3 CER (PS normalisation; Bhojpuri: Whisper forced to "hi", against
                                  the all-Devanagari text = cer, and the romanized text = cer_rom), MMS-LID p(target),
                                  WavLM-SV (PS metric) + ECAPA to the enrollment, UTMOSv2 (predicted MOS), leakage
                                  to the donor's native part (ecapa_nat, excess ecapa_nat_x)
  score_bho --system S [main, GPU] Bhojpuri items: Vaani-LID (P(Bhojpuri), s_hindi = P(Hindi)/(P(Hindi)+P(Bhojpuri))
                                  as Part 1) and indic-transcribe-core `bho` CER (Part 1's ASR, 10 beams) vs Devanagari
  table              [omni, CPU]  results/eval_v4b/{means.csv, paired.csv, voice_gain.csv, table.md}
  listen             [omni, CPU]  results/listen/ (5 items per direction x 12 directions)
Systems and prompt sets: train/eval/systems.json (checkpoint paths filled in when training ends).
Predicted metrics only: no human listening test.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import GAP, ROOT, SR, cer, load24, safe, seed_for, sha  # noqa: E402
from train.paths import R1_ROOT  # noqa: E402

EVALSET = os.environ.get("EVALSET", "v4b")          # pilots (2026-11-29): "dev24" = the 24-enrollee tuning set
OUT = ROOT / "outputs" / EVALSET
RES = ROOT / "results" / f"eval_{EVALSET}"
LISTEN = ROOT / "results" / "listen"
V4 = R1_ROOT / "assets" / "v4" / "items.json"
V4_MIX = R1_ROOT / "outputs" / "v4" / "pvc_prompts" / "pvc_prompts.json"     # IndicTTS-artist donor (hi/ta/en)
SYSTEMS = Path(os.environ.get("P2C_SYSTEMS", Path(__file__).resolve().parent / "systems.json"))
ISO3 = {"hi": "hin", "ta": "tam", "en": "eng", "bho": "bho"}
LANGS = ["hi", "ta", "en", "bho"]
N_BHO, SEED = 30, 0


def hkey(s):
    return int(sha(s)[:12], 16)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cfg():
    return json.loads(SYSTEMS.read_text())


def items():
    return json.loads((OUT / "items.json").read_text())


# ---------------------------------------------------------------- build
def stage_build(a):
    import re
    v4 = json.loads(V4.read_text())
    for it in v4:
        it["text_alt"] = ""
    cbt, vg = ROOT / "cache" / "train_cbt", ROOT / "cache" / "train_vg"
    dev = pd.read_parquet(cbt / "manifests" / "dev_all.parquet")
    base_ids = set(pd.read_parquet(vg / "census" / "bho.parquet").pair_id)
    seen = set()
    for r in (cbt, vg):
        for f in ("omni.parquet", "vc_bho.parquet"):
            d = pd.read_parquet(r / "manifests" / f)
            seen |= set(d.text) | set(d.text_alt)
    d = dev[dev.pair_id.isin(base_ids) & ~dev.text.isin(seen)].copy()
    d["nw"] = d.text.str.split().str.len()
    d = d[d.nw.between(5, 20)]
    d["latin"] = d.text.str.contains(r"[A-Za-z]")
    d["h"] = [hkey(f"{SEED}|bho_sent|{c}") for c in d.clip_id]
    d = d.sort_values("h").groupby("speaker").head(1)
    pick = pd.concat([d[d.latin].head(N_BHO // 2), d[~d.latin].head(N_BHO - N_BHO // 2)])
    if len(pick) < N_BHO:
        sys.exit(f"FAIL: only {len(pick)} Bhojpuri sentences ({d.latin.sum()} with Latin, {(~d.latin).sum()} without)")
    enr = {}
    for it in v4:
        enr.setdefault(it["speaker"], it)
    bho = []
    for spk, e in enr.items():
        for j, r in enumerate(pick.sort_values("clip_id").itertuples()):
            bho.append({"key": f"{spk}|{e['src']}>bho|{j:02d}", "speaker": spk, "gender": e["gender"], "src": e["src"],
                        "tgt": "bho", "dgroup": f"{e['src']}→bho", "text": r.text, "text_alt": r.text_alt or r.text,
                        "ref_path": None, "enroll": e["enroll"], "enroll_text": e["enroll_text"],
                        "sent_clip": r.clip_id, "sent_latin": bool(r.latin)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(v4 + bho, ensure_ascii=False, indent=1))
    pick[["clip_id", "speaker", "text", "text_alt", "duration", "latin"]].to_csv(OUT / "bho_sentences.csv", index=False)
    print(f"v4b: {len(v4)} v4 + {len(bho)} Bhojpuri items; Bhojpuri sentences {len(pick)} "
          f"({pick.latin.sum()} with a Latin word), words {pick.nw.min()}-{pick.nw.max()}")


# ---------------------------------------------------------------- picks
def stage_picks(a):
    import torch
    from common import load16
    from scoring.models import Speaker
    its = items()
    enr = {}
    for it in its:
        enr.setdefault(it["enroll"], {"enroll": it["enroll"], "stem": Path(it["enroll"]).stem, "src": it["src"],
                                      "g": it["gender"][0], "enroll_text": it["enroll_text"]})
    spk = Speaker()
    emb = {}
    for p in enr:
        x = torch.tensor(load16(p))[None].to("cuda")
        with torch.inference_mode():
            emb[p] = torch.nn.functional.normalize(spk.ecapa.encode_batch(x).squeeze(), dim=-1).cpu().numpy()
    for root in ("cbt", "vg"):
        B = ROOT / "cache" / f"train_{root}" / "bank"
        bank = pd.read_parquet(B / "bank.parquet")
        bemb = np.load(B / "emb_ecapa.npy")
        meta = json.loads((B / "means.json").read_text())
        mu = {k: np.asarray(v, np.float32) for k, v in meta["means"].items()}
        picks, lines = {}, []
        for p, e in enr.items():
            q = unit(emb[p] - mu[e["src"]])
            for tgt in LANGS:
                idx = np.where((bank.lang == tgt).values & (bank.gender == e["g"]).values)[0]
                sc = unit(bemb[idx] - mu[tgt]) @ q
                keep = sc < meta["guard"][tgt]
                idx, sc = idx[keep], sc[keep]
                o = np.argsort(-sc)
                idx, sc = idx[o], sc[o]
                ri = hkey(f"42|cb_rand|{e['stem']}|{tgt}") % len(idx)
                pk = {}
                for name, i, s, rank in (("nn", idx[0], sc[0], 1), ("rand", idx[ri], sc[ri], ri + 1)):
                    b = bank.iloc[i]
                    pk[name] = {"speaker": b.speaker, "score": float(s), "rank": int(rank), "clips": list(b.clips),
                                "texts": list(b.texts), "raw": b.raw, "dataset": b.dataset}
                picks[f"{e['stem']}_{tgt}"] = {**e, "tgt": tgt, **pk}
                lines.append(f"{e['stem']} -> {tgt}: nn {pk['nn']['speaker']} {pk['nn']['score']:.3f}; rand rank "
                             f"{pk['rand']['rank']} {pk['rand']['score']:.3f}; {len(idx)} candidates")
        (OUT / f"picks_{root}.json").write_text(json.dumps(picks, ensure_ascii=False, indent=1))
        (OUT / f"picks_{root}.txt").write_text("\n".join(lines) + "\n")
        print(f"{root}: {len(picks)} picks; nn score mean {np.mean([v['nn']['score'] for v in picks.values()]):.3f}")


# ---------------------------------------------------------------- prompt sets
def pset_dir(name):
    return OUT / "psets" / name


def stage_prep(a):
    from train.data.build_prompts_cb import wav_of
    ps = cfg()["psets"][a.pset]
    picks = json.loads((OUT / f"picks_{ps['bank']}.json").read_text())
    d = pset_dir(a.pset)
    (d / "clips").mkdir(parents=True, exist_ok=True)
    jobs, plan = [], {}
    for key, p in picks.items():
        dn = p[ps["picker"]]
        outs = []
        for k, cid in enumerate(dn["clips"]):
            out = str(d / "clips" / f"{key}__{k}.wav")
            jobs.append({"src": str(wav_of(cid)), "ref": p["enroll"], "out": out})
            outs.append(out)
        plan[key] = {"enroll": p["enroll"], "enroll_text": p["enroll_text"], "converted": outs, "texts": dn["texts"],
                     "native_path": dn["raw"], "donor": dn["speaker"], "donor_rank": dn["rank"],
                     "donor_score": dn["score"], "mix": str(d / f"{key}_mix.wav")}
    (d / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    print(f"{a.pset}: {len(plan)} prompts, {len(jobs)} conversions; converter {ps['converter']}")


def stage_mix(a):
    import soundfile as sf
    d = pset_dir(a.pset)
    plan = json.loads((d / "plan.json").read_text())
    prompts, miss = {}, 0
    for key, p in plan.items():
        if not all(Path(x).exists() for x in p["converted"]):
            miss += 1
            continue
        parts = []
        for x in p["converted"]:
            parts += [load24(x), GAP]
        sf.write(p["mix"], np.concatenate([load24(p["enroll"]), GAP] + parts[:-1]), SR, subtype="PCM_16")
        prompts[key] = {"mix": p["mix"], "mix_text": p["enroll_text"] + " " + " ".join(t.strip() for t in p["texts"]),
                        "native_path": p["native_path"], "donor": p["donor"], "donor_rank": p["donor_rank"],
                        "donor_score": p["donor_score"], "converted": p["converted"]}
    (d / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    print(f"{a.pset}: {len(prompts)} prompts written, {miss} missing conversions")
    if miss:
        sys.exit("FAIL: conversions missing")


def prompt_for(system, it, cache={}):
    """(audio, text, native_path, donor) of the item's prompt for a system."""
    s = cfg()["systems"][system]
    pset = s["pset"] if isinstance(s["pset"], str) else s["pset"].get(it["tgt"], s["pset"]["default"])
    key = f"{Path(it['enroll']).stem}_{it['tgt']}"
    if pset == "zs":
        return it["enroll"], it["enroll_text"], None, None
    if pset not in cache:
        cache[pset] = json.loads((V4_MIX if pset == "indictts" else pset_dir(pset) / "pvc_prompts.json").read_text())
    p = cache[pset][key]
    return p["mix"], p["mix_text"], p.get("native_path"), p.get("donor") or p.get("artist")


def anchor_for(system, it):
    """(wav, text) of the converted-donor prompt ALONE (no enrollment) for blend inference: the item's converted
    parts joined with 0.3 s gaps, as blend_listen.py's anchor."""
    import soundfile as sf
    s = cfg()["systems"][system]
    pset = s["pset"] if isinstance(s["pset"], str) else s["pset"].get(it["tgt"], s["pset"]["default"])
    key = f"{Path(it['enroll']).stem}_{it['tgt']}"
    p = json.loads((pset_dir(pset) / "plan.json").read_text())[key]
    out = pset_dir(pset) / "anchors" / f"{key}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        parts = []
        for x in p["converted"]:
            parts += [load24(x), GAP]
        sf.write(out, np.concatenate(parts[:-1]), SR, subtype="PCM_16")
    return str(out), " ".join(t.strip() for t in p["texts"])


def infer_of(system):
    """{"mode": "join"} (one prompt: enrollment + 0.3 s + converted donor) or {"mode": "blend", "lam": l}
    (dual-reference guidance, enrollment alone vs converted donor alone; team 2026-11-28: lambda 0.5)."""
    return cfg()["systems"][system].get("infer", {"mode": "join"})


# ---------------------------------------------------------------- generate / score
def gen_dir(system):
    return OUT / "gen" / system


def stage_gen(a):
    import soundfile as sf
    import torch
    from train.omnivoice.eval_omni import load_model
    s = cfg()["systems"][a.system]
    its = [it for it in items() if it["tgt"] in s.get("langs", LANGS)]
    part, parts = int(os.environ.get("GEN_PART", 0)), int(os.environ.get("GEN_PARTS", 1))   # split over GPUs
    its = its[part::parts]
    nbest = int(s.get("nbest", 1))                     # pilot C: candidates -> gen/<system>__cands/<key>__<j>.wav
    out = gen_dir(a.system) if nbest == 1 else OUT / "gen" / f"{a.system}__cands"
    out.mkdir(parents=True, exist_ok=True)
    names = [""] if nbest == 1 else [f"__{j}" for j in range(nbest)]
    todo = [(it, nm) for it in its for nm in names if not (out / f"{safe(it['key'])}{nm}.wav").exists()]
    print(f"{a.system}: {len(todo)} of {len(its) * len(names)} to generate (part {part}/{parts}); checkpoint "
          f"{s.get('ckpt') or 'base'}; lora_beta {s.get('lora_beta')}", flush=True)
    if not todo:
        return
    inf = infer_of(a.system)
    print(f"  inference {inf}", flush=True)
    if s.get("lora_beta") is not None:                 # pilot B: adapter blend-back
        from train.pilots.guide import load_model_beta
        model = load_model_beta(s.get("ckpt") or "", float(s["lora_beta"]))
    else:
        model = load_model(s.get("ckpt") or "")
    model.eval()
    cache = {}

    def vcp(audio, text):
        if audio not in cache:
            cache[audio] = model.create_voice_clone_prompt(ref_audio=audio, ref_text=text)
        return cache[audio]
    for i, (it, nm) in enumerate(todo):
        torch.manual_seed(seed_for(it["key"]) + (int(nm[2:]) if nm else 0))
        if inf["mode"] == "guide4":                    # pilot A: separate guidance per reference
            from train.pilots.guide import quad_generate
            apath, atext = anchor_for(a.system, it)
            if s.get("longform"):                      # 2026-11-29: texts over ~10 s -> phrase chunks (train/pilots/longform.py)
                from train.pilots.longform import long_generate
                wav, _ = long_generate(model, it["text"], it["tgt"], vcp(it["enroll"], it["enroll_text"]),
                                       vcp(apath, atext) if float(inf["w_donor"]) else None, inf,
                                       seed_for(it["key"]) + (int(nm[2:]) if nm else 0))
            else:
                with torch.inference_mode():
                    wav = quad_generate(model, it["text"], it["tgt"], vcp(it["enroll"], it["enroll_text"]),
                                        vcp(apath, atext) if float(inf["w_donor"]) else None,
                                        float(inf["w_text"]), float(inf["w_voice"]), float(inf["w_donor"]),
                                        float(inf.get("donor_frac", 1.0)))
        elif inf["mode"] == "blend":
            from train.eval.blend_listen import dual_generate
            apath, atext = anchor_for(a.system, it)
            with torch.inference_mode():
                wav = dual_generate(model, it["text"], it["tgt"], vcp(it["enroll"], it["enroll_text"]),
                                    vcp(apath, atext), float(inf["lam"]))
        else:
            audio, text, _, _ = prompt_for(a.system, it)
            wav = model.generate(text=it["text"], language=it["tgt"], voice_clone_prompt=vcp(audio, text),
                                 denoise=True, num_step=32)[0]
        sf.write(out / f"{safe(it['key'])}{nm}.wav", np.asarray(wav, dtype=np.float32).squeeze(), SR)
        if (i + 1) % 60 == 0:
            print(f"  {i + 1}/{len(todo)}", flush=True)


def stage_score(a):
    import soundfile as sf
    import torch
    from scoring.models import LID, Speaker, Whisper
    s = cfg()["systems"][a.system]
    its = [it for it in items() if it["tgt"] in s.get("langs", LANGS)]
    part, parts = int(os.environ.get("SCORE_PART", 0)), int(os.environ.get("SCORE_PARTS", 1))   # shards (2026-11-29)
    its = its[part::parts]
    rows = []
    asr, lid = Whisper(), LID()
    for it in its:
        path = gen_dir(a.system) / f"{safe(it['key'])}.wav"
        _, _, native, donor = prompt_for(a.system, it)
        hyp = asr(path, "hi" if it["tgt"] == "bho" else it["tgt"])
        pr = lid(path)
        lab = lid.label.get(ISO3[it["tgt"]])
        ref = it["text_alt"] if it["tgt"] == "bho" else it["text"]
        rows.append({"system": a.system, "key": it["key"], "speaker": it["speaker"], "src": it["src"],
                     "tgt": it["tgt"], "dgroup": it["dgroup"], "cer": cer(ref, hyp),
                     "cer_rom": cer(it["text"], hyp) if it["tgt"] == "bho" else np.nan,
                     "lid_tgt": pr[lab].item() if lab is not None else np.nan,
                     "lid_hin": pr[lid.label["hin"]].item(), "dur": sf.info(str(path)).duration,
                     "donor": donor, "native_path": native, "enroll": it["enroll"], "hyp": hyp, "text": it["text"],
                     "path": str(path), "sent_latin": it.get("sent_latin")})
    del asr, lid
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        r["ecapa"], r["sim"] = spk.sim(r["path"], r["enroll"])
        if r["native_path"]:
            r["ecapa_nat"], r["sim_nat"] = spk.sim(r["path"], r["native_path"])
            enr_nat = spk.sim(r["enroll"], r["native_path"])
            r["ecapa_nat_x"], r["sim_nat_x"] = r["ecapa_nat"] - enr_nat[0], r["sim_nat"] - enr_nat[1]
    del spk
    torch.cuda.empty_cache()
    from scoring.utmos import UTMOS
    ut = UTMOS()
    for r in rows:
        r["utmos"] = ut(r["path"])
    RES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out = RES / (f"details_{a.system}.csv" if parts == 1 else f"details_{a.system}.part{part}of{parts}.csv")
    df.to_csv(out, index=False)
    print(df.groupby("tgt")[["cer", "sim", "ecapa", "lid_tgt", "utmos"]].mean().round(4).to_string(), flush=True)


def stage_merge(a):
    """Join the score shards details_<S>.part<k>of<N>.csv into details_<S>.csv (items in the eval set's order)."""
    fs = sorted(RES.glob(f"details_{a.system}.part*of*.csv"))
    n = int(fs[0].stem.split("of")[-1]) if fs else 0
    if len(fs) != n or n == 0:
        sys.exit(f"FAIL: {len(fs)} of {n} shards for {a.system}")
    df = pd.concat([pd.read_csv(f) for f in fs])
    order = {it["key"]: i for i, it in enumerate(items())}
    df = df.sort_values("key", key=lambda k: k.map(order)).reset_index(drop=True)
    df.to_csv(RES / f"details_{a.system}.csv", index=False)
    print(f"merged {len(fs)} shards -> {len(df)} rows")


def stage_score_bho(a):
    """Conda main + Part_1_Final's own loaders: Vaani-LID on Bhojpuri items; Indic-ASR CER on hi / ta / bho
    (itr_cer). --details <csv> runs on any details CSV (e.g. a listening set) instead of an eval system."""
    det = Path(a.details) if a.details else RES / f"details_{a.system}.csv"
    df = pd.read_csv(det)
    out = vaani_lid(df[df.tgt == "bho"])
    itr_cer(df)
    df = df.drop(columns=[c for c in ("vlid_bho", "vlid_s_hindi") if c in df])
    if out:
        df = df.merge(pd.DataFrame.from_dict(out, orient="index").rename_axis("path").reset_index(), on="path",
                      how="left")
    from train.eval.detio import merge_columns     # other jobs may be writing other columns of this file
    cols = [c for c in ("itr_hyp", "cer_itr", "cer_main", "vlid_bho", "vlid_s_hindi") if c in df]
    df = merge_columns(det, df, on="path", cols=cols)
    g = ["system", "tgt"] if "system" in df else ["tgt"]
    print(df.groupby(g)[["cer", "cer_itr", "cer_main", "sim"]].mean().round(4).to_string())


def vaani_lid(b):
    """Vaani-LID (Part 1's loader) on Bhojpuri rows: P(Bhojpuri), s_hindi = P(Hindi)/(P(Hindi)+P(Bhojpuri))."""
    import torch
    sys.path.insert(0, str(ROOT.parents[0] / "Part_1_Final" / "scripts"))
    from part1 import config as C
    from part1.lid import hindi_score, load_16k, load_model
    if b.empty:
        return {}
    b = b.drop_duplicates("path")
    model, fe = load_model()
    model = model.cuda()
    id2 = {int(i): n for i, n in model.config.id2label.items()}
    col = {n: i for i, n in id2.items()}
    out = {}
    for s in range(0, len(b), C.LID_BATCH):
        batch = b.iloc[s:s + C.LID_BATCH]
        feats = fe([load_16k(p) for p in batch.path], sampling_rate=16000, return_tensors="pt").input_features.cuda()
        with torch.inference_mode():
            prob = model(input_features=feats).logits.float().softmax(-1).cpu().numpy()
        for k, pr in zip(batch.path, prob):
            rec = {f"p_{n}": float(pr[col[n]]) for n in ("Bhojpuri", "Hindi")}
            out[k] = {"vlid_bho": rec["p_Bhojpuri"], "vlid_s_hindi": hindi_score(rec, "Bhojpuri")}
    del model
    torch.cuda.empty_cache()
    return out


def itr_cer(df):
    """Team, 2026-11-28: CER also from Indic ASRs, BESIDE Whisper (the PS's fixed tool, kept as `cer`):
    hi / ta -> indic-transcribe-flex, bho -> indic-transcribe-core (both via Part_1_Final's CanaryBeamASR: 10 beams,
    highest raw log-prob, native script), en -> Whisper. cer_itr = the Indic-ASR CER (NaN for en);
    cer_main = cer_itr for hi / ta / bho, Whisper cer for en. Reference: text (hi / ta), all-Devanagari text_alt (bho).
    Modifies df in place (columns itr_hyp, cer_itr, cer_main)."""
    import torch
    sys.path.insert(0, str(ROOT.parents[0] / "Part_1_Final" / "scripts"))
    from part1.asr import CanaryBeamASR
    from common import MODELS
    by = {it["key"]: it for it in items()}
    df["itr_hyp"], df["cer_itr"] = "", np.nan
    for model, langs in (("indic-transcribe-flex", ("hi", "ta")), ("indic-transcribe-core", ("bho",))):
        sel = df.index[df.tgt.isin(langs)]
        if not len(sel):
            continue
        asr = CanaryBeamASR(MODELS / model)
        for i in sel:
            r = df.loc[i]
            it = by[r.key]
            h = asr.transcribe(r.path, r.tgt)["hypothesis"]
            df.at[i, "itr_hyp"] = h
            df.at[i, "cer_itr"] = cer(it["text_alt"] if r.tgt == "bho" else it["text"], h)
        del asr
        torch.cuda.empty_cache()
    df["cer_main"] = np.where(df.tgt == "en", df["cer"], df["cer_itr"])
    return df


# ---------------------------------------------------------------- tables
METRICS = ["sim", "ecapa", "cer", "cer_main", "cer_rom", "cer_itr", "lid_tgt", "vlid_bho", "vlid_s_hindi", "utmos", "ecapa_nat",
           "ecapa_nat_x", "p4_naturalness", "p4_speaker_similarity", "p4_pronunciation"]
HIGHER = {"sim", "ecapa", "lid_tgt", "vlid_bho", "utmos"}


def ps_bootstrap(diff_by_key, measure, seed=0, reps=1000):
    """PS Appendix A: items sorted by ID (UTF-8 bytes), draw j of replicate r = sha256('seed|bootstrap|measure|r|j')
    mod n; CI = sorted replicate means at zero-based positions 24 and 974."""
    keys = sorted(diff_by_key, key=lambda k: k.encode("utf-8"))
    x = np.array([diff_by_key[k] for k in keys], float)
    n = len(x)
    reps_v = []
    for r in range(1, reps + 1):
        idx = [int(hashlib.sha256(f"{seed}|bootstrap|{measure}|{r}|{j}".encode()).hexdigest(), 16) % n
               for j in range(n)]
        reps_v.append(x[idx].mean())
    reps_v.sort()
    return float(x.mean()), float(reps_v[24]), float(reps_v[974]), n


def stage_table(a):
    c = cfg()
    det = {s: pd.read_csv(RES / f"details_{s}.csv") for s in c["systems"] if (RES / f"details_{s}.csv").exists()}
    rows = []
    for s, d in det.items():
        for tgt in LANGS + ["all"]:
            t = d if tgt == "all" else d[d.tgt == tgt]
            if t.empty:
                continue
            rows.append({"system": s, "label": c["systems"][s]["label"], "tgt": tgt, "n": len(t),
                         **{m: t[m].mean() for m in METRICS if m in t}})
    means = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    means.to_csv(RES / "means.csv", index=False)
    pair_rows = []
    for a_s, b_s, why in c["comparisons"]:
        if a_s not in det or b_s not in det:
            continue
        A, B = det[a_s].set_index("key"), det[b_s].set_index("key")
        k = A.index.intersection(B.index)
        for tgt in LANGS + ["all"]:
            kk = k if tgt == "all" else k[A.loc[k, "tgt"] == tgt]
            for m in ["sim", "ecapa", "cer", "cer_main", "utmos", "lid_tgt", "vlid_bho", "cer_itr", "p4_naturalness",
                      "p4_speaker_similarity", "p4_pronunciation"]:
                if m not in A or m not in B:
                    continue
                dd = (A.loc[kk, m] - B.loc[kk, m]).dropna()
                if len(dd) < 5:
                    continue
                mu, lo, hi, n = ps_bootstrap(dd.to_dict(), f"{why}/{m}/{tgt}")
                pair_rows.append({"a": a_s, "b": b_s, "comparison": why, "tgt": tgt, "metric": m, "n": n,
                                  "diff": mu, "lo": lo, "hi": hi})
    paired = pd.DataFrame(pair_rows)
    paired.to_csv(RES / "paired.csv", index=False)
    # voice gain (PS Part 1): our system vs the voice-gain baseline on the Bhojpuri items, key part1_voice
    vg = []
    ours, base = c["voice_gain"]
    if ours in det and base in det:
        A, B = det[ours].set_index("key"), det[base].set_index("key")
        k = A.index[A.tgt == "bho"].intersection(B.index)
        for m in ["sim", "ecapa", "cer", "cer_main", "cer_rom", "cer_itr", "vlid_bho", "vlid_s_hindi", "utmos", "lid_tgt"]:
            if m in A and m in B:
                dd = (A.loc[k, m] - B.loc[k, m]).dropna()
                mu, lo, hi, n = ps_bootstrap(dd.to_dict(), "part1_voice")
                vg.append({"metric": m, "ours": A.loc[k, m].mean(), "baseline": B.loc[k, m].mean(), "diff": mu,
                           "lo": lo, "hi": hi, "n": n})
        fail = lambda d: ((d.loc[k, "cer"] > 0.5)).mean()  # noqa: E731
        vg.append({"metric": "share CER > 0.5", "ours": fail(A), "baseline": fail(B), "diff": fail(A) - fail(B),
                   "lo": np.nan, "hi": np.nan, "n": len(k)})
    pd.DataFrame(vg).to_csv(RES / "voice_gain.csv", index=False)
    print(means.round(4).to_string(index=False))
    print(paired[paired.tgt == "all"].round(4).to_string(index=False))
    print(pd.DataFrame(vg).round(4).to_string(index=False))


# ---------------------------------------------------------------- listening files
NICE = {"S0_zs": "zeroshot_omnivoice_no_cascade", "S1_indictts": "untrained_cascade_indictts_donor_join",
        "S2_cb_base": "untrained_cascade_codebook_join", "S2b_cb_base_blend": "untrained_cascade_codebook_blend",
        "S3_svc_new": "untrained_omnivoice_new_seedvc_codebook_blend",
        "S10_r1_full": "round1_trained_cascade_join", "S8_nov11": "round1_bhojpuri_trained_cascade_join",
        "S4_rand_rand": "trained_Arand_random_donor_blend", "S5_rand_nn": "trained_Arand_codebook_blend",
        "S6_nn_rand": "trained_Ann_random_donor_blend", "S7_nn_nn": "trained_Ann_codebook_blend_PROPOSED",
        "S7j_nn_nn_join": "trained_Ann_codebook_join", "S9_gop_nn": "trained_Agop_codebook_blend",
        "VG": "voicegain_baseline_trained_codebook_blend"}
N_LISTEN = 15                                  # items per enrollment -> target direction (team, 2026-11-28: 5 -> 15)


def _score_line(r, tgt):
    """Hindi / Tamil: our Part 4 metrics; Bhojpuri / English: the PS metrics (team, 2026-11-28); + main-ASR CER."""
    def g(k, fmt="{:.3f}"):
        v = r.get(k) if r is not None else None
        return "-" if v is None or pd.isna(v) else fmt.format(v)
    if r is None:
        return "not scored yet"
    if tgt in ("hi", "ta"):
        out = (f"Part4 naturalness {g('p4_naturalness')} | Part4 speaker-sim {g('p4_speaker_similarity')} | "
               f"Part4 GOP {g('p4_pronunciation')}")
    else:
        out = f"WavLM-SV {g('sim')} | Whisper CER {g('cer')}"
    out += f" | main-ASR CER {g('cer_main')} | UTMOSv2 {g('utmos', '{:.2f}')}"
    if tgt == "bho":
        out += f" | Vaani-LID P(bho) {g('vlid_bho', '{:.2f}')}"
    return out


LISTEN_FINAL = ROOT / "results" / "listen_final"
# team, 2026-11-28: listen_final holds only the necessary systems (no donor clip); VG only on Bhojpuri items (it
# differs from ours only in its Bhojpuri training data)
FINAL_SYSTEMS = ["S0_zs", "S10_r1_full", "S3_svc_new", "S7_nn_nn", "S9_gop_nn", "VG"]   # S3 added (team 2026-11-28): trained Seed-VC, untrained OmniVoice
FINAL_BHO_ONLY = {"VG"}


def stage_listen(a):
    """Writes results/listen (every listen system + donor clip) AND results/listen_final (FINAL_SYSTEMS only)."""
    c = cfg()
    build_listen(LISTEN, c["listen_systems"], with_donor=True, bho_only=set())
    build_listen(LISTEN_FINAL, FINAL_SYSTEMS, with_donor=False, bho_only=FINAL_BHO_ONLY)


def build_listen(LISTEN, systems, with_donor, bho_only):
    """<root>/<src>-<tgt>/<enrollee>__<src>-to-<tgt>__sentence<NN>/ (team's layout), N_LISTEN items per direction,
    every given system that has audio; re-runnable as systems finish (adds their files)."""
    import html
    c = cfg()
    its = items()
    sysl = [s for s in systems if gen_dir(s).exists()]
    det = {s: pd.read_csv(RES / f"details_{s}.csv").set_index("key") for s in sysl
           if (RES / f"details_{s}.csv").exists()}
    chosen = []
    for dg in sorted({it["dgroup"] for it in its}):
        g = sorted([it for it in its if it["dgroup"] == dg], key=lambda it: hkey(f"listen|{it['key']}"))
        chosen += g[:N_LISTEN]
    LISTEN.mkdir(parents=True, exist_ok=True)
    rows_html = []
    for it in chosen:
        spk, _, num = it["key"].split("|")
        rel = f"{it['src']}-{it['tgt']}/{spk}__{it['src']}-to-{it['tgt']}__sentence{num}"
        d = LISTEN / rel
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["enroll"], d / "00_enrollment.wav")
        lines = [f"direction: {it['dgroup']}", f"sentence: {it['text']}",
                 f"sentence (alt script): {it.get('text_alt') or '-'}", "", "00_enrollment.wav: the enrollment clip"]
        cells = [f"<td><audio controls src='{rel}/00_enrollment.wav'></audio></td>"]
        _, _, native, donor = prompt_for(c["listen_prompt_ref"], it) if Path(
            pset_dir(c["systems"][c["listen_prompt_ref"]]["pset"]) / "pvc_prompts.json").exists() else (0, 0, None, None)
        if with_donor and native and Path(native).exists():
            shutil.copy2(native, d / "01_codebook_donor_native.wav")
            lines.append(f"01_codebook_donor_native.wav: retrieved bank donor {donor}, before conversion")
        for j, s in enumerate(sysl):
            src = gen_dir(s) / f"{safe(it['key'])}.wav"
            if not src.exists() or (s in bho_only and it["tgt"] != "bho"):
                if s in bho_only:
                    cells.append("<td></td>")
                continue
            name = f"{j + (2 if with_donor else 1):02d}_{NICE.get(s, s)}.wav"
            shutil.copy2(src, d / name)
            r = det[s].loc[it["key"]] if s in det and it["key"] in det[s].index else None
            sc = _score_line(r, it["tgt"])
            hyp = ""
            if r is not None:
                ih = r.get("itr_hyp")
                hyp = ih if it["tgt"] != "en" and isinstance(ih, str) else str(r.get("hyp", ""))
            lines.append(f"{name}: {c['systems'][s]['label']}\n    [{sc}]\n    main-ASR transcript: {hyp}")
            cells.append(f"<td><audio controls src='{rel}/{name}'></audio><br><small>{html.escape(sc)}</small></td>")
        (d / "text.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows_html.append(f"<tr><td>{html.escape(rel)}<br><small>{html.escape(it['text'])}</small></td>"
                         + "".join(cells) + "</tr>")
    head = "".join(f"<th>{html.escape(NICE.get(s, s))}</th>" for s in sysl)
    page = ("<!doctype html><meta charset='utf-8'><title>Codebook training listening</title><style>body{font-family:"
            "sans-serif;margin:16px}td,th{border:1px solid #ccc;padding:4px;vertical-align:top}audio{width:200px}"
            "</style><h1>part2_codebook_train: listening set</h1><p>Predicted metrics only; no human listening test has "
            f"been run. {N_LISTEN} items per enrollment -> target direction. Hindi/Tamil: Part 4 metrics; "
            "Bhojpuri/English: PS metrics.</p><table><tr><th>item</th><th>enrollment</th>" + head + "</tr>"
            + "".join(rows_html) + "</table>")
    (LISTEN / "index.html").write_text(page, encoding="utf-8")
    print(f"listening set: {len(chosen)} items x {len(sysl)} systems ({', '.join(sysl)}) -> {LISTEN}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["merge", "build", "picks", "prep", "mix", "gen", "score", "score_bho", "table", "listen"])
    ap.add_argument("--pset")
    ap.add_argument("--system")
    ap.add_argument("--details", help="score_bho: any details CSV instead of an eval system")
    a = ap.parse_args()
    {"merge": stage_merge, "build": stage_build, "picks": stage_picks, "prep": stage_prep, "mix": stage_mix, "gen": stage_gen,
     "score": stage_score, "score_bho": stage_score_bho, "table": stage_table, "listen": stage_listen}[a.stage](a)
