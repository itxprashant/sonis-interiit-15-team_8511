"""Language-contrastive guidance (lcg.py) on the rung 2 items: 120 v3 items with Hindi or Tamil targets.

A config is <prompt>:<λ>:<contrast>
  prompt    zs  = the enrollment (zero-shot);  mix = pvc_mix (enrollment, 0.3 s, converted native clips)
  λ         LCG strength; 0 runs OmniVoice unchanged
  contrast  src = the enrollment's language tag (en, bn or gu);  none = the "None" tag
Texts, seeds (sha1("42|key")) and OmniVoice settings are rung 2's, so λ = 0 repeats the L4 systems.

Stages (env from jobs/env.sh; a job runner runs them in order), outputs in OUTPUTS/lcg/:
  prompts     omni  Seed-VC jobs for the 12 pvc_mix prompts (native clips from pipeline/native_refs.py)
  (pipeline/seedvc.py jobs, svc env)
  mix         omni  join each enrollment with its converted clips
  selftest    omni  guidance arithmetic; λ > 0 with contrast = target tag must reproduce λ = 0; timing
  gen CFG     omni  generate the 120 items
  score CFG   omni  Whisper-large-v3 CER, MMS-LID language posteriors; ECAPA and WavLM via pair_sim.py
  report      omni  means, paired bootstrap against λ = 0, λ = 0 against the L4, listening page
"""
import html
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import (GAP, ISO3, L4, MIX_NATIVE_MAX, MODELS, NATIVE_DIR, OUTPUTS, SR, boot, cer,  # noqa: E402
                    load24, load_v3_items, safe, seed_for, sha as h)
from scoring.pair_sim import PAIR_SIM  # noqa: E402

OUT = OUTPUTS / "lcg"
PVC = OUT / "pvc_prompts"
METRICS = ["cer", "sim", "ecapa", "ecapa_nat", "sim_nat", "lid_tgt", "lid_src"]
DG = ["en→hi", "en→ta", "N→hi", "N→ta"]


def parse(cfg):
    prompt, lam, contrast = cfg.split(":")
    lam = float(lam)
    assert prompt in ("zs", "mix") and contrast in ("src", "none"), cfg
    return prompt, lam, contrast, f"{prompt}_l{lam:g}" + (f"_{contrast}" if lam else "")


def load_items():
    return load_v3_items()


def stem_of(it):
    return f"{Path(it['enroll']).stem}_{it['tgt']}"


def load_prompts():
    return json.loads((PVC / "pvc_prompts.json").read_text())


def prompt_for(it, prompt, prompts):
    if prompt == "zs":
        return it["enroll"], it["enroll_text"]
    p = prompts[stem_of(it)]
    return p["mix"], p["mix_text"]


def load_model():
    import torch
    from omnivoice import OmniVoice

    from pipeline import lcg
    model = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda", dtype=torch.float16,
                                      load_asr=False)
    return lcg.install(model)


def generate(model, it, audio_path, text, lam, contrast, cache):
    import torch

    from pipeline import lcg
    if audio_path not in cache:
        cache[audio_path] = model.create_voice_clone_prompt(ref_audio=audio_path, ref_text=text)
    torch.manual_seed(seed_for(it["key"]))
    with lcg.guidance(model, lam, contrast):
        audio = model.generate(text=it["text"], language=it["tgt"], voice_clone_prompt=cache[audio_path],
                               denoise=True, num_step=32)
    return np.asarray(audio[0], dtype=np.float32).squeeze()


def stage_prompts():
    native_ref = json.loads((NATIVE_DIR / "native_ref.json").read_text())
    clips = {c["id"]: c for c in json.loads((NATIVE_DIR / "clips.json").read_text())}
    l4 = {p["stem"]: p for p in json.loads((L4 / "pvc_prompts.json").read_text())}
    (PVC / "clips").mkdir(parents=True, exist_ok=True)
    jobs, prompts = [], {}
    for it in load_items():
        stem = stem_of(it)
        if stem in prompts:
            continue
        ref = native_ref[f"{it['tgt']}_{it['gender']}"]
        mix_ids, total = [], 0.0
        for cid in ref["ids"]:
            if mix_ids and total + clips[cid]["duration"] > MIX_NATIVE_MAX:
                break
            mix_ids.append(cid)
            total += clips[cid]["duration"]
        assert mix_ids == l4[stem]["mix_ids"], (stem, mix_ids, l4[stem]["mix_ids"])
        for cid in mix_ids:
            jobs.append({"src": clips[cid]["path"], "ref": it["enroll"], "out": str(PVC / "clips" / f"{stem}_{cid}.wav")})
        prompts[stem] = {"stem": stem, "enroll": it["enroll"], "artist": ref["artist"], "native_path": ref["path"],
                         "mix_ids": mix_ids, "mixnat": str(PVC / f"{stem}_mixnat.wav"), "mix": str(PVC / f"{stem}_mix.wav"),
                         "mix_text": it["enroll_text"].strip() + " " + " ".join(clips[i]["text"].strip() for i in mix_ids)}
    (PVC / "vc_jobs.json").write_text(json.dumps(jobs, indent=1))
    (PVC / "pvc_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1))
    print(f"{len(prompts)} pvc_mix prompts, {len(jobs)} conversions; native clip choice matches the L4")


def stage_mix():
    l4 = {p["stem"]: p for p in json.loads((L4 / "pvc_prompts.json").read_text())}
    for p in load_prompts().values():
        parts = []
        for cid in p["mix_ids"]:
            parts += [load24(PVC / "clips" / f"{p['stem']}_{cid}.wav"), GAP]
        mixnat = np.concatenate(parts[:-1])
        sf.write(p["mixnat"], mixnat, SR, subtype="PCM_16")
        sf.write(p["mix"], np.concatenate([load24(p["enroll"]), GAP, mixnat]), SR, subtype="PCM_16")
        print(f"{p['stem']}: {sf.info(p['mix']).duration:.2f} s here, {l4[p['stem']]['mix_sec']} s on the L4")


def stage_selftest():
    import torch
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    model = load_model()
    mask_id = model.config.audio_mask_id

    # 1. The λ/(1 + γ) rescaling inside _predict_tokens_with_scoring gives c + γ(c − u) + λ(c − o).
    torch.manual_seed(0)
    c, u, o = (3 * torch.randn(1, model.config.num_audio_codebook, 9, mask_id + 1, device="cuda") for _ in range(3))
    cfg = OmniVoiceGenerationConfig(class_temperature=0.0)
    lam, g = 4.0, cfg.guidance_scale
    lsm = lambda x: torch.log_softmax(x, dim=-1)  # noqa: E731
    want = lsm(lsm(c) + g * (lsm(c) - lsm(u)) + lam * (lsm(c) - lsm(o)))
    want[..., mask_id] = -float("inf")
    tok, conf = model._predict_tokens_with_scoring(lsm(c) + lam / (1 + g) * (lsm(c) - lsm(o)), u, cfg)
    err = (conf - want.max(-1)[0]).abs().max().item()
    print(f"arithmetic: tokens equal {torch.equal(tok, want.argmax(-1))}, max confidence error {err:.2e}")
    assert torch.equal(tok, want.argmax(-1)) and err < 1e-3

    # 2. First-step logits (identical inputs in every run, recorded by a forward hook):
    #    contrast tag = target tag  -> contrast rows must equal the conditional rows, so the λ term is 0;
    #    3-row batch against OmniVoice's 2-row batch -> fp16 kernel noise only;
    #    contrast tag = enrollment language -> the tag must move the logits.
    #    Audio: λ = 0 twice (is decoding deterministic at all?), then the λ = 4 runs against it.
    sel = OUT / "selftest"
    sel.mkdir(parents=True, exist_ok=True)
    items = load_items()
    picks = [next(it for it in items if it["dgroup"] == d) for d in DG]
    first = {}

    def hook(module, args, out):
        if "logits" not in first:
            first["logits"] = out.logits.float().clone()

    handle = model.register_forward_hook(hook)
    cache = {}

    def run(it, lam_, contrast):
        first.clear()
        t0 = time.time()
        wav = generate(model, it, it["enroll"], it["enroll_text"], lam_, contrast, cache)
        torch.cuda.synchronize()
        return wav, first["logits"], time.time() - t0

    def same_audio(a, b):
        return len(a) == len(b) and bool(np.array_equal(a, b))

    def gap(x, y):
        return (x - y).abs().max().item() if x.shape == y.shape else float("nan")

    run(picks[0], 0.0, None)
    print("\nper item; logits: max |Δ| at step 1; audio: identical to the first λ = 0 run?")
    for it in picks:
        a0, l0, s0 = run(it, 0.0, None)
        a0b, _, _ = run(it, 0.0, None)
        a1, l1, s1 = run(it, 4.0, it["tgt"])
        a2, l2, _ = run(it, 4.0, it["src"])
        for label, wav in [("l0", a0), ("l4_same", a1), ("l4_src", a2)]:
            sf.write(sel / f"{safe(it['key'])}_{label}.wav", wav, SR)
        print(f"  {it['key']}:\n"
              f"    logits  contrast rows − conditional rows (contrast = target) {gap(l1[2], l1[0]):.3g};"
              f"  conditional row, 3-row − 2-row batch {gap(l1[0], l0[0]):.3g};"
              f"  contrast rows − conditional rows (contrast = {it['src']}) {gap(l2[2], l2[0]):.3g}\n"
              f"    audio   λ = 0 again {same_audio(a0, a0b)};  λ = 4, contrast = target {same_audio(a0, a1)};"
              f"  λ = 4, contrast = {it['src']} {same_audio(a0, a2)}\n"
              f"    time    λ = 0 {s0:.2f} s, λ = 4 {s1:.2f} s")
    handle.remove()


def stage_gen(cfg):
    prompt, lam, contrast, name = parse(cfg)
    out = OUT / "gen" / name
    out.mkdir(parents=True, exist_ok=True)
    items = load_items()
    prompts = load_prompts() if prompt == "mix" else None
    todo = [it for it in items if not (out / f"{safe(it['key'])}.wav").exists()]
    print(f"{name}: {len(todo)} of {len(items)} to generate", flush=True)
    if not todo:
        return
    model = load_model()
    cache = {}
    t0 = time.time()
    for n, it in enumerate(todo):
        audio_path, text = prompt_for(it, prompt, prompts)
        wav = generate(model, it, audio_path, text, lam, None if contrast == "none" else it["src"], cache)
        sf.write(out / f"{safe(it['key'])}.wav", wav, SR)
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(todo)}  {(time.time() - t0) / (n + 1):.2f} s per item", flush=True)


def stage_score(cfg):
    import pandas as pd
    import torch

    from scoring.models import LID, Whisper

    prompt, lam, contrast, name = parse(cfg)
    gen = OUT / "gen" / name
    items = load_items()
    native_ref = json.loads((NATIVE_DIR / "native_ref.json").read_text())

    asr, lid = Whisper(), LID()
    lab = lid.label
    missing = [c for c in ISO3.values() if c not in lab]
    assert not missing, f"MMS-LID labels lack {missing}; first labels: {list(lab)[:10]}"

    rows = []
    for n, it in enumerate(items):
        path = gen / f"{safe(it['key'])}.wav"
        hyp = asr(path, it["tgt"])
        pr = lid(path)
        rows.append({"key": it["key"], "speaker": it["speaker"], "src": it["src"], "tgt": it["tgt"],
                     "dgroup": it["dgroup"], "config": name, "prompt": prompt, "lam": lam,
                     "contrast": contrast if lam else "", "cer": cer(it["text"], hyp),
                     "lid_tgt": pr[lab[ISO3[it["tgt"]]]].item(), "lid_src": pr[lab[ISO3[it["src"]]]].item(),
                     "lid_top": lid.model.config.id2label[int(pr.argmax())], "dur": sf.info(str(path)).duration,
                     "hyp": hyp, "text": it["text"]})
        if (n + 1) % 40 == 0:
            print(f"  scored {n + 1}/{len(items)}", flush=True)
    del asr, lid
    torch.cuda.empty_cache()

    pairs = []
    for it in items:
        out = str(gen / f"{safe(it['key'])}.wav")
        pairs += [{"id": f"{it['key']}::enroll", "a": out, "b": it["enroll"]},
                  {"id": f"{it['key']}::nat", "a": out, "b": native_ref[f"{it['tgt']}_{it['gender']}"]["path"]}]
    sim_dir = OUT / "pair_sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    (sim_dir / f"{name}.json").write_text(json.dumps(pairs, indent=1))
    subprocess.run([sys.executable, str(PAIR_SIM),
                    str(sim_dir / f"{name}.json"), str(sim_dir / f"{name}.csv")], check=True)
    ps = pd.read_csv(sim_dir / f"{name}.csv")
    ps[["key", "b"]] = ps["id"].str.split("::", expand=True)
    w = ps.pivot_table(index="key", columns="b", values=["ecapa", "wavlm"])
    sims = pd.DataFrame({"key": w.index, "ecapa": w[("ecapa", "enroll")].values, "ecapa_nat": w[("ecapa", "nat")].values,
                         "sim": w[("wavlm", "enroll")].values, "sim_nat": w[("wavlm", "nat")].values})
    df = pd.DataFrame(rows).merge(sims, on="key")
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "scores" / f"{name}.csv", index=False)
    print(name, df[METRICS].mean().round(4).to_dict())


def stage_report():
    import pandas as pd

    lines = []

    def say(s=""):
        print(s)
        lines.append(str(s))

    df = pd.concat([pd.read_csv(f) for f in sorted((OUT / "scores").glob("*.csv"))])
    df["contrast"] = df["contrast"].fillna("")
    cfgs = df.drop_duplicates("config")
    order = [r.config for r in sorted(cfgs.itertuples(), key=lambda r: (r.prompt == "mix", r.contrast == "none", r.lam))]
    say(f"LCG sweep: {df.key.nunique()} items, configs {order}\n")
    say("Means")
    say(df.groupby("config")[METRICS].mean().reindex(order).round(3).to_string())
    for col in ["lid_tgt", "cer", "ecapa"]:
        say(f"\n{col} by direction")
        say(df.pivot_table(index="config", columns="dgroup", values=col, aggfunc="mean")[DG].reindex(order)
            .round(3).to_string())

    wide = {c: df.pivot_table(index="key", columns="config", values=c) for c in METRICS}
    rows = []
    for cfg in order:
        prompt = cfg.split("_")[0]
        base = f"{prompt}_l0"
        if cfg == base or base not in order:
            continue
        r = {"config": cfg, "vs": base}
        for col in ["cer", "ecapa", "sim", "lid_tgt"]:
            m, lo, hi = boot((wide[col][cfg] - wide[col][base]).dropna().values, n=2000)
            r.update({f"{col}": m, f"{col}_lo": lo, f"{col}_hi": hi})
        r["pass"] = r["cer"] <= 0.01 and r["ecapa"] >= -0.03 and r["lid_tgt_lo"] > 0
        rows.append(r)
    diffs = pd.DataFrame(rows)
    say("\nPaired differences against λ = 0 with the same prompt (mean, 95% bootstrap CI)")
    say(diffs.round(4).to_string(index=False))
    say("\nDecision rule (fixed before the run): CER diff ≤ +0.01, ECAPA diff ≥ −0.03, MMS-LID p(target) CI above 0;"
        " the largest passing λ goes to the blind listen")
    for prompt in ["zs", "mix"]:
        ok = diffs[(diffs.vs == f"{prompt}_l0") & diffs["pass"]]
        say(f"  {prompt}: {ok.config.tolist() or 'none pass'}")

    l4 = pd.read_csv(L4 / "scores.csv")
    l4 = l4[(l4.system == "zeroshot") & l4.tgt.isin(["hi", "ta"])][["key", "sim", "cer"]].merge(
        pd.read_csv(L4 / "scores_ecapa.csv").query("system == 'zeroshot'")[["key", "ecapa"]], on="key")
    l4["config"] = "zs_l0"
    pv = pd.read_csv(L4 / "scores_pvc.csv").query("system == 'pvc_mix'")[["key", "sim", "cer"]]
    ps = pd.read_csv(L4 / "pair_sim_pvc.csv")
    ps = ps[ps.id.str.startswith("pvc_mix|") & ps.id.str.endswith("|enroll")]
    ps["key"] = ps.id.str[len("pvc_mix|"):-len("|enroll")]
    pv = pv.merge(ps[["key", "ecapa"]], on="key")
    pv["config"] = "mix_l0"
    ref = pd.concat([l4, pv]).groupby("config")[["sim", "ecapa", "cer"]].mean()
    here = df[df.config.isin(ref.index)].groupby("config")[["sim", "ecapa", "cer"]].mean()
    say("\nλ = 0 here against the same systems on the L4 (zeroshot, pvc_mix)")
    say(pd.concat({"l4": ref, "cluster": here}, axis=1).swaplevel(axis=1).sort_index(axis=1).round(3).to_string())
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    df.to_csv(OUT / "scores_all.csv", index=False)

    page = OUT / "compare"
    (page / "enroll").mkdir(parents=True, exist_ok=True)
    items = {it["key"]: it for it in load_items()}
    keys = []
    for d in DG:
        keys += sorted([k for k, it in items.items() if it["dgroup"] == d], key=lambda k: h(f"42|lcg|{k}"))[:6]
    sc = df.set_index(["config", "key"])
    trs = []
    for k in keys:
        it = items[k]
        en = Path(it["enroll"]).name
        if not (page / "enroll" / en).exists():
            (page / "enroll" / en).write_bytes(Path(it["enroll"]).read_bytes())
        tds = [f'<td>{html.escape(k)}<br><small>{html.escape(it["text"])}</small></td>',
               f'<td><audio controls preload="none" src="enroll/{en}"></audio></td>']
        for cfg in order:
            r = sc.loc[(cfg, k)]
            tds.append(f'<td><audio controls preload="none" src="../gen/{cfg}/{safe(k)}.wav"></audio><br><small>'
                       f'CER {r.cer:.3f} · ECAPA {r.ecapa:.3f} · LID {r.lid_tgt:.2f}</small></td>')
        trs.append("<tr>" + "".join(tds) + "</tr>")
    head = "".join(f"<th>{c}</th>" for c in order)
    (page / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>LCG sweep</title><style>body{font-family:sans-serif}'
        'td,th{border:1px solid #ccc;padding:4px;vertical-align:top}table{border-collapse:collapse}'
        'td:first-child{max-width:20em}</style><h2>Language-contrastive guidance: 24 v3 items (6 per direction)</h2>'
        '<p>zs = enrollment prompt, mix = pvc_mix prompt; l = λ; src = contrast with the enrollment language tag, '
        'none = the "None" tag. LID = MMS-LID probability of the target language.</p>'
        f'<table><tr><th>item</th><th>enrollment</th>{head}</tr>{"".join(trs)}</table>')
    print("listening page:", page / "index.html")


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    {"prompts": stage_prompts, "mix": stage_mix, "selftest": stage_selftest, "gen": stage_gen,
     "score": stage_score, "report": stage_report}[stage](*args)
