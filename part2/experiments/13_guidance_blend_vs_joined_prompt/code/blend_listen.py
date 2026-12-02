"""Listening comparison, no training: our cascade with the JOINED prompt vs the BLENDED two-branch guidance of
arXiv 2610.29351 (closed-loop dual-reference guidance), on base OmniVoice + base Seed-VC + nearest bank donor.

  python train/eval/blend_listen.py gen     [GPU, omni env]   blend variants for the listening items
  python train/eval/blend_listen.py score   [GPU, omni env]   Whisper CER, WavLM-SV, ECAPA, MMS-LID, UTMOSv2
  python train/eval/blend_listen.py page    [CPU]             results/listen_join_vs_blend/ (folders + index.html)

Systems (all base models, same per-item seed sha1("42|key"), OmniVoice defaults: guidance 2.0, 32 steps, denoise):
  zs          enrollment only (= eval S0, copied from outputs/v4b/gen/S0_zs)
  join        enrollment + 0.3 s + converted donor in ONE prompt (= our cascade, eval S2, outputs/v4b/gen/S2_cb_base)
  blend_l033  two branches: A = enrollment prompt, B = converted-donor ("anchor") prompt. Each step:
              log p = (1-λ)·logsoftmax(CFG_A) + λ·logsoftmax(CFG_B), CFG_X = c_X + 2.0·(c_X − u) on log-probs (OmniVoice's
              own CFG), u = the shared unconditional row; the chosen tokens are written into BOTH branches (shared
              history = the paper's "closed loop"). λ = 0.33 (the paper's tuned value).
  blend_l050  λ = 0.5
  anchor      λ = 1 (converted donor prompt alone; the paper's "anchor only" arm)
Target length = mean of OmniVoice's own estimates under the two prompts (the joined prompt's estimate differs again).
Anchor = the donor's converted clips of prompt set ours_base_nn (base Seed-VC, enrollment as reference), joined with
0.3 s gaps; its text = the donor's transcripts. Items: eval_cbt's listening items (5 per direction, 12 directions).
Predicted metrics only; no human listening test.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import GAP, ROOT, SR, cer, load24, safe, seed_for  # noqa: E402
from train.eval.eval_cbt import OUT, gen_dir, hkey, items, prompt_for  # noqa: E402

BL = OUT / "blend"
PAGE = ROOT / "results" / "listen_join_vs_blend"          # details.csv / summary.csv for all systems live here
LAMBDAS = {"blend_l033": 0.33, "blend_l050": 0.5, "anchor": 1.0}
COPIED = {"zs": "S0_zs", "join": "S2_cb_base", "nocb": "S1_indictts"}
ORDER = ["zs", "nocb", "join", "blend_l033", "blend_l050", "anchor"]
PAGES = {  # team, 2026-11-28: join vs blend, and codebook vs no codebook
    "listen_join_vs_blend": ["zs", "join", "blend_l033", "blend_l050", "anchor"],
    "listen_codebook_vs_no_codebook": ["zs", "nocb", "join"],
}
LABEL = {"zs": "zero-shot (enrollment only)",
         "nocb": "cascade WITHOUT codebook: fixed IndicTTS-artist donor (bho: random bank donor), joined prompt",
         "join": "cascade WITH codebook: nearest bank donor, JOINED prompt (ours)",
         "blend_l033": "cascade, BLENDED λ=0.33", "blend_l050": "cascade, BLENDED λ=0.5",
         "anchor": "converted donor prompt only (λ=1)"}


def listen_items():
    its, chosen = items(), []
    for dg in sorted({it["dgroup"] for it in its}):
        g = sorted([it for it in its if it["dgroup"] == dg], key=lambda it: hkey(f"listen|{it['key']}"))
        chosen += g[:5]
    return chosen


def anchor_for(it, plan):
    """(wav path, text) of the converted-donor anchor for this item's enrollee x target language."""
    import soundfile as sf
    key = f"{Path(it['enroll']).stem}_{it['tgt']}"
    p = plan[key]
    out = BL / "anchors" / f"{key}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        parts = []
        for x in p["converted"]:
            parts += [load24(x), GAP]
        sf.write(out, np.concatenate(parts[:-1]), SR, subtype="PCM_16")
    return str(out), " ".join(t.strip() for t in p["texts"]), p


def dual_generate(model, text, lang, vcp_a, vcp_b, lam, num_step=32):
    """Closed-loop dual-reference guidance on OmniVoice's masked iterative decoder (one item)."""
    import math
    import torch
    import torch.nn.functional as F
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, _filter_top_k, _get_time_steps, _gumbel_sample
    cfg = OmniVoiceGenerationConfig.from_dict({"num_step": num_step, "denoise": True})
    ta = model._preprocess_all(text=[text], language=[lang], voice_clone_prompt=[vcp_a])
    tb = model._preprocess_all(text=[text], language=[lang], voice_clone_prompt=[vcp_b])
    T = int(round((ta.target_lens[0] + tb.target_lens[0]) / 2))
    ia = model._prepare_inference_inputs(ta.texts[0], T, ta.ref_texts[0], ta.ref_audio_tokens[0], ta.langs[0],
                                         ta.instructs[0], cfg.denoise)
    ib = model._prepare_inference_inputs(tb.texts[0], T, tb.ref_texts[0], tb.ref_audio_tokens[0], tb.langs[0],
                                         tb.instructs[0], cfg.denoise)
    C, mask_id, dev = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    lens = [ia["input_ids"].size(2), ib["input_ids"].size(2), T]
    L = max(lens)
    ids = torch.full((3, C, L), mask_id, dtype=torch.long, device=dev)
    am = torch.zeros((3, L), dtype=torch.bool, device=dev)
    att = torch.zeros((3, 1, L, L), dtype=torch.bool, device=dev)
    for r, inp in enumerate([ia, ib]):
        ids[r, :, :lens[r]] = inp["input_ids"]
        am[r, :lens[r]] = inp["audio_mask"]
        att[r, :, :lens[r], :lens[r]] = True
    ids[2, :, :T] = ia["input_ids"][..., -T:]                      # unconditional: target only
    am[2, :T] = ia["audio_mask"][..., -T:]
    att[2, :, :T, :T] = True
    for r in range(3):
        if L > lens[r]:
            d = torch.arange(lens[r], L, device=dev)
            att[r, :, d, d] = True
    tokens = torch.full((1, C, T), mask_id, dtype=torch.long, device=dev)
    ts = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    total, rem, sched = T * C, T * C, []
    for s in range(cfg.num_step):
        n = rem if s == cfg.num_step - 1 else min(math.ceil(total * (ts[s + 1] - ts[s])), rem)
        sched.append(int(n))
        rem -= int(n)
    layer_ids = torch.arange(C, device=dev).view(1, -1, 1)
    for s in range(cfg.num_step):
        k = sched[s]
        lg = model(input_ids=ids, audio_mask=am, attention_mask=att).logits.to(torch.float32)
        ca = F.log_softmax(lg[0:1, :, lens[0] - T:lens[0], :], -1)
        cb = F.log_softmax(lg[1:2, :, lens[1] - T:lens[1], :], -1)
        u = F.log_softmax(lg[2:3, :, :T, :], -1)
        ga = F.log_softmax(ca + cfg.guidance_scale * (ca - u), -1)
        gb = F.log_softmax(cb + cfg.guidance_scale * (cb - u), -1)
        logp = F.log_softmax((1 - lam) * ga + lam * gb, -1)
        logp[..., mask_id] = -float("inf")
        if cfg.class_temperature > 0.0:
            pred = _gumbel_sample(_filter_top_k(logp, ratio=0.1), cfg.class_temperature).argmax(-1)
        else:
            pred = logp.argmax(-1)
        scores = logp.max(-1)[0] - layer_ids * cfg.layer_penalty_factor
        if cfg.position_temperature > 0.0:
            scores = _gumbel_sample(scores, cfg.position_temperature)
        if k <= 0:
            continue
        scores.masked_fill_(tokens != mask_id, -float("inf"))
        _, idx = torch.topk(scores.flatten(), k)
        flat = tokens.flatten()
        flat[idx] = pred.flatten()[idx]
        tokens.copy_(flat.view_as(tokens))
        ids[0:1, :, lens[0] - T:lens[0]] = tokens                    # shared history: both branches see the
        ids[1:2, :, lens[1] - T:lens[1]] = tokens                    # same partially decoded target
        ids[2:3, :, :T] = tokens
    return model._decode_and_post_process(tokens[0], ta.ref_rms[0], cfg)


def stage_gen(a):
    import soundfile as sf
    import torch
    from train.omnivoice.eval_omni import load_model
    plan = json.loads((OUT / "psets" / "ours_base_nn" / "plan.json").read_text())
    model = load_model("")
    model.eval()
    vcp = {}
    import os
    part, parts = int(os.environ.get("BL_PART", 0)), int(os.environ.get("BL_PARTS", 1))   # helper jobs: a stride
    for n, it in enumerate(listen_items()[part::parts]):
        apath, atext, _ = anchor_for(it, plan)
        if it["enroll"] not in vcp:
            vcp[it["enroll"]] = model.create_voice_clone_prompt(ref_audio=it["enroll"], ref_text=it["enroll_text"])
        if apath not in vcp:
            vcp[apath] = model.create_voice_clone_prompt(ref_audio=apath, ref_text=atext)
        for name, lam in LAMBDAS.items():
            out = BL / name / f"{safe(it['key'])}.wav"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(seed_for(it["key"]))
            with torch.inference_mode():
                wav = dual_generate(model, it["text"], it["tgt"], vcp[it["enroll"]], vcp[apath], lam)
            sf.write(out, np.asarray(wav, dtype=np.float32).squeeze(), SR)
        print(f"  {n + 1} items", flush=True)


def wav_of(name, it):
    return (gen_dir(COPIED[name]) if name in COPIED else BL / name) / f"{safe(it['key'])}.wav"


def stage_score(a):
    import torch
    from scoring.models import LID, Speaker, Whisper
    from scoring.utmos import UTMOS
    plan = json.loads((OUT / "psets" / "ours_base_nn" / "plan.json").read_text())
    ISO3 = {"hi": "hin", "ta": "tam", "en": "eng", "bho": "bho"}
    rows = []
    asr, lid = Whisper(), LID()
    for it in listen_items():
        for name in ORDER:
            p = wav_of(name, it)
            hyp = asr(p, "hi" if it["tgt"] == "bho" else it["tgt"])
            pr = lid(p)
            lab = lid.label.get(ISO3[it["tgt"]])
            ref = it["text_alt"] if it["tgt"] == "bho" else it["text"]
            rows.append({"key": it["key"], "dgroup": it["dgroup"], "src": it["src"], "tgt": it["tgt"], "system": name,
                         "path": str(p), "enroll": it["enroll"], "hyp": hyp, "cer": cer(ref, hyp),
                         "lid_tgt": pr[lab].item() if lab is not None else np.nan,
                         "lid_src": pr[lid.label[ISO3[it["src"]]]].item(),
                         "native": (prompt_for(COPIED[name], it)[2] if name in ("nocb", "join") else
                                    plan[f"{Path(it['enroll']).stem}_{it['tgt']}"]["native_path"])})
    del asr, lid
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        r["ecapa"], r["sim"] = spk.sim(r["path"], r["enroll"])
        r["ecapa_donor"], _ = spk.sim(r["path"], r["native"])
    del spk
    ut = UTMOS()
    for r in rows:
        r["utmos"] = ut(r["path"])
    PAGE.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(PAGE / "details.csv", index=False)
    s = d.groupby(["system", "tgt"])[["sim", "ecapa", "ecapa_donor", "cer", "lid_tgt", "lid_src", "utmos"]].mean()
    s = s.join(d.groupby(["system", "tgt"]).size().rename("n")).reset_index()
    s["system"] = pd.Categorical(s.system, ORDER)
    s.sort_values(["tgt", "system"]).to_csv(PAGE / "summary.csv", index=False)
    print(s.sort_values(["tgt", "system"]).round(4).to_string(index=False))


def stage_page(a):
    """With details.csv (after `score`): scores in text.txt / index.html. Without it (team: folders first): audio +
    sentences only; re-run after `score` to add the numbers."""
    import html
    have = (PAGE / "details.csv").exists()
    if have:
        d = pd.read_csv(PAGE / "details.csv").set_index(["key", "system"])
        s_all = pd.read_csv(PAGE / "summary.csv")
    else:
        plan = json.loads((OUT / "psets" / "ours_base_nn" / "plan.json").read_text())
        rows = []
        for it in listen_items():
            for name in ORDER:
                nat = (prompt_for(COPIED[name], it)[2] if name in ("nocb", "join") else
                       plan[f"{Path(it['enroll']).stem}_{it['tgt']}"]["native_path"])
                rows.append({"key": it["key"], "system": name, "native": nat, "cer": np.nan, "sim": np.nan,
                             "ecapa": np.nan, "ecapa_donor": np.nan, "utmos": np.nan, "hyp": "(not scored yet)"})
        d = pd.DataFrame(rows).set_index(["key", "system"])
        s_all = pd.DataFrame({"system": ORDER, "note": "scores pending"})
    for folder, systems in PAGES.items():
        root = ROOT / "results" / folder
        rows = []
        for n, it in enumerate(listen_items()):
            # team, 2026-11-28: <src>-<tgt>/<enrollee>__<src>-to-<tgt>__sentence<NN>/ (like part2_codebook's layout)
            spk, _, num = it["key"].split("|")
            rel = f"{it['src']}-{it['tgt']}/{spk}__{it['src']}-to-{it['tgt']}__sentence{num}"
            f = root / rel
            f.mkdir(parents=True, exist_ok=True)
            shutil.copy2(it["enroll"], f / "00_enrollment.wav")
            lines = [f"direction: {it['dgroup']}", f"sentence: {it['text']}", "", "00_enrollment.wav"]
            cells = [f"<td><audio controls src='{rel}/00_enrollment.wav'></audio></td>"]
            donors = {}                               # native donor clip(s) each system's prompt used
            for name in systems:
                if name == "zs":                      # no donor in its prompt ('to donor' = vs the nearest donor)
                    continue
                nat = d.loc[(it["key"], name), "native"]
                if isinstance(nat, str) and Path(nat).exists():
                    donors.setdefault(nat, []).append(name)
            for j, (nat, users) in enumerate(donors.items()):
                fn = f"01_donor{j}_native.wav"
                shutil.copy2(nat, f / fn)
                lines.append(f"{fn}: native donor before conversion, used by {', '.join(users)}")
            if any(x.startswith("blend") or x == "anchor" for x in systems):
                anchor = BL / "anchors" / f"{Path(it['enroll']).stem}_{it['tgt']}.wav"
                shutil.copy2(anchor, f / "02_donor_converted_anchor.wav")
                lines.append("02_donor_converted_anchor.wav: nearest donor converted into the enrollee's voice "
                             "(the blend's second prompt)")
            for j, name in enumerate(systems):
                fn = f"{j + 3:02d}_{name}.wav"
                shutil.copy2(wav_of(name, it), f / fn)
                r = d.loc[(it["key"], name)]
                sc = (f"CER {r.cer:.3f} | WavLM-SV {r.sim:.3f} | ECAPA {r.ecapa:.3f} | to donor {r.ecapa_donor:.3f}"
                      f" | UTMOSv2 {r.utmos:.2f}")
                lines.append(f"{fn}: {LABEL[name]}  [{sc}]  ASR: {r.hyp}")
                cells.append(f"<td><audio controls src='{rel}/{fn}'></audio><br><small>{html.escape(sc)}</small>"
                             "</td>")
            (f / "text.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows.append(f"<tr><td>{html.escape(it['dgroup'])}<br><small>{html.escape(it['text'])}</small></td>"
                        + "".join(cells) + "</tr>")
        s = s_all[s_all.system.isin(systems)]
        s.to_csv(root / "summary.csv", index=False)
        head = "".join(f"<th>{html.escape(LABEL[n])}</th>" for n in systems)
        page = (f"<!doctype html><meta charset='utf-8'><title>{folder}</title><style>body{{font-family:sans-serif;"
                "margin:16px}td,th{border:1px solid #ccc;padding:4px;vertical-align:top}audio{width:190px}</style>"
                f"<h1>{folder} (no training)</h1><p>Base OmniVoice + base Seed-VC; same seed per item; 60 items, 5 per "
                "enrollment -> target direction. Predicted metrics only; no human listening test has been run. "
                "'to donor' = ECAPA similarity of the output to its own donor's native clip (leakage).</p>"
                + s.round(4).to_html(index=False) + "<table><tr><th>item</th><th>enrollment</th>"
                + head + "</tr>" + "".join(rows) + "</table>")
        (root / "index.html").write_text(page, encoding="utf-8")
        print(f"{folder}: {len(rows)} items x {len(systems)} systems -> {root}")


if __name__ == "__main__":
    {"gen": stage_gen, "score": stage_score, "page": stage_page}[sys.argv[1]](None)
