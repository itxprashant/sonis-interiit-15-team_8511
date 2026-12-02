"""The cascade with IndicF5 instead of OmniVoice as the TTS, on eval set v4. Nothing is trained.

  python train/eval/eval_indicf5.py prep   [--subset listen|all]   # omni env, GPU: 7.5 s cut prompts (Whisper words)
  python train/eval/eval_indicf5.py gen    [--subset listen|all]   # ezvc env, GPU: IndicF5 generation
  python train/eval/eval_indicf5.py score  [--subset listen|all]   # omni env, GPU: same metrics as eval_omni.py
  python train/eval/eval_indicf5.py page                           # CPU: results/listen_indicf5_cascade/ (wav + index.html)
  python train/eval/eval_indicf5.py report                         # CPU: results/listen_indicf5_cascade/RESULTS.md

Systems (numbered as in train/eval/cascade_table.py, whose OmniVoice counterparts they replace):
  zs      1 zero-shot IndicF5            reference = the whole enrollment clip (10-18 s) + its transcript, NOT clipped
  mix     2 zero-shot cascade            reference = pvc_mix of base Seed-VC, each part cut to <= 7.5 s (below)
  mix_ws  4 Seed-VC trained (B-ws)       the same with B-ws conversions
  mix_it  4 Seed-VC trained (B-it)       the same with B-it conversions
  mix_ez  6 zero-shot cascade, EZ-VC     the same with EZ-VC conversions
Cut prompts (team design, 2026-11-01): IndicF5 clips references over 15 s but keeps the whole transcript, so the 17.5-29 s
OmniVoice pvc_mix prompts are rebuilt as  enrollment part + 0.3 s + converted native part,  each part <= 7.5 s. A part
already <= 7.5 s stays whole with its dataset transcript; a longer one is cut at the last word that ends <= 7.5 s
(whisper-large-v3 word timestamps, language forced; cut half-way into the following pause) and its text is Whisper's
words up to the cut (ASR text, not the dataset transcript).
IndicF5 as released (models/indicf5 vendored f5_tts, local weights, its defaults: 32 NFE steps, CFG 2, sway -1, speed 1,
silence split + -20 dBFS like its model.py), clip_short=False so the reference is never clipped again. Seeds = seed_for(key),
the same as every OmniVoice system. IndicF5 lists 11 Indian languages and NOT English: en targets are generated and flagged.
Writes OUTPUTS/v4/indicf5_refs/<prompt>/, OUTPUTS/eval_indicf5_v4/<prompt>/<key>.wav and results/listen_indicf5_cascade/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from common import ASSETS, GAP, ISO3, MODELS, OUTPUTS, RESULTS, SR, W, boot, cer, load24, safe, seed_for  # noqa: E402
from train.eval.listen_items import listen_items  # noqa: E402
from train.omnivoice.eval_omni import mix_entry, pvc_json  # noqa: E402

# --model: the IndicF5 checkpoint. dhee = dheeyantra/dhee-indic-f5 @ b169ad1a (fine-tune of IndicF5, same architecture and
# vocab, adds Indian English; CC-BY-NC-4.0), run with the same prompts, seeds and settings (team decision 2026-11-01).
F5 = {"indicf5": {"label": "IndicF5", "weights": W / "models" / "indicf5" / "model.safetensors",
                  "gen": OUTPUTS / "eval_indicf5_v4", "out": RESULTS / "listen_indicf5_cascade"},
      "dhee": {"label": "Dhee-IndicF5", "weights": W / "models" / "dhee-indic-f5" / "model.safetensors",
               "gen": OUTPUTS / "eval_dhee_indicf5_v4", "out": RESULTS / "listen_dhee_indicf5_cascade"},
      # spring = SPRINGLab/SPRING_F5 @ 898dd2a5 (Apache-2.0, 2026-08-14): F5-TTS v1 Base fine-tune, its OWN f5_tts code
      # and vocab (models/spring-f5), loaded as its model.py does (DiT 1024/22/16, use_ema=False). Its preprocessing
      # clips references to 12 s with the whole transcript, so the same no-clip preprocessing is used (see prep_ref).
      "spring": {"label": "SPRING_F5", "weights": W / "models" / "spring-f5" / "checkpoints" / "model_170000.pt",
                 "gen": OUTPUTS / "eval_spring_f5_v4", "out": RESULTS / "listen_spring_f5_cascade"}}
OMNI = {"zs": "base/zs", "mix": "base/mix", "mix_ws": "base/mix_ws", "mix_it": "base/mix_it", "mix_ez": "base/mix_ez"}
PART_MAX = 7.5
REFS = OUTPUTS / "v4" / "indicf5_refs"          # shared by both checkpoints
METRICS = ["cer", "sim", "ecapa", "sim_nat", "ecapa_nat", "lid_tgt", "lid_src", "dur"]
MODEL, LABEL, WEIGHTS, GEN, OUT, SYSTEMS = None, None, None, None, None, None


def configure(model):
    global MODEL, LABEL, WEIGHTS, GEN, OUT, SYSTEMS
    MODEL, LABEL, WEIGHTS, GEN, OUT = model, F5[model]["label"], F5[model]["weights"], F5[model]["gen"], F5[model]["out"]
    SYSTEMS = [("zs", f"1 zero-shot {LABEL}"), ("mix", f"2 zero-shot cascade + {LABEL}"),
               ("mix_ws", f"4 Seed-VC trained (B-ws) + {LABEL}"), ("mix_it", f"4 Seed-VC trained (B-it) + {LABEL}"),
               ("mix_ez", f"6 zero-shot cascade, EZ-VC + {LABEL}")]


configure("indicf5")


def load_items(subset):
    items = json.loads((ASSETS / "v4" / "items.json").read_text())
    return listen_items(items) if subset == "listen" else items      # listen = 5 per direction (was 2)


def ref_of(prompt, it, refs):
    if prompt == "zs":
        return it["enroll"], it["enroll_text"]
    r = refs[prompt][f"{Path(it['enroll']).stem}_{it['tgt']}"]
    return r["ref"], r["ref_text"]


def load_refs():
    return {p: json.loads((REFS / p / "refs.json").read_text()) for p, _ in SYSTEMS if p != "zs"}


# ---------------------------------------------------------------- prep: cut prompts
class Words:
    """whisper-large-v3 word timestamps (language forced), on 24 kHz audio resampled to 16 kHz."""

    def __init__(self):
        import torch
        from transformers import pipeline
        self.asr = pipeline("automatic-speech-recognition", model=str(MODELS / "whisper-large-v3"),
                            dtype=torch.float16, device="cuda")

    def __call__(self, wav, lang):
        import librosa
        x = librosa.resample(wav, orig_sr=SR, target_sr=16000)
        out = self.asr({"raw": x, "sampling_rate": 16000}, return_timestamps="word",
                       generate_kwargs={"language": lang, "task": "transcribe"})
        return [(c["text"], c["timestamp"][0], c["timestamp"][1]) for c in out["chunks"]]


def cut_part(wav, text, lang, words, log):
    """(audio <= PART_MAX s, its text, info). Whole part + dataset text when short enough, else a word-boundary cut."""
    if len(wav) / SR <= PART_MAX:
        return wav, text, {"cut": False, "sec": round(len(wav) / SR, 2)}
    ws = words(wav, lang)
    keep = [w for w in ws if w[2] is not None and w[2] <= PART_MAX]
    if not keep:
        raise RuntimeError(f"no word ends <= {PART_MAX} s ({log}); words: {ws[:5]}")
    end = keep[-1][2]
    nxt = ws[len(keep)][1] if len(keep) < len(ws) and ws[len(keep)][1] is not None else end
    t = min(PART_MAX, (end + max(nxt, end)) / 2)
    asr_text = "".join(w[0] for w in keep).strip()
    return wav[: int(t * SR)], asr_text, {"cut": True, "sec": round(t, 2), "words_kept": len(keep),
                                         "words_total": len(ws), "asr_text": asr_text}


def prep(args):
    clips = {c["id"]: c for c in json.loads((ASSETS / "v4" / "clips.json").read_text())}
    words = Words()
    done = {}                                  # the enrollment part is shared by every prompt variant: cut once
    for prompt, _ in SYSTEMS:
        if prompt == "zs":
            continue
        d = REFS / prompt
        d.mkdir(parents=True, exist_ok=True)
        mix = json.loads(pvc_json("v4", prompt).read_text())
        src = pvc_json("v4", prompt).parent
        refs = {}
        for it in load_items("all"):          # all 36 prompts are cheap: the subset only matters for generation
            p = mix_entry(mix, it)
            key = f"{p['stem']}"
            if key in refs:
                continue
            if it["enroll"] not in done:
                done[it["enroll"]] = cut_part(load24(it["enroll"]), it["enroll_text"], it["src"], words, it["enroll"])
            e_wav, e_text, e_info = done[it["enroll"]]
            parts = []
            for cid in p["mix_ids"]:
                parts += [load24(src / "clips" / f"{p['stem']}_{cid}.wav"), GAP]
            n_wav = np.concatenate(parts[:-1])
            n_text = " ".join(clips[c]["text"].strip() for c in p["mix_ids"])
            n_wav, n_text, n_info = cut_part(n_wav, n_text, it["tgt"], words, f"{prompt}/{key}")
            out = d / f"{key}.wav"
            sf.write(out, np.concatenate([e_wav, GAP, n_wav]), SR, subtype="PCM_16")
            refs[key] = {"ref": str(out), "ref_text": f"{e_text} {n_text}", "sec": round(sf.info(str(out)).duration, 2),
                         "enroll": e_info, "native": n_info, "mix_ids": p["mix_ids"], "src_mix": p["mix"]}
        (d / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1))
        n_cut = sum(r["native"]["cut"] for r in refs.values())
        secs = [r["sec"] for r in refs.values()]
        print(f"{prompt}: {len(refs)} prompts, {min(secs):.1f}-{max(secs):.1f} s, native part cut in {n_cut}", flush=True)


# ---------------------------------------------------------------- gen: IndicF5
def load_spring():
    """SPRING_F5 with its own code, as its model.py loads it. Stand-ins for imports inference does not need:
    f5_tts.model.trainer (wandb), indic_numtowords (digit -> words only; v4 / showcase texts have no digits, and the
    stand-in raises if ever called), rjieba -> jieba (for Indic text both yield one segment per character, so the
    token sequence is the same)."""
    import importlib.machinery
    import types
    import jieba
    root = W / "models" / "spring-f5"
    sys.path.insert(0, str(root))
    for name, attrs in [("f5_tts.model.trainer", {"Trainer": type("Trainer", (), {})}),
                        ("rjieba", {"cut": lambda s, *a, **k: list(jieba.cut(s))}),
                        ("indic_numtowords", {"num2words": lambda *a, **k: (_ for _ in ()).throw(
                            NotImplementedError("digits in the text: indic_numtowords is not installed"))})]:
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    import torch
    import torchaudio

    def sf_load(path, *a, **k):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), sr
    torchaudio.load = sf_load
    import f5_tts.infer.utils_infer as ui
    from f5_tts.model import DiT
    assert Path(ui.__file__).is_relative_to(root), ui.__file__     # SPRING's code, not IndicF5's vendored copy
    vocoder = ui.load_vocoder("vocos", is_local=True, local_path=str(W / "models" / "vocos-mel-24khz"), device="cuda")
    model = ui.load_model(DiT, dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
                          str(WEIGHTS), mel_spec_type="vocos", vocab_file=str(root / "checkpoints" / "vocab.txt"),
                          use_ema=False, device="cuda")
    return ui, model, vocoder


def prep_ref(ui, ref, text):
    """Reference preprocessing WITHOUT clipping (references here are <= 18.4 s, transcripts match the whole clip):
    IndicF5 via its clip_short=False; SPRING_F5 has no such switch, so its steps minus the 12 s clip: trim edge
    silence, add 50 ms, end the transcript with '. '."""
    if MODEL != "spring":
        return ui.preprocess_ref_audio_text(ref, text, clip_short=False, show_info=lambda *a: None)
    import tempfile
    from pydub import AudioSegment
    aseg = ui.remove_silence_edges(AudioSegment.from_file(ref)) + AudioSegment.silent(duration=50)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        aseg.export(f.name, format="wav")
    text = text if text.endswith(". ") else (text + " " if text.endswith(".") else text + ". ")
    return f.name, text


def load_indicf5():
    """IndicF5 exactly as naturalness_judge/row7/gen_indicf5.py loads it (same three patches, local weights only)."""
    import importlib.machinery
    import types
    if MODEL == "spring":
        return load_spring()
    if5 = W / "models" / "indicf5"
    sys.path.insert(0, str(if5))
    trainer = types.ModuleType("f5_tts.model.trainer")       # the trainer import needs wandb; inference never uses it
    trainer.__spec__ = importlib.machinery.ModuleSpec("f5_tts.model.trainer", None)
    trainer.Trainer = type("Trainer", (), {})
    sys.modules["f5_tts.model.trainer"] = trainer
    import safetensors.torch as st
    import torch
    import torchaudio
    import f5_tts.infer.utils_infer as ui
    from f5_tts.model import DiT
    orig = st.load_file

    def load_file(path, device="cpu"):                       # checkpoint saved from torch.compile: strip "_orig_mod."
        return {k.replace("_orig_mod.", ""): v for k, v in orig(path, device=device).items() if k.startswith("ema_model.")}
    st.load_file = load_file
    if hasattr(ui, "load_file"):
        ui.load_file = load_file

    def sf_load(path, *a, **k):                               # torchaudio -> torchcodec needs ffmpeg libs the nodes lack
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), sr
    torchaudio.load = sf_load
    vocoder = ui.load_vocoder("vocos", is_local=True, local_path=str(W / "models" / "vocos-mel-24khz"), device="cuda")
    model = ui.load_model(DiT, dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
                          str(WEIGHTS), mel_spec_type="vocos",
                          vocab_file=str(if5 / "checkpoints" / "vocab.txt"), device="cuda")
    return ui, model, vocoder


def gen(args):
    import io
    import time
    import torch
    from pydub import AudioSegment, silence
    ui, model, vocoder = load_indicf5()
    refs = load_refs()
    items = load_items(args.subset)
    cache = {}
    for prompt, _ in SYSTEMS:
        d = GEN / prompt
        d.mkdir(parents=True, exist_ok=True)
        log, t_all = [], time.time()
        for it in items:
            dst = d / f"{safe(it['key'])}.wav"
            if dst.exists():
                continue
            ref, text = ref_of(prompt, it, refs)
            if ref not in cache:
                cache[ref] = prep_ref(ui, ref, text)
            torch.manual_seed(seed_for(it["key"]))
            t0 = time.time()
            extra = {"lang": it["tgt"]} if MODEL == "spring" else {}      # SPRING_F5: language for digit conversion
            wav, sr, _ = ui.infer_process(*cache[ref], it["text"], model, vocoder, mel_spec_type="vocos", speed=1.0,
                                          device="cuda", show_info=lambda *a: None, **extra)
            buf = io.BytesIO()
            sf.write(buf, wav, samplerate=24000, format="WAV")
            buf.seek(0)
            seg = AudioSegment.from_file(buf, format="wav")
            parts = silence.split_on_silence(seg, min_silence_len=1000, silence_thresh=-50, keep_silence=500, seek_step=10)
            seg = sum(parts, AudioSegment.silent(duration=0)) if parts else seg
            seg = seg.apply_gain(-20.0 - seg.dBFS)
            sf.write(dst, np.array(seg.get_array_of_samples(), dtype=np.int16), samplerate=24000, subtype="PCM_16")
            log.append(time.time() - t0)
        if log:
            print(f"generated {prompt}: {len(log)} clips, {np.mean(log):.2f} s/clip, {time.time() - t_all:.0f} s", flush=True)


# ---------------------------------------------------------------- score: the eval_omni.py metrics
def score(args):
    import torch
    from scoring.models import LID, Speaker, Whisper
    nat = json.loads((ASSETS / "v4" / "native_ref.json").read_text())
    items = load_items(args.subset)
    asr, lid = Whisper(), LID()
    rows = []
    for prompt, lab in SYSTEMS:
        for it in items:
            path = GEN / prompt / f"{safe(it['key'])}.wav"
            hyp = asr(path, it["tgt"])
            pr = lid(path)
            rows.append({"system": f"{MODEL}/{prompt}", "label": lab, "prompt": prompt, "key": it["key"],
                         "speaker": it["speaker"], "src": it["src"], "tgt": it["tgt"], "dgroup": it["dgroup"],
                         "cer": cer(it["text"], hyp), "lid_tgt": pr[lid.label[ISO3[it["tgt"]]]].item(),
                         "lid_src": pr[lid.label[ISO3[it["src"]]]].item(), "dur": sf.info(str(path)).duration,
                         "hyp": hyp, "text": it["text"], "path": str(path)})
    del asr, lid
    torch.cuda.empty_cache()
    spk = Speaker()
    for r in rows:
        it = next(i for i in items if i["key"] == r["key"])
        r["ecapa"], r["sim"] = spk.sim(r["path"], it["enroll"])
        r["ecapa_nat"], r["sim_nat"] = spk.sim(r["path"], nat[f"{it['tgt']}_{it['gender']}"]["path"])
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"details_{args.subset}.csv", index=False)
    g = df.groupby(["system", "tgt"])
    summ = g[METRICS].mean().join(g.size().rename("n"))
    summ.to_csv(OUT / f"summary_{args.subset}.csv")
    print(summ.round(3).to_string())


# ---------------------------------------------------------------- page
def page(args):
    import html
    import shutil
    det = None
    if (OUT / "details_listen.csv").exists():
        det = pd.read_csv(OUT / "details_listen.csv").set_index(["prompt", "key"])
    rows = []
    for it in load_items("listen"):
        rel = f"{it['dgroup'].replace('→', '-')}/{safe(it['key'])}"
        d = OUT / rel
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "00_enroll.wav").exists():
            shutil.copy2(it["enroll"], d / "00_enroll.wav")
        from viz.prompt_refs import ref_cell, v4_family
        cells = [f'<td><div class="l">enrollment ({it["src"]})</div><audio controls preload="none" '
                 f'src="{rel}/00_enroll.wav"></audio></td>',
                 ref_cell(it, d, rel, [("mix", "(prompt)", v4_family("mix"))])]
        lines = [it["key"], it["text"], ""]
        for k, (prompt, lab) in enumerate(SYSTEMS, 1):
            src = GEN / prompt / f"{safe(it['key'])}.wav"
            if not src.exists():
                continue
            fn = f"{k:02d}_{safe(lab)}.wav"
            if not (d / fn).exists():
                shutil.copy2(src, d / fn)
            meta = ""
            if det is not None and (prompt, it["key"]) in det.index:
                r = det.loc[(prompt, it["key"])]
                meta = f"CER {r.cer:.3f} · WavLM {r.sim:.3f} · ECAPA {r.ecapa:.3f} · LID {r.lid_tgt:.2f}"
            lines.append(f"{fn}: {meta}")
            cells.append(f'<td><div class="l">{html.escape(lab)}</div><audio controls preload="none" '
                         f'src="{rel}/{fn}"></audio><div class="s">{meta}</div></td>')
        (d / "text.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows.append(f'<tr><td class="t"><b>{it["dgroup"]}</b><br>{html.escape(it["text"])}</td>{"".join(cells)}</tr>')
    style = ("body{font:14px/1.4 system-ui,sans-serif;margin:20px}table{border-collapse:collapse}"
             "td{border-bottom:1px solid #ddd;padding:6px;vertical-align:top}td.t{max-width:20em}"
             "audio{width:10.5em;height:30px}.l{font-weight:600;font-size:12px}.s{color:#555;font-size:11px}")
    (OUT / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>{LABEL} cascade</title><style>{style}</style>"
        f"<h2>Cascade with {LABEL} as the TTS (eval set v4: enrollment hi/ta/en x target hi/ta/en)</h2>"
        "<p>Same sentence and seed in every column. Nothing trained except the B-ws / B-it Seed-VC already used in the "
        "OmniVoice cascade. " + ("IndicF5 does not list English: en targets are outside its languages."
                                 if MODEL == "indicf5" else f"{LABEL} lists (Indian) English.") + "</p>"
        "<table>" + "".join(rows) + "</table>", encoding="utf-8")
    print(f"{len(rows)} items, {sum(1 for _ in OUT.rglob('*.wav'))} wav files -> {OUT / 'index.html'}")


# ---------------------------------------------------------------- report
def fmt_table(df, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for _, r in df.iterrows())


def per_system(det, by):
    out = []
    for keys, g in det.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n"] = len(g)
        for m in METRICS:
            row[m] = f"{g[m].mean():.3f}"
        if len(g) >= 20:
            _, lo, hi = boot(g["cer"])
            row["cer"] += f" [{lo:.3f}, {hi:.3f}]"
            _, lo, hi = boot(g["sim"])
            row["sim"] += f" [{lo:.3f}, {hi:.3f}]"
        out.append(row)
    return pd.DataFrame(out)


def report(args):
    order = {p: i for i, (p, _) in enumerate(SYSTEMS)}
    lab = dict(SYSTEMS)
    md = [f"# Cascade with {LABEL} instead of OmniVoice (eval set v4) — results", "",
          f"TTS checkpoint: {LABEL} (" + {"indicf5": "ai4bharat/IndicF5, models/indicf5",
                                          "dhee": "dheeyantra/dhee-indic-f5 @ b169ad1a, CC-BY-NC-4.0",
                                          "spring": "SPRINGLab/SPRING_F5 @ 898dd2a5, Apache-2.0, its own F5-TTS v1 "
                                                    "code; reference not clipped (its 12 s clip bypassed)"}[MODEL]
          + "), its default "
          "settings (32 NFE steps, CFG 2, sway -1, speed 1), seeds as every OmniVoice system.", "",
          "Nothing trained. Systems numbered as in the OmniVoice cascade table (1, 2, 4, 6). Metrics as in eval_omni.py:",
          "CER = whisper-large-v3 (language forced, PS normalisation NFC → lowercase → strip punctuation → collapse "
          "whitespace); sim = WavLM-base-plus-sv cosine to the enrollment (the PS speaker metric); ecapa = "
          "spkrec-ecapa-voxceleb cosine to the enrollment; sim_nat / ecapa_nat = cosine to the native reference voice of "
          "the target language and gender (leakage of the native voice into the output, lower is better); lid_tgt / "
          "lid_src = MMS-LID-4017 posterior of the target / enrollment language; dur = output seconds. All objective; no "
          "human listening test was run. Means; [95 % bootstrap CI] where n >= 20.",
          "", ("**English targets are outside IndicF5's 11 supported languages** — their numbers measure it out of scope."
               if MODEL == "indicf5" else f"{LABEL} lists (Indian) English among its languages."),
          "", "Source tables: `details_listen.csv` / `details_all.csv` in this folder (per clip; summary_*.csv derived).", ""]
    refs = load_refs()
    md += ["## Reference prompts (each part cut to <= 7.5 s; cut text = Whisper words)", ""]
    for p, r in refs.items():
        secs = [v["sec"] for v in r.values()]
        n_cut = sum(v["native"]["cut"] for v in r.values())
        e_cut = sum(v["enroll"]["cut"] for v in r.values())
        md.append(f"- {lab[p]}: {len(r)} prompts, {min(secs):.1f}-{max(secs):.1f} s (median {np.median(secs):.1f}); "
                  f"enrollment part cut in {e_cut}, native part cut in {n_cut}")
    md += ["- 1 zero-shot IndicF5: the whole enrollment clip (10.3-18.4 s), dataset transcript, not clipped", ""]
    for subset, title in [("listen", "Listening subset (45 items: 5 per direction, 15 per target language)"),
                          ("all", "All v4 items (360: 40 per direction, 120 per target language)")]:
        f = OUT / f"details_{subset}.csv"
        if not f.exists():
            md += [f"## {title}", "", "_not run yet_", ""]
            continue
        det = pd.read_csv(f)
        det["o"] = det.prompt.map(order)
        det = det.sort_values(["o", "tgt"])
        det["system"] = det.prompt.map(lab)
        md += [f"## {title}", "", "### Per system x target language", ""]
        md.append(fmt_table(per_system(det, ["system", "tgt"]), ["system", "tgt", "n"] + METRICS))
        md += ["### Per system, all targets", ""]
        md.append(fmt_table(per_system(det, ["system"]), ["system", "n"] + METRICS))
        others = []                                   # (name, details, system of each prompt, note)
        if subset == "listen":
            om = pd.concat([pd.read_csv(p) for p in sorted((RESULTS / "eval_omni_v4" / "base").glob("details_*_listen*.csv"))])
            others.append(("OmniVoice", om.drop_duplicates(["system", "key"]), OMNI,
                           f"OmniVoice prompts are the full 17.5-29 s pvc_mix; {LABEL} prompts are the 7.5 s-per-part cuts, "
                           "so the TTS AND the prompt length differ. n = 5 per direction: indicative only."))
        if MODEL != "indicf5" and (F5["indicf5"]["out"] / f"details_{subset}.csv").exists():
            others.append(("IndicF5", pd.read_csv(F5["indicf5"]["out"] / f"details_{subset}.csv"),
                           {p: f"indicf5/{p}" for p, _ in SYSTEMS},
                           "Same cut prompts, sentences, seeds and settings: only the checkpoint differs."))
        for oname, om, sysmap, note in others:
            cmp_rows = []
            for p, _ in SYSTEMS:
                a = det[det.prompt == p].set_index("key")
                b = om[om.system == sysmap[p]].set_index("key")
                k = a.index.intersection(b.index)
                if not len(k):
                    continue
                for t in ["hi", "ta", "en", "all"]:
                    kk = k if t == "all" else [x for x in k if a.loc[x, "tgt"] == t]
                    if not len(kk):
                        continue
                    row = {"system": lab[p], "tgt": t, "n": len(kk)}
                    for m in ["cer", "sim", "ecapa", "ecapa_nat", "lid_tgt"]:
                        row[f"{m} {LABEL}"] = f"{a.loc[kk, m].mean():.3f}"
                        row[f"{m} {oname}"] = f"{b.loc[kk, m].mean():.3f}"
                    cmp_rows.append(row)
            if cmp_rows:
                c = pd.DataFrame(cmp_rows)
                md += [f"### {LABEL} vs {oname} on the same items (same sentences, seeds, conversions)", "", note, ""]
                md.append(fmt_table(c, list(c.columns)))
        md += ["### Per direction (CER / sim)", ""]
        piv = det.pivot_table(index="system", columns="dgroup", values=["cer", "sim"], aggfunc="mean", sort=False)
        piv.columns = [f"{m} {d}" for m, d in piv.columns]
        piv = piv.round(3).reset_index()
        md.append(fmt_table(piv, list(piv.columns)))
        worst = det.sort_values("cer", ascending=False).head(8)
        md += ["### Highest-CER outputs (target text vs Whisper hypothesis)", ""]
        for _, r in worst.iterrows():
            md.append(f"- {r.system}, {r.key}: CER {r.cer:.3f}  \n  text: {r.text}  \n  heard: {r.hyp}")
        md.append("")
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {OUT / 'RESULTS.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "gen", "score", "page", "report"])
    ap.add_argument("--subset", choices=["listen", "all"], default="listen")
    ap.add_argument("--model", choices=list(F5), default="indicf5")
    args = ap.parse_args()
    configure(args.model)
    {"prep": prep, "gen": gen, "score": score, "page": page, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
