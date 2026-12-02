"""§4.1 W2 on the cluster: change one word of a real studio recording (IndicTTS Hindi / Tamil), keeping the rest of the recording.

    <Part 2 python> -m eval.experiments.ps_optional.realedit_job --stages select,encode,align,edit,measure --out {out}

The PS's wording is "an existing clean recording": a person's recording, not our own TTS. The recording is encoded by
OmniVoice's own codec (Higgs audio tokenizer, 25 frames a second), one word's frames are emptied and refilled under the
new sentence's text, and the result is put back into the *original* waveform (``splice``: the codec's audio only inside
the hole) or, as an arm, the whole edited grid is decoded (``full``: every sample through the codec).

Stages:
  select  per language, 60 IndicTTS sentences (6-14 words, 3-9 s), both genders; one word (not first or last, >= 3
          letters) replaced by an Aksharantar Indian-origin name of the same language (``Y``); another sentence of the
          same speaker is kept as a prompt. -> orig/*.wav (24 kHz), items.jsonl
  encode  codec tokens of every original and prompt -> tok/*.npy
  align   MMS (language adapter) alignment of the original to its text -> the replaced word's frames
  edit    arms: ``noref`` (no prompt: the recording's own frames are the only context; length by OmniVoice's weights),
          ``noref_learned`` (the length by W3's model), ``ref`` (a prompt of the same speaker's other sentence),
          ``noref_full`` (noref, whole grid decoded), ``codec`` (the original encoded and decoded, nothing edited: the
          control for codec traces), ``tts`` (the whole new sentence generated in the speaker's voice from the prompt:
          re-recording by TTS)
  measure Whisper free transcript and teacher-forced choice between the new and the old sentence; MMS GOP / forced
          choice of Y against the old word over the word's frames; the other words recovered; WavLM-SV and ECAPA cosine
          of the edited region (+/- 0.5 s) to the original recording; pitch / loudness / spectral jumps at the cuts
          (the original at the same places); the blind spectral finder.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import random
import re
import socket
import time
import unicodedata
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research import infill as G
from eval.experiments.ps_optional import edit as E
from eval.experiments.ps_optional.fixword_job import (
    XF_S,
    jumps,
    logmel,
    spectral_z,
    z_peaks,
)
from eval.experiments.ps_optional.probe_job import (
    Forced,
    Judges,
    align_words,
    ctc_ll,
    greedy_ids,
    word_core,
)
from eval.experiments.written_form.job import Ledger, chars_in, log, read_jsonl
from eval.experiments.written_form.keys import native_key

HERE = Path(__file__).resolve().parent
MMS_LANG = {"hi": "hin", "ta": "tam"}
ARMS = ("noref", "noref_learned", "ref", "noref_full", "codec", "tts")
# W2b: ``noref_slot`` (the hole by W3b's slot model: the length rule that passed W1d) and ``noref_rate`` (the new word's
# OmniVoice weight x the recording's frames per weight of its text)
SR = 24000


def write_audio(path, wave, rate):
    import soundfile as sf
    sf.write(str(path), np.asarray(wave, dtype=np.float32).reshape(-1), rate)


def read_audio(path):
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def resample(y, sr, to):
    if sr == to:
        return y
    import torch
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, to).numpy()


# ------------------------------------------------------------------------------------------------------------- select
def stage_select(out, manifest, names, per_lang=60, seed=4, file_index=0, max_s=9.0):
    import pyarrow.parquet as pq
    rng = random.Random(seed)
    items = []
    (out / "orig").mkdir(exist_ok=True)
    for lang, folder in (("hi", "indictts_hindi"), ("ta", "indictts_tamil")):
        files = sorted(glob.glob(str(Path(manifest["data"]["indictts"]) / folder / "data" / "*.parquet")))
        f = files[file_index]                                 # W2: the first file; W2b: a fresh one
        meta = pq.read_table(f, columns=["text", "gender"]).to_pylist()
        idx = list(range(len(meta)))
        rng.shuffle(idx)
        pool = [n for n in names if n["lang"] == lang]
        rng.shuffle(pool)
        chosen, prompts = [], {}
        for k in idx:
            text = unicodedata.normalize("NFC", meta[k]["text"]).strip()
            words = text.split()
            if not 6 <= len(words) <= 14 or re.search(r"[0-9०-९௦-௯A-Za-z]", text):
                continue
            g = meta[k]["gender"]
            if g not in prompts:                               # the first fitting sentence of a gender is its prompt
                prompts[g] = (k, text)
                continue
            opts = [i for i in range(1, len(words) - 1) if len(word_core(words[i])) >= 3]
            if not opts:
                continue
            i = rng.choice(opts)
            chosen.append((k, text, i, g))
            if len(chosen) >= per_lang:
                break
        rows = pq.read_table(f, columns=["audio"]).take([k for k, *_ in chosen] + [prompts[g][0] for g in sorted(prompts)]).column("audio").to_pylist()
        audio = {k: r for k, r in zip([k for k, *_ in chosen] + [prompts[g][0] for g in sorted(prompts)], rows)}
        for g, (k, _text) in prompts.items():
            y, sr = decode(audio[k]["bytes"])
            write_audio(out / "orig" / f"prompt_{lang}_{g}.wav", resample(y, sr, SR), SR)
        for n, (k, text, i, g) in enumerate(chosen):
            y, sr = decode(audio[k]["bytes"])
            y = resample(y, sr, SR)
            if not 3.0 <= y.size / SR <= max_s:
                continue
            words = text.split()
            core = word_core(words[i])
            new = pool[n % len(pool)]["gold"]
            new_latin = pool[n % len(pool)].get("latin")          # W2c: a brand Whisper may write in Latin
            new_words = words[:i] + [words[i].replace(core, new, 1)] + words[i + 1:]
            item = hashlib.sha1(f"w2|{lang}|{k}".encode()).hexdigest()[:10]
            write_audio(out / "orig" / f"{item}.wav", y, SR)
            items.append({"item": item, "lang": lang, "row": k, "gender": g, "text_old": text, "text_new": " ".join(new_words), "word": i, "old": core,
                              "new": new, "new_latin": new_latin, "prompt": f"prompt_{lang}_{g}", "prompt_text": prompts[g][1],
                              "seconds": round(y.size / SR, 3)})
    (out / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    log(stage="select", items=len(items))


def decode(b):
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


# ------------------------------------------------------------------------------------------------------- encode / tts
def load_model(manifest):
    import torch
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig
    model = OmniVoice.from_pretrained(manifest["models"]["tts"], device_map="cuda:0", dtype=torch.float16)
    return model, OmniVoiceGenerationConfig()


def encode(model, y):
    import torch
    hop = int(model.audio_tokenizer.config.hop_length)
    y = y[:y.size - y.size % hop]
    with torch.inference_mode():
        t = torch.from_numpy(y.astype(np.float32))[None].to(model.audio_tokenizer.device)
        return model.audio_tokenizer.encode(t.unsqueeze(0)).audio_codes.squeeze(0).to(torch.long).cpu(), y


def stage_encode(out, manifest, items):
    model, _ = load_model(manifest)
    (out / "tok").mkdir(exist_ok=True)
    for name in sorted({it["item"] for it in items} | {it["prompt"] for it in items}):
        y, _sr = read_audio(out / "orig" / f"{name}.wav")
        tok, _ = encode(model, y)
        np.save(out / "tok" / f"{name}.npy", tok.numpy().astype(np.int16))
    log(stage="encode", clips=len(list((out / "tok").glob("*.npy"))))


# -------------------------------------------------------------------------------------------------------------- align
def stage_align(out, manifest, items):
    led = Ledger(out / "align.jsonl")
    J = Judges(manifest)
    for it in items:
        if it["item"] in led.rows:
            continue
        y, sr = read_audio(out / "orig" / f"{it['item']}.wav")
        ml = MMS_LANG[it["lang"]]
        L = J.mms_emit(resample(y, sr, 16000), ml)
        words = [word_core(w) for w in it["text_old"].split()]
        spans = align_words(L, J.mms_vocab[ml], words)
        rec = {"id": it["item"], "aligned": bool(spans and it["word"] in spans),
                   "words_mms": [list(spans[i]) if spans and i in spans else None for i in range(len(words))]}
        if rec["aligned"]:
            a, b = spans[it["word"]]
            t0, t1 = a * 0.02, (b + 1) * 0.02
            rec.update(seconds=[round(t0, 3), round(t1, 3)], frames=[int(np.floor(t0 * 25)), int(np.ceil(t1 * 25)) - 1])
        led.add(rec)


# --------------------------------------------------------------------------------------------------------------- edit
def stage_edit(out, manifest, items, arms):
    import torch

    from eval.experiments.ps_optional.duration import Predictor
    led = Ledger(out / "edit.jsonl")
    al = Ledger(out / "align.jsonl").rows
    model, cfg = load_model(manifest)
    hop = int(model.audio_tokenizer.config.hop_length)
    w = model.duration_estimator.calculate_total_weight
    pred = Predictor()
    pred_slot = Predictor(HERE / "inputs" / "duration_w3b.pkl")
    prompts = {}
    (out / "raw").mkdir(exist_ok=True)
    for it in items:
        if not al.get(it["item"], {}).get("aligned"):
            continue
        y, _ = read_audio(out / "orig" / f"{it['item']}.wav")
        tok = torch.from_numpy(np.load(out / "tok" / f"{it['item']}.npy").astype(np.int64))
        y = y[:tok.size(-1) * hop]
        T = int(tok.size(-1))
        s, e = al[it["item"]]["frames"]
        e = min(e, T - 1)
        for arm in arms:
            rid = f"{it['item']}_{arm}"
            if rid in led.rows:
                continue
            seed = int(hashlib.sha1(f"4|w2|{it['item']}".encode()).hexdigest()[:8], 16)
            torch.manual_seed(seed)
            t0 = time.time()
            rec = {"id": rid, "item": it["item"], "arm": arm}
            if arm == "orig":
                continue
            if arm == "codec":
                wave = np.asarray(G.decode(model, tok), dtype=np.float32).reshape(-1)
            elif arm == "tts":
                if it["prompt"] not in prompts:
                    prompts[it["prompt"]] = model.create_voice_clone_prompt(ref_audio=str(out / "orig" / f"{it['prompt']}.wav"),
                                                                            ref_text=it["prompt_text"])
                wave = np.asarray(model.generate(text=it["text_new"], language=it["lang"], voice_clone_prompt=prompts[it["prompt"]])[0],
                                  dtype=np.float32).reshape(-1)
            else:
                if arm == "noref_learned":
                    words = [word_core(x) for x in it["text_old"].split()]
                    frames = [f if f is not None else [0, 0] for f in al[it["item"]]["words_mms"]]
                    dur = pred(words, frames, it["word"], it["new"])
                    t_start = al[it["item"]]["seconds"][0]
                    L = max(1, int(np.ceil((t_start + dur) * 25)) - int(np.floor(t_start * 25)))
                elif arm in ("noref_slot", "noref_guard"):
                    words = [word_core(x) for x in it["text_old"].split()]
                    dur = pred_slot(words, al[it["item"]]["words_mms"], it["word"], it["new"])
                    t_start = al[it["item"]]["seconds"][0]
                    L = max(1, int(np.ceil((t_start + dur) * 25)) - int(np.floor(t_start * 25)))
                    if arm == "noref_guard":                   # W2c: length policy v2's Tamil guard (W8), max(slot, rate)
                        L = max(L, max(1, int(round(w(it["new"]) * T / max(w(it["text_old"]), 1e-6)))))  # noqa: RUF046 - value may be a numpy scalar
                elif arm == "noref_rate":
                    L = max(1, int(round(w(it["new"]) * T / max(w(it["text_old"]), 1e-6))))  # noqa: RUF046 - value may be a numpy scalar
                else:
                    L = max(1, int(round((e - s + 1) * w(it["new"]) / max(w(it["old"]), 1e-6))))  # noqa: RUF046 - value may be a numpy scalar
                b = E.hole_bounds(T, s, e, 3, L)
                prompt = None
                if arm == "ref":
                    if it["prompt"] not in prompts:
                        prompts[it["prompt"]] = model.create_voice_clone_prompt(ref_audio=str(out / "orig" / f"{it['prompt']}.wav"),
                                                                                ref_text=it["prompt_text"])
                    prompt = prompts[it["prompt"]]
                _new_tok, new_raw = E.edit(model, cfg, prompt, tok, b, it["text_new"], it["lang"])
                if arm == "noref_full":
                    wave = new_raw
                    rec.update(cut1_s=round(b["a"] * hop / SR, 4), cut2_s=round(b["b_new"] * hop / SR, 4))
                else:
                    sp = E.splice(y, new_raw, b, hop, int(XF_S * SR))
                    wave = sp["wave"]
                    rec.update(cut1_s=round(sp["cut1"] / SR, 4), cut2_s=round(sp["cut2"] / SR, 4),
                               kept_identical=bool(np.array_equal(wave[:sp["kept_before"]], y[:sp["kept_before"]])
                                                   and np.array_equal(wave[sp["kept_after"]:], y[sp["src_after"]:])))
                rec.update(new_len=L, bounds=b, src_cut2_s=round(b["b_src"] * hop / SR, 4))
            torch.cuda.synchronize()
            write_audio(out / "raw" / f"{rid}.wav", wave, SR)
            rec.update(gen_seconds=round(time.time() - t0, 3), seconds=round(wave.size / SR, 3))
            led.add(rec)
    log(stage="edit", clips=len(led.rows))


def stage_eq(out, manifest, items, src_out):
    """W2d: ``noref_slot_eq`` = the source run's ``noref_slot`` edit with the codec's local colour undone in its region
    (``edit.codec_eq``); the originals are linked into ``out/orig`` for the measure stage."""
    led = Ledger(out / "edit.jsonl")
    src_eds = Ledger(src_out / "edit.jsonl").rows
    (out / "raw").mkdir(exist_ok=True)
    (out / "orig").mkdir(exist_ok=True)
    for it in items:
        i = it["item"]
        dst = out / "orig" / f"{i}.wav"
        if not dst.exists() and (src_out / "orig" / f"{i}.wav").exists():
            dst.symlink_to(src_out / "orig" / f"{i}.wav")
        e = src_eds.get(f"{i}_noref_slot")
        rid = f"{i}_noref_slot_eq"
        if not e or rid in led.rows or not (src_out / "raw" / f"{i}_codec.wav").exists():
            continue
        y, _ = read_audio(src_out / "raw" / f"{i}_noref_slot.wav")
        yo, _ = read_audio(src_out / "orig" / f"{i}.wav")
        yc, _ = read_audio(src_out / "raw" / f"{i}_codec.wav")
        res = E.codec_eq(y, yo, yc, e["cut1_s"], e["cut2_s"], e["src_cut2_s"], SR)
        write_audio(out / "raw" / f"{rid}.wav", res["wave"], SR)
        r0, r1 = res.get("region", [0, 0])
        same_out = bool(np.array_equal(res["wave"][:r0], y[:r0]) and np.array_equal(res["wave"][r1:], y[r1:]))
        led.add(dict(e, id=rid, arm="noref_slot_eq", eq_applied=res["applied"], eq_region=[r0, r1], H_mean_db=res.get("H_mean_db"),
                     H_range_db=res.get("H_range_db"), kept_identical=bool(e.get("kept_identical")) and same_out))
    log(stage="eq", clips=len(led.rows))


# ------------------------------------------------------------------------------------------------------------ measure
def stage_measure(out, manifest, items):
    import torch
    import torch.nn.functional as F
    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import AutoFeatureExtractor, WavLMForXVector

    from eval.experiments.prosody_research import pitch as PT
    led = Ledger(out / "measure.jsonl")
    eds = Ledger(out / "edit.jsonl").rows
    by_item = {it["item"]: it for it in items}
    todo = [{"id": f"{i}_orig", "item": i, "arm": "orig"} for i in by_item] + list(eds.values())
    todo = [r for r in todo if r["id"] not in led.rows]
    log(stage="measure", todo=len(todo))
    J, W = Judges(manifest), Forced(manifest)
    cache = Path(os.environ["XDG_CACHE_HOME"]) / "ecapa"
    cache.mkdir(parents=True, exist_ok=True)
    ecapa = EncoderClassifier.from_hparams(source=manifest["models"]["ecapa"], savedir=str(cache),
                                          overrides={"pretrained_path": manifest["models"]["ecapa"]}, run_opts={"device": "cuda"})
    sv_fx = AutoFeatureExtractor.from_pretrained(manifest["models"]["wavlm_sv"])
    sv = WavLMForXVector.from_pretrained(manifest["models"]["wavlm_sv"]).to("cuda").eval()

    def vec_ecapa(x):
        x = x / (np.max(np.abs(x)) + 1e-7) * 0.9
        with torch.inference_mode():
            return F.normalize(ecapa.encode_batch(torch.tensor(x)[None].to("cuda")).squeeze(), dim=-1)

    def vec_sv(x):
        inp = sv_fx(x, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            return F.normalize(sv(**inp).embeddings.squeeze(0), dim=-1)

    orig_vecs = {}
    for r in todo:
        it = by_item[r["item"]]
        lang, ml = it["lang"], MMS_LANG[it["lang"]]
        path = out / "orig" / f"{it['item']}.wav" if r["arm"] == "orig" else out / "raw" / f"{r['id']}.wav"
        y, sr = read_audio(path)
        x = resample(y, sr, 16000)
        rec = {"id": r["id"], "item": it["item"], "arm": r["arm"]}
        rec["wfc"] = W.score(x, lang, [it["text_new"], it["text_old"]])
        feats = W.proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.inference_mode():
            ids = W.model.generate(input_features=feats, language=lang, task="transcribe", max_new_tokens=200)
        rec["whisper"] = W.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        heard = {native_key(t) for t in re.sub(r"[^\wऀ-ॿ஀-௿ ]", " ", rec["whisper"]).split()}
        others = [word_core(t) for k, t in enumerate(it["text_new"].split()) if k != it["word"]]
        rec["carrier"] = round(sum(native_key(t) in heard for t in others) / max(1, len(others)), 4)
        rec["new_heard"] = native_key(it["new"]) in heard or bool(it.get("new_latin") and it["new_latin"].lower() in
                                                                   {t.lower() for t in re.sub(r"[^\w ]", " ", rec["whisper"]).split()})
        L = J.mms_emit(x, ml)
        spans = align_words(L, J.mms_vocab[ml], [word_core(t) for t in it["text_new"].split()])
        if spans and it["word"] in spans:
            a, b = spans[it["word"]]
            lo, hi = max(0, a - 5), min(L.shape[0], b + 6)
            win = L[lo:hi]
            rec["ll_new"] = ctc_ll(win, chars_in(it["new"], J.mms_vocab[ml]), J.mms_vocab[ml]["<pad>"])
            rec["ll_old"] = ctc_ll(win, chars_in(it["old"], J.mms_vocab[ml]), J.mms_vocab[ml]["<pad>"])
            rec["heard_mms"] = greedy_ids(win, J.inv[ml], J.mms_vocab[ml]["<pad>"])
            ra, rb = max(0, int((a * 0.02 - 0.5) * 16000)), min(x.size, int(((b + 1) * 0.02 + 0.5) * 16000))
            if it["item"] not in orig_vecs:
                yo, so = read_audio(out / "orig" / f"{it['item']}.wav")
                xo = resample(yo, so, 16000)
                orig_vecs[it["item"]] = (vec_ecapa(xo), vec_sv(xo))
            ve, vs = orig_vecs[it["item"]]
            if rb - ra > 8000:
                rec["ecapa_region"] = round(float((vec_ecapa(x[ra:rb]) * ve).sum()), 4)
                rec["sv_region"] = round(float((vec_sv(x[ra:rb]) * vs).sum()), 4)
            rec["ecapa_clip"] = round(float((vec_ecapa(x) * ve).sum()), 4)
            rec["sv_clip"] = round(float((vec_sv(x) * vs).sum()), 4)
        mel = logmel(y, sr)
        rec["z_peaks"] = z_peaks(mel)
        e = eds.get(r["id"], {})
        places = [e["cut1_s"], e["cut2_s"]] if e.get("cut1_s") is not None else []
        if places:
            f0 = PT.track(y, sr)
            rec["seams"] = [dict(t=t, **jumps(y, sr, t, f0), spec_z=spectral_z(mel, t)) for t in places]
            yo, so = read_audio(out / "orig" / f"{it['item']}.wav")
            f0o, melo = PT.track(yo, so), logmel(yo, so)
            src_places = [e["cut1_s"], e["src_cut2_s"]]
            rec["seams_orig"] = [dict(t=t, **jumps(yo, so, t, f0o), spec_z=spectral_z(melo, t)) for t in src_places]
        led.add(rec)


def stage_spans(out, manifest, items, src_run=None):
    """The new word's MMS span in each `tts` clip (for the cut-and-paste listening controls). Reads clips from
    ``src_run`` of the workspace when given."""
    src = Path(manifest["remote_workspace"]) / "runs" / src_run / "out" if src_run else out
    led = Ledger(out / "spans.jsonl")
    J = Judges(manifest)
    for it in items:
        rid = f"{it['item']}_tts"
        if rid in led.rows or not (src / "raw" / f"{rid}.wav").exists():
            continue
        y, sr = read_audio(src / "raw" / f"{rid}.wav")
        ml = MMS_LANG[it["lang"]]
        L = J.mms_emit(resample(y, sr, 16000), ml)
        spans = align_words(L, J.mms_vocab[ml], [word_core(t) for t in it["text_new"].split()])
        led.add({"id": rid, "span": list(spans[it["word"]]) if spans and it["word"] in spans else None})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", default="select,encode,align,edit,measure")
    p.add_argument("--names", type=Path, default=HERE / "inputs" / "realedit_names.jsonl")
    p.add_argument("--per-lang", type=int, default=60)
    p.add_argument("--arms", nargs="*", default=list(ARMS))
    p.add_argument("--file-index", type=int, default=0, help="which IndicTTS parquet the sentences come from")
    p.add_argument("--max-seconds", type=float, default=9.0, help="longest sentence kept (W2: 9; W2b: 12)")
    p.add_argument("--source-run", help="spans: read the items and clips of this run")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ["RESEARCH_RUN_CODE"] = str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code")
    a.out.mkdir(parents=True, exist_ok=True)
    names = read_jsonl(a.names)
    for st in a.stages.split(","):
        t0 = time.time()
        base = Path(manifest["remote_workspace"]) / "runs" / a.source_run / "out" if a.source_run else a.out
        items = read_jsonl(base / "items.jsonl") if st != "select" else None
        if st == "select":
            stage_select(a.out, manifest, names, a.per_lang, file_index=a.file_index, max_s=a.max_seconds)
        elif st == "encode":
            stage_encode(a.out, manifest, items)
        elif st == "align":
            stage_align(a.out, manifest, items)
        elif st == "edit":
            stage_edit(a.out, manifest, items, a.arms)
        elif st == "measure":
            stage_measure(a.out, manifest, items)
        elif st == "eq":
            stage_eq(a.out, manifest, items, base)
        elif st == "spans":
            stage_spans(a.out, manifest, items, a.source_run)
        else:
            raise SystemExit(f"unknown stage {st}")
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
