"""§4.1 W1 on the cluster: names said wrong in Part 2 voices, fixed by regenerating only the name's frames.

    <Part 2 python> -m eval.experiments.ps_optional.fixword_job --voices member_k_pvcmix --stages src,align,edit,measure --out {out}

Stages (each resumes from its own output file; all writes stay in ``--out``):
  src      per item and voice, one seed: ``src`` the reply with the wrong form W (the "existing recording") and ``regen``
           the reply with the gold form G under the same seed (re-recording the whole reply: the control). OmniVoice's
           own sampler through R03's ``infill.whole`` (parity-checked equal to the package); the finished grid and the
           raw decode are kept.
  align    MMS (the reply's language adapter) force-aligns the source's raw decode to its text (W in native script;
           a Latin W by IndicXlit's top choice) -> the name's frames in the codec's 25 Hz grid.
  edit     the arms of ``ARMS``: the name's frames +/- a margin emptied, refilled under the gold text of the whole
           reply (``edit.edit``), spliced back into the source waveform (``edit.splice``: outside the hole every
           sample is the source's own).
  paste    (W6, ``--arms paste paste_wide``) no infill: the source with the wrong name's MMS span replaced by `regen`'s
           MMS span of the gold name (5 ms crossfades), optionally both widened; the source's jumps at the same places.
  measure  every clip (src, regen, edits; raw decodes at 16 kHz): Whisper large-v3 free transcript and teacher-forced
           choice between the gold and the wrong reply (J3); MMS GOP of the gold and the wrong spelling over the name's
           frames (aligned to the gold text) and their forced choice (J2); the Hindi IPA recogniser's choice (J1, Hindi);
           MMS-eng GOP of a Latin name; ECAPA cosine of the clip and of the name's region to the prompt; pitch,
           loudness and spectral jumps at the edit's two cuts (src: the same places; regen: the name's own edges).

Indic-Transcribe is never loaded. No clip is chosen among others: every arm is measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
import unicodedata
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research import infill as G
from eval.experiments.prosody_research import pitch as PT
from eval.experiments.ps_optional import edit as E
from eval.experiments.ps_optional.probe_job import (
    J1_CONVENTIONS,
    Forced,
    Judges,
    align_words,
    ctc_ll,
    deva_sounds,
    greedy_ids,
    j1_variants,
)
from eval.experiments.written_form.job import (
    Ledger,
    chars_in,
    log,
    read_jsonl,
    voice_path,
    voices,
)

HERE = Path(__file__).resolve().parent
MMS_LANG = {"hi": "hin", "ta": "tam"}
MARGIN = 3                      # frames (120 ms) emptied on each side of the word
XF_S = 0.020                    # crossfade on held frames
GOP_PAD = 5                     # MMS frames (100 ms) around the name for GOP
ARMS = {
    "same":     {"margin": MARGIN, "length": "same", "text": "gold", "neg": 0.0},   # the hole keeps the wrong word's frames
    "rule":     {"margin": MARGIN, "length": "rule", "text": "gold", "neg": 0.0},   # PRIMARY: frames x weight(G) / weight(W)
    "rate":     {"margin": MARGIN, "length": "rate", "text": "gold", "neg": 0.0},   # weight(G) x the reply's frames per weight
    "rule_neg": {"margin": MARGIN, "length": "rule", "text": "gold", "neg": 1.0},   # + a row under the wrong text, pushed away
    "wide":     {"margin": 6, "length": "rule", "text": "gold", "neg": 0.0},        # a 240 ms margin
    "ident":    {"margin": MARGIN, "length": "same", "text": "wrong", "neg": 0.0},  # refilled with the wrong text: the edit's footprint
    "learned":  {"margin": MARGIN, "length": "learned", "text": "gold", "neg": 0.0},  # W3's model: the gold word's length here
    "learned_slot": {"margin": MARGIN, "length": "learned_slot", "text": "gold", "neg": 0.0},  # W3b: the gold word's slot
    "slot_guard": {"margin": MARGIN, "length": "slot_guard", "text": "gold", "neg": 0.0},     # W8: max(learned_slot, rate)
    # T1: the shipped tool (``fix_word.fix``) on the source's waveform: re-encoded by the codec, aligned, learned slot
    "tool":       {"text": "gold", "tool": True},
    # W6, no infill: the name cut out of `regen` and pasted over the wrong name (``stage_paste``); `paste` is the
    # listening packs' cut-paste control, `paste_wide` gives the splice the edit's room (both spans +/- MARGIN frames)
    "paste":      {"text": "gold", "paste_pad_s": 0.0},
    "paste_wide": {"text": "gold", "paste_pad_s": MARGIN / 25},
}
DEFAULT_ARMS = ["same", "rule", "rate", "rule_neg", "wide", "ident"]


def seed_for(item, voice) -> int:
    return int(hashlib.sha1(f"4|ps_optional|w1|{item}|{voice}".encode()).hexdigest()[:8], 16)


def rid(item, voice, arm) -> str:
    return hashlib.sha1(f"w1|{item}|{voice}|{arm}".encode()).hexdigest()[:16]


def requests(items, voice_names, arms):
    out = []
    for it in items:
        lang = it["pair"][:2]
        for vn in voice_names:
            voice = f"{vn}_{lang}"
            base = {"item": it["item"], "pair": it["pair"], "kind": it["kind"], "voice": voice, "language": lang, "seed": seed_for(it["item"], voice)}
            out.append(dict(base, id=rid(it["item"], voice, "src"), arm="src", text=it["text_wrong"]))
            out.append(dict(base, id=rid(it["item"], voice, "regen"), arm="regen", text=it["text_gold"]))
            for arm in arms:
                out.append(dict(base, id=rid(it["item"], voice, arm), arm=arm, source=rid(it["item"], voice, "src"),
                                text=it["text_gold"] if ARMS[arm]["text"] == "gold" else it["text_wrong"]))
    return out


def write_audio(path, wave, rate, flac=False):
    import soundfile as sf
    sf.write(str(path), np.asarray(wave, dtype=np.float32).reshape(-1), rate, format="FLAC" if flac else "WAV")


def read_audio(path):
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def to16k(y, sr):
    if sr == 16000:
        return y
    import torch
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000).numpy()


def load_tts(manifest, vids):
    import torch
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig
    model = OmniVoice.from_pretrained(manifest["models"]["tts"], device_map="cuda:0", dtype=torch.float16)
    V, prompts = voices(), {}
    for vid in sorted(vids):
        path = voice_path(manifest, V[vid])
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != V[vid]["sha256"]:
            raise SystemExit(f"voice {vid}: file digest differs from the registry")
        prompts[vid] = model.create_voice_clone_prompt(ref_audio=str(path), ref_text=V[vid]["text"])
    return model, prompts, OmniVoiceGenerationConfig()


# ---------------------------------------------------------------------------------------------------------------- src
def stage_src(out, reqs, manifest):
    import torch
    led = Ledger(out / "tts.jsonl")
    todo = [r for r in reqs if r["arm"] in ("src", "regen") and r["id"] not in led.rows]
    log(stage="src", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    for d in ("raw", "wav", "tok"):
        (out / d).mkdir(exist_ok=True)
    model, prompts, cfg = load_tts(manifest, {r["voice"] for r in todo})
    rate, hop = int(model.sampling_rate), int(model.audio_tokenizer.config.hop_length)
    for n, r in enumerate(todo):
        torch.manual_seed(r["seed"])
        t0 = time.time()
        final, raw, _facts, tokens = G.whole(model, dict(r, grid={}), prompts[r["voice"]], cfg)
        torch.cuda.synchronize()
        if raw.size != tokens.size(-1) * hop:
            raise ValueError(f"{r['id']}: raw decode of {raw.size} samples for {tokens.size(-1)} frames")
        write_audio(out / "raw" / f"{r['id']}.flac", raw, rate, flac=True)
        write_audio(out / "wav" / f"{r['id']}.wav", final, rate)
        np.save(out / "tok" / f"{r['id']}.npy", tokens.numpy().astype(np.int16))
        led.add({"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"], "frames": int(tokens.size(-1)), "rate": rate, "hop": hop,
                     "raw_seconds": round(raw.size / rate, 3), "seconds": round(final.size / rate, 3), "gen_seconds": round(time.time() - t0, 3)})
        if n % 50 == 0:
            log(stage="src", done=n, of=len(todo))
    del model
    torch.cuda.empty_cache()


# -------------------------------------------------------------------------------------------------------------- align
def stage_align(out, reqs, manifest, items, src_out):
    led = Ledger(out / "align.jsonl")
    tts = Ledger(src_out / "tts.jsonl").rows
    todo = [r for r in reqs if r["arm"] == "src" and r["id"] in tts and r["id"] not in led.rows]
    log(stage="align", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    J = Judges(manifest)
    by_item = {it["item"]: it for it in items}
    for r in sorted(todo, key=lambda r: r["language"]):
        it = by_item[r["item"]]
        y, sr = read_audio(src_out / "raw" / f"{r['id']}.flac")
        ml = MMS_LANG[r["language"]]
        L = J.mms_emit(to16k(y, sr), ml)
        words = it["align_wrong"].split()
        spans = align_words(L, J.mms_vocab[ml], words)
        rec = {"id": r["id"], "aligned": bool(spans and it["word"] in spans),
                   "words_mms": [list(spans[i]) if spans and i in spans else None for i in range(len(words))]}
        if rec["aligned"]:
            a, b = spans[it["word"]]
            t0, t1 = a * 0.02, (b + 1) * 0.02
            T = tts[r["id"]]["frames"]
            s, e = int(np.floor(t0 * 25)), min(T - 1, int(np.ceil(t1 * 25)) - 1)
            rec.update(mms=[a, b], seconds=[round(t0, 3), round(t1, 3)], frames=[s, max(s, e)])
        led.add(rec)


# --------------------------------------------------------------------------------------------------------------- edit
PREDICT = {}


def learned_frames(it, al, model="duration_w3.pkl") -> int:
    """W3's model (``duration.Predictor``): the gold word's aligned duration given its neighbours' in the source,
    turned into codec frames the way the wrong word's were (start at the same time, floor / ceil). ``duration_w3b.pkl``:
    the word's slot instead (W3b)."""
    from eval.experiments.ps_optional.duration import Predictor
    if model not in PREDICT:
        PREDICT[model] = Predictor(HERE / "inputs" / model)
    predictor = PREDICT[model]
    words = it["align_wrong"].split()
    frames = al["words_mms"]
    if any(f is None for i, f in enumerate(frames) if i != it["word"]):
        frames = [f if f is not None else [0, 0] for f in frames]
    dur = predictor(words, frames, it["word"], it["gold"])
    if dur is None:
        raise ValueError(f"{it['item']}: no duration")
    t0 = al["seconds"][0]
    return max(1, int(np.ceil((t0 + dur) * 25)) - int(np.floor(t0 * 25)))


def new_length(model, arm, it, src_frames, s, e, al=None):
    w = model.duration_estimator.calculate_total_weight
    if arm["length"] == "learned":
        return learned_frames(it, al)
    if arm["length"] == "learned_slot":
        return learned_frames(it, al, "duration_w3b.pkl")
    if arm["length"] == "slot_guard":
        rate = max(1, int(round(w(it["gold"]) * src_frames / max(w(it["text_wrong"]), 1e-6))))  # noqa: RUF046 - value may be a numpy scalar
        return max(learned_frames(it, al, "duration_w3b.pkl"), rate)
    if arm["length"] == "same":
        return e - s + 1
    if arm["length"] == "rule":
        return max(1, int(round((e - s + 1) * w(it["gold"]) / max(w(it["wrong"]), 1e-6))))  # noqa: RUF046 - value may be a numpy scalar
    if arm["length"] == "rate":
        return max(1, int(round(w(it["gold"]) * src_frames / max(w(it["text_wrong"]), 1e-6))))  # noqa: RUF046 - value may be a numpy scalar
    raise ValueError(arm["length"])


def stage_edit(out, reqs, manifest, items, arms, src_out):
    import torch
    led = Ledger(out / "edit.jsonl")
    al = Ledger(out / "align.jsonl").rows
    todo = [r for r in reqs if r["arm"] in arms and r["id"] not in led.rows and al.get(r["source"], {}).get("aligned")]
    log(stage="edit", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    model, prompts, cfg = load_tts(manifest, {r["voice"] for r in todo})
    rate, hop = int(model.sampling_rate), int(model.audio_tokenizer.config.hop_length)
    by_item = {it["item"]: it for it in items}
    for n, r in enumerate(todo):
        it, arm = by_item[r["item"]], ARMS[r["arm"]]
        src_tok = torch.from_numpy(np.load(src_out / "tok" / f"{r['source']}.npy").astype(np.int64))
        src_raw, _ = read_audio(src_out / "raw" / f"{r['source']}.flac")
        T = int(src_tok.size(-1))
        s, e = al[r["source"]]["frames"]
        L = new_length(model, arm, it, T, s, e, al[r["source"]])
        b = E.hole_bounds(T, s, e, arm["margin"], L)
        torch.manual_seed(r["seed"])
        t0 = time.time()
        neg = it["text_wrong"] if arm["neg"] else None
        _tokens, new_raw = E.edit(model, cfg, prompts[r["voice"]], src_tok, b, r["text"], r["language"], neg, arm["neg"])
        torch.cuda.synchronize()
        sp = E.splice(src_raw, new_raw, b, hop, int(XF_S * rate))
        wave = sp["wave"]
        same_before = bool(np.array_equal(wave[:sp["kept_before"]], src_raw[:sp["kept_before"]]))
        same_after = bool(np.array_equal(wave[sp["kept_after"]:], src_raw[sp["src_after"]:]))
        (out / "raw").mkdir(exist_ok=True)
        (out / "wav").mkdir(exist_ok=True)
        write_audio(out / "raw" / f"{r['id']}.flac", wave, rate, flac=True)
        final = model._post_process_audio(wave[None].copy(), ref_rms=prompts[r["voice"]].ref_rms, gen_config=cfg).squeeze(0)
        write_audio(out / "wav" / f"{r['id']}.wav", final, rate)
        led.add({"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"], "source": r["source"], "word_frames": [s, e], "new_len": L,
                     "bounds": b, "cut1_s": round(sp["cut1"] / rate, 4), "cut2_s": round(sp["cut2"] / rate, 4),
                     "src_cut2_s": round(b["b_src"] * hop / rate, 4), "kept_identical": same_before and same_after,
                     "raw_seconds": round(wave.size / rate, 3), "gen_seconds": round(time.time() - t0, 3)})
        if n % 50 == 0:
            log(stage="edit", done=n, of=len(todo))
    del model
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ measure
def jumps(y, sr, t, track=None):
    """Pitch (semitones), loudness (dB) and spectral jumps across time ``t`` (s): 80 ms of voiced pitch, 40 ms of level
    and the log-mel distance between the 10 ms frames on either side, z-scored against the clip's own adjacent-frame
    distances."""
    f0 = track if track is not None else PT.track(y, sr)
    st = PT.semitones(f0)
    hop = PT.HOP_S
    k = int(round(t / hop))  # noqa: RUF046 - value may be a numpy scalar
    before, after = st[max(0, k - 8):k], st[k:k + 8]
    before, after = before[np.isfinite(before)], after[np.isfinite(after)]
    pitch = float(abs(np.median(after) - np.median(before))) if before.size >= 3 and after.size >= 3 else None
    n = int(0.04 * sr)
    i = int(t * sr)
    seg = lambda a, b: float(10 * np.log10(np.mean(y[max(0, a):max(0, b)] ** 2) + 1e-10)) if b > a else None
    lb, la = seg(i - n, i), seg(i, i + n)
    loud = abs(la - lb) if lb is not None and la is not None else None
    return {"pitch": None if pitch is None else round(pitch, 3), "loud": None if loud is None else round(loud, 3)}


def spectral_z(mel, t, frame_s=0.010):
    d = np.linalg.norm(np.diff(mel, axis=0), axis=1)
    k = int(round(t / frame_s))  # noqa: RUF046 - value may be a numpy scalar
    if k <= 0 or k >= d.size:
        return None
    med, mad = np.median(d), np.median(np.abs(d - np.median(d))) + 1e-6
    return round(float((d[max(0, k - 1):k + 1].max() - med) / (1.4826 * mad)), 3)


def z_peaks(mel, frame_s=0.010, edge_s=0.2, k=3, gap_s=0.1):
    """A blind edit finder: the times of the ``k`` largest robust z-scores of the log-mel change between adjacent 10 ms
    frames, at least ``gap_s`` apart, ignoring the first and last ``edge_s`` (it is told nothing about where an edit is)."""
    d = np.linalg.norm(np.diff(mel, axis=0), axis=1)
    med, mad = np.median(d), np.median(np.abs(d - np.median(d))) + 1e-6
    z = (d - med) / (1.4826 * mad)
    e = int(edge_s / frame_s)
    order = np.argsort(-z)
    out = []
    for i in order:
        if i < e or i >= z.size - e or any(abs(i - j) * frame_s < gap_s for j, _ in out):
            continue
        out.append((int(i), float(z[i])))
        if len(out) >= k:
            break
    return [{"t": round((i + 1) * frame_s, 3), "z": round(v, 3)} for i, v in out]


def logmel(y, sr):
    import torch
    import torchaudio
    m = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=400, hop_length=int(0.010 * sr), n_mels=40)(torch.from_numpy(y))
    return torch.log(m + 1e-6).T.numpy()


def stage_paste(out, reqs, arms, src_out):
    """W6: the naive alternative to the infill. Needs the source run's align (the wrong name's MMS span in `src`) and
    measure (the gold name's MMS span in `regen`) rows; writes the clips to ``out/raw`` and rows to ``out/edit.jsonl``
    with the cut places in the new waveform and the source's own jumps at its two cut places (``src_seams``)."""
    from eval.experiments.ps_optional.pack import cut_paste
    led = Ledger(out / "edit.jsonl")
    al = Ledger(src_out / "align.jsonl").rows
    mea = Ledger(src_out / "measure.jsonl").rows
    regen_of = lambda r: rid(r["item"], r["voice"], "regen")
    todo = [r for r in reqs if r["arm"] in arms and "paste_pad_s" in ARMS[r["arm"]] and r["id"] not in led.rows
            and al.get(r["source"], {}).get("aligned") and mea.get(regen_of(r), {}).get("name_mms")]
    log(stage="paste", todo=len(todo), done=len(led.rows))
    (out / "raw").mkdir(exist_ok=True)
    for n, r in enumerate(todo):
        t0 = time.time()
        pad = ARMS[r["arm"]]["paste_pad_s"]
        reg = regen_of(r)
        ys, sr = read_audio(src_out / "raw" / f"{r['source']}.flac")
        yr, sr2 = read_audio(src_out / "raw" / f"{reg}.flac")
        if sr2 != sr:
            raise ValueError(f"{r['id']}: rates {sr} / {sr2}")
        s0, s1 = al[r["source"]]["seconds"]
        a0, b0 = mea[reg]["name_mms"]
        s_span = [max(0.0, s0 - pad), min(ys.size / sr, s1 + pad)]
        r_span = [max(0.0, a0 * 0.02 - pad), min(yr.size / sr, (b0 + 1) * 0.02 + pad)]
        wave = cut_paste(ys, yr, s_span, r_span, sr)
        i0, i1 = int(s_span[0] * sr), int(s_span[1] * sr)
        j0, j1 = int(r_span[0] * sr), int(r_span[1] * sr)
        # cut_paste: new = src[:i0-xf] + regen[j0:j1] (its first / last xf samples crossfaded with src[i0-xf:i0] /
        # src[i1:i1+xf]) + src[i1+xf:]; the cuts are the crossfades' centres
        xf = int(0.005 * sr)
        k1 = i0 - xf + (j1 - j0)                             # first new sample that is src[i1 + xf]
        kept = bool(np.array_equal(wave[:i0 - xf], ys[:i0 - xf]) and np.array_equal(wave[k1:], ys[i1 + xf:]))
        cut1, cut2 = (i0 - xf / 2) / sr, (k1 - xf / 2) / sr
        f0 = PT.track(ys, sr)
        mel = logmel(ys, sr)
        src_seams = [dict(t=round(t, 4), **jumps(ys, sr, t, f0), spec_z=spectral_z(mel, t))
                     for t in ((i0 - xf / 2) / sr, (i1 + xf / 2) / sr)]
        write_audio(out / "raw" / f"{r['id']}.flac", wave, sr, flac=True)
        led.add({"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"], "source": r["source"], "regen": reg,
                     "src_span": [round(x, 4) for x in s_span], "regen_span": [round(x, 4) for x in r_span],
                     "cut1_s": round(cut1, 4), "cut2_s": round(cut2, 4), "kept_identical": kept, "src_seams": src_seams,
                     "raw_seconds": round(wave.size / sr, 3), "gen_seconds": round(time.time() - t0, 3)})
        if n % 100 == 0:
            log(stage="paste", done=n, of=len(todo))


def stage_tool(out, reqs, manifest, items, src_out):
    """T1: ``fix_word.fix`` (the shipped tool) on each source's raw decode, as a user would run it: the waveform
    re-encoded by the codec, the words aligned again, W3b's slot, the voice's prompt, the request's seed. Clips to
    ``out/raw``, rows to ``out/edit.jsonl`` (cut places, kept_identical) for the measure stage."""
    from eval.experiments.ps_optional import fix_word as T
    from eval.experiments.ps_optional.duration import Predictor
    led = Ledger(out / "edit.jsonl")
    todo = [r for r in reqs if ARMS.get(r["arm"], {}).get("tool") and r["id"] not in led.rows and (src_out / "raw" / f"{r['source']}.flac").exists()]
    log(stage="tool", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    model, prompts, cfg = load_tts(manifest, {r["voice"] for r in todo})
    aligner = T.Aligner(manifest["models"]["mms"])
    pred = Predictor(HERE / "inputs" / "duration_w3b.pkl")
    by_item = {it["item"]: it for it in items}
    (out / "raw").mkdir(exist_ok=True)
    for n, r in enumerate(todo):
        it = by_item[r["item"]]
        y, sr = read_audio(src_out / "raw" / f"{r['source']}.flac")
        try:
            res = T.fix(model, cfg, aligner, y, sr, it["text_wrong"], it["word"], r["language"], new=it["gold"], align_text=it["align_wrong"],
                        prompt=prompts[r["voice"]], seed=r["seed"], predictor=pred)
        except ValueError as e:                                          # the tool could not align the word
            led.add({"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"], "source": r["source"], "error": str(e)})
            continue
        rep = res["report"]
        write_audio(out / "raw" / f"{r['id']}.flac", res["wave"], res["rate"], flac=True)
        led.add({"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"], "source": r["source"], "new_len": rep["new_len_frames"],
                     "bounds": rep["hole_frames"], "cut1_s": rep["cut_seconds"][0], "cut2_s": rep["cut_seconds"][1], "kept_identical": rep["kept_identical"],
                     "raw_seconds": rep["seconds_out"], "gen_seconds": rep["gen_seconds"]})
        if n % 50 == 0:
            log(stage="tool", done=n, of=len(todo))
    del model


def stage_src_seams(out, arm, src_out):
    """The source's own jumps (pitch, level, spectral) at the places where ``arm`` cut it (``seams_local.py`` in the job,
    with the spectral jump added), for the sources and edits of ``src_out``: ``out/src_seams.jsonl``, read by
    ``score.w1_units``."""
    tts = Ledger(src_out / "tts.jsonl").rows
    led = Ledger(out / "src_seams.jsonl")
    todo = [e for e in Ledger(src_out / "edit.jsonl").rows.values() if e["arm"] == arm and e["source"] not in led.rows]
    log(stage="src_seams", todo=len(todo), done=len(led.rows))
    for e in todo:
        y, sr = read_audio(src_out / "raw" / f"{e['source']}.flac")
        hop, rate = tts[e["source"]]["hop"], tts[e["source"]]["rate"]
        places = [e["bounds"]["a"] * hop / rate, e["bounds"]["b_src"] * hop / rate]
        f0, mel = PT.track(y, sr), logmel(y, sr)
        led.add({"id": e["source"], "arm": arm, "seams": [dict(t=round(t, 4), **jumps(y, sr, t, f0), spec_z=spectral_z(mel, t)) for t in places]})


def stage_measure(out, reqs, manifest, items):
    import torch
    import torch.nn.functional as F
    from speechbrain.inference.speaker import EncoderClassifier
    tts = Ledger(out / "tts.jsonl").rows
    eds = Ledger(out / "edit.jsonl").rows
    led = Ledger(out / "measure.jsonl")
    have = set(tts) | {i for i, e in eds.items() if not e.get("error")}       # T1: a tool row the tool could not align has no clip
    todo = [r for r in reqs if r["id"] in have and r["id"] not in led.rows]
    log(stage="measure", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    J, W = Judges(manifest), Forced(manifest)
    cache = Path(os.environ["XDG_CACHE_HOME"]) / "ecapa"
    cache.mkdir(parents=True, exist_ok=True)
    ecapa = EncoderClassifier.from_hparams(source=manifest["models"]["ecapa"], savedir=str(cache),
                                          overrides={"pretrained_path": manifest["models"]["ecapa"]}, run_opts={"device": "cuda"})

    def vec(w):
        w = w / (np.max(np.abs(w)) + 1e-7) * 0.9
        with torch.inference_mode():
            return F.normalize(ecapa.encode_batch(torch.tensor(w)[None].to("cuda")).squeeze(), dim=-1)

    V = voices()
    prompt_vec = {}
    by_item = {it["item"]: it for it in items}
    src_bounds = {}                                       # source id -> the primary arm's cut places, for paired seams
    for e in eds.values():
        if e["arm"] == "rule":
            src_bounds[e["source"]] = (e["bounds"]["a"], e["bounds"]["b_src"])
    hop_of = {r["id"]: (r["hop"], r["rate"]) for r in tts.values()}
    todo.sort(key=lambda r: (r["language"], r["item"]))
    for n, r in enumerate(todo):
        it = by_item[r["item"]]
        lang, ml = r["language"], MMS_LANG[r["language"]]
        y, sr = read_audio(out / "raw" / f"{r['id']}.flac")
        x = to16k(y, sr)
        rec = {"id": r["id"], "arm": r["arm"], "item": r["item"], "voice": r["voice"]}
        # J3 and the free transcript
        rec["wfc"] = W.score(x, lang, [it["text_gold"], it["text_wrong"]])
        feats = W.proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.inference_mode():
            ids = W.model.generate(input_features=feats, language=lang, task="transcribe", max_new_tokens=200)
        rec["whisper"] = W.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        # J2 / GOP over the name's frames, aligned to the gold text
        L = J.mms_emit(x, ml)
        spans = align_words(L, J.mms_vocab[ml], it["text_gold"].split())
        if spans and it["word"] in spans:
            a, b = spans[it["word"]]
            lo, hi = max(0, a - GOP_PAD), min(L.shape[0], b + 1 + GOP_PAD)
            win = L[lo:hi]
            free = float(win.max(-1).sum())
            wrong_native = it["align_wrong"].split()[it["word"]]
            gold_word = it["text_gold"].split()[it["word"]]
            ll_g = ctc_ll(win, chars_in(gold_word, J.mms_vocab[ml]), J.mms_vocab[ml]["<pad>"])
            ll_w = ctc_ll(win, chars_in(wrong_native, J.mms_vocab[ml]), J.mms_vocab[ml]["<pad>"])
            rec.update(name_mms=[a, b], ll_gold=ll_g, ll_wrong=ll_w,
                       gop_gold=None if ll_g is None else round((ll_g - free) / win.shape[0], 4),
                       gop_wrong=None if ll_w is None else round((ll_w - free) / win.shape[0], 4),
                       heard_mms=greedy_ids(win, J.inv[ml], J.mms_vocab[ml]["<pad>"]))
            if lang == "hi":
                ip = J.ipa_emit(x)
                g_s, w_s = deva_sounds(gold_word), deva_sounds(wrong_native)
                if g_s and w_s:
                    wi = ip[lo:hi]
                    rec["j1"] = {c: [ctc_ll(wi, J.ipa_ids(j1_variants(g_s)[c]) or [], J.ipa_blank),
                                     ctc_ll(wi, J.ipa_ids(j1_variants(w_s)[c]) or [], J.ipa_blank)] for c in J1_CONVENTIONS}
                rec["heard_ipa"] = greedy_ids(ip[lo:hi], J.ipa_inv, J.ipa_blank)
            if it["kind"] == "lat":
                Le = J.mms_emit(x, "eng")
                we = Le[lo:hi]
                lle = ctc_ll(we, chars_in(it["key"], J.mms_vocab["eng"]), J.mms_vocab["eng"]["<pad>"])
                rec["gop_eng"] = None if lle is None else round((lle - float(we.max(-1).sum())) / we.shape[0], 4)
            # the name's region for the voice check: +/- 0.5 s around the aligned name
            ra, rb = max(0, int((a * 0.02 - 0.5) * 16000)), min(x.size, int(((b + 1) * 0.02 + 0.5) * 16000))
        else:
            ra, rb = None, None
        if r["voice"] not in prompt_vec:
            yv, srv = read_audio(voice_path(manifest, V[r["voice"]]))
            prompt_vec[r["voice"]] = vec(to16k(yv, srv))
        rec["ecapa_clip"] = round(float((vec(x) * prompt_vec[r["voice"]]).sum()), 4)
        if ra is not None and rb - ra > 8000:
            rec["ecapa_name"] = round(float((vec(x[ra:rb]) * prompt_vec[r["voice"]]).sum()), 4)
        # seams
        if r["arm"] in ARMS:
            e = eds[r["id"]]
            places = [e["cut1_s"], e["cut2_s"]]
        elif r["arm"] == "src" and r["id"] in src_bounds:
            hop, rate = hop_of[r["id"]]
            places = [src_bounds[r["id"]][0] * hop / rate, src_bounds[r["id"]][1] * hop / rate]
        elif r["arm"] == "regen" and rec.get("name_mms"):
            a, b = rec["name_mms"]
            places = [a * 0.02, (b + 1) * 0.02]
        else:
            places = []
        mel = logmel(y, sr)
        rec["z_peaks"] = z_peaks(mel)
        rec["seconds"] = round(y.size / sr, 3)
        if places:
            f0 = PT.track(y, sr)
            rec["seams"] = [dict(t=round(t, 4), **jumps(y, sr, t, f0), spec_z=spectral_z(mel, t)) for t in places]
        led.add(rec)
        if n % 100 == 0:
            log(stage="measure", done=n, of=len(todo))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", type=Path, default=HERE / "inputs" / "fixword_w1.jsonl")
    p.add_argument("--voices", nargs="+", required=True)
    p.add_argument("--arms", nargs="*", default=DEFAULT_ARMS)
    p.add_argument("--source-run", help="edit the sources of this run of the workspace (its src clips, grids)")
    p.add_argument("--limit", type=int, default=0, help="first N items per pair (smoke)")
    p.add_argument("--stages", default="src,align,edit,measure")
    p.add_argument("--seams-arm", default="learned_slot", help="src_seams: the arm whose cut places are measured in the source")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ["RESEARCH_RUN_CODE"] = str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code")
    a.out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(a.items)
    if a.limit:
        seen, keep = {}, []
        for it in items:
            k = (it["pair"], it["kind"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= a.limit:
                keep.append(it)
        items = keep
    for it in items:
        for k in ("gold", "wrong", "text_gold", "text_wrong", "align_wrong"):
            it[k] = unicodedata.normalize("NFC", it[k])
    src_out = Path(manifest["remote_workspace"]) / "runs" / a.source_run / "out" if a.source_run else a.out
    reqs = requests(items, a.voices, a.arms)
    (a.out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in reqs),
                                          encoding="utf-8")
    log(requests=len(reqs), items=len(items), host=socket.gethostname(), job=os.environ.get("JOB_ID"))
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "src":
            stage_src(a.out, reqs, manifest)
        elif st == "align":
            stage_align(a.out, reqs, manifest, items, src_out)
        elif st == "edit":
            stage_edit(a.out, reqs, manifest, items, [x for x in a.arms if "paste_pad_s" not in ARMS[x] and not ARMS[x].get("tool")], src_out)
        elif st == "tool":
            stage_tool(a.out, reqs, manifest, items, src_out)
        elif st == "paste":
            stage_paste(a.out, reqs, a.arms, src_out)
        elif st == "src_seams":
            stage_src_seams(a.out, a.seams_arm, src_out)
        elif st == "measure":
            stage_measure(a.out, reqs, manifest, items)
        else:
            raise SystemExit(f"unknown stage {st}")
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
