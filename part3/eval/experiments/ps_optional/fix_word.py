"""Fix one word in a recording: the §4.1 method as a tool, with §4.3's sounds as an option. Needs a GPU.

    python -m eval.experiments.ps_optional.fix_word --audio reply.wav --text "<the words of the recording>" \
        --word 2 --new "<the corrected word>" --lang hi --out fixed.wav
    python -m eval.experiments.ps_optional.fix_word ... --sounds "t a m i zh s e l v a nn"     # by sounds, not spelling
    python -m eval.experiments.ps_optional.fix_word --cases cases.jsonl --out-dir demo/            # many, one model load

What it does (the method the README's W1d, W2b, W5, W5b and W7 test):
  1. encode the recording with OmniVoice's own codec (25 frames a second, 8 codebooks);
  2. force-align its words with MMS-1b-all (the reply language's adapter) to find the word's frames; a recording whose
     text carries Latin words is aligned through ``--align-text`` (the same words, Latin ones in native script);
  3. with ``--sounds``, write the corrected word in the form the S1 map chooses for the reply's language
     (``correct.render_for``: e.g. inline Devanagari for voicing in a Tamil reply, Latin ``zh`` for ழ in a Hindi reply);
  4. size the hole by W3b's slot model (the corrected word's slot given its neighbours' measured durations), empty the
     word's frames +/- 3 frames in every codebook, and let OmniVoice's own sampler refill them under the corrected text
     of the whole reply, every other cell held (R03's ``infill.fill``, ``edit.edit``);
  5. splice: the input's samples up to the hole, the new samples inside, the input's samples after, 20 ms crossfades
     on held frames. Outside the hole the output is the input, sample for sample (checked and reported).
With ``--voice`` (a Part 2 voice of the registry) or ``--prompt-audio/--prompt-text`` the refill is also conditioned on
that voice prompt (how W1d edited our own replies); without, the recording's own frames are the only voice context (how
W2b edited real recordings).

Model paths: ``--tts`` and ``--mms``, or a research manifest (``RESEARCH_MANIFEST``) inside a cluster job.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MMS_LANG = {"hi": "hin", "ta": "tam"}
MARGIN = 3
XF_S = 0.020


class Aligner:
    """MMS-1b-all CTC forced alignment of a recording's words (``probe_job.align_words``)."""

    def __init__(self, path):
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC
        self.torch = torch
        self.vocab = json.loads((Path(path) / "vocab.json").read_text(encoding="utf-8"))
        self.fx = AutoFeatureExtractor.from_pretrained(path)
        self.model = Wav2Vec2ForCTC.from_pretrained(path, target_lang="hin", ignore_mismatched_sizes=True).to("cuda").eval()
        self.adapter = "hin"

    def spans(self, x16, words, lang):
        from eval.experiments.ps_optional.probe_job import align_words
        ml = MMS_LANG[lang]
        if self.adapter != ml:
            self.model.load_adapter(ml)
            self.adapter = ml
        inputs = self.fx(x16, sampling_rate=16000, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(inputs.input_values.to("cuda")).logits[0]
        L = self.torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        return align_words(L, self.vocab[ml], words)


def resample(y, sr, to):
    if sr == to:
        return y.astype(np.float32)
    import torch
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(y.astype(np.float32)), sr, to).numpy()


def load(tts, mms):
    import torch
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig
    model = OmniVoice.from_pretrained(tts, device_map="cuda:0", dtype=torch.float16)
    return model, OmniVoiceGenerationConfig(), Aligner(mms)


LENGTHS = ("slot", "guard", "policy2")


def fix(model, cfg, aligner, y, sr, text, word, lang, new=None, sounds=None, align_text=None, prompt=None, seed=4, predictor=None,
        length="policy2"):
    """-> dict(wave, rate, report). ``word``: the index of the word in ``text.split()``. ``length``: the hole's length,
    ``slot`` W3b's learned slot (W1d / W2b / W5 / W5b), ``guard`` max(slot, OmniVoice's weight at the recording's rate)
    (W8), ``policy2`` the guard in Tamil and the slot in Hindi (W7 / W8)."""
    import torch

    from eval.experiments.ps_optional import edit as E
    from eval.experiments.ps_optional.duration import Predictor
    from eval.experiments.ps_optional.probe_job import word_core
    t_start = time.time()
    text = unicodedata.normalize("NFC", text)
    words = text.split()
    if not 0 <= word < len(words):
        raise ValueError(f"word {word} outside the text's {len(words)} words")
    form = None
    if sounds:
        from eval.experiments.ps_optional.correct import render_for
        choice = render_for(sounds, lang)["choice"]
        new, form = choice["text"], choice["form"]
    if not new:
        raise ValueError("give --new or --sounds")
    rate, hop = int(model.sampling_rate), int(model.audio_tokenizer.config.hop_length)
    y = resample(y, sr, rate)
    y = y[:y.size - y.size % hop]
    with torch.inference_mode():
        t = torch.from_numpy(y)[None].to(model.audio_tokenizer.device)
        tok = model.audio_tokenizer.encode(t.unsqueeze(0)).audio_codes.squeeze(0).to(torch.long).cpu()
    T = int(tok.size(-1))
    al_words = [word_core(w) for w in unicodedata.normalize("NFC", align_text or text).split()]
    if len(al_words) != len(words):
        raise ValueError("--align-text must have the same number of words as --text")
    spans = aligner.spans(resample(y, rate, 16000), al_words, lang)
    if not spans or word not in spans:
        raise ValueError("the word could not be aligned (Latin words need --align-text in native script)")
    a, b = spans[word]
    t0, t1 = a * 0.02, (b + 1) * 0.02
    s, e = int(np.floor(t0 * 25)), min(T - 1, int(np.ceil(t1 * 25)) - 1)
    predictor = predictor or Predictor(HERE / "inputs" / "duration_w3b.pkl")
    frames = [list(spans[i]) if i in spans else [0, 0] for i in range(len(words))]
    dur = predictor(al_words, frames, word, new)
    L_slot = max(1, int(np.ceil((t0 + dur) * 25)) - int(np.floor(t0 * 25)))
    L_rate = max(1, int(round(model.duration_estimator.calculate_total_weight(new) * T  # noqa: RUF046 - value may be a numpy scalar
                              / max(model.duration_estimator.calculate_total_weight(text), 1e-6))))
    guard = length == "guard" or (length == "policy2" and lang == "ta")
    L = max(L_slot, L_rate) if guard else L_slot
    bounds = E.hole_bounds(T, s, max(s, e), MARGIN, L)
    new_text = " ".join(words[:word] + [new] + words[word + 1:])
    torch.manual_seed(seed)
    _, new_raw = E.edit(model, cfg, prompt, tok, bounds, new_text, lang)
    sp = E.splice(y, new_raw, bounds, hop, int(XF_S * rate))
    wave = sp["wave"]
    kept = bool(np.array_equal(wave[:sp["kept_before"]], y[:sp["kept_before"]]) and np.array_equal(wave[sp["kept_after"]:], y[sp["src_after"]:]))
    report = {"old": words[word], "new": new, "form": form, "sounds": sounds, "text_new": new_text, "word_seconds": [round(t0, 3), round(t1, 3)],
                  "hole_frames": bounds, "new_len_frames": L, "length": length, "slot_frames": L_slot, "rate_frames": L_rate, "cut_seconds": [round(sp["cut1"] / rate, 4), round(sp["cut2"] / rate, 4)],
                  "kept_identical": kept, "seconds_in": round(y.size / rate, 3), "seconds_out": round(wave.size / rate, 3),
                  "with_prompt": prompt is not None, "gen_seconds": round(time.time() - t_start, 3)}
    return {"wave": wave, "rate": rate, "report": report}


def main(argv=None):
    import soundfile as sf
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", type=Path)
    p.add_argument("--text")
    p.add_argument("--align-text", help="the same words with Latin ones in native script, for the aligner")
    p.add_argument("--word", type=int, help="index of the word in the text's whitespace words")
    p.add_argument("--new", help="the corrected word as text")
    p.add_argument("--sounds", help="the corrected word as sounds (inventory symbols); the S1 map writes it")
    p.add_argument("--lang", choices=("hi", "ta"))
    p.add_argument("--voice", help="a Part 2 voice of the registry, as the refill's prompt (inside the workspace)")
    p.add_argument("--prompt-audio", type=Path)
    p.add_argument("--prompt-text")
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--length", choices=LENGTHS, default="policy2", help="the hole's length rule (README W8: policy2 adopted)")
    p.add_argument("--out", type=Path)
    p.add_argument("--cases", type=Path, help="jsonl of cases (audio, text, word, lang, new|sounds, align_text, voice, name)")
    p.add_argument("--root", type=Path, help="relative audio paths in --cases are under this folder")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--tts")
    p.add_argument("--mms")
    a = p.parse_args(argv)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text()) if os.environ.get("RESEARCH_MANIFEST") else None
    if manifest:
        os.environ.setdefault("RESEARCH_RUN_CODE", str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code"))
    tts = a.tts or (manifest and manifest["models"]["tts"])
    mms = a.mms or (manifest and manifest["models"]["mms"])
    if not tts or not mms:
        raise SystemExit("give --tts and --mms (or run inside a research job)")
    model, cfg, aligner = load(tts, mms)
    from eval.experiments.ps_optional.duration import Predictor
    predictor = Predictor(HERE / "inputs" / "duration_w3b.pkl")
    prompts = {}

    def prompt_for(c):
        if c.get("voice"):
            from eval.experiments.written_form.job import voice_path, voices
            if c["voice"] not in prompts:
                v = voices()[c["voice"]]
                prompts[c["voice"]] = model.create_voice_clone_prompt(ref_audio=str(voice_path(manifest, v)), ref_text=v["text"])
            return prompts[c["voice"]]
        if c.get("prompt_audio"):
            return model.create_voice_clone_prompt(ref_audio=str(c["prompt_audio"]), ref_text=c["prompt_text"])
        return None

    if a.cases:
        cases = [json.loads(l) for l in a.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
        a.out_dir.mkdir(parents=True, exist_ok=True)
    else:
        cases = [{"name": a.out.stem if a.out else "fixed", "audio": str(a.audio), "text": a.text, "align_text": a.align_text, "word": a.word,
                      "new": a.new, "sounds": a.sounds, "lang": a.lang, "voice": a.voice, "prompt_audio": a.prompt_audio, "prompt_text": a.prompt_text}]
    reports = []
    for c in cases:
        path = Path(c["audio"])
        if a.root and not path.is_absolute():
            path = a.root / path
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        res = fix(model, cfg, aligner, y.mean(axis=1), sr, c["text"], c["word"], c["lang"], new=c.get("new"), sounds=c.get("sounds"),
                  align_text=c.get("align_text"), prompt=prompt_for(c), seed=c.get("seed", a.seed), predictor=predictor,
                  length=c.get("length", a.length))
        out = (a.out_dir / f"{c['name']}.wav") if a.cases else (a.out or Path("fixed.wav"))
        sf.write(str(out), res["wave"], res["rate"])
        if a.cases:
            import shutil
            shutil.copy(path, a.out_dir / f"{c['name']}_input{path.suffix}")
        reports.append(dict(name=c["name"], note=c.get("note"), **res["report"]))
        print(json.dumps(reports[-1], ensure_ascii=False))
    if a.cases:
        (a.out_dir / "report.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reports), encoding="utf-8")


if __name__ == "__main__":
    main()
