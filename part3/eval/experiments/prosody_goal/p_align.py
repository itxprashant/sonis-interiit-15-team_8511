"""Track P labels: native speech -> one row per word boundary with a pause bin two aligners agree on (plan section 6, P2/P3).

    python -m eval.experiments.prosody_goal.p_align run --manifest <dir> --out <dir> [--max-shards 2 --limit 24]   # in a GPU allocation
    python -m eval.experiments.prosody_goal.p_align summary <out>                                                   # CPU: what is done

Per manifest shard (``p_manifest.py``), resumable: a shard with ``<shard>.done.json`` is skipped, its rows are written
under a temporary name and renamed last.

  aligner A  the study's admitted one, unchanged: MMS-1b-all, the language's adapter, Latin letters scored by the English
             adapter (``job.align_clip``, variant ``dual``), gap = all silent time between the two words, each edge
             widened by 40 ms (``natural.boundary_rows`` -> ``acoustics.boundary_gaps``, ``edges`` / ``sum``).
  aligner B  independent of A: Whisper large-v3 is made to read the transcript (teacher forcing) and the words are
             placed by its cross-attention (the alignment heads of its ``generation_config``; z-score, 7-frame median,
             mean over heads: OpenAI's word-timestamp recipe), with the study's own Viterbi (``acoustics.forced_align``
             with no blank) in place of DTW. Attention gives words that touch each other, so each word is first cut
             back to its speech with the silence detector (``trim_to_speech``); then the same gap rule as A.
  silences   the study's detector for both (20 ms frames, 35 dB under the speech level, 30 ms or more).
  label      the pause bin (0 none, 1 <= 0.05 s, 2 <= 0.18 s, 3 <= 0.4 s, 4 > 0.4 s: the ``bnd`` levels) is kept where
             both aligners give the same bin and A is sure of both words (confidence >= 0.05, Amendment 1); the length
             is A's gap. Both bins and both gaps are written either way.

Everything from ``pause_bin`` to ``finish`` is numpy and is tested on a laptop; ``MMS`` / ``Whisper`` need torch.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import functools
import io
import json
import math
import multiprocessing
import os
import re
import socket
import time
from pathlib import Path

import numpy as np

from eval.experiments.prosody_goal import p_text as T
from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research import natural as N
from eval.experiments.prosody_research.job import align_clip

ADAPTER = {"ta": "tam", "hi": "hin", "en": "eng"}
BIN_EDGES = (0.05, 0.18, 0.40)                 # upper edges of bins 1..3; above the last is bin 4
NONE_BELOW = A.MIN_SILENCE_S                   # the detector reports no silence shorter than this: less is "none"
LOW_CONFIDENCE = 0.05                          # Amendment 1, item 4
FRAME_S = 0.02                                 # both models: one frame per 20 ms
DETECTOR_MARGIN_DB = 3.0                       # the clip must somewhere fall this far under the silence floor
MAX_SECONDS, MIN_WORDS, MAX_TOKENS = 20.0, 4, 440


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False, sort_keys=True), flush=True)


# ------------------------------------------------------------------------------------------------------ pure measures
def pause_bin(gap: float) -> int:
    """0 none | 1 (<= 0.05 s) | 2 (<= 0.18 s) | 3 (<= 0.4 s) | 4 (> 0.4 s)."""
    if gap < NONE_BELOW - 1e-6:
        return 0
    for k, edge in enumerate(BIN_EDGES, start=1):
        if gap <= edge + 1e-6:
            return k
    return len(BIN_EDGES) + 1


def trim_to_speech(times, sil):
    """Word spans cut back to their speech: a silence that covers a word's start (or end) is taken off that side. For
    an aligner whose words touch each other (attention), this is what turns "where the next word begins" into "where
    this word's sound ends". A silence strictly inside a word is left alone."""
    out = []
    for t in times:
        if t is None:
            out.append(None)
            continue
        s, e = float(t[0]), float(t[1])
        for a, b in sil:
            if a <= s + 1e-9 and b > s:
                s = min(b, e)
        for a, b in sil:
            if a < e and b >= e - 1e-9:
                e = max(a, s)
        out.append([round(s, 4), round(e, 4)])
    return out


ATTRIBUTE_S = 0.30                             # a silence belongs to aligner B's nearest boundary within this distance


def attributed_gaps(times, sil, max_dist: float = ATTRIBUTE_S) -> list[float]:
    """Aligner B's gap per word boundary, by attribution (amended 27 Nov, after the smoke showed Whisper's attention
    edges run 0.1-0.3 s early, so edge-based gaps missed nearly every pause): each detected silence (not touching the
    clip's ends) goes to the boundary whose point (midpoint of the left word's end and the right word's start) is
    nearest to the silence (0 when the point lies inside it; ties by the centre), if within ``max_dist``; a boundary's gap is the sum of its silences. B therefore
    says *at which boundary* each silence falls; A measures it from its own word edges. Agreement on the bin means both
    put the same amount of silence at the same boundary."""
    n = len(times) - 1
    gaps = [0.0] * max(n, 0)
    if n <= 0:
        return gaps
    points = [(float(times[i][1]) + float(times[i + 1][0])) / 2.0 for i in range(n)]
    lo, hi = float(times[0][0]), float(times[-1][1])
    for a, b in sil:
        c = (a + b) / 2.0
        if a <= lo + 1e-6 or b >= hi - 1e-6:                     # the clip's lead and tail silence belong to no boundary
            continue
        dist = lambda i, a=a, b=b: 0.0 if a <= points[i] <= b else min(abs(points[i] - a), abs(points[i] - b))
        k = min(range(n), key=lambda i: (dist(i), abs(points[i] - c)))
        if dist(k) <= max_dist:
            gaps[k] += b - a
    return [round(g, 4) for g in gaps]


def attention_scores(attn: np.ndarray, first_row: int, width: int = 7) -> np.ndarray:
    """``attn[head, row, frame]``: cross-attention of the alignment heads for every decoder position of one clip, cut to
    the clip's frames. -> ``[frame, row - first_row]``: each head z-scored over the rows, median over ``width`` frames,
    mean over the heads (the recipe of OpenAI's ``find_alignment``)."""
    w = np.asarray(attn, dtype=np.float64)
    w = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)
    half = width // 2
    if w.shape[-1] > half:
        padded = np.pad(w, ((0, 0), (0, 0), (half, half)), mode="reflect")
        w = np.median(np.lib.stride_tricks.sliding_window_view(padded, width, axis=-1), axis=-1)
    return w.mean(axis=0)[first_row:].T.astype(np.float32)


def align_attention(scores: np.ndarray, word_of: list, n_words: int) -> list:
    """Word spans from attention scores ``[frame, token]`` (``word_of[token]``: word index, -1 for the end token): the
    best monotonic path giving every token at least one frame. Raises ValueError when there are fewer frames than tokens."""
    frames = scores.shape[0]
    spans, _ = A.forced_align(scores.astype(np.float64), np.full(frames, -1e30), list(range(scores.shape[1])))
    times = [None] * n_words
    kept = sorted({w for w in word_of if w >= 0})
    for w, span in zip(kept, A.word_times(spans, word_of, FRAME_S)):
        times[w] = [round(span[0], 3), round(span[1], 3)]
    return times


def ctc_greedy(logp: np.ndarray, vocab: dict) -> str:
    """The recogniser's own reading of the clip: best symbol per frame, repeats and blanks removed."""
    ids = logp.argmax(axis=1)
    keep = ids[np.concatenate([[True], ids[1:] != ids[:-1]])]
    back = {v: k for k, v in vocab.items()}
    return "".join(" " if back[i] == "|" else back[i] for i in keep.tolist() if len(back.get(i, "<>")) == 1).strip()


def cer(ref: str, hyp: str) -> float | None:
    """Character edits per reference character."""
    if not ref:
        return None
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, start=1):
        cur = [i]
        for j, b in enumerate(hyp, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return round(prev[-1] / len(ref), 4)


def signal_features(wave: np.ndarray, rate: int, sil) -> dict:
    """What the energy says about the recording. ``snr_db``: speech frames against the frames the detector calls
    silent (None when it found none). ``quiet_rel_db``: the 2nd-percentile frame level against the speech level;
    ``detector_ok``: the clip somewhere falls ``DETECTOR_MARGIN_DB`` under the silence floor. When it never does, the
    room is louder than the floor and "no silence at this boundary" means nothing: such a clip gives no label."""
    db = A.frame_db(wave, rate)
    level = A.speech_level(db)
    starts = np.arange(db.size) * A.HOP_S
    quiet = np.zeros(db.size, dtype=bool)
    for a, b in sil:
        quiet |= (starts >= a - 1e-9) & (starts + A.FRAME_S <= b + 1e-9)
    power = 10 ** (db / 10)
    snr = None
    if quiet.sum() >= 10 and (~quiet).sum() >= 10:
        noise, speech = float(power[quiet].mean()), float(power[~quiet].mean())
        snr = round(10 * math.log10(max(speech - noise, 1e-12) / max(noise, 1e-12)), 2)
    rel = float(np.percentile(db, 2) - level)
    return {"speech_level_db": round(level, 2), "snr_db": snr, "quiet_rel_db": round(rel, 2),
                "detector_ok": bool(rel <= A.FLOOR_DB - DETECTOR_MARGIN_DB), "silent_share": round(float(quiet.mean()), 4)}


def pitch_features(wave16: np.ndarray, rate: int = 16000) -> dict:
    """Pitch span of the voiced frames: 95th minus 5th percentile, in semitones (the study's tracker)."""
    from eval.experiments.prosody_research.pitch import track
    f0 = track(wave16, rate)
    voiced = f0[np.isfinite(f0)]
    if voiced.size < 20:
        return {"pitch_span_st": None, "pitch_median_hz": None, "voiced_share": round(voiced.size / max(f0.size, 1), 4)}
    st = 12 * np.log2(voiced / np.median(voiced))
    return {"pitch_span_st": round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2), "pitch_median_hz": round(float(np.median(voiced)), 1),
                "voiced_share": round(voiced.size / f0.size, 4)}


# ------------------------------------------------------------------------------------------------ one utterance's rows
def boundary_rows(u: dict, p: dict, a: dict, times_b, conf_b, detector_ok: bool = True) -> list[dict]:
    """The boundary rows of one utterance: the study's row (``natural.boundary_rows`` on aligner A: gap, mark,
    distances to the marks around, ``sure``) plus the second aligner, the bins, the label and the text-side facts.
    ``u``: id, speaker, corpus, lang, split, silences. ``p``: ``p_text.parse``. ``a``: ``align_clip``'s result."""
    sil = [tuple(s) for s in u["silences"]]
    base = N.boundary_rows([{"id": u["id"], "speaker": u["speaker"], "words": p["words"], "marks": p["marks"], "syllables": p["syllables"],
                                 "times": a["times"], "confidence": a["confidence"], "silences": u["silences"]}], low_confidence=LOW_CONFIDENCE)
    if not base:
        return []
    b_ok = times_b is not None and all(t is not None for t in times_b)
    gaps_b = attributed_gaps(times_b, sil) if b_ok else None
    rows = []
    for r in base:
        i = r.pop("index")
        gap_a = r.pop("gap")
        r.pop("pause"), r.pop("utterance")
        gap_b = round(gaps_b[i], 4) if b_ok else None
        bin_a, bin_b = pause_bin(gap_a), pause_bin(gap_b) if b_ok else None
        switch, evidence = T.switch_at(p, i)
        agree = b_ok and bin_a == bin_b
        keep = bool(agree and r["sure"] and detector_ok)
        rows.append(dict(
            r, corpus=u["corpus"], utt=u["id"], index=i, n_boundaries=len(base), split=u.get("split"), lang=u["lang"], pair=f"{u['lang']}-en",
            left=p["words"][i], right=p["words"][i + 1], left_lang=p["langs"][i], right_lang=p["langs"][i + 1],
            speaker_unverifiable=bool(u.get("speaker_unverifiable")), switch=switch, switch_evidence=evidence, left_match=p["brace_match"][i], right_match=p["brace_match"][i + 1],
            strength=p["strength"][i], mark_chars=p["mark_chars"][i],
            in_group=T.in_group(p, i), left_protected=p["protected"][i], right_protected=p["protected"][i + 1],
            pause_tag=p["pause_tag"][i], events=p["events"][i],
            gap_a=gap_a, gap_b=gap_b, bin_a=bin_a, bin_b=bin_b, pause_a=gap_a >= A.PAUSE_S - 1e-6,
            pause_b=None if gap_b is None else gap_b >= A.PAUSE_S - 1e-6, agree=bool(agree),
            label=bin_a if keep else None, gap=gap_a if keep else None, detector_ok=detector_ok,
            conf_a=min(a["confidence"][i], a["confidence"][i + 1]),
            conf_b=None if conf_b is None else round(min(conf_b[i], conf_b[i + 1]), 4)))
    return rows


def reference_text(words, vocab) -> str:
    return " ".join("".join(c for c in w.lower() if len(c) == 1 and c in vocab and c != "|") for w in words).strip()


def finish(job: dict, vocab_native: dict, vocab_en: dict) -> tuple[dict, list[dict]]:
    """(utterance row, boundary rows) of one prepared utterance. ``job``: ``meta`` (the manifest row), ``parsed``,
    ``audio`` (seconds, silences, signal and pitch features), ``logp_native`` / ``logp_en`` (aligner A's emissions),
    ``b`` (aligner B: ``scores``, ``word_of``, ``token_logp``, or ``error``)."""
    meta, p, audio = job["meta"], job["parsed"], job["audio"]
    row = dict(id=meta["id"], corpus=meta["corpus"], lang=meta["lang"], speaker=meta["speaker"], split=meta.get("split"), text=meta["text"],
               words=p["words"], langs=p["langs"], n_words=len(p["words"]), flags=p["flags"], lead_events=p["lead_events"],
               meta={k: meta[k] for k in ("gender", "style", "scenario", "snr", "cer_given", "district", "rating") if meta.get(k) is not None},
               speaker_unverifiable=bool(meta.get("speaker_unverifiable")),
               **{k: v for k, v in audio.items() if k not in ("wave", "id")})
    try:
        a = align_clip(p["words"], job["logp_native"], vocab_native, job["logp_en"], vocab_en)
    except ValueError as error:
        return dict(row, error=f"aligner A: {error}"), []
    if a["unaligned"]:
        return dict(row, error="aligner A: a word has no symbol in either vocabulary", unaligned=a["unaligned"]), []
    b, times_b, conf_b, b_error = job.get("b") or {}, None, None, None
    if b.get("error"):
        b_error = b["error"]
    else:
        try:
            times_b = align_attention(b["scores"], b["word_of"], len(p["words"]))
            lp = np.asarray(b["token_logp"], dtype=np.float64)
            of = np.asarray(b["word_of"][:lp.size])
            conf_b = [float(np.exp(lp[of == w]).mean()) for w in range(len(p["words"]))]
        except ValueError as error:
            b_error = str(error)
    u = {"id": meta["id"], "speaker": meta["speaker"], "corpus": meta["corpus"], "lang": meta["lang"], "split": meta.get("split"), "silences": audio["silences"],
             "speaker_unverifiable": bool(meta.get("speaker_unverifiable"))}
    rows = boundary_rows(u, p, a, times_b, conf_b, detector_ok=audio["detector_ok"])
    said = ctc_greedy(job["logp_native"], vocab_native)
    onset = [abs(x[0] - y[0]) for x, y in zip(a["times"], trim_to_speech(times_b, [tuple(s) for s in audio["silences"]]))] if times_b else []
    row.update(times_a=a["times"], confidence_a=a["confidence"], score_a=a["score"], dropped_a=a["dropped"], times_b=times_b,
               confidence_b=None if conf_b is None else [round(c, 4) for c in conf_b], error_b=b_error,
               whisper_logp=None if not b.get("token_logp") else round(float(np.mean(b["token_logp"])), 4),
               mms_cer=cer(reference_text(p["words"], vocab_native).replace(" ", ""), said.replace(" ", "")), mms_said=said,
               latin_share=round(sum(l == "en" and w.isascii() for w, l in zip(p["words"], p["langs"])) / max(len(p["words"]), 1), 3),
               articulation_rate=round(N.articulation_rate({"silences": audio["silences"], "seconds": audio["seconds"], "times": a["times"],
                                                                 "syllables": p["syllables"]}), 3),
               n_boundaries=len(rows), agreed=sum(r["agree"] for r in rows), labels=sum(r["label"] is not None for r in rows),
               pauses_a=sum(r["pause_a"] for r in rows), onset_diff_median=round(float(np.median(onset)), 4) if onset else None)
    row["agree_share"] = round(row["agreed"] / len(rows), 4) if rows else None
    return row, rows


# --------------------------------------------------------------------------------------------------- audio (pool side)
def read_audio(group: list[dict]) -> list:
    """[(wave float32 mono, rate) | Exception] for manifest rows that share one source (a parquet row group or a wav)."""
    import soundfile as sf
    src = group[0]["src"]
    if src["kind"] == "parquet":
        import pyarrow.parquet as pq
        columns = sorted({r["src"]["column"] for r in group})
        table = pq.ParquetFile(src["file"]).read_row_group(src["row_group"], columns=columns)       # the row group is read once
        blobs = {(r["src"]["column"], r["src"]["row"]): table.column(r["src"]["column"])[r["src"]["row"]].as_py()["bytes"] for r in group}
    out = []
    for r in group:
        try:
            if src["kind"] == "parquet":
                wave, rate = sf.read(io.BytesIO(blobs[(r["src"]["column"], r["src"]["row"])]), dtype="float32", always_2d=True)
            else:
                rate = sf.info(r["src"]["file"]).samplerate
                wave, rate = sf.read(r["src"]["file"], start=int(r["src"]["start"] * rate), stop=int(r["src"]["end"] * rate),
                                     dtype="float32", always_2d=True)
            out.append((wave.mean(axis=1), rate))
        except Exception as error:                                      # an unreadable clip is one error row, not a dead shard  # noqa: BLE001 - a failure is handled or skipped as before
            out.append(error)
    return out


def to_16k(wave: np.ndarray, rate: int) -> np.ndarray:
    if rate == 16000:
        return wave.astype(np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(16000, rate)
    return resample_poly(wave, 16000 // g, rate // g).astype(np.float32)


EXPORT_RATE = 24000


def safe_id(utt_id: str) -> str:
    """File-name-safe form of an utterance id (``bench_x/a:1:2`` -> ``bench_x_a_1_2``)."""
    return re.sub(r"[^\w.+-]", "_", str(utt_id))


def to_rate(wave: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target:
        return wave.astype(np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(target, rate)
    return resample_poly(wave, target // g, rate // g).astype(np.float32)


def write_wav24(path: Path, wave: np.ndarray) -> None:
    """24 kHz mono 16-bit wav (clipped to full scale)."""
    import soundfile as sf
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, np.clip(wave, -1.0, 1.0), EXPORT_RATE, subtype="PCM_16")
    tmp.replace(path)


def prepare(group: list[dict], keep_native: bool = False) -> list[dict]:
    """Decode, measure the silences on the recording as it is, resample for the models, track the pitch.
    ``keep_native``: also return the audio as ``wave24`` (24 kHz) for ``--export-wav``."""
    out = []
    for r, got in zip(group, read_audio(group)):
        if isinstance(got, Exception):
            out.append({"id": r["id"], "error": f"audio: {got}"})
            continue
        wave, rate = got
        seconds = wave.size / rate
        if seconds > MAX_SECONDS or seconds < 0.5:
            out.append({"id": r["id"], "error": f"audio: {seconds:.1f} s is outside 0.5-{MAX_SECONDS:.0f} s", "seconds": round(seconds, 3)})
            continue
        sil = A.silences(wave, rate)
        wave16 = to_16k(wave, rate)
        out.append(dict(id=r["id"], wave=wave16, seconds=round(seconds, 4), rate=rate, silences=[list(s) for s in sil],
                        **signal_features(wave, rate, sil), **pitch_features(wave16), **({"wave24": to_rate(wave, rate, EXPORT_RATE)} if keep_native else {})))
    return out


_VOCAB = {}


def _init_pool(vocab_path):
    _VOCAB.update(json.loads(Path(vocab_path).read_text(encoding="utf-8")))


def _finish_job(job):
    return finish(job, _VOCAB[ADAPTER[job["meta"]["lang"]]], _VOCAB["eng"])


# ------------------------------------------------------------------------------------------------------------ models
def batches(lengths, budget):
    """Index batches, longest first, whose padded size (longest x count) stays within ``budget``."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, cur = [], []
    for i in order:
        if cur and lengths[cur[0]] * (len(cur) + 1) > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


class MMS:
    """Aligner A's acoustic model. The forward pass is batched (padding masked); everything after the emissions is
    the study's code."""

    def __init__(self, model, extractor, vocabs, device="cuda", adapter=None):
        self.model, self.extractor, self.vocabs, self.device, self.adapter = model, extractor, vocabs, device, adapter

    @classmethod
    def load(cls, path, lang, device="cuda"):
        from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC
        vocabs = json.loads((Path(path) / "vocab.json").read_text(encoding="utf-8"))
        model = Wav2Vec2ForCTC.from_pretrained(path, target_lang=ADAPTER[lang], ignore_mismatched_sizes=True).to(device).eval()
        self = cls(model, AutoFeatureExtractor.from_pretrained(path), vocabs, device, ADAPTER[lang])
        self.check()
        return self

    def check(self):
        if self.model.lm_head.out_features != len(self.vocabs[self.adapter]):
            raise ValueError(f"adapter {self.adapter}: head size differs from its vocabulary")

    def use(self, adapter):
        if adapter != self.adapter:
            self.model.load_adapter(adapter)
            self.model.to(self.device)
            self.adapter = adapter
            self.check()

    def emissions(self, waves, batch_seconds=240.0):
        """Log-probabilities ``[frame, symbol]`` (float32) of every clip under the adapter in use."""
        import torch
        out = [None] * len(waves)
        for idx in batches([w.size for w in waves], int(batch_seconds * 16000)):
            inputs = self.extractor([waves[i] for i in idx], sampling_rate=16000, return_tensors="pt", padding=True)
            mask = inputs.get("attention_mask")
            with torch.inference_mode():
                logits = self.model(inputs.input_values.to(self.device), attention_mask=None if mask is None else mask.to(self.device)).logits
                frames = self.model._get_feat_extract_output_lengths(torch.tensor([waves[i].size for i in idx]))
                for k, i in enumerate(idx):
                    out[i] = torch.log_softmax(logits[k, :int(frames[k])].float(), dim=-1).cpu().numpy().astype(np.float32)
        return out


def attention_scores_torch(w, first_row: int, width: int = 7):
    """``attention_scores`` on the GPU: the same numbers (tested against the numpy one)."""
    import torch.nn.functional as F
    w = (w - w.mean(dim=1, keepdim=True)) / (w.std(dim=1, keepdim=True, unbiased=False) + 1e-8)
    half = width // 2
    if w.shape[-1] > half:
        w = F.pad(w, (half, half), mode="reflect").unfold(-1, width, 1).median(dim=-1).values
    return w.mean(dim=0)[first_row:].T


class Whisper:
    """Aligner B: the transcript is forced through the decoder; the alignment heads' cross-attention places the words."""

    def __init__(self, model, extractor, encode, prefix_of, eot, heads, device="cuda"):
        self.model, self.extractor, self.encode, self.prefix_of, self.eot, self.heads, self.device = model, extractor, encode, prefix_of, eot, heads, device

    @classmethod
    def load(cls, path, device="cuda"):
        import torch
        from transformers import (
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
            WhisperTokenizerFast,
        )
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                                                                attn_implementation="eager").to(device).eval()
        tok = WhisperTokenizerFast.from_pretrained(path)

        def prefix_of(lang):
            ids = tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
            if any(i is None or i == tok.unk_token_id for i in ids):
                raise ValueError(f"the tokenizer has no prompt for language {lang}")
            return ids
        heads = model.generation_config.alignment_heads
        if not heads:
            raise ValueError("this checkpoint's generation_config has no alignment_heads")
        return cls(model, WhisperFeatureExtractor.from_pretrained(path), lambda s: tok.encode(s, add_special_tokens=False), prefix_of,
                   tok.eos_token_id, [tuple(h) for h in heads], device)

    def tokens(self, words):
        ids, word_of = [], []
        for w, word in enumerate(words):
            piece = self.encode(" " + word)
            ids += piece
            word_of += [w] * len(piece)
        return ids, word_of

    def features(self, waves):
        import torch  # noqa: F401 - module or torch import kept as it was (side effects)
        try:                                                           # the log-mel on the GPU when this version can
            f = self.extractor(waves, sampling_rate=16000, return_tensors="pt", device=self.device)
        except TypeError:
            f = self.extractor(waves, sampling_rate=16000, return_tensors="pt")
        return f.input_features.to(self.device, dtype=next(self.model.parameters()).dtype)

    def run(self, items, batch=16):
        """``items``: [(wave16, words, lang)] -> per item ``dict(scores [frame, token + 1], word_of, token_logp)`` or
        ``dict(error)``. Row r of ``scores`` is the decoder position that predicts text token r (the last: the end token)."""
        import torch
        out, todo = [None] * len(items), []
        max_frames = self.model.config.max_source_positions
        for i, (wave, words, lang) in enumerate(items):
            ids, word_of = self.tokens(words)
            if not ids or len(ids) > MAX_TOKENS or any(w not in set(word_of) for w in range(len(words))):
                out[i] = {"error": f"aligner B: {len(ids)} text tokens for {len(words)} words"}
                continue
            todo.append((i, self.prefix_of(lang), ids, word_of, min(max_frames, math.ceil(wave.size / 320))))
        todo.sort(key=lambda t: -len(t[2]))
        for start in range(0, len(todo), batch):
            part = todo[start:start + batch]
            longest = max(len(p) + len(ids) for _, p, ids, _, _ in part)
            dec = torch.full((len(part), longest), self.eot, dtype=torch.long)
            for k, (_, p, ids, _, _) in enumerate(part):
                dec[k, :len(p) + len(ids)] = torch.tensor(p + ids)
            with torch.inference_mode():
                enc = self.model.model.encoder(self.features([items[i][0] for i, *_ in part]))
                res = self.model(encoder_outputs=enc, decoder_input_ids=dec.to(self.device), output_attentions=True, return_dict=True)
                if not res.cross_attentions or res.cross_attentions[0] is None:
                    raise RuntimeError("the model returned no cross-attention (it must be loaded with attn_implementation='eager')")
                attn = torch.stack([res.cross_attentions[layer][:, head] for layer, head in self.heads], dim=1).float()
                logp = torch.log_softmax(res.logits.float(), dim=-1)
                for k, (i, p, ids, word_of, frames) in enumerate(part):
                    n, first = len(ids), len(p) - 1
                    scores = attention_scores_torch(attn[k, :, :len(p) + n, :frames], first).cpu().numpy().astype(np.float32)
                    targets = torch.tensor(ids + [self.eot], device=logp.device)
                    token_logp = logp[k, first:first + n + 1].gather(1, targets[:, None])[:, 0].cpu().numpy()
                    out[i] = {"scores": scores, "word_of": word_of + [-1], "token_logp": [round(float(x), 4) for x in token_logp[:n]]}
        return out


# ------------------------------------------------------------------------------------------------------------- shards
def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return tmp


def source_groups(rows, size=None):
    """Manifest rows grouped by what must be read together (one parquet row group, one wav). One group is one task, so a
    row group is decoded once per shard; ``size`` (tests, or a very large wav) cuts a group into pieces of at most that many."""
    groups = {}
    for r in rows:
        s = r["src"]
        groups.setdefault((s["file"], s.get("row_group", 0)), []).append(r)
    return [g[i:i + (size or len(g))] for _, g in sorted(groups.items()) for i in range(0, len(g), size or len(g))]


def run_shard(shard: Path, out: Path, mms: MMS, whisper: Whisper, pool, limit=None, batch_seconds=240.0, whisper_batch=16, export_wav=None) -> dict:
    """Align one manifest shard and write ``<name>.boundaries.jsonl``, ``<name>.utterances.jsonl``, ``<name>.done.json``.
    ``export_wav`` (a folder): also ``<safe_id>.wav`` (24 kHz mono 16-bit) of every utterance that aligned."""
    started = time.monotonic()
    name = shard.name.removesuffix(".jsonl")
    out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(shard)[:limit]
    langs = sorted({r["lang"] for r in rows})
    if len(langs) != 1:
        raise ValueError(f"{shard}: a shard holds one language, found {langs}")
    lang = langs[0]
    meta = {r["id"]: r for r in rows}
    parsed, early = {}, []
    for r in rows:
        p = T.parse(r["corpus"], r["lang"], r["text"])
        problem = None
        if len(p["words"]) < MIN_WORDS:
            problem = f"text: {len(p['words'])} words"
        elif any(k == "digits" for k in p["protected"]):
            problem = "text: digits with no written reading"
        if problem:
            early.append({"id": r["id"], "corpus": r["corpus"], "lang": r["lang"], "speaker": r["speaker"], "split": r.get("split"), "text": r["text"], "error": problem})
        else:
            parsed[r["id"]] = p
    audio = {}
    todo = [r for r in rows if r["id"] in parsed]
    mapper = pool.map if pool is not None else map
    exported = {}
    for got in mapper(functools.partial(prepare, keep_native=True) if export_wav else prepare, source_groups(todo)):
        for a in got:
            if a.get("wave24") is not None:
                exported[a["id"]] = a.pop("wave24")
            if a.get("error"):
                r = meta[a["id"]]
                early.append({**a, "id": r["id"], "corpus": r["corpus"], "lang": r["lang"], "speaker": r["speaker"], "split": r.get("split"), "text": r["text"]})
            else:
                audio[a["id"]] = a
    ids = [r["id"] for r in todo if r["id"] in audio]
    t_audio = time.monotonic()
    waves = [audio[i]["wave"] for i in ids]
    mms.use(ADAPTER[lang])
    native = mms.emissions(waves, batch_seconds)
    mms.use("eng")
    english = mms.emissions(waves, batch_seconds)
    t_mms = time.monotonic()
    second = whisper.run([(audio[i]["wave"], parsed[i]["words"], lang) for i in ids], whisper_batch)
    t_whisper = time.monotonic()
    jobs = ({"meta": meta[i], "parsed": parsed[i], "audio": {k: v for k, v in audio[i].items() if k != "wave"}, "logp_native": native[k],
                 "logp_en": english[k], "b": second[k]} for k, i in enumerate(ids))
    if pool is not None:
        results = list(pool.map(_finish_job, jobs, chunksize=4))
    else:
        results = [finish(j, mms.vocabs[ADAPTER[lang]], mms.vocabs["eng"]) for j in jobs]
    utterances = sorted(early + [u for u, _ in results], key=lambda u: u["id"])
    boundaries = [b for _, bs in sorted(results, key=lambda x: x[0]["id"]) for b in bs]
    tmp_b, tmp_u = write_jsonl(out / f"{name}.boundaries.jsonl", boundaries), write_jsonl(out / f"{name}.utterances.jsonl", utterances)
    if export_wav:
        Path(export_wav).mkdir(parents=True, exist_ok=True)
        for u in utterances:
            if not u.get("error") and u["id"] in exported:
                write_wav24(Path(export_wav) / f"{safe_id(u['id'])}.wav", exported[u["id"]])
    tmp_b.replace(out / f"{name}.boundaries.jsonl")
    tmp_u.replace(out / f"{name}.utterances.jsonl")
    seconds = sum(audio[i]["seconds"] for i in ids)
    wall = time.monotonic() - started
    tagged = [b for b in boundaries if b["pause_tag"]]
    ok = [b for b in boundaries if b["detector_ok"]]
    done = {"shard": name, "lang": lang, "corpus": rows[0]["corpus"], "utterances": len(rows),
                "boundaries_detector_ok": len(ok), "labels_detector_ok": sum(b["label"] is not None for b in ok), "aligned": sum(1 for u in utterances if not u.get("error")),
                "errors": sum(1 for u in utterances if u.get("error")), "boundaries": len(boundaries), "agreed": sum(b["agree"] for b in boundaries),
                "labels": sum(b["label"] is not None for b in boundaries),
                "labels_usable": sum(b["label"] is not None and b["detector_ok"] for b in boundaries),
                "bins_a": [sum(b["bin_a"] == k for b in boundaries) for k in range(5)],
                "bins_label": [sum(b["label"] == k for b in boundaries) for k in range(5)],
                "switches": sum(b["switch"] for b in boundaries), "switch_labels": sum(b["switch"] and b["label"] is not None for b in boundaries),
                "in_group": sum(b["in_group"] for b in boundaries),
                "pause_tags": {"n": len(tagged), "a_pause": sum(b["pause_a"] for b in tagged), "labelled": sum(b["label"] is not None for b in tagged),
                                "label_bin2_up": sum((b["label"] or 0) >= 2 for b in tagged)},
                "audio_seconds": round(seconds, 1), "wall_seconds": round(wall, 1), "realtime_factor": round(seconds / max(wall, 1e-6), 1),
                "stage_seconds": {"audio": round(t_audio - started, 1), "mms": round(t_mms - t_audio, 1), "whisper": round(t_whisper - t_mms, 1),
                                   "finish": round(time.monotonic() - t_whisper, 1)}}
    marker = out / f"{name}.done.json"
    Path(str(marker) + ".tmp").write_text(json.dumps(done, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    Path(str(marker) + ".tmp").replace(marker)
    return done


def shards_of(manifest: Path, only=None, part=None):
    """[(set name, shard path)] in the order they run: shard 0 of every set, then shard 1, ... so a job that is cut
    short has covered every corpus. ``part`` = (i, n): this job takes every n-th of them, starting at i."""
    found = []
    for d in sorted(p for p in manifest.iterdir() if p.is_dir()):
        if only and d.name not in only:
            continue
        found += [(k, d.name, f) for k, f in enumerate(sorted(d.glob("shard_*.jsonl")))]
    ordered = [(name, f) for _, name, f in sorted(found, key=lambda x: (x[0], x[1]))]
    return ordered if part is None else ordered[part[0]::part[1]]


def out_of_time(deadline, stop_after, began, now=None, mono=None) -> bool:
    """True when no new shard may start: past the unix ``deadline`` (job start + walltime - 15 min), or ``stop_after`` seconds since ``began``."""
    now = time.time() if now is None else now
    mono = time.monotonic() if mono is None else mono
    return bool((deadline and now > deadline) or (stop_after and mono - began > stop_after))


def run(a):
    if not a.allow_anywhere:
        if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
            raise SystemExit("runs only inside a batch compute allocation")
        workspace = os.environ.get("PGOAL_WORKSPACE")                    # set by cluster_p_align.sh: the run's own folder
        if not workspace or not a.out.resolve().is_relative_to(Path(workspace).resolve()):
            raise SystemExit("outputs must stay inside $PGOAL_WORKSPACE (the run's folder in the sandbox)")
    part = tuple(int(x) for x in a.part.split("/")) if a.part else None
    todo = [(name, f) for name, f in shards_of(a.manifest, set(a.only.split(",")) if a.only else None, part)
            if not (a.out / name / (f.name.removesuffix(".jsonl") + ".done.json")).exists()]
    if a.max_shards:
        todo = todo[:a.max_shards]
    log(stage="p_align", todo=len(todo), manifest=str(a.manifest), out=str(a.out), part=a.part)
    if not todo:
        return
    pool = None
    if a.workers > 0:                                                  # started before torch touches the GPU
        pool = concurrent.futures.ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"),
                                                      initializer=_init_pool, initargs=(str(Path(a.mms) / "vocab.json"),))
    first_lang = load_jsonl(todo[0][1])[0]["lang"]
    mms, whisper = MMS.load(a.mms, first_lang, a.device), Whisper.load(a.whisper, a.device)
    began, total = time.monotonic(), 0.0
    for name, f in todo:
        if out_of_time(a.deadline, a.stop_after, began):
            log(stage="p_align", stopped="time budget reached; rerun to continue", done_seconds=round(total, 1))
            break
        done = run_shard(f, a.out / name, mms, whisper, pool, a.limit, a.batch_seconds, a.whisper_batch, getattr(a, "export_wav", None))
        total += done["audio_seconds"]
        log(stage="shard", set=name, **{k: done[k] for k in ("shard", "utterances", "aligned", "boundaries", "labels", "audio_seconds",
                                                               "wall_seconds", "realtime_factor", "stage_seconds")})
    if pool is not None:
        pool.shutdown()
    log(stage="p_align", audio_hours=round(total / 3600, 2), wall_hours=round((time.monotonic() - began) / 3600, 3))


def summary(a):
    """What is done, per set and per corpus: hours, throughput, how often the aligners agree, the bins, the label rate on
    boundaries of clips the detector can judge (``detector_ok``) and the number of clips it cannot, Vaani's pause tags."""
    table = {}
    for marker in sorted(a.out.glob("*/*.done.json")):
        d, t = json.loads(marker.read_text()), table.setdefault(marker.parent.name, {})
        t["corpus"] = d.get("corpus", marker.parent.name.rsplit("_", 1)[0])
        for k in ("utterances", "aligned", "errors", "boundaries", "agreed", "labels", "labels_usable", "switches", "switch_labels", "in_group",
                  "audio_seconds", "wall_seconds", "boundaries_detector_ok", "labels_detector_ok"):
            t[k] = round(t.get(k, 0) + d.get(k, 0), 1)
        t["shards"] = t.get("shards", 0) + 1
        t["bins_label"] = [x + y for x, y in zip(t.get("bins_label", [0] * 5), d["bins_label"])]
        t["bins_a"] = [x + y for x, y in zip(t.get("bins_a", [0] * 5), d["bins_a"])]
        t["pause_tags"] = {k: t.get("pause_tags", {}).get(k, 0) + v for k, v in d["pause_tags"].items()}
    by_corpus = {}
    for t in table.values():
        t["agree_share"] = round(t["agreed"] / max(t["boundaries"], 1), 4)
        t["realtime_factor"] = round(t["audio_seconds"] / max(t["wall_seconds"], 1e-6), 1)
        t["audio_hours"] = round(t["audio_seconds"] / 3600, 2)
        c = by_corpus.setdefault(t["corpus"], {"boundaries": 0, "boundaries_detector_ok": 0, "labels": 0, "labels_detector_ok": 0})
        for k in c:
            c[k] += t[k]
    for t in list(table.values()) + list(by_corpus.values()):
        t["detector_not_ok_share"] = round(1 - t["boundaries_detector_ok"] / max(t["boundaries"], 1), 4)
        t["label_rate_detector_ok"] = round(t["labels_detector_ok"] / max(t["boundaries_detector_ok"], 1), 4)
    print(json.dumps({"sets": table, "corpora": by_corpus}, indent=1, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", type=Path, required=True, help="folder written by p_manifest: <set>/shard_NNNN.jsonl")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--mms", required=True, help="folder of MMS-1b-all (adapters hin / tam / eng, vocab.json)")
    r.add_argument("--whisper", required=True, help="folder of Whisper large-v3 (transformers format)")
    r.add_argument("--only", help="comma-separated set names (e.g. vaani_hi,mucs_hi)")
    r.add_argument("--part", help="i/n: this job runs every n-th shard starting at i (several jobs, one GPU each)")
    r.add_argument("--max-shards", type=int)
    r.add_argument("--limit", type=int, help="utterances per shard (smoke)")
    r.add_argument("--stop-after", type=float, help="seconds: start no new shard after this long (counted from after the models load)")
    r.add_argument("--deadline", type=float, help="unix time: start no new shard after it (the job's start + its walltime - 15 min)")
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--batch-seconds", type=float, default=240.0, help="padded audio per MMS batch")
    r.add_argument("--whisper-batch", type=int, default=16)
    r.add_argument("--export-wav", type=Path, help="folder: also write each aligned utterance as <safe id>.wav (24 kHz mono 16-bit); bench / pack / router only")
    r.add_argument("--device", default="cuda")
    r.add_argument("--allow-anywhere", action="store_true", help="tests only: skip the allocation and workspace guards")
    s = sub.add_parser("summary")
    s.add_argument("out", type=Path)
    a = p.parse_args()
    (run if a.mode == "run" else summary)(a)


if __name__ == "__main__":
    main()
