"""§4.3 S1 on the cluster: the minimal-pair names in Part 2 voices, and judges that choose between the two members of a pair.

    <Part 2 python> -m eval.experiments.ps_optional.probe_job --voices member_k_pvcmix --reps 2 \
        --stages tts,whisper,ctc,wfc,ecapa --out {out}
    <Part 2 python> -m eval.experiments.ps_optional.probe_job --stages validate --out {out}

Stages (each resumes from its own output file; all writes stay in ``--out``):
  tts       OmniVoice (package defaults, fp16, batch 1) under each voice's Part 2 ``pvc_mix`` prompt (the written-form
            study's ``stage_tts``); seed = f(carrier language, form, voice, rep), so both members of a pair share it.
  whisper   Whisper large-v3 free transcription in the carrier language (reported: is the carrier intact).
  ctc       per clip: MMS-1b-all emissions under the ``hin`` and ``tam`` adapters and the Hindi IPA phone recogniser's
            (``xlsr-ipa-phonemes``); the carrier (name in its alignment script) is force-aligned with the carrier's own
            adapter; over the name's frames padded by 3 frames, the CTC log-likelihood of the clip's own name and of every
            twin it is judged against: J1 IPA tokens, J2h Devanagari (hin), J2t Tamil script (tam).
  wfc       J3: Whisper large-v3 teacher-forced log-likelihood of the whole carrier with each candidate name, in
            Devanagari and in Tamil script, under the carrier's language token.
  ecapa     ECAPA cosine of each clip to its prompt (does an other-script name cost the voice).
  validate  the judges on natural speech: IndicTTS Hindi / Tamil sentences, one word changed by one property (the twin),
            real word against twin under J1, J2 and J3 over the word's frames. A judge that cannot hear a property in a
            real speaker's speech is not used for it (README, S1 rules).

Indic-Transcribe (the project's evaluation recogniser) is never loaded.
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

from eval.experiments.ps_optional import inventory as I
from eval.experiments.ps_optional.build import CARRIER, NAME_WORD
from eval.experiments.written_form.job import (
    Ledger,
    chars_in,
    log,
    read16k,
    read_jsonl,
    stage_ecapa,
    stage_tts,
    stage_whisper,
    viterbi,
)

HERE = Path(__file__).resolve().parent
MMS_LANG = {"hi": "hin", "ta": "tam"}
PAD = 3                                    # frames (60 ms) around an aligned word


def seed_for(lang, form, voice, rep) -> int:
    return int(hashlib.sha1(f"4|ps_optional|s1|{lang}|{form}|{voice}|r{rep}".encode()).hexdigest()[:8], 16)


def requests(texts, voice_names, reps):
    out = []
    for t in texts:
        if t.get("same_as") or t.get("judge_only"):        # judge_only: a twin that is only a candidate, never spoken
            continue
        for vn in voice_names:
            voice = f"{vn}_{t['lang']}"
            for rep in range(reps):
                out.append({"id": hashlib.sha1(f"{t['tid']}|{voice}|{rep}".encode()).hexdigest()[:16], "reply": t["tid"],
                                "arm": t["form"], "voice": voice, "rep": rep, "language": t["lang"], "text": t["text"],
                                "seed": seed_for(t["lang"], t["form"], voice, rep)})
    return out


def candidates_of(texts, pairs):
    """tid of a clip -> the sound strings it is judged on: its own name first, then every twin of every pair it is in
    (a text that another form writes the same way answers for both)."""
    alias = {t["tid"]: t.get("same_as") or t["tid"] for t in texts}
    own = {t["tid"]: t["sounds"] for t in texts}
    out = {tid: [s] for tid, s in own.items() if alias[tid] == tid}
    for p in pairs:
        for mine, other in ((p["a_tid"], p["b"]), (p["b_tid"], p["a"])):
            lst = out[alias[mine]]
            if other not in lst:
                lst.append(other)
    return out


# ------------------------------------------------------------------------------------------------------- CTC helpers
def ctc_ll(window, ids, blank):
    """log P_ctc(ids | window): window (n, V) log-softmax, numpy."""
    import torch
    import torch.nn.functional as F
    n = window.shape[0]
    if not ids or len(ids) > n:
        return None
    v = -F.ctc_loss(torch.from_numpy(window).float()[:, None, :], torch.tensor([ids]), torch.tensor([n]),
                    torch.tensor([len(ids)]), blank=blank, reduction="sum", zero_infinity=False)
    v = float(v)
    return round(v, 4) if np.isfinite(v) else None


class Judges:
    """MMS-1b-all (hin and tam adapters) and the Hindi IPA phone recogniser, loaded once."""

    def __init__(self, manifest):
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC
        self.torch = torch
        mpath = manifest["models"]["mms"]
        self.mms_vocab = json.loads((Path(mpath) / "vocab.json").read_text(encoding="utf-8"))
        self.mms_fx = AutoFeatureExtractor.from_pretrained(mpath)
        self.mms = Wav2Vec2ForCTC.from_pretrained(mpath, target_lang="hin", ignore_mismatched_sizes=True).to("cuda").eval()
        self.adapter = "hin"
        ipath = manifest["models"]["ipa"]
        self.ipa_vocab = json.loads((Path(ipath) / "vocab.json").read_text(encoding="utf-8"))
        self.ipa_fx = AutoFeatureExtractor.from_pretrained(ipath)
        self.ipa = Wav2Vec2ForCTC.from_pretrained(ipath).to("cuda").eval()
        self.ipa_blank = self.ipa_vocab["<pad>"]
        self.ipa_inv = {i: t for t, i in self.ipa_vocab.items()}
        self.inv = {ml: {i: c for c, i in self.mms_vocab[ml].items()} for ml in ("hin", "tam")}

    def _emit(self, model, fx, x):
        inputs = fx(x, sampling_rate=16000, return_tensors="pt")
        with self.torch.inference_mode():
            logits = model(inputs.input_values.to("cuda")).logits[0]
        return self.torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    def mms_emit(self, x, ml):
        if self.adapter != ml:
            self.mms.load_adapter(ml)
            self.adapter = ml
        return self._emit(self.mms, self.mms_fx, x)

    def ipa_emit(self, x):
        return self._emit(self.ipa, self.ipa_fx, x)

    def ipa_ids(self, tokens):
        ids = [self.ipa_vocab[t] for t in tokens if t in self.ipa_vocab and t != "|"]
        return ids if len(ids) == len([t for t in tokens if t != "|"]) else None


def align_words(L, vocab, words):
    """Force-align ``words`` (native script) to emissions L; -> {word index: (first, last frame)} or None."""
    blank = vocab["<pad>"]
    syms, word_of = [], []
    for wi, w in enumerate(words):
        ids = chars_in(w, vocab)
        if not ids:
            continue
        if syms:
            syms.append(vocab["|"]); word_of.append(-1)
        syms += ids; word_of += [wi] * len(ids)
    spans = viterbi(L[:, syms], L[:, blank], syms) if syms else None
    if spans is None:
        return None
    out = {}
    for s, wi in enumerate(word_of):
        if wi >= 0 and spans[s][0] is not None:
            lo, hi = out.get(wi, spans[s])
            out[wi] = (min(lo, spans[s][0]), max(hi, spans[s][1]))
    return out


# The IPA recogniser's README does not say how its training G2P wrote र and ह (its vocabulary has r and ɾ, h and ɦ).
# J1 scores every candidate under the four conventions; V1's greedy transcripts of natural speech fix which one is used.
J1_CONVENTIONS = {"r=ɾ,h=ɦ": {}, "r=r,h=ɦ": {"ɾ": "r"}, "r=ɾ,h=h": {"ɦ": "h"}, "r=r,h=h": {"ɾ": "r", "ɦ": "h"}}


def j1_variants(tokens):
    return {name: [m.get(t, t) for t in tokens] for name, m in J1_CONVENTIONS.items()}


def greedy_ids(L, inv, blank):
    ids = L.argmax(-1)
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(inv[int(i)])
        prev = i
    return " ".join(out)


def window(L, span):
    a, b = span
    return L[max(0, a - PAD):min(L.shape[0], b + 1 + PAD)]


# ---------------------------------------------------------------------------------------------------------------- ctc
def stage_ctc(out, reqs, manifest, texts, cands, chunk=200):
    tts = Ledger(out / "tts.jsonl").rows
    led = Ledger(out / "ctc.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows and tts.get(r["id"], {}).get("error") is None and r["id"] in tts]
    log(stage="ctc", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    J = Judges(manifest)
    by_tid = {t["tid"]: t for t in texts}
    todo.sort(key=lambda r: (r["language"], r["id"]))
    for start in range(0, len(todo), chunk):             # emissions of a chunk under one adapter, then the other
        part = todo[start:start + chunk]
        waves = {r["id"]: read16k(out / "wav" / f"{r['id']}.wav") for r in part}
        em = {ml: {r["id"]: J.mms_emit(waves[r["id"]], ml) for r in part} for ml in ("hin", "tam")}
        ip = {r["id"]: J.ipa_emit(waves[r["id"]]) for r in part}
        for r in part:
            t = by_tid[r["reply"]]
            ml = MMS_LANG[r["language"]]
            L = em[ml][r["id"]]
            spans = align_words(L, J.mms_vocab[ml], t["align_text"].split())
            word = t.get("word", NAME_WORD)
            rec = {"id": r["id"], "frames": int(L.shape[0]), "aligned": bool(spans and word in spans)}
            if rec["aligned"]:
                span = spans[word]
                rec["name_frames"] = list(span)
                res = {"J1": {}, "J2h": {}, "J2t": {}}
                for s in cands[r["reply"]]:
                    res["J1"][s] = {c: ctc_ll(window(ip[r["id"]], span), J.ipa_ids(v) or [], J.ipa_blank)
                                    for c, v in j1_variants(I.ipa(s)).items()}
                    res["J2h"][s] = ctc_ll(window(em["hin"][r["id"]], span), chars_in(I.render(s, "D"), J.mms_vocab["hin"]),
                                           J.mms_vocab["hin"]["<pad>"])
                    res["J2t"][s] = ctc_ll(window(em["tam"][r["id"]], span), chars_in(I.render(s, "T1"), J.mms_vocab["tam"]),
                                           J.mms_vocab["tam"]["<pad>"])
                rec["scores"] = res
                rec["heard"] = {"J1": greedy_ids(window(ip[r["id"]], span), J.ipa_inv, J.ipa_blank),
                                    "J2h": greedy_ids(window(em["hin"][r["id"]], span), J.inv["hin"], J.mms_vocab["hin"]["<pad>"]),
                                    "J2t": greedy_ids(window(em["tam"][r["id"]], span), J.inv["tam"], J.mms_vocab["tam"]["<pad>"])}
            led.add(rec)
        log(stage="ctc", done=start + len(part), of=len(todo))


# ---------------------------------------------------------------------------------------------------------------- wfc
class Forced:
    """Whisper large-v3 teacher-forced scoring of candidate transcripts."""

    def __init__(self, manifest):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        src = manifest["models"]["whisper"]
        self.proc = WhisperProcessor.from_pretrained(src)
        self.model = WhisperForConditionalGeneration.from_pretrained(src, dtype=torch.float16).to("cuda").eval()

    def score(self, wave, lang, texts):
        """-> summed log-probability of each text's tokens (and the end token) given the audio."""
        torch = self.torch
        tok = self.proc.tokenizer
        tok.set_prefix_tokens(language=lang, task="transcribe", predict_timestamps=False)
        ids = [tok(t).input_ids for t in texts]
        if max(len(i) for i in ids) > 440:                    # past Whisper's 448 decoder positions
            return [None] * len(texts)
        width = max(len(i) for i in ids)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        inp = torch.full((len(ids), width), pad, dtype=torch.long)
        for k, i in enumerate(ids):
            inp[k, :len(i)] = torch.tensor(i)
        feats = self.proc(wave, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.inference_mode():
            enc = self.model.model.encoder(feats).last_hidden_state
            logits = self.model(encoder_outputs=(enc.repeat(len(ids), 1, 1),), decoder_input_ids=inp[:, :-1].to("cuda")).logits
        logp = torch.log_softmax(logits.float(), dim=-1).cpu()
        out = []
        for k, i in enumerate(ids):
            tgt = torch.tensor(i[4:])                         # after <|startoftranscript|><|lang|><|transcribe|><|notimestamps|>
            lp = logp[k, 3:3 + len(tgt)].gather(-1, tgt[:, None]).squeeze(-1)
            out.append(round(float(lp.sum()), 4))
        return out


def stage_wfc(out, reqs, manifest, texts, cands):
    tts = Ledger(out / "tts.jsonl").rows
    led = Ledger(out / "wfc.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows and tts.get(r["id"], {}).get("error") is None and r["id"] in tts]
    log(stage="wfc", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    W = Forced(manifest)
    by_tid = {t["tid"]: t for t in texts}
    for n, r in enumerate(todo):
        x = read16k(out / "wav" / f"{r['id']}.wav")
        cs = cands[r["reply"]]
        tmpl = by_tid[r["reply"]].get("template") or CARRIER[r["language"]]
        res = {}
        for script, form in (("deva", "D"), ("tamil", "T1")):
            full = [tmpl.format(name=I.render(s, form)) for s in cs]
            res[script] = dict(zip(cs, W.score(x, r["language"], full)))
        led.add({"id": r["id"], "scores": res})
        if n % 200 == 0:
            log(stage="wfc", done=n, of=len(todo))


# ----------------------------------------------------------------------------------------------------------- validate
DEVA_FLIPS = {
    "ASP": [("क", "ख"), ("च", "छ"), ("ट", "ठ"), ("त", "थ"), ("प", "फ")],
    "ASPV": [("ग", "घ"), ("ज", "झ"), ("ड", "ढ"), ("द", "ध"), ("ब", "भ")],
    "VOI": [("क", "ग"), ("च", "ज"), ("ट", "ड"), ("त", "द"), ("प", "ब")],
    "RET": [("त", "ट"), ("थ", "ठ"), ("द", "ड"), ("ध", "ढ"), ("न", "ण")],
    "VLEN": [("ि", "ी"), ("ु", "ू"), ("इ", "ई"), ("उ", "ऊ")],
    "NUK": [("ज़", "ज"), ("फ़", "फ"), ("ख़", "ख"), ("क़", "क"), ("ग़", "ग")],
}
TAMIL_FLIPS = {
    "LIQ:l-lx": [("ல", "ள")], "LIQ:l-zh": [("ல", "ழ")], "LIQ:lx-zh": [("ள", "ழ")],
    "RHO": [("ர", "ற")],
    "EO": [("ெ", "ே"), ("ொ", "ோ"), ("எ", "ஏ"), ("ஒ", "ஓ")],
}
NUKTA = "़"


def word_core(w):
    """The letters of a written word: Devanagari (no danda, no digits) or Tamil script."""
    return re.sub(r"[^\u0900-\u0963\u0970-\u097F\u0B80-\u0BE5\u0BF0-\u0BFF]", "", unicodedata.normalize("NFC", w))


def twins(word, flips):
    """Every word made by changing one character of ``word`` by one of ``flips`` (either direction); a Devanagari
    consonant followed by a nukta is a different letter and is not touched by a plain flip."""
    w = unicodedata.normalize("NFC", word)
    out = []
    for x, y in flips:
        for src, dst in ((x, y), (y, x)):
            start = 0
            while True:
                k = w.find(src, start)
                if k < 0:
                    break
                start = k + 1
                after = w[k + len(src):k + len(src) + 1]
                if len(src) == 1 and after == NUKTA:
                    continue
                out.append((k, unicodedata.normalize("NFC", w[:k] + dst + w[k + len(src):])))
    return out


_DEVA_CONS = {unicodedata.normalize("NFC", v["deva"]): s for s, v in I.CONSONANTS.items()}
_DEVA_IND = {v["deva"][0]: s for s, v in I.VOWELS.items()}
_DEVA_MATRA = {v["deva"][1]: s for s, v in I.VOWELS.items() if v["deva"][1]}
_DEVA_MATRA.update({"ॉ": "oo", "ॅ": "ee", "ृ": "rq"})
_DEVA_IND.update({"ऑ": "oo", "ऍ": "ee", "ऋ": "rq"})
_PLACE_NASAL = {"velar": "ng", "palatal": "nj", "retroflex": "nx", "dental": "n", "labial": "m"}


def deva_sounds(word):
    """A Devanagari word -> inventory symbols with Hindi schwa deletion (final, and V C _ C V); 'rq' -> r i. None when
    a character is outside the inventory."""
    w = unicodedata.normalize("NFC", word)
    syms, inherent = [], []
    i = 0
    while i < len(w):
        ch = w[i]
        two = w[i:i + 2]
        if two in _DEVA_CONS:
            cons, i = _DEVA_CONS[two], i + 2
        elif ch in _DEVA_CONS:
            cons, i = _DEVA_CONS[ch], i + 1
        elif ch in _DEVA_IND:
            syms.append(_DEVA_IND[ch]); inherent.append(False); i += 1
            continue
        elif ch == "ं":
            nxt = w[i + 1:i + 2]
            place = I.CONSONANTS[_DEVA_CONS[nxt]]["place"] if nxt in _DEVA_CONS else None
            syms.append(_PLACE_NASAL.get(place, "n")); inherent.append(False); i += 1
            continue
        elif ch in "ँ़":
            i += 1
            continue
        elif ch == "ः":
            syms.append("h"); inherent.append(False); i += 1
            continue
        else:
            return None
        syms.append(cons); inherent.append(False)
        nxt = w[i:i + 1]
        if nxt in _DEVA_MATRA:
            syms.append(_DEVA_MATRA[nxt]); inherent.append(False); i += 1
        elif nxt == I.VIRAMA:
            i += 1
        else:
            syms.append("a"); inherent.append(True)
    if syms and inherent[-1] and len(syms) > 2:
        syms.pop(); inherent.pop()
    isv = lambda s: s in I.VOWELS or s == "rq"
    k = len(syms) - 3
    while k >= 2:
        if inherent[k] and not isv(syms[k - 1]) and isv(syms[k - 2]) and not isv(syms[k + 1]) and isv(syms[k + 2]):
            del syms[k]; del inherent[k]
        k -= 1
    out = []
    for s in syms:
        out += ["ɾ", "i"] if s == "rq" else [(I.VOWELS.get(s) or I.CONSONANTS[s])["ipa"]]
    return out


def marked(core, twin, flips, cls=None):
    """Whether the real word holds the marked member of the flipped pair (the second of a flip: aspirated, voiced,
    retroflex, long, ள/ழ, ற, long e/o; for NUK, whose flips are written (nukta, plain), the nukta)."""
    if cls == "NUK":
        return core.count(NUKTA) > twin.count(NUKTA)
    return any(core.count(y) > twin.count(y) for _, y in flips)


def stage_validate(out, manifest, per_class, seed=4, classes=None, balanced=False, ledger="validate.jsonl"):
    """Natural speech: IndicTTS sentences (studio, both genders), words changed by one property."""
    import pyarrow.parquet as pq
    import soundfile as sf
    led = Ledger(out / ledger)
    if led.rows:
        log(stage="validate", done=len(led.rows), note="resuming is not supported; delete validate.jsonl to redo")
        return
    J, W = Judges(manifest), Forced(manifest)
    rng = random.Random(seed)
    for lang, folder, flips in (("hi", "indictts_hindi", DEVA_FLIPS), ("ta", "indictts_tamil", TAMIL_FLIPS)):
        if classes:
            flips = {c: f for c, f in flips.items() if c in classes}
            if not flips:
                continue
        files = sorted(glob.glob(str(Path(manifest["data"]["indictts"]) / folder / "data" / "*.parquet")))
        rng.shuffle(files)
        # balanced: half the words of a class hold the marked member, half the plain one (V1 drew them as they came,
        # and real nukta words were 10 of 120)
        need = {(c, d): (per_class // 2 if balanced else per_class) for c in flips for d in ((True, False) if balanced else (None,))}
        sentences = []
        for f in files:
            meta = pq.read_table(f, columns=["text", "gender"]).to_pylist()
            idx = list(range(len(meta)))
            rng.shuffle(idx)
            chosen = []
            for k in idx:
                text = unicodedata.normalize("NFC", meta[k]["text"]).strip()
                words = text.split()
                picks = []
                for c, fl in flips.items():
                    if all(need[(c, d)] <= 0 for d in ((True, False) if balanced else (None,))):
                        continue
                    opts = []
                    for wi, w in enumerate(words):
                        core = word_core(w)
                        if len(core) < 2 or re.search(r"[०-९௦-௯0-9]", w):
                            continue
                        for _pos, tw in twins(core, fl):
                            d = marked(core, tw, fl, c) if balanced else None
                            if need[(c, d)] > 0:
                                opts.append((wi, core, tw, d))
                    if opts:
                        wi, core, tw, d = rng.choice(opts)
                        picks.append((c, wi, core, tw))
                        need[(c, d)] -= 1
                if picks:
                    chosen.append((k, words, picks, meta[k].get("gender")))
                if all(v <= 0 for v in need.values()):
                    break
            if chosen:
                audio = pq.read_table(f, columns=["audio"]).take([k for k, *_ in chosen]).column("audio").to_pylist()
                sentences += [({"audio": au, "gender": g}, words, picks) for (k, words, picks, g), au in zip(chosen, audio)]
            if all(v <= 0 for v in need.values()):
                break
        log(stage="validate", lang=lang, sentences=len(sentences), short={f"{c}|{d}": v for (c, d), v in need.items()})
        ml = MMS_LANG[lang]
        for n, (row, words, picks) in enumerate(sentences):
            y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != 16000:
                import torch
                import torchaudio
                y = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000).numpy()
            em = J.mms_emit(y, ml)
            cores = [word_core(w) for w in words]
            spans = align_words(em, J.mms_vocab[ml], cores)
            ip = J.ipa_emit(y) if lang == "hi" else None
            for c, wi, core, tw in picks:
                rec = {"id": f"{lang}:{n}:{c}", "lang": lang, "cls": c, "word": core, "twin": tw, "gender": row.get("gender"),
                           "aligned": bool(spans and wi in spans)}
                if rec["aligned"]:
                    win = window(em, spans[wi])
                    rec["J2"] = [ctc_ll(win, chars_in(core, J.mms_vocab[ml]), J.mms_vocab[ml]["<pad>"]),
                                 ctc_ll(win, chars_in(tw, J.mms_vocab[ml]), J.mms_vocab[ml]["<pad>"])]
                    rec["heard_J2"] = greedy_ids(win, J.inv[ml], J.mms_vocab[ml]["<pad>"])
                    if ip is not None:
                        a, b = deva_sounds(core), deva_sounds(tw)
                        rec["J1"] = {}
                        if a and b:
                            for c in J1_CONVENTIONS:
                                ia, ib = J.ipa_ids(j1_variants(a)[c]), J.ipa_ids(j1_variants(b)[c])
                                rec["J1"][c] = [ctc_ll(window(ip, spans[wi]), ia, J.ipa_blank) if ia else None,
                                                ctc_ll(window(ip, spans[wi]), ib, J.ipa_blank) if ib else None]
                        rec["ipa"] = [" ".join(a or []), " ".join(b or [])]
                        rec["heard_J1"] = greedy_ids(window(ip, spans[wi]), J.ipa_inv, J.ipa_blank)
                full_real = " ".join(words)
                full_twin = " ".join(w if k != wi else w.replace(core, tw, 1) for k, w in enumerate(words))
                rec["J3"] = W.score(y, lang, [full_real, full_twin])
                led.add(rec)
            if n % 50 == 0:
                log(stage="validate", lang=lang, done=n, of=len(sentences))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--texts", type=Path, default=HERE / "inputs" / "probe_s1_texts.jsonl")
    p.add_argument("--pairs", type=Path, default=HERE / "inputs" / "probe_s1_pairs.jsonl")
    p.add_argument("--voices", nargs="*", default=[])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--langs", nargs="*", default=["hi", "ta"])
    p.add_argument("--limit", type=int, default=0, help="first N texts per language (smoke)")
    p.add_argument("--per-class", type=int, default=120)
    p.add_argument("--classes", nargs="*", help="validate: only these classes")
    p.add_argument("--balanced", action="store_true", help="validate: half marked, half plain real words per class")
    p.add_argument("--stages", default="tts,whisper,ctc,wfc,ecapa")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ["RESEARCH_RUN_CODE"] = str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code")
    a.out.mkdir(parents=True, exist_ok=True)
    texts = [t for t in read_jsonl(a.texts) if t["lang"] in a.langs]
    if a.limit:
        keep, seen = [], {}
        for t in texts:
            if t.get("same_as"):
                continue
            seen[t["lang"]] = seen.get(t["lang"], 0) + 1
            if seen[t["lang"]] <= a.limit:
                keep.append(t)
        texts = keep
    tids = {t["tid"] for t in texts}
    pairs = [p_ for p_ in read_jsonl(a.pairs) if p_["a_tid"] in tids and p_["b_tid"] in tids]
    cands = candidates_of(texts, pairs)
    reqs = requests(texts, a.voices, a.reps)
    (a.out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in reqs),
                                          encoding="utf-8")
    log(requests=len(reqs), texts=len(texts), pairs=len(pairs), host=socket.gethostname(), job=os.environ.get("JOB_ID"))
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "tts":
            stage_tts(a.out, reqs, manifest)
        elif st == "whisper":
            stage_whisper(a.out, reqs, manifest)
        elif st == "ctc":
            stage_ctc(a.out, reqs, manifest, texts, cands)
        elif st == "wfc":
            stage_wfc(a.out, reqs, manifest, texts, cands)
        elif st == "ecapa":
            stage_ecapa(a.out, reqs, manifest)
        elif st == "validate":
            stage_validate(a.out, manifest, a.per_class, classes=a.classes, balanced=a.balanced)
        else:
            raise SystemExit(f"unknown stage {st}")
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
