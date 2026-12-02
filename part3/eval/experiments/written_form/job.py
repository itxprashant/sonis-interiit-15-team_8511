"""Synthesize a request table in Part 2 voices and measure it with recognisers of a different family than the judge.

    <Part 2 python> -m eval.experiments.written_form.job --table eval/experiments/written_form/inputs/arms_e1.jsonl \
        --voices member_k_pvcmix v3_gu_female_en --reps 2 --stages tts,whisper,mms,ecapa --out {out}

Stages (each resumes from what its output file already holds; all writes stay in ``--out``):
  tts      OmniVoice (package defaults, fp16, batch 1) under each voice's Part 2 ``pvc_mix`` prompt and its transcript;
           seed = f(reply, voice, rep), so every arm of a reply shares its seed. -> wav/<id>.wav, tts.jsonl
  whisper  Whisper large-v3 (fp16, the reply's language, task transcribe). -> whisper.jsonl
  mms      MMS-1b-all CTC with the reply's language adapter (hin / tam) and the English adapter (eng):
           a forced alignment of a fully native reference of the reply (targets in their LLM loan spelling, any other
           Latin word by IndicXlit top-1) gives every word's frames; per word a goodness-of-pronunciation score
           GOP = (log P_ctc(probe | frames) - log P_best_path(frames)) / frames, frames padded by 0.1 s.
           Targets get one GOP per native candidate spelling (LLM + IndicXlit top 3) and one for the Latin letters under
           the English adapter, plus the greedy strings both adapters hear there. -> mms.jsonl
  ecapa    ECAPA-TDNN cosine of each clip to its voice's prompt (the model Part 2's verify step uses). -> ecapa.jsonl

Indic-Transcribe (the project's evaluation recogniser) is never loaded here: these are the labels' recognisers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MMS_LANG = {"hi": "hin", "ta": "tam"}
PAD_FRAMES = 5                                           # 0.1 s at MMS's 50 frames per second


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def read_jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = {r["id"]: r for r in read_jsonl(self.path)}

    def add(self, row):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        self.rows[row["id"]] = row


def voices():
    return json.loads((HERE / "voices.json").read_text(encoding="utf-8"))["voices"]


def voice_path(manifest, v):
    root = Path(manifest["data"]["voices"]) if v["root"] == "voices" else Path(os.environ["RESEARCH_RUN_CODE"])
    return root / v["file"]


def seed_for(reply: str, voice: str, rep: int) -> int:
    return int(hashlib.sha1(f"4|written_form|{reply}|{voice}|r{rep}".encode()).hexdigest()[:8], 16)


def request_id(reply, arm, voice, rep) -> str:
    return hashlib.sha1(f"{reply}|{arm}|{voice}|{rep}".encode()).hexdigest()[:16]


def requests_of(table, voice_names, reps, match=None):
    """``match``: {(reply, voice, rep): seconds} of another arm's clips; rows whose arm ends in '@' (``L@``) are given
    exactly that many seconds (the generator's ``duration``), the same text and seed as their plain arm."""
    out = []
    for row in table:
        lang = row["pair"][:2]
        for vn in voice_names:
            voice = f"{vn}_{lang}"
            for rep in range(reps):
                r = {"id": request_id(row["reply"], row["arm"], voice, rep), "reply": row["reply"], "pair": row["pair"],
                         "arm": row["arm"], "voice": voice, "rep": rep, "language": lang, "text": row["text"],
                         "seed": seed_for(row["reply"], voice, rep)}
                if row["arm"].endswith("@"):
                    if not match or (row["reply"], voice, rep) not in match:
                        continue
                    r["duration"] = match[(row["reply"], voice, rep)]
                out.append(r)
    return out


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read16k(path):
    import soundfile as sf
    import torch
    import torchaudio
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        y = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y)), sr, 16000).numpy()
    return y


# ---------------------------------------------------------------------------------------------------------------- tts
def stage_tts(out, reqs, manifest):
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    led = Ledger(out / "tts.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows]
    log(stage="tts", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    (out / "wav").mkdir(exist_ok=True)
    model = OmniVoice.from_pretrained(manifest["models"]["tts"], device_map="cuda:0", dtype=torch.float16)
    rate = int(model.sampling_rate)
    V, prompts, info = voices(), {}, {}
    for vid in sorted({r["voice"] for r in todo}):
        path = voice_path(manifest, V[vid])
        if sha(path) != V[vid]["sha256"]:
            raise SystemExit(f"voice {vid}: file digest differs from the registry")
        prompts[vid] = model.create_voice_clone_prompt(ref_audio=str(path), ref_text=V[vid]["text"])
        info[vid] = {"path": str(path), "sha256": V[vid]["sha256"]}
    (out / "voices_used.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    t_all = time.time()
    for n, r in enumerate(sorted(todo, key=lambda r: (r["voice"], r["reply"], r["rep"], r["arm"]))):
        torch.manual_seed(r["seed"]); np.random.seed(r["seed"] % 2**32); random.seed(r["seed"])
        t0 = time.time()
        try:
            extra = {"duration": r["duration"]} if r.get("duration") else {}
            wav = np.asarray(model.generate(text=r["text"], language=r["language"], voice_clone_prompt=prompts[r["voice"]], **extra)[0],
                             dtype=np.float32).reshape(-1)
            err = None if wav.size and np.isfinite(wav).all() else "empty or non-finite"
        except Exception as e:                                  # one bad text must not stop the table  # noqa: BLE001 - broad catch kept as in the run
            wav, err = np.zeros(0, dtype=np.float32), f"{type(e).__name__}: {e}"
        dt = time.time() - t0
        if err is None:
            sf.write(out / "wav" / f"{r['id']}.wav", wav, rate)
        led.add({"id": r["id"], "reply": r["reply"], "arm": r["arm"], "voice": r["voice"], "rep": r["rep"], "seed": r["seed"],
                     "seconds": round(wav.size / rate, 3), "gen_seconds": round(dt, 3), "error": err})
        if n % 200 == 0:
            log(stage="tts", done=n, of=len(todo), elapsed=round(time.time() - t_all, 1))
    del model
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ whisper
def stage_whisper(out, reqs, manifest, batch=16):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    tts = Ledger(out / "tts.jsonl").rows
    led = Ledger(out / "whisper.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows and tts.get(r["id"], {}).get("error") is None and r["id"] in tts]
    log(stage="whisper", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    src = manifest["models"]["whisper"]
    proc = WhisperProcessor.from_pretrained(src)
    model = WhisperForConditionalGeneration.from_pretrained(src, dtype=torch.float16).to("cuda").eval()
    todo.sort(key=lambda r: (r["language"], tts[r["id"]]["seconds"]))
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        by_lang = {}
        for r in chunk:
            by_lang.setdefault(r["language"], []).append(r)
        for lang, rs in by_lang.items():
            waves = [read16k(out / "wav" / f"{r['id']}.wav") for r in rs]
            feats = proc(waves, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
            with torch.inference_mode():
                ids = model.generate(input_features=feats, language=lang, task="transcribe", max_new_tokens=220)
            for r, text in zip(rs, proc.batch_decode(ids, skip_special_tokens=True)):
                led.add({"id": r["id"], "text": text.strip()})
        if (i // batch) % 25 == 0:
            log(stage="whisper", done=i + len(chunk), of=len(todo))
    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------- mms
def viterbi(emission, blank, tokens):
    """CTC Viterbi alignment: emission[t, s] log-prob of target position s; -> [(first, last frame)] per position.
    (The same recursion as the audio-delivery study's ``acoustics.forced_align``.)"""
    T, S = emission.shape
    if S == 0 or T < S:
        return None
    n = 2 * S + 1
    score = np.full(n, -np.inf)
    score[0], score[1] = blank[0], emission[0, 0]
    back = np.zeros((T, n), dtype=np.int8)
    skip = np.zeros(n, dtype=bool)
    for s in range(1, S):
        skip[2 * s + 1] = tokens[s] != tokens[s - 1]
    col = np.empty(n)
    for t in range(1, T):
        col[0::2] = blank[t]
        col[1::2] = emission[t]
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.concatenate([[-np.inf, -np.inf], score[:-2]])
        two[~skip] = -np.inf
        best = np.maximum(np.maximum(score, one), two)
        back[t] = np.where(best == score, 0, np.where(best == one, 1, 2))
        score = best + col
    state = n - 1 if score[n - 1] >= score[n - 2] else n - 2
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    spans = [[None, None] for _ in range(S)]
    for t, st in enumerate(path):
        if st % 2 == 1:
            s = st // 2
            if spans[s][0] is None:
                spans[s][0] = t
            spans[s][1] = t
    return [tuple(x) for x in spans]


def chars_in(text, vocab):
    text = unicodedata.normalize("NFC", text.lower())
    return [vocab[c] for c in text if c in vocab and c not in ("|", "<pad>", "<s>", "</s>", "<unk>")]


def greedy(logp, inv, blank):
    ids = logp.argmax(-1)
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(inv[int(i)])
        prev = i
    return "".join(out).replace("|", " ").strip()


def gop_batch(logp, a, b, probes, blank):
    """GOP of each probe (list of token ids) over frames [a, b] of logp (T x V, log-softmax), padded."""
    import torch
    import torch.nn.functional as F
    T = logp.shape[0]
    lo, hi = max(0, a - PAD_FRAMES), min(T, b + 1 + PAD_FRAMES)
    win = torch.from_numpy(logp[lo:hi]).float()
    n = win.shape[0]
    free = float(win.max(-1).values.sum())
    out = []
    for p in probes:
        if not p or len(p) > n:
            out.append(None)
            continue
        ll = -F.ctc_loss(win[:, None, :], torch.tensor([p]), torch.tensor([n]), torch.tensor([len(p)]), blank=blank,
                         reduction="sum", zero_infinity=False)
        v = float(ll)
        out.append(None if not np.isfinite(v) else round((v - free) / n, 4))
    return out


def stage_mms(out, reqs, manifest, table, spell):
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC

    from frontend.common.indicxlit import load as load_xlit
    tts = Ledger(out / "tts.jsonl").rows
    led = Ledger(out / "mms.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows and r["id"] in tts and tts[r["id"]].get("error") is None]
    log(stage="mms", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    # one fully native reference per reply: the N arm's words, any Latin word left by IndicXlit top-1
    ref_rows = {row["reply"]: row for row in table if row["arm"] == "N"}
    latin = sorted({(row["pair"][:2], re.sub(r"[^a-z]", "", w.lower())) for row in ref_rows.values() for w in row["text"].split()
                    if re.search(r"[A-Za-z]", w)} - {("hi", ""), ("ta", "")})
    xl = load_xlit(manifest["models"]["xlit"], "cuda")
    xmap = {}
    for lang in ("hi", "ta"):
        ws = [w for l, w in latin if l == lang]
        for w, nb in zip(ws, xl.nbest(ws, lang, k=1) if ws else []):
            xmap[(lang, w)] = nb[0][0] if nb else w
    del xl

    def reference(reply):
        row = ref_rows[reply]
        lang = row["pair"][:2]
        words = []
        for w in row["text"].split():
            if re.search(r"[A-Za-z]", w):
                lat = re.sub(r"[^a-z]", "", w.lower())
                rest = re.sub(r"[A-Za-z]", "", w)
                w = xmap.get((lang, lat), lat) + rest
            words.append(w)
        return words

    path = manifest["models"]["mms"]
    vocab = json.loads((Path(path) / "vocab.json").read_text(encoding="utf-8"))
    extractor = AutoFeatureExtractor.from_pretrained(path)
    model = None

    def emissions(rs):
        res = {}
        for r in rs:
            x = read16k(out / "wav" / f"{r['id']}.wav")
            inputs = extractor(x, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                logits = model(inputs.input_values.to("cuda")).logits[0]  # noqa: F821 - read from the enclosing scope; ruff misreads the later del
            res[r["id"]] = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        return res

    for lang in sorted({r["language"] for r in todo}):
        rs = [r for r in todo if r["language"] == lang]
        ml = MMS_LANG[lang]
        if model is None:
            model = Wav2Vec2ForCTC.from_pretrained(path, target_lang=ml, ignore_mismatched_sizes=True).to("cuda").eval()
        for start in range(0, len(rs), 200):                   # emissions of 200 clips at a time stay small in memory
            part = rs[start:start + 200]
            model.load_adapter(ml)
            nat = emissions(part)
            model.load_adapter("eng")
            eng = emissions(part)
            vn, ve = vocab[ml], vocab["eng"]
            inv_n, inv_e = {i: c for c, i in vn.items()}, {i: c for c, i in ve.items()}
            bn, be = vn["<pad>"], ve["<pad>"]
            for r in part:
                table_row = next(t for t in table if t["reply"] == r["reply"] and t["arm"] == r["arm"])
                words = reference(r["reply"])
                syms, word_of = [], []
                for wi, w in enumerate(words):
                    ids = chars_in(w, vn)
                    if not ids:
                        continue
                    if syms:
                        syms.append(vn["|"]); word_of.append(-1)
                    syms += ids; word_of += [wi] * len(ids)
                L = nat[r["id"]]
                spans = viterbi(L[:, syms], L[:, bn], syms) if syms else None
                rec = {"id": r["id"], "frames": int(L.shape[0]), "aligned": spans is not None}
                if spans is None:
                    led.add(rec)
                    continue
                wspan = {}
                for s, wi in enumerate(word_of):
                    if wi >= 0:
                        a, b = spans[s]
                        lo, hi = wspan.get(wi, (a, b))
                        wspan[wi] = (min(lo, a), max(hi, b))
                path_ll = float(sum(L[t, syms[s]] for s, (a, b) in enumerate(spans) for t in range(a, b + 1)))
                rec["ref_ll_per_frame"] = round(path_ll / L.shape[0], 4)
                rec["word_gop"] = [gop_batch(L, *wspan[wi], [chars_in(w, vn)], bn)[0] if wi in wspan else None
                                   for wi, w in enumerate(words)]
                rec["word_frames"] = [list(wspan[wi]) if wi in wspan else None for wi in range(len(words))]
                tg = []
                for t in table_row["targets"]:
                    wi = t["word"]
                    if wi not in wspan:
                        tg.append(None)
                        continue
                    a, b = wspan[wi]
                    s = spell.get((r["pair"], t["key"]), {})
                    cands = [c for c in ([s.get("llm")] + [x[0] for x in s.get("xlit", [])[:3]]) if c]
                    cands = list(dict.fromkeys(cands))
                    gn = gop_batch(L, a, b, [chars_in(c + t.get("suffix", ""), vn) for c in cands], bn)
                    ge = gop_batch(eng[r["id"]], a, b, [chars_in(re.sub(r"[^a-z]", "", t["key"]), ve)], be)[0]
                    lo, hi = max(0, a - PAD_FRAMES), min(L.shape[0], b + 1 + PAD_FRAMES)
                    tg.append({"key": t["key"], "word": wi, "frames": [a, b], "native": dict(zip(cands, gn)), "english": ge,
                                   "heard_native": greedy(L[lo:hi], inv_n, bn), "heard_english": greedy(eng[r["id"]][lo:hi], inv_e, be)})
                rec["targets"] = tg
                led.add(rec)
            log(stage="mms", language=lang, done=start + len(part), of=len(rs))
    del model
    torch.cuda.empty_cache()


# -------------------------------------------------------------------------------------------------------------- ecapa
def stage_ecapa(out, reqs, manifest):
    import torch
    import torch.nn.functional as F
    from speechbrain.inference.speaker import EncoderClassifier
    tts = Ledger(out / "tts.jsonl").rows
    led = Ledger(out / "ecapa.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows and r["id"] in tts and tts[r["id"]].get("error") is None]
    log(stage="ecapa", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    source = manifest["models"]["ecapa"]
    cache = Path(os.environ["XDG_CACHE_HOME"]) / "ecapa"
    cache.mkdir(parents=True, exist_ok=True)
    ecapa = EncoderClassifier.from_hparams(source=source, savedir=str(cache), overrides={"pretrained_path": source},
                                          run_opts={"device": "cuda"})

    def vector(wave):
        wave = wave / (np.max(np.abs(wave)) + 1e-7) * 0.9
        with torch.inference_mode():
            return F.normalize(ecapa.encode_batch(torch.tensor(wave)[None].to("cuda")).squeeze(), dim=-1)

    V = voices()
    prompt = {vid: vector(read16k(voice_path(manifest, V[vid]))) for vid in sorted({r["voice"] for r in todo})}
    for r in todo:
        v = vector(read16k(out / "wav" / f"{r['id']}.wav"))
        led.add({"id": r["id"], "cos_prompt": round(float((v * prompt[r["voice"]]).sum()), 4)})


# -------------------------------------------------------------------------------------------------------------- judge
def stage_judge(src, out, manifest):
    """The project's evaluation recogniser (Indic-Transcribe core, native mode), for reporting only: never a label.
    Reads the clips of run folder ``src`` (its requests), writes ``out/judge.jsonl``."""
    reqs = read_jsonl(src / "requests.jsonl")
    tts = Ledger(src / "tts.jsonl").rows
    led = Ledger(out / "judge.jsonl")
    todo = [r for r in reqs if r["id"] not in led.rows and r["id"] in tts and tts[r["id"]].get("error") is None]
    log(stage="judge", todo=len(todo), done=len(led.rows))
    if not todo:
        return
    d = manifest["models"]["judge"]
    sys.path.insert(0, d)
    from indic_transcribe import IndicTranscribe
    from long_form import transcribe_long
    asr = IndicTranscribe.from_pretrained(d, device="cuda")
    for n, r in enumerate(todo):
        wav = read16k(src / "wav" / f"{r['id']}.wav")
        text = transcribe_long(asr, wav, lang=r["language"], mode="native") if len(wav) > 40 * 16000 else \
            asr.transcribe(wav, lang=r["language"], mode="native")
        led.add({"id": r["id"], "text": text.strip()})
        if n % 200 == 0:
            log(stage="judge", done=n, of=len(todo))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--spell", type=Path, default=HERE / "inputs" / "spell.jsonl")
    p.add_argument("--voices", nargs="+", required=True)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--replies", type=int, default=0, help="first N replies per pair only (smoke)")
    p.add_argument("--stages", default="tts,whisper,mms,ecapa")
    p.add_argument("--match-run", help="a finished run whose --match-arm clip lengths the '@' arms copy")
    p.add_argument("--match-arm", default="N")
    p.add_argument("--arms", nargs="*", help="synthesize only these arms (the table's N rows still give the MMS reference)")
    p.add_argument("--judge-of", help="the judge stage reads this run's clips (same workspace) and writes here")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("runs only inside a batch compute allocation")
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    os.environ["RESEARCH_RUN_CODE"] = str(Path(os.environ["RESEARCH_MANIFEST"]).parent / "code")
    a.out.mkdir(parents=True, exist_ok=True)
    table = read_jsonl(a.table)
    if a.replies:
        keep = {}
        for row in table:
            keep.setdefault(row["pair"], [])
            if row["reply"] not in keep[row["pair"]] and len(keep[row["pair"]]) < a.replies:
                keep[row["pair"]].append(row["reply"])
        ok = {x for v in keep.values() for x in v}
        table = [row for row in table if row["reply"] in ok]
    spell = {(s["pair"], s["key"]): s for s in read_jsonl(a.spell)}
    match = None
    if a.match_run:
        base = Path(manifest["remote_workspace"]) / "runs" / a.match_run / "out"
        tts_m = {r["id"]: r for r in read_jsonl(base / "tts.jsonl")}
        match = {(q["reply"], q["voice"], q["rep"]): tts_m[q["id"]]["seconds"] for q in read_jsonl(base / "requests.jsonl")
                 if q["arm"] == a.match_arm and q["id"] in tts_m and tts_m[q["id"]].get("error") is None}
    reqs = requests_of([row for row in table if not a.arms or row["arm"] in a.arms], a.voices, a.reps, match)
    (a.out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in reqs),
                                          encoding="utf-8")
    log(requests=len(reqs), host=socket.gethostname(), job=os.environ.get("JOB_ID"), python=sys.executable)
    for st in a.stages.split(","):
        t0 = time.time()
        if st == "tts":
            stage_tts(a.out, reqs, manifest)
        elif st == "whisper":
            stage_whisper(a.out, reqs, manifest)
        elif st == "mms":
            stage_mms(a.out, reqs, manifest, table, spell)
        elif st == "ecapa":
            stage_ecapa(a.out, reqs, manifest)
        elif st == "judge":
            src = Path(manifest["remote_workspace"]) / "runs" / a.judge_of / "out" if a.judge_of else a.out
            stage_judge(src, a.out, manifest)
        else:
            raise SystemExit(f"unknown stage {st}")
        log(stage=st, finished=True, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
