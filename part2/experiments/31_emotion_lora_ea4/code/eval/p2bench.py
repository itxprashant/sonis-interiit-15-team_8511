#!/usr/bin/env python
"""Track 1 Part 2 benchmark with the official automatic measures (Rime Track 1, 2026).

Official measures, as the problem statement defines them:
  speaker similarity  cosine(enrollment, output) with microsoft/wavlm-base-plus-sv, mean per target language,
                      divided by the same mean for real recordings, kept in [0, 1]. Points = 2 x mean over hi/ta/en.
  intelligibility     CER from whisper-large-v3, language forced. NFC, lowercase, punctuation removed, whitespace
                      collapsed, no clipping. (1 - CER) / (1 - CER of real recordings), kept in [0, 1]. Points = 1.5 x mean.
  CIs                 Appendix A hash bootstrap: 1000 replicates, each language resampled on its own key.
Public data has nobody who also recorded the target language, so both reference values are proxies:
  similarity reference  cosine(enrollment, two held-out real clips of the same speaker in the enrollment language)
  CER reference         whisper-large-v3 CER on the real recording of each target sentence (another speaker)

Enrollment follows the official input: one 10-12 s clip (same-speaker read clips joined by 0.3 s of silence) and no
transcript. Every model that needs a transcript gets the same whisper-large-v3 transcript of that clip.

prep    CPU  speakers, enrollment clips, held-out clips, target sentences with their real audio, items
enroll  GPU  whisper-large-v3 transcript of each enrollment clip, then scores of the real recordings
gen     GPU  one model through its official inference code and defaults
score   GPU  official measures plus diagnostics for one model
report  CPU  tables
"""
import argparse, csv, hashlib, io, itertools, json, os, random, re, sys, time, unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("<ROOT>")
MODELS = ROOT / "models"
T1 = ROOT / "t1_bench"
CMP5 = T1 / "cmp5"
OUT = Path(os.environ.get("P2BENCH_OUT") or (T1 / "p2" / "bench"))       # P2BENCH_OUT: another item set (p2bho.py's held-out Bhojpuri)
KB = {"hi": ROOT / "data/kathbath/hindi", "ta": ROOT / "data/kathbath/tamil"}
SVARAH = ROOT / "data/svarah"
SV_KEY = ["gender", "age-group", "primary_language", "native_place_state", "native_place_district",
          "highest_qualification", "job_category", "occupation_domain"]
LANGS = ("hi", "ta", "en")
WHISPER = {"hi": "hindi", "ta": "tamil", "en": "english", "bho": "hindi"}
LID_CODE = {"hi": "hin", "ta": "tam", "en": "eng", "bho": "bho"}
N_SPK, N_SENT, N_CROSS, N_SAME, N_BHO = 20, 40, 4, 2, 2
ENR_MIN, ENR_MAX, GAP = 10.0, 12.0, 0.3
MODELS_ALL = ["omnivoice", "cascade", "cascade_ez", "cascade_afull", "cascade_aemo", "cascade_afullbho", "dhvaani", "indicf5",
              "f5", "mahatts"]
P2C = ROOT / "part2_cascade"
TRAINED = {"cascade_afull": P2C / "runs/a_full/checkpoint-40000", "cascade_aemo": P2C / "runs/a_emo/checkpoint-72000",
           "cascade_afullbho": ROOT / "part2_cascade_bhojpuri/runs/a_full_bho/checkpoint-10000"}
SUPPORT = {"omnivoice": {"hi", "ta", "en", "bho"}, "dhvaani": {"hi", "ta", "en", "bho"},
           "indicf5": {"hi", "ta", "bho"}, "f5": {"hi", "ta", "en", "bho"}, "mahatts": {"hi", "ta", "en", "bho"},
           "cascade": {"hi", "ta", "en", "bho"}, "cascade_ez": {"hi", "ta", "en", "bho"},
           "cascade_afull": {"hi", "ta", "en", "bho"}, "cascade_aemo": {"hi", "ta", "en", "bho"},
           "cascade_afullbho": {"hi", "ta", "en", "bho"}}
NOTE = {"indicf5": "model card has no English; Bhojpuri not on the card",
        "f5": "F5-TTS v1 Base is trained on English and Chinese only; not an eligible Part 2 baseline",
        "mahatts": "Smolie-in for every language; Bhojpuri read with the Hindi language id; the enrollment clip is passed "
                   "as consecutive 5.5 s pieces because infer_tts keeps only the first 5.8 s of each reference",
        "dhvaani": "", "omnivoice": "",
        "cascade": "the original prompt-side cascade (part2_cascade system 2): base OmniVoice, same settings as the "
                   "omnivoice row, cloning enrollment + 0.3 s + <= 10 s of a same-gender native voice of the target "
                   "language converted into the enrolled voice by the released Seed-VC (t1_bench/cascade/cascade.py)",
        "cascade_ez": "the same cascade with the released EZ-VC (part2_cascade/pipeline/ezvc.py, nfe 32) as the "
                      "converter instead of Seed-VC; nothing trained",
        "cascade_afull": "the same cascade (released Seed-VC, same pvc_mix prompts) with the team's trained OmniVoice a_full "
                         "checkpoint-40000 (LoRA merged + hi/ta/en soft prompts, loaded as his eval_omni.load_model)",
        "cascade_aemo": "the same cascade (released Seed-VC, same pvc_mix prompts) with the team's emotion-arm OmniVoice a_emo "
                        "checkpoint-72000 (hi/ta/en soft prompts only, loaded as his eval_omni.load_model)",
        "cascade_afullbho": "the same cascade (released Seed-VC, same pvc_mix prompts) with the team's a_full_bho checkpoint-10000 "
                            "(a_full continued 10k steps with Bhojpuri x4; LoRA merged + hi/ta/en/bho soft prompts). Its "
                            "training set contains all 40 Bhojpuri sentences of this bench, so its bho rows here are not "
                            "held out; the held-out Bhojpuri set is p2bho.py's bench_bho"}
BOOT_SEED, BOOT_R = 0, 1000


def nfc(s): return unicodedata.normalize("NFC", s or "")
def nw(t): return len(t.split())
def gnorm(g): g = str(g or "").lower(); return "f" if g.startswith("f") else "m" if g.startswith("m") else "u"


def norm_text(s):
    """Official CER normalization: NFC, lowercase, remove punctuation, collapse whitespace."""
    s = nfc(s).lower()
    s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    return " ".join(s.split())


def cer(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return float(len(h) > 0)
    prev = list(range(len(h) + 1))
    for i, ca in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, cb in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] / len(r)


def item_seed(iid): return int(hashlib.sha256(iid.encode("utf-8")).hexdigest()[:8], 16) % (2 ** 31)


# ---------------------------------------------------------------- Appendix A bootstrap
def hnum(s): return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def boot_draws(seed, measure, r, n):
    return [hnum(f"{seed}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)]


def sort_ids(ids): return sorted(ids, key=lambda s: s.encode("utf-8"))


def selftest():
    got = boot_draws(123, "facts_and_names", 1, 10)[:3]
    assert got == [0, 8, 1], got
    assert norm_text("Hello, World।  ok?") == "hello world ok", norm_text("Hello, World।  ok?")
    assert abs(cer("abcd", "abed") - 0.25) < 1e-9
    print("selftest ok: Appendix A example positions", got)


# ---------------------------------------------------------------- audio I/O
def read_cell(path, col, index):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    seen = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if seen + n > index:
            return pf.read_row_group(rg, columns=[col]).column(col)[index - seen].as_py()
        seen += n
    raise IndexError(index)


def decode(cell):
    import soundfile as sf
    b = cell.get("bytes") if isinstance(cell, dict) else cell
    y, sr = sf.read(io.BytesIO(b), dtype="float32")
    return (y.mean(1) if y.ndim == 2 else y), sr


def to16(y, sr):
    if sr == 16000:
        return np.asarray(y, dtype=np.float32)
    import torch, torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), sr, 16000).numpy()


def load16(p, max_s=None):
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float32")
    y = to16(y.mean(1) if y.ndim == 2 else y, sr)
    return y[: int(max_s * 16000)] if max_s else y


def wsave(p, y, sr=16000):
    import soundfile as sf
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp.wav")
    sf.write(str(t), np.clip(y, -1, 1), sr, subtype="PCM_16")
    t.replace(p)


# ---------------------------------------------------------------- prep
def kathbath_rows(L):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(KB[L].glob("*.parquet")):
        t = pq.read_table(f, columns=["text", "duration", "gender", "speaker_id"]).to_pylist()
        for i, d in enumerate(t):
            rows.append(dict(file=str(f), i=i, col="audio_filepath", text=nfc(d["text"]).strip(),
                             dur=float(d["duration"] or 0), spk=f"kb{L}{d['speaker_id']}", g=gnorm(d["gender"])))
    return rows


def svarah_rows():
    """Svarah has no speaker id and its rows are shuffled. The full demographic record (8 fields) gives 115 distinct
    keys for Svarah's 117 speakers, about 47 clips each. Keys with more than 80 clips likely merge two people and are
    dropped; the held-out similarity reference flags any remaining merge."""
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(SVARAH.rglob("*.parquet")):
        t = pq.read_table(f, columns=["text", "duration"] + SV_KEY).to_pylist()
        for i, d in enumerate(t):
            key = "|".join(str(d.get(k)) for k in SV_KEY)
            rows.append(dict(file=str(f), i=i, col="audio_filepath", text=nfc(d["text"]).strip(),
                             dur=float(d["duration"] or 0), spk="sv" + hashlib.sha1(key.encode()).hexdigest()[:8],
                             g=gnorm(d["gender"])))
    n = defaultdict(int)
    for r in rows:
        n[r["spk"]] += 1
    keep = {s for s, c in n.items() if c <= 80}
    print(f"[prep en] svarah keys={len(n)} kept={len(keep)} (<=80 clips)", flush=True)
    return [r for r in rows if r["spk"] in keep]


def enroll_plan(clips, rng):
    """2-4 clips whose joined length lands in [ENR_MIN, ENR_MAX], plus 2 other clips held out for the reference."""
    c = [r for r in clips if 2.5 <= r["dur"] <= 9.0 and nw(r["text"]) >= 3]
    rng.shuffle(c)
    c = c[:14]
    for k in (2, 3, 4):
        for combo in itertools.combinations(range(len(c)), k):
            tot = sum(c[i]["dur"] for i in combo) + GAP * (k - 1)
            if ENR_MIN <= tot <= ENR_MAX:
                rest = [c[i] for i in range(len(c)) if i not in combo]
                if len(rest) >= 2:
                    return [c[i] for i in combo], rest[:2]
    return None


def interleave(a, b):
    out = [x for pair in zip(a, b) for x in pair]
    return out + a[len(b):] + b[len(a):]


def vaani_bho_sents(rng, need):
    sys.path.insert(0, str(T1))
    import bho_bias as B
    rows, ac = B.vaani_rows("bho", argparse.Namespace(nfiles=24, spk_col=None))
    rows = [r for r in rows if 5 <= nw(r["text"]) <= 20]
    rng.shuffle(rows)
    out, seen_s, seen_t = [], set(), set()
    by_f = defaultdict(list)
    for r in rows[:600]:
        by_f[r["f"]].append(r)
    for f, rs in by_f.items():
        blobs = B.audio_for(f, ac, {r["i"] for r in rs})
        for r in rs:
            if r["spk"] in seen_s or r["text"] in seen_t or r["i"] not in blobs:
                continue
            try:
                y, sr = decode(blobs[r["i"]])
            except Exception:
                continue
            if not 2.5 <= len(y) / sr <= 12:
                continue
            seen_s.add(r["spk"])
            seen_t.add(r["text"])
            out.append(dict(text=nfc(r["text"]), y=to16(y, sr), spk=f"va{r['spk']}", src=f"{Path(f).name}:{r['i']}"))
            if len(out) >= need:
                return out
    return out


def prep(a):
    rng = random.Random(a.seed)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    pools = {"hi": kathbath_rows("hi"), "ta": kathbath_rows("ta"), "en": svarah_rows()}
    speakers, sents = [], {}
    for L in LANGS:
        rows = pools[L]
        by = defaultdict(list)
        for r in rows:
            by[r["spk"]].append(r)
        cand = []
        for s in sorted(by):
            p = enroll_plan(list(by[s]), rng)
            if p:
                cand.append((s, p))
        rng.shuffle(cand)
        fem = [x for x in cand if by[x[0]][0]["g"] == "f"]
        mal = [x for x in cand if by[x[0]][0]["g"] == "m"]
        pick = interleave(fem, mal)[:N_SPK]
        print(f"[prep {L}] speakers usable={len(cand)} (f={len(fem)} m={len(mal)}) picked={len(pick)}", flush=True)
        for k, (s, (enr, held)) in enumerate(pick):
            ys, gt = [], []
            for r in enr:
                y, sr = decode(read_cell(r["file"], r["col"], r["i"]))
                ys += [to16(y, sr), np.zeros(int(GAP * 16000), np.float32)]
                gt.append(r["text"])
            y = np.concatenate(ys[:-1])
            ep = OUT / "audio/enroll" / f"{L}{k:02d}.wav"
            wsave(ep, y)
            hp = []
            for j, r in enumerate(held):
                yh, srh = decode(read_cell(r["file"], r["col"], r["i"]))
                q = OUT / "audio/heldout" / f"{L}{k:02d}_{j}.wav"
                wsave(q, to16(yh, srh))
                hp.append(str(q))
            speakers.append(dict(sid=f"{L}{k:02d}", lang=L, spk=s, g=by[s][0]["g"], enroll=str(ep),
                                 enroll_dur=round(len(y) / 16000, 2), enroll_gt=" ".join(gt), heldout=hp))
        used = {s for s, _ in pick}
        pool = [r for r in rows if r["spk"] not in used and 5 <= nw(r["text"]) <= 20 and 2.5 <= r["dur"] <= 12]
        rng.shuffle(pool)
        tl, seen_t, seen_s = [], set(), set()
        for r in pool:
            if r["text"] in seen_t or r["spk"] in seen_s:
                continue
            y, sr = decode(read_cell(r["file"], r["col"], r["i"]))
            q = OUT / "audio/real" / f"{L}_{len(tl):02d}.wav"
            wsave(q, to16(y, sr))
            seen_t.add(r["text"])
            seen_s.add(r["spk"])
            tl.append(dict(tid=f"{L}_{len(tl):02d}", text=r["text"], real=str(q), spk=r["spk"]))
            if len(tl) >= N_SENT:
                break
        sents[L] = tl
        print(f"[prep {L}] sentences={len(tl)}", flush=True)
    bho = vaani_bho_sents(rng, N_SENT)
    sents["bho"] = []
    for k, s in enumerate(bho):
        q = OUT / "audio/real" / f"bho_{k:02d}.wav"
        wsave(q, s["y"])
        sents["bho"].append(dict(tid=f"bho_{k:02d}", text=s["text"], real=str(q), spk=s["spk"], src=s["src"]))
    print(f"[prep bho] sentences={len(sents['bho'])}", flush=True)

    items = []
    off = {"hi": 0, "ta": 13, "en": 27}
    for sp in speakers:
        L, k = sp["lang"], int(sp["sid"][-2:])
        for T, kind, n in [(t, "cross", N_CROSS) for t in LANGS if t != L] + [(L, "same", N_SAME), ("bho", "bho", N_BHO)]:
            for j in range(n):
                s = sents[T][(k * n + j + off[L]) % len(sents[T])]
                iid = f"{kind}-{T}-{sp['sid']}-{j}"
                items.append(dict(item_id=iid, kind=kind, target_lang=T, enroll_lang=L, sid=sp["sid"], tid=s["tid"],
                                  text=s["text"], seed=item_seed(iid)))
    (OUT / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "sents.json").write_text(json.dumps(sents, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / "items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0].keys()))
        w.writeheader()
        w.writerows(items)
    c = defaultdict(int)
    for it in items:
        c[(it["kind"], it["target_lang"])] += 1
    print(f"[prep] items={len(items)} {dict(c)}", flush=True)


def read_items(): return list(csv.DictReader(open(OUT / "items.csv", encoding="utf-8")))
def read_speakers(): return {s["sid"]: s for s in json.loads((OUT / "speakers.json").read_text(encoding="utf-8"))}
def read_sents(): return {s["tid"]: s for v in json.loads((OUT / "sents.json").read_text(encoding="utf-8")).values() for s in v}


# ---------------------------------------------------------------- scorers
class Scorers:
    def __init__(self, utmos=True, lid=True):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector, pipeline
        self.torch = torch
        self.asr = pipeline("automatic-speech-recognition", model=str(MODELS / "whisper-large-v3"),
                            torch_dtype=torch.float16, device="cuda:0")
        d = str(MODELS / "wavlm-base-plus-sv")
        self.fe, self.sv = AutoFeatureExtractor.from_pretrained(d), WavLMForXVector.from_pretrained(d).cuda().eval()
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        src = str(MODELS / "spkrec-ecapa-voxceleb")
        self.ec = EncoderClassifier.from_hparams(source=src, savedir=str(OUT / "_ecapa_sb"),
                                                 overrides={"pretrained_path": src}, run_opts={"device": "cuda"})
        self.lid = self.mos = None
        if lid:
            from transformers import Wav2Vec2ForSequenceClassification
            d = str(MODELS / "mms-lid-4017")
            self.lid_fe = AutoFeatureExtractor.from_pretrained(d)
            self.lid = Wav2Vec2ForSequenceClassification.from_pretrained(d).cuda().eval()
            self.lid_ix = {v.lower(): int(k) for k, v in self.lid.config.id2label.items()}
        if utmos:
            self.mos = load_utmos()
        self.cache = {}

    def transcribe(self, paths, lang):
        out = []
        for k in range(0, len(paths), 16):
            batch = [{"raw": load16(p, 30), "sampling_rate": 16000} for p in paths[k:k + 16]]
            res = self.asr(batch, batch_size=16, generate_kwargs={"language": WHISPER[lang], "task": "transcribe"})
            out += [r["text"] for r in res]
        return out

    def emb(self, p):
        if p not in self.cache:
            torch = self.torch
            y = load16(p)
            inp = self.fe(y, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                w = self.sv(input_values=inp["input_values"].cuda()).embeddings
                e = self.ec.encode_batch(torch.from_numpy(y)[None].cuda()).reshape(-1)
            self.cache[p] = (torch.nn.functional.normalize(w, dim=-1)[0].cpu(), torch.nn.functional.normalize(e, dim=0).cpu())
        return self.cache[p]

    def sims(self, a, b):
        ea, eb = self.emb(a), self.emb(b)
        return float(ea[0] @ eb[0]), float(ea[1] @ eb[1])

    def lid_p(self, p, lang):
        if self.lid is None:
            return float("nan")
        torch = self.torch
        inp = self.lid_fe(load16(p, 20), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            pr = self.lid(inp["input_values"].cuda()).logits.softmax(-1)[0]
        i = self.lid_ix.get(LID_CODE[lang])
        return float(pr[i]) if i is not None else float("nan")

    def utmos(self, p):
        if self.mos is None:
            return float("nan")
        return float(np.asarray(self.mos.predict(data=load16(p, 30), sr=16000, verbose=False)).reshape(-1)[0])


def load_utmos():
    """UTMOSv2 offline, as cmp5 loaded it. Diagnostic only: trained on English MOS data."""
    import importlib, traceback
    sys.path.insert(0, str(ROOT / "third_party" / "UTMOSv2"))
    try:
        import utmosv2, timm
        import utmosv2.model.ssl as utmos_ssl
        cfgm = importlib.import_module("utmosv2.config.fusion_stage3")
        cfgm.model.multi_spec.pretrained = False
        _tc = timm.create_model
        timm.create_model = lambda name, *a, **k: _tc(name, *a, **{**k, "pretrained": False})
        _shape = utmos_ssl.get_ssl_output_shape
        utmos_ssl.get_ssl_output_shape = lambda name: (13, 768) if "wav2vec2-base" in str(name) else _shape(name)
        from transformers import AutoFeatureExtractor as AFE, AutoModel as AM
        local = str(MODELS / "wav2vec2-base")

        def wrap(fn):
            def w(name, *a, **k):
                if str(name) in ("facebook/wav2vec2-base", local):
                    name, k["local_files_only"] = local, True
                return fn(name, *a, **k)
            return w
        AFE.from_pretrained, AM.from_pretrained = wrap(AFE.from_pretrained), wrap(AM.from_pretrained)
        return utmosv2.create_model(pretrained=True, checkpoint_path=str(MODELS / "utmosv2" / "fold0_s42_best_model.pth"),
                                    device="cuda")
    except Exception:
        traceback.print_exc()
        return None


# ---------------------------------------------------------------- enroll + real
def pause_split(p, min_gap=0.25):
    """Cut an enrollment clip at its silent joins (runs of exact zeros), as a VAD front end would at pauses."""
    y = load16(p)
    z = np.flatnonzero(y != 0)
    cuts, start = [], z[0]
    for a, b in zip(z[:-1], z[1:]):
        if b - a > min_gap * 16000:
            cuts.append(y[start:a + 1])
            start = b
    cuts.append(y[start:z[-1] + 1])
    return cuts


def transcribe_enroll(sc, spk):
    """One Whisper pass per pause-delimited segment, joined. Whole-clip decoding dropped an entire sentence for hi00
    (DhVaani then babbled); segment-wise decoding is the frozen policy."""
    asr = {}
    for L in LANGS:
        sids = [s for s in spk if spk[s]["lang"] == L]
        for s in sids:
            segs = pause_split(spk[s]["enroll"])
            tmp = []
            for k, y in enumerate(segs):
                q = OUT / "_segs" / f"{s}_{k}.wav"
                wsave(q, y)
                tmp.append(str(q))
            asr[s] = " ".join(h.strip() for h in sc.transcribe(tmp, L))
        errs = [cer(spk[s]["enroll_gt"], asr[s]) for s in sids]
        short = [s for s in sids if len(norm_text(asr[s])) < 0.8 * len(norm_text(spk[s]["enroll_gt"]))]
        print(f"[enroll {L}] n={len(sids)} transcript CER vs ground truth {np.mean(errs):.3f} "
              f"(max {max(errs):.2f}); shorter than 80% of the truth: {short}", flush=True)
    return asr


def enroll_asr(a):
    """Redo only the enrollment transcripts; the old whole-clip ones are kept as enroll_asr_wholeclip.json."""
    sc = Scorers(utmos=False, lid=False)
    p = OUT / "enroll_asr.json"
    if p.exists() and not (OUT / "enroll_asr_wholeclip.json").exists():
        p.replace(OUT / "enroll_asr_wholeclip.json")
    asr = transcribe_enroll(sc, read_speakers())
    p.write_text(json.dumps(asr, ensure_ascii=False, indent=1), encoding="utf-8")
    old = json.loads((OUT / "enroll_asr_wholeclip.json").read_text(encoding="utf-8"))
    changed = sorted(s for s in asr if asr[s] != old.get(s))
    print(f"[enroll_asr] transcripts changed for {len(changed)} of {len(asr)} speakers", flush=True)
    for s in changed:
        print(f"  {s}: cer_old={cer(read_speakers()[s]['enroll_gt'], old[s]):.2f} "
              f"cer_new={cer(read_speakers()[s]['enroll_gt'], asr[s]):.2f}", flush=True)


def enroll(a):
    sc = Scorers(utmos=True, lid=True)
    spk, sents = read_speakers(), read_sents()
    asr = transcribe_enroll(sc, spk)
    (OUT / "enroll_asr.json").write_text(json.dumps(asr, ensure_ascii=False, indent=1), encoding="utf-8")
    ref = {}
    for s, sp in spk.items():
        pairs = [sc.sims(sp["enroll"], h) for h in sp["heldout"]]
        ref[s] = dict(sim=float(np.mean([p[0] for p in pairs])), ecapa=float(np.mean([p[1] for p in pairs])))
    real = {}
    for T in ("hi", "ta", "en", "bho"):
        tids = [t for t in sents if t.startswith(T + "_")]
        hyps = sc.transcribe([sents[t]["real"] for t in tids], T)
        for t, h in zip(tids, hyps):
            p = sents[t]["real"]
            real[t] = dict(cer=cer(sents[t]["text"], h), hyp=h, dur=len(load16(p)) / 16000, lid=sc.lid_p(p, T),
                           utmos=sc.utmos(p))
        print(f"[real {T}] n={len(tids)} CER={np.mean([real[t]['cer'] for t in tids]):.3f}", flush=True)
    (OUT / "real_scores.json").write_text(json.dumps(dict(speaker_ref=ref, sentences=real), ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print("[enroll] done", flush=True)


# ---------------------------------------------------------------- model adapters (official code and defaults)
def patch_torchaudio_io():
    """The cluster's torchaudio routes wav I/O through torchcodec/FFmpeg, which is not installed. Same behaviour via soundfile."""
    import soundfile as sf, torch, torchaudio

    def load(path, *a, **k):
        y, sr = sf.read(str(path), dtype="float32")
        y = y.T if y.ndim == 2 else y[None]
        return torch.from_numpy(np.ascontiguousarray(y)), int(sr)

    def save(path, wav, sample_rate, *a, **k):
        y = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        sf.write(str(path), y.T if y.ndim == 2 else y, int(sample_rate))
    torchaudio.load, torchaudio.save = load, save


class OmniVoiceA:
    """k2-fsa OmniVoice: README usage, generation defaults (32 steps, guidance 2.0, denoise on), fp16."""
    def __init__(self):
        import torch
        from omnivoice import OmniVoice
        self.torch = torch
        self.m = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda:0", dtype=torch.float16)

    def __call__(self, text, lang, ref, ref_text, seed, dest):
        self.torch.manual_seed(seed)
        return np.asarray(self.m.generate(text=text, language=lang, ref_audio=ref, ref_text=ref_text)[0],
                          dtype=np.float32).reshape(-1), 24000


class DhVaaniA:
    """ARTPARK-IISc DhVaani-0.5 standalone API: synthesize(num_step=16, guidance_scale=1.0, speed=1.0)."""
    def __init__(self):
        src = CMP5 / "dhvaani"
        sys.path.insert(0, str(src))
        from dhvaani import DhVaani
        self.m = DhVaani(model_dir=str(src), device="cuda")

    def __call__(self, text, lang, ref, ref_text, seed, dest):
        import soundfile as sf
        self.m.synthesize(text, ref, ref_text, out_path=str(dest), num_step=16, guidance_scale=1.0, speed=1.0, seed=seed)
        y, sr = sf.read(str(dest), dtype="float32")
        return (y.mean(1) if y.ndim == 2 else y), sr


class IndicF5A:
    """AI4Bharat IndicF5 through its own INF5Model.forward, including its own reference preprocessing.
    Only the loading is patched (offline files, torch.compile key prefix); cmp5 loaded all 364 keys this way."""
    def __init__(self):
        import torch, huggingface_hub, safetensors.torch as st
        self.torch = torch
        ind, vocos = MODELS / "indicf5", MODELS / "vocos-mel-24khz"
        ckpt, vocab = ind / "model.safetensors", ind / "checkpoints" / "vocab.txt"
        for name in [n for n in sys.modules if n == "f5_tts" or n.startswith("f5_tts.")]:
            del sys.modules[name]
        sys.path.insert(0, str(ind))
        torch.compile = lambda m, *a, **k: m
        _hf = huggingface_hub.hf_hub_download

        def local_hf(repo_id, filename=None, *a, **k):
            filename = filename or k.get("filename")
            for base in (Path(str(repo_id)), ind):
                if filename and (base / filename).exists():
                    return str(base / filename)
            return _hf(repo_id, filename, *a, **k)
        huggingface_hub.hf_hub_download = local_hf
        _lf = st.load_file

        def load_cpu(path, device="cpu"):
            sd = _lf(path, device="cpu")
            return sd if str(device) == "cpu" else {k: v.to(device) for k, v in sd.items()}
        st.load_file = load_cpu
        import f5_tts.infer.utils_infer as ui
        _lv, _lm = ui.load_vocoder, ui.load_model

        def strip(sd):
            out = {}
            for k, v in sd.items():
                for pref in ("ema_model._orig_mod.", "ema_model.", "_orig_mod."):
                    if k.startswith(pref):
                        k = k[len(pref):]
                        break
                if not (k.startswith("vocoder") or k in ("initted", "step")):
                    out[k] = v
            return out

        def load_ckpt(model, ckpt_path, device, dtype=None, use_ema=True):
            model = model.to(dtype or torch.float32)
            raw = load_cpu(str(ckpt_path or ckpt))
            missing, unexpected = model.load_state_dict(strip(raw), strict=False)
            print(f"[indicf5] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
            if missing:
                raise RuntimeError(f"IndicF5 weights missing: {missing[:5]}")
            return model.to(device)
        ui.load_vocoder = lambda *a, **k: _lv("vocos", True, str(vocos), k.get("device") or (a[3] if len(a) > 3 else "cuda"))
        ui.load_checkpoint = load_ckpt
        ui.load_model = lambda cls, cfg, ckpt_path="", *a, **k: _lm(cls, cfg, ckpt_path if ckpt_path and Path(str(ckpt_path)).exists() else str(ckpt), *a, **k)
        import importlib.util
        spec = importlib.util.spec_from_file_location("inf5_local", str(ind / "model.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["inf5_local"] = mod
        spec.loader.exec_module(mod)
        self.m = mod.INF5Model(mod.INF5Config(ckpt_path=str(ckpt), vocab_path=str(vocab))).to("cuda").eval()

    def __call__(self, text, lang, ref, ref_text, seed, dest):
        import soundfile as sf
        self.torch.manual_seed(seed)
        # forward() writes a WAV buffer and reads it back with pydub's wave reader; keep it 16-bit PCM so no FFmpeg
        # is needed (same shim cmp5 used). Nothing else in forward() is changed.
        real_write = sf.write

        def pcm_write(*a, **k):
            if k.get("format") == "WAV" and "subtype" not in k:
                k["subtype"] = "PCM_16"
            return real_write(*a, **k)
        sf.write = pcm_write
        try:
            y = np.squeeze(np.asarray(self.m(text, ref_audio_path=ref, ref_text=ref_text)))
        finally:
            sf.write = real_write
        if y.dtype == np.int16:
            y = y.astype(np.float32) / 32768.0
        return y.astype(np.float32).reshape(-1), 24000


class F5A:
    """SWivid F5-TTS v1 Base through f5_tts.api.F5TTS.infer defaults (nfe 32, cfg 2, sway -1, speed 1)."""
    def __init__(self):
        for name in [n for n in sys.modules if n == "f5_tts" or n.startswith("f5_tts.")]:
            del sys.modules[name]
        sys.path.insert(0, str(CMP5 / "F5-TTS" / "src"))
        from f5_tts.api import F5TTS
        d = MODELS / "f5-tts" / "F5TTS_v1_Base"
        self.m = F5TTS(model="F5TTS_v1_Base", ckpt_file=str(d / "model_1250000.safetensors"), vocab_file=str(d / "vocab.txt"),
                       vocoder_local_path=str(MODELS / "vocos-mel-24khz"), device="cuda")

    def __call__(self, text, lang, ref, ref_text, seed, dest):
        wav, sr, _ = self.m.infer(ref_file=ref, ref_text=ref_text, gen_text=text, seed=seed)
        return np.asarray(wav, dtype=np.float32).reshape(-1), int(sr)


class MahaA:
    """Dubverse MahaTTS (Smolie-in) through maha_tts.infer_tts, as in the repository README.
    infer_tts wants a list of reference clips ("preferably more than 3"), reads each with scipy at 22.05 kHz 16-bit
    and keeps its first 500 mel frames (5.8 s). The enrollment clip is therefore cut into consecutive <=5.5 s pieces."""
    LANG = {"en": "english", "hi": "hindi", "ta": "tamil", "bho": "hindi"}

    def __init__(self):
        import os, torch
        os.environ["MAHATTS_DIR"] = str(CMP5 / "mahatts")
        sys.path.insert(0, str(CMP5 / "MahaTTS"))
        from maha_tts import config, infer_tts, load_models
        self.torch, self.config, self.infer = torch, config, infer_tts
        self.parts = load_models("Smolie-in", torch.device("cuda"))
        self.refs = {}

    def pieces(self, ref):
        if ref not in self.refs:
            import torch, torchaudio
            y = torchaudio.functional.resample(torch.from_numpy(load16(ref)), 16000, 22050).numpy()
            n = int(5.5 * 22050)
            out = []
            for k in range(0, len(y), n):
                if len(y) - k < 1.5 * 22050 and out:
                    break
                q = OUT / "_maha_refs" / f"{Path(ref).stem}_{len(out)}.wav"
                wsave(q, y[k:k + n], 22050)
                out.append(str(q))
            self.refs[ref] = out
        return self.refs[ref]

    def __call__(self, text, lang, ref, ref_text, seed, dest):
        torch = self.torch
        torch.manual_seed(seed)
        language = torch.tensor(self.config.lang_index[self.LANG[lang]], device="cuda").unsqueeze(0)
        diff_model, ts_model, vocoder, diffuser = self.parts
        audio, sr = self.infer(text, self.pieces(ref), diffuser, diff_model, ts_model, vocoder, language)
        audio = np.asarray(audio)
        if np.issubdtype(audio.dtype, np.integer):
            audio = audio.astype(np.float32) / 32768.0
        return audio.astype(np.float32).reshape(-1), int(sr)


class CascadeA(OmniVoiceA):
    """OmniVoiceA with the prompt replaced by the cascade's pvc_mix (t1_bench/cascade/cascade.py)."""
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(T1 / "cascade"))
        import cascade
        self.m = cascade.Cascade(self.m)


class CascadeEZA(CascadeA):
    """CascadeA with the EZ-VC-converted native clips (precomputed by casc_ezprep.py) instead of Seed-VC's."""
    def __init__(self):
        super().__init__()
        self.m.conv_tag = "_ez"


def trained_cascade(name):
    class _A(OmniVoiceA):
        """the team's trained OmniVoice inside the original cascade. Loading follows his train/omnivoice/eval_omni.py
        load_model: LoRA adapter merged into model.llm, then the per-language soft prompts installed."""
        def __init__(self):
            super().__init__()
            ck = TRAINED[name]
            if (ck / "adapter").exists():
                from peft import PeftModel
                self.m.llm = PeftModel.from_pretrained(self.m.llm, str(ck / "adapter")).merge_and_unload()
            sys.path.insert(0, str(P2C))
            from train.omnivoice.prompts import LanguagePrompts, install
            install(self.m, LanguagePrompts.load(ck / "prompts", self.m))
            print(f"[{name}] loaded {ck}", flush=True)
            sys.path.insert(0, str(T1 / "cascade"))
            import cascade
            self.m = cascade.Cascade(self.m)
    return _A


ADAPTERS = {"omnivoice": OmniVoiceA, "dhvaani": DhVaaniA, "indicf5": IndicF5A, "f5": F5A, "mahatts": MahaA,
            "cascade": CascadeA, "cascade_ez": CascadeEZA, "cascade_afull": trained_cascade("cascade_afull"),
            "cascade_aemo": trained_cascade("cascade_aemo"), "cascade_afullbho": trained_cascade("cascade_afullbho")}


def gen_logs(m):
    return [p for p in [OUT / "gen" / f"{m}.csv"] + sorted((OUT / "gen").glob(f"{m}.s*.csv")) if p.exists()]


def read_gen(m):
    """All generation logs of one model (unsharded and sharded), a produced row beating a failed one."""
    g = {}
    for p in gen_logs(m):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["item_id"] not in g or g[r["item_id"]]["ok"] != "1":
                g[r["item_id"]] = r
    return g


def gen(a):
    import soundfile as sf, torch
    patch_torchaudio_io()
    m = a.model
    items, spk = read_items(), read_speakers()
    asr = json.loads((OUT / "enroll_asr.json").read_text(encoding="utf-8"))
    out = OUT / "audio" / m
    out.mkdir(parents=True, exist_ok=True)
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    log = OUT / "gen" / (f"{m}.csv" if a.nshards == 1 else f"{m}.s{a.shard}.csv")
    done = {i for i, r in read_gen(m).items() if r["ok"] == "1" or r["error"] == "unsupported"}
    todo = [it for n, it in enumerate(items) if n % a.nshards == a.shard and it["item_id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    new = not log.exists()
    fh = open(log, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=["item_id", "ok", "gen_s", "out_dur", "rtf", "error"])
    if new:
        w.writeheader()
    model = None
    t0 = time.time()
    for k, it in enumerate(todo):
        rec = dict(item_id=it["item_id"], ok=0, gen_s="", out_dur="", rtf="", error="")
        if it["target_lang"] not in SUPPORT[m]:
            rec["error"] = "unsupported"
            w.writerow(rec)
            continue
        if model is None:
            model = ADAPTERS[m]()
            print(f"[gen {m}] loaded in {time.time() - t0:.0f}s", flush=True)
        dest = out / f"{it['item_id']}.wav"
        sp = spk[it["sid"]]
        try:
            torch.cuda.synchronize()
            t1 = time.time()
            y, sr = model(it["text"], it["target_lang"], sp["enroll"], asr[it["sid"]], int(it["seed"]), dest)
            torch.cuda.synchronize()
            dt = time.time() - t1
            if not np.isfinite(y).all() or len(y) < int(0.2 * sr):
                raise RuntimeError(f"empty or non-finite audio, n={len(y)}")
            sf.write(str(dest), y, sr)
            rec.update(ok=1, gen_s=f"{dt:.3f}", out_dur=f"{len(y) / sr:.3f}", rtf=f"{dt / (len(y) / sr):.4f}")
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            print(f"[gen {m}] FAIL {it['item_id']} {rec['error']}", flush=True)
        w.writerow(rec)
        fh.flush()
        if k % 25 == 0:
            print(f"[gen {m}] {k + 1}/{len(todo)} rtf={rec['rtf']} {time.time() - t0:.0f}s", flush=True)
    fh.close()
    print(f"[gen {m}] done {time.time() - t0:.0f}s", flush=True)


def score(a):
    m = a.model
    items, spk = {it["item_id"]: it for it in read_items()}, read_speakers()
    g = read_gen(m)
    ok = [iid for iid, r in g.items() if r["ok"] == "1"]
    sc = Scorers(utmos=True, lid=True)
    rows = []
    for T in ("hi", "ta", "en", "bho"):
        ids = [i for i in ok if items[i]["target_lang"] == T]
        if not ids:
            continue
        paths = [str(OUT / "audio" / m / f"{i}.wav") for i in ids]
        hyps = sc.transcribe(paths, T)
        for i, p, h in zip(ids, paths, hyps):
            it = items[i]
            s, e = sc.sims(spk[it["sid"]]["enroll"], p)
            rows.append(dict(item_id=i, cer=f"{cer(it['text'], h):.4f}", sim=f"{s:.4f}", ecapa=f"{e:.4f}",
                             lid=f"{sc.lid_p(p, T):.4f}", utmos=f"{sc.utmos(p):.4f}", hyp=h.strip()))
        print(f"[score {m}] {T} n={len(ids)}", flush=True)
    d = OUT / "scores"
    d.mkdir(exist_ok=True)
    with open(d / f"{m}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "cer", "sim", "ecapa", "lid", "utmos", "hyp"])
        w.writeheader()
        w.writerows(rows)
    print(f"[score {m}] rows={len(rows)}", flush=True)


def smokecheck(a):
    """Transcribe whatever each model has produced so far and print it next to the intended text."""
    items = {it["item_id"]: it for it in read_items()}
    sc = Scorers(utmos=False, lid=False)
    for m in MODELS_ALL:
        d = OUT / "audio" / m
        for p in sorted(d.glob("*.wav"))[:8] if d.exists() else []:
            it = items[p.stem]
            h = sc.transcribe([str(p)], it["target_lang"])[0]
            s, e = sc.sims(read_speakers()[it["sid"]]["enroll"], str(p))
            print(f"[smoke {m}] {it['item_id']} dur={len(load16(p)) / 16000:.1f}s cer={cer(it['text'], h):.2f} "
                  f"sim={s:.3f} | {it['text'][:60]} | {h.strip()[:60]}", flush=True)


def dhcheck(a):
    """Why does DhVaani babble here when cmp5 was fine? Same items, three references:
    asr     the benchmark condition: joined 10-12 s clip + Whisper transcript
    gt      the same joined clip + its ground-truth transcript
    single  one original held-out clip of the same speaker + its Whisper transcript"""
    import soundfile as sf
    patch_torchaudio_io()
    items, spk = read_items(), read_speakers()
    asr = json.loads((OUT / "enroll_asr.json").read_text(encoding="utf-8"))
    pick = [it for s in ("hi00", "ta00", "en00") for it in [x for x in items if x["sid"] == s and x["kind"] == "cross"][:2]]
    sc = Scorers(utmos=False, lid=False)
    held_asr = {}
    for s in ("hi00", "ta00", "en00"):
        held_asr[s] = sc.transcribe([spk[s]["heldout"][0]], spk[s]["lang"])[0].strip()
        print(f"[dhcheck] {s} joined clip {spk[s]['enroll_dur']}s\n  gt : {spk[s]['enroll_gt']}\n  asr: {asr[s]}\n"
              f"  held-out clip {len(load16(spk[s]['heldout'][0])) / 16000:.1f}s asr: {held_asr[s]}", flush=True)
    model = DhVaaniA()
    res = defaultdict(list)
    for it in pick:
        sp = spk[it["sid"]]
        for v, ref, rt in (("asr", sp["enroll"], asr[it["sid"]]), ("gt", sp["enroll"], sp["enroll_gt"]),
                           ("single", sp["heldout"][0], held_asr[it["sid"]])):
            dest = OUT / "dhcheck" / v / f"{it['item_id']}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            y, sr = model(it["text"], it["target_lang"], ref, rt, int(it["seed"]), dest)
            sf.write(str(dest), y, sr)
            h = sc.transcribe([str(dest)], it["target_lang"])[0]
            c, (s_, _) = cer(it["text"], h), sc.sims(sp["enroll"], str(dest))
            res[v].append(c)
            print(f"[dhcheck {v:6s}] {it['item_id']} dur={len(y) / sr:.1f}s cer={c:.2f} sim={s_:.3f} | {h.strip()[:70]}",
                  flush=True)
    print("[dhcheck] mean CER " + "  ".join(f"{v}={np.mean(c):.2f}" for v, c in res.items()), flush=True)


# ---------------------------------------------------------------- report
def official(items_by_lang, gen_val, ref_val, kind):
    """Ratio for one language. kind 'sim': mean(gen)/mean(ref). kind 'cer': (1-mean(gen))/(1-mean(ref)). Kept in [0,1]."""
    g, r = np.mean(gen_val), np.mean(ref_val)
    if kind == "sim":
        x = g / r if r > 0 else g
    else:
        x = (1 - g) / (1 - r) if (1 - r) > 0 else (1 - g)
    return float(min(1.0, max(0.0, x)))


def report(a):
    items = read_items()
    real = json.loads((OUT / "real_scores.json").read_text(encoding="utf-8"))
    sref, sreal = real["speaker_ref"], real["sentences"]
    lines, summary = [], {}
    P = lambda s="": lines.append(s)
    P("# Part 2 benchmark, official automatic measures")
    P(f"Items: {len(items)}. Official ratios use cross-language items only (enrollment language != target), as in the test.")
    P("Reference values are proxies (no public speaker recorded the target language): similarity = enrollment vs two")
    P("held-out clips of the same speaker; CER = whisper-large-v3 on the real recording of each target sentence.")
    P("A failed or unsupported item is scored as CER 1 and similarity 0 here. Officially, any missing output makes the")
    P("whole part score 0; the 'complete' column says whether the model produced every item.\n")
    for T in ("hi", "ta", "en", "bho"):
        ts = [t for t in sreal if t.startswith(T + "_")]
        P(f"real {T}: CER {np.mean([sreal[t]['cer'] for t in ts]):.3f}, UTMOSv2 {np.nanmean([sreal[t]['utmos'] for t in ts]):.2f}, "
          f"P({LID_CODE[T]}) {np.nanmean([sreal[t]['lid'] for t in ts]):.2f}")
    for L in LANGS:
        ss = [s for s in sref if s.startswith(L)]
        P(f"similarity reference, {L} speakers: wavlm {np.mean([sref[s]['sim'] for s in ss]):.3f} "
          f"(min {min(sref[s]['sim'] for s in ss):.3f}), ecapa {np.mean([sref[s]['ecapa'] for s in ss]):.3f}")
    P("")
    hdr = ("| model | complete | SIM ratio hi / ta / en | CER ratio hi / ta / en | SIM pts (of 2) [95% CI] | "
           "CER pts (of 1.5) [95% CI] | total (of 3.5) |")
    P(hdr)
    P("|" + "---|" * 7)
    diag = []
    for m in MODELS_ALL:
        sp_ = OUT / "scores" / f"{m}.csv"
        if not gen_logs(m) or not sp_.exists():
            P(f"| {m} | not run | | | | | |")
            continue
        g = read_gen(m)
        s = {r["item_id"]: r for r in csv.DictReader(open(sp_, encoding="utf-8"))}

        def val(it):
            r = s.get(it["item_id"])
            return (float(r["sim"]), float(r["cer"])) if r else (0.0, 1.0)
        cross = [it for it in items if it["kind"] == "cross"]
        complete = all(g.get(it["item_id"], {}).get("ok") == "1" for it in cross)
        per = {}
        for T in LANGS:
            its = sort_ids([it["item_id"] for it in cross if it["target_lang"] == T])
            byid = {it["item_id"]: it for it in cross}
            V = [val(byid[i]) for i in its]
            gs, gc = np.array([v[0] for v in V]), np.array([v[1] for v in V])
            rs = np.array([sref[byid[i]["sid"]]["sim"] for i in its])
            rc = np.array([sreal[byid[i]["tid"]]["cer"] for i in its])
            per[T] = dict(gs=gs, gc=gc, rs=rs, rc=rc, n=len(its), sim=official(None, gs, rs, "sim"),
                          cer=official(None, gc, rc, "cer"))
        bs, bc = [], []
        for r in range(1, BOOT_R + 1):
            xs, xc = [], []
            for T in LANGS:
                d = per[T]
                ix = boot_draws(BOOT_SEED, f"part2_speaker_similarity/{T}", r, d["n"])
                xs.append(official(None, d["gs"][ix], d["rs"][ix], "sim"))
                ix = boot_draws(BOOT_SEED, f"part2_intelligibility/{T}", r, d["n"])
                xc.append(official(None, d["gc"][ix], d["rc"][ix], "cer"))
            bs.append(2 * np.mean(xs))
            bc.append(1.5 * np.mean(xc))
        bs, bc = sorted(bs), sorted(bc)
        ps, pc = 2 * np.mean([per[T]["sim"] for T in LANGS]), 1.5 * np.mean([per[T]["cer"] for T in LANGS])
        P(f"| {m} | {'yes' if complete else 'no'} | " + " / ".join(f"{per[T]['sim']:.3f}" for T in LANGS) + " | "
          + " / ".join(f"{per[T]['cer']:.3f}" for T in LANGS)
          + f" | {ps:.3f} [{bs[24]:.3f}, {bs[974]:.3f}] | {pc:.3f} [{bc[24]:.3f}, {bc[974]:.3f}] | {ps + pc:.3f} |")
        summary[m] = dict(complete=complete, sim_pts=ps, sim_ci=[bs[24], bs[974]], cer_pts=pc, cer_ci=[bc[24], bc[974]],
                          per={T: dict(sim_ratio=per[T]["sim"], cer_ratio=per[T]["cer"], sim=float(per[T]["gs"].mean()),
                                       cer=float(per[T]["gc"].mean()), n=per[T]["n"]) for T in LANGS})
        diag.append((m, g, s))
    P("\n## Diagnostics (not official). Mean over produced items; failures listed separately.")
    P("cells are enrollment>target. CER is unclipped. dur = output / real recording of the same sentence.\n")
    P("| model | cell | n ok / n | CER | SIM wavlm | SIM ecapa | P(target lang) | UTMOSv2 | dur median | dur outside 0.6-1.6 | RTF |")
    P("|" + "---|" * 11)
    for m, g, s in diag:
        cells = defaultdict(list)
        for it in items:
            cells[(it["kind"], it["enroll_lang"], it["target_lang"])].append(it)
        for key in sorted(cells, key=lambda k: (["cross", "same", "bho"].index(k[0]), k[1], k[2])):
            its = cells[key]
            okk = [it for it in its if it["item_id"] in s]
            if not okk:
                P(f"| {m} | {key[1]}>{key[2]} | 0 / {len(its)} | | | | | | | | |")
                continue
            f = lambda c: np.nanmean([float(s[it["item_id"]][c]) for it in okk])
            dur = np.array([float(g[it["item_id"]]["out_dur"]) / sreal[it["tid"]]["dur"] for it in okk])
            P(f"| {m} | {key[1]}>{key[2]}{' (same)' if key[0] == 'same' else ''} | {len(okk)} / {len(its)} | {f('cer'):.3f} | "
              f"{f('sim'):.3f} | {f('ecapa'):.3f} | {f('lid'):.2f} | {f('utmos'):.2f} | {np.median(dur):.2f} | "
              f"{np.mean((dur < 0.6) | (dur > 1.6)):.0%} | {np.mean([float(g[it['item_id']]['rtf']) for it in okk]):.2f} |")
        fails = [r for r in g.values() if r["ok"] != "1"]
        if fails:
            why = defaultdict(int)
            for r in fails:
                why[r["error"][:80]] += 1
            P(f"\n{m}: {len(fails)} items not produced: " + "; ".join(f"{k} x{v}" for k, v in why.items()) + "\n")
        if NOTE.get(m):
            P(f"\n{m}: {NOTE[m]}\n")
    text = "\n".join(lines) + "\n"
    (OUT / "REPORT.md").write_text(text, encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["selftest", "prep", "enroll", "gen", "score", "report", "smokecheck", "dhcheck", "enroll_asr"])
    ap.add_argument("--model", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="gen: only the first N pending items (smoke test)")
    a = ap.parse_args()
    {"selftest": lambda a: selftest(), "prep": prep, "enroll": enroll, "gen": gen, "score": score,
     "report": report, "smokecheck": smokecheck, "dhcheck": dhcheck, "enroll_asr": enroll_asr}[a.stage](a)
