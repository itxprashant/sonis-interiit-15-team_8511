"""Local run: indic-transcribe-core (lang=bho) on ARTPARK-IISc/Vaani (config Bhojpuri), streamed.  [GPU version]
  1. scores the ALREADY transcribed results (asr_results.csv) right away
    2. streams ARTPARK-IISc/Vaani / Bhojpuri, ALL splits, transcribed clips by default
    3. transcribed clips get WER/CER; set TRANSCRIBED_ONLY=0 to also transcribe untranscribed clips
  4. resumable (progress.json) - just rerun the same command

Setup (once, PowerShell):
  # IMPORTANT (Windows): a plain `pip install torch` installs a CPU-ONLY build. Install a CUDA build instead,
  # using the exact command from https://pytorch.org/get-started/locally/ , e.g.:
  #   python -m pip uninstall -y torch torchaudio
  #   python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
  python -m pip install transformers sentencepiece soundfile datasets jiwer huggingface_hub pandas tqdm
  accept terms on https://huggingface.co/datasets/ARTPARK-IISc/Vaani and https://huggingface.co/bodhan-ai/indic-transcribe-core
  $env:HF_TOKEN="your_token"          (or: hf auth login)
  $env:ASR_OUT="D:\\somewhere\\out"     (optional; default C:\\bhojpuri_vaani_asr_eval  <- keep your old folder)
  $env:SCORE_ONLY="1"                 (optional: only score existing results, skip transcription)
    $env:TRANSCRIBED_ONLY="1"           (default; set 0 to include untranscribed clips)
  $env:REQUIRE_GPU="1"                (optional: abort instead of silently falling back to CPU)
Run:
  python run_asr_vaani_stream.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
print("script started", flush=True)

import os, io, re, json, gc, inspect, tempfile, unicodedata
import numpy as np, pandas as pd, soundfile as sf, torch, torchaudio, jiwer
from tqdm.auto import tqdm
from datasets import load_dataset, Audio, get_dataset_split_names, get_dataset_config_names
from huggingface_hub import snapshot_download, login

DATASET = "ARTPARK-IISc/Vaani"
CONFIG  = "Chhattisgarhi"
LANG    = "hne"
SR      = 16000
FLUSH_EVERY = 50
SCORE_ONLY = os.environ.get("SCORE_ONLY") == "1"
TRANSCRIBED_ONLY = os.environ.get("TRANSCRIBED_ONLY", "1") == "1"
REQUIRE_GPU = os.environ.get("REQUIRE_GPU") == "1"

OUT_DIR = os.environ.get("ASR_OUT", r"C:\chhattisgarhi_vaani_asr_eval")
os.makedirs(OUT_DIR, exist_ok=True)
RES_OLD = os.path.join(OUT_DIR, "asr_results.csv")         # your already-transcribed results (from transcription-part run)
RES_NEW = os.path.join(OUT_DIR, "asr_results_vaani.csv")   # new results from the Vaani stream
PROG    = os.path.join(OUT_DIR, "progress_vaani.json")     # separate progress file (different dataset)
SCORED  = os.path.join(OUT_DIR, "asr_results_scored.csv")
TMP = tempfile.mkdtemp()

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])

# ================================================================ scoring
def norm(s):
    """NFC, drop <noise>-style tags, drop punctuation/symbols only (keeps Devanagari matras/virama)."""
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"<[^>]*>", " ", s)
    s = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in s)
    return re.sub(r"\s+", " ", s).strip()

def errs(ref, hyp):
    rw, rc = len(ref.split()), len(ref)
    if not hyp:
        return rw, rw, rc, rc
    pw = jiwer.process_words(ref, hyp)
    pc = jiwer.process_characters(ref, hyp)
    return (pw.substitutions + pw.deletions + pw.insertions, rw,
            pc.substitutions + pc.deletions + pc.insertions, rc)

def score_all():
    files = [f for f in (RES_OLD, RES_NEW) if os.path.exists(f)]
    if not files:
        print("no results files to score yet"); return
    tot, first = {}, True
    if os.path.exists(SCORED):
        os.remove(SCORED)
    n_noref = 0
    for f in files:
        src = "transcription-part" if f == RES_OLD else "vaani"
        for ch in pd.read_csv(f, keep_default_na=False, chunksize=5000,
                              dtype={"split": str, "reference": str, "hypothesis": str}):
            rows = []
            for r in ch.itertuples():
                ref, hyp = norm(r.reference), norm(r.hypothesis)
                if not ref:
                    n_noref += 1
                    continue
                we, wr, ce, cr = errs(ref, hyp)
                for key in (f"{src}/{r.split}", f"{src}/ALL", "ALL"):
                    t = tot.setdefault(key, [0, 0, 0, 0, 0])
                    t[0] += we; t[1] += wr; t[2] += ce; t[3] += cr; t[4] += 1
                rows.append({"source": src, "split": r.split, "idx": r.idx,
                             "reference": r.reference, "hypothesis": r.hypothesis,
                             "wer": we / wr, "cer": ce / cr})
            if rows:
                pd.DataFrame(rows).to_csv(SCORED, mode="a", header=first, index=False,
                                          encoding="utf-8", lineterminator="\n")
                first = False
    print("\n=== Corpus-level error rates (errors summed over all clips / total reference length) ===")
    for key, (we, wr, ce, cr, n) in sorted(tot.items()):
        print(f"{key:28s} clips {n:7d}   WER {we / wr:.4f}   CER {ce / cr:.4f}")
    print(f"\nclips transcribed but without a reference (not scored): {n_noref}")
    print(f"Per-clip results: {SCORED}")

# ---- step 1: score what is already transcribed
print("Scoring already-transcribed data ...")
score_all()
if SCORE_ONLY:
    sys.exit(0)

# ================================================================ GPU setup
print(f"torch {torch.__version__} | built with CUDA: {torch.version.cuda} | cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    DEVICE = "cuda"
    _p = torch.cuda.get_device_properties(0)
    print(f"GPU 0: {_p.name} | {_p.total_memory / 2**30:.1f} GiB")
else:
    DEVICE = "cpu"
    _msg = ("CUDA is NOT available to PyTorch. Most common cause on Windows: a CPU-only torch build "
            "(torch.version.cuda is None). Reinstall torch with a CUDA build from "
            "https://pytorch.org/get-started/locally/ and make sure your NVIDIA driver is up to date.")
    if REQUIRE_GPU:
        sys.exit("REQUIRE_GPU=1 -> aborting. " + _msg)
    print("WARNING: running on CPU (will be slow). " + _msg)

def _torch_modules(obj):
    """Return the torch.nn.Module(s) held by the ASR wrapper (or the object itself if it is one)."""
    if isinstance(obj, torch.nn.Module):
        return [obj]
    return [v for v in getattr(obj, "__dict__", {}).values() if isinstance(v, torch.nn.Module)]

def _model_device(obj):
    for m in _torch_modules(obj):
        try:
            return next(m.parameters()).device
        except StopIteration:
            continue
    return None

# ================================================================ model
model_dir = snapshot_download("bodhan-ai/indic-transcribe-flex")
sys.path.insert(0, model_dir)
from indic_transcribe import IndicTranscribe

# pass a device argument to from_pretrained only if it actually accepts one
_sig = inspect.signature(IndicTranscribe.from_pretrained).parameters
_kw = next(({k: DEVICE} for k in ("device", "device_map") if k in _sig), {})
asr = IndicTranscribe.from_pretrained(model_dir, **_kw)

# make sure the weights really are on the GPU (no-op if the wrapper already did it)
_dev = _model_device(asr)
if DEVICE == "cuda" and (_dev is None or _dev.type != "cuda"):
    if hasattr(asr, "to"):
        _r = asr.to(DEVICE)
        asr = _r if _r is not None else asr
    for _m in _torch_modules(asr):
        _m.to(DEVICE)
    try:                                   # some wrappers keep their own device attribute
        if hasattr(asr, "device"):
            asr.device = torch.device(DEVICE)
    except Exception:
        pass
for _m in _torch_modules(asr):
    _m.eval()
print("model device:", _model_device(asr) or "unknown (wrapper does not expose torch modules)")
_gpu_checked = False

def tx_audio(a):
    global _gpu_checked
    src = io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"]
    data, sr = sf.read(src, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        data = torchaudio.functional.resample(torch.from_numpy(data), sr, SR).numpy()
    wav = os.path.join(TMP, "clip.wav")
    sf.write(wav, data, SR)
    with torch.inference_mode():
        out = asr(wav, lang=LANG)
    if DEVICE == "cuda" and not _gpu_checked:       # one-time proof that the GPU is actually being used
        _gpu_checked = True
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"[gpu check] peak GPU memory after first clip: {peak:.2f} GiB"
              + ("" if peak > 0.5 else "  <-- ~0: the model is probably NOT running on the GPU"))
    return (out[0] if isinstance(out, (list, tuple)) else out).strip()

# ================================================================ dataset (streamed)
configs = get_dataset_config_names(DATASET)
if CONFIG not in configs:
    match = [c for c in configs if c.lower() == CONFIG.lower()]
    assert match, f"Config {CONFIG!r} not found. Available: {configs[:30]}..."
    CONFIG = match[0]
splits = get_dataset_split_names(DATASET, CONFIG)
print("config:", CONFIG, "| splits:", splits)

TEXT_CANDIDATES = ("transcript", "transcription", "text", "sentence", "verbatim", "normalized", "labels")

def find_cols(ds):
    feats = ds.features
    if feats:
        audio_col = next((k for k, v in feats.items() if isinstance(v, Audio)), "audio")
        cols = list(feats.keys())
    else:
        ex = next(iter(ds)); cols = list(ex.keys()); audio_col = "audio"
    text_col = next((c for c in TEXT_CANDIDATES if c in cols), None)   # may be None -> transcribe only
    return audio_col, text_col, cols

prog = json.load(open(PROG)) if os.path.exists(PROG) else {}
buf = []

def flush(split, consumed):
    if buf:
        pd.DataFrame(buf).to_csv(RES_NEW, mode="a", header=not os.path.exists(RES_NEW),
                                 index=False, encoding="utf-8", lineterminator="\n")
        buf.clear()
    prog[split] = consumed
    json.dump(prog, open(PROG, "w"))

for split in splits:
    ds = load_dataset(DATASET, CONFIG, split=split, streaming=True)
    audio_col, text_col, cols = find_cols(ds)
    print(f"[{split}] columns = {cols}")
    print(f"[{split}] audio col = {audio_col!r}, transcript col = {text_col!r}"
          + ("  (transcribed only)" if TRANSCRIBED_ONLY else "  (including untranscribed)"))
    if TRANSCRIBED_ONLY and text_col is None:
        raise RuntimeError("TRANSCRIBED_ONLY=1 requires a transcript column")
    ds = ds.cast_column(audio_col, Audio(decode=False))
    consumed = prog.get(split, 0)
    if consumed:
        print(f"[{split}] resuming after {consumed} rows")
        ds = ds.skip(consumed)
    try:
        for ex in tqdm(ds, desc=split):
            consumed += 1
            ref = ex.get(text_col) if text_col else ""
            ref = "" if ref is None else str(ref)
            if TRANSCRIBED_ONLY and not ref.strip():
                continue
            try:                                              # ALL clips are transcribed
                buf.append({"split": split, "idx": consumed - 1, "reference": ref,
                            "hypothesis": tx_audio(ex[audio_col])})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("skip (GPU out of memory)", split, consumed - 1)
            except Exception as e:
                print("skip", split, consumed - 1, type(e).__name__, str(e)[:80])
            if consumed % FLUSH_EVERY == 0:
                flush(split, consumed)
                gc.collect()
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
    finally:
        flush(split, consumed)
print("transcription finished")

# ---- step 3: final scoring over old + new results
score_all()
