"""Score the naturalness of every clip in a Part 4 manifest.

    python -m naturalness.score --input_manifest inputs/manifest.csv \
        --output_scores outputs/naturalness.csv [--model e52 | e31_raw | e10b_anc0 | e9final | unified | utmos | mms-300m]

Default is "e31_raw" (headline, decided by experiment E55: no E52 variant beat it under the pre-declared rule). "e52" is the
supplementary scorer (`--model e52`); if its auxiliary Audiobox features are unavailable it degrades to "e31_raw"
automatically and loudly on stderr ("[e52->e31_raw]" per clip, "DEGRADING THE WHOLE RUN" if E52 cannot load).

"e52" (2026-11-27, DECISIONS.md, exp_e52_principled.py) wraps "e31_raw" in a DEV-selected
clean-channel & crossfade-splice gated evaluator: clean field/noisy audio falls back to
e31_raw (`gc_v4`), spliced/low-PQ or (in Hindi where BVCC is DEV-competitive) mismatched clips
route to unamplified UTMOS+UTMOSv2 minus splice penalty, and modern Hindi/Tamil TTS blend
e31_raw with UTMOS/UTMOSv2 (hi) or detrended CPP std (ta). On held-out TEST: GEN 0.709 -> 0.721,
Arena hi 0.574 -> 0.628, real_mean 0.911 -> 0.918, Blizzard 2015 rho -0.283 -> +0.095
(hi -0.124 -> +0.240, ta -0.442 -> -0.049), Blizzard nat>TTS AUC 0.901 -> 0.964, noise_ok=true.
Pass `--aux_cache <npz>` for precomputed `aes_pc`/`aes_pq`/`utmos2`; otherwise Audiobox PQ/PC
uses `.venv_indicf5` if available and missing `utmosv2` falls back to normalized UTMOS.
Train/save with `python -m naturalness.exp_e52_principled select && test && save`.

"e31_raw" is the default from 2026-11-01 (DECISIONS.md, E31): the same model as "e10b_anc0" (+E28a)
but its real-speech anchors are raw everyday recordings (300 Vaani Hindi speakers, 218 SLR127 Tamil
clips) instead of speech-restored IndicVoices-R audio. Unseen-data GEN 0.677 -> 0.709 (unseen real vs
modern TTS: LAHAJA 0.78 -> 0.93, Kathbath Tamil 0.73 -> 0.82); modern-TTS arena ranking changed within
noise (Hindi 0.589 -> 0.574, Tamil 0.675 -> 0.642). Train with `python -m naturalness.exp_e31_raw_anchors deploy`.

"e10b_anc0" is the default from 2026-10-31 (DECISIONS.md, E10b/E12/E18): the E9 feature pipeline
(MMS-300m layers 2/3/4/6, nuisance projection, ridge with real>TTS constraints) trained on all 687
Hindi native clips, with separate Hindi/Tamil heads, MANGO's Hindi anchor dropped, a small Hindi
real-speech-distance term, and NO UTMOS blend. Chosen because it generalises to never-seen data:
unseen real speech vs modern TTS AUC 0.68-0.84 (E9: 0.29-0.64; UTMOS 0.03-0.21, it rates recording
quality), SpeechArena Tamil 0.71 (E9: 0.45). Train with `python -m naturalness.train_e10b_anc0`.

"e9final" (the previous default; see Experiment E9 in DECISIONS.md) replaces Experiment
E7's single-layer "unified" head (still available via --model unified, kept
for comparison) with: MMS-300m layers 2, 3, 4 and 6, each with its own
nuisance-attribute projection (noise, Tamil/Hindi phone-channel shift,
per-system mean offsets), concatenated and ridge-fit with Tamil/Hindi
human-over-TTS margin constraints, then blended with UTMOS gated on BOTH
signal SNR and spectral bandwidth (rolloff_95) so UTMOS's vote fades out on
noisy or narrow-band (phone-recorded) audio.

IMPORTANT CORRECTION (2026-10-29, see DECISIONS.md): Experiment E7's reported
clean-agreement numbers (Hindi 0.450, Tamil 0.607) turned out to be in-sample
-- its head was fit on the full MANGO pool and evaluated on those same rows,
despite the "leave-one-TTS-system-out" docstring. Re-measured honestly (true
per-fold LOSO), E7's real generalization is Hindi 0.329 / Tamil 0.387. E9's
head, measured the same honest way, is Hindi 0.355 / Tamil 0.500 (avg 0.427)
-- genuinely ahead of E7's honest number, not just E7's inflated one.

Writes clip_id, criterion, score with one naturalness row per clip, on a 1-5
scale. A clip that cannot be read or scored still gets a row: the neutral
score 3.0, and the reason is logged to stderr. A missing row would zero the
whole Part 4.

"utmos" is the declared Part 4 baseline (scoring/run_part4_baseline.py): UTMOS22 on the waveform as loaded,
clipped to [1, 5], with none of the system's own processing (no neutral score for short or silent clips, no
edge-silence trim, no discontinuity penalty); only audio that cannot be scored gets the neutral 3.0.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from naturalness.common import load_audio_16k
from naturalness.exp_e1_signal_stats import compute_signal_stats
from naturalness.exp_e8_extract_spec_bw import bandwidth_features
from naturalness.exp_e2_mms_channel_nap import project_nap
from naturalness.head import RidgeHead, to_five_point
from naturalness.models import ENCODERS, SslPooledFeatures, UtmosScorer

NEUTRAL = 3.0
SILENCE_RMS = 1e-4
MIN_DURATION_S = 0.25


class AuxiliaryUnavailable(ValueError):
    """E52 needs Audiobox (and optionally UTMOSv2) features that could not be obtained for this clip."""


UNIFIED_LAYER = 3  # hidden_states[3] of the full 25-layer SslPooledFeatures output


def _trim_edge_silence(wave: np.ndarray, sr: int = 16000, thresh: float = 1e-4, collar_s: float = 0.05) -> np.ndarray:
    """Trim leading and trailing silence while preserving at least 0.5 s of audio."""
    idx = np.flatnonzero(np.abs(wave) > thresh)
    if len(idx) == 0:
        return wave
    pad = int(collar_s * sr)
    lo = max(0, int(idx[0]) - pad)
    hi = min(len(wave), int(idx[-1]) + 1 + pad)
    trimmed = wave[lo:hi]
    return trimmed if len(trimmed) >= int(0.5 * sr) else wave


def _discontinuity_penalty(wave: np.ndarray, sr: int = 16000) -> float:
    """Penalize abnormal 5 ms energy jumps from jitter and frame drops."""
    hop = int(0.005 * sr)
    n = len(wave) // hop
    if n < 8:
        return 0.0
    frames = wave[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    jumps = np.abs(np.diff(np.log10(rms + 1e-7)))
    mean_jump = float(np.mean(jumps))
    p99_jump = float(np.percentile(jumps, 99))
    return min(2.0, 2.0 * max(0.0, mean_jump - 0.25) + 0.5 * max(0.0, p99_jump - 1.2))


E9_REAL_LAYERS = (2, 3, 4, 6)  # hidden_states indices used by the e9final head
E9_SNR_LO, E9_SNR_RANGE = 25.0, 15.0
E9_BW_LO, E9_BW_RANGE = 900.0, 500.0


def load_head(name: str, models_dir: Path) -> RidgeHead:
    stored = np.load(models_dir / f"naturalness_{name}.npz")
    return RidgeHead(int(stored["layer"]), float(stored["alpha"]), stored["mean"],
                     stored["scale"], stored["weights"], float(stored["bias"]))


def load_unified_scorer(models_dir: Path):
    """The Experiment E7 head: a frozen projection + ridge on MMS-300m layer 3."""
    stored = np.load(models_dir / "naturalness_e7_unified.npz")
    V, weights, mu, sd, bias = (stored["V_nap"], stored["weights"], stored["mu"],
                                stored["sd"], float(stored["bias"]))
    encoder = SslPooledFeatures("mms-300m")

    def score_fn(wave: np.ndarray) -> float:
        x = encoder(wave)[UNIFIED_LAYER].astype(np.float64)
        xp = x - (x @ V) @ V.T if V.shape[1] else x
        mos = (xp - mu) / sd @ weights + bias  # 0-100 MANGO scale
        return float(to_five_point(np.array([mos]))[0])

    return score_fn


def load_e9final_scorer(models_dir: Path):
    """The Experiment E9 head: multi-layer NAP ridge, blended with bandwidth/SNR-gated UTMOS."""
    stored = np.load(models_dir / "naturalness_e9_final.npz")
    meta = json.loads((models_dir / "naturalness_e9_final_meta.json").read_text(encoding="utf-8"))
    weights, mu, sd, bias = stored["weights"], stored["mu"], stored["sd"], float(stored["bias"])
    V = [stored[f"V_nap_layer{i}"] for i in range(len(E9_REAL_LAYERS))]
    z = meta["z_stats"]
    use_blend = meta["winner"] != "E9 head alone"
    encoder = SslPooledFeatures("mms-300m")
    utmos = UtmosScorer() if use_blend else None

    def head_score(wave: np.ndarray) -> float:
        full = encoder(wave).astype(np.float64)
        blocks = [np.sqrt(0.25) * project_nap(full[l][None, :], V[i])[0] for i, l in enumerate(E9_REAL_LAYERS)]
        x = np.concatenate(blocks)
        return float((x - mu) / sd @ weights + bias)  # 0-100 MANGO scale

    def score_fn(wave: np.ndarray, lang: str) -> float:
        head_mos = head_score(wave)
        if not use_blend:
            return float(to_five_point(np.array([head_mos]))[0])
        zs = z.get(lang, z["ta"])
        snr_db, _, _, _ = compute_signal_stats(wave)
        rolloff_95 = float(bandwidth_features(wave)[0])
        gate = np.clip(np.minimum((snr_db - E9_SNR_LO) / E9_SNR_RANGE, (rolloff_95 - E9_BW_LO) / E9_BW_RANGE), 0.0, 1.0)
        z_head = (head_mos - zs["head_mu"]) / zs["head_sd"]
        ut_mos = utmos.score(wave)
        z_ut = (ut_mos - zs["utmos_mu"]) / zs["utmos_sd"]
        blended = 0.5 * z_head + 0.5 * z_ut * gate
        # map the blended z-score back onto the head's own MOS scale, then to 1-5
        mos = blended * zs["head_sd"] + zs["head_mu"]
        return float(to_five_point(np.array([mos]))[0])

    return score_fn


def load_e10b_anc0_scorer(models_dir: Path, name: str = "e10b_anc0"):
    """E10b + anc0 family models (naturalness/train_e10b_anc0.py; e31_raw = raw-anchor variant)."""
    from naturalness.extract_early import EarlyMms
    from naturalness.train_e10b_anc0 import score_arrays

    save = dict(np.load(models_dir / f"naturalness_{name}.npz"))
    zs = json.loads((models_dir / f"naturalness_{name}_meta.json").read_text(encoding="utf-8"))["z"]
    encoder = EarlyMms()  # first 7 MMS-300m layers; returns hidden states 2/3/4/6 as (4, 2048)

    def score_fn(wave: np.ndarray, lang: str) -> float:
        mos = score_arrays(save, zs, encoder(wave)[None], lang)[0]  # 0-100 MANGO-like scale
        return float(to_five_point(np.array([mos]))[0])

    return score_fn


def _batch_aes_indicf5(paths: list[Path]) -> dict[str, tuple[float, float]]:
    """Compute Audiobox Aesthetics (pc, pq) via `.venv_indicf5` when not installed in `.venv`."""
    import subprocess

    py = Path(".venv_indicf5/Scripts/python.exe")
    if not py.exists():
        py = Path(".venv_indicf5/bin/python")
    if not py.exists():
        raise RuntimeError("audiobox_aesthetics is not installed in this Python env and .venv_indicf5 was not found")
    script = (
        "import json, sys, numpy as np, soundfile as sf; "
        "from audiobox_aesthetics.infer import initialize_predictor; "
        "import torch; "
        "p = initialize_predictor(); "
        "paths = json.loads(sys.stdin.read()); "
        "out = {}; "
        "\nfor fp in paths:\n"
        "  try:\n"
        "    w, sr = sf.read(fp, dtype='float32', always_2d=True)\n"
        "    x = torch.from_numpy(np.ascontiguousarray(w.mean(1), np.float32))[None]\n"
        "    a = p.forward([{'path': x, 'sample_rate': int(sr)}])[0]\n"
        "    out[fp] = [float(a['PC']), float(a['PQ'])]\n"
        "  except Exception:\n"
        "    pass\n"
        "print(json.dumps(out))"
    )
    proc = subprocess.run(
        [str(py), "-c", script],
        input=json.dumps([str(p) for p in paths]),
        text=True, capture_output=True, check=True,
    )
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}


def load_e52_scorer(models_dir: Path, aux_cache: Path | None, rows: list[dict], base: Path):
    """Experiment E52 scorer wrapping e31_raw + UTMOS + DSP + Audiobox PQ/PC (+ optional UTMOSv2)."""
    from naturalness.exp_e42_dsp import extract_dsp_vec
    from naturalness.exp_e52_principled import score_e52_features
    from naturalness.extract_early import EarlyMms
    from naturalness.train_e10b_anc0 import score_arrays

    e52_w = np.load(models_dir / "naturalness_e52.npz")
    e52_meta = json.loads((models_dir / "naturalness_e52_meta.json").read_text(encoding="utf-8"))
    e31_save = dict(np.load(models_dir / "naturalness_e31_raw.npz"))
    e31_zs = json.loads((models_dir / "naturalness_e31_raw_meta.json").read_text(encoding="utf-8"))["z"]

    aux = dict(np.load(aux_cache)) if aux_cache is not None and aux_cache.exists() else {}
    need_aes = []
    for r in rows:
        cid = r["clip_id"]
        if f"aes_pc/{cid}" not in aux or f"aes_pq/{cid}" not in aux:
            p = Path(r["audio_path"])
            if not p.is_absolute() and not p.exists():
                p = base / p
            if p.exists():
                need_aes.append((cid, p))

    aes_map: dict[str, tuple[float, float]] = {}
    if need_aes:
        try:
            import torch
            from audiobox_aesthetics.infer import initialize_predictor

            pred = initialize_predictor()
            for cid, p in need_aes:
                try:
                    w = load_audio_16k(p)
                    a = pred.forward([{"path": torch.from_numpy(np.ascontiguousarray(w, np.float32))[None], "sample_rate": 16000}])[0]
                    aes_map[cid] = (float(a["PC"]), float(a["PQ"]))
                except Exception:
                    pass
        except ImportError:
            try:
                raw_aes = _batch_aes_indicf5([p for _, p in need_aes])
            except Exception as error:  # no auxiliary environment: clips fall back to e31_raw one by one
                print(f"[e52] WARNING: Audiobox auxiliary environment unavailable ({error}); "
                      "clips without cached Audiobox features will be scored with e31_raw", file=sys.stderr, flush=True)
                raw_aes = {}
            for cid, p in need_aes:
                if str(p) in raw_aes:
                    aes_map[cid] = raw_aes[str(p)]

    u2_map: dict[str, float] = {}
    need_u2 = [
        (r["clip_id"], Path(r["audio_path"]) if Path(r["audio_path"]).is_absolute() or Path(r["audio_path"]).exists() else base / r["audio_path"])
        for r in rows
        if f"utmos2/{r['clip_id']}" not in aux
    ]
    need_u2 = [(cid, p) for cid, p in need_u2 if p.exists()]
    if need_u2:
        try:
            import tempfile
            import soundfile as sf
            import torch
            import utmosv2

            with tempfile.TemporaryDirectory() as td:
                names = {}
                for cid, p in need_u2:
                    try:
                        w = load_audio_16k(p)
                    except Exception as error:
                        print(f"[e52] skipping UTMOSv2 for {cid}: {error}", file=sys.stderr, flush=True)
                        continue
                    if len(w) < 16000:
                        w = np.pad(w, (0, 16000 - len(w)))
                    fn = f"{len(names):05d}.wav"
                    sf.write(str(Path(td) / fn), w, 16000, subtype="PCM_16")
                    names[fn] = cid
                fold_scores: dict[str, list[float]] = {}
                for fold in range(5) if names else ():
                    torch.manual_seed(0)
                    m = utmosv2.create_model(pretrained=True, fold=fold, device="cpu")
                    preds = m.predict(input_dir=td, num_repetitions=1, device="cpu", batch_size=16, num_workers=0, verbose=False)
                    for d in preds:
                        fold_scores.setdefault(names[Path(d["file_path"]).name], []).append(float(d["predicted_mos"]))
                for cid, vals in fold_scores.items():
                    if vals:
                        u2_map[cid] = float(np.mean(vals))
        except ImportError:
            pass

    encoder = EarlyMms()
    utmos = UtmosScorer()
    warned_u2 = False

    def score_fn(wave: np.ndarray, lang: str, clip_id: str) -> float:
        nonlocal warned_u2
        e31_val = float(score_arrays(e31_save, e31_zs, encoder(wave)[None], lang)[0])
        snr_db = float(compute_signal_stats(wave)[0])
        ut_val = float(utmos.score(wave))
        dsp_vec = extract_dsp_vec(wave).astype(np.float64)[None, :]
        if f"aes_pc/{clip_id}" in aux and f"aes_pq/{clip_id}" in aux:
            pc_val, pq_val = float(aux[f"aes_pc/{clip_id}"]), float(aux[f"aes_pq/{clip_id}"])
        elif clip_id in aes_map:
            pc_val, pq_val = aes_map[clip_id]
        else:
            raise AuxiliaryUnavailable(f"missing Audiobox pc/pq for {clip_id}")
        if f"utmos2/{clip_id}" in aux:
            u2_arr = np.array([float(aux[f"utmos2/{clip_id}"])], np.float64)
        elif clip_id in u2_map:
            u2_arr = np.array([u2_map[clip_id]], np.float64)
        else:
            u2_arr = None
            if not warned_u2:
                print("[e52] utmos2 not in --aux_cache and utmosv2 not installed; substituting z_ut for z_u2", file=sys.stderr, flush=True)
                warned_u2 = True
        sz = score_e52_features(
            e52_w, e52_meta, lang,
            np.array([e31_val]), np.array([snr_db]), np.array([pc_val]),
            np.array([pq_val]), np.array([ut_val]), u2_arr, dsp_vec,
        )[0]
        _, mu, sd = e52_meta["norm"][lang]["e31"]
        mos_100 = float(sz * sd + mu)
        return float(to_five_point(np.array([mos_100]))[0])

    return score_fn


LANG_TO_CODE = {"hindi": "hi", "tamil": "ta", "hi": "hi", "ta": "ta"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_manifest", type=Path, required=True)
    parser.add_argument("--output_scores", type=Path, required=True)
    parser.add_argument("--model", default="e31_raw", choices=[*ENCODERS, "utmos", "unified", "e9final", "e10b_anc0", "e31_raw", "e52"])
    parser.add_argument("--models_dir", type=Path, default=Path("models"))
    parser.add_argument("--aux_cache", type=Path, default=None)
    args = parser.parse_args()

    with args.input_manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    base = args.input_manifest.parent

    needs_lang = args.model in ("e9final", "e10b_anc0", "e31_raw", "e52")
    fallback_state = {"fn": None, "count": 0}

    def e31_fallback(wave: np.ndarray, lang: str) -> float:
        """Automatic, loud degradation of e52 to e31_raw (the head e52 is built on)."""
        if fallback_state["fn"] is None:
            fallback_state["fn"] = load_e10b_anc0_scorer(args.models_dir, "e31_raw")
        fallback_state["count"] += 1
        return fallback_state["fn"](wave, lang)

    if args.model == "utmos":
        scorer = UtmosScorer()
        score_fn = lambda wave: float(np.clip(scorer.score(wave), 1.0, 5.0))
    elif args.model == "unified":
        score_fn = load_unified_scorer(args.models_dir)
    elif args.model == "e9final":
        score_fn = load_e9final_scorer(args.models_dir)
    elif args.model in ("e10b_anc0", "e31_raw"):
        score_fn = load_e10b_anc0_scorer(args.models_dir, args.model)
    elif args.model == "e52":
        try:
            score_fn = load_e52_scorer(args.models_dir, args.aux_cache, rows, base)
        except Exception as error:
            print(f"[e52] WARNING: E52 could not be loaded ({type(error).__name__}: {error}); "
                  "DEGRADING THE WHOLE RUN to e31_raw", file=sys.stderr, flush=True)
            args.model = "e31_raw"
            score_fn = load_e10b_anc0_scorer(args.models_dir, "e31_raw")
    else:
        encoder, head = SslPooledFeatures(args.model), load_head(args.model, args.models_dir)
        score_fn = lambda wave: float(to_five_point(head.predict(encoder(wave)[None]))[0])

    out = []
    for n, row in enumerate(rows, 1):
        clip_id = row["clip_id"]
        print(f"[{n}/{len(rows)}] {clip_id}", file=sys.stderr, flush=True)
        path = Path(row["audio_path"])
        if not path.is_absolute() and not path.exists():
            path = base / path  # paths may be relative to the manifest
        try:
            wave = load_audio_16k(path)
            if args.model == "utmos":
                # The declared baseline: UTMOS22 on the waveform as loaded (16 kHz mono), clipped to [1, 5]. None of the
                # system's own processing (neutral score for short or silent clips, edge-silence trim, discontinuity
                # penalty) is applied; only audio that cannot be scored at all gets the neutral fallback.
                if len(wave) == 0 or not np.all(np.isfinite(wave)):
                    raise ValueError("empty or non-finite audio")
                score = score_fn(wave)
                if not np.isfinite(score):
                    raise ValueError("non-finite score")
            elif len(wave) < int(MIN_DURATION_S * 16000):
                print(f"[fallback] {clip_id}: audio shorter than {MIN_DURATION_S}s -> {NEUTRAL}", file=sys.stderr)
                score = NEUTRAL
            elif not np.all(np.isfinite(wave)) or float(np.sqrt(np.mean(wave ** 2))) < SILENCE_RMS:
                print(f"[fallback] {clip_id}: silent or empty audio -> {NEUTRAL}", file=sys.stderr)
                score = NEUTRAL
            else:
                wave = _trim_edge_silence(wave)
                if args.model == "e52":
                    lang = LANG_TO_CODE.get(row.get("language", "").strip().lower(), "ta")
                    try:
                        score = score_fn(wave, lang, clip_id)
                    except AuxiliaryUnavailable as error:
                        print(f"[e52->e31_raw] {clip_id}: {error}; scored with e31_raw instead", file=sys.stderr, flush=True)
                        score = e31_fallback(wave, lang)
                elif needs_lang:
                    lang = LANG_TO_CODE.get(row.get("language", "").strip().lower(), "ta")
                    score = score_fn(wave, lang)
                else:
                    score = score_fn(wave)
                if not np.isfinite(score):
                    raise ValueError("non-finite score")
                penalty = _discontinuity_penalty(wave)
                if penalty > 0.0:
                    print(f"[jitter-penalty] {clip_id}: -{penalty:.3f}", file=sys.stderr)
                    score = max(1.0, float(score) - penalty)
        except Exception as error:  # every clip must get a row
            print(f"[fallback] {clip_id}: {error} -> {NEUTRAL}", file=sys.stderr)
            score = NEUTRAL
        out.append({"clip_id": clip_id, "criterion": "naturalness", "score": f"{score:.4f}"})

    args.output_scores.parent.mkdir(parents=True, exist_ok=True)
    with args.output_scores.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clip_id", "criterion", "score"])
        writer.writeheader()
        writer.writerows(out)
    assert len(out) == len(rows), "every clip must have a naturalness row"
    if fallback_state["count"]:
        print(f"[e52->e31_raw] {fallback_state['count']} of {len(rows)} clips were scored with e31_raw "
              "(auxiliary Audiobox features unavailable)", file=sys.stderr, flush=True)
    print(f"{len(out)} rows -> {args.output_scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
