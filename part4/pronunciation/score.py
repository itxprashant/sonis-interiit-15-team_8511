#!/usr/bin/env python3
"""Part 4 pronunciation scorer (frozen system).

  python -m pronunciation.score --input_manifest inputs/manifest.csv --output_scores scores.csv \
      [--details details.csv] [--explanations explanations.csv] [--device cpu]

Input: the Part 4 manifest (clip_id, audio_path, language, text, reference_audio_path, target_word,
contrast). Only clip_id, audio_path, language and text are required; audio paths are resolved
against the manifest's folder, then its parent.
Output: clip_id, criterion (= pronunciation), score, predicted_word. One row per manifest row, in
manifest order.
  - score is always a number. If a clip cannot be scored (unreadable audio, no checkable sound,
    unsupported language), it gets the neutral score 0.5 (NEUTRAL_DEFAULT). Every such case is listed
    in the run info and in --details.
  - predicted_word is filled for every minimal-pair row (target_word and/or contrast given), with the
    word exactly as written in the manifest. It is "unclear" only when scoring that row failed because
    its audio is non-speech, silent or shorter than 0.1 s; otherwise never: the PS scores it by exact
    match, so on clear speech "unclear" is always wrong (../pronunciation_unclear_tau). When the two
    words cannot be told apart, the answer is the word the text itself contains.
Routing by language (see README.md):
  Hindi: option C engine: IndicConformer-600m (BPE pieces), GOP over the PS contrast sounds. Clip score
         (--aggregate ranker_rescaled, the default; pronunciation/ranker.py + ranker_model.json): the mean GOP,
         standardised with native-recording statistics, minus small penalties for the worst sound, for a
         transcript mismatch and for a high noise floor, rescaled so that adjusted logits >= -5 land in
         [0.56, 1) and lower ones in (0, 0.25). --aggregate worst1 = the 2026-11-28 score (sigmoid(GOP) of the
         single worst checked sound).
  Tamil: --tamil_method p6 (default): the P6 scorer (p6_tamil.py): mms_tam + cdac_ta + IndicConformer CTC, scaled
         GOP average, per-type shift, mean log q of the worst 3% (--aggregate does not apply).
         --tamil_method optionc: MMS-1b-all letters, scored like Hindi (--aggregate).
  predicted_word is decided by option C's rule in both languages (Tamil: mms_tam letter likelihood).
"""
import argparse
import datetime
import hashlib
import json
import platform
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .words import pair_texts

LANGS = {"hindi": "Hindi", "hi": "Hindi", "hin": "Hindi", "हिन्दी": "Hindi", "हिंदी": "Hindi",
         "tamil": "Tamil", "ta": "Tamil", "tam": "Tamil", "தமிழ்": "Tamil"}
OUT_COLS = ["clip_id", "criterion", "score", "predicted_word"]
DETAIL_COLS = ["clip_id", "language", "engine", "score", "status", "n_sounds", "word_method", "intended",
               "margin", "predicted_word", "route"]
EXPL_COLS = ["clip_id", "rank", "word", "intended", "closer_to", "contrast", "gop", "start_s", "end_s"]
NEUTRAL_DEFAULT = 0.5


def language_of(value):
    v = unicodedata.normalize("NFC", str(value)).strip()
    return LANGS.get(v.lower(), LANGS.get(v))


def resolve(path, manifest):
    p = Path(path)
    if p.is_absolute():
        return p
    for base in (manifest.parent, manifest.parent.parent):
        if (base / p).exists():
            return base / p
    return manifest.parent / p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Engines:
    """Load each model once, only if a row needs it."""

    def __init__(self, device, hindi_model, tamil_method="p6"):
        self.device, self.hindi_model, self.tamil_method, self._e = device, hindi_model, tamil_method, {}

    def route(self, language):
        """Which scorer a language goes to: Hindi option C (or its ablation), Tamil P6 or option C."""
        if language == "Tamil":
            return "tamil:" + self.tamil_method
        return "hindi:" + {"ic": "optionc", "phoneme": "phoneme", "letters": "letters"}[self.hindi_model]

    def prepare(self, paths_by_language, log=print):
        """Tamil P6 needs its three models one after the other over all clips: cache their posteriors first."""
        if self.tamil_method == "p6" and paths_by_language.get("Tamil"):
            eng, _ = self.get("Tamil")
            if hasattr(eng, "prepare"):
                eng.prepare(paths_by_language["Tamil"], log)

    def get(self, language):
        if language == "Tamil" and self.tamil_method == "p6":
            if ("Tamil", "p6") not in self._e:
                from .p6_tamil import TamilP6Engine
                self._e[("Tamil", "p6")] = TamilP6Engine(self.device)
            return self._e[("Tamil", "p6")], "Tamil_p6"
        key = (language, self.hindi_model if language == "Hindi" else "letters")
        if key not in self._e:
            from .models import IndicConformerEngine, LetterEngine, PhonemeEngine
            if key == ("Hindi", "phoneme"):
                self._e[key] = PhonemeEngine(self.device)
            elif key == ("Hindi", "ic"):
                self._e[key] = IndicConformerEngine("Hindi", self.device)
            else:
                self._e[key] = LetterEngine({"Hindi": "hin", "Tamil": "tam"}[language], self.device)
        return self._e[key], "%s_%s" % key


def score_row(engines, r, path, how, explain, ranker=None):
    """-> (score or None, predicted_word, detail dict, explanations)."""
    target, contrast = r.target_word, r.contrast
    is_pair = bool(target.strip() or contrast.strip())
    d = {"status": "ok", "n_sounds": 0, "word_method": "", "intended": "", "margin": "", "route": ""}
    lang = language_of(r.language)
    if lang is None:
        raise ValueError(f"unsupported language {r.language!r}")
    eng, name = engines.get(lang)
    d.update(language=lang, engine=name, route=engines.route(lang))
    from .models import IndicConformerEngine, LetterEngine
    if (how == "ranker_rescaled" and ranker is not None and engines.route(lang).endswith("optionc")
            and isinstance(eng, (IndicConformerEngine, LetterEngine))):
        score, n = ranker.score(eng, path, r.text)
        expl = []
        if explain:
            _, _, expl = eng.score(path, r.text, how="worst1", explain=True)
    else:
        eng_how = "worst1" if how == "ranker_rescaled" else how
        score, n, expl = eng.score(path, r.text, how=eng_how, explain=explain)
    d["n_sounds"] = n
    if score is None:
        d["status"] = "fallback: no checkable sound in the text"
    pred = ""
    if is_pair:
        if not (target.strip() and contrast.strip()):
            pred = target if target.strip() else contrast
            d["word_method"] = "one_word_given"
        else:
            tt, tc, intended, method = pair_texts(r.text, target, contrast)
            d.update(word_method=method, intended=intended)
            pred = target if intended == "target" else contrast
            if tt is not None:
                margin = eng.decide(eng.logp(path), tt, tc)
                if margin is None:
                    d["word_method"] = method + "+indistinguishable"
                else:
                    d["margin"] = round(margin, 4)
                    if margin != 0:
                        pred = target if margin > 0 else contrast
    return score, pred, d, expl


def score_manifest(manifest, device="cpu", hindi_model="ic", aggregate="ranker_rescaled", explain=False,
                   command=None, log=lambda m: print(m, flush=True), tamil_method="p6"):
    """Score every row of a Part 4 manifest. Returns a dict with
    rows (clip_id, criterion, score, predicted_word in manifest order), details, explanations and info."""
    manifest = Path(manifest)
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    missing = [c for c in ("clip_id", "audio_path", "language", "text") if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing the column(s) {missing}")
    for col in ("target_word", "contrast"):
        if col not in df.columns:
            df[col] = ""
    df = df.assign(order_=range(len(df)), lang_=df.language.map(language_of).fillna("~"))
    work = df.sort_values(["lang_", "audio_path", "order_"], kind="stable")

    engines = Engines(device, hindi_model, tamil_method)
    ranker = None
    if aggregate == "ranker_rescaled":
        from .ranker import PronunciationRanker
        ranker = PronunciationRanker()
    tamil_paths = [resolve(r.audio_path, manifest) for r in work.itertuples(index=False) if r.lang_ == "Tamil"]
    engines.prepare({"Tamil": tamil_paths}, log)
    res, expl_rows, t0 = {}, [], time.time()
    for n, r in enumerate(work.itertuples(index=False), 1):
        d = {"language": r.lang_ if r.lang_ != "~" else r.language, "engine": "",
             "route": engines.route(r.lang_) if r.lang_ != "~" else ""}
        try:
            s, pw, d2, ex = score_row(engines, r, resolve(r.audio_path, manifest), aggregate, explain, ranker=ranker)
            d.update(d2)
            expl_rows += [{"clip_id": r.clip_id, **e} for e in ex]
        except Exception as err:                      # never drop a row
            s = None
            has_pair = bool(r.target_word.strip() or r.contrast.strip())
            err_l = str(err).lower()
            if has_pair and any(k in err_l for k in ("non-speech", "silent", "shorter than")):
                pw = "unclear"
            else:
                pw = (r.target_word if r.target_word.strip() else r.contrast) if has_pair else ""
            d.update(status=f"fallback: {type(err).__name__}: {err}"[:300], n_sounds=0, word_method="error",
                     intended="target" if pw else "", margin="")
        res[r.order_] = (s, pw, d)
        if n % 25 == 0 or n == len(work):
            log(f"pronunciation: {n}/{len(work)} clips  {time.time() - t0:.0f}s")

    # neutral score for clips that could not be scored: 0.5 (NEUTRAL_DEFAULT)
    out, details, fallbacks = [], [], []
    for i, r in enumerate(df.itertuples(index=False)):
        s, pw, d = res[i]
        if s is None:
            s = NEUTRAL_DEFAULT
            if d["status"] == "ok":
                d["status"] = "fallback"
            fallbacks.append({"clip_id": r.clip_id, "reason": d["status"], "neutral_score": round(s, 6)})
        out.append({"clip_id": r.clip_id, "criterion": "pronunciation", "score": f"{s:.6f}", "predicted_word": pw})
        details.append({**{k: d.get(k, "") for k in DETAIL_COLS}, "clip_id": r.clip_id,
                        "score": f"{s:.6f}", "predicted_word": pw})

    import torch
    import transformers
    from .p6_tamil import CDAC_ID as P6_CDAC_ID, CDAC_REV as P6_CDAC_REV, IC_ID as P6_IC_ID, IC_REVS as P6_IC_REVS
    from .models import IC_ID, IC_REV, IC_TOK_COMMIT, MMS_ID, MMS_REV, XNPX_ID, XNPX_REV
    hindi = {"ic": f"{IC_ID}@{IC_REV} (tokenizer IndicVoices@{IC_TOK_COMMIT})", "phoneme": f"{XNPX_ID}@{XNPX_REV}",
             "letters": f"{MMS_ID}@{MMS_REV} (hin)"}[hindi_model]
    how = {"ranker_rescaled": "rescaled CTC/naturalness ranker with gop_min sensitivity (listenable >= 0.5)",
           "worst1": "sigmoid(GOP) of the single worst checked sound",
           "worst10": "mean of the lowest 10% of sigmoid(GOP), at least 3", "mean": "mean of sigmoid(GOP)"}[aggregate]
    tamil = {"p6": "P6 ensemble (p6_tamil.py): " + f"{MMS_ID}@{MMS_REV} (tam) + {P6_CDAC_ID}@{P6_CDAC_REV} + "
                   f"{P6_IC_ID} CTC head (revision of the local snapshot: {'/'.join(r[:8] for r in P6_IC_REVS)})",
             "optionc": f"{MMS_ID}@{MMS_REV} (tam)"}[tamil_method]
    from .gop_core import GUARDS
    info = {"system": "Part 4 pronunciation scorer",
            "models": {"Hindi": hindi, "Tamil": tamil},
            "routing": {"Hindi": "option C (" + hindi_model + ")", "Tamil": tamil_method,
                        "details_column": "route (hindi:optionc | tamil:p6 | tamil:optionc)",
                        "word_id": "Hindi IndicConformer, Tamil mms_tam letter CTC"},
            "input_guards": {**GUARDS, "applies_to": "Hindi IndicConformer, Tamil P6 (all three models), Tamil/option-C letters",
                             "on_failure": "row gets status 'fallback: ValueError: ...' in --details and the neutral score"},
            "settings": {"hindi_model": hindi_model, "tamil_method": tamil_method, "aggregate": aggregate, "device": device,
                         "score": how,
                         "unclear": "only for a minimal-pair row whose audio is non-speech, silent or under 0.1 s (else tau = 0)",
                         "neutral_score": "0.5 (NEUTRAL_DEFAULT) on errors/fallbacks"},
            "manifest": str(manifest), "manifest_sha256": sha256(manifest), "rows": len(out),
            "fallbacks": fallbacks, "neutral_by_language": {}, "command": command or "",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
            "platform": platform.platform(), "seconds": round(time.time() - t0, 1)}
    return {"rows": out, "details": details, "explanations": expl_rows, "info": info}


def main(argv=None):
    from .p6_tamil import ModelUnavailable
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", required=True)
    ap.add_argument("--output_scores", required=True)
    ap.add_argument("--details", default=None, help="optional CSV: engine, status, word method, margin per clip")
    ap.add_argument("--explanations", default=None, help="optional CSV: up to 3 doubtful sounds per clip")
    ap.add_argument("--device", default="cpu", help="cpu (frozen setting) or mps / cuda")
    ap.add_argument("--hindi-model", choices=["ic", "phoneme", "letters"], default="ic",
                    help="ablation switch; the frozen system uses ic (phoneme = the earlier system)")
    ap.add_argument("--aggregate", choices=["ranker_rescaled", "worst1", "worst10", "mean"], default="ranker_rescaled",
                    help="scoring mode: ranker_rescaled (default) or ablation worst1 / worst10 / mean")
    ap.add_argument("--tamil_method", choices=["p6", "optionc"], default="p6",
                    help="Tamil scorer: p6 (default; three Tamil CTC models, one gated) or optionc (MMS letters only, "
                         "the previous behaviour). Hindi is always option C. --aggregate only affects option C.")
    a = ap.parse_args(argv)
    command = " ".join([Path(sys.executable).name, "-m", "pronunciation.score"] + list(argv or sys.argv[1:]))
    try:
        r = score_manifest(a.input_manifest, a.device, a.hindi_model, a.aggregate, bool(a.explanations), command,
                           log=lambda m: print(m, flush=True), tamil_method=a.tamil_method)
    except (ValueError, ModelUnavailable) as err:
        sys.exit(str(err))
    Path(a.output_scores).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(r["rows"], columns=OUT_COLS).to_csv(a.output_scores, index=False)
    if a.details:
        pd.DataFrame(r["details"], columns=DETAIL_COLS).to_csv(a.details, index=False)
    if a.explanations:
        pd.DataFrame(r["explanations"], columns=EXPL_COLS).to_csv(a.explanations, index=False)
    Path(a.output_scores).with_suffix(".run_info.json").write_text(
        json.dumps(r["info"], indent=2, ensure_ascii=False))
    nf = len(r["info"]["fallbacks"])
    print(f"wrote {len(r['rows'])} rows -> {a.output_scores}" + (f"; {nf} neutral fallbacks" if nf else ""))


if __name__ == "__main__":
    main()
