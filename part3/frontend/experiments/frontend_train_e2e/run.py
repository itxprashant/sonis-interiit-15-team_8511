"""Train the frontend's learned parts and test the whole pipeline end to end.

    python -m frontend.experiments.frontend_train_e2e.run tagger          # MuRIL tagger (train_heads.py, env-sized)
    python -m frontend.experiments.frontend_train_e2e.run xlit            # transliteration model
    python -m frontend.experiments.frontend_train_e2e.run eval            # tagger + xlit + renderer on the 500 handwritten replies
    python -m frontend.experiments.frontend_train_e2e.run all

Sizes come from env (defaults are CPU-friendly): TAGGER_VARIANT=V3 N_TRAIN=4000 EPOCHS=2 XLIT_MINUTES=10 XLIT_DEVICE=cpu.
Everything lands in outputs/frontend_train_e2e/.  Templates (1,960) are expanded into N_TRAIN synthetic replies by
``build_set`` (seed 1234), exactly as in tagger_heads_ablation.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time

from shared.paths import HANDWRITTEN_EVAL, ROOT, SYNTHETIC, outputs_for

OUT = outputs_for("frontend_train_e2e")
VARIANT = os.environ.get("TAGGER_VARIANT", "V3")
TAGGER_DIR = OUT / "tagger"
XLIT_PATH = OUT / "xlit_model.pt"
HEADS = ROOT / "experiments" / "tagger_heads_ablation" / "train_heads.py"


def _jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# --------------------------------------------------------------------------------------------------- stage: tagger
def stage_tagger():
    env = dict(os.environ, VARIANTS=VARIANT, SEEDS_V1="1", SAVE_MODELS="1", OUT=str(TAGGER_DIR),
               N_TRAIN=os.environ.get("N_TRAIN", "4000"), N_DEV=os.environ.get("N_DEV", "400"),
               N_TEST=os.environ.get("N_TEST", "600"), EPOCHS=os.environ.get("EPOCHS", "2"))
    TAGGER_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HEADS)], env=env, check=True)


# --------------------------------------------------------------------------------------------------- stage: xlit
def stage_xlit():
    import torch

    from frontend.common.reading import namespace
    lib = namespace(xlit=True)
    device = os.environ.get("XLIT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    minutes = float(os.environ.get("XLIT_MINUTES", "10"))
    with contextlib.redirect_stdout(io.StringIO()):
        pools = lib["make_tpl_pools"](_jsonl(SYNTHETIC / "templates_all.jsonl"))
        train = lib["build_set"](pools, int(os.environ.get("XLIT_N_CASES", "4000")), "train", 1234, 0.6)
        dev = lib["build_set"](pools, 400, "dev", 1235, 0.6)
    aks_hi = lib["load_aksharantar"]("hin", None, max_train=int(os.environ.get("AKS_MAX", "150000")))
    aks_ta = lib["load_aksharantar"]("tam", None, max_train=int(os.environ.get("AKS_MAX", "150000")))
    pairs = lib["xlit_training_pairs"](train, aks_hi, aks_ta)
    dev_sets = lib["xlit_dev_sets"](dev, aks_hi, aks_ta, n=1000)
    xl, res = lib["train_xlit"](pairs, dev_sets, minutes=minutes, device=device, bs=256, log_every=200)
    OUT.mkdir(parents=True, exist_ok=True)
    xl.save(str(XLIT_PATH))
    with open(OUT / "xlit_dev.json", "w") as _fh1:
        json.dump({"dev_word_accuracy": res, "minutes": minutes, "device": device, "n_pairs": len(pairs)},
                  _fh1, indent=1)


# --------------------------------------------------------------------------------------------------- stage: eval
def _load_tagger():
    """Import train_heads (script-style module) without training and load the saved weights."""
    import importlib.util

    import torch
    os.environ.update(N_TRAIN="20", N_DEV="20", N_TEST="20", OUT=str(TAGGER_DIR), VARIANTS=VARIANT)
    spec = importlib.util.spec_from_file_location("train_heads", HEADS)
    th = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(th)
    d = max((TAGGER_DIR / "models").glob(f"{VARIANT}_s*"))
    tok, model = th.build(VARIANT, 0)
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    model.eval()
    return th, tok, model


def _tagger_fn(th, tok, model):
    def tag(raw, tokens, pair):
        case = {"id": "x", "raw": raw, "tokens": list(tokens), "pair": pair, "labels": ["HI" if pair == "hi-en" else "EN"] * len(tokens)}
        return th.predict(model, tok, [case], bs=1)[0][0]
    return tag


def stage_eval():
    from frontend_pipeline.eval.text_e2e.run import (
        evaluate,
        lookup_frontend_factory,
        oracle_frontend,
    )

    from frontend.common.reading import namespace
    from frontend.common.reading.pipeline import Frontend
    lib = namespace(xlit=True)
    with contextlib.redirect_stdout(io.StringIO()):
        cases = lib["build_eval"](_jsonl(HANDWRITTEN_EVAL / "eval_all.jsonl"))
    limit = int(os.environ.get("EVAL_N", "0")) or len(cases)
    cases = cases[:limit]
    th, tok, model = _load_tagger()
    tag = _tagger_fn(th, tok, model)
    results = {"n": len(cases)}
    results["oracle"] = evaluate(oracle_frontend, cases)
    results["lookup+gold_words"] = evaluate(lookup_frontend_factory(3000), cases)

    def gold_words(case):                       # learned tagger, gold native spellings: isolates the tagger
        return Frontend(tag, translit=lambda i, w, c=case: c["srcs"][i] if i < len(c["srcs"]) and c["srcs"][i] else w)
    results["muril+gold_words"] = evaluate(gold_words, cases)
    results["muril+identity_translit"] = evaluate(lambda c: Frontend(tag), cases)   # no transliteration at all

    if XLIT_PATH.exists():
        xl = lib["Xlit"].load(str(XLIT_PATH), "cpu")

        def full(case):
            words = [re.sub(r"[,.?!;:।\"']", "", t) if t.isalpha() or not any(ch.isdigit() for ch in t) else "#" for t in case["tokens"]]

            def translit(i, w):
                if not (w.isalpha() and w.isascii()):
                    return w                       # digits, symbols, already-native words are the renderer's job
                left, core, right = lib["xl_context"](words, i)
                return xl.run([("hi", left, core.lower(), right)])[0]
            return Frontend(tag, translit=translit)
        results["muril+xlit"] = evaluate(full, cases)
    else:
        results["muril+xlit"] = "skipped: no xlit_model.pt (run the xlit stage)"
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"e2e_{VARIANT}.json", "w") as _fh:
        json.dump(results, _fh, indent=1)
    print(json.dumps(results, indent=1))


STAGES = {"tagger": stage_tagger, "xlit": stage_xlit, "eval": stage_eval}


def main(argv=None) -> int:
    which = (argv or sys.argv[1:] or ["all"])[0]
    t0 = time.time()
    for name in (STAGES if which == "all" else [which]):
        print(f"=== {name} ===", flush=True)
        STAGES[name]()
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
