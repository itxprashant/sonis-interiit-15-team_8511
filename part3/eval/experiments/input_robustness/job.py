"""the cluster job: the fuzz and dev sets through the trained v5 tagger + transliteration + the frontends (text only).

    python -m eval.experiments.input_robustness.job text --sets fuzz,dev --systems regex,plan,rules --out OUT

Per set: ``fuzz build`` -> items.json; the v5 tagger (``tagger.experiments.two_level.train --load``) -> labels_tagger.json;
``eval.runner.bench xlit e2e``; ``run <system> e2e`` for each system; every trace's output collected into
``outputs_<system>.json`` (the format ``fuzz score`` reads). Model paths come from the campaign manifest
(``RESEARCH_MANIFEST``): ``models.v5_tagger`` (the arm's dir), ``models.muril``, ``models.xlit``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def sh(cmd, env, log):
    t0 = time.time()
    print(">>", " ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    print(f"   exit {r.returncode} in {time.time() - t0:.0f}s", flush=True)
    if r.returncode:
        with open(log, encoding="utf-8") as _fh:
            print(_fh.read()[-3000:], flush=True)
        raise SystemExit(f"failed: {' '.join(cmd)}")


def collect(d: Path, system: str):
    out = {}
    with open(d / f"trace_{system}@e2e.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            out[r["id"]] = r.get("output") or ""
    with open(d / f"meta_{system}@e2e.json", encoding="utf-8") as _fh:
        meta = json.load(_fh)
    with open(d / f"outputs_{system}.json", "w", encoding="utf-8") as _fh:
        json.dump({"outputs": out, "errors": meta.get("errors"), "system": system, "ms_per_reply": meta.get("ms_per_reply")},
                  _fh, ensure_ascii=False)


def seed_rulebook():
    """The reading rule book and the span renderer's book are built from Starlark files (needs ``starlark-pyo3``, which
    the cluster's eval env lacks) unless caches keyed by the rule sources' hash are in ``outputs/rulebook`` and
    ``outputs/renderer_book``: copy them from the study's assets (``data.caches`` in the manifest: one folder per cache)."""
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        d = json.load(_fh).get("data", {}).get("caches")
    if not d or not Path(d).is_dir():
        return
    from shared.paths import outputs_for
    for sub in ("rulebook", "renderer_book"):
        dst = outputs_for(sub)
        dst.mkdir(parents=True, exist_ok=True)
        for f in (Path(d) / sub).glob("*.json"):
            shutil.copy(f, dst / f.name)


def text(a):
    seed_rulebook()
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        m = json.load(_fh)["models"]
    py = sys.executable
    v7 = bool(getattr(a, "tagger", None))                           # a final_v7 ckpt .pt: the bench's own tag stage
    # SANITIZE=0: the items carry their arm (raw / san / ...) already; the bench (default on since 29 Nov) must not redo it
    env = dict(os.environ, ENCODER=m["muril"], MLM=m["muril"], XLIT_DIR=m["xlit"], TAGGER_DIR=a.tagger if v7 else m["v5_tagger"],
               RIME_ATTRS="1" if v7 else "0", SANITIZE="0")
    for s in a.sets.split(","):
        d = Path(a.out) / s
        d.mkdir(parents=True, exist_ok=True)
        log = d / "log.txt"
        if not (d / "items.json").exists():
            sh([py, "-m", "eval.experiments.input_robustness.fuzz", "build", "--set", s, "--out", str(d)], env, log)
        if not (d / "labels_tagger.json").exists() and v7:
            sh([py, "-u", "-m", "eval.runner.bench", "tag"], dict(env, OUT_DIR=str(d)), log)
        elif not (d / "labels_tagger.json").exists():
            sh([py, "-u", "-m", "tagger.experiments.two_level.train", "--arm", "e2_v5_plus_v1", "--load", m["v5_tagger"],
                "--items", str(d / "items.json"), "--out", str(d / "tagger"), "--encoder", m["muril"]], env, log)
            shutil.copy(d / "tagger" / "labels_tagger.json", d / "labels_tagger.json")
        e = dict(env, OUT_DIR=str(d))
        if not (d / "xlit_e2e.json").exists():
            sh([py, "-u", "-m", "eval.runner.bench", "xlit", "e2e"], e, log)
        for system in a.systems.split(","):
            if not (d / f"outputs_{system}.json").exists():
                sh([py, "-u", "-m", "eval.runner.bench", "run", system, "e2e"], e, log)
                collect(d, system)
    print("done", flush=True)


def baseline(a):
    """B1: Sarvam-M with the Appendix C prompt on the ``holdout`` replies, clean and under every perturbation, unsanitized
    (Appendix C feeds the reply unchanged). Greedy, thinking off, max 1024 new tokens (as ``eval/runner`` Baseline), in the
    teammate vLLM env. ``outputs_baseline.json``: the decoded completion after ``</think>`` (byte for byte, no
    ``clean_reply``); ``outputs_baseline_clean.json``: with ``clean_reply`` (the old runner's generous version)."""
    from eval.runner.frontends import (
        appendix_c_prompt,
        clean_reply,
        detokenize,
        extract_completion,
    )

    from . import stress as st
    with open(os.environ["RESEARCH_MANIFEST"]) as _fh:
        m = json.load(_fh)["models"]
    d = Path(a.out) / "baseline"
    d.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    if not (d / "items.json").exists():
        sh([py, "-m", "eval.experiments.input_robustness.fuzz", "build", "--set", "holdout", "--out", str(d)], dict(os.environ), d / "log.txt")
    with open(d / "items.json", encoding="utf-8") as _fh:
        its = [i for i in json.load(_fh)["items"] if i["arm"] == "raw"]
    inp, raw = d / "prompts.jsonl", d / "answers.jsonl"
    inp.write_text("".join(json.dumps({"prompt": appendix_c_prompt(i["text"])}, ensure_ascii=False) + "\n" for i in its), encoding="utf-8")
    env = dict(os.environ, PATH=str(Path(m["env_vllm"]).parent) + ":" + os.environ.get("PATH", ""))
    env["CUDA_VISIBLE_DEVICES"] = st.gpu_indices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    short = Path("/tmp") / f"irb_{os.environ.get('JOB_ID', 'x').split('.')[0]}"
    short.mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=str(short), VLLM_RPC_BASE_PATH=str(short))
    tok = st.sarvam_tok(Path(m["sarvam"]), d)
    if not raw.exists():
        r = subprocess.run([m["env_vllm"], "-u", "-m", "eval.experiments.input_robustness.vllm_gen", "--model", m["sarvam"], "--tok",
                            str(tok), "--inp", str(inp), "--out", str(raw), "--max-tokens", "1024", "--max-len", "4096"], env=env, check=False)
        if r.returncode:
            raise SystemExit(f"vllm failed ({r.returncode})")
    answers = [json.loads(l)["text"] for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    plain = {i["id"]: extract_completion(detokenize(t)) for i, t in zip(its, answers)}
    with open(d / "outputs_baseline.json", "w", encoding="utf-8") as _fh:
        json.dump({"outputs": plain, "system": "baseline"}, _fh, ensure_ascii=False)
    with open(d / "outputs_baseline_clean.json", "w", encoding="utf-8") as _fh:
        json.dump({"outputs": {k: clean_reply(v)[0] for k, v in plain.items()}, "system": "baseline_clean"},
                  _fh, ensure_ascii=False)
    print("done", len(plain), flush=True)


def stress(a):
    """writer models reformat the holdout replies (``stress gen``), then the kept rows through the text path"""
    from . import stress as st
    if a.gen_from:                                                  # reuse another run's generations (re-sanitize only)
        shutil.copytree(Path(a.gen_from) / "gen", Path(a.out) / "gen", dirs_exist_ok=True)
    st.gen(argparse.Namespace(out=a.out, writers=a.writers))
    text(argparse.Namespace(sets="stress", systems=a.systems, out=a.out, tagger=None))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stress")
    s.add_argument("--writers", default="qwen4b,gemma4_e4b,sarvam")
    s.add_argument("--systems", default="regex,rules")
    s.add_argument("--gen-from", help="a finished stress run's out dir: copy its gen/ instead of generating")
    s.add_argument("--out", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--out", required=True)
    t = sub.add_parser("text")
    t.add_argument("--sets", default="fuzz,dev")
    t.add_argument("--systems", default="regex,plan,rules")
    t.add_argument("--tagger", help="a final_v7 ckpt_<step>.pt: tag with the bench's own stage (the 29 Nov system) instead of v5")
    t.add_argument("--out", required=True)
    a = p.parse_args()
    {"text": text, "stress": stress, "baseline": baseline}[a.cmd](a)


if __name__ == "__main__":
    main()
