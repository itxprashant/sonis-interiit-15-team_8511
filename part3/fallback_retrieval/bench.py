"""The benchmark with the retrieval reader in place of the shipped fallback reader (no file of the bench is changed).

    python -m fallback_retrieval.bench run spans e2e        # same arguments as python -m eval.runner.bench

``frontend.fallback.reader.build_reader`` is swapped for ``fallback_retrieval.proposer.build_reader`` before the bench runs
(the bench and ``build_frontend`` import it at call time), then ``eval.runner.bench`` runs as ``__main__``. At exit, what each
span was shown goes to ``$OUT_DIR/retrieval_shown.jsonl``.
"""
from __future__ import annotations

import atexit
import os
import runpy
import sys
from pathlib import Path

READERS = []


def main():
    import frontend.fallback.reader as shipped
    from fallback_retrieval import proposer

    def build_reader(model_dir=None, *, fake=False, device=None, warm=True):
        r = proposer.build_reader(model_dir, fake=fake, device=device, warm=warm)
        READERS.append(r)
        return r

    shipped.build_reader = build_reader

    def dump():
        out = Path(os.environ.get("OUT_DIR", "outputs/holy/run"))
        for r in READERS:
            if hasattr(r.proposer, "dump"):
                n = r.proposer.dump(out / "retrieval_shown.jsonl")
                print(f"retrieval: {n} spans shown bank rows -> {out / 'retrieval_shown.jsonl'}", flush=True)

    atexit.register(dump)
    sys.argv = ["eval.runner.bench", *sys.argv[1:]]
    runpy.run_module("eval.runner.bench", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
