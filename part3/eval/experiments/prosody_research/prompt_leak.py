"""Words of the prompt's own text heard in a reply that does not contain them (exploratory; no rule).

    python -m eval.experiments.prosody_research.prompt_leak <run>/out [<run>/out ...] [--words N]

For each voice of a run: the last ``N`` words of the prompt's reference text (``bind.json``; words of four letters or
fewer, and words found in any reply text of the run, left out: only words a reply never asks for), and per arm the
clips whose transcript holds one of them. A
transcript is the recogniser's reading, so this counts what it heard, not what was said. The ninth stage's tenth
line found the Tamil slow prompts' last sentence (``… வேஷம் போட்டால் போகிறது``) at the start of sentence calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research.measure import Run


def leaks(out: Path, words: int = 4) -> dict:
    """{voice: {"tail": [...], "arms": {arm: (clips with a prompt word, clips)}}}."""
    bind = json.loads((out / "bind.json").read_text(encoding="utf-8"))
    run, found = Run(out), {}
    asked = " ".join(r.get("text") or "" for r in run.requests.values())
    for voice, v in F.load([out]).items():
        tail = [w.strip(".,;:!?।") for w in bind["voices"][voice]["ref_text"].split()[-words:]]
        tail = [w for w in tail if len(w) > 4 and w not in asked]
        arms = {}
        for r in v["asr"]:
            hit = any(w in r["transcript"] for w in tail)
            n, h = arms.get(r["arm"], (0, 0))
            arms[r["arm"]] = (n + 1, h + hit)
        found[voice] = {"tail": tail, "arms": {a: (h, n) for a, (n, h) in sorted(arms.items())}}
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--words", type=int, default=4)
    a = p.parse_args()
    for out in a.outs:
        for voice, x in leaks(out, a.words).items():
            print(f"{out.parent.name} {voice} ({' '.join(x['tail'])}): " + ", ".join(f"{arm} {h}/{n}" for arm, (h, n) in x["arms"].items()))


if __name__ == "__main__":
    main()
