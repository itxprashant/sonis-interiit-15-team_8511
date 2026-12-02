"""Export compiled packs as JSON (``frontend.questionnaire.pack.to_json``): every regex with its tables, defaults and
dropped words, every reading case, and the answers behind each. Checks that the exported file, loaded back, reads every
corpus form exactly as the original pack.

    python -m eval.experiments.questionnaire.export_pack --loop <loop dir> --name gemma_v3 [--out DIR]
    python -m eval.experiments.questionnaire.export_pack --model sarvam --fmt I2 --name sarvam_pool   (pool + probe answers)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.experiments.questionnaire.answers import BASE, as_pack_answers, load
from eval.experiments.questionnaire.loop import REQUIRE
from eval.experiments.questionnaire.loop_eval import read_loop
from frontend.questionnaire.pack import Pack, from_json, to_json
from shared.paths import OUTPUTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loop", help="a run-4/5/6 loop directory (its approved answers)")
    p.add_argument("--model", help="or: a model's pool + probe answers")
    p.add_argument("--fmt", default="I2")
    p.add_argument("--run", default=str(OUTPUTS / "questionnaire" / "answers"))
    p.add_argument("--name", required=True)
    p.add_argument("--out", default=str(OUTPUTS / "questionnaire" / "packs"))
    a = p.parse_args()
    if a.loop:
        src = [q for q in read_loop(a.loop) if q["approved"]]
        req, source = REQUIRE, f"approved answers of loop {a.loop}"
    else:
        src = [x for x in load(a.run, a.model, sets={"pool", "probe"}) if x["set"] == "probe" or x["fmt"] == a.fmt]
        req, source = BASE + ("aligned", "script_ok"), f"{a.model} pool ({a.fmt}) + probe answers"
    with open(OUTPUTS / "questionnaire" / "corpus_surfaces.jsonl", encoding="utf-8") as _fh:
        surfaces = [json.loads(l) for l in _fh]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for pair in ("hi-en", "ta-en"):
        pk = Pack.build(as_pack_answers([x for x in src if x["pair"] == pair], require=req), min_precision=0.7,
                        min_support=2)
        d = to_json(pk, meta={"pair": pair, "source": source, "compile": {"require": list(req), "min_precision": 0.7,
                                                                          "min_support": 2, "faithful": True}})
        text = json.dumps(d, ensure_ascii=False, indent=1)
        back = from_json(json.loads(text))
        same = diff = 0
        for r in surfaces:
            if r["pair"] != pair:
                continue
            lang = r["lang"] if r["lang"] in ("hi", "ta", "en") else "en"
            x, y = pk.read(r["surface"], r["family"], lang), back.read(r["surface"], r["family"], lang)
            if (x.text, x.reason) == (y.text, y.reason):
                same += 1
            else:
                diff += 1
        path = out / f"{a.name}_{pair}.json"
        path.write_text(text, encoding="utf-8")
        print(f"{path}  {len(text) // 1024} KB  stats {pk.stats}  round trip on corpus forms: {same} same, {diff} differ")
        if diff:
            raise SystemExit("exported pack does not reproduce the original")


if __name__ == "__main__":
    main()
