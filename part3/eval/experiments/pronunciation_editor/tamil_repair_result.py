"""Audit Tamil repairs with raw-source GPU predictions and a matched old renderer."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from inspect import getsource
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.tamil_decimal_speech import decode_words
from eval.experiments.pronunciation_editor.tamil_reader_report import (
    bind,
    natural_rows,
    verdict,
)
from eval.experiments.pronunciation_editor.tamil_repair_packet import DECIMALS, NATURAL
from frontend.experiments.pronunciation_editor.tamil_full_frontend import fingerprint
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

POST_SOURCE = "e40c099317f7e7ff4282314581e29fc341c51e7ee0737f00bb5e0c4c70e9bf89"
OLD = "b24d345b85d8ed9b37419a24c1e09ed91fa91545"
NEW = "0c81136966798fc416f5a5998af004c76b1732e0"


def _replay_rows():
    # This function is executed in the specified clean source checkout. Do not
    # import the outer module: its repository code must not shadow that checkout.
    import json
    import sys
    from pathlib import Path

    import frontend.common.reading.pipeline as pipeline  # noqa: PLR0402 - kept as written (frozen study)
    if not Path(pipeline.__file__).resolve().is_relative_to(Path.cwd()):
        raise ValueError("renderer imported from outside pinned checkout")
    fe = pipeline.Frontend(None)
    recs = []
    for r in json.load(sys.stdin):
        try:
            tagged, _ = fe.render_labels(r["raw"], "ta-en", r["labels"])
            row = {"plain": pipeline.detag(tagged), "error": None}
        except (ValueError, IndexError, ArithmeticError) as e:
            row = {"plain": None, "error": type(e).__name__ + ": " + str(e)}
        recs.append(dict(id=r["id"], **row))
    print(json.dumps(recs, ensure_ascii=False))


def replay(checkout, commit, inputs):
    def git(*a):
        return subprocess.check_output(["git", *a], cwd=checkout, text=True).strip()
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--", "frontend/regex_based"):
        raise ValueError("clean pinned renderer checkout required")
    run = subprocess.run([sys.executable, "-c", getsource(_replay_rows) + "\n_replay_rows()"],
                         cwd=checkout, text=True, input=json.dumps(inputs), capture_output=True, check=True)
    return {r["id"]: r for r in json.loads(run.stdout)}


def amount_status(rec, truth):
    if rec.get("error"):
        return "crash", None
    s = rec["plain"]
    left, right = "கட்டணம் ", "; முடிந்தது."
    if not s.startswith(left) or not s.endswith(right):
        return "unverified", None
    spoken = s[len(left):-len(right)]
    value = decode_words(spoken)
    # Same test accepts an English reading if the tagger chooses English.
    if value is None:
        words = dict(zip(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"], "0123456789", strict=True))
        m = re.fullmatch(r"(.+) (lakh|crore) rupees", spoken.casefold())
        if m:
            w = m[1].split()
            if w == ["half"]:
                digits = "0.5"
            elif w[0] in words and (len(w) == 1 or (len(w) > 2 and w[1] == "point" and all(c in words for c in w[2:]))):
                digits = words[w[0]] + ("." + "".join(words[c] for c in w[2:]) if len(w) > 1 else "")
            else:
                digits = None
            if digits is not None:
                value = Decimal(digits) * {"lakh": 100000, "crore": 10000000}[m[2]]
    if value is None:
        return "unverified", None
    return ("correct" if value == Decimal(truth) else "wrong_value"), str(value)


def run(a):
    if a.out.exists() or sha(a.decimals) != DECIMALS:
        raise ValueError("new results and frozen decimal targets required")
    old_text, old, old_meta = bind(a.previous_run, a.natural / "sources.jsonl", NATURAL)
    texts, new, new_meta = bind(a.corrected_run, a.sources, POST_SOURCE)
    if (old_meta["git_sha"], new_meta["git_sha"]) != (OLD, NEW) or old_meta["model_files"] != new_meta["model_files"]:
        raise ValueError("model or snapshot mismatch")
    natural = natural_rows(a.natural, old_text)
    natural_out = []
    natural_stats = Counter()
    for r in natural:
        i, raw = r["id"], r["text"]
        if texts[i] != raw:
            raise ValueError("raw source mismatch")
        prev, post = old[i], new[i]
        nc = natural_stats
        nc["unique_replies"] += 1
        nc["identical_word_labels"] += prev["word_labels"] == post["word_labels"]
        changed = prev["plain"] != post["plain"]
        nc["changed_replies"] += changed
        nc["changed_only_boundary"] += changed and re.sub(r"ரூபாய்\.(?=\S)", "ரூபாய் ", prev["plain"]) == post["plain"]
        sites = []
        for t in r["targets"]:
            pre_v, pre_got = verdict(raw, prev, t)
            post_v, post_got = verdict(raw, post, t)
            sites.append({"target": t, "before": pre_v, "after": post_v, "before_spoken": pre_got, "after_spoken": post_got})
            nc["n_targets"] += 1
            nc["before:" + pre_v] += 1
            nc["after:" + post_v] += 1
            nc["regressed_proofs"] += pre_v == "proved" and post_v != "proved"
        natural_out.append({"id": i, "raw": raw, "changed": changed, "before": prev["plain"], "after": post["plain"], "sites": sites})

    cases = read(a.decimals)
    jobs = [{"id": fingerprint(r["input"]), "raw": r["input"], "labels": new[fingerprint(r["input"])]["word_labels"]} for r in cases]
    if len(cases) != 288 or set(texts) != set(old_text) | {j["id"] for j in jobs}:
        raise ValueError("partial authored or natural evaluation")
    matched = replay(a.new_checkout, NEW, jobs)
    before = replay(a.old_checkout, OLD, jobs)
    counts = {k: Counter() for k in ("regular", "precision")}
    decimals_out = []
    for case, j in zip(cases, jobs, strict=True):
        i = j["id"]
        if matched[i]["plain"] != new[i]["plain"] or matched[i]["error"]:
            raise ValueError("corrected renderer on the same labels did not reproduce full GPU output: " + i)
        c = counts[case["cohort"]]
        c["n"] += 1
        prev_ob, post_ob = before[i], new[i]
        pre_s, pre_amt = amount_status(prev_ob, case["expected_amount"])
        post_s, post_amt = amount_status(post_ob, case["expected_amount"])
        c["before:" + pre_s] += 1
        c["after:" + post_s] += 1
        c["changed_reply"] += prev_ob["plain"] != post_ob["plain"]
        c["fixed"] += pre_s != "correct" and post_s == "correct"
        c["regressed"] += pre_s == "correct" and post_s != "correct"
        decimals_out.append({"id": i, "raw": j["raw"], "labels": j["labels"], "cohort": case["cohort"], "truth": case["expected_amount"],
                                 "before": prev_ob["plain"], "error": prev_ob["error"], "before_status": pre_s, "before_amount": pre_amt,
                                 "after": post_ob["plain"], "after_status": post_s, "after_amount": post_amt})
    a.out.mkdir(parents=True)
    write(a.out / "decimals.jsonl", decimals_out)
    write(a.out / "natural.jsonl", natural_out)
    result = {"before_job": old_meta["job_id"], "after_job": new_meta["job_id"], "before_commit": OLD, "after_commit": NEW,
                  "source_sha": POST_SOURCE, "before_predictions": old_meta["predictions_sha256"], "after_predictions": new_meta["predictions_sha256"],
                  "natural": dict(natural_stats), "decimals": {k: dict(v) for k, v in counts.items()},
                  "post_gpu_exact_same_label_replays": len(jobs), "decimals_sha": sha(a.out / "decimals.jsonl"), "natural_sha": sha(a.out / "natural.jsonl"),
                  "comparison": "two GPU passes for natural; old renderer on frozen observed GPU labels for decimals", "listener_ratings": 0}
    write_json(a.out / "report.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("previous-run", "corrected-run", "natural", "sources", "decimals", "old-checkout", "new-checkout", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    print(json.dumps(run(p.parse_args()), indent=2))
