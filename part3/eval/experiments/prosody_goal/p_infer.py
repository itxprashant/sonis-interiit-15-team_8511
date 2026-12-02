"""Track P at inference: the pause model's per-boundary output for the replies of a cases file (README P6 / L2 / P7).

    python -m eval.experiments.prosody_goal.p_infer --cases hi_v21 hi_v22 --ckpt <ft_p> --tagger <dir> --encoder <MuRIL> --out <folder>
    python -m eval.experiments.prosody_goal.p_infer --cases hi_v21 --ckpt <ckpt> --stub --out /tmp/x      # CPU, a stub encoder (tests)

Writes ``<out>/p_pauses_<set>.jsonl``, one row per word boundary of every reply of the set:
``{case, set, index, p_pause, bins, seconds}``: P(pause >= 150 ms), the five bin probabilities (none, <= 0.05, <= 0.18,
<= 0.4, > 0.4 s) and the predicted length in seconds (the length head, ``exp(log seconds)``).
``index`` is ``frontend.handoff.sidecar.Handoff.boundaries()``'s index (the same one ``measure.py`` and ``plan.py`` use).

The checkpoint is the one the P5 verdict used: ``p_model.evaluate`` takes ``P = ft or pre`` and the P5 job passed ``ft_p``
because it existed, so ``<p_model>/ckpt/ft_p``.

Features: the training rows (``p_align.boundary_rows``, from a transcript parsed by ``p_text.parse``) and these (from a handoff) go
through the same ``p_model.scalars`` / ``p_model.boundary_states`` and the same frozen tagger MuRIL (``p_model.MurilEncoder``,
words = the word with the marks after it, spaces removed, as ``utterance_words`` writes them). What is mapped, and where the two
differ, is listed in ``MAPPING`` below and printed in the job log.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
from frontend.handoff import backend as B
from frontend.handoff import plan as PL
from frontend.handoff.sidecar import MAJOR, Handoff, script_of

from eval.experiments.prosody_goal import design_goal  # noqa: F401  (registers the folder of the v18-v22 sets)
from eval.experiments.prosody_goal import p_text as T
from eval.experiments.prosody_research import cases as C

MAPPING = {
    "words": "spoken words of the handoff (h.words()); the encoder reads each as core + the marks after it, spaces removed (the trainer's utterance_words)",
    "mark / mark_chars": "the SOURCE marks at the boundary (marks the handoff wrote + the marks it lost: closing marks, opening marks, a line break "
                         "becomes a full stop), i.e. what the delivery plan's 'joined' text writes; classed by p_text.mark_class as in training",
    "switch / left_lang / right_lang": "script of each word (p_text: script_of, digits and non-letters take the reply's matrix language), the trainer's "
                                       "'script' evidence. NOT the tagger's per-word language: an English word written in Devanagari is not a switch "
                                       "here, as in training (training transcripts carry no other evidence outside Vaani braces)",
    "in_group": "p_text.in_group on the words (digits / number words / spelled letters), the feature the model was trained on. The cut rule "
                "uses the handoff's own protected groups (facts, names, abbreviations), which cover more words",
    "words_since / syllables_since": "natural.boundary_rows' definition: words and syllables since the last boundary with any mark, from the source marks",
    "pair": "the handoff's pair (hi-en | ta-en)",
    "known gap": "training transcripts are native speech (no digits-as-facts, no names, no reader labels); a handoff is a rendered reply: "
                 "numbers are spelled as words, English may be in Latin or native script. The model has seen number words (p_text.number_words) and Latin "
                 "English only inside Hindi/Tamil sentences of MUCS and Vaani",
}


# ---------------------------------------------------------------------------------------------- handoff -> feature rows
def source_marks(h: Handoff) -> list[str]:
    """Per boundary, the mark characters of the delivery plan's 'joined' text: the handoff's marks + the marks it lost; a source line
    break with no sentence mark before it becomes a full stop (``Handoff.pieces``)."""
    ws, out = h.words(), []
    for a, b in itertools.pairwise(ws):
        ta, tb = h.tokens[a], h.tokens[b]
        between = h.tokens[a + 1:b]
        chars = ta.src_trail + ta.trail + "".join(t.src_lead + t.text for t in between) + tb.src_lead + tb.lead
        breaks = any(t.first and re.search(r"[\r\n]", t.src_sep) for t in h.tokens[a + 1:b + 1])
        if breaks and not set(chars) & MAJOR:
            chars += "।" if ta.lang == "hi" else "."
        out.append(chars)
    return out


def handoff_rows(h: Handoff, lang_source: str = "script") -> tuple[list[str], list[dict]]:
    """(encoder words, one feature row per boundary) of a handoff; rows hold the keys ``p_model.scalars`` / ``pair_index`` read."""
    ws = h.words()
    matrix = h.pair[:2]
    cores = [h.tokens[i].core for i in ws]
    prot = [T._protected(c, spelled=PL.spelled(h.tokens[i])) for c, i in zip(cores, ws)]
    if lang_source == "tag":
        langs = [h.tokens[i].lang for i in ws]
    else:
        langs = [matrix if p == "digits" else (script_of(c) if re.search(r"[^\W\d_]", c) else matrix) for c, p in zip(cores, prot)]
    chars = source_marks(h)
    parse = {"words": cores, "langs": langs, "protected": prot, "brace_match": [None] * len(cores)}
    rows, since, since_syl = [], 0, 0
    for i in range(len(cores) - 1):
        since += 1
        since_syl += B.syllables(cores[i])
        mark = T.mark_class(chars[i])
        rows.append({"index": i, "left": cores[i], "right": cores[i + 1], "mark": mark, "mark_chars": chars[i], "strength": T.strength(chars[i]),
                         "switch": T.switch_at(parse, i)[0], "left_lang": langs[i], "right_lang": langs[i + 1], "words_since": since, "syllables_since": since_syl,
                         "in_group": T.in_group({"protected": prot}, i), "pair": h.pair, "lang": matrix})
        if mark != "none":
            since = since_syl = 0
    words = [(r["left"] + (r["mark_chars"] or "")).replace(" ", "") or "_" for r in rows]
    if rows:
        words.append(cores[-1].replace(" ", "") or "_")
    return words, rows


# ------------------------------------------------------------------------------------------------------------- encoders
class StubEncoder:
    """A CPU stand-in for the tagger's MuRIL (tests): a deterministic pseudo-random fp16 state per word, ``dim`` wide."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def encode(self, texts):
        def state(w):
            seed = int(hashlib.sha1(w.encode()).hexdigest()[:8], 16)
            return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float16)
        return [np.stack([state(w) for w in words]) if words else np.zeros((0, self.dim), np.float16) for words in texts]


# --------------------------------------------------------------------------------------------------------------- infer
def infer(cases: list[dict], encoder, net, device: str = "cpu", lang_source: str = "script", chunk: int = 256) -> list[dict]:
    """The output rows of every reply of ``cases`` (a reply with one word has no boundary and no row)."""
    from eval.experiments.prosody_goal import p_model as M
    rows, todo = [], []
    for case in cases:
        h = C.handoff(case)
        words, feats = handoff_rows(h, lang_source)
        if feats:
            todo.append((case, words, feats))
    for k in range(0, len(todo), chunk):
        part = todo[k:k + chunk]
        enc = encoder.encode([w for _, w, _ in part])
        utts = []
        for (case, _, feats), ws in zip(part, enc):
            n = len(feats)                                                  # y / gap / pb: the label arrays ``collate`` wants, empty here
            utts.append({"n": n, "X": M.boundary_states(ws).astype(np.float16), "S": np.array([M.scalars(r) for r in feats], np.float32),
                             "pair": np.full(n, M.pair_index(feats[0]), dtype=np.int64), "y": np.full(n, -1, np.int8), "pb": np.full(n, -1, np.int8),
                             "gap": np.zeros(n, np.float32)})
        pp, probs, sec = M.predict_net(net, utts, device)
        at = 0
        for (case, _, feats), u in zip(part, utts):
            for j, r in enumerate(feats):
                rows.append({"case": case["id"], "set": case["_set"], "index": r["index"], "p_pause": round(float(pp[at + j]), 5),
                                 "bins": [round(float(x), 5) for x in probs[at + j]], "seconds": round(float(sec[at + j]), 4)})
            at += len(feats)
    return rows


def write(rows: list[dict], out: Path, set_name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"p_pauses_{set_name}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows if r["set"] == set_name), encoding="utf-8")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True, help="case sets, e.g. hi_v21 hi_v22 (cases_<name>.jsonl)")
    p.add_argument("--ckpt", type=Path, required=True, help="the P checkpoint folder (model.pt, config.json): ft_p")
    p.add_argument("--tagger")
    p.add_argument("--encoder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, help="first N replies per set (smoke)")
    p.add_argument("--lang-source", choices=("script", "tag"), default="script")
    p.add_argument("--stub", action="store_true", help="stub encoder, CPU (tests); the checkpoint's d_state must match --stub-dim")
    p.add_argument("--stub-dim", type=int, default=8)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    import torch

    from eval.experiments.prosody_goal import p_model as M
    device = a.device or ("cuda" if torch.cuda.is_available() and not a.stub else "cpu")
    net, cfg = M.load_model(a.ckpt, device)
    if a.stub:
        encoder = StubEncoder(a.stub_dim)
    else:
        if not a.tagger:
            raise SystemExit("--tagger is required without --stub")
        encoder = M.MurilEncoder(a.tagger, a.encoder, device=device)
    print(json.dumps({"ckpt": str(a.ckpt), "arch": cfg["arch"], "d_state": cfg["d_state"], "device": device, "mapping": MAPPING}, ensure_ascii=False, indent=1))
    for name in a.cases:
        cases = [dict(c, _set=name) for c in C.load(name)][:a.limit]
        rows = infer(cases, encoder, net, device, a.lang_source)
        path = write(rows, a.out, name)
        pc = np.array([r["p_pause"] for r in rows]) if rows else np.zeros(0)
        print(json.dumps({"set": name, "replies": len(cases), "boundaries": len(rows), "mean_p_pause": round(float(pc.mean()), 4) if rows else None,
                              "share_bin_ge2": round(float(np.mean([int(np.argmax(r["bins"])) >= 2 for r in rows])), 4) if rows else None, "out": str(path)}))


if __name__ == "__main__":
    main()
