"""An ensemble of final_v7 taggers (the LoRA-adapter experiment, 1 Dec): several checkpoints, usually LoRA adapters over one MuRIL base
trained on different random halves of the data, combined into one tagger with V7Tagger's interface.

    TAGGER_DIR=ensemble.json   {"members": ["runs/lora_s4/ckpt_20000.pt", ...], "mode": "vote" | "linear", "combiner": "combiner.pt"}

vote    each member decodes alone; per word the label most members give wins (ties: the first member's), then B/I are repaired so
        spans stay well formed; attrs come from the members that gave the winning label; conf = share of members that agree.
linear  a linear layer over the members' concatenated CRF emissions (fitted on the dev set by tagger/experiments/final_v7/ensemble_fit.py)
        gives one emission per word, decoded with the members' averaged CRF; leaf, subhead and language heads are soft-voted (their
        probabilities averaged over members).
Paths in members / combiner are relative to the json's folder unless absolute.
"""
from __future__ import annotations

import collections
import copy
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import tags_v7 as T
from tagger.v7 import MAX_WORDS, NEG, REL, V7Tagger, batchify, label_info, label_set, predict_long, to_labels


def _cls_lang(lab):
    return lab[2:] if lab[:2] in ("B-", "I-") else lab


def vote_labels(member_labels):
    """[[labels per word] per member] -> (labels, conf): per-word majority over full labels, then B/I repaired"""
    n = len(member_labels[0]); out, conf = [], []
    for k in range(n):
        c = collections.Counter(m[k] for m in member_labels)
        best = max(c.items(), key=lambda kv: (kv[1], -[m[k] for m in member_labels].index(kv[0])))[0]
        out.append(best); conf.append(c[best] / len(member_labels))
    for k in range(n):                                          # an I- after a different class / language (or at the start) opens a span
        if out[k].startswith("I-") and (k == 0 or _cls_lang(out[k - 1]) != _cls_lang(out[k]) or not out[k - 1][:2] in ("B-", "I-")):
            out[k] = "B-" + out[k][2:]
    return out, conf


class EnsembleTagger:
    def __init__(self, spec: str | Path, encoder: str | None = None, device: str | None = None, tau: float = 0.5, tau_map: dict | None = None):
        spec = Path(spec); d = spec.parent; cfg = json.loads(spec.read_text(encoding="utf-8"))
        res = lambda p: str(p if Path(p).is_absolute() else d / p)
        self.members = [V7Tagger(res(p), encoder=encoder, device=device, tau=tau, tau_map=tau_map) for p in cfg["members"]]
        self.mode, self.tau, self.tau_map = cfg.get("mode", "vote"), tau, tau_map or {}
        self.variant = self.members[0].variant; self.device = self.members[0].device
        self.name = f"ensemble[{self.mode}x{len(self.members)}]"
        if self.mode == "linear":
            L = len(label_set(self.variant)); M = len(self.members)
            self.comb = nn.Linear(M * L, L).to(self.device)
            self.comb.load_state_dict(torch.load(res(cfg["combiner"]), map_location=self.device, weights_only=True)); self.comb.eval()
            self.crf = copy.deepcopy(self.members[0].net.crf)
            with torch.no_grad():
                for name, p in self.crf.named_parameters():
                    p.copy_(torch.stack([dict(m.net.crf.named_parameters())[name] for m in self.members]).mean(0))

    # ------------------------------------------------------------------------------------------------------------------ vote
    def _vote(self, replies, pairs):
        got = [m.decode(replies, pairs) for m in self.members]
        out = []
        for r in range(len(replies)):
            labs, conf = vote_labels([g[r]["labels"] for g in got])
            av, ap = [], []
            for k, lab in enumerate(labs):
                agree = [g[r] for g in got if _cls_lang(g[r]["labels"][k]) == _cls_lang(lab)]
                a = collections.Counter(x["attrs"][k] for x in agree).most_common(1)[0][0] if agree else None
                av.append(a); ap.append(next((x["attr_p"][k] for x in agree if x["attrs"][k] == a), None))
            out.append({"labels": labs, "attrs": av, "attr_p": ap, "conf": conf})
        return out

    # ---------------------------------------------------------------------------------------------------------------- linear
    @torch.no_grad()
    def emissions(self, chunk):
        """per member: (word states g, emissions em, batch b) for one chunk of word lists"""
        outs = []
        for m in self.members:
            b = batchify(m.tok, chunk, self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
                g = m.net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
            g = g.float(); outs.append((g, m.net.head(g).float(), b))
        return outs

    @torch.no_grad()
    def _predict(self, word_lists, pairs, bs=32):
        labels = label_set(self.variant); info = [label_info(l) for l in labels]; out = []
        for s0 in range(0, len(word_lists), bs):
            chunk, cpairs = word_lists[s0:s0 + bs], pairs[s0:s0 + bs]
            per = self.emissions(chunk)
            nk = [min(x) for x in zip(*[b["nk"] for _, _, b in per])]
            W = min(em.size(1) for _, em, _ in per)
            em = self.comb(torch.cat([e[:, :W] for _, e, _ in per], -1))
            m0 = per[0][2]["wmask"][:, :W].clone(); m0[:, 0] = True
            paths = self.crf.decode(em, m0); marg = self.crf.marginals(em, m0)
            res, jobs = [], []
            for bi, (p, n) in enumerate(zip(paths, nk)):
                rel = [REL[0]] * len(chunk[bi]); spans = []
                conf = [float(marg[bi, k, p[k]]) if k < n else 0.0 for k in range(len(chunk[bi]))]
                for k in range(min(n, len(chunk[bi]))):
                    bio, fam, r_ = info[p[k]]
                    if bio == "O":
                        if r_: rel[k] = r_
                        continue
                    if bio == "B" or not spans or spans[-1][1] != k or spans[-1][2] != fam:
                        spans.append([k, k + 1, fam, r_])
                    else:
                        spans[-1][1] = k + 1
                res.append({"spans": [], "rel": rel, "conf": conf}); jobs += [(bi, tuple(sp)) for sp in spans]
            if self.variant == "B":                                 # plain-word language: averaged probabilities
                pl = torch.stack([F.softmax(m.net.lang_plain(g[:, :W]), -1) for m, (g, _, _) in zip(self.members, per)]).mean(0).argmax(-1).tolist()
                for bi, r in enumerate(res):
                    for k in range(nk[bi]): r["rel"][k] = REL[pl[bi][k]]
            if jobs:
                Vs = [m.net.span_vecs(g, [(bi, i, j, nk[bi]) for bi, (i, j, _f, _r) in jobs]) for m, (g, _, _) in zip(self.members, per)]
                avg = lambda f: torch.stack([F.softmax(f(m, V).float(), -1) for m, V in zip(self.members, Vs)]).mean(0)
                lang_sp = avg(lambda m, V: m.net.lang_span(V)).argmax(-1).tolist() if self.variant == "B" else None
                for s, (bi, (i, j, fam, r_)) in enumerate(jobs):
                    ls = T.FAMILY_LEAVES[fam]
                    leaf = ls[int(avg(lambda m, V: m.net.leaf[fam](V[s:s + 1]))[0].argmax())] if fam in self.members[0].net.leaf else ls[0]
                    rel = REL[lang_sp[s]] if self.variant == "B" else r_
                    value, pv = "default", None
                    if leaf in T.SUBHEADS:
                        vals = T.SUBHEADS[leaf][1]
                        legal = T.allowed(leaf, chunk[bi][i:j], T.absolute(rel, cpairs[bi]))
                        mask = torch.tensor([v in legal for v in vals], device=self.device)
                        pr = torch.stack([F.softmax(m.net.sub[leaf](V[s:s + 1]).float()[0].masked_fill(~mask, NEG), -1) for m, V in zip(self.members, Vs)]).mean(0)
                        k = int(pr.argmax()); value, pv = vals[k], round(float(pr[k]), 4)
                    res[bi]["spans"].append((i, j, leaf, value, pv, rel))
                    for k in range(i, j): res[bi]["rel"][k] = rel
            out += res
        return out

    def _linear(self, replies, pairs):
        jobs = []
        for r, words in enumerate(replies):                     # long replies in pieces, as predict_long
            s = 0
            while s < len(words):
                e = min(len(words), s + MAX_WORDS)
                if e < len(words):
                    e = max((i + 1 for i in range(s + MAX_WORDS // 2, e) if re.search(r"[.!?।]$", words[i])), default=e)
                jobs.append((r, s, e)); s = e
        got = self._predict([list(replies[r][s:e]) for r, s, e in jobs], [pairs[r] for r, _, _ in jobs])
        preds = [{"spans": [], "rel": [REL[0]] * len(w), "conf": [1.0] * len(w)} for w in replies]
        for (r, s, e), p in zip(jobs, got):
            preds[r]["rel"][s:e] = p["rel"]; preds[r]["conf"][s:e] = p["conf"]
            preds[r]["spans"].extend((i + s, j + s, leaf, v, pv, rel) for i, j, leaf, v, pv, rel in p["spans"])
        out = []
        for words, pair, p in zip(replies, pairs, preds):
            labs, av, ap_ = to_labels(p, len(words), pair, self.tau, self.tau_map)
            out.append({"labels": labs, "attrs": av, "attr_p": ap_, "conf": p["conf"]})
        return out

    def decode(self, replies, pairs):
        replies, pairs = [list(w) for w in replies], list(pairs)
        return self._vote(replies, pairs) if self.mode == "vote" else self._linear(replies, pairs)

    def tag(self, replies, pairs, batch: int = 64, conf: bool = False):
        got = self.decode(replies, pairs)
        labs = [g["labels"] for g in got]
        return (labs, [g["conf"] for g in got]) if conf else labs

    def __call__(self, raw, words, pair):
        return self.tag([list(words)], [pair])[0]
