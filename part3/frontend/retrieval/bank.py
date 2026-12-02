"""Portable example retrieval adapted from the team's exp13 retrieve3.py.

Character/layout/value features can be combined with frozen E5 span embeddings.
Coverage is measured before attributing a gain to ranking. Only independently
checked open-model readings enter the bank; embeddings never contain readings.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text)
    return " ".join(text.split())


def written_form(text):
    text = "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in normalize(text))
    return re.sub(r"\d+(?:,\d+)*", "0", text)


def layout(text):
    text = written_form(text)
    text = "".join("§" if unicodedata.category(c)[0] in "PS" else c for c in text)
    return re.sub(r"[^0§\s]+", "w", text)


def provenance_ok(row):
    p = row.get("provenance", {})
    return (p.get("raw") == "public_corpus" and p.get("closed_model_review") is False
            and p.get("reading_teacher_open") is True and p.get("reading_judge_open") is True
            and bool(p.get("reading_teacher")) and bool(p.get("reading_judge"))
            and row.get("review_status") == "accepted" and bool(row.get("reading")))


def surface_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingIndex:
    """Frozen source-only vectors, bound to exact IDs and written span bytes."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            ids = data["ids"].tolist()
            self.hashes = data["texts_sha256"].tolist()
            self.vectors = data["vectors"]
            self.metadata = json.loads(str(data["metadata"]))
        if (not ids or len(set(ids)) != len(ids) or self.vectors.ndim != 2 or len(ids) != len(self.vectors)
                or len(ids) != len(self.hashes) or not np.isfinite(self.vectors).all()
                or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1.0, atol=1e-4)):
            raise ValueError("unique IDs and finite unit embedding vectors required")
        self.ids = {identity: i for i, identity in enumerate(ids)}
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def vector(self, row):
        index = self.ids.get(row["id"])
        if index is None or self.hashes[index] != surface_hash(row["orig"]):
            raise ValueError("embedding missing or written span changed")
        return self.vectors[index]


class ExampleBank:
    def __init__(self, rows, embeddings=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        if not rows:
            raise ValueError("empty example bank")
        if any(not provenance_ok(r) for r in rows):
            raise ValueError("bank contains an unverified or ineligible reading")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("duplicate bank ids")
        self.rows = sorted(rows, key=lambda r: r["id"])
        self.forms = [written_form(r["orig"]) for r in self.rows]
        self.layouts = [layout(r["orig"]) for r in self.rows]
        self.tags = np.array([r["tag"] for r in self.rows])
        self.langs = np.array([r["lang"] for r in self.rows])
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.forms).tocsr()
        self.sha256 = hashlib.sha256(json.dumps(self.rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.semantic = EmbeddingIndex(embeddings) if embeddings else None
        self.semantic_bank = np.stack([self.semantic.vector(r) for r in self.rows]) if self.semantic else None
        self.retrieval = {"method": "hybrid_e5" if self.semantic else "character",
                              "embeddings_sha256": self.semantic.sha256 if self.semantic else None,
                              "semantic_weight": 0.5 if self.semantic else 0.0}

    @classmethod
    def from_path(cls, path, embeddings=None):
        return cls([json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()], embeddings)

    def retrieve(self, row, k=12, exclude_form=False):
        form = written_form(row["orig"])
        q = self.vectorizer.transform([form])
        scores = (self.matrix @ q.T).toarray().ravel()
        if self.semantic:
            scores = 0.5 * scores + 0.5 * (self.semantic_bank @ self.semantic.vector(row))
        scores += 0.30 * (self.tags == row["tag"]) + 0.20 * (self.langs == row["lang"])
        scores += 0.12 * np.array([x == layout(row["orig"]) for x in self.layouts])
        numbers = set(re.findall(r"\d+", normalize(row["orig"])))
        for i, r in enumerate(self.rows):
            old = set(re.findall(r"\d+", normalize(r["orig"])))
            scores[i] += 0.06 * len(numbers & old) / max(1, len(numbers | old))
        order = np.argsort(-scores, kind="stable")
        selected, seen = [], {}
        for i in order:
            r = self.rows[int(i)]
            if r["id"] == row["id"] or (row.get("raw_text_sha256") and r.get("raw_text_sha256") == row["raw_text_sha256"]):
                continue
            if normalize(r["orig"]) == normalize(row["orig"]):
                continue
            if exclude_form and self.forms[i] == form:
                continue
            key = (r["lang"], self.forms[i])
            if seen.get(key, 0) >= 2:
                continue
            seen[key] = seen.get(key, 0) + 1
            selected.append({"id": r["id"], "orig": r["orig"], "reading": r["reading"], "tag": r["tag"],
                                 "lang": r["lang"], "family": r.get("family"), "retrieval_score": float(scores[i]),
                                 "provenance": r["provenance"]})
            if len(selected) == k:
                break
        return selected
