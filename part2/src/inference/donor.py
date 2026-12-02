"""Step 2: donor retrieval from the bank.

Query = the ECAPA embedding (speechbrain/spkrec-ecapa-voxceleb, unit-normalised, of load16 audio) of the PROCESSED
enrollment, centred with the bank's mean embedding of the ENROLLMENT language and re-normalised. Candidates = ALL bank
speakers of the TARGET language (both genders: the nearest voice is expected to share the enrollee's gender, so no
gender input is needed); each is scored by the cosine of its own centred
embedding (bank mean of the target language). Candidates scoring at or above the target language's same-person guard
(means.json "guard") are removed; the nearest remaining speaker is the donor, and ALL of its `clips` are converted
(in bank order).

Bank folder (P2_LARGE_DIR/bank, used by both systems): bank.parquet (one row per speaker: speaker, lang,
gender, clips, texts, ...), emb_ecapa.npy (row-aligned ECAPA embeddings), means.json (means per language, guard),
clips/<safe(clip id)>.wav (the donor audio).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from include import config as C
from include.models import unit
from include.text import safe


@dataclass
class Bank:
    table: object             # pandas DataFrame
    emb: np.ndarray
    means: dict
    guard: dict
    root: Path

    @classmethod
    def load(cls, root):
        import pandas as pd
        root = Path(root)
        meta = json.loads((root / 'means.json').read_text())
        return cls(pd.read_parquet(root / 'bank.parquet'), np.load(root / 'emb_ecapa.npy'),
                   {k: np.asarray(v, np.float32) for k, v in meta['means'].items()}, meta['guard'], root)

    def clip_path(self, cid):
        return self.root / 'clips' / f'{safe(cid)}.wav'


def rank_donors(query, src, tgt, langs, emb, means, guard):
    """(candidate bank row indices sorted nearest first, their scores). query: raw unit ECAPA of the enrollment."""
    q = unit(query - means[src])
    idx = np.where(np.asarray(langs) == tgt)[0]
    sc = unit(emb[idx] - means[tgt]) @ q
    keep = sc < guard[tgt]
    idx, sc = idx[keep], sc[keep]
    o = np.argsort(-sc)
    return idx[o], sc[o]


def pick(bank, query, src, tgt):
    """The donor of one (enrollment, target language): dict speaker, score, n_candidates, clips, texts, row."""
    idx, sc = rank_donors(query, src, tgt, bank.table.lang.values, bank.emb, bank.means, bank.guard)
    if not len(idx):
        raise RuntimeError(f'no {tgt} bank donor below the same-person guard')
    b = bank.table.iloc[idx[0]]
    return {'speaker': str(b.speaker), 'gender': str(b.gender), 'score': float(sc[0]), 'n_candidates': int(len(idx)), 'row': int(idx[0]),
            'clips': [str(c) for c in b.clips], 'texts': [str(t) for t in b.texts]}

