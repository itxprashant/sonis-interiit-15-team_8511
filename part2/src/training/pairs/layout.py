"""(prompt, target) training samples and their shard files, shared by both pair builders.

Layout draw per target copy: nat 0.40 (converted bank donor alone), xl 0.25 (converted other-language donor alone),
real 0.20 (the speaker's own real clip), plain 0.15 (no prompt); fallbacks xl -> nat -> real, nat -> real; a real
prompt never contains the target clip (nor, for a long target, any of its source clips); a target whose speaker has
no usable prompt for the drawn layout is skipped. Script: when the target has a second-script transcript, the sample
uses it with p = 0.5 and the prompt text uses the SAME choice (prompt parts without an alt form keep their text).
Shards: <lang>_<k>.tar (one int16 [8, T_prompt + T_target] .npy per sample) + <lang>_<k>.jsonl labels, sample i goes
to shard i mod N; data_<lang>.lst + data_config.json in OmniVoice's training-data format.
"""
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.training import settings as S


def load_tokens(d):
    import torch
    out = {}
    for f in sorted(Path(d).glob('p*_*.pt')):
        out.update(torch.load(f))
    return out


def npy_bytes(arr):
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def prompts_by_speaker(prompts):
    by = defaultdict(list)
    for r in prompts.itertuples():
        by[(r.speaker, r.layout)].append(r)
    return by


def make_sample(i, t, tt, rng, by, ptok, prefix, combine, own=None, extra=None):
    """One sample for target row t with tokens tt ([8, T] numpy) -> (tokens, label) or None (no usable prompt).
    combine(text, ref_text) builds the model text of a prompted sample (OmniVoice's _combine_text + add_punctuation).
    Draw order on rng: layout, script, prompt (as trained)."""
    want = rng.choices(list(S.LAYOUT_PROBS), list(S.LAYOUT_PROBS.values()))[0]
    talt = getattr(t, 'text_alt', '') or ''
    use_alt = bool(talt) and rng.random() < S.P_ALT
    text = talt if use_alt else t.text
    own = own or {t.clip_id}
    label = {'id': f'{prefix}_{i:08d}', 'language_id': t.lang, 'tgt_clip': t.clip_id, 'source': t.dataset}
    label.update(extra or {})
    label.update(want=want, script='alt' if use_alt else 'main')
    if want == 'plain':
        label.update(text=text, kind='plain')
        return tt, label
    cands, kind = [], None
    for lay in S.LAYOUT_FALLBACK[want]:
        cands = [p for p in by.get((t.speaker, lay), []) if p.real_clip not in own]
        if cands:
            kind = lay
            break
    if not cands:
        return None
    p = rng.choice(cands)
    pt = ptok[p.prompt_id]
    pt = pt.numpy() if hasattr(pt, 'numpy') else pt
    ptext = (p.text_alt or p.text) if use_alt else p.text
    label.update(text=combine(str(text), str(ptext)), clean_start_token_idx=int(pt.shape[1]), kind=kind,
                 prompt_id=p.prompt_id, prompt_lang=p.prompt_lang,
                 donor_rank=None if pd.isna(p.donor_rank) else int(p.donor_rank))
    return np.concatenate([pt, tt], axis=1), label


class ShardWriter:
    def __init__(self, out, num_shards, langs=('hi', 'ta', 'en', 'bho')):
        self.out, self.n, self.langs = Path(out), num_shards, list(langs)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tars = {(lg, k): tarfile.open(self.out / f'{lg}_{k:03d}.tar', 'w') for lg in self.langs
                     for k in range(num_shards)}
        self.labs = {key: open(self.out / f'{key[0]}_{key[1]:03d}.jsonl', 'w', encoding='utf-8') for key in self.tars}
        self.counts = defaultdict(lambda: [0, 0.0])

    def add(self, i, lang, tokens, label):
        key = (lang, i % self.n)
        data = npy_bytes(tokens.astype(np.int16))
        info = tarfile.TarInfo(name=f"{label['id']}.npy")
        info.size = len(data)
        self.tars[key].addfile(info, io.BytesIO(data))
        self.labs[key].write(json.dumps(label, ensure_ascii=False) + '\n')
        self.counts[key][0] += 1
        self.counts[key][1] += tokens.shape[1] / S.FRAME_RATE

    def close(self):
        for f in list(self.tars.values()) + list(self.labs.values()):
            f.close()
        train = []
        for lg in self.langs:
            lst = self.out / f'data_{lg}.lst'
            with open(lst, 'w') as f:
                for k in range(self.n):
                    n, s = self.counts[(lg, k)]
                    if n:
                        f.write(f'{self.out}/{lg}_{k:03d}.tar {self.out}/{lg}_{k:03d}.jsonl {n} {s:.1f}\n')
            if lst.stat().st_size:
                train.append({'language_id': lg, 'manifest_path': [str(lst)]})
        (self.out / 'data_config.json').write_text(json.dumps({'train': train}, indent=2))
        return train


def omnivoice_combine():
    """OmniVoice's own text combination of a prompted sample (needs the omnivoice package)."""
    from omnivoice.models.omnivoice import _combine_text
    from omnivoice.utils.text import add_punctuation
    return lambda text, ptext: _combine_text(text=text, ref_text=add_punctuation(ptext))
