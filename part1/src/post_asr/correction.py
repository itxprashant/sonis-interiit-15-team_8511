"""Stage 4 -- spelling rules + ByT5 corrector on a seeded random half of the clips.

Why a random half: corrected and uncorrected ASR text make different kinds of errors, and neither is clearly better
clip by clip, so the training data keeps both kinds, mixed at random, instead of committing to one.

  draw     a seeded (42) random 50 % of ALL clips of the pool (by idx order), so the draw never changes when a filter
           threshold changes -> work/<lang>/byt5_draw.csv
  correct  for each drawn clip, on its ASR text:
             1. spelling rules ("3a"): every word is rewritten to the spelling the training transcripts use most for
                it (learnt on the training split: >= 3 uses by >= 2 speakers), and a final danda is added;
             2. ByT5-small corrector (greedy decoding) on the rule output;
             3. change cap: the ByT5 output is kept only if its character distance to the rule output is <= tau
                (chosen on the dev split), otherwise the rule output is kept.
           Only drawn clips that can reach the manifest are corrected (others never need it).

The correction code is the 490 h pipeline's (post_asr_core), unchanged.

    python -m src.post_asr.correction --language Bhojpuri --draw
    python -m src.post_asr.correction --language Bhojpuri --k 0 --n 8    # one GPU job
    python -m src.post_asr.correction --language Bhojpuri --merge        # -> work/bhojpuri/byt5.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np

from include import config as C
from include.fileio import Journal, read_csv, require, shard, write_csv, write_json
from include.normalize import norm_aggressive, norm_fold, norm_light


class Conventions:
    """The frozen spelling rules (conv3a.json): word key -> most used spelling."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data['level'] not in ('aggressive', 'fold'):
            raise ValueError('unknown spelling-rule level')
        self.level, self.mapping, self.final_danda = data['level'], data['map'], data['final_danda']

    def apply(self, hypothesis):
        key = {'aggressive': norm_aggressive, 'fold': norm_fold}[self.level]
        text = ' '.join(self.mapping.get(key(w), w) for w in norm_light(hypothesis).split())
        return text + self.final_danda if text and self.final_danda else text


def char_dist(a, b):
    import jiwer
    a, b = norm_light(a), norm_light(b)
    return jiwer.cer(a, b) if a else (0.0 if not b else 1.0)


class ByT5Corrector:
    def __init__(self, model_dir, batch=C.BYT5_BATCH, maxlen=C.BYT5_MAXLEN):
        import torch
        from transformers import ByT5Tokenizer, T5ForConditionalGeneration
        self.torch, self.batch, self.maxlen = torch, batch, maxlen
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer = ByT5Tokenizer()
        self.model = T5ForConditionalGeneration.from_pretrained(str(model_dir), local_files_only=True
                                                                ).to(self.device).eval()

    def correct(self, texts):
        """(candidate, status) per text; an over-long input is returned unchanged, never truncated silently."""
        results = [(t, 'empty_input' if not t else 'input_too_long') for t in texts]
        order = [i for i, t in enumerate(texts)
                 if t and len(self.tokenizer(t, add_special_tokens=True)['input_ids']) <= self.maxlen]
        order.sort(key=lambda i: len(texts[i].encode('utf-8')))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            enc = self.tokenizer([texts[i] for i in idx], return_tensors='pt', padding=True,
                                 truncation=False).to(self.device)
            with self.torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=int(enc['input_ids'].shape[1] * 1.3) + 16,
                                          num_beams=1, do_sample=False)
            for i, ids, text in zip(idx, out.tolist(), self.tokenizer.batch_decode(out, skip_special_tokens=True)):
                results[i] = (text, 'generated') if self.tokenizer.eos_token_id in ids else (texts[i],
                                                                                              'generation_truncated')
        return results


def byt5_folder(language):
    return C.BYT5_DIR / C.LANGUAGES[language]['byt5']


def draw(language):
    out = C.lang_dir(language)
    _, audio = read_csv(out / 'audio.csv')
    n = len(audio)
    chosen = np.zeros(n, dtype=bool)
    chosen[np.random.default_rng(C.BYT5_SEED).permutation(n)[: int(n * C.BYT5_FRACTION)]] = True
    write_csv(out / 'byt5_draw.csv', ['idx', 'byt5_assigned'],
              [{'idx': r['idx'], 'byt5_assigned': bool(c)} for r, c in zip(audio, chosen)])
    print(f'{language}: {int(chosen.sum())} of {n} clips drawn for ByT5 (seed {C.BYT5_SEED})')


def to_correct(language):
    """Drawn clips that can reach the manifest: no human transcript, pass LID, amplitude and the 2 s gate."""
    out = C.lang_dir(language)
    _, audio = read_csv(out / 'audio.csv')
    lid = {r['idx']: float(r['s_hindi']) for r in read_csv(out / 'lid.csv')[1]}
    asr = {r['idx']: r['hypothesis'] for r in read_csv(out / 'asr.csv')[1]}
    drawn = {r['idx'] for r in read_csv(out / 'byt5_draw.csv')[1] if r['byt5_assigned'] == 'True'}
    return [{'idx': r['idx'], 'hypothesis': asr[r['idx']]} for r in audio
            if r['idx'] in drawn and not r['transcript'].strip() and r['amp_status'] == 'kept'
            and lid[r['idx']] <= C.LID_MAX_HINDI and float(r['active_s']) > C.MIN_ACTIVE_S]


def run_worker(language, k, n, limit=None):
    out, folder = C.lang_dir(language), byt5_folder(language)
    rows = shard(to_correct(language), k, n)[:limit]
    journal = Journal(out / 'byt5' / f'worker_{k:04d}of{n:04d}.jsonl')
    # skip clips finished by ANY earlier worker (also one of a different split), so a run can be re-split over more
    # GPUs and resumed without redoing work; merge() reads every journal
    done = set(journal.done)
    for path in (out / 'byt5').glob('worker_*.jsonl'):
        if path != journal.path:
            done.update(Journal.read_done(path))
    todo = [r for r in rows if r['idx'] not in done]
    print(f'{language} ByT5 worker {k}/{n}: {len(rows)} clips, {len(todo)} to do', flush=True)
    if not todo:
        return
    require(folder / 'artifacts/conv3a.json', folder / 'artifacts/cap.json', folder / 'byt5_best',
            hint=f'the ByT5 weights for {language} go in {folder} (README, "Models and data")')
    rules = Conventions(folder / 'artifacts/conv3a.json')
    tau = json.loads((folder / 'artifacts/cap.json').read_text())['tau']
    model = ByT5Corrector(folder / 'byt5_best')
    for s in range(0, len(todo), C.BYT5_CHUNK):
        part = todo[s:s + C.BYT5_CHUNK]
        inputs = [rules.apply(r['hypothesis']) for r in part]
        for r, inp, (cand, status) in zip(part, inputs, model.correct(inputs)):
            dist = char_dist(inp, cand)
            accepted = status == 'generated' and bool(cand) and dist <= tau
            journal.add({'idx': r['idx'], 'rules_text': inp, 'byt5_raw': cand, 'byt5_status': status,
                         'change_fraction': dist, 'byt5_accepted': accepted,
                         'byt5_text': cand if accepted else inp})
        print(f'  {min(s + C.BYT5_CHUNK, len(todo))}/{len(todo)}', flush=True)
    journal.close()


def merge(language):
    out = C.lang_dir(language)
    need = to_correct(language)
    done = {}
    for path in sorted((out / 'byt5').glob('worker_*.jsonl')):
        done.update(Journal(path).done)
    missing = [r['idx'] for r in need if r['idx'] not in done]
    if missing:
        raise SystemExit(f'ByT5 incomplete: {len(missing)} clips missing, e.g. {missing[:3]}')
    rows = [done[r['idx']] for r in need]
    write_csv(out / 'byt5.csv', ['idx', 'byt5_text', 'rules_text', 'byt5_raw', 'byt5_status', 'change_fraction',
                                 'byt5_accepted'], rows)
    write_json(out / 'byt5_summary.json', {'corrected_clips': len(rows),
                                           'byt5_accepted': sum(bool(r['byt5_accepted']) for r in rows)})
    print(f'{language}: {len(rows)} corrected texts -> {out / "byt5.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--limit', type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--draw', action='store_true')
    g.add_argument('--merge', action='store_true')
    a = p.parse_args()
    if not 0 <= a.k < a.n:
        p.error(f'need 0 <= --k < --n, got --k {a.k} --n {a.n}')
    if a.draw:
        draw(a.language)
    elif a.merge:
        merge(a.language)
    else:
        run_worker(a.language, a.k, a.n, a.limit)


if __name__ == '__main__':
    main()
