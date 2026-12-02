"""Evaluate selected hypotheses when original reference transcripts are present."""
import csv
import json
import re
import unicodedata
from pathlib import Path

from .checkpoint import atomic_json

import jiwer

TAGS = re.compile(r'<[^>]*>|\[[^\]]*\]')
BRACES = re.compile(r'\{[^}]*\}')
ZW = re.compile('[\u200b\u200c\u200d\ufeff]')
PUNCT = re.compile(r'[।॥,.!?;:"\'()\[\]{}<>\-_/\\|…“”‘’~*+=]')
DEV_DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')


def clean_reference(text):
    if not isinstance(text, str) or not text.strip():
        return None
    if any(tag in text.lower() for tag in ('[unintelligible]', '[inaudible]', 'unknown_segment')):
        return None
    text = TAGS.sub('', text)
    return ' '.join(BRACES.sub('', text).replace('--', '').split()) or None


def norm_light(text):
    text = unicodedata.normalize('NFC', text)
    text = BRACES.sub(' ', TAGS.sub(' ', text)).replace('--', ' ')
    return ' '.join(PUNCT.sub(' ', ZW.sub('', text)).translate(DEV_DIGITS).split())


def wer_cer(refs, hyps):
    refs = [norm_light(ref) for ref in refs]
    hyps = [norm_light(hyp if isinstance(hyp, str) else '') for hyp in hyps]
    keep = [i for i, ref in enumerate(refs) if ref]
    refs = [refs[i] for i in keep]
    hyps = [hyps[i] or '<e>' for i in keep]
    return (jiwer.wer(refs, hyps), jiwer.cer(refs, hyps),
            sum(ref == hyp for ref, hyp in zip(refs, hyps)) / len(refs), len(refs))

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'model_final/bert/indic-sentence-similarity-sbert'


def run(input_csv, out_dir, model=DEFAULT_MODEL, batch_size=32, compute_bert=True):
    with Path(input_csv).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames or [], list(reader)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if 'processed_hypothesis' not in fields:
        raise ValueError('Input lacks processed_hypothesis')
    evaluated = [(row, clean_reference(row.get('reference')))
                 for row in rows if str(row.get('reference_usable', 'True')).lower() not in
                 ('false', '0')] if 'reference' in fields else []
    evaluated = [(row, ref) for row, ref in evaluated if ref is not None and norm_light(ref)]
    if not evaluated:
        summary = {'status': 'skipped_no_references', 'input_rows': len(rows), 'evaluated_rows': 0}
    else:
        if compute_bert and not Path(model).is_dir():
            raise FileNotFoundError(f'BERT sentence model missing: {model}; supply --model')
        refs = [ref for _, ref in evaluated]
        hyps = [row['processed_hypothesis'] or '' for row, _ in evaluated]
        wer, cer, exact, count = wer_cer(refs, hyps)
        if not compute_bert:
            summary = {'status':'completed_wer_cer_only','input_rows':len(rows),'evaluated_rows':count,
                       'wer_light':wer,'cer_light':cer,'exact_light':exact,'bert_status':'skipped_by_request'}
            atomic_json(out_dir / 'summary.json', summary)
            return summary
        from sentence_transformers import SentenceTransformer
        import numpy as np
        encoder = SentenceTransformer(str(model))
        ref_embeddings = encoder.encode(refs, batch_size=batch_size,
                                        convert_to_numpy=True, normalize_embeddings=True)
        hyp_embeddings = encoder.encode(hyps, batch_size=batch_size,
                                        convert_to_numpy=True, normalize_embeddings=True)
        cos = np.sum(ref_embeddings * hyp_embeddings, axis=1)
        rng = np.random.default_rng(0)
        order = rng.permutation(len(hyps))
        shifted = np.empty_like(order)
        shifted[order] = np.roll(order, 1)
        random_cos = np.sum(ref_embeddings * hyp_embeddings[shifted], axis=1)
        per_clip = out_dir / 'per_clip.csv'
        with per_clip.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['split', 'idx', 'file', 'reference',
                                                        'processed_hypothesis', 'bert_cosine'])
            writer.writeheader()
            for (row, ref), score in zip(evaluated, cos):
                writer.writerow({'split': row.get('split', ''), 'idx': row.get('idx', ''),
                                 'file': row.get('file', ''), 'reference': ref,
                                 'processed_hypothesis': row['processed_hypothesis'],
                                 'bert_cosine': float(score)})
        summary = {'status': 'completed', 'input_rows': len(rows), 'evaluated_rows': count,
                   'wer_light': wer, 'cer_light': cer, 'exact_light': exact,
                   'bert_cosine_mean': float(np.mean(cos)),
                   'bert_cosine_median': float(np.median(cos)),
                   'bert_cosine_p10': float(np.percentile(cos, 10)),
                   'bert_cosine_random_mean': float(np.mean(random_cos)),
                   'bert_cosine_gap': float(np.mean(cos) - np.mean(random_cos)),
                   'bert_fraction_above_0_9': float(np.mean(cos > 0.9)),
                   'bert_model': str(Path(model).resolve()), 'per_clip_csv': str(per_clip.resolve())}
    atomic_json(out_dir / 'summary.json', summary)
    return summary


