"""Stage 6 -- romanization: English words that the ASR wrote in Devanagari are written in Latin script, as the PS asks.

A lexicon approach (the ASR output is never re-read by a model sentence by sentence):

  prepare   every unique Devanagari word of the manifest (+ the eval ASR texts), its count and shortest line
                                                                                             -> romanize/vocab.tsv
            + the evaluation set: manifest clips with a HUMAN transcript, their ASR text and the human text (whose
              English words the annotators already wrote in Latin)                           -> romanize/eval.csv
  label 1   Gemma labels every word: English spelling or null (prompts.PASS1, 25 words per request)
                                                                                             -> romanize/pass1/*.tsv
  targets   the words pass 1 called English, with up to 3 different example sentences       -> romanize/targets.tsv
  label 2   Gemma relabels them (prompts.PASS2: transliteration only, majority-native veto, 20 words per request)
                                                                                             -> romanize/pass2/*.tsv
  final     lexicon = pass 1 with pass 2's decision for every relabelled word; deterministic word-for-word
            replacement over the manifest; writes the delivered files and the evaluation.

Model: google/gemma-4-31B-it (config.GEMMA), served by vLLM on the job's own GPUs, temperature 0, JSON mode.

Delivered files (written by src.post_asr.package into manifests/<lang>/, anonymized), both sorted by pair_id:
  pipeline_manifest.csv       pair_id, transcript, audio_path, audio_sha256        (the PS columns; transcript romanized)
  pipeline_manifest_full.csv  pair_id, audio_path, audio_sha256, transcript, transcript_before_romanization,
                              gender, district
Evaluation (results/<lang>/romanization.json): on the eval clips, CER / WER of the ASR text against the human text
before and after romanization (PS normalisation: NFC, lowercase, punctuation removed, whitespace collapsed), and the
English words: recall = share of the human text's Latin words that the romanized ASR also has, precision = share of
the romanized ASR's Latin words that the human text has (bag of words per clip). Also 'asr_vs_vaani_devanagari':
the same CER / WER of the raw ASR text against Vaani's Devanagari transcript of the same clips (the PS baseline
cleaning, text.ps_baseline_clean, so English words are in Devanagari on both sides): the ASR error with no script
mismatch. --devanagari-eval adds only this entry to an existing romanization.json.

    python -m src.post_asr.romanize --language Maithili --prepare
    python -m src.post_asr.romanize --language Maithili --label 1 --k 0 --n 64 --base-url http://127.0.0.1:18500/v1
    python -m src.post_asr.romanize --language Maithili --targets
    python -m src.post_asr.romanize --language Maithili --label 2 --k 0 --n 32 --base-url ...
    python -m src.post_asr.romanize --language Maithili --final
    python -m src.post_asr.romanize --language Maithili --devanagari-eval
"""
import argparse
import csv
import glob
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter

import pandas as pd

from include import config as C
from include.fileio import require, sha256_file, write_json
from src.post_asr.prompts import prompt
from include.text import ps_baseline_clean

DEVA_WORD = re.compile(r"[ऀ-ॣॱ-ॿ‌‍]+")     # letters, matras, nukta, virama, ZWJ/ZWNJ; no danda, no digits
LATIN = re.compile(r"[A-Za-z]")
BATCH = {1: C.ROMANIZE_BATCH_PASS1, 2: C.ROMANIZE_BATCH_PASS2}
FULL_COLUMNS = ['pair_id', 'audio_path', 'audio_sha256', 'transcript', 'transcript_before_romanization', 'gender',
                'district']


def norm(text):
    return unicodedata.normalize('NFC', text)


def one_line(text):
    return ' '.join(str(text).split())


def romanize_line(line, lexicon):
    return DEVA_WORD.sub(lambda m: lexicon.get(m.group(0), m.group(0)), norm(line))


def folder(language):
    return C.lang_dir(language) / 'romanize'


def before_path(language):
    return C.lang_dir(language) / 'manifest' / 'pipeline_manifest_before_romanization.csv'


def details_path(language):
    return C.lang_dir(language) / 'manifest' / 'pipeline_manifest_details.csv'


def read(path, **kw):
    require(path, hint='run the earlier step that writes it first (README, "Quick start")')
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kw)


def read_tsv(path):
    require(path, hint='run the earlier romanization step that writes it first')
    return list(csv.DictReader(open(path, encoding='utf-8'), delimiter='\t'))


def write_tsv(path, header, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------------------------- prepare
def prepare(language):
    out = folder(language)
    out.mkdir(parents=True, exist_ok=True)
    m = read(before_path(language))
    details = read(details_path(language), usecols=['pair_id', 'idx', 'text_source'])
    asr = read(C.lang_dir(language) / 'asr.csv', usecols=['idx', 'hypothesis'])
    e = m.merge(details, on='pair_id', validate='1:1').query("text_source == 'human'").merge(asr, on='idx')
    ev = pd.DataFrame({'pair_id': e['pair_id'], 'asr': e['hypothesis'].map(one_line),
                       'human': e['transcript'].map(one_line)})
    ev.to_csv(out / 'eval.csv', index=False)

    # words of the manifest texts AND of the eval clips' ASR texts (which the evaluation romanizes), in that order
    lines = [norm(one_line(t)) for t in m['transcript']] + [norm(t) for t in ev['asr']]
    counts, example = Counter(), {}
    for line in lines:
        for w in DEVA_WORD.findall(line):
            counts[w] += 1
            if w not in example or len(line) < len(example[w]):
                example[w] = line[:300]                      # shortest line = cleanest context
    write_tsv(out / 'vocab.tsv', ['token', 'count', 'example'], [(w, c, example[w]) for w, c in counts.most_common()])
    print(f'{language}: {len(m)} manifest rows, {len(counts)} unique words, {len(e)} eval clips -> {out}')


# ---------------------------------------------------------------------------------------------- label
def call_llm(base_url, text, timeout):
    body = {'model': 'gemma', 'messages': [{'role': 'user', 'content': text}], 'temperature': 0,
            'response_format': {'type': 'json_object'}}
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer local'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())['choices'][0]['message']['content']


def parse_json(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S)
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def label(language, pass_no, k, n, base_url, timeout=900, retries=3):
    """Labels words k, k+n, k+2n, ... of vocab.tsv (pass 1) or targets.tsv (pass 2). Resumable: appends to its own
    part file and skips words already in it; a word the model skipped is retried on the next run."""
    src = folder(language) / ('vocab.tsv' if pass_no == 1 else 'targets.tsv')
    context = 'example' if pass_no == 1 else 'examples'
    rows = read_tsv(src)[k::n]
    out_dir = folder(language) / f'pass{pass_no}'
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f'part_{k:04d}.tsv'
    done = {r['token'] for r in read_tsv(out)} if out.exists() else set()
    # words labelled by ANY earlier client (also of a different split or an earlier vocabulary) are not asked again
    labelled = set(done)
    for p in out_dir.glob('part_*.tsv'):
        if p != out:
            labelled.update(r['token'] for r in read_tsv(p))
    todo = [r for r in rows if r['token'] not in labelled]
    template = prompt(pass_no, language)
    f = open(out, 'a', encoding='utf-8', newline='')
    w = csv.writer(f, delimiter='\t')
    if not done:
        w.writerow(['token', 'latin', 'count'])
    missed, b = 0, BATCH[pass_no]
    for i in range(0, len(todo), b):
        batch = todo[i:i + b]
        items = '\n'.join(f"{r['token']}\t| {r[context]}" for r in batch)
        result = None
        for attempt in range(retries):
            try:
                result = parse_json(call_llm(base_url, template.format(items=items), timeout))
                if result is not None:
                    break
            except (urllib.error.URLError, TimeoutError, KeyError, OSError) as e:
                print(f'  batch {i}: {e} (attempt {attempt + 1})', file=sys.stderr)
                time.sleep(2)
        if result is None:
            missed += len(batch)
            continue
        result = {norm(key): v for key, v in result.items()}
        for r in batch:
            if r['token'] not in result:
                missed += 1
                continue
            v = result[r['token']]
            v = v.strip() if isinstance(v, str) and LATIN.search(v) else ''      # null / no Latin -> Devanagari
            w.writerow([r['token'], v, r['count']])
        f.flush()
        print(f'  {min(i + b, len(todo))}/{len(todo)}', flush=True)
    f.close()
    print(f'{language} pass {pass_no} part {k}/{n}: {len(rows)} words, {missed} missed -> {out}')
    return missed


def merge_pass(language, pass_no):
    parts = sorted(glob.glob(str(folder(language) / f'pass{pass_no}' / 'part_*.tsv')))
    if not parts:
        raise SystemExit(f'no pass {pass_no} parts in {folder(language)}')
    return pd.concat([read(p, sep='\t') for p in parts]).drop_duplicates('token')


def lexicon_of(df):
    return {norm(t): l.strip() for t, l in zip(df['token'], df['latin']) if l.strip()}


# ---------------------------------------------------------------------------------------------- targets
def targets(language):
    """lexicon_pass1.tsv (all pass-1 labels) and targets.tsv: the pass-1 English words with up to 3 different example
    sentences (the shortest distinct lines containing the word, from the manifest and the eval ASR texts, cut to
    200 characters), most frequent first."""
    out = folder(language)
    p1 = merge_pass(language, 1)
    vocab = read(out / 'vocab.tsv', sep='\t')
    p1.to_csv(out / 'lexicon_pass1.tsv', sep='\t', index=False)
    eng = {norm(r.token): r for r in p1.itertuples() if r.latin.strip()}
    examples = {w: [] for w in eng}
    lines = [one_line(t) for t in read(before_path(language))['transcript']] + list(read(out / 'eval.csv')['asr'])
    for line in lines:
        line = norm(line.strip())[:200]
        for w in set(DEVA_WORD.findall(line)):
            if w in examples:
                ex = examples[w]
                if line not in ex:
                    ex.append(line)
                    ex.sort(key=len)
                    del ex[3:]
    order = sorted(eng.items(), key=lambda kv: -int(kv[1].count))
    write_tsv(out / 'targets.tsv', ['token', 'count', 'examples'],
              [(w, r.count, ' || '.join(examples[w])) for w, r in order])
    print(f'{language}: pass 1 labelled {len(p1)} of {len(vocab)} words ({len(vocab) - len(p1)} skipped by the '
          f'model), {len(eng)} English -> targets.tsv')


# ---------------------------------------------------------------------------------------------- final
def ps_norm(text):
    text = unicodedata.normalize('NFC', str(text)).lower()
    text = ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text)
    return re.sub(r'\s+', ' ', text).strip()


def latin_words(text):
    return Counter(w for w in ps_norm(text).split() if re.fullmatch(r'[a-z]+', w))


def score(hyps, refs):
    from rapidfuzz.distance import Levenshtein
    ce = cc = we = wc = hit = n_ref = n_hyp = 0
    for h, r in zip(hyps, refs):
        hn, rn = ps_norm(h), ps_norm(r)
        ce += Levenshtein.distance(hn, rn); cc += len(rn)
        we += Levenshtein.distance(hn.split(), rn.split()); wc += len(rn.split())
        a, b = latin_words(h), latin_words(r)
        hit += sum((a & b).values()); n_ref += sum(b.values()); n_hyp += sum(a.values())
    return {'CER': ce / cc, 'WER': we / wc, 'english_recall': hit / max(n_ref, 1),
            'english_precision': hit / max(n_hyp, 1), 'latin_words_out': n_hyp, 'latin_words_human': n_ref}


def devanagari_eval(language):
    """CER / WER of the raw ASR text against Vaani's own Devanagari transcript (ps_baseline_clean: English words
    stay in Devanagari) on the romanization eval clips. Clips whose Devanagari transcript is empty are left out."""
    e = read(folder(language) / 'eval.csv')
    details = read(details_path(language), usecols=['pair_id', 'idx'])
    audio = read(C.lang_dir(language) / 'audio.csv', usecols=['idx', 'transcript'])
    e = e.merge(details, on='pair_id', how='left', validate='1:1').merge(audio, on='idx', how='left', validate='m:1')
    if e['transcript'].isna().any():
        raise SystemExit('eval clips without a Vaani transcript')
    e['vaani_devanagari'] = e['transcript'].map(lambda t: ps_baseline_clean(t))
    kept = e[e['vaani_devanagari'].notna()]
    s = score(kept['asr'], kept['vaani_devanagari'].map(one_line))
    return {'clips': len(kept), 'clips_left_out_empty': int(len(e) - len(kept)), 'CER': s['CER'], 'WER': s['WER']}


def shipped_lexicon(language):
    return C.ROMANIZATION_LEXICONS / f'{language.lower()}_lexicon.tsv'


def final(language):
    """Lexicon (pass 1 + pass 2 labels, or, without them, the shipped weights/romanization lexicon) -> romanized
    pipeline table in the work folder (src.post_asr.package turns it into the delivered files) + the evaluation.
    A rebuilt lexicon goes to <work>/romanize/lexicon.tsv only; weights/romanization/ is read, never written."""
    out = folder(language)
    if (out / 'lexicon_pass1.tsv').exists():
        lex = lexicon_of(read(out / 'lexicon_pass1.tsv', sep='\t'))
        n_pass1 = len(lex)
        p2 = merge_pass(language, 2)
        n_targets, n_p2 = len(read(out / 'targets.tsv', sep='\t')), len(p2)
        for t, l in zip(p2['token'], p2['latin']):
            t, l = norm(t), l.strip()
            if l:
                lex[t] = l
            else:
                lex.pop(t, None)
        # Work folder only. The shipped weights/romanization lexicon is frozen (freeze.txt) and is never written here.
        write_tsv(out / 'lexicon.tsv', ['token', 'latin'], sorted(lex.items()))
    else:                                          # no Gemma labels here: apply the shipped lexicon (no GPU needed)
        lex = lexicon_of(read(shipped_lexicon(language), sep='\t'))
        n_pass1 = n_targets = n_p2 = None

    m = read(before_path(language))
    m['transcript_before_romanization'] = m['transcript']
    m['transcript'] = m['transcript_before_romanization'].map(lambda s: romanize_line(s, lex))
    audio = read(C.lang_dir(language) / 'audio.csv', usecols=['idx', 'gender', 'district'])
    details = read(details_path(language), usecols=['pair_id', 'idx'])
    m = m.merge(details, on='pair_id', how='left', validate='1:1').merge(audio, on='idx', how='left', validate='m:1')
    if m['idx'].isna().any() or m['idx'].eq('').any():
        raise SystemExit('manifest rows without a details row')
    m = m.sort_values('pair_id')
    m[FULL_COLUMNS].to_csv(before_path(language).parent / 'pipeline_manifest_romanized.csv', index=False)

    e = read(out / 'eval.csv')
    res = {'language': language, 'model': f"google/gemma-4-31B-it @ {C.GEMMA['revision']}",
           'lexicon': {'vocab_words': len(read(out / 'vocab.tsv', sep='\t')), 'pass1_english': n_pass1,
                       'pass2_targets': n_targets, 'pass2_labelled': n_p2, 'final_english': len(lex)},
           'eval_clips': len(e),
           'before_romanization': score(e['asr'], e['human']),
           'after_romanization': score([romanize_line(a, lex) for a in e['asr']], e['human']),
           'asr_vs_vaani_devanagari': devanagari_eval(language),
           'manifest': {'rows': len(m),
                        'rows_changed': int((m['transcript'] != m['transcript_before_romanization']).sum())}}
    res_dir = C.FINAL / 'results' / language.lower()
    res_dir.mkdir(parents=True, exist_ok=True)
    write_json(res_dir / 'romanization.json', res)
    c = Counter(w for t in m['transcript_before_romanization'] for w in DEVA_WORD.findall(norm(t)) if w in lex)
    pd.DataFrame([(w, lex[w], n) for w, n in c.most_common(300)],
                 columns=['devanagari', 'latin', 'count_in_manifest']).to_csv(res_dir / 'romanization_top_words.csv',
                                                                             index=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare', action='store_true')
    g.add_argument('--label', type=int, choices=[1, 2])
    g.add_argument('--targets', action='store_true')
    g.add_argument('--final', action='store_true')
    g.add_argument('--devanagari-eval', action='store_true',
                   help='add asr_vs_vaani_devanagari to an existing results/<lang>/romanization.json')
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--base-url')
    a = p.parse_args()
    if a.label and not a.base_url:
        p.error('--label needs --base-url (the OpenAI-compatible server running Gemma)')
    if not 0 <= a.k < a.n:
        p.error(f'need 0 <= --k < --n, got --k {a.k} --n {a.n}')
    if a.devanagari_eval:
        path = C.FINAL / 'results' / a.language.lower() / 'romanization.json'
        require(path, hint='run src.post_asr.romanize --final first')
        res = json.loads(path.read_text())
        res['asr_vs_vaani_devanagari'] = devanagari_eval(a.language)
        write_json(path, res)
        print(a.language, json.dumps(res['asr_vs_vaani_devanagari']))
    elif a.prepare:
        prepare(a.language)
    elif a.label:
        label(a.language, a.label, a.k, a.n, a.base_url)
    elif a.targets:
        targets(a.language)
    else:
        final(a.language)


if __name__ == '__main__':
    main()
