"""Measurements of three Part 2 optional directions ("Room to go further"), automatic measures only (no listening).

    python -m src.evaluation.optional_claims items   --v4b ITEMS_V4B.csv --out DIR
    python -m src.evaluation.optional_claims measure --items ITEMS.csv --system NAME=PATH [...] --out DIR \
                                                     --what delivery|conversational [--part J --parts N]
    python -m src.evaluation.optional_claims report  --scores DIR [--scores DIR2 ...] [--out <P2_RESULTS_DIR>/optional]

items: from the v4b evaluation items CSV (enrollment, enroll_lang, text, lang, key; 12 enrollees) writes
  <P2_RESULTS_DIR>/optional/sentences.csv  claim 2: 40 Hindi + 40 Tamil pitch-only question pairs (same words, '.' vs '?') and
                                   20 + 20 sentences with particles / fillers (src/evaluation/optional_sentences.py);
                                   enrollees round-robin (hi f, ta f, en f, hi m, ta m, en m, ...), both forms of a
                                   pair with the same enrollee
  DIR/c2_final_<J>.csv (one per enrollee), DIR/c2_zs_<J>.csv (4)   claim 2 generation shards (inference CLI CSVs)
  DIR/c3_<J>.csv                   claim 3 shards: 20 v4b items per target language (hi, ta, en; PS Appendix A
                                   selection, seed 0, key "optional_pace"), grouped by language and enrollee
  DIR/score_c{1,2,3}.csv           part2_score measure inputs (item_id, lang, text, enrollment, reference)
  (claim 1 = the 240 Hindi and Tamil v4b items, no new generation)
measure: the FINAL Part 4 evaluator's optional-direction tools, run unchanged from P2_PART4_CODE (default ../part4):
  delivery        python -m delivery.score (Hindi / Tamil: articulation rate, final pitch rise, ends_high) with
                  P2_PART4_DELIVERY_PYTHON, plus delivery.core.pace's active-speech seconds for every item (also
                  English, where the evaluator has no syllable counter: the pace ratio of the SAME text at two
                  speeds is the inverse ratio of active-speech seconds)
  conversational  conversational/predict.py (P(conversational), and the words-blind `delivery` model) with
                  P2_PART4_PYTHON (Hindi / Tamil)
  -> DIR/parts/<what>_<name>_<J>of<N>.csv (item_id, source, measures)
  CER (whisper-large-v3, PS normalisation) and WavLM-SV cosine to the original enrollment come from
  src.evaluation.part2_score measure --no-real with the same --items / --system into the same DIR.
report: per-item tables <P2_RESULTS_DIR>/optional/per_item_c{1,2,3}.csv and tables.md there (REPORT.md is written by hand from it). 95 % CIs: PS Appendix
  A item bootstrap (src.evaluation.bootstrap.ps_bootstrap, 1,000 replicates, seed P2_BOOTSTRAP_SEED = 0); a paired
  comparison bootstraps the per-item differences.
  System names expected by report: claim 1 c1_final, c1_pre_conv, c1_zero_shot (+ c1_final_research if scored);
  claim 2 c2_final, c2_zero_shot; claim 3 c3_s0.8, c3_s1.0, c3_s1.25.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from include import config as C  # noqa: E402
from include.text import safe  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.bootstrap import ps_bootstrap, ps_select  # noqa: E402

PART4 = Path(os.environ.get('P2_PART4_CODE') or C.FINAL.parent / 'part4')
LANG4 = {'hi': 'Hindi', 'ta': 'Tamil'}
RESULTS = S.RESULTS_DIR / 'optional'
SPEEDS = ('0.8', '1.0', '1.25')
GEN_COLS = ['enrollment', 'enroll_lang', 'text', 'lang', 'key']
SCORE_COLS = ['item_id', 'lang', 'text', 'enrollment', 'reference']


def read(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def write(path, rows, cols):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def score_rows(rows, key='key'):
    return [{'item_id': r[key], 'lang': r['lang'], 'text': r['text'], 'enrollment': r['enrollment'],
             'reference': r['enrollment']} for r in rows]


# ------------------------------------------------------------------------------------------------ items
def enrollee_order(v4b):
    """The 12 enrollees interleaved: (hi, ta, en) x (f, m) x 2; gender from the file name (<lang>_<f|m>_...)."""
    enr = OrderedDict()
    for r in v4b:
        enr.setdefault(r['enrollment'], r['enroll_lang'])
    by = defaultdict(list)
    for e, l in enr.items():
        by[(l, Path(e).name.split('_')[1])].append(e)
    order = [by[(l, g)][i] for i in range(2) for g in ('f', 'm') for l in ('hi', 'ta', 'en') if len(by[(l, g)]) > i]
    return order, enr


def stage_items(a):
    from src.evaluation.optional_sentences import HI_PAIRS, HI_PARTICLES, TA_PAIRS, TA_PARTICLES
    v4b = read(a.v4b)
    order, enr = enrollee_order(v4b)
    out = Path(a.out)
    sent = []
    for lang, pairs, parts in (('hi', HI_PAIRS, HI_PARTICLES), ('ta', TA_PAIRS, TA_PARTICLES)):
        for i, t in enumerate(pairs, 1):
            for form, mark in (('statement', '.'), ('question', '?')):
                sent.append({'sentence_id': f'{lang}_p{i:02d}_{form[0]}', 'lang': lang, 'set': 'pitch_question',
                             'pair_id': f'{lang}_p{i:02d}', 'form': form, 'text': t + mark, 'slot': i - 1})
        for i, t in enumerate(parts, 1):
            sent.append({'sentence_id': f'{lang}_x{i:02d}', 'lang': lang, 'set': 'particle', 'pair_id': '',
                         'form': 'particle', 'text': t, 'slot': len(pairs) + i - 1})
    for s in sent:
        e = order[s['slot'] % len(order)]
        s.update(enrollee=Path(e).stem, enrollment=e, enroll_lang=enr[e], key=s['sentence_id'])
    write(Path(a.results) / 'sentences.csv', sent,
          ['sentence_id', 'lang', 'set', 'pair_id', 'form', 'text', 'enrollee', 'enroll_lang'])
    for j, e in enumerate(order):
        write(out / f'c2_final_{j}.csv', [s for s in sent if s['enrollment'] == e], GEN_COLS)
    for j in range(4):
        write(out / f'c2_zs_{j}.csv', [s for s in sent if order.index(s['enrollment']) % 4 == j], GEN_COLS)
    write(out / 'score_c2.csv', score_rows(sent), SCORE_COLS)
    sel = []
    for lang in ('hi', 'ta', 'en'):
        rows = {r['key']: r for r in v4b if r['lang'] == lang}
        sel += [rows[k] for k in ps_select(list(rows), 'optional_pace', 20, seed=0)]
    groups = defaultdict(list)
    for r in sel:
        groups[(r['lang'], order.index(r['enrollment']) % 3)].append(r)
    for j, (_, rows) in enumerate(sorted(groups.items())):
        write(out / f'c3_{j}.csv', rows, GEN_COLS)
    write(out / 'score_c3.csv', score_rows(sel), SCORE_COLS)
    write(out / 'score_c1.csv', score_rows([r for r in v4b if r['lang'] in LANG4]), SCORE_COLS)
    print(f'sentences {len(sent)} -> {Path(a.results) / "sentences.csv"}; claim 2 shards {len(order)} + 4; '
          f'claim 3 items {len(sel)} in {len(groups)} shards; claim 1 items '
          f'{sum(r["lang"] in LANG4 for r in v4b)}; -> {out}')


# ------------------------------------------------------------------------------------------------ measure
_ACTIVE = r'''
import csv, sys
import soundfile as sf
from delivery.core import pace
from delivery.score import mono16
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
with open(sys.argv[2], 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(['clip_id', 'active_s', 'span_s', 'pauses'])
    for r in rows:
        y, sr = mono16(r['audio_path'])
        p = pace(y, sr, r['text'], 'Hindi')
        w.writerow([r['clip_id'], p['active_s'], p['span_s'], p['pauses']])
'''


def run(cmd, cwd, log):
    env = dict(os.environ, PYTHONPATH=str(PART4), PYTHONUTF8='1', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    t0 = time.time()
    with open(log, 'w') as f:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    print(f'  {" ".join(map(str, cmd[:3]))} ... exit {r.returncode} in {time.time() - t0:.0f} s (log {log})', flush=True)
    if r.returncode:
        print(open(log).read()[-3000:])
        raise SystemExit(f'FAIL: {cmd}')


def stage_measure(a):
    from src.evaluation.part2_score import output_paths, parse_systems, read_items
    items = read_items(a.items)[a.part::a.parts]
    systems = parse_systems(a.system)
    out = Path(a.out) / 'parts'
    tmp = Path(a.out) / 'tmp_p4' / f'{a.what}_{a.part}of{a.parts}'
    tmp.mkdir(parents=True, exist_ok=True)
    py_del = os.environ.get('P2_PART4_DELIVERY_PYTHON') or sys.executable
    py_p4 = os.environ.get('P2_PART4_PYTHON') or sys.executable
    for name, spec in systems.items():
        paths = output_paths(spec, items)
        man = [{'item_id': it['item_id'], 'clip_id': safe(f"{it['item_id']}__{name}"), 'audio_path': paths[it['item_id']],
                'lang': it['lang'], 'language': LANG4.get(it['lang'], ''), 'text': it['text']} for it in items]
        miss = [m['audio_path'] for m in man if not Path(m['audio_path']).exists()]
        if miss:
            raise SystemExit(f'{name}: {len(miss)} outputs missing, e.g. {miss[0]}')
        ids = {m['clip_id']: m for m in man}
        t = tmp / safe(name)
        t.mkdir(exist_ok=True)
        res = {m['clip_id']: {'item_id': m['item_id'], 'source': name, 'lang': m['lang']} for m in man}
        p4 = [m for m in man if m['language']]
        if a.what == 'delivery':
            write(t / 'manifest_all.csv', man, ['clip_id', 'audio_path', 'language', 'text'])
            run([py_del, '-c', _ACTIVE, t / 'manifest_all.csv', t / 'active.csv'], PART4, t / 'active.log')
            for r in read(t / 'active.csv'):
                res[r['clip_id']].update({k: r[k] for k in ('active_s', 'span_s', 'pauses')})
            if p4:
                write(t / 'manifest.csv', p4, ['clip_id', 'audio_path', 'language', 'text'])
                run([py_del, '-m', 'delivery.score', '--input_manifest', t / 'manifest.csv', '--output', t / 'delivery.csv'],
                    PART4, t / 'delivery.log')
                for r in read(t / 'delivery.csv'):
                    res[r['clip_id']].update({k: r.get(k, '') for k in ('articulation_rate', 'pace_label', 'final_rise_st',
                                                                        'ends_high', 'question_expected', 'prosody_ok', 'note')})
        else:
            if p4:
                write(t / 'manifest_conv.csv', [{**m, 'language': m['lang']} for m in p4],
                      ['clip_id', 'audio_path', 'language', 'text'])
                run([py_p4, 'predict.py', '--manifest', t / 'manifest_conv.csv', '--out', t / 'conversational.csv'],
                    PART4 / 'conversational', t / 'conversational.log')
                for r in read(t / 'conversational.csv'):
                    res[r['clip_id']].update({'conv_wpm': r.get('wpm', ''), 'conversational': r.get('conversational', ''),
                                              'conv_delivery': r.get('delivery', '')})
        rows = [res[c] for c in ids]
        cols = list(dict.fromkeys(k for r in rows for k in r))
        write(out / f'{a.what}_{safe(name)}_{a.part}of{a.parts}.csv', rows, cols)
        print(f'{a.what} {name}: {len(rows)} items -> {out}')


# ------------------------------------------------------------------------------------------------ report
def load(scores):
    """{source: {item_id: {column: value}}} from every part file of the score folders (part2_score: <source>_JofN.csv;
    ours: <what>_<source>_JofN.csv)."""
    import pandas as pd
    data = defaultdict(lambda: defaultdict(dict))
    for f in sorted(f for d in scores for f in (Path(d) / 'parts').glob('*.csv')):
        d = pd.read_csv(f, keep_default_na=False, na_values=[''])
        if 'source' not in d:
            continue
        for r in d.to_dict('records'):
            if r.get('missing') == 1:
                continue
            for k, v in r.items():
                if k in ('source', 'item_id', 'path', 'error'):
                    continue
                if k not in data[r['source']][r['item_id']] or pd.notna(v):
                    data[r['source']][r['item_id']][k] = v
    return data


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v


def vals(data, src, col, keys):
    return {k: num(data[src][k].get(col)) for k in keys if k in data[src] and not np.isnan(num(data[src][k].get(col)))}


def fmt(m, lo, hi, nd=3, sign=False):
    if np.isnan(m):
        return '-'
    f = f'{{:{"+" if sign else ""}.{nd}f}}'
    return f'{f.format(m)} [{f.format(lo)}, {f.format(hi)}]'


def boot(v, key):
    return ps_bootstrap(v, key, seed=S.BOOT_SEED)


def paired(a_, b_, key):
    ks = sorted(set(a_) & set(b_))
    return boot({k: a_[k] - b_[k] for k in ks}, key)


def stage_report(a):
    import pandas as pd
    data = load(a.scores)
    res = Path(a.out)
    res.mkdir(parents=True, exist_ok=True)
    L = ['# Part 2 optional directions: automatic measurements', '',
         f'Made {time.strftime("%Y-%m-%d %H:%M")} by `python -m src.evaluation.optional_claims report`. '
         '**Every number here is an automatic measure; no human listening test was run.** Each cell: mean '
         '[95 % CI], PS Appendix A item bootstrap (1,000 replicates, seed '
         f'{S.BOOT_SEED}); a paired difference is the bootstrap of the per-item differences over the items both '
         'sides have; n = items. CER: openai/whisper-large-v3 with the language forced, PS normalisation (lower is '
         'better). Speaker similarity: microsoft/wavlm-base-plus-sv cosine to the ORIGINAL enrollment clip. Part 4 '
         'tools: the final Part 4 evaluator\'s optional-direction modules (delivery, conversational), run unchanged.', '']
    # ---------------------------------------------------------------- claim 1
    c1 = [s for s in ('c1_final', 'c1_pre_conv', 'c1_zero_shot', 'c1_final_research') if s in data]
    names1 = {'c1_final': 'final system (the shipped round-2 GOP-loss adapter)', 'c1_pre_conv':
              'same pipeline, an adapter from before a conversational-training round', 'c1_zero_shot': 'zero-shot baseline',
              'c1_final_research': 'final system, research-code run of the same model (cross-check)'}
    if c1:
        L += ['## Claim 1: conversational from narration', '',
              'Items: the Hindi- and Tamil-target items of the 720-item v4b evaluation set (12 enrollees x 10 sentences '
              'per target language), existing outputs (no new generation). Measure: Part 4 `conversational` = calibrated '
              'P(conversational) (read vs extempore classifier on full audio + word timing; 50/50 prior) and its words-blind '
              '`delivery` variant (audio low-passed at 400 Hz). Empty for clips with fewer than 4 words.', '',
              'Systems: ' + '; '.join(f'`{s}` = {names1[s]}' for s in c1), '']
        rows = []
        for col, label, nd in (('conversational', 'P(conversational)', 3), ('conv_delivery', 'words-blind P(conversational)', 3),
                               ('conv_wpm', 'words per minute (conversational tool)', 1),
                               ('cer', 'CER', 3), ('sim', 'WavLM-SV cosine', 3)):
            L += [f'### {label}', '', '| lang | system | n | mean [95 % CI] | final - this system, paired [95 % CI] (n) | '
                  'this system - pre-conversational, paired [95 % CI] (n) |', '|---|---|---|---|---|---|']
            for lang in ('hi', 'ta'):
                for s in c1:
                    keys = [k for k, r in data[s].items() if r.get('lang') == lang]
                    v = vals(data, s, col, keys)
                    m, lo, hi, n = boot(v, f'optional_c1|{col}|{lang}')
                    d = '-'
                    if s != 'c1_final' and 'c1_final' in data:
                        f_ = vals(data, 'c1_final', col, keys)
                        dm, dl, dh, dn = paired(f_, v, f'optional_c1|{col}|{lang}|diff')
                        d = f'{fmt(dm, dl, dh, nd, True)} ({dn})'
                    e = '-'
                    if s in ('c1_final', 'c1_final_research') and 'c1_pre_conv' in data:
                        p_ = vals(data, 'c1_pre_conv', col, keys)
                        em, el, eh, en_ = paired(v, p_, f'optional_c1|{col}|{lang}|diff_pre')
                        e = f'{fmt(em, el, eh, nd, True)} ({en_})'
                    L.append(f'| {lang} | {s} | {n} | {fmt(m, lo, hi, nd)} | {d} | {e} |')
                    rows += [{'lang': lang, 'system': s, 'measure': col, 'n': n, 'mean': m, 'ci_lo': lo, 'ci_hi': hi}]
            L.append('')
        per = [{'source': s, 'item_id': k, **r} for s in c1 for k, r in data[s].items()]
        pd.DataFrame(per).to_csv(res / 'per_item_c1.csv', index=False)
    # ---------------------------------------------------------------- claim 2
    if 'c2_final' in data:
        sent = {r['sentence_id']: r for r in read(res / 'sentences.csv')}
        L += ['## Claim 2: pitch-only questions, particles and fillers', '',
              'Items: results/optional/sentences.csv (hand-written for this measurement): 40 Hindi + 40 Tamil pairs of the '
              'same words as a statement (".") and a question ("?") with no question word, and 20 + 20 sentences with '
              'particles / fillers (Hindi na, ji, haan ji, accha; Tamil -nga, sari, aamaa, appadiyaa, aiyo). One output per '
              'sentence; enrollees (the 12 v4b enrollees: 4 Hindi, 4 Tamil, 4 English) assigned round-robin, both forms '
              'of a pair with the same enrollee. Systems: `c2_final` = the final system; `c2_zero_shot` = the zero-shot '
              'baseline.', '',
              'Question marking: Part 4 delivery `ends_high` (final pitch rise above the evaluator\'s per-language '
              'threshold, 0.81 st Hindi / 0.96 st Tamil) and `final_rise_st` (median F0 of the last 0.2 s of voicing minus '
              'the 10th percentile of the 0.5 s before, semitones). The evaluator validates this as a moderate signal '
              '(AUC 0.74 Hindi / 0.87 Tamil for a +6 st rise; 40 % / 22 % of real statements flagged as rising).', '']
        L += ['| lang | system | rise rate on "?" | rise rate on "." | paired "?" - "." (pairs) | mean rise "?" - "." (st) |',
              '|---|---|---|---|---|---|']
        dd = {}
        for lang in ('hi', 'ta'):
            pairs = sorted({s['pair_id'] for s in sent.values() if s['lang'] == lang and s['pair_id']})
            for sysn in ('c2_final', 'c2_zero_shot'):
                q = vals(data, sysn, 'ends_high', [f'{p}_q' for p in pairs])
                st = vals(data, sysn, 'ends_high', [f'{p}_s' for p in pairs])
                qk = {k[:-2]: v for k, v in q.items()}
                sk = {k[:-2]: v for k, v in st.items()}
                mq = boot(qk, f'optional_c2|ends_high_q|{lang}')
                ms = boot(sk, f'optional_c2|ends_high_s|{lang}')
                dp = paired(qk, sk, f'optional_c2|ends_high_diff|{lang}')
                rq = {k[:-2]: v for k, v in vals(data, sysn, 'final_rise_st', [f'{p}_q' for p in pairs]).items()}
                rs = {k[:-2]: v for k, v in vals(data, sysn, 'final_rise_st', [f'{p}_s' for p in pairs]).items()}
                dr = paired(rq, rs, f'optional_c2|rise_diff|{lang}')
                dd[(lang, sysn)] = ({k: qk[k] - sk[k] for k in set(qk) & set(sk)}, {k: rq[k] - rs[k] for k in set(rq) & set(rs)})
                L.append(f'| {lang} | {sysn} | {fmt(*mq[:3])} (n {mq[3]}) | {fmt(*ms[:3])} (n {ms[3]}) | '
                         f'{fmt(*dp[:3], sign=True)} ({dp[3]}) | {fmt(*dr[:3], nd=2, sign=True)} ({dr[3]}) |')
        L += ['', 'Final minus zero-shot baseline, difference of the paired question-statement differences over the same pairs:', '',
              '| lang | rise-rate difference | rise (st) difference |', '|---|---|---|']
        for lang in ('hi', 'ta'):
            (a1, b1), (a0, b0) = dd[(lang, 'c2_final')], dd[(lang, 'c2_zero_shot')]
            x = paired(a1, a0, f'optional_c2|dd_rate|{lang}')
            y = paired(b1, b0, f'optional_c2|dd_rise|{lang}')
            L.append(f'| {lang} | {fmt(*x[:3], sign=True)} ({x[3]}) | {fmt(*y[:3], nd=2, sign=True)} ({y[3]}) |')
        L += ['', '### Intelligibility and speaker similarity on the claim 2 sentences', '',
              '| lang | subset | measure | final | zero-shot | final - zero-shot, paired |', '|---|---|---|---|---|---|']
        for lang in ('hi', 'ta'):
            for sub, pred in (('statements', lambda s: s['form'] == 'statement'), ('questions', lambda s: s['form'] == 'question'),
                              ('particles / fillers', lambda s: s['form'] == 'particle'), ('all', lambda s: True)):
                keys = [k for k, s in sent.items() if s['lang'] == lang and pred(s)]
                for col in ('cer', 'sim'):
                    f_ = vals(data, 'c2_final', col, keys)
                    z_ = vals(data, 'c2_zero_shot', col, keys)
                    mf, mz = boot(f_, f'optional_c2|{col}|{lang}|{sub}'), boot(z_, f'optional_c2|{col}|{lang}|{sub}')
                    dp = paired(f_, z_, f'optional_c2|{col}|{lang}|{sub}|diff')
                    L.append(f'| {lang} | {sub} | {col} | {fmt(*mf[:3])} (n {mf[3]}) | {fmt(*mz[:3])} (n {mz[3]}) | '
                             f'{fmt(*dp[:3], sign=True)} ({dp[3]}) |')
        L.append('')
        per = [{'source': s, 'item_id': k, **{c: sent.get(k, {}).get(c, '') for c in ('set', 'form', 'pair_id', 'enrollee')}, **r}
               for s in ('c2_final', 'c2_zero_shot') if s in data for k, r in data[s].items()]
        pd.DataFrame(per).to_csv(res / 'per_item_c2.csv', index=False)
    # ---------------------------------------------------------------- claim 3
    sp = [s for s in SPEEDS if f'c3_s{s}' in data]
    if '1.0' in sp:
        base = f'c3_s1.0'
        L += ['## Claim 3: pace control (`--speed`)', '',
              'Items: 20 v4b items per target language (Hindi, Tamil, English; PS Appendix A selection with seed 0), '
              'generated by the final system at --speed 0.8, 1.0 (the evaluated system) and 1.25; same keys, so the same '
              'seeds. Pace: Part 4 delivery articulation rate (syllables per second of active speech, Hindi / Tamil). The '
              'pace ratio vs 1.0 is per item active-speech seconds at 1.0 / active-speech seconds at the speed (the same '
              'text, so it equals the articulation-rate ratio; available for English too, where the evaluator has no '
              'syllable counter). Pace label vs native read speech (Hindi p10/p90 4.65/7.40, Tamil 4.40/7.23 syl/s).', '',
              '| lang | speed | n | articulation rate (syl/s) | pace ratio vs 1.0 | share labelled slow / normal / fast | CER | '
              'CER - 1.0 (paired) | WavLM-SV | WavLM-SV - 1.0 (paired) |', '|---|---|---|---|---|---|---|---|---|---|']
        for lang in ('hi', 'ta', 'en'):
            for s in sp:
                src = f'c3_s{s}'
                keys = [k for k, r in data[src].items() if r.get('lang') == lang]
                ar = boot(vals(data, src, 'articulation_rate', keys), f'optional_c3|ar|{lang}|{s}')
                a1, a0 = vals(data, src, 'active_s', keys), vals(data, base, 'active_s', keys)
                ratio = boot({k: a0[k] / a1[k] for k in set(a1) & set(a0) if a1[k] > 0}, f'optional_c3|ratio|{lang}')
                labs = [data[src][k].get('pace_label') for k in keys if isinstance(data[src][k].get('pace_label'), str)]
                lab = ' / '.join(f'{labs.count(x) / len(labs):.2f}' for x in ('slow', 'normal', 'fast')) if labs else '-'
                cells = []
                for col in ('cer', 'sim'):
                    v, v0 = vals(data, src, col, keys), vals(data, base, col, keys)
                    m = boot(v, f'optional_c3|{col}|{lang}|{s}')
                    d = paired(v, v0, f'optional_c3|{col}|{lang}|diff') if s != '1.0' else (np.nan,) * 4
                    cells += [fmt(*m[:3]), fmt(*d[:3], sign=True)]
                L.append(f'| {lang} | {s} | {len(keys)} | {fmt(*ar[:3], nd=2)} | {fmt(*ratio[:3])} | {lab} | ' + ' | '.join(cells) + ' |')
        L.append('')
        per = [{'source': f'c3_s{s}', 'speed': s, 'item_id': k, **r} for s in sp for k, r in data[f'c3_s{s}'].items()]
        pd.DataFrame(per).to_csv(res / 'per_item_c3.csv', index=False)
    (res / 'tables.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['items', 'measure', 'report'])
    ap.add_argument('--v4b', help='items: the v4b evaluation items CSV (enrollment, enroll_lang, text, lang, key)')
    ap.add_argument('--out', help='items: folder of the generation / scoring CSVs; measure: scores folder; '
                                  'report: results folder (default <P2_RESULTS_DIR>/optional)')
    ap.add_argument('--results', default=str(RESULTS), help='items: where sentences.csv goes')
    ap.add_argument('--items')
    ap.add_argument('--system', action='append', default=[])
    ap.add_argument('--what', choices=['delivery', 'conversational'])
    ap.add_argument('--scores', action='append', default=[], help='report: score folder(s)')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    a = ap.parse_args()
    if a.stage == 'items':
        stage_items(a)
    elif a.stage == 'measure':
        stage_measure(a)
    else:
        a.out = a.out or str(RESULTS)
        stage_report(a)


if __name__ == '__main__':
    main()
