"""Part 2 outputs scored by the team's Part 4 evaluator (Hindi and Tamil items), every measure it offers.

The Part 4 evaluator is run UNCHANGED, through its own command-line tools, as one subprocess per measure:

  measure            Part 4 command                                                    value
  nat_e31_raw        naturalness.score --model e31_raw                 (headline)      predicted MOS 1-5
  nat_e52            naturalness.score --model e52 --aux_cache         (supplementary) predicted MOS 1-5
  spk_campp_ecapa    speaker_similarity.score --method campp_ecapa     (+ explanations: p_same, verdict)  AS-norm score
  pron               pronunciation.score       (Hindi: IndicConformer option C; Tamil: P6, the default)   [0, 1]
  pron_ta_optionc    pronunciation.score --tamil_method optionc        (Tamil rows only)                   [0, 1]
  base_nat_utmos     naturalness.score --model utmos                   (declared baseline: UTMOS22 strong) MOS 1-5
  base_spk_wavlm_sv  speaker_similarity.score --method wavlm_sv        (declared baseline: WavLM-SV cosine)
  base_pron_icgop    baselines.pron_indicconformer_gop                 (declared baseline: IndicConformer GOP mean)
  delivery           delivery.score            (optional direction: syllables / s of speech, final pitch rise)
  conversational     conversational/predict.py (optional direction: calibrated P(conversational), P(delivery))

The three baselines are the commands the Part 4 baseline runner (scoring.run_part4_baseline) runs, called one by one so
that a slice can be resumed per measure. Speaker-similarity reference = the item's ORIGINAL enrollment clip.
Pronunciation runs on CPU (the Part 4 frozen setting); speaker similarity and conversational use the GPU when present.
E52's optional UTMOSv2 input is given through --aux_cache from the item's UTMOSv2 score (src.evaluation.asr.UTMOS:
fusion_stage3 fold 0 on the original audio, the `utmos` column of the Part 2 evaluation), so E52 never substitutes it.
Naturalness values are PREDICTED MOS from automatic models, not human MOS.

Steps (python -m src.evaluation.part4_metrics STEP ...; scripts/run_evaluation.sh part4 wraps them):
  cache                                 optional, for machines without internet: a Hugging Face cache of symlinks to
                                        the local model folders under P2_MODELS_DIR at the pinned revisions
                                        (PART4_MODELS), the UTMOS22 checkpoint in the torch-hub folder, and the
                                        IndicConformer tokenizers in the Part 4 code's own tokenizer cache
  prep    --system NAME --items CSV [--audio-dir DIR]
                                        items CSV: key, lang (or tgt), text, enrollment (or enroll), and path (or
                                        DIR/<safe(key)>.wav); optional utmos. Hindi / Tamil rows -> <work>/NAME/items.csv
  utmos   --system NAME                 GPU: UTMOSv2 for rows without a utmos value
  score   --system NAME --part J --parts NJ [--measures a,b]
                                        GPU: every measure on slice J of NJ (items at positions J, J+NJ, ...);
                                        a measure whose CSV already covers the slice is skipped
  merge   --system NAME                 slices -> <results>/NAME/per_item.csv (key + scores: no audio paths or text)
  report  --systems a,b,c --refs a,b [--headline SYS:REF]
                                        <results>/SUMMARY.md + summary.csv: per system x language mean, 95 % CI, and
                                        paired differences vs each reference (PS Appendix A bootstrap, bootstrap.py);
                                        --headline puts the SYS vs REF comparison first

Environment:
  P2_PART4_CODE        the Part 4 code (default: ../part4 next to this repository)
  P2_PART4_PYTHON      Python of the Part 4 environment (naturalness, speaker similarity, conversational)  (default:
                       this interpreter); P2_PRON_PYTHON (pronunciation + its baseline), P2_PART4_DELIVERY_PYTHON,
                       P2_CONV_PYTHON default to it
  P2_PART4_WORK        manifests and per-slice outputs (default: <P2_EVAL_DIR>/part4)
  P2_PART4_RESULTS     per-item tables and SUMMARY.md (default: <P2_RESULTS_DIR>/part4)
  P2_PART4_HF_CACHE    Hugging Face cache for the Part 4 models (set it to use the `cache` step's offline cache)
  P2_PART4_TORCH_HOME  torch-hub folder holding the UTMOS22 checkpoint (default: torch's own)
  P2_PRON_DEVICE       pronunciation device (default cpu, the Part 4 frozen setting)
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from include import config as C  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.bootstrap import measure_key, ps_bootstrap  # noqa: E402

# ------------------------------------------------------------------------------------------------ locations
PART4_CODE = Path(os.environ.get('P2_PART4_CODE') or C.FINAL.parent / 'part4')
PART4_PYTHON = os.environ.get('P2_PART4_PYTHON') or sys.executable
PRON_PYTHON = os.environ.get('P2_PRON_PYTHON') or PART4_PYTHON
DELIVERY_PYTHON = os.environ.get('P2_PART4_DELIVERY_PYTHON') or PART4_PYTHON
CONV_PYTHON = os.environ.get('P2_CONV_PYTHON') or PART4_PYTHON
WORK = Path(os.environ.get('P2_PART4_WORK') or S.EVAL_DIR / 'part4')
RESULTS = Path(os.environ.get('P2_PART4_RESULTS') or S.RESULTS_DIR / 'part4')
HF_CACHE = os.environ.get('P2_PART4_HF_CACHE') or ''
TORCH_HOME = os.environ.get('P2_PART4_TORCH_HOME') or ''
PRON_DEVICE = os.environ.get('P2_PRON_DEVICE') or 'cpu'

LANG = {'hi': 'Hindi', 'ta': 'Tamil'}          # the Part 4 evaluator covers Hindi and Tamil only
# Models the Part 4 code loads by Hub id + revision: local folder under P2_MODELS_DIR -> (repo, pinned revision).
PART4_MODELS = {
    'mms-300m': ('facebook/mms-300m', '4ee317ce793c53dbc041fc4376c7558292dd38dc'),
    'mms-1b-all': ('facebook/mms-1b-all', '3d33597edbdaaba14a8e858e2c8caa76e3cec0cd'),
    'indic-conformer-600m': ('ai4bharat/indic-conformer-600m-multilingual', '2a77d305038dfc502fd9464e7d028b90381976cb'),
    'w2v-bert-tamil-new': ('cdactvm/w2v-bert-tamil_new', 'e21e77a7dd38161a2bb90be07dcaeabb1767bb28'),
    'wespeaker-campplus': ('Wespeaker/wespeaker-voxceleb-campplus', 'acf623ad8ca746e50baa432255cf8fc57c669c45'),
    'spkrec-ecapa-voxceleb': ('speechbrain/spkrec-ecapa-voxceleb', '0f99f2d0ebe89ac095bcc5903c4dd8f72b367286'),
    'wavlm-base-plus-sv': ('microsoft/wavlm-base-plus-sv', 'feb593a6c23c1cc3d9510425c29b0a14d2b07b1e'),
    'wavlm-large': ('microsoft/wavlm-large', 'c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c'),
    'audiobox-aesthetics': ('facebook/audiobox-aesthetics', 'main'),      # loaded at the Hub default branch
}
UTMOS22 = ('utmos22-strong', 'utmos22_strong_step7459_v1.pt',
           '38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff')
IC_TOKENIZERS = 'indic-conformer-tokenizers'     # {hi,ta}.model (AI4Bharat/IndicVoices @ 1d4c3cf3; SHA-256 checked by Part 4)

# measure -> languages it applies to
MEASURES = {
    'nat_e31_raw': ('hi', 'ta'), 'nat_e52': ('hi', 'ta'), 'spk_campp_ecapa': ('hi', 'ta'), 'pron': ('hi', 'ta'),
    'pron_ta_optionc': ('ta',), 'base_nat_utmos': ('hi', 'ta'), 'base_spk_wavlm_sv': ('hi', 'ta'),
    'base_pron_icgop': ('hi', 'ta'), 'delivery': ('hi', 'ta'), 'conversational': ('hi', 'ta'),
}
DELIVERY_COLS = ['articulation_rate', 'pace_label', 'final_rise_st', 'ends_high', 'question_expected', 'prosody_ok']
CONV_COLS = ['wpm', 'conversational', 'delivery']
# column, label, direction (+1 higher is better, 0 descriptive)
SUMMARY_MEASURES = [
    ('nat_e31_raw', 'Naturalness e31_raw (headline; predicted MOS 1-5, not human MOS)', 1),
    ('nat_e52', 'Naturalness E52 (supplementary; predicted MOS 1-5, not human MOS)', 1),
    ('spk_campp_ecapa', 'Speaker similarity campp_ecapa (AS-norm score)', 1),
    ('spk_p_same', 'Speaker similarity campp_ecapa p_same (calibrated match probability)', 1),
    ('spk_same_share', "Share of clips with campp_ecapa verdict 'same' (p_same >= 0.6)", 1),
    ('pron', 'Pronunciation (Hindi option C IndicConformer; Tamil P6) [0, 1]', 1),
    ('pron_ta_optionc', 'Pronunciation Tamil option C (MMS-1b-all letters) [0, 1]', 1),
    ('base_nat_utmos', 'Baseline naturalness UTMOS22 strong (predicted MOS 1-5, not human MOS)', 1),
    ('base_spk_wavlm_sv', 'Baseline speaker similarity WavLM-base-plus-SV cosine', 1),
    ('base_pron_icgop', 'Baseline pronunciation IndicConformer CTC GOP (mean) [0, 1]', 1),
    ('del_articulation_rate', 'Delivery: articulation rate (syllables / s of speech)', 0),
    ('del_normal_share', "Delivery: share with pace label 'normal' (native read speech p10-p90)", 1),
    ('del_final_rise_st', 'Delivery: final pitch rise (semitones)', 0),
    ('del_prosody_ok', 'Delivery: share whose ending matches the text (question / statement)', 1),
    ('conv_conversational', 'Conversational: P(conversational) (calibrated model output, not a human rating)', 0),
    ('conv_delivery', 'Conversational: words-blind delivery model P(conversational)', 0),
]


def safe(key):
    """File-name form of an item key (the inference CLI's output naming)."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', key)


def utf8_sorted(values):
    return sorted(values, key=lambda k: k.encode('utf-8'))


# ------------------------------------------------------------------------------------------------ pure parts
def build_items(df, name, audio_dir=None, base=None):
    """Items table (Hindi / Tamil rows, sorted by key in UTF-8 order) from an items CSV frame.

    Accepts key, lang|tgt, text, enrollment|enroll, path (or audio_dir/<safe(key)>.wav) and an optional utmos column.
    clip_id = safe(key) + '__' + name, unique across systems."""
    d = df.rename(columns={'lang': 'tgt', 'enrollment': 'enroll'}).copy()
    if 'path' not in d:
        if audio_dir is None:
            raise ValueError('items need a path column or an audio folder')
        d['path'] = [str(Path(audio_dir) / f'{safe(k)}.wav') for k in d.key]
    for c in ('key', 'tgt', 'text', 'enroll', 'path'):
        if c not in d:
            raise ValueError(f'items have no column {c}')
    if base is not None:                       # relative paths are relative to the items file
        for c in ('path', 'enroll'):
            d[c] = [p if Path(p).is_absolute() else str((Path(base) / p).resolve()) for p in d[c]]
    d = d[d.tgt.isin(list(LANG))]
    if d.key.duplicated().any():
        raise ValueError('duplicate item keys')
    d = d.set_index('key').loc[utf8_sorted(d.key)].reset_index()
    d['clip_id'] = [safe(f'{k}__{name}') for k in d.key]
    d['language'] = d.tgt.map(LANG)
    keep = ['key', 'tgt', 'language', 'clip_id', 'path', 'enroll', 'text'] + (['utmos'] if 'utmos' in d else [])
    return d[keep].reset_index(drop=True)


def slice_items(items, part, parts):
    """Slice `part` of `parts`: the rows at positions part, part + parts, ... (per-clip scores do not depend on it)."""
    if not 0 <= part < parts:
        raise ValueError('need 0 <= part < parts')
    return items.iloc[part::parts].reset_index(drop=True)


def manifests(items):
    """(Part 4 contract manifest, conversational manifest, aux-cache dict) of an items slice."""
    man = pd.DataFrame({'clip_id': items.clip_id, 'audio_path': items.path, 'language': items.language,
                        'text': items.text, 'reference_audio_path': items.enroll, 'target_word': '', 'contrast': ''})
    conv = pd.DataFrame({'clip_id': items.clip_id, 'audio_path': items.path, 'language': items.tgt,   # hi / ta
                         'text': items.text})
    aux = {}
    if 'utmos' in items:
        aux = {f'utmos2/{c}': np.float64(u) for c, u in zip(items.clip_id, items.utmos) if pd.notna(u)}
    return man, conv, aux


def merge_measures(items, scores, spk_explanations=None):
    """Per-item table: items (without audio paths) + one column per measure (delivery / conversational: their columns,
    prefixed del_ / conv_) + spk_p_same / spk_verdict / spk_models_agree from the campp_ecapa explanations."""
    d = items.drop(columns=[c for c in ('path', 'enroll') if c in items]).copy()
    for name, s in scores.items():
        s = s.drop_duplicates('clip_id', keep='last')
        if name == 'delivery':
            cols = [c for c in DELIVERY_COLS if c in s]
            add = s[['clip_id', *cols]].rename(columns={c: f'del_{c}' for c in cols})
        elif name == 'conversational':
            cols = [c for c in CONV_COLS if c in s]
            add = s[['clip_id', *cols]].rename(columns={c: f'conv_{c}' for c in cols})
        else:
            add = s[['clip_id', 'score']].rename(columns={'score': name})
        d = d.merge(add, on='clip_id', how='left')
    if spk_explanations is not None:
        e = spk_explanations.drop_duplicates('clip_id', keep='last')
        cols = [c for c in ('p_same', 'verdict', 'models_agree') if c in e]
        d = d.merge(e[['clip_id', *cols]].rename(columns={c: f'spk_{c}' for c in cols}), on='clip_id', how='left')
    return d


def derived(d):
    """Share columns used by the summary: spk_same_share (p_same >= 0.6), del_normal_share (pace label normal)."""
    d = d.copy()
    if 'spk_p_same' in d:
        d['spk_same_share'] = (d.spk_p_same >= 0.6).astype(float).where(d.spk_p_same.notna())
    if 'del_pace_label' in d:
        d['del_normal_share'] = (d.del_pace_label == 'normal').astype(float).where(d.del_pace_label.notna())
    return d


def summary_rows(data, systems, refs, seed=S.BOOT_SEED):
    """Per measure x language x system: n, mean, 95 % CI; and per reference the paired mean difference (system - ref)
    over the items both have, with its CI. Bootstrap key part4_<measure>/<lang> (bootstrap.measure_key), identical draws
    for a system's mean and every paired difference of that measure and language."""
    rows = []
    for col, label, _ in SUMMARY_MEASURES:
        for lang in LANG:
            key = measure_key(f'part4_{col}', lang)
            for s in systems:
                d = data[s]
                if col not in d:
                    continue
                g = d[(d.tgt == lang) & d[col].notna()]
                if g.empty:
                    continue
                mean, lo, hi, n = ps_bootstrap(dict(zip(g.key, g[col].astype(float))), key, seed)
                row = dict(measure=col, label=label, lang=lang, system=s, n=n, mean=mean, ci_lo=lo, ci_hi=hi)
                for ref in refs:
                    if ref == s or ref not in data or col not in data[ref]:
                        continue
                    r = data[ref]
                    m = g[['key', col]].merge(r[(r.tgt == lang) & r[col].notna()][['key', col]], on='key',
                                              suffixes=('', '_ref'))
                    if len(m) < S.MIN_ITEMS:
                        continue
                    dm, dlo, dhi, dn = ps_bootstrap(dict(zip(m.key, (m[col] - m[f'{col}_ref']).astype(float))), key, seed)
                    row.update({f'd_vs_{ref}': dm, f'd_vs_{ref}_lo': dlo, f'd_vs_{ref}_hi': dhi, f'n_vs_{ref}': dn})
                rows.append(row)
    return pd.DataFrame(rows)


def summary_markdown(t, systems, refs, labels=None, seed=S.BOOT_SEED, headline=None):
    """SUMMARY.md text of a summary_rows table; headline = (system, reference): a first table of that paired comparison
    over every measure."""
    labels = labels or {}
    sign = {c: s for c, _, s in SUMMARY_MEASURES}

    def num(x):
        return '' if pd.isna(x) else f'{x:.3f}'

    def cell(r, ref, sg):
        if pd.isna(r.get(f'd_vs_{ref}', np.nan)):
            return '-'
        lo, hi = r[f'd_vs_{ref}_lo'], r[f'd_vs_{ref}_hi']
        s = f"{r[f'd_vs_{ref}']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        if lo > 0 or hi < 0:
            if sg:
                return f'**{s} better**' if (lo > 0) == (sg > 0) else f'*{s} worse*'
            return f'{s} (CI excludes 0)'
        return s
    L = ['# Part 2 outputs scored by the Part 4 evaluator (Hindi and Tamil items)', '',
         'Made by `python -m src.evaluation.part4_metrics report`. The Part 4 evaluator runs unchanged through its own '
         'command-line tools (src/evaluation/part4_metrics.py lists every command). Speaker-similarity reference = the '
         "item's original enrollment clip.", '',
         '**Naturalness numbers (e31_raw, E52, UTMOS22) are PREDICTED MOS from automatic models, not human MOS; no '
         'listening test was run.** Conversational and delivery scores are model outputs, not listener judgements.', '',
         '**Reading the naturalness and speaker columns.** e31_raw scores a clip partly by its distance to real Vaani / '
         'SLR127 recordings (noisy phone and field recordings); it was validated as a real-vs-TTS detector, so a clip '
         'that keeps the enrollment\'s recording noise (zero-shot cloning of the original enrollment) can score higher '
         'than a cleaner clip of the same voice. UTMOS22 (trained on clean-speech MOS) is shown beside it. The speaker '
         'measures compare with the ORIGINAL (noisy) enrollment, so they also reward copying its recording channel.', '',
         f'Each cell: mean and 95 % CI over items (PS Appendix A bootstrap, src/evaluation/bootstrap.py: SHA-256 draws, '
         f'1,000 replicates, seed {seed}, positions 24 / 974, key part4_<measure>/<lang>). Paired columns: mean of '
         '(system - reference) over the items both systems have, the same draws for every pair; **bold better** / '
         '*italic worse* = CI excludes 0 (measures with a direction). Many cells are tested: expect about one false '
         "'significant' cell in 20.", '', 'Systems:']
    for s in systems:
        L.append(f'- `{s}`: {labels.get(s, s)}')
    L.append('')
    if headline and len(t):
        hs, hr = headline
        L += [f'## Headline: `{hs}` vs `{hr}` (paired, same items)', '',
              f'| measure | lang | n | {hs} mean [CI] | {hr} mean [CI] | difference [CI] |', '|---|---|---|---|---|---|']
        for col, label, _ in SUMMARY_MEASURES:
            for lang in LANG:
                a_ = t[(t.measure == col) & (t.lang == lang) & (t.system == hs)]
                b_ = t[(t.measure == col) & (t.lang == lang) & (t.system == hr)]
                if a_.empty or b_.empty:
                    continue
                ra, rb = a_.iloc[0], b_.iloc[0]
                L.append(f'| {label} | {lang} | {ra.get(f"n_vs_{hr}", ra.n)} | {num(ra["mean"])} [{num(ra.ci_lo)}, '
                         f'{num(ra.ci_hi)}] | {num(rb["mean"])} [{num(rb.ci_lo)}, {num(rb.ci_hi)}] | '
                         f'{cell(ra, hr, sign[col])} |')
        L.append('')
    for col, label, _ in SUMMARY_MEASURES:
        sub = t[t.measure == col] if len(t) else t
        if sub.empty:
            continue
        L += [f'## {label}', '', '| lang | system | n | mean [95 % CI] | ' +
              ' | '.join(f'vs {r} (paired diff [CI])' for r in refs) + ' |', '|---|---|---|---|' + '---|' * len(refs)]
        for _, r in sub.iterrows():
            L.append(f'| {r.lang} | {r.system} | {r.n} | {num(r["mean"])} [{num(r.ci_lo)}, {num(r.ci_hi)}] | ' +
                     ' | '.join(cell(r, ref, sign[col]) for ref in refs) + ' |')
        L.append('')
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------------------------------------ running Part 4
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def part4_env():
    e = dict(os.environ, PYTHONPATH=str(PART4_CODE), TOKENIZERS_PARALLELISM='false', PYTHONHASHSEED='0',
             PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    if HF_CACHE:
        e.update(HF_HUB_CACHE=HF_CACHE, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if TORCH_HOME:
        e['TORCH_HOME'] = TORCH_HOME
    return e


def commands(name, sd, dev):
    """(python, args, cwd, output CSV) of one measure on the slice folder sd."""
    man, out = sd / 'manifest.csv', sd / f'{name}.csv'
    io = ['--input_manifest', man, '--output_scores', out]
    nat = ['-m', 'naturalness.score', *io, '--models_dir', PART4_CODE / 'models']
    c = {
        'nat_e31_raw': (PART4_PYTHON, [*nat, '--model', 'e31_raw'], PART4_CODE),
        'nat_e52': (PART4_PYTHON, [*nat, '--model', 'e52', '--aux_cache', sd / 'aux.npz'], PART4_CODE),
        'spk_campp_ecapa': (PART4_PYTHON, ['-m', 'speaker_similarity.score', *io, '--method', 'campp_ecapa',
                                           '--device', dev], PART4_CODE),
        'pron': (PRON_PYTHON, ['-m', 'pronunciation.score', *io, '--explanations', sd / 'pron_explanations.csv',
                               '--details', sd / 'pron_details.csv', '--device', PRON_DEVICE], PART4_CODE),
        'pron_ta_optionc': (PRON_PYTHON, ['-m', 'pronunciation.score', '--input_manifest', sd / 'manifest_ta.csv',
                                          '--output_scores', out, '--tamil_method', 'optionc', '--explanations',
                                          sd / 'pron_ta_optionc_explanations.csv', '--device', PRON_DEVICE], PART4_CODE),
        'base_nat_utmos': (PART4_PYTHON, ['-m', 'naturalness.score', *io, '--model', 'utmos'], PART4_CODE),
        'base_spk_wavlm_sv': (PART4_PYTHON, ['-m', 'speaker_similarity.score', *io, '--method', 'wavlm_sv',
                                             '--device', dev, '--no_explain'], PART4_CODE),
        'base_pron_icgop': (PRON_PYTHON, ['-m', 'baselines.pron_indicconformer_gop', *io,
                                          '--details', sd / 'base_pron_icgop_details.csv'], PART4_CODE),
        'delivery': (DELIVERY_PYTHON, ['-m', 'delivery.score', '--input_manifest', man, '--output', out], PART4_CODE),
        'conversational': (CONV_PYTHON, ['predict.py', '--manifest', sd / 'manifest_conv.csv', '--out', out],
                           PART4_CODE / 'conversational'),
    }[name]
    return c[0], [str(x) for x in c[1]], c[2], out


def covers(out, ids):
    """True when the CSV exists and has a row for every clip id."""
    if not Path(out).exists():
        return False
    try:
        return set(ids) <= set(pd.read_csv(out, dtype=str).clip_id)
    except Exception:
        return False


def sysdir(name):
    return WORK / name


def step_cache(a):
    """Offline Hugging Face cache (symlinks to P2_MODELS_DIR/<folder> at the pinned revisions), UTMOS22, tokenizers."""
    if not HF_CACHE:
        sys.exit('set P2_PART4_HF_CACHE to the folder the cache should be built in')
    from huggingface_hub._tree_cache import TreeCacheEntry, write_tree_cache
    for folder, (repo, rev) in PART4_MODELS.items():
        src = C.MODELS_DIR / folder
        if not src.is_dir():
            print(f'skip {repo}: no {folder} under P2_MODELS_DIR')
            continue
        d = Path(HF_CACHE) / ('models--' + repo.replace('/', '--'))
        snap = d / 'snapshots' / rev
        snap.mkdir(parents=True, exist_ok=True)
        (d / 'refs').mkdir(exist_ok=True)
        (d / 'refs' / 'main').write_text(rev)
        files = [f for f in src.rglob('*') if f.is_file() and not f.relative_to(src).parts[0].startswith('.')]
        for f in files:
            t = snap / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            if not (t.exists() or t.is_symlink()):
                try:
                    t.symlink_to(f)
                except FileExistsError:
                    pass
        if len(rev) == 40:       # offline snapshot_download(revision=<hash>) needs the cached file listing
            write_tree_cache(str(d), rev, {str(f.relative_to(src)): TreeCacheEntry(size=f.stat().st_size, blob_id='0' * 40)
                                           for f in files})
        print(f'{repo} @ {rev[:8]}: {len(files)} files')
    folder, fname, want = UTMOS22
    if TORCH_HOME and (C.MODELS_DIR / folder / fname).exists():
        ck = Path(TORCH_HOME) / 'hub' / 'checkpoints'
        ck.mkdir(parents=True, exist_ok=True)
        t = ck / fname
        if not (t.exists() or t.is_symlink()):
            t.symlink_to(C.MODELS_DIR / folder / fname)
        if sha256(t) != want:
            sys.exit(f'UTMOS22 checkpoint {t} does not match its SHA-256')
        print('UTMOS22 checkpoint OK')
    tok = C.MODELS_DIR / IC_TOKENIZERS
    if tok.is_dir():
        for sub in ('pronunciation', 'baselines'):          # the Part 4 code's own tokenizer cache (first-use download)
            dst = PART4_CODE / sub / '.cache' / 'tok'
            dst.mkdir(parents=True, exist_ok=True)
            for lang in ('hi', 'ta'):
                if not (dst / f'{lang}.model').exists():
                    (dst / f'{lang}.model').write_bytes((tok / f'{lang}.model').read_bytes())
        print('IndicConformer tokenizers in place')


def step_prep(a):
    src = Path(a.items)
    items = build_items(pd.read_csv(src), a.system, a.audio_dir, base=src.parent)
    miss = [p for p in list(items.path) + list(items.enroll) if not Path(p).exists()]
    if miss:
        sys.exit(f'{len(miss)} audio files missing, e.g. {miss[:2]}')
    o = sysdir(a.system)
    o.mkdir(parents=True, exist_ok=True)
    old = o / 'items.csv'
    if old.exists() and 'utmos' not in items:            # keep UTMOSv2 values already computed for the same audio
        prev = pd.read_csv(old)
        if 'utmos' in prev:
            items = items.merge(prev[['key', 'path', 'utmos']], on=['key', 'path'], how='left')
    items.to_csv(old, index=False)
    print(f'{a.system}: {len(items)} Hindi / Tamil items {items.tgt.value_counts().to_dict()} -> {old}')


def step_utmos(a):
    from include.seeding import seed_everything
    from src.evaluation.asr import UTMOS
    f = sysdir(a.system) / 'items.csv'
    d = pd.read_csv(f)
    if 'utmos' not in d:
        d['utmos'] = np.nan
    todo = d.index[d.utmos.isna()]
    if len(todo):
        seed_everything(S.UTMOS_SEED)
        ut = UTMOS()
        for i in todo:
            d.loc[i, 'utmos'] = ut(d.loc[i, 'path'])
    d.to_csv(f, index=False)
    print(f'{a.system}: UTMOSv2 for {len(todo)} clips')


def step_score(a):
    items = slice_items(pd.read_csv(sysdir(a.system) / 'items.csv', dtype={'clip_id': str}), a.part, a.parts)
    sd = sysdir(a.system) / 'slices' / f'{a.part}_of_{a.parts}'
    sd.mkdir(parents=True, exist_ok=True)
    man, conv, aux = manifests(items)
    man.to_csv(sd / 'manifest.csv', index=False)
    man[items.tgt.values == 'ta'].to_csv(sd / 'manifest_ta.csv', index=False)
    conv.to_csv(sd / 'manifest_conv.csv', index=False)
    np.savez(sd / 'aux.npz', **aux)
    try:
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    except ImportError:
        dev = 'cpu'
    status = {}
    for name in (a.measures.split(',') if a.measures else MEASURES):
        ids = set(items.clip_id[items.tgt.isin(MEASURES[name])])
        if not ids:
            continue
        py, args, cwd, out = commands(name, sd, dev)
        if covers(out, ids):
            status[name] = 'done'
            continue
        t0 = time.time()
        with open(sd / f'{name}.log', 'w') as log:
            r = subprocess.run([py, *args], cwd=cwd, env=part4_env(), stdout=log, stderr=subprocess.STDOUT)
        status[name] = 'done' if r.returncode == 0 and covers(out, ids) else 'FAIL'
        print(f'[{name}] {status[name]} (exit {r.returncode}, {time.time() - t0:.0f} s; log {sd / (name + ".log")})',
              flush=True)
    (sd / 'status.json').write_text(json.dumps(status, indent=1))
    sys.exit(1 if 'FAIL' in status.values() else 0)


def read_slices(o, pattern):
    frames = []
    for p in sorted(o.glob(f'slices/*/{pattern}')):
        try:
            frames.append(pd.read_csv(p, dtype={'clip_id': str}))
        except pd.errors.EmptyDataError:
            pass
    return pd.concat(frames, ignore_index=True) if frames else None


def step_merge(a):
    o = sysdir(a.system)
    items = pd.read_csv(o / 'items.csv', dtype={'clip_id': str})
    scores = {n: s for n in MEASURES if (s := read_slices(o, f'{n}.csv')) is not None}
    d = merge_measures(items, scores, read_slices(o, 'spk_campp_ecapa_explanations.csv'))
    out = RESULTS / a.system
    out.mkdir(parents=True, exist_ok=True)
    # shipped table: item key + scores only (no audio paths, no sentence text, no run-specific clip ids)
    d.drop(columns=[c for c in ('clip_id', 'text') if c in d]).to_csv(out / 'per_item.csv', index=False)
    short = {n: int(d[n].notna().sum()) for n in MEASURES if n in d
             and d[n].notna().sum() < items.tgt.isin(MEASURES[n]).sum()}
    absent = [n for n in MEASURES if n not in scores]
    print(f'{a.system}: {len(d)} items -> {out / "per_item.csv"}'
          + (f'; INCOMPLETE {short}' if short else '') + (f'; MISSING {absent}' if absent else ''))
    sys.exit(1 if short or absent else 0)


def step_report(a):
    systems, refs = a.systems.split(','), [r for r in a.refs.split(',') if r]
    data = {s: derived(pd.read_csv(RESULTS / s / 'per_item.csv', dtype={'clip_id': str})) for s in systems}
    t = summary_rows(data, systems, refs, a.seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    t.to_csv(RESULTS / 'summary.csv', index=False)
    labels = json.loads(Path(a.labels).read_text()) if a.labels else {}
    head = tuple(a.headline.split(':')) if a.headline else None
    (RESULTS / 'SUMMARY.md').write_text(summary_markdown(t, systems, refs, labels, a.seed, head))
    print(f'wrote {RESULTS / "SUMMARY.md"} ({len(t)} rows)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['cache', 'prep', 'utmos', 'score', 'merge', 'report'])
    ap.add_argument('--system')
    ap.add_argument('--items')
    ap.add_argument('--audio-dir', dest='audio_dir')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--measures')
    ap.add_argument('--systems')
    ap.add_argument('--refs', default='')
    ap.add_argument('--labels', help='optional JSON {system: description} for SUMMARY.md')
    ap.add_argument('--headline', help='SYSTEM:REFERENCE: a first table of this paired comparison')
    ap.add_argument('--seed', type=int, default=S.BOOT_SEED)
    a = ap.parse_args(argv)
    {'cache': step_cache, 'prep': step_prep, 'utmos': step_utmos, 'score': step_score, 'merge': step_merge,
     'report': step_report}[a.step](a)


if __name__ == '__main__':
    main()
