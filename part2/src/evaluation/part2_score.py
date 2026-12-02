"""PS Part 2 automatic measures on the released items: speaker similarity and intelligibility, as RATIOS to the real
reference recordings, with points and PS Appendix A confidence intervals.

Two stages (the first needs a GPU and can run in slices; the second is CPU and reads the slices):

    python -m src.evaluation.part2_score measure   --items ITEMS.csv --system final=OUT_FINAL --system zero_shot=OUT_ZS \
                                                   --out DIR [--part J --parts NJ] [--no-real] [--exclude-team TEAM]
    python -m src.evaluation.part2_score aggregate --items ITEMS.csv --out DIR [--system final] [--baseline zero_shot] \
                                                   [--seed RELEASED_SEED] [--exclude-team TEAM]
    python -m src.evaluation.part2_score items     --items PREPARED.csv --answers ANSWERS --out ITEMS.csv

On the locked outputs: give --items the items CSV of the output lock (scripts/prepare_inputs.sh: key, team_id,
item_id = the LOCAL id, enrollment, text, lang, out, inputs_dir) and --answers the released answers, either to measure
and aggregate directly or to the `items` stage, which writes ITEMS.csv below once (paths relative to its folder).
ANSWERS is the folder of the released answers: one folder per team (<team>/[part2/]answers/*.csv), or one team's set
(a folder holding answers/, or the answers/ folder itself) when the items are of one team. In each answers table the
local item id is the item column (item_id, id, ...; else <speaker>_<sentence id>) and the real recording is the
reference column (reference, reference_audio, ref, ...; else audio, audio_path, wav, path, file, ...); it is joined
on (team_id, local item id) and ITEMS gets item_id = key = team_id/item_id.

ITEMS.csv, one row per pooled Part 2 item (relative paths are relative to the CSV's folder):
  item_id     the pooled ID team_id/item_id (PS Appendix A); sorted in UTF-8 byte order for the bootstrap
  lang        the target language: hi | ta | en
  text        the reference sentence (from inputs/)
  enrollment  the speaker's enrollment clip (from inputs/)
  reference   the real recording of the sentence by that speaker (from answers/)
--system NAME=PATH: PATH is a folder of outputs, or a CSV with columns item_id (or key) and path (or out). In a folder
the output of an item is the first that exists of <PATH>/<out> (the item's out column, when relative),
<PATH>/<team_id>/<item_id>.wav (the output-lock layout of src.inference.cli / baseline_cli) and
<PATH>/<safe(item_id)>.wav (the cli's default naming); none existing: the out path, else the safe name (missing).

measure: per item and per source (each system, plus `real` = the reference recordings): openai/whisper-large-v3
transcript with the language forced to the item's language (clips > 28 s cut at silences, src.evaluation.segment),
CER against `text` with the PS normalisation (include.cer), and the microsoft/wavlm-base-plus-sv cosine between the
ORIGINAL enrollment clip and the clip (include.models.Speaker). -> DIR/parts/<source>_<J>of<NJ>.csv
aggregate (PS p.8, p.23, GL p.8): for each language, over the items scored for every source,
  speaker similarity: ratio = mean cosine (system) / mean cosine (real recordings), kept in [0, 1]
  intelligibility:    ratio = (1 - mean CER (system)) / (1 - mean CER (real recordings)), kept in [0, 1]
  a reference value <= 0 is replaced by the system's own value (mean cosine, or 1 - mean CER), kept in [0, 1];
  points = 2 x (speaker similarity) and 1.5 x (intelligibility) the mean ratio over the languages (hi, ta, en).
  A system with ANY missing output scores 0 in the whole part (PS p.23); its measures are still shown over the items
  it has, marked incomplete.
Confidence intervals: PS Appendix A, exactly (src.evaluation.bootstrap.draws): each language is resampled on its own
with the key part2_speaker_similarity/<lang> or part2_intelligibility/<lang>; the SAME draws are used for every system
and for the real recordings, and every replicate recomputes both averages and then the capped ratio; the points
replicate is the mean of the language ratios of that replicate times the weight; 1,000 replicates, values at zero-based
positions 24 and 974. The seed is P2_BOOTSTRAP_SEED (or --seed): set it to the released seed.
Outputs in DIR: details_<source>.csv (per item), ps_measures.csv (per system and language), points.csv, REPORT.md.
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from include import config as C  # noqa: E402
from include.text import safe  # noqa: E402
from src.evaluation import settings as S  # noqa: E402
from src.evaluation.bootstrap import ci_positions, draws, sorted_keys  # noqa: E402

REAL = 'real'                                   # the source name of the real reference recordings
LANGS = ('hi', 'ta', 'en')                      # the Part 2 target languages (PS p.8)
KINDS = ('sim', 'cer')
WEIGHT = {'sim': 2.0, 'cer': 1.5}               # results points (PS p.8 / p.23)
NAME = {'sim': 'speaker_similarity', 'cer': 'intelligibility'}
ITEM_COLS = ('item_id', 'lang', 'text', 'enrollment', 'reference')


# ------------------------------------------------------------------------------------------------ the PS formulas
def ratio(own, ref, kind):
    """The capped per-language ratio of PS p.8 for the mean value `own` of a system and `ref` of the real recordings.
    sim: own / ref; cer: (1 - own) / (1 - ref). A reference value <= 0 is replaced by the system's own value
    (GL p.8 / PS p.23). Result kept in [0, 1]. Works element-wise on arrays (bootstrap replicates)."""
    own, ref = np.asarray(own, float), np.asarray(ref, float)
    num, den = (own, ref) if kind == 'sim' else (1.0 - own, 1.0 - ref)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(den > 0, num / np.where(den > 0, den, 1.0), num)
    r = np.clip(r, 0.0, 1.0)
    return float(r) if r.ndim == 0 else r


def points(ratios, kind):
    """weight x the mean ratio over the languages (PS p.8)."""
    return WEIGHT[kind] * float(np.mean(list(ratios)))


def measure_key(kind, lang):
    """The PS Appendix A bootstrap key: part2_speaker_similarity/<lang> or part2_intelligibility/<lang>."""
    return f'part2_{NAME[kind]}/{lang}'


def language_measure(own, ref, kind, lang, seed=S.BOOT_SEED, reps=S.BOOT_REPS, base=None):
    """One language. own / ref / base: {item_id: per-item value} over the SAME item IDs (system, real recordings,
    optional baseline). Returns a dict of point values and CIs plus the replicate arrays ('rep_ratio', and
    'rep_ratio_base' when a baseline is given) for the cross-language points."""
    keys = sorted_keys(own)
    if set(keys) != set(ref) or (base is not None and set(keys) != set(base)):
        raise ValueError(f'{lang}: the sources must be scored on the same items')
    n = len(keys)
    if n == 0:
        return None
    o = np.array([own[k] for k in keys], float)
    r = np.array([ref[k] for k in keys], float)
    d = draws(n, measure_key(kind, lang), seed, reps)        # identical draws for every source (same key)
    rep_o, rep_r = o[d].mean(1), r[d].mean(1)
    rep_ratio = ratio(rep_o, rep_r, kind)
    lo, hi = ci_positions(reps)

    def ci(x):
        s = np.sort(x)
        return float(s[lo]), float(s[hi])
    out = {'lang': lang, 'kind': kind, 'key': measure_key(kind, lang), 'n': n,
           'own': float(o.mean()), 'own_lo': ci(rep_o)[0], 'own_hi': ci(rep_o)[1],
           'ref': float(r.mean()), 'ref_lo': ci(rep_r)[0], 'ref_hi': ci(rep_r)[1],
           'ref_replaced': bool((r.mean() if kind == 'sim' else 1 - r.mean()) <= 0),
           'ratio': ratio(o.mean(), r.mean(), kind), 'ratio_lo': ci(rep_ratio)[0], 'ratio_hi': ci(rep_ratio)[1],
           'rep_ratio': rep_ratio}
    if base is not None:
        b = np.array([base[k] for k in keys], float)
        rep_b = ratio(b[d].mean(1), rep_r, kind)
        diff = rep_ratio - rep_b
        out.update({'base_ratio': ratio(b.mean(), r.mean(), kind), 'base_ratio_lo': ci(rep_b)[0],
                    'base_ratio_hi': ci(rep_b)[1], 'diff': out['ratio'] - ratio(b.mean(), r.mean(), kind),
                    'diff_lo': ci(diff)[0], 'diff_hi': ci(diff)[1], 'paired_n': n,
                    'rep_ratio_base': rep_b, 'rep_diff': diff})
    return out


def cross_language(per_lang, kind, rep_field='rep_ratio', value_field='ratio', reps=S.BOOT_REPS):
    """Points and CI from the per-language results of one kind: in each replicate the language ratios are averaged
    (each language resampled under its own key), times the weight. Returns (points, lo, hi, mean ratio)."""
    rows = [p for p in per_lang if p is not None]
    if not rows:
        return float('nan'), float('nan'), float('nan'), float('nan')
    rep = WEIGHT[kind] * np.mean([p[rep_field] for p in rows], axis=0)
    lo, hi = ci_positions(reps)
    s = np.sort(rep)
    mean_ratio = float(np.mean([p[value_field] for p in rows]))
    return WEIGHT[kind] * mean_ratio, float(s[lo]), float(s[hi]), mean_ratio


def cross_language_diff(per_lang, kind, reps=S.BOOT_REPS):
    """Points difference system - baseline with its CI (per language on the items both have, same draws)."""
    rows = [p for p in per_lang if p is not None and 'rep_diff' in p]
    rep = WEIGHT[kind] * np.mean([p['rep_diff'] for p in rows], axis=0)
    lo, hi = ci_positions(reps)
    s = np.sort(rep)
    return WEIGHT[kind] * float(np.mean([p['diff'] for p in rows])), float(s[lo]), float(s[hi])


# ------------------------------------------------------------------------------------------------ inputs
def read_csv(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def _resolve(p, base):
    p = Path(p)
    return str(p if p.is_absolute() else (Path(base) / p).resolve())


def user_path(p):
    """A command-line path: relative to the folder the command was given in. scripts/run_evaluation.sh moves to the
    repository root first and passes that folder on as P2_CALLER_PWD (scripts/_common.sh)."""
    return _resolve(p, os.environ.get('P2_CALLER_PWD') or os.getcwd())


def read_items(path, exclude_team=None, answers=None):
    """Rows of ITEMS.csv (paths resolved), without the excluded team's own items, sorted by item ID (UTF-8 bytes).
    With answers: path is the output lock's items CSV, joined with the released answers (ps_items)."""
    if answers:
        items = ps_items(path, answers, exclude_team)
        ids = [it['item_id'] for it in items]
        if len(set(ids)) != len(ids):
            raise SystemExit(f'{path}: duplicate keys')
        bad = [it['item_id'] for it in items if it['lang'] not in LANGS]
        if bad:
            raise SystemExit(f'{bad[0]}: lang must be one of {LANGS}')
        return sorted(items, key=lambda it: it['item_id'].encode('utf-8'))
    rows = read_csv(path)
    miss = [c for c in ITEM_COLS if rows and c not in rows[0]]
    if miss:
        raise SystemExit(f'{path}: missing columns {miss}')
    base = Path(path).parent
    items, seen = [], set()
    for r in rows:
        if exclude_team and r['item_id'].split('/', 1)[0] == exclude_team:
            continue
        if r['lang'] not in LANGS:
            raise SystemExit(f"{r['item_id']}: lang must be one of {LANGS}, got {r['lang']!r}")
        if r['item_id'] in seen:
            raise SystemExit(f"{path}: duplicate item_id {r['item_id']}")
        seen.add(r['item_id'])
        items.append({**r, 'enrollment': _resolve(r['enrollment'], base), 'reference': _resolve(r['reference'], base)})
    return sorted(items, key=lambda it: it['item_id'].encode('utf-8'))


REF_COLS = ('reference', 'reference_audio', 'reference_path', 'reference_wav', 'reference_file', 'ref', 'ref_audio',
            'ref_path', 'ref_wav')


def answer_tables(answers, team, single):
    """The answers tables of one team: CSV / TSV files inside a folder named answers/ under ANSWERS/<team>/ (or under
    ANSWERS itself when the items are of one team, or every table when ANSWERS is the answers/ folder)."""
    a = Path(answers)
    root = a / team if (a / team).is_dir() else (a if single else None)
    if root is None:
        return root, []
    if root.name.lower() == 'answers':
        found = [x for x in sorted(root.rglob('*')) if x.suffix.lower() in ('.csv', '.tsv') and x.is_file()]
    else:
        found = [x for x in sorted(root.rglob('*')) if x.suffix.lower() in ('.csv', '.tsv') and x.is_file()
                 and 'answers' in [q.lower() for q in x.relative_to(root).parts[:-1]]]
    return root, found


def reference_map(answers, team, single):
    """{local item id: absolute path of the real recording} of one team."""
    from src.inference.prepare_inputs import find_audio, norm_col, read_table, roles_of
    root, tabs = answer_tables(answers, team, single)
    out = {}
    for t in tabs:
        rows = read_table(t)
        if not rows:
            continue
        header = list(rows[0])
        cols = {norm_col(c): c for c in header if c is not None}
        r = roles_of(header, {})
        ref = next((cols[c] for c in REF_COLS if c in cols), None) or r.get('enrollment')
        if not ref:
            continue
        for row in rows:
            item = (row.get(r['item']) or '').strip() if 'item' in r else ''
            if not item and 'speaker' in r and 'sentence' in r:
                item = f"{row[r['speaker']].strip()}_{row[r['sentence']].strip()}"
            if item:
                f = find_audio(row.get(ref), [t.parent, root], root)
                if f:
                    out.setdefault(item, str(f))
    return out


def ps_items(prepared, answers, exclude_team=None):
    """The items CSV of the output lock (prepare_inputs) + the released answers -> ITEMS rows (absolute paths):
    item_id (= key, the pooled id), lang, text, enrollment, reference, out."""
    prepared = Path(prepared)
    rows = read_csv(prepared)
    miss = [c for c in ('key', 'team_id', 'item_id', 'enrollment', 'text', 'lang') if rows and c not in rows[0]]
    if miss:
        raise SystemExit(f'{prepared}: missing columns {miss} (expected the items CSV of scripts/prepare_inputs.sh)')
    teams = sorted({r['team_id'] for r in rows})
    refs = {t: reference_map(answers, t, len(teams) == 1) for t in teams}
    out, lost = [], []
    for r in rows:
        if exclude_team and r['team_id'] == exclude_team:
            continue
        ref = refs[r['team_id']].get(r['item_id'], '')
        if not ref:
            lost.append(r['key'])
        base = prepared.parent / (r.get('inputs_dir') or '.')
        out.append({'item_id': r['key'], 'lang': r['lang'], 'text': r['text'],
                    'enrollment': _resolve(r['enrollment'], base), 'reference': ref, 'out': r.get('out', '')})
    if lost:
        print(f'WARNING: {len(lost)} of {len(out)} items have no real recording in {answers} (e.g. {lost[0]!r}); '
              'they are measured as missing references and left out of every measure', flush=True)
    return out


def write_items(items, path):
    """ITEMS.csv with paths relative to its own folder (no absolute path)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def rel(p):
        return Path(os.path.relpath(p, path.parent.resolve())).as_posix() if p else ''
    far = [r for it in items for r in (rel(it['enrollment']), rel(it['reference'])) if r.split('/').count('..') > 3]
    if far:
        print(f'WARNING: {far[0]} is far from {path.parent}; keep the released folder next to the outputs (e.g. '
              '<repository root>/released/) so that this CSV names no outside folders', flush=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, list(ITEM_COLS) + ['out'])
        w.writeheader()
        w.writerows({**{k: it[k] for k in ITEM_COLS}, 'enrollment': rel(it['enrollment']),
                     'reference': rel(it['reference']), 'out': it.get('out', '')} for it in items)


def parse_systems(specs):
    """['name=path', ...] -> {name: path}."""
    out = {}
    for s in specs or []:
        if '=' not in s:
            raise SystemExit(f'--system needs NAME=PATH, got {s!r}')
        k, v = s.split('=', 1)
        if k == REAL:
            raise SystemExit(f'"{REAL}" is reserved for the reference recordings')
        out[k] = v
    return out


def output_paths(spec, items):
    """{item_id: output path} of one system: a folder of <safe(item_id)>.wav, or a CSV (item_id|key, path|out)."""
    p = Path(spec)
    if p.suffix.lower() == '.csv':
        rows = read_csv(p)
        idc = 'item_id' if rows and 'item_id' in rows[0] else 'key'
        pc = 'path' if rows and 'path' in rows[0] else 'out'
        m = {r[idc]: _resolve(r[pc], p.parent) for r in rows}
        return {it['item_id']: m.get(it['item_id'], '') for it in items}
    out = {}
    for it in items:
        cands = []
        if it.get('out') and not Path(it['out']).is_absolute():
            cands.append(p / it['out'])
        if '/' in it['item_id']:
            cands.append(p / f"{it['item_id']}.wav")
        cands.append(p / f"{safe(it['item_id'])}.wav")
        fallback = cands[0] if it.get('out') and not Path(it['out']).is_absolute() else cands[-1]
        out[it['item_id']] = str(next((c for c in cands if c.is_file()), fallback))   # a missing output: measured as missing
    return out


# ------------------------------------------------------------------------------------------------ stage 1: measure
def part_file(out, source, part, parts):
    return Path(out) / 'parts' / f'{safe(source)}_{part}of{parts}.csv'


def measure(items, sources, out, part, parts):
    """Whisper-large-v3 CER and WavLM-SV cosine for every (source, item) of slice part/parts. sources = {name: {item_id:
    path}}. Missing or unreadable files are written with missing = 1."""
    import soundfile as sf
    import torch
    from include.cer import cer
    from include.models import Speaker, Whisper
    from src.evaluation.segment import seg_asr
    todo = items[part::parts]
    tmp = Path(out) / 'tmp_asr' / f'{part}of{parts}'
    rows = {s: [] for s in sources}
    asr = Whisper()
    for it in todo:
        for s, paths in sources.items():
            p = paths.get(it['item_id']) or ''
            row = {'source': s, 'item_id': it['item_id'], 'lang': it['lang'], 'path': p, 'missing': 0, 'hyp': '',
                   'cer': np.nan, 'sim': np.nan, 'dur': np.nan}
            try:
                row['dur'] = sf.info(p).duration
                if row['dur'] <= 0:
                    raise ValueError('empty audio')
            except Exception as e:                       # noqa: BLE001  (missing, unreadable or empty: recorded)
                row.update(missing=1, error=repr(e)[:200])
                rows[s].append(row)
                continue
            row['hyp'] = seg_asr(lambda q: asr(q, C.WHISPER_LANG[it['lang']]), p, tmp)
            row['cer'] = cer(it['text'], row['hyp'])
            rows[s].append(row)
    del asr
    torch.cuda.empty_cache()
    spk = Speaker(wavlm=True, ecapa=False)
    enroll = {it['item_id']: it['enrollment'] for it in todo}
    for s in rows:
        for row in rows[s]:
            if not row['missing']:
                row['sim'] = spk.sim(enroll[row['item_id']], row['path'])[1]
    import pandas as pd
    for s, rr in rows.items():
        f = part_file(out, s, part, parts)
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rr).to_csv(f, index=False)
        print(f'measure {s} part {part}/{parts}: {len(rr)} rows ({sum(r["missing"] for r in rr)} missing) -> {f}')


# ------------------------------------------------------------------------------------------------ stage 2: aggregate
def slice_files(out, source):
    """{(part, parts): file} of one source's measured slices, <safe(source)>_<J>of<NJ>.csv (exact name match, so
    the slices of a source "final_x" are never read as those of "final")."""
    pat = re.compile(rf'{re.escape(safe(source))}_(\d+)of(\d+)\.csv')
    found = {}
    for f in sorted((Path(out) / 'parts').glob('*.csv')):
        m = pat.fullmatch(f.name)
        if m:
            found[(int(m.group(1)), int(m.group(2)))] = f
    return found


def load_details(out, source, item_ids):
    """Per-item rows of one source from its slices; None if no slice exists.

    Every item must have been measured exactly once. These stop with an error instead of being scored: slices of two
    slicings (an old _0of1 next to a new _0of2 / _1of2), a missing slice, an item in two slices, an item the measure
    stage never saw (it ran with another ITEMS.csv or another --exclude-team). A MISSING OUTPUT is different: the
    measure stage records it as a row with missing = 1, and the system then scores 0 in the part."""
    import pandas as pd
    fs = slice_files(out, source)
    if not fs:
        return None
    where = Path(out) / 'parts'
    slicings = sorted({nj for _, nj in fs})
    if len(slicings) > 1:
        raise SystemExit(f'{source!r}: slices of different slicings in {where} '
                         f'({", ".join(f.name for f in fs.values())}); delete the stale ones, keep one complete set')
    nj = slicings[0]
    lost = [j for j in range(nj) if (j, nj) not in fs]
    if lost:
        raise SystemExit(f'{source!r}: slices {lost} of {nj} are missing in {where} (measure --part J --parts {nj})')
    d = pd.concat([pd.read_csv(fs[(j, nj)], keep_default_na=False, na_values=['']) for j in range(nj)],
                  ignore_index=True)
    dup = sorted(set(d.item_id[d.item_id.duplicated()]))
    if dup:
        raise SystemExit(f'{source!r}: {len(dup)} items measured twice in {where} (e.g. {dup[0]!r})')
    d = d[d.item_id.isin(item_ids)]
    absent = sorted(set(item_ids) - set(d.item_id))
    if absent:
        raise SystemExit(f'{source!r}: {len(absent)} of {len(item_ids)} items were never measured (e.g. '
                         f'{absent[0]!r}); run measure with the same --items and --exclude-team as aggregate')
    d['missing'] = d['missing'].fillna(1).astype(int)
    return d.sort_values('item_id', key=lambda s: s.map(lambda x: x.encode('utf-8'))).reset_index(drop=True)


def values(d, kind, keys):
    """{item_id: value of column `kind`} for the given item IDs."""
    x = d.set_index('item_id')[kind]
    return {k: float(x.at[k]) for k in keys}


def aggregate_tables(items, det, systems, baseline, seed=S.BOOT_SEED, reps=S.BOOT_REPS):
    """det = {source: per-item DataFrame (item_id, missing, cer, sim)} incl. REAL. Returns (measure rows, points rows).
    A system is measured on the items that it AND the real recordings have (all items when nothing is missing); the
    comparison with the baseline uses the items all three have, with the same draws."""
    lang_of = {it['item_id']: it['lang'] for it in items}
    ok = {s: set(d.item_id[d.missing == 0]) for s, d in det.items()}
    mrows, prows = [], []
    for s in systems:
        b = baseline if baseline and baseline != s and baseline in det else None
        n_missing = len(lang_of) - len(ok[s])
        own_items = ok[s] & ok[REAL]
        paired_items = own_items & ok[b] if b else set()
        per = {k: [] for k in KINDS}
        for kind in KINDS:
            for lang in LANGS:
                keys = sorted_keys([i for i in own_items if lang_of[i] == lang])
                if not keys:
                    continue
                m = language_measure(values(det[s], kind, keys), values(det[REAL], kind, keys), kind, lang, seed, reps)
                pk = sorted_keys([i for i in paired_items if lang_of[i] == lang])
                if pk:
                    mp = language_measure(values(det[s], kind, pk), values(det[REAL], kind, pk), kind, lang, seed,
                                          reps, values(det[b], kind, pk))
                    m.update({k: mp[k] for k in ('base_ratio', 'base_ratio_lo', 'base_ratio_hi', 'diff', 'diff_lo',
                                                 'diff_hi', 'paired_n', 'rep_ratio_base', 'rep_diff')})
                    if mp['n'] != m['n']:                  # the baseline's ratio and the diff on fewer items
                        m['diff'] = mp['ratio'] - mp['base_ratio']
                per[kind].append(m)
                mrows.append({'system': s, 'baseline': b or '',
                              **{k: v for k, v in m.items() if not k.startswith('rep_')}})
            pts, lo, hi, mr = cross_language(per[kind], kind, reps=reps)
            gone = [lg for lg in LANGS if lg not in {p['lang'] for p in per[kind]}]   # no measured item in that language
            row = {'system': s, 'measure': NAME[kind], 'weight': WEIGHT[kind], 'languages': len(per[kind]),
                   'languages_missing': ','.join(gone),
                   'n_items': sum(p['n'] for p in per[kind]), 'n_missing_outputs': n_missing,
                   'complete': n_missing == 0, 'mean_ratio': mr, 'points_measured': pts, 'lo': lo, 'hi': hi,
                   'points': pts if n_missing == 0 else 0.0, 'baseline': ''}
            paired = [p for p in per[kind] if 'rep_diff' in p]
            if b and paired:
                rep_b = WEIGHT[kind] * np.mean([p['rep_ratio_base'] for p in paired], axis=0)
                srt = np.sort(rep_b)
                lo_i, hi_i = ci_positions(reps)
                d, dlo, dhi = cross_language_diff(per[kind], kind, reps)
                row.update({'baseline': b, 'paired_items': sum(p['paired_n'] for p in paired),
                            'baseline_points_measured': WEIGHT[kind] * float(np.mean([p['base_ratio'] for p in paired])),
                            'baseline_lo': float(srt[lo_i]), 'baseline_hi': float(srt[hi_i]),
                            'diff': d, 'diff_lo': dlo, 'diff_hi': dhi})
            prows.append(row)
    return mrows, prows


def fmt(v, nd=3):
    return '' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{nd}f}'


def report_md(mrows, prows, seed, n_items, real_missing):
    md = ['# Part 2: PS automatic measures (ratios to the real recordings)', '',
          f'Items: {n_items}. Bootstrap: PS Appendix A, seed {seed}, {S.BOOT_REPS} replicates, positions 24 / 974; each '
          'language resampled under its own key with the same draws for every system and the real recordings. '
          'Tools: microsoft/wavlm-base-plus-sv (cosine, enrollment vs clip), openai/whisper-large-v3 (language forced; '
          'CER after NFC, lowercase, punctuation removed, whitespace collapsed). Ratios kept in [0, 1]; a reference '
          'value <= 0 is replaced by the system\'s own value.', '']
    if real_missing:
        md += [f'**{real_missing} item(s) have no usable real recording and are left out of every measure.**', '']
    md += ['## Points', '', '| system | measure | points [95 % CI] | mean ratio | languages | items | missing outputs | '
           'baseline points [95 % CI] | system - baseline [95 % CI] |', '|---|---|---|---|---|---|---|---|---|']
    for p in prows:
        pts = f"{fmt(p['points_measured'])} [{fmt(p['lo'])}, {fmt(p['hi'])}]"
        if not p['complete']:
            pts += ' (incomplete: the part scores 0)'
        if p.get('languages_missing'):
            pts += f" (averaged over {p['languages']} of {len(LANGS)} languages; nothing measured in {p['languages_missing']})"
        bp = (f"{fmt(p['baseline_points_measured'])} [{fmt(p['baseline_lo'])}, {fmt(p['baseline_hi'])}]"
              if p.get('baseline') else '')
        df = f"{fmt(p['diff'], 4)} [{fmt(p['diff_lo'], 4)}, {fmt(p['diff_hi'], 4)}]" if p.get('baseline') else ''
        md.append(f"| {p['system']} | {p['measure']} | {pts} | {fmt(p['mean_ratio'])} | {p['languages']} | "
                  f"{p['n_items']} | {p['n_missing_outputs']} | {bp} | {df} |")
    md += ['', '## Per language', '', '| system | measure | language | n | system value [95 % CI] | real recordings '
           '[95 % CI] | ratio [95 % CI] | baseline ratio [95 % CI] | ratio diff [95 % CI] |',
           '|---|---|---|---|---|---|---|---|---|']
    for m in mrows:
        ref = f"{fmt(m['ref'])} [{fmt(m['ref_lo'])}, {fmt(m['ref_hi'])}]" + (' (<= 0: own value used)'
                                                                             if m['ref_replaced'] else '')
        b = (f"{fmt(m['base_ratio'])} [{fmt(m['base_ratio_lo'])}, {fmt(m['base_ratio_hi'])}]"
             if m.get('baseline') else '')
        d = f"{fmt(m['diff'], 4)} [{fmt(m['diff_lo'], 4)}, {fmt(m['diff_hi'], 4)}]" if m.get('baseline') else ''
        md.append(f"| {m['system']} | {NAME[m['kind']]} ({'mean cosine' if m['kind'] == 'sim' else 'mean CER'}) | "
                  f"{m['lang']} | {m['n']} | {fmt(m['own'])} [{fmt(m['own_lo'])}, {fmt(m['own_hi'])}] | {ref} | "
                  f"{fmt(m['ratio'])} [{fmt(m['ratio_lo'])}, {fmt(m['ratio_hi'])}] | {b} | {d} |")
    return '\n'.join(md) + '\n'


def aggregate(items, out, systems, baseline, seed):
    import pandas as pd
    ids = [it['item_id'] for it in items]
    det = {}
    for s in [REAL] + [x for x in systems + ([baseline] if baseline else []) if x]:
        if s in det:
            continue
        d = load_details(out, s, ids)
        if d is None:
            raise SystemExit(f'no measured slices for {s!r} under {Path(out) / "parts"} (run the measure stage)')
        det[s] = d
        d.to_csv(Path(out) / f'details_{safe(s)}.csv', index=False)
    real_missing = int((det[REAL].missing == 1).sum())
    mrows, prows = aggregate_tables(items, det, systems, baseline, seed)
    pd.DataFrame(mrows).to_csv(Path(out) / 'ps_measures.csv', index=False)
    pd.DataFrame(prows).to_csv(Path(out) / 'points.csv', index=False)
    (Path(out) / 'REPORT.md').write_text(report_md(mrows, prows, seed, len(items), real_missing), encoding='utf-8')
    for p in prows:
        print(f"{p['system']:>20} {p['measure']:<20} points {fmt(p['points'])} (measured {fmt(p['points_measured'])} "
              f"[{fmt(p['lo'])}, {fmt(p['hi'])}]; missing outputs {p['n_missing_outputs']})")
    print(f'-> {out}/REPORT.md, ps_measures.csv, points.csv, details_*.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['measure', 'aggregate', 'items'])
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--system', action='append', default=[],
                    help='measure: NAME=PATH (repeat); aggregate: NAME (repeat; default final and the baseline)')
    ap.add_argument('--baseline', default='zero_shot', help="aggregate: the paired baseline ('' for none)")
    ap.add_argument('--no-real', action='store_true', help='measure: skip the real recordings (already measured)')
    ap.add_argument('--exclude-team', default=None, help='drop the items of this team ID (our own speakers)')
    ap.add_argument('--answers', default=None,
                    help='the released answers folder; --items is then the items CSV of scripts/prepare_inputs.sh')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--seed', type=int, default=S.BOOT_SEED, help='bootstrap seed (default P2_BOOTSTRAP_SEED)')
    a = ap.parse_args()
    a.items, a.out = user_path(a.items), user_path(a.out)
    if a.answers:
        a.answers = user_path(a.answers)
    items = read_items(a.items, a.exclude_team, a.answers)
    if a.stage == 'items':
        if not a.answers:
            ap.error('items needs --answers')
        write_items(items, a.out)
        print(f'{len(items)} items -> {a.out}')
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.stage == 'measure':
        from include.seeding import seed_everything
        seed_everything(C.SEED)
        specs = parse_systems(a.system)
        sources = {} if a.no_real else {REAL: {it['item_id']: it['reference'] for it in items}}
        sources.update({k: output_paths(user_path(v), items) for k, v in specs.items()})
        if not sources:
            ap.error('nothing to measure')
        measure(items, sources, a.out, a.part, a.parts)
    else:
        systems = [s.split('=', 1)[0] for s in a.system] or ['final'] + ([a.baseline] if a.baseline else [])
        aggregate(items, a.out, systems, a.baseline or None, a.seed)


if __name__ == '__main__':
    main()
