"""Released inputs -> the items CSV of the Part 1 voice test (CPU, seconds): the 30 held-out Bhojpuri sentences chosen
by the seed, read in the voice of the one pooled Part 2 speaker chosen by the seed.

    python -m src.inference.prepare_part1_voice --sentences DIR_OR_CSV --speakers DIR --seed SEED --own-team TEAM
        --out items.csv [--part1-teams T1,T2,...] [--sentences-team T] [--speakers-team T] [--report report.json]
        [--col ROLE=COLUMN ...]

What the problem statement fixes (PS Part 1 "Voice", Appendix A):
  "The seed picks 30 held-out sentences in your language. It also picks one pooled Part 2 speaker from a team that
   does not work in your language. Every team in your language reads all 30 sentences in the voice of that speaker."
  part1_sentences: every pooled held-out sentence in your Part 1 language, m = 30. OUR OWN SENTENCES STAY CANDIDATES:
                   unlike part2_items_* and part3_*, Appendix A has no "except your own" here; every team in the
                   language reads the same 30, each pair "counts for both teams", and the organizers drop a team's own
                   sentences when they score that team ("Your score uses only the sentences that your team did not
                   write"). The report counts ours among the 30.
  part1_speaker:   every pooled Part 2 speaker from teams that do not work in your Part 1 language, or every pooled
                   speaker if there is none, m = 1.
  "The ID of a pooled item is team_id/item_id."
Selection is PS Appendix A exactly (src.evaluation.bootstrap.ps_select: candidates sorted by SHA-256 of
"seed|selection|id" read as an unsigned integer, ties by ID in UTF-8 byte order, the first m), with the released seed.
The candidate IDs are team_id/sentence_id for the sentences and team_id/speaker_id for the speakers.

--sentences: the released pooled Part 1 held-out sentences of the Part 1 language (Bhojpuri): a folder with one folder
  per team (DIR/<team_id>/[part1|part_1/][inputs/]*.csv; team id = folder name), or one team's set with
  --sentences-team T, or a table (file, or tables directly in DIR) with a team_id column. Columns by role as in
  src.inference.prepare_inputs (item / sentence id, text, language); a table with a language column keeps only its
  Bhojpuri rows (bho / bhojpuri). Anything under a folder named answers/ is never read.
--speakers: the released Part 2 inputs (one folder per team; the same layout as scripts/prepare_inputs.sh). A speaker
  is a row of a speaker table, or a speaker named by an item table; enrollment clip and enrollment language as in
  prepare_inputs (the enrollment language may be deduced from the speaker's target languages there);
  --speakers-team T when --speakers is one team's set.
Teams that work in the Part 1 language = the teams of the pooled Bhojpuri sentences, plus --own-team, plus
--part1-teams (a comma list, for a Bhojpuri team that wrote no sentence).

Output CSV (the batch CSV of src.inference.cli, run with --system final and with --system voice_gain_baseline): key
(= team_id/sentence_id, the generation-seed key), team_id, item_id, rank (selection order), speaker (pooled speaker
id), enrollment (relative to --speakers), enroll_lang, text (exactly as released), lang = bho, out
(= <team_id>/<item_id>.wav under --out-dir), inputs_dir (the --speakers folder relative to the CSV's folder). No
absolute path is written. The report (printed, and --report) gives the seed, the candidate counts, the Part 1 teams,
the chosen speaker and the chosen sentence IDs.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.bootstrap import ps_select  # noqa: E402
from src.inference.prepare_inputs import (ID_OK, ROLES, audio_for_speaker, find_audio, items_of_set, norm_lang,  # noqa: E402
                                          read_table, rel, roles_of, tables, team_sets)

M_SENTENCES = 30
M_SPEAKER = 1
SEL_SENTENCES = 'part1_sentences'
SEL_SPEAKER = 'part1_speaker'
PART1_LANG = 'bho'
FIELDS = ['key', 'team_id', 'item_id', 'rank', 'speaker', 'enrollment', 'enroll_lang', 'text', 'lang', 'out',
          'inputs_dir']


# ------------------------------------------------------------------------------------------------ sentences
def part1_root(team_dir):
    d = team_dir
    for sub in ('part1', 'part_1', 'Part1', 'Part_1'):
        if (d / sub).is_dir():
            d = d / sub
            break
    return d / 'inputs' if (d / 'inputs').is_dir() else d


def sentence_rows(table, team, overrides, note):
    """[(team, item id, text)] of one table: Bhojpuri rows only when it has a language column."""
    rows = read_table(table)
    if not rows:
        return []
    r = roles_of(list(rows[0]), overrides)
    if 'text' not in r:
        return []
    out = []
    for i, row in enumerate(rows):
        g = {k: row.get(c) for k, c in r.items()}
        if 'lang' in r and norm_lang(g.get('lang')) != PART1_LANG:
            note['sentence rows of another language skipped'] += 1
            continue
        t = (g.get('team') or '').strip() if 'team' in r else team
        item = (g.get('item') or g.get('sentence') or '').strip()
        if not t or not item:
            raise SystemExit(f'{table.name} row {i + 2}: no team id or no sentence id')
        out.append((t, item, g.get('text') if g.get('text') is not None else ''))
    return out


def pooled_sentences(src, team_id=None, overrides=None, note=None):
    """{team_id/item_id: (team, item, text)} of the released pooled held-out sentences."""
    src, overrides, note = Path(src).resolve(), overrides or {}, note if note is not None else Counter()
    found = []
    if src.is_file():
        found = sentence_rows(src, team_id, overrides, note)
    elif team_id:
        for t in tables(part1_root(src)):
            found += sentence_rows(t, team_id, overrides, note)
    else:
        direct = sorted(src.glob('*.csv')) + sorted(src.glob('*.tsv'))
        if direct:
            for t in direct:
                rows = read_table(t)
                if rows and 'team' not in roles_of(list(rows[0]), overrides):
                    raise SystemExit(f'{t.name}: tables directly in {src.name}/ without a team_id column; pass '
                                     '--sentences-team <their team id>, or give the folder of one folder per team')
                found += sentence_rows(t, None, overrides, note)
        else:
            for d in sorted(x for x in src.iterdir() if x.is_dir() and x.name.lower() != 'answers'):
                for t in tables(part1_root(d)):
                    found += sentence_rows(t, d.name, overrides, note)
    out, errors = {}, []
    for team, item, text in found:
        key = f'{team}/{item}'
        if not (ID_OK.match(team) and ID_OK.match(item)):
            errors.append(f'{key}: id has characters outside [A-Za-z0-9._-]')
        if key in out:
            errors.append(f'{key}: duplicate sentence id')
        out[key] = (team, item, text)
    if errors:
        raise SystemExit('pooled sentences:\n  ' + '\n  '.join(errors[:50]))
    if not out:
        raise SystemExit(f'no Bhojpuri held-out sentence found in {src}')
    return out


# ------------------------------------------------------------------------------------------------ speakers
def pooled_speakers(inputs, overrides=None, team_id=None):
    """{team_id/speaker_id: {'team', 'speaker', 'enrollment' (absolute or None), 'enroll_lang'}} of the released Part 2
    inputs (one folder per team; or one team's set with team_id)."""
    overrides = overrides or {}
    out = {}
    for team, root in team_sets(inputs, team_id, overrides):
        spk = {}
        for t in tables(root):
            rows = read_table(t)
            if not rows:
                continue
            r = roles_of(list(rows[0]), overrides)
            if 'text' in r or not ('speaker' in r or 'enrollment' in r):
                continue
            for row in rows:
                g = {k: row.get(c) for k, c in r.items()}
                s = (g.get('speaker') or Path(g.get('enrollment') or '').stem).strip()
                if s:
                    spk[s] = {'enrollment': find_audio(g.get('enrollment'), [t.parent, root], root)
                              if g.get('enrollment') else None, 'enroll_lang': norm_lang(g.get('enroll_lang'))}
        for it in items_of_set(team, root, overrides, Counter(), []):   # speakers named by item tables
            s = it['speaker_id']
            if not s:
                continue
            e = spk.setdefault(s, {'enrollment': None, 'enroll_lang': None})
            e['enrollment'] = e['enrollment'] or it['enrollment']
            e['enroll_lang'] = e['enroll_lang'] or it['enroll_lang']
        for s, e in spk.items():
            e['enrollment'] = e['enrollment'] or audio_for_speaker(s, root)
            out[f'{team}/{s}'] = {'team': team, 'speaker': s, **e}
    if not out:
        raise SystemExit(f'no pooled Part 2 speaker found in {inputs}')
    return out


# ------------------------------------------------------------------------------------------------ selection
def select(sentences, speakers, seed, part1_teams):
    """Appendix A part1_sentences (m = 30) and part1_speaker (m = 1). Returns (sentence keys in order, speaker key,
    speaker candidates)."""
    if int(seed) < 0:
        raise SystemExit('the seed is a nonnegative integer')
    seed = int(seed)
    chosen = ps_select(list(sentences), SEL_SENTENCES, M_SENTENCES, seed)
    cands = [k for k, v in speakers.items() if v['team'] not in part1_teams] or list(speakers)
    spk = ps_select(cands, SEL_SPEAKER, M_SPEAKER, seed)[0]
    return chosen, spk, cands


def build(sentences_src, speakers_src, seed, own_team=None, part1_teams=(), sentences_team=None, overrides=None,
          speakers_team=None, drop=()):
    """-> (rows, report); enrollment relative to speakers_src. drop: sentence keys or item ids the organisers'
    listeners rejected (PS: "take the next sentence in hash order"); they leave the candidates before the selection,
    so ps_select returns the next sentences in the same hash order."""
    note = Counter()
    sents = pooled_sentences(sentences_src, sentences_team, overrides, note)
    drop = {str(d) for d in drop}
    gone = [k for k, v in sents.items() if k in drop or str(v[1]) in drop]
    unknown = sorted(drop - set(gone) - {str(sents[k][1]) for k in gone})
    if unknown:
        raise SystemExit(f'--drop: not in the sentence pool: {unknown}')
    for k in gone:
        del sents[k]
    if gone:
        note[f'dropped as rejected (--drop): {len(gone)}'] += 1
    own = [k for k, v in sents.items() if own_team is not None and v[0] == str(own_team)]
    if own:                       # kept (Appendix A part1_sentences has no "except your own"; scoring drops them)
        note[f'own team {own_team}: {len(own)} of its sentences in the pool (kept as candidates)'] += 1
    spks = pooled_speakers(speakers_src, overrides, speakers_team)
    teams1 = sorted({v[0] for v in sents.values()} | ({str(own_team)} if own_team else set()) | set(part1_teams))
    chosen, spk, cands = select(sents, spks, seed, set(teams1))
    sp = spks[spk]
    if not sp['enrollment']:
        raise SystemExit(f'{spk}: the chosen speaker has no enrollment clip in {speakers_src}')
    if sp['enroll_lang'] not in ('hi', 'ta', 'en'):
        raise SystemExit(f"{spk}: the chosen speaker's enrollment language is unknown ({sp['enroll_lang']!r})")
    rows = []
    for rank, k in enumerate(chosen, 1):
        team, item, text = sents[k]
        rows.append({'key': k, 'team_id': team, 'item_id': item, 'rank': rank, 'speaker': spk,
                     'enrollment': rel(sp['enrollment'], speakers_src), 'enroll_lang': sp['enroll_lang'],
                     'text': text, 'lang': PART1_LANG, 'out': f'{team}/{item}.wav'})
    if len(chosen) < M_SENTENCES:
        note[f'only {len(chosen)} pooled sentences (< {M_SENTENCES}): all taken'] += 1
    report = {'seed': int(seed), 'dropped': sorted(gone), 'sentence_candidates': len(sents), 'own_sentences_in_pool': len(own),
              'own_sentences_selected': sum(k in set(own) for k in chosen), 'sentences': chosen,
              'sentences_per_team': dict(Counter(sents[k][0] for k in chosen)),
              'part1_teams': teams1, 'speaker_candidates': len(cands),
              'speaker_candidates_outside_part1_teams': all(spks[c]['team'] not in teams1 for c in cands),
              'speaker': spk, 'speaker_enroll_lang': sp['enroll_lang'], 'decisions': dict(note)}
    return rows, report


def write_items(rows, out, speakers_src):
    import csv
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    d = rel(speakers_src, Path(out).parent)
    if d.split('/').count('..') > 3:
        print(f'WARNING: the inputs folder is far from {Path(out).parent} ({d}); keep the released folder next to the '
              'outputs (e.g. <repository root>/released/) so that this CSV names no outside folders', flush=True)
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows({**r, 'inputs_dir': d} for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sentences', required=True)
    ap.add_argument('--speakers', required=True)
    ap.add_argument('--seed', required=True, type=int, help='the seed released with the final inputs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--own-team', required=True, help='our team id as the released folders spell it: a Bhojpuri '
                    'team, so our speakers are not candidates; our sentences stay candidates (Appendix A)')
    ap.add_argument('--part1-teams', default='', help='comma list of further teams working in Bhojpuri')
    ap.add_argument('--sentences-team', help='--sentences is ONE team\'s set: its team id')
    ap.add_argument('--speakers-team', help='--speakers is ONE team\'s Part 2 set: its team id')
    ap.add_argument('--report')
    ap.add_argument('--col', action='append', default=[], help='ROLE=COLUMN (repeatable)')
    ap.add_argument('--drop', default='', help='comma list of sentence keys or item ids rejected by the organisers\' '
                    'listeners: the next sentences in hash order replace them (PS Part 1 voice test)')
    a = ap.parse_args()
    ov = dict(c.split('=', 1) for c in a.col)
    bad = sorted(set(ov) - set(ROLES))
    if bad:
        ap.error(f'unknown roles {bad}; roles: {sorted(ROLES)}')
    extra = [t.strip() for t in a.part1_teams.split(',') if t.strip()]
    drop = [d.strip() for d in a.drop.split(',') if d.strip()]
    rows, report = build(a.sentences, a.speakers, a.seed, a.own_team, extra, a.sentences_team, ov, a.speakers_team,
                         drop)
    write_items(rows, a.out, a.speakers)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f'{len(rows)} items -> {a.out}')


if __name__ == '__main__':
    main()
