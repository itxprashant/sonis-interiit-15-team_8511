"""Released Part 2 inputs -> the items CSV of src.inference.cli / src.inference.baseline_cli.

    python -m src.inference.prepare_inputs --inputs DIR --own-team TEAM --out items.csv
                                           [--team-id T] [--col ROLE=COLUMN ...] [--report report.json]

What the problem statement fixes (it fixes no file names or table columns):
  "Put the enrollment clips and the sentence text in inputs/. Put the reference recordings in answers/."
  "You synthesize every reference sentence for every pooled speaker except your own. An item is one reference
   sentence for one pooled speaker. Its target language is Hindi, Tamil or English."
  "The ID of a pooled item is team_id/item_id." "Team IDs and local item IDs use only ASCII letters, digits, periods,
   underscores and hyphens. Local IDs must be unique in their submitted collection."
  "A system must not need anything in answers/ to produce an output."
The system gets only the enrollment audio, its language, the text and the target language; the text is passed on
exactly as given (no normalisation, no stripping).

Layout read (anything under a folder named answers/ is never read):
  DIR/<team_id>/[part2|part_2/][inputs/]...   one folder per team, team id = folder name (the default); or
  --team-id T: DIR is one team's set (e.g. DIR/{inputs,answers}/, or the tables directly in DIR).
  Without --team-id, a DIR that itself looks like one team's set (a folder named inputs/ or answers/ in it, or tables
  directly in it) is refused with an error asking for --team-id, so that a folder name is never taken as a team id.
  A pooled table (tables directly in DIR with a team_id column) is refused too: split it per team folder.
Check that `teams` in the printed report are the real team IDs: they become the pooled keys, the seeds and the
Appendix A order.
Tables: every *.csv / *.tsv (UTF-8, BOM allowed) of a set. Columns are matched case-insensitively (spaces and hyphens
read as underscores) by role; --col ROLE=COLUMN overrides a role:
  item       item_id, id, utt_id, utterance_id, item
  sentence   sentence_id, sent_id, text_id
  text       text, sentence, sentence_text, target_text, target_sentence
  lang       target_language, target_lang, tgt_lang, tgt_language, tgt, sentence_language, text_language
  speaker    speaker_id, speaker, spk_id, spk, enrollee_id, enrollee, voice_id
  enrollment enrollment, enrollment_clip, enrollment_audio, enrollment_path, enrollment_wav, enrollment_file,
             enroll, enroll_audio, enroll_path, enroll_wav, enroll_clip, audio, audio_path, wav, wav_path, path,
             file, filename, clip, clip_path
  enroll_lang enrollment_language, enrollment_lang, enroll_lang, enroll_language, source_language, source_lang,
             src_lang, speaker_language
  team       team_id, team
A plain "language" / "lang" column is the target language in a table with text, the enrollment language in a table
without text (a speaker table). Language values: hi / hin / hindi, ta / tam / tamil, en / eng / english / en-in /
indian english (any case).

Items: a table with a text column is a sentence table. When some table names a speaker or enrollment per row (an item
table), only those rows are items and a bare sentence list is ignored. A row with its own enrollment (or a speaker found in a speaker
table) is one item. A sentence table with no speaker reference is crossed with the set's speakers: every sentence
whose language is not the speaker's enrollment language (each speaker records sentences "in each of the other two
languages"). Local item id: the item column; else the sentence id when it is unique in the set; else
<speaker>_<sentence id>. Enrollment language: the enroll_lang column (item row, then speaker table); if absent and the
speaker's target languages leave exactly one of hi / ta / en, that one (recorded as "deduced").

Output CSV: key (= team_id/item_id, the PS item id and the generation-seed key), team_id, item_id, speaker_id,
enrollment (RELATIVE to the --inputs folder), enroll_lang, enroll_lang_source, text, lang, out (= <team_id>/<item_id>.wav,
relative: the cli puts it under --out-dir), source (table), inputs_dir (the --inputs folder, relative to the output
CSV's folder; src.inference.cli resolves enrollment against it). No absolute path is written. Own team excluded. Every
decision taken is counted in the report.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROLES = {
    'item': ['item_id', 'id', 'utt_id', 'utterance_id', 'item'],
    'sentence': ['sentence_id', 'sent_id', 'text_id'],
    'text': ['text', 'sentence', 'sentence_text', 'target_text', 'target_sentence'],
    'lang': ['target_language', 'target_lang', 'tgt_lang', 'tgt_language', 'tgt', 'sentence_language',
             'text_language'],
    'speaker': ['speaker_id', 'speaker', 'spk_id', 'spk', 'enrollee_id', 'enrollee', 'voice_id'],
    'enrollment': ['enrollment', 'enrollment_clip', 'enrollment_audio', 'enrollment_path', 'enrollment_wav',
                   'enrollment_file', 'enroll', 'enroll_audio', 'enroll_path', 'enroll_wav', 'enroll_clip', 'audio',
                   'audio_path', 'wav', 'wav_path', 'path', 'file', 'filename', 'clip', 'clip_path'],
    'enroll_lang': ['enrollment_language', 'enrollment_lang', 'enroll_lang', 'enroll_language', 'source_language',
                    'source_lang', 'src_lang', 'speaker_language'],
    'team': ['team_id', 'team'],
}
PLAIN_LANG = ['language', 'lang', 'locale']
LANG = {'hi': 'hi', 'hin': 'hi', 'hindi': 'hi', 'hi_in': 'hi',
        'ta': 'ta', 'tam': 'ta', 'tamil': 'ta', 'ta_in': 'ta',
        'en': 'en', 'eng': 'en', 'english': 'en', 'en_in': 'en', 'indian_english': 'en',
        'bho': 'bho', 'bhojpuri': 'bho'}
AUDIO = ('.wav', '.flac', '.mp3', '.ogg', '.m4a', '.opus')
ID_OK = re.compile(r'^[A-Za-z0-9._-]+$')


def norm_col(c):
    return re.sub(r'[\s\-]+', '_', c.strip().lstrip('﻿').lower())


def norm_lang(v):
    return LANG.get(norm_col(v or ''))


def read_table(path):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh, delimiter='\t' if path.suffix.lower() == '.tsv' else ','))
    return rows


def roles_of(header, overrides):
    """{role: column name} for one table."""
    cols = {norm_col(c): c for c in header if c is not None}
    got = {}
    for role, names in ROLES.items():
        if role in overrides and overrides[role] in header:
            got[role] = overrides[role]
            continue
        for n in names:
            if n in cols:
                got[role] = cols[n]
                break
    plain = next((cols[n] for n in PLAIN_LANG if n in cols), None)
    if plain:
        if 'text' in got and 'lang' not in got:
            got['lang'] = plain
        elif 'text' not in got and 'enroll_lang' not in got:
            got['enroll_lang'] = plain
    return got


def tables(root):
    return sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.csv', '.tsv') and p.is_file()
                  and 'answers' not in [x.lower() for x in p.relative_to(root).parts[:-1]])


def set_root(team_dir):
    d = team_dir
    for sub in ('part2', 'part_2', 'Part2', 'Part_2'):
        if (d / sub).is_dir():
            d = d / sub
            break
    return d / 'inputs' if (d / 'inputs').is_dir() else d


def find_audio(value, bases, root):
    v = (value or '').strip()
    if not v:
        return None
    for b in bases:
        cand = Path(v) if Path(v).is_absolute() else b / v
        for c in (cand, cand.with_name(cand.name + '.wav')):
            if c.is_file():
                return c.resolve()
    hits = [p for p in root.rglob(Path(v).name) if p.is_file()] or \
           [p for p in root.rglob(Path(v).name + '.wav') if p.is_file()]
    return hits[0].resolve() if len(hits) == 1 else None


def audio_for_speaker(spk, root):
    hits = [p for p in root.rglob('*') if p.suffix.lower() in AUDIO and p.is_file()
            and 'answers' not in [x.lower() for x in p.relative_to(root).parts[:-1]]
            and (p.stem == spk or p.parent.name == spk)]
    return hits[0].resolve() if len(hits) == 1 else None


def items_of_set(team, root, overrides, note, errors):
    """-> list of item dicts of one team's set."""
    speakers, sentences = {}, []
    for t in tables(root):
        rows = read_table(t)
        if not rows:
            continue
        r = roles_of(list(rows[0]), overrides)
        for i, row in enumerate(rows):
            g = {k: row.get(c) for k, c in r.items()}
            if 'text' in r:
                sentences.append((t, i, g))
            elif 'speaker' in r or 'enrollment' in r:
                spk = (g.get('speaker') or Path(g.get('enrollment') or '').stem).strip()
                speakers[spk] = {'enrollment': find_audio(g.get('enrollment'), [t.parent, root], root)
                                 if g.get('enrollment') else None,
                                 'enroll_lang': norm_lang(g.get('enroll_lang')), 'src': t}
    out = []
    for t, i, g in sentences:
        lang = norm_lang(g.get('lang'))
        if not lang:
            errors.append(f"{team}: {t.name} row {i + 2}: target language {g.get('lang')!r} not recognised")
            continue
        crossed = not (g.get('enrollment') or g.get('speaker'))
        if not crossed:
            targets = [((g.get('speaker') or Path(g.get('enrollment') or '').stem).strip(), g)]
        else:
            targets = [(s, g) for s in speakers]
            note['sentence row crossed with every speaker of the set (no speaker column)'] += 1
        for spk, g2 in targets:
            sp = speakers.get(spk, {})
            enr = find_audio(g2.get('enrollment'), [t.parent, root], root) if g2.get('enrollment') else None
            enr = enr or sp.get('enrollment') or audio_for_speaker(spk, root)
            el, src = norm_lang(g2.get('enroll_lang')), 'given'
            el = el or sp.get('enroll_lang')
            out.append({'team_id': team, 'speaker_id': spk, 'enrollment': enr, 'enroll_lang': el,
                        'enroll_lang_source': src if el else '', 'text': g2.get('text') if g2.get('text') is not None
                        else '', 'lang': lang, 'item': (g2.get('item') or '').strip(),
                        'sentence': (g2.get('sentence') or '').strip(), 'source': t.name, 'row': i + 2,
                        'crossed': crossed})
    # an item table (rows that name their speaker / enrollment) is authoritative: a bare sentence list in the same
    # set is then only a reference and is not crossed with the speakers
    if any(not o['crossed'] for o in out) and any(o['crossed'] for o in out):
        note['sentence list ignored: the set has an item table'] += 1
        out = [o for o in out if not o['crossed']]
    # a crossed sentence is read only by speakers of the other languages
    out = [o for o in out if not (o['crossed'] and o['enroll_lang'] == o['lang'])]
    # deduce a missing enrollment language: the one of hi / ta / en the speaker's targets leave out
    for spk in sorted({o['speaker_id'] for o in out if not o['enroll_lang']}):
        left = {'hi', 'ta', 'en'} - {o['lang'] for o in out if o['speaker_id'] == spk}
        if len(left) == 1:
            el = next(iter(left))
            for o in out:
                if o['speaker_id'] == spk:
                    o['enroll_lang'], o['enroll_lang_source'] = el, 'deduced'
            note["enrollment language deduced (the one of hi/ta/en not among the speaker's targets)"] += 1
    # local item ids
    sent_counts = Counter(o['sentence'] for o in out if o['sentence'])
    for o in out:
        if o['item']:
            o['item_id'] = o['item']
        elif o['sentence'] and sent_counts[o['sentence']] == 1:
            o['item_id'] = o['sentence']
            note['item id = sentence id (no item id column)'] += 1
        elif o['sentence']:
            o['item_id'] = f"{o['speaker_id']}_{o['sentence']}"
            note['item id = <speaker>_<sentence id> (no item id column, sentence ids repeat)'] += 1
        else:
            o['item_id'] = ''
            errors.append(f"{team}: {o['source']} row {o['row']}: no item id and no sentence id")
    return out


SET_FOLDERS = ('inputs', 'answers')       # folder names of ONE team's set, never team ids


def team_sets(inputs, team_id=None, overrides=None):
    """[(team id, set root)] of a released inputs folder (see the module help)."""
    inputs = Path(inputs).resolve()
    if team_id:
        return [(team_id, set_root(inputs))]
    direct = sorted(inputs.glob('*.csv')) + sorted(inputs.glob('*.tsv'))
    pooled = [t for t in direct if read_table(t) and 'team' in roles_of(list(read_table(t)[0]), overrides or {})]
    if pooled:
        raise SystemExit(f'{pooled[0].name}: a pooled table with a team column; split it per team folder '
                         f'or pass --team-id per set (not supported in one call)')
    subs = [d for d in sorted(inputs.iterdir()) if d.is_dir()]
    if direct or any(d.name.lower() in SET_FOLDERS for d in subs):
        raise SystemExit(f'{inputs.name}/ looks like ONE team\'s set (it holds '
                         + ('tables' if direct else 'an inputs/ or answers/ folder')
                         + ' directly), not one folder per team: pass --team-id <that team\'s id>, or give the '
                         'folder that holds one folder per team')
    return [(d.name, set_root(d)) for d in subs if d.name.lower() != 'answers']


def rel(path, base):
    """path relative to base, POSIX separators (never absolute)."""
    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


def prepare(inputs, own_team, team_id=None, overrides=None):
    """-> (rows, report). Raises SystemExit listing every item that cannot be made. Enrollment paths are relative to
    the inputs folder."""
    inputs = Path(inputs).resolve()
    overrides = overrides or {}
    note, errors, items = Counter(), [], []
    sets = team_sets(inputs, team_id, overrides)
    teams = []
    for team, root in sets:
        if team == str(own_team):
            note['own team excluded'] += 1
            continue
        if not ID_OK.match(team):
            errors.append(f'team id {team!r} has characters outside [A-Za-z0-9._-]')
        teams.append(team)
        items += items_of_set(team, root, overrides, note, errors)
    rows, seen = [], set()
    for o in items:
        key = f"{o['team_id']}/{o['item_id']}"
        where = f"{key} ({o['source']} row {o['row']})"
        if o['item_id'] and not ID_OK.match(o['item_id']):
            errors.append(f'{where}: item id has characters outside [A-Za-z0-9._-]')
        if key in seen:
            errors.append(f'{where}: duplicate item id')
        seen.add(key)
        if not o['enrollment']:
            errors.append(f"{where}: enrollment audio of speaker {o['speaker_id']!r} not found")
        if o['enroll_lang'] not in ('hi', 'ta', 'en'):
            errors.append(f"{where}: enrollment language unknown ({o['enroll_lang']!r})")
        if o['lang'] not in ('hi', 'ta', 'en'):
            note[f"target language {o['lang']} (not hi/ta/en; generated anyway)"] += 1
        rows.append({'key': key, 'team_id': o['team_id'], 'item_id': o['item_id'], 'speaker_id': o['speaker_id'],
                     'enrollment': rel(o['enrollment'], inputs) if o['enrollment'] else '', 'enroll_lang': o['enroll_lang'] or '',
                     'enroll_lang_source': o['enroll_lang_source'], 'text': o['text'], 'lang': o['lang'],
                     'out': f"{o['team_id']}/{o['item_id']}.wav", 'source': f"{o['team_id']}/{o['source']}"})
    if errors:
        raise SystemExit('cannot prepare the items:\n  ' + '\n  '.join(errors[:200]))
    rows.sort(key=lambda r: r['key'].encode('utf-8'))
    report = {'teams': teams, 'items': len(rows),
              'per_team_lang': {f"{t}/{lang}": n for (t, lang), n in sorted(Counter(
                  (r['team_id'], r['lang']) for r in rows).items())},
              'enroll_lang': dict(Counter(r['enroll_lang'] for r in rows)), 'decisions': dict(note)}
    return rows, report


FIELDS = ['key', 'team_id', 'item_id', 'speaker_id', 'enrollment', 'enroll_lang', 'enroll_lang_source', 'text', 'lang',
          'out', 'source', 'inputs_dir']


def write_items(rows, out, inputs):
    """Write the items CSV; inputs_dir = the inputs folder relative to the CSV's folder (no absolute path)."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    d = rel(inputs, Path(out).parent)
    if d.split('/').count('..') > 3:
        print(f'WARNING: the inputs folder is far from {Path(out).parent} ({d}); keep the released folder next to the '
              'outputs (e.g. <repository root>/released/) so that this CSV names no outside folders', flush=True)
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows({**r, 'inputs_dir': d} for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--own-team', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--team-id')
    ap.add_argument('--col', action='append', default=[], help='ROLE=COLUMN (repeatable)')
    ap.add_argument('--report')
    a = ap.parse_args()
    ov = dict(c.split('=', 1) for c in a.col)
    bad = sorted(set(ov) - set(ROLES))
    if bad:
        ap.error(f'unknown roles {bad}; roles: {sorted(ROLES)}')
    rows, report = prepare(a.inputs, a.own_team, a.team_id, ov)
    write_items(rows, a.out, a.inputs)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f'{len(rows)} items -> {a.out}')


if __name__ == '__main__':
    main()
