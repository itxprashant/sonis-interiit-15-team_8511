"""Append-only row checkpoints; incomplete final writes are retried on restart."""
import hashlib
import json
import os
from pathlib import Path


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def resume_rows(records, journal, settings, process, valid=None, status_field='status'):
    """Yield saved successful rows or compute them; retry error rows.

    One writer per run directory is required. A partial trailing JSON line is
    truncated. Completed rows survive cancellation; output CSVs are regenerated
    atomically from the journal. Settings changes require a new run directory.
    """
    journal = Path(journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    config = journal.with_suffix('.config.json')
    if config.exists():
        if json.loads(config.read_text()) != settings:
            raise ValueError(f'Checkpoint settings changed: {config}')
    elif journal.exists() and journal.stat().st_size:
        raise ValueError(f'Checkpoint lacks configuration: {journal}')
    else:
        atomic_json(config, settings)
    key = lambda row: (str(row.get('split', '')), str(row['idx']), row['file'])
    saved = {}
    if journal.exists():
        with journal.open('rb+') as stream:
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    stream.truncate(start)
                    break
                row = json.loads(line)
                saved[key(row)] = row
    with journal.open('a', encoding='utf-8') as stream:
        for i, record in enumerate(records, 1):
            row = saved.get(key(record))
            if row is None or row.get(status_field) == 'error' or (valid and not valid(row)):
                row = process(record)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                if i % 100 == 0:
                    os.fsync(stream.fileno())
            yield row
            if i == 1 or i % 100 == 0 or i == len(records):
                print(f'{journal.stem} [{i}/{len(records)}]', flush=True)
        os.fsync(stream.fileno())
