"""Small I/O helpers shared by the repeatable classifier experiment."""
import csv
import hashlib
import json
from pathlib import Path

LABELS = {'speech_style': ['conversational_speech', 'read_speech'],
          'perceived_voice_gender': ['male', 'female'],
          'emotion': ['neutral', 'happy', 'sad', 'angry']}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def configuration(path, data):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError(f'Configuration changed: {path}; use a new output directory')
    atomic_json(path, data)


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def read_jsonl(path, repair=False):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open('rb+' if repair else 'rb') as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b'\n') and repair:
                f.truncate(start)
                break
            rows.append(json.loads(line))
    return rows
