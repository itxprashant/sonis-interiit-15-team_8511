"""Light text normalization and reproducible CSV/JSON helpers."""
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

LABELS = ('bhojpuri', 'hindi')
NORMALIZATION = 'unicode_nfc_and_whitespace_v1'


def normalize_text(text):
    if text is None:
        return ''
    if not isinstance(text, str):
        raise TypeError('Transcript must be a string')
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text)).strip()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not fields or len(set(fields)) != len(fields):
            raise ValueError(f'Empty or duplicate CSV columns: {path}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Malformed CSV rows: {path}')
    return fields, rows


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)
