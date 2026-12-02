"""Package the trained encoder/head and tokenizer as an offline runtime model.

python -m src_pipeline_text_lid.export_text_lid --source PATH --output PATH
The original trained checkpoint remains unchanged. Runtime needs only the output
folder and this pipeline; no training code or base MLM weights are imported.
"""
import argparse
import json
import shutil
from pathlib import Path

from .checkpoint import atomic_json, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.is_relative_to(source):
        raise ValueError('Choose an independent model output directory')
    names = ['best.pt','config.json','encoder_config','tokenizer']
    files = [p for name in names for p in ([source/name] if (source/name).is_file()
             else sorted((source/name).rglob('*'))) if p.is_file()]
    for name in names:
        if not (source/name).exists():raise FileNotFoundError(source/name)
    expected = {str(p.relative_to(source)):fingerprint(p) for p in files}
    artifact = dict(task='hindi_bhojpuri_indicbert_transcript_lid',format_version=1,
        normalization='unicode_nfc_and_whitespace_v1',source=str(source),source_sha256=expected)
    marker = output/'artifact.json'
    if marker.exists() and json.loads(marker.read_text()) != artifact:
        raise ValueError('Different exported checkpoint exists; choose a new output folder')
    output.mkdir(parents=True,exist_ok=True)
    for relative, digest in expected.items():
        target = output/relative
        if not target.exists() or fingerprint(target)!=digest:
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/relative,target)
        if fingerprint(target)!=digest:raise RuntimeError(f'Copy checksum mismatch: {relative}')
    atomic_json(marker,artifact)
    return artifact


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'lid_transcript_based/runs/indicbert_local_v1')
    p.add_argument('--output',type=Path,default=ROOT/'model_final/text_lid_indicbert')
    a=p.parse_args()
    print(json.dumps(run(a.source,a.output),indent=2))
