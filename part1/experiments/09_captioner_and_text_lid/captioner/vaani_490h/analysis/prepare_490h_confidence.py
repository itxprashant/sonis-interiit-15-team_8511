"""Prepare compact text-only inputs on the cluster for local confidence analysis.

python prepare_inputs.py --root VAANI_490H --source ORIGINAL_PARQUET_DIR --out DIR
No audio bytes are read. Original shard names and row positions are preserved.
"""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import pyarrow.parquet as pq


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    target=a.out/'runs/full_1gpu8/post_asr/selected.csv'
    target.parent.mkdir(parents=True,exist_ok=True)
    fields=['idx','source_shard','source_row','source_audio_filename','audio_path','hypothesis',
            'processed_hypothesis','postprocess_applied','selected_raw_log_probability',
            'selected_generated_token_count','selected_mean_log_probability','mean_log_probability_per_token']
    original=a.root/'runs/full_1gpu8/post_asr/selected.csv'
    csv.field_size_limit(100_000_000)
    count=0
    with original.open() as f,target.open('w',newline='',encoding='utf-8') as g:
        writer=csv.DictWriter(g,fieldnames=fields);writer.writeheader()
        for r in csv.DictReader(f):
            writer.writerow({k:r[k] for k in fields});count+=1
    text=a.out/'source_text'
    text.mkdir(exist_ok=True)
    total=0;shards=[]
    for path in sorted(a.source.glob('*.parquet')):
        table=pq.read_table(path,columns=['audio.path','transcript','duration','isTranscriptionAvailable'])
        # read_table projects audio.path to a top-level path column. Rebuild the
        # nested struct so the local analysis sees the original schema shape.
        if 'path' in table.column_names and 'audio' not in table.column_names:
            import pyarrow as pa
            audio=pa.StructArray.from_arrays([table['path'].combine_chunks()],names=['path'])
            table=table.drop(['path']).append_column('audio',audio)
        pq.write_table(table,text/path.name,compression='zstd')
        total+=table.num_rows;shards.append(path.name)
    digest=hashlib.sha256()
    with original.open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):digest.update(data)
    info=dict(original_selected_csv=str(original),original_selected_sha256=digest.hexdigest(),
        source_parquet_dir=str(a.source),source_shards=shards,source_rows=total,selected_rows=count,
        exported_fields=fields,audio_bytes_read=False)
    (a.out/'input_provenance.json').write_text(json.dumps(info,indent=2))
    archive=a.out.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for name in ['runs','source_text','input_provenance.json']:tar.add(a.out/name,arcname=name)
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,**info)),flush=True)
