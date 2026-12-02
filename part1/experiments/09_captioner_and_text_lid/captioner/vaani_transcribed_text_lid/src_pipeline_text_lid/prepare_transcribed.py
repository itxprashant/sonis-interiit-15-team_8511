"""Select only already-transcribed Vaani rows, reusing existing RAW WAVs.

Reads text/flag/path/duration columns only, never audio bytes. Original global
indices and shard/row provenance are preserved. Rows need both a Yes flag and
nonempty source transcript. Unintelligible references still count as transcribed
audio but are marked unusable for evaluation by the existing reference policy.
"""
import argparse
import json
import math
from pathlib import Path

from .checkpoint import atomic_json
from .pre_asr import reference_metadata, write_csv


def run(parquet_dir, raw_audio_dir, output_dir, num_clips=None):
    import pyarrow.parquet as pq
    source, audio, out = map(lambda p:Path(p).resolve(),(parquet_dir,raw_audio_dir,output_dir))
    if num_clips is not None and num_clips<1:raise ValueError('num-clips must be positive')
    files = sorted(source.glob('*.parquet'))
    if not files:raise ValueError('No source Parquet shards')
    out.mkdir(parents=True,exist_ok=True)
    config = dict(source=str(source),raw_audio_dir=str(audio),num_clips=num_clips,
        sources=[[p.name,p.stat().st_size,p.stat().st_mtime_ns] for p in files],
        selection='flag_yes_and_nonempty_transcript',references='source_transcript_cleaned_by_pre_asr')
    saved=out/'prepare_config.json'
    if saved.exists() and json.loads(saved.read_text())!=config:
        raise ValueError('Preparation settings changed; use a new output directory')
    atomic_json(saved,config)
    rows=[];global_idx=0;flag_text_mismatches=0;examined=0;done=False
    for shard in files:
        row_idx=0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=2048,
                columns=['audio.path','duration','transcript','isTranscriptionAvailable']):
            for r in batch.to_pylist():
                idx, local_row = global_idx,row_idx
                global_idx+=1;row_idx+=1;examined+=1
                text=(r.get('transcript') or '').strip()
                flagged=str(r.get('isTranscriptionAvailable') or '').strip().lower() in ('yes','true','1')
                flag_text_mismatches+=flagged!=bool(text)
                if not flagged or not text:continue
                path=audio/shard.stem/f'{local_row:06d}.wav'
                if not path.is_file():raise FileNotFoundError(f'Missing raw WAV for transcribed clip: {path}')
                with path.open('rb') as f:header=f.read(12)
                if header[:4]!=b'RIFF' or header[8:12]!=b'WAVE':raise ValueError(f'Invalid raw WAV: {path}')
                original=(r.get('audio') or {}).get('path') or path.name
                duration=float(r['duration'])
                if not math.isfinite(duration) or duration<=0:raise ValueError(f'Invalid duration: {idx}')
                row=dict(idx=idx,split='train',file=Path(original).name,audio_path=str(path),
                    **reference_metadata({'transcript':text}),source_shard=shard.name,source_row=local_row,
                    source_audio_filename=original,duration_s=duration,source_transcription_available=r['isTranscriptionAvailable'])
                rows.append(row)
                if num_clips is not None and len(rows)>=num_clips:done=True;break
            if done:break
        if done:break
    if not rows:raise ValueError('No already-transcribed source clips')
    if num_clips is not None and len(rows)<num_clips:raise ValueError('Fewer transcribed clips than requested')
    if flag_text_mismatches:raise ValueError(f'{flag_text_mismatches} source flag/text inconsistencies; inspect before running')
    write_csv(out/'metadata.csv',list(rows[0]),rows)
    summary=dict(clips=len(rows),hours=sum(r['duration_s'] for r in rows)/3600,
        usable_references=sum(r['reference_usable'] for r in rows),source_rows_examined=examined,
        flag_text_mismatches=flag_text_mismatches,untranscribed_included=0,
        audio_dir=str(audio),metadata=str(out/'metadata.csv'),selection=config['selection'])
    atomic_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return out/'metadata.csv'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parquet-dir',type=Path,required=True)
    p.add_argument('--raw-audio-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--num-clips',type=int)
    a=p.parse_args();run(a.parquet_dir,a.raw_audio_dir,a.output_dir,a.num_clips)
