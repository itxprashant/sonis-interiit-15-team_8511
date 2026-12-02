"""Export compact saved results on the cluster, or regenerate the local table.

Remote: python table_analysis.py --export-run RUN_DIR --export-dir EXPORT_DIR
Local: .venv/bin/python src_pipeline_text_lid/results/transcribed_173161/table_analysis.py
No inference runs. Joins use original audio filenames, not incompatible indices.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def read(path):
    csv.field_size_limit(100_000_000)
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def write(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def export(run,out):
    out.mkdir(parents=True,exist_ok=True)
    wanted=['file','idx','split','source_audio_filename','source_shard','source_row','reference_raw',
            'reference','reference_usable','hypothesis','asr_status','selected_mean_log_probability',
            'postasr_3a','postasr_final','processed_hypothesis','postprocess_applied']
    for name,relative in [('asr_all.csv','asr/selected_max_mean_log_probability.csv'),
                          ('post_selected.csv','post_asr/selected.csv')]:
        rows=read(run/relative);fields=[k for k in wanted if k in rows[0]]
        write(out/name,[{k:r[k] for k in fields} for r in rows])
        print(name,len(rows),flush=True)


def analyze(folder):
    root=Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root))
    from src_pipeline_text_lid.evaluate import clean_reference,norm_light,wer_cer
    baseline_path=root/'dataset/ASR_CORE_27HRS_BHOJPURI_per_clip_wer_cer.csv'
    mapping=read(root/'dataset/vaani_bhojpuri_27hr_audio_name_map.csv')
    names={(r['split'],r['idx']):r['original_audio_filename'] for r in mapping}
    base=[r for r in read(baseline_path) if r.get('status')=='scored']
    baseline={}
    for r in base:
        name=names[r['split'],r['idx']]
        assert name not in baseline,name
        baseline[name]=r
    asr=read(folder/'asr_all.csv');post=read(folder/'post_selected.csv')
    keep=[r for r in post if r['reference_usable'].lower() not in ('false','0') and clean_reference(r['reference']) and norm_light(clean_reference(r['reference']))]
    assert len(keep)==10452
    keep_names={r['source_audio_filename'] for r in keep}
    assert len(keep_names)==len(keep) and keep_names<=set(baseline)
    # Hold references constant to avoid attributing reference cleaning to ASR.
    mismatches=[]
    for r in keep:
        b=baseline[r['source_audio_filename']]
        if norm_light(clean_reference(b['reference']))!=norm_light(clean_reference(r['reference'])):
            mismatches.append(dict(file=r['source_audio_filename'],baseline_reference=b['reference'],current_reference=r['reference']))
    stats={}
    def score(name,rows,hyp,ref='reference'):
        clean=[(r,clean_reference(r[ref])) for r in rows]
        clean=[(r,t) for r,t in clean if t and norm_light(t)]
        w,c,z,n=wer_cer([t for _,t in clean],[r[hyp] for r,_ in clean])
        stats[name]=dict(clips=n,wer=100*w,cer=100*c,zero_wer_pct=100*z)
    score('baseline_all',base,'asr_output')
    score('baseline_removed',[b for name,b in baseline.items() if name not in keep_names],'asr_output')
    paired=[{**r,'baseline_hypothesis':baseline[r['source_audio_filename']]['asr_output'],
             'baseline_split':baseline[r['source_audio_filename']]['split'],
             'baseline_idx':baseline[r['source_audio_filename']]['idx']} for r in keep]
    score('baseline_kept_same_current_references',paired,'baseline_hypothesis')
    score('pipeline_asr_kept',paired,'hypothesis')
    score('pipeline_rules_kept',paired,'postasr_3a')
    score('pipeline_final_kept',paired,'processed_hypothesis')
    test=[r for r in paired if r['baseline_split']=='test']
    score('test_baseline_kept',test,'baseline_hypothesis')
    score('test_pipeline_asr',test,'hypothesis')
    score('test_pipeline_rules',test,'postasr_3a')
    score('test_pipeline_final',test,'processed_hypothesis')
    summary=dict(metrics=stats,source_reference_mismatches_after_light=len(mismatches),
        postprocess_applied_among_scored=sum(r['postprocess_applied']=='True' for r in paired),
        postprocess_applied_among_test=sum(r['postprocess_applied']=='True' for r in test),
        source_csvs=dict(baseline=str(baseline_path),asr=str(folder/'asr_all.csv'),post=str(folder/'post_selected.csv')))
    (folder/'table_metrics.json').write_text(json.dumps(summary,indent=2))
    write(folder/'matched_scored_pairs.csv',paired)
    if mismatches:write(folder/'reference_mismatches.csv',mismatches)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export-run',type=Path)
    p.add_argument('--export-dir',type=Path)
    p.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    if a.export_run:export(a.export_run,a.export_dir)
    else:analyze(a.input_dir)
