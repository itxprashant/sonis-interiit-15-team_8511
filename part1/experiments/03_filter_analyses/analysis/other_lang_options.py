"""Middle-ground options for the other-language filter: drop a clip only if Vaani-LID's top-1 is a third language AND
its top-1 probability exceeds p. CER on human-transcribed clips + hours on the full pool, with and without the
chosen confidence cut-off (-0.28)."""
import json
import pandas as pd
f = pd.read_csv('../filters/filter_table.csv', dtype={'idx': str})
pc = pd.read_csv('results/per_clip.csv', dtype={'idx': str}, usecols=['idx', 'edits', 'ref_chars'])
f['duration_s'] = f['duration_s'].astype(float)
base = (f['vaani_s1'] <= 0.5) & f['passes_2s_gate'].astype(bool)
other = ~f['vaani_top1'].isin(['Bhojpuri', 'Hindi'])
conf = f['asr_mean_logprob'] >= -0.28
r = f.merge(pc, on='idx')
rb, rother, rconf = (r['vaani_s1'] <= .5) & r['passes_2s_gate'].astype(bool), ~r['vaani_top1'].isin(['Bhojpuri', 'Hindi']), r['asr_mean_logprob'] >= -0.28
cer = lambda m: round(float(r.loc[m, 'edits'].sum() / r.loc[m, 'ref_chars'].sum()), 4)
H = lambda m: round(float(f.loc[m, 'duration_s'].sum() / 3600), 1)
out = {}
for name, drop_f, drop_r in [('keep all other-language', other & False, rother & False)] + [
        (f'drop other-language with top1_prob > {p}', other & (f['vaani_top1_prob'] > p), rother & (r['vaani_top1_prob'] > p))
        for p in (0.9, 0.7, 0.5)] + [('drop all other-language', other, rother)]:
    out[name] = {'hours': H(base & ~drop_f), 'CER': cer(rb & ~drop_r),
                 'with_conf_-0.28': {'hours': H(base & ~drop_f & conf), 'CER': cer(rb & ~drop_r & rconf),
                                     'clips': int((base & ~drop_f & conf).sum())}}
print(json.dumps(out, indent=2))
