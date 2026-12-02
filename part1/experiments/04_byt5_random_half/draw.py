"""Seeded random 50% of ALL Vaani Bhojpuri clips get spelling rules + ByT5 (user's design, 2026-11-26: keep both
error types -- raw ASR and ByT5-corrected -- randomly mixed in the data). The draw is over all 287,492 clips, so it
does not change when a filter threshold changes. Clips drawn AND already corrected by the 490 h run reuse that output;
todo.csv lists the drawn clips that still need ByT5. smoke.csv = the first 200 of todo (speed test).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
t = pd.read_csv('../asr_all/all_transcripts.csv', dtype=str, keep_default_na=False,
                usecols=['idx', 'split', 'asr_hypothesis', 'asr_status', 'postprocess_applied'])
rng = np.random.default_rng(SEED)
n = len(t)
chosen = np.zeros(n, dtype=bool)
chosen[rng.permutation(n)[: n // 2]] = True
t['byt5_assigned'] = chosen
t['has_byt5'] = t['postprocess_applied'].str.lower().eq('true')
Path('manifests').mkdir(exist_ok=True)
t[['idx', 'byt5_assigned', 'has_byt5']].to_csv('manifests/byt5_assignment.csv', index=False)
todo = t[t['byt5_assigned'] & ~t['has_byt5']].rename(columns={'asr_hypothesis': 'hypothesis'})
todo[['split', 'idx', 'hypothesis', 'asr_status']].to_csv('manifests/todo.csv', index=False)
todo[['split', 'idx', 'hypothesis', 'asr_status']].head(200).to_csv('manifests/smoke.csv', index=False)
info = {'seed': SEED, 'clips': n, 'assigned': int(chosen.sum()),
        'assigned_and_already_corrected': int((t['byt5_assigned'] & t['has_byt5']).sum()),
        'assigned_needing_byt5': len(todo),
        'not_assigned_but_have_old_byt5 (ignored, raw ASR used)': int((~t['byt5_assigned'] & t['has_byt5']).sum()),
        'asr_status_not_ok_in_todo': int((todo['asr_status'] != 'ok').sum())}
Path('manifests/draw_info.json').write_text(json.dumps(info, indent=2) + '\n')
print(json.dumps(info, indent=2))
