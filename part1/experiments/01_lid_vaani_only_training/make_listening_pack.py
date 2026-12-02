"""Blind listening pack for choosing the Hindi/Bhojpuri threshold of ref_v3.

200 clips from the full Vaani Bhojpuri pool (amplitude-processed WAVs the pipeline sees): 40 per ref_v3 P(hindi) band
[0,.3) [.3,.5) [.5,.7) [.7,.9) [.9,1], within each band allocated across districts in proportion to the band's
clips (at least 1 where possible), random otherwise (seed 7); clips used to train/validate ref_v3 are excluded.
Output (local only, never uploaded): <out>/audio/clip_NNN.wav (copied unchanged, renamed, shuffled order),
<out>/listen.html (blind: no probability, district or transcript shown; labels saved in the browser's localStorage,
'Export CSV' downloads them), <out>/labels_template.csv, and <out>/answer_key.csv (kept apart; do not open while
listening).
"""
import argparse
import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

LID_REPORT = Path('<earlier_run>/vaani_490h/runs/full_1gpu8/lid/lid_report.csv')
BANDS = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0000001)]
CHOICES = ['Bhojpuri', 'Hindi', 'Mixed', 'Other language', 'No speech', "Can't tell"]


def allocate(counts, n):
    """Proportional allocation of n picks over districts (at least 1 per district while possible, never more than
    a district has)."""
    names, c = counts.index.tolist(), counts.to_numpy().astype(int)
    n = min(n, int(c.sum()))
    share = c / c.sum() * n
    k = np.minimum(np.floor(share).astype(int), c)
    k[(k == 0) & (c > 0)] = 1
    while k.sum() > n:
        k[int(np.argmax(k))] -= 1
    rest = share - k
    while k.sum() < n:
        i = int(np.argmax(np.where(k < c, rest, -np.inf)))
        k[i] += 1
        rest[i] = -np.inf
    return dict(zip(names, k))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool', type=Path, required=True, help='pool_predictions.csv of the model to audit')
    p.add_argument('--split', type=Path, required=True, help='split.csv of that model (train/valid clips excluded)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--per-band', type=int, default=40)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(f'{a.out} exists; use a new pack name')
    rng = np.random.default_rng(a.seed)
    pool = pd.read_csv(a.pool, usecols=['idx', 'file', 'district', 'duration_s', 'p_hindi', 'old_label'])
    paths = pd.read_csv(LID_REPORT, usecols=['idx', 'audio_path']).set_index('idx')['audio_path']
    used = set(pd.read_csv(a.split).query("split in ['train', 'valid']")['idx'])
    pool = pool[~pool['idx'].isin(used)]
    picks = []
    for lo, hi in BANDS:
        band = pool[(pool['p_hindi'] >= lo) & (pool['p_hindi'] < hi)]
        alloc = allocate(band['district'].value_counts(), a.per_band)
        for dist, k in alloc.items():
            g = band[band['district'] == dist]
            picks.append(g.iloc[rng.permutation(len(g))[:k]].assign(band=f'{lo:.1f}-{min(hi, 1):.1f}'))
    sel = pd.concat(picks).sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    sel['clip'] = [f'clip_{i:03d}' for i in range(1, len(sel) + 1)]
    (a.out / 'audio').mkdir(parents=True)
    for _, r in sel.iterrows():
        shutil.copy2(paths[r['idx']], a.out / 'audio' / f"{r['clip']}.wav")
    sel['audio_path'] = sel['idx'].map(paths)
    sel[['clip', 'idx', 'file', 'audio_path', 'district', 'duration_s', 'band', 'p_hindi', 'old_label']].to_csv(
        a.out / 'answer_key.csv', index=False)
    pd.DataFrame({'clip': sel['clip'], 'label': '', 'note': ''}).to_csv(a.out / 'labels_template.csv', index=False)

    rows = '\n'.join(
        f'<tr><td>{html.escape(c)}</td><td><audio controls preload="none" src="audio/{html.escape(c)}.wav"></audio></td>'
        f'<td class="opts" data-clip="{html.escape(c)}">' +
        ''.join(f'<label><input type="radio" name="{html.escape(c)}" value="{html.escape(o)}"> {html.escape(o)}</label>'
                for o in CHOICES) + '</td></tr>' for c in sel['clip'])
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Hindi or Bhojpuri</title>
<style>body{{font-family:sans-serif;margin:16px;background:#fff;color:#111}} td{{padding:4px 8px;border-bottom:1px solid #ddd}}
label{{margin-right:10px;white-space:nowrap}} #bar{{position:sticky;top:0;background:#f5f5f5;padding:8px}}</style></head><body>
<div id="bar"><b>Hindi or Bhojpuri?</b> Listen to each clip and pick the language mostly spoken.
<span id="count"></span> <button onclick="exportCsv()">Export CSV</button></div>
<p>Choose <i>Mixed</i> if both are used a lot, <i>Other language</i> for e.g. Maithili/Magahi/Bajjika/Bengali,
<i>No speech</i> for silence/noise. Your choices are saved in this browser automatically.</p>
<table>{rows}</table>
<script>
const KEY='hi_bho_pack_v1';
function load(){{try{{return JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{return {{}}}}}}
function save(s){{try{{localStorage.setItem(KEY,JSON.stringify(s))}}catch(e){{}}}}
let state=load();
document.querySelectorAll('input[type=radio]').forEach(r=>{{
  if(state[r.name]===r.value) r.checked=true;
  r.addEventListener('change',()=>{{state[r.name]=r.value;save(state);upd();}});}});
function upd(){{document.getElementById('count').textContent=Object.keys(state).length+' / {len(sel)} labelled';}}
function exportCsv(){{let rows=['clip,label'];document.querySelectorAll('td.opts').forEach(td=>{{
  const c=td.dataset.clip;rows.push(c+','+(state[c]||''));}});
  const b=new Blob([rows.join('\\n')+'\\n'],{{type:'text/csv'}});const u=URL.createObjectURL(b);
  const x=document.createElement('a');x.href=u;x.download='labels_hi_bho_pack_v1.csv';x.click();}}
upd();
</script></body></html>"""
    (a.out / 'listen.html').write_text(page, encoding='utf-8')
    summary = {'clips': len(sel), 'per_band': sel['band'].value_counts().sort_index().to_dict(),
               'districts': sel['district'].value_counts().to_dict(),
               'audio_minutes': float(sel['duration_s'].sum() / 60), 'seed': a.seed,
               'excluded_train_valid_clips': len(used)}
    (a.out / 'pack_info.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
