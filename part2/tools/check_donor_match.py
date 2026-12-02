"""Donor-match check: recompute the donor picks of a reference run with this repository's selection code and bank
(src.inference.pipeline.select_donors, P2_LARGE_DIR/bank) and compare them item by item.

Reference = the per-shard item lists (<shards-dir>/<prefix>_<k>.json: key, speaker, gender, src, tgt, enroll,
enroll_clean = the processed enrollment the run used) and the per-shard result tables (<results-dir>/<prefix>_<k>.csv:
key, arm, donor, donor_score) of the run that generated with the final pipeline. The reference tables record the donor
id and score, not the clip list; the clip list a pick converts is the donor's `clips` row of the bank, so it is
compared against the reference bank's row (--ref-bank, optional) when given.

    python -m tools.check_donor_match --shards-dir S --results-dir R [--prefixes listenFL,listenBL,listenP2]
        [--arm clean] [--enroll-dir DIR] [--reprocess] [--ref-bank DIR] [--out donor_match.csv] [--seed 42]

--enroll-dir: read each processed enrollment as DIR/<file name of enroll_clean> instead of the recorded path.
--reprocess: ALSO run steps 0-1 of this repository on the recorded original enrollment (`enroll`) and pick from that
             (needs the DeepFilterNet environment); reported as a second set of columns.
Exit code 0 when every pick matches (donor id equal and |score difference| < 5e-4, the reference's 4-decimal rounding).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402

TOL = 5e-4


def load_reference(shards_dir, results_dir, prefixes, arm):
    """-> {(enroll_clean, src, tgt, gender): {"enroll", "enroll_clean", "src", "tgt", "gender", "donor", "score", "keys"}}"""
    ref = {}
    for pre in prefixes:
        for js in sorted(Path(shards_dir).glob(f'{pre}_*.json')):
            res = Path(results_dir) / f'{js.stem}.csv'
            if not res.exists():
                print(f'no results for {js.stem}: skipped')
                continue
            with open(res, encoding='utf-8', newline='') as fh:
                rows = {r['key']: r for r in csv.DictReader(fh) if r['arm'] == arm}
            for it in json.loads(js.read_text(encoding='utf-8')):
                r = rows.get(it['key'])
                if r is None:
                    continue
                k = (it['enroll_clean'], it['src'], it['tgt'], it['gender'][0])
                d = ref.setdefault(k, {'enroll': it['enroll'], 'enroll_clean': it['enroll_clean'], 'src': it['src'],
                                       'tgt': it['tgt'], 'gender': it['gender'][0], 'donor': r['donor'],
                                       'score': float(r['donor_score']), 'keys': [], 'conflict': False})
                d['keys'].append(it['key'])
                d['conflict'] |= d['donor'] != r['donor']
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shards-dir', required=True)
    ap.add_argument('--results-dir', required=True)
    ap.add_argument('--prefixes', default='listenFL,listenBL,listenP2')
    ap.add_argument('--arm', default='clean')
    ap.add_argument('--enroll-dir')
    ap.add_argument('--reprocess', action='store_true')
    ap.add_argument('--ref-bank')
    ap.add_argument('--system', default='final', choices=sorted(C.SYSTEMS))
    ap.add_argument('--out', default=str(C.WORK_DIR / 'donor_match.csv'))
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    import pandas as pd
    from src.inference import donor as DN
    from src.inference.pipeline import preprocess, select_donors
    ref = load_reference(a.shards_dir, a.results_dir, a.prefixes.split(','), a.arm)
    if not ref:
        raise SystemExit('no reference picks found')
    bank = DN.Bank.load(C.SYSTEMS[a.system]['bank'])
    ref_bank = pd.read_parquet(Path(a.ref_bank) / 'bank.parquet') if a.ref_bank else None
    vals = list(ref.values())
    rows = [{'processed': str(Path(a.enroll_dir) / Path(v['enroll_clean']).name) if a.enroll_dir else v['enroll_clean'],
             'enrollment': v['enroll'], 'enroll_lang': v['src'], 'lang': v['tgt']} for v in vals]
    picks = select_donors(rows, bank)
    picks2 = None
    if a.reprocess:
        proc = preprocess([v['enroll'] for v in vals], seed=a.seed)
        picks2 = select_donors([{**r, 'processed': proc[r['enrollment']]} for r in rows], bank)
    out, n_ok, n_ok2 = [], 0, 0
    for i, (v, p) in enumerate(zip(vals, picks)):
        ok = p['donor'] == v['donor'] and abs(p['score'] - v['score']) < TOL
        n_ok += ok
        row = {'enrollment': Path(v['enroll']).name, 'src': v['src'], 'tgt': v['tgt'], 'gender': v['gender'],
               'n_items': len(v['keys']), 'ref_donor': v['donor'], 'ref_score': v['score'],
               'ref_conflict': v['conflict'], 'new_donor': p['donor'], 'new_donor_gender': p['donor_gender'],
               'same_gender': p['donor_gender'] == v['gender'], 'new_score': round(p['score'], 6),
               'n_candidates': p['n_candidates'], 'new_clips': json.dumps(p['clips']), 'match': ok}
        if ref_bank is not None:
            rb = ref_bank[ref_bank.speaker == v['donor']]
            row['ref_clips'] = json.dumps([str(c) for c in rb.iloc[0].clips]) if len(rb) else ''
            row['clips_match'] = ok and row['ref_clips'] == row['new_clips']
        if picks2 is not None:
            q = picks2[i]
            ok2 = q['donor'] == v['donor'] and abs(q['score'] - v['score']) < TOL
            n_ok2 += ok2
            row.update({'reproc_donor': q['donor'], 'reproc_score': round(q['score'], 6), 'reproc_match': ok2})
        out.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f'{len(out)} (enrollment, target language) picks covering {sum(len(v["keys"]) for v in vals)} items: '
          f'{n_ok} match (donor id and score)' + (f'; clip lists equal for {sum(r["clips_match"] for r in out)}'
                                                  if ref_bank is not None else '')
          + (f'; after re-running steps 0-1: {n_ok2} match' if picks2 is not None else '') + f' -> {a.out}')
    for r in out:
        if not r['match']:
            print(f"  MISMATCH {r['enrollment']} {r['src']}->{r['tgt']}: ref {r['ref_donor']} {r['ref_score']:.4f}, "
                  f"new {r['new_donor']} {r['new_score']:.4f}")
    sys.exit(0 if n_ok == len(out) and (picks2 is None or n_ok2 == len(out)) else 1)


if __name__ == '__main__':
    main()
