"""Step 2 on its own: donor retrieval for a list of enrollments (the code the pipeline uses; pipeline.select_donors).

    python -m src.inference.select_donors --in enrollments.csv --out picks.csv [--system final|voice_gain_baseline]
                                          [--preprocess] [--seed 42]

enrollments.csv columns: enrollment (wav), enroll_lang (hi / ta / en), lang (target: hi / ta / en / bho) (no
gender: the nearest speaker over both genders is taken). Without --preprocess the given audio is used as
the processed enrollment (it must already be denoised + loudness-processed); with --preprocess steps 0-1 run first.
picks.csv: enrollment, enroll_lang, lang, donor, donor_gender, score (centred ECAPA cosine), n_candidates
(target-language speakers below the guard), clips (JSON list: the donor clips converted, in order), texts.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from include import config as C  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--system', default='final', choices=sorted(C.SYSTEMS))
    ap.add_argument('--preprocess', action='store_true')
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    from src.inference import donor as DN
    from src.inference.pipeline import preprocess, select_donors, write_picks
    base = Path(a.inp).parent
    with open(a.inp, encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        e = Path(r['enrollment'])
        r['enrollment'] = str(e if e.is_absolute() else (base / e).resolve())
    proc = preprocess([r['enrollment'] for r in rows], seed=a.seed) if a.preprocess else {}
    for r in rows:
        r['processed'] = proc.get(r['enrollment'], r['enrollment'])
    picks = select_donors(rows, DN.Bank.load(C.SYSTEMS[a.system]['bank']))
    write_picks(picks, a.out)
    print(f'{len(picks)} picks -> {a.out}')


if __name__ == '__main__':
    main()
