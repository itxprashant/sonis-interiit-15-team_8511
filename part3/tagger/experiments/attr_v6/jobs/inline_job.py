"""Write train.sh with arms.tsv embedded (ARMS_TSV) for `submit -` over stdin: used 13:49 on 19 Nov when flash stalled on the login node
(no code file is read or written on the login node; the job runs the code in RIME=$W/rime_b).  python -m tagger.experiments.attr_v6.jobs.inline_job OUT"""
import sys

with open("tagger/experiments/attr_v6/jobs/train.sh") as _fh2:
    s = _fh2.read()
with open('tagger/experiments/attr_v6/arms.tsv') as _fh1:
    arms = _fh1.read()
old = "tagger/experiments/attr_v6/arms.tsv)"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '<<< "$ARMS_TSV")')
lines = s.split('\n')
i = max(k for k, l in enumerate(lines) if l.startswith('# scheduler directive')) + 1
lines.insert(i, "ARMS_TSV=$(cat <<'ARMS_EOF'\n" + arms.rstrip('\n') + "\nARMS_EOF\n)")
with open(sys.argv[1], 'w') as _fh:
    _fh.write('\n'.join(lines))
