#!/bin/bash
# CPU only: extract the text of Rime.pdf (the PS) for reference -> results/rime_ps.txt
# (the extracted text is the organisers' document: it is not shipped in this repository)
set -uo pipefail
cd <work>/analysis
set +u; source <python_env>; conda activate <python_env>; set -u
python - <<'PY'
import importlib
for mod in ('pypdf', 'fitz', 'pdfminer'):
    try:
        importlib.import_module(mod); print('have', mod)
    except Exception: print('no', mod)
text = None
try:
    from pypdf import PdfReader
    r = PdfReader('<project_root>/Rime.pdf')
    text = '\n'.join(f'===== PAGE {i+1}\n' + (p.extract_text() or '') for i, p in enumerate(r.pages))
except Exception as e:
    print('pypdf failed', e)
    try:
        import fitz
        d = fitz.open('<project_root>/Rime.pdf')
        text = '\n'.join(f'===== PAGE {i+1}\n' + p.get_text() for i, p in enumerate(d))
    except Exception as e2:
        print('fitz failed', e2)
if text:
    open('results/rime_ps.txt', 'w').write(text); print('chars', len(text))
PY
