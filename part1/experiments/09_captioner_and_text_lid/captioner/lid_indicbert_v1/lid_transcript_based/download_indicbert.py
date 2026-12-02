"""Download only the pinned IndicBERT checkpoint and tokenizer, never datasets.

 python lid_transcript_based/download_indicbert.py --output /path/to/model
Run on a login/network-enabled node before submitting the offline GPU job.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from huggingface_hub import snapshot_download

REPO='ai4bharat/IndicBERTv2-MLM-only'
REVISION='8598f13fe52443bc3fc054fcd665944560145b5c'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=snapshot_download(REPO,revision=REVISION,local_dir=str(a.output),
        allow_patterns=['config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json',
                        'special_tokens_map.json','vocab.txt','sentencepiece*.model','spiece.model'],max_workers=2)
    (a.output/'download_provenance.json').write_text(json.dumps(dict(repo=REPO,revision=REVISION),indent=2))
    print(result,flush=True)
