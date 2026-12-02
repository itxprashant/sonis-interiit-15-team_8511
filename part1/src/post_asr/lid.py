"""Stage 3 -- language identification with Vaani-LID_v0 (ARTPARK-IISc, 42 Indian languages, zero-shot).

For every clip: the softmax over the 42 classes on the amplitude-processed audio (mono, 16 kHz, Whisper features
padded/cut to 30 s), its top-1 language, and the Hindi score

    s_hindi = P(Hindi) / (P(Hindi) + P(target))

(the LID study's s1; adding Khariboli and Urdu to the Hindi side scored worse on held-out speakers).

The manifest drops a clip when s_hindi > 0.5. Clips whose top-1 is a third language are kept (measured on Bhojpuri:
dropping them lowers CER only slightly and loses 67 h).

The checkpoint's custom code has two offline problems, handled in load_model(): it imports pytorch_metric_learning
(a training loss, unused at inference; stubbed) and it fetches its Whisper encoder config from the Hub (built from the
local whisper-large-v3-turbo config instead). Every weight then comes from Vaani-LID's own file; any missing or
unexpected weight stops the run.

    python -m src.post_asr.lid --language Bhojpuri --k 0 --n 8     # one GPU job: clips k, k+n, ...
    python -m src.post_asr.lid --language Bhojpuri --merge         # -> work/bhojpuri/lid.csv
"""
import argparse
import sys
import types
from math import gcd

import numpy as np

from include import config as C
from include.fileio import Journal, read_csv, require, shard, write_csv, write_json


def load_16k(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def load_model():
    model_dir, turbo_dir = C.MODELS['vaani-lid-v0'][0], C.MODELS['whisper-large-v3-turbo-config'][0]
    require(model_dir, turbo_dir,
            hint='download the models first (python tools/download.py models; README, "Models and data")')
    stub = types.ModuleType('pytorch_metric_learning')
    stub.losses = types.ModuleType('pytorch_metric_learning.losses')
    stub.losses.SupConLoss = object
    sys.modules.setdefault('pytorch_metric_learning', stub)
    sys.modules.setdefault('pytorch_metric_learning.losses', stub.losses)
    sys.path.insert(0, str(model_dir))
    import modeling_whisper_lid as mwl
    from transformers import WhisperConfig, WhisperFeatureExtractor
    turbo = WhisperConfig.from_pretrained(str(turbo_dir), local_files_only=True)
    mwl.WhisperEncoder.from_pretrained = classmethod(lambda cls, *a, **k: cls(turbo))
    model, info = mwl.LangClassificationHead.from_pretrained(str(model_dir), local_files_only=True,
                                                             output_loading_info=True)
    bad = {k: list(v)[:10] for k, v in info.items()
           if v and k in ('missing_keys', 'unexpected_keys', 'mismatched_keys')}
    if bad:
        raise RuntimeError(f'Vaani-LID weights did not load cleanly: {bad}')
    features = WhisperFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
    return model.eval(), features


def hindi_score(p, target):
    hindi = sum(p[f'p_{name}'] for name in C.LID_HINDI_GROUP)
    return hindi / (hindi + p[f'p_{target}'])


def run_worker(language, k, n, limit=None):
    out = C.lang_dir(language)
    target = C.LANGUAGES[language]['lid_target']
    _, rows = read_csv(out / 'audio.csv')
    import torch
    rows = shard(rows, k, n)[:limit]
    journal = Journal(out / 'lid' / f'worker_{k:04d}of{n:04d}.jsonl')
    todo = [r for r in rows if r['idx'] not in journal.done]
    print(f'{language} LID worker {k}/{n}: {len(rows)} clips, {len(todo)} to do', flush=True)
    if not todo:
        return
    model, fe = load_model()
    model = model.cuda()
    id2 = {int(i): name for i, name in model.config.id2label.items()}
    col = {name: i for i, name in id2.items()}
    watch = sorted(set(C.LID_WATCH) | set(C.LID_HINDI_GROUP) | {target})
    for s in range(0, len(todo), C.LID_BATCH):
        batch = todo[s:s + C.LID_BATCH]
        audio = [load_16k(r['amp_path'] if r['amp_status'] == 'kept' else r['prepared_path']) for r in batch]
        feats = fe(audio, sampling_rate=16000, return_tensors='pt').input_features.cuda()
        with torch.inference_mode():
            prob = model(input_features=feats).logits.float().softmax(-1).cpu().numpy()
        for r, pr in zip(batch, prob):
            top = int(np.argmax(pr))
            rec = {'idx': r['idx'], 'top1': id2[top], 'top1_prob': float(pr[top])}
            rec.update({f'p_{w}': float(pr[col[w]]) for w in watch})
            rec['s_hindi'] = hindi_score(rec, target)
            journal.add(rec)
        print(f'  {min(s + C.LID_BATCH, len(todo))}/{len(todo)}', flush=True)
    journal.close()


def merge(language):
    out = C.lang_dir(language)
    _, audio = read_csv(out / 'audio.csv')
    done = {}
    for path in sorted((out / 'lid').glob('worker_*.jsonl')):
        done.update(Journal(path).done)
    missing = [r['idx'] for r in audio if r['idx'] not in done]
    if missing:
        raise SystemExit(f'LID incomplete: {len(missing)} clips missing, e.g. {missing[:3]}')
    rows = [done[r['idx']] for r in audio]
    if not rows:
        raise SystemExit(f'{language}: audio.csv has no clips; nothing to merge')
    fields = list(rows[0])
    write_csv(out / 'lid.csv', fields, rows)
    s = np.array([float(r['s_hindi']) for r in rows])
    target = C.LANGUAGES[language]['lid_target']
    write_json(out / 'lid_summary.json', {
        'clips': len(rows), 'dropped_as_hindi': int((s > C.LID_MAX_HINDI).sum()),
        'top1_is_target_or_hindi': sum(r['top1'] in (target, 'Hindi') for r in rows)})
    print(f'{language}: {len(rows)} LID rows -> {out / "lid.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--merge', action='store_true')
    a = p.parse_args()
    if not 0 <= a.k < a.n:
        p.error(f'need 0 <= --k < --n, got --k {a.k} --n {a.n}')
    merge(a.language) if a.merge else run_worker(a.language, a.k, a.n, a.limit)


if __name__ == '__main__':
    main()
