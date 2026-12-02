"""The declared Part 2 baseline on any items CSV: zero-shot k2-fsa/OmniVoice (base weights, no adapter, no donor, no
Seed-VC) cloning the ORIGINAL enrollment directly.

    python -m src.inference.baseline_cli --batch items.csv --out-dir DIR [--part J --parts N] [--seed 42]

The items CSV is the system's (src.inference.cli: enrollment, enroll_lang, text, lang, key [, out]; the same output
paths under another --out-dir). Per item, as the baseline of the evaluation (src.evaluation.generate): voice prompt =
the original enrollment + its transcript; torch.manual_seed(seed_for(key)); one plain OmniVoice generation (32 steps,
OmniVoice's denoise token) of the text exactly as given; written as a 24 kHz 16-bit WAV. One output per input,
existing outputs are kept. The transcript is never an input: the original enrollment is transcribed with the
system's rule (transcript.py: indic-transcribe-flex for hi / ta, whisper-large-v3 for en; cached as
original_<id>_<lang>.json). Each slice logs key, enrollment, enroll_lang, transcript and ASR to
<P2_WORK_DIR>/inference/zero_shot/log_<J>of<N>.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from include import config as C  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402
from include.text import safe, seed_for  # noqa: E402


def run(items, device='cuda', log=None):
    import numpy as np
    import torch
    from include.models import Words
    from include.audio import write_pcm16
    from src.inference.pipeline import file_id, silence_for
    from src.inference.synthesize import load_model
    from src.inference.transcript import _release, cache_path, indic_factory, transcribe
    todo = [it for it in items if not Path(it['out']).exists()]
    print(f'zero_shot: {len(todo)} of {len(items)} items to generate', flush=True)
    if not todo:
        return
    box = {}

    def get_words():
        if 'w' not in box:
            box['w'] = Words(device=device)
        return box['w']
    def cache_id(path):                              # an unreadable enrollment must not stop the batch here
        try:
            return file_id(path)
        except Exception:                            # noqa: BLE001
            import hashlib
            return 'path_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    ents = [{'audio': it['enrollment'], 'lang': it['enroll_lang'],
             'cache': cache_path('original', cache_id(it['enrollment']), it['enroll_lang'])} for it in todo]
    try:
        trs = transcribe(ents, indic_factory(), get_words)
    except Exception:                                 # noqa: BLE001 -- one bad enrollment must not stop the batch
        trs = []
        for e in ents:
            try:
                trs.append(transcribe([e], indic_factory(), get_words)[0])
            except Exception as err:                  # noqa: BLE001 -- that item gets the fallback output below
                trs.append({'text': '', 'asr': f'failed ({type(err).__name__})', 'lang': e['lang'], 'audio': e['audio']})
    box.clear()
    _release()                                                    # Whisper freed before OmniVoice loads
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, ['key', 'enrollment', 'enroll_lang', 'transcript', 'asr', 'out'])
            w.writeheader()
            w.writerows({'key': it['key'], 'enrollment': it['enrollment'], 'enroll_lang': it['enroll_lang'],
                         'transcript': tr['text'], 'asr': tr['asr'], 'out': it['out']} for it, tr in zip(todo, trs))
    model = load_model(None, device=device)
    cache = {}
    for n, (it, tr) in enumerate(zip(todo, trs), 1):
        try:
            if not tr['text'].strip():
                raise ValueError(f"no transcript of the enrollment ({tr['asr']})")
            if it['enrollment'] not in cache:
                cache[it['enrollment']] = model.create_voice_clone_prompt(ref_audio=it['enrollment'],
                                                                          ref_text=tr['text'])
            torch.manual_seed(seed_for(it['key']))
            wav = model.generate(text=it['text'], language=it['lang'], voice_clone_prompt=cache[it['enrollment']],
                                 denoise=C.DENOISE_FLAG, num_step=C.NUM_STEP)[0]
            note = ''
        except Exception as err:                     # noqa: BLE001 -- every input gets one output (see pipeline.fallback)
            wav, note = silence_for(it['text']), f' FALLBACK silence ({type(err).__name__}: {err})'
        Path(it['out']).parent.mkdir(parents=True, exist_ok=True)
        write_pcm16(it['out'], np.asarray(wav, dtype=np.float32).squeeze())     # atomic: no truncated file is kept
        print(f'  {n}/{len(todo)} {safe(it["key"])}{note}', flush=True)


def main():
    from src.inference.cli import read_batch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    items = read_batch(a.batch, a.out_dir)[a.part::a.parts]
    run(items, log=C.WORK_DIR / 'inference' / 'zero_shot' / f'log_{a.part}of{a.parts}.csv')


if __name__ == '__main__':
    main()
