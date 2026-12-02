"""Generation of an evaluation set (slice J of NJ).

    python -m src.evaluation.generate --system final|voice_gain_baseline|zero_shot [--evalset v4b|gold|handwritten|hard]
                                      [--part J --parts NJ] [--seed 42]

final / voice_gain_baseline: the items go through the inference package's batch mode (src.inference.cli --batch,
one output per input, generation seed = seed_for(key) + chunk index). zero_shot (the PS Part 2 baseline): base
k2-fsa/OmniVoice cloning the ORIGINAL enrollment directly (enrollment + its transcript as the prompt), plain generation,
32 steps, OmniVoice's denoise token, torch seed = seed_for(key). Finished outputs are skipped (resumable).
Output: EVAL_DIR/<evalset>/gen/<system>/<safe(key)>.wav
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from include import config as C  # noqa: E402
from include.seeding import add_seed_argument, seed_everything  # noqa: E402
from include.text import safe, seed_for  # noqa: E402
from src.evaluation import settings as S  # noqa: E402


def items_of(evalset):
    f = S.EVAL_DIR / 'v4b' / 'items.json' if evalset == 'v4b' else S.EVAL_DIR / 'testsets' / f'items_{evalset}.json'
    return json.loads(f.read_text())


def gen_dir(system, evalset):
    return S.EVAL_DIR / evalset / 'gen' / system


def batch_rows(items, out_dir):
    """Rows of the inference batch CSV (src.inference.cli contract)."""
    return [{'enrollment': it['enroll'], 'enroll_lang': it['src'],
             'text': it['text'], 'lang': it['tgt'], 'key': it['key'],
             'out': str(Path(out_dir) / f"{safe(it['key'])}.wav")} for it in items]


def run_inference(system, todo, out_dir, tag, seed):
    f = out_dir.parent / f'batch_{system}_{tag}.csv'
    rows = batch_rows(todo, out_dir)
    with open(f, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, '-m', 'src.inference.cli', '--batch', str(f), '--out-dir', str(out_dir),
                    '--system', system, '--seed', str(seed)], check=True, cwd=str(C.FINAL))


def run_zero_shot(todo, out_dir):
    import numpy as np
    import soundfile as sf
    import torch
    from src.inference.synthesize import load_model
    model = load_model(None)
    cache = {}
    for it in todo:
        if it['enroll'] not in cache:
            cache[it['enroll']] = model.create_voice_clone_prompt(ref_audio=it['enroll'], ref_text=it['enroll_text'])
        torch.manual_seed(seed_for(it['key']))
        wav = model.generate(text=it['text'], language=it['tgt'], voice_clone_prompt=cache[it['enroll']],
                             denoise=C.DENOISE_FLAG, num_step=C.NUM_STEP)[0]
        sf.write(out_dir / f"{safe(it['key'])}.wav", np.asarray(wav, dtype=np.float32).squeeze(), C.SR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--system', required=True, choices=S.EVAL_SYSTEMS)
    ap.add_argument('--evalset', default='v4b')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    add_seed_argument(ap)
    a = ap.parse_args()
    seed_everything(a.seed)
    its = items_of(a.evalset)[a.part::a.parts]
    out = gen_dir(a.system, a.evalset)
    out.mkdir(parents=True, exist_ok=True)
    todo = [it for it in its if not (out / f"{safe(it['key'])}.wav").exists()]
    print(f'{a.evalset}/{a.system}: {len(todo)} of {len(its)} to generate (part {a.part}/{a.parts})', flush=True)
    if not todo:
        return
    if a.system == 'zero_shot':
        run_zero_shot(todo, out)
    else:
        run_inference(a.system, todo, out, f'{a.part}of{a.parts}', a.seed)


if __name__ == '__main__':
    main()
