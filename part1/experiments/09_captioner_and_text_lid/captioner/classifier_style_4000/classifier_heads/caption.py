"""Create resumable audio-only pseudo-labels using the local BF16 Captioner."""
import argparse
import json
import re
import time
from pathlib import Path

from .common import LABELS, atomic_json, configuration, digest, read_csv, read_jsonl


def parse(text):
    match = re.search(r'\{.*\}', text, re.S)
    if not match:
        raise ValueError('No JSON object')
    result = json.loads(match.group())
    for task, classes in LABELS.items():
        if result.get(task) not in classes + ['unclear']:
            raise ValueError(f'Invalid {task}')
        confidence = result.get('confidence', {}).get(task)
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError(f'Invalid confidence for {task}')
    return result


def main():
    invocation_started = time.perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('labels.jsonl'))
    p.add_argument('--limit', type=int, default=0, help='Optional prefix for a smoke run; 0 labels all rows')
    a = p.parse_args()
    prompt = Path(__file__).with_name('prompt.txt').read_text()
    configuration(a.out.with_suffix('.config.json'), {'manifest_sha256': digest(a.manifest),
                  'prompt': prompt, 'model': str(a.model.resolve()), 'max_new_tokens': 512})
    rows = read_csv(a.manifest)
    done = read_jsonl(a.out, repair=True)
    if len(done) > len(rows) or any((r['idx'], r['audio_path']) != (s['idx'], s['audio_path']) for r, s in zip(rows, done)):
        raise ValueError('Saved labels do not match manifest prefix')
    stop = min(a.limit, len(rows)) if a.limit > 0 else len(rows)
    if len(done) >= stop:
        print('Captioning already complete', flush=True)
        return
    import torch
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
    load_started = time.perf_counter()
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(str(a.model), dtype=torch.bfloat16,
                device_map='auto', attn_implementation='sdpa', local_files_only=True).eval()
    processor = Qwen3OmniMoeProcessor.from_pretrained(str(a.model), local_files_only=True)
    load_seconds = time.perf_counter() - load_started
    with a.out.open('a', encoding='utf-8') as stream:
        for i in range(len(done), stop):
            row = rows[i]
            started = time.perf_counter()
            raw = ''
            for attempt in range(2):
                instruction = prompt + (' Return strictly valid JSON with every required field.' if attempt else '')
                conversation = [{'role': 'user', 'content': [{'type': 'text', 'text': instruction},
                                                          {'type': 'audio', 'path': row['audio_path']}]}]
                inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                          tokenize=True, return_dict=True, return_tensors='pt', padding=True)
                inputs = inputs.to(model.device).to(model.dtype)
                with torch.inference_mode():
                    generated = model.generate(**inputs, thinker_return_dict_in_generate=True,
                                               thinker_max_new_tokens=512, thinker_do_sample=False)
                raw = processor.batch_decode(generated.sequences[:, inputs['input_ids'].shape[1]:],
                          skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                try:
                    answer = parse(raw)
                    break
                except (ValueError, TypeError, AttributeError) as error:
                    answer = {task: 'unclear' for task in LABELS}
                    answer.update(parse_error=str(error), confidence={}, evidence={})
            stream.write(json.dumps({**row, **answer, 'raw_output': raw,
                         'inference_seconds': time.perf_counter() - started}, ensure_ascii=False) + '\n')
            stream.flush()
            print(f'captioned {i + 1}/{len(rows)}', flush=True)
    completed = read_jsonl(a.out)
    seconds = [r['inference_seconds'] for r in completed]
    atomic_json(a.out.with_suffix('.summary.json'), {
        'clips': len(completed), 'new_clips_this_invocation': stop - len(done),
        'model_and_processor_load_seconds_this_invocation': load_seconds,
        'elapsed_seconds_this_invocation': time.perf_counter() - invocation_started,
        'summed_clip_inference_seconds': sum(seconds),
        'mean_clip_inference_seconds': sum(seconds) / len(seconds),
        'parse_errors': sum(bool(r.get('parse_error')) for r in completed),
        'prompt_sha256': digest(Path(__file__).with_name('prompt.txt')),
    })


if __name__ == '__main__':
    main()
