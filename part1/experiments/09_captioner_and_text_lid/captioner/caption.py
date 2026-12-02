"""Caption extracted audio with local BF16 Qwen3-Omni Captioner weights.

Each JSONL row contains source IDs, pool/reason, caption, and elapsed seconds.
The model sees only the audio; reference transcripts remain evaluation metadata.
"""
import argparse
import csv
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='0 means all clips; 1 for smoke test')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output exists: {args.output}')
    with args.sample.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if args.limit:
        rows = rows[:args.limit]
    if not rows or any(not Path(row['audio_path']).is_file() for row in rows):
        parser.error('Sample is empty or has missing audio')

    import torch
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map='auto',
        attn_implementation='sdpa', local_files_only=True).eval()
    processor = Qwen3OmniMoeProcessor.from_pretrained(str(args.model),
                                                       local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as stream:
        for index, row in enumerate(rows, 1):
            conversation = [{'role': 'user', 'content': [
                {'type': 'audio', 'path': row['audio_path']}]}]
            inputs = processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors='pt', padding=True)
            inputs = inputs.to(model.device).to(model.dtype)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, thinker_return_dict_in_generate=True,
                    thinker_max_new_tokens=args.max_new_tokens)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            caption = processor.batch_decode(
                generated.sequences[:, inputs['input_ids'].shape[1]:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]
            result = {key: row[key] for key in (
                'split', 'idx', 'original_audio_filename', 'pool', 'filter_reason',
                'audio_path')}
            result.update(caption=caption, inference_seconds=seconds)
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            print(f'captioned {index}/{len(rows)}: {row["split"]}/{row["idx"]}', flush=True)


if __name__ == '__main__':
    main()
