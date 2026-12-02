"""Caption extracted audio with local BF16 Qwen3-Omni Captioner weights.

Each JSONL row contains source IDs, pool/reason, caption, and elapsed seconds.
The model sees only the audio; reference transcripts remain evaluation metadata.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path


CAPTION_PROMPT = """The recording is known to contain Bhojpuri speech. Treat that as ground truth; do not identify the language or repeat a captioner's language guess. Listen to the audio and provide a short literal audio caption plus these labels:

1. speech_style: conversational_speech, read_speech, or unclear
2. perceived_voice_gender: male, female, or unclear
3. delivery: calm, hurried, or unclear

Judge only audible speech and vocal delivery, not the topic or meaning of the words. A solo or informative monologue is not automatically read speech. Use read_speech only when there is clear evidence of reading/recitation or prepared text; use conversational_speech only when there is clear evidence of spontaneous, informal speech or conversational turn-taking. Use hurried only when the pace is clearly rushed, not merely fluent. Do not guess perceived voice gender from the topic, names, or transcript; use vocal evidence and choose unclear when it is insufficient. Do not invent details.

Return exactly one JSON object, with no markdown or extra text, using this schema:
{"audio_caption":"brief description of audible speech and sound","speech_style":"conversational_speech|read_speech|unclear","perceived_voice_gender":"male|female|unclear","delivery":"calm|hurried|unclear","confidence":{"speech_style":0.0,"perceived_voice_gender":0.0,"delivery":0.0},"evidence":{"speech_style":"brief audible cue or insufficient evidence","perceived_voice_gender":"brief vocal cue or insufficient evidence","delivery":"brief audible cue or insufficient evidence"}}

Confidence values must be numbers from 0 to 1. Keep the caption and evidence concise."""


def parse_result(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object in model output")
    result = json.loads(match.group(0))
    allowed = {
        'speech_style': {'conversational_speech', 'read_speech', 'unclear'},
        'perceived_voice_gender': {'male', 'female', 'unclear'},
        'delivery': {'calm', 'hurried', 'unclear'},
    }
    for key, values in allowed.items():
        if result.get(key) not in values:
            raise ValueError(f"Invalid {key}: {result.get(key)!r}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='0 means all clips; 1 for smoke test')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--resume', action='store_true', help='append after a completed JSONL prefix')
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        parser.error(f'Output exists: {args.output}')
    with args.sample.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if args.limit:
        rows = rows[:args.limit]
    if not rows or any(not Path(row['audio_path']).is_file() for row in rows):
        parser.error('Sample is empty or has missing audio')
    completed = []
    if args.output.exists():
        completed = [json.loads(line) for line in args.output.read_text(encoding='utf-8').splitlines()
                     if line.strip()]
        if len(completed) > len(rows) or any(
            (saved['split'], str(saved['idx']), saved['audio_path']) !=
            (row['split'], str(row['idx']), row['audio_path'])
            for saved, row in zip(completed, rows)
        ):
            parser.error('Saved JSONL does not match the sample prefix')
        if len(completed) == len(rows):
            print(f'Already captioned {len(rows)} clips: {args.output}', flush=True)
            return

    import torch
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        str(args.model), dtype=torch.bfloat16, device_map='auto',
        attn_implementation='sdpa', local_files_only=True).eval()
    processor = Qwen3OmniMoeProcessor.from_pretrained(str(args.model),
                                                       local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a' if completed else 'w', encoding='utf-8') as stream:
        for index in range(len(completed), len(rows)):
            row = rows[index]
            conversation = [{'role': 'user', 'content': [
                {'type': 'text', 'text': CAPTION_PROMPT},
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
            response_text = processor.batch_decode(
                generated.sequences[:, inputs['input_ids'].shape[1]:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]
            result = {key: row[key] for key in (
                'split', 'idx', 'original_audio_filename', 'pool', 'filter_reason',
                'audio_path')}
            try:
                result.update(parse_result(response_text))
            except (ValueError, json.JSONDecodeError) as exc:
                result.update(parse_error=str(exc), raw_output=response_text)
            result['inference_seconds'] = seconds
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            print(f'captioned {index + 1}/{len(rows)}: {row["split"]}/{row["idx"]}', flush=True)


if __name__ == '__main__':
    main()
