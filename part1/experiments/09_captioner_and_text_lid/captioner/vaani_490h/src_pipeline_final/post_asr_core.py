"""Frozen spelling conventions and trained ByT5 correction."""
import json
from pathlib import Path

from .normalize import norm_aggressive, norm_fold, norm_light

class Conventions:
    def __init__(self, data):
        if data['level'] not in ('aggressive', 'fold'):
            raise ValueError('Unknown spelling-convention level')
        self.level, self.mapping, self.final_danda = data['level'], data['map'], data['final_danda']

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def apply(self, hypothesis):
        key = {'aggressive': norm_aggressive, 'fold': norm_fold}[self.level]
        text = ' '.join(self.mapping.get(key(w), w) for w in norm_light(hypothesis).split())
        return text + self.final_danda if text and self.final_danda else text


def char_dist(a, b):
    import jiwer
    a, b = norm_light(a), norm_light(b)
    return jiwer.cer(a, b) if a else (0.0 if not b else 1.0)


def gate(inp, out, tau):
    return out if tau is not None and out and char_dist(inp, out) <= tau else inp


def validate_model(model_dir):
    path = Path(model_dir).resolve()
    weights = list(path.glob('*.safetensors')) + list(path.glob('pytorch_model*.bin'))
    if not (path / 'config.json').is_file() or not weights or any(p.stat().st_size == 0 for p in weights):
        raise FileNotFoundError(f'No complete trained ByT5 checkpoint at {path}. '
                                'Supply --model PATH containing config.json and model weights, '
                                'or use --no-byt5 for conventions-only processing.')
    for index in path.glob('*.index.json'):
        for shard in set(json.loads(index.read_text()).get('weight_map', {}).values()):
            if not (path / shard).is_file():
                raise FileNotFoundError(f'Missing ByT5 model shard: {path / shard}')
    return path


class ByT5Corrector:
    def __init__(self, model_dir, device='auto', batch=8, maxlen=768):
        path = validate_model(model_dir)
        import torch
        from transformers import ByT5Tokenizer, T5ForConditionalGeneration

        if batch < 1 or maxlen < 2:
            raise ValueError('batch must be positive and maxlen >= 2')
        self.torch, self.batch, self.maxlen = torch, batch, maxlen
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        self.tokenizer = ByT5Tokenizer()
        self.model = T5ForConditionalGeneration.from_pretrained(str(path), local_files_only=True).to(self.device).eval()

    def correct(self, texts):
        """Return (candidate, status); never silently truncate a long input."""
        results = [(text, 'empty_input' if not text else 'input_too_long') for text in texts]
        order = [i for i, text in enumerate(texts) if text and
                 len(self.tokenizer(text, add_special_tokens=True)['input_ids']) <= self.maxlen]
        order.sort(key=lambda i: len(texts[i].encode('utf-8')))
        for start in range(0, len(order), self.batch):
            indices = order[start:start + self.batch]
            batch = self.tokenizer([texts[i] for i in indices], return_tensors='pt', padding=True, truncation=False).to(self.device)
            with self.torch.inference_mode():
                tokens = self.model.generate(**batch, max_new_tokens=int(batch['input_ids'].shape[1] * 1.3) + 16,
                                             num_beams=1, do_sample=False)
            decoded = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
            for i, ids, text in zip(indices, tokens.tolist(), decoded):
                results[i] = ((text, 'generated') if self.tokenizer.eos_token_id in ids
                              else (texts[i], 'generation_truncated'))
        return results

