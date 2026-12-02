"""Fast MMS-300m features for the early layers the naturalness heads use.

Only the first 7 Transformer layers are run (the heads use layers 2, 3, 4 and 6),
about 3x faster than the full model. Output per clip: (4, 2048) = [mean, std] over
time of hidden states 2, 3, 4, 6, identical to features_mms-300m.npz[:, [2, 3, 4, 6]].

Arrays are cached in data/cache/early_<name>.npz and saved every 25 clips, so a
stopped run resumes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from naturalness.models import ENCODERS, MIN_SAMPLES

KEEP = (2, 3, 4, 6)
N_LAYERS = 7  # hidden_states[0..6] are raw layer inputs, as in the full model
CACHE = Path("data/cache")


class EarlyMms:
    def __init__(self) -> None:
        from transformers import AutoFeatureExtractor, AutoModel

        model_id, revision = ENCODERS["mms-300m"]
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=revision)
        model = AutoModel.from_pretrained(model_id, revision=revision)
        model.encoder.layers = model.encoder.layers[:N_LAYERS]
        self.model = model.eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))

    @torch.inference_mode()
    def __call__(self, wave16k: np.ndarray) -> np.ndarray:
        if len(wave16k) < MIN_SAMPLES:
            wave16k = np.pad(wave16k, (0, MIN_SAMPLES - len(wave16k)))
        inputs = self.extractor(wave16k, sampling_rate=16000, return_tensors="pt")
        hidden = self.model(**inputs, output_hidden_states=True).hidden_states
        layers = torch.stack([hidden[i] for i in KEEP])[:, 0]  # (4, frames, 1024)
        return torch.cat([layers.mean(dim=1), layers.std(dim=1)], dim=-1).numpy().astype(np.float32)


def cached_early(name: str, items: list[tuple[str, np.ndarray | str]], load_audio, extractor: EarlyMms | None = None):
    """items: (key, audio path or waveform). Returns {key: (4, 2048)}."""
    path = CACHE / f"early_{name}.npz"
    store = dict(np.load(path)) if path.exists() else {}
    todo = [(k, a) for k, a in items if k not in store]
    if todo:
        extractor = extractor or EarlyMms()
        for i, (key, audio) in enumerate(todo, 1):
            wave = audio if isinstance(audio, np.ndarray) else load_audio(audio)
            store[key] = extractor(wave)
            if i % 25 == 0 or i == len(todo):
                np.savez(path, **store)
                print(f"  early_{name} {i}/{len(todo)}", flush=True)
    return {k: store[k] for k, _ in items}


if __name__ == "__main__":
    # Check against the full-model cache on three clips.
    from naturalness.common import load_audio_16k
    from naturalness.mango import build_table

    table = build_table()
    full = np.load(CACHE / "features_mms-300m.npz")["features"]
    ex = EarlyMms()
    for i in (0, 400, 777):
        got = ex(load_audio_16k(table[i]["audio_path"]))
        want = full[i, list(KEEP)]
        print(table[i]["clip_id"], "max |difference| vs full model:", float(np.abs(got - want).max()))
