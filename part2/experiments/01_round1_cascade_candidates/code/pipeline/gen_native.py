"""Cascade stage 1 (omni env): zero-shot OmniVoice speech in a native Hindi/Tamil voice.

For every v3 eval item with a Hindi or Tamil target, clone the same-gender native IndicTTS artist of the target
language instead of the eval speaker. The output has a native accent in the wrong voice; stage 2
(pipeline/seedvc.py v3) converts it to the eval speaker. Native references come from ASSETS/native
(pipeline/native_refs.py). Writes V3_OUT/gen/natzs/<key>.wav; existing files are skipped.

Settings: fp16, num_step 32, denoise on, language = target, seed sha1("42|key").
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from common import MODELS, NATIVE_DIR, SR, V3_OUT, load_v3_items, safe, seed_for  # noqa: E402

SYSTEM = "natzs"


def main():
    items = load_v3_items()
    native_ref = json.loads((NATIVE_DIR / "native_ref.json").read_text())
    out_dir = V3_OUT / "gen" / SYSTEM
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not (out_dir / f"{safe(it['key'])}.wav").exists()]
    print(f"{SYSTEM}: {len(todo)} to generate, {len(items) - len(todo)} cached")
    if not todo:
        return
    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained(str(MODELS / "omnivoice"), device_map="cuda", dtype=torch.float16,
                                      load_asr=False)
    prompts = {}
    for i, it in enumerate(todo):
        ref = native_ref[f"{it['tgt']}_{it['gender']}"]
        if ref["path"] not in prompts:
            prompts[ref["path"]] = model.create_voice_clone_prompt(ref_audio=ref["path"], ref_text=ref["text"])
        torch.manual_seed(seed_for(it["key"]))
        audio = model.generate(text=it["text"], language=it["tgt"], voice_clone_prompt=prompts[ref["path"]],
                               denoise=True, num_step=32)
        sf.write(out_dir / f"{safe(it['key'])}.wav", audio[0], SR)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(todo)}")
    print("done")


if __name__ == "__main__":
    main()
