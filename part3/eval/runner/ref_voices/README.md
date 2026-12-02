# Reference voices for the TTS stage

`ref_hi.wav` / `ref_hi.txt` and `ref_ta.wav` / `ref_ta.txt`: the clips OmniVoice clones for every reply of the hi-en and ta-en pairs
(`eval/runner/audio.py`, `REF_DIR`; `holy.sh` defaults it to this folder). One fixed voice per language, so audio results from different runs are comparable. `VOICE_DIR` (Part 2's prompt, `hi.wav hi.txt ta.wav ta.txt`) replaces them for a run; the run keeps that voice (`eval/runner/README.md`).

- **Source:** Google FLEURS (`google/fleurs`, https://huggingface.co/datasets/google/fleurs, `hi_in` and `ta_in`, test split),
  licence CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/); the transcript is the clip's
  `raw_transcription`. A clip of 4 to 9 seconds, picked once by the eval-v2 bench; copied here byte for byte from the files used for
  every holy-bench run so far (the cluster's shared model tree, 2026-11-03).
- **Do not replace them** without rerunning every audio number: the voice changes what the ASR hears.
