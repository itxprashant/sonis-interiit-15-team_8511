"""The Part 2 inference pipeline: enrollment clip + transcript + target text + language -> one 24 kHz WAV.

  0 denoise.py          DeepFilterNet 3 on the enrollment (own environment, run as a subprocess)
  1 loudness/           phrase, event and make-up stages (the original enrollment is the loudness reference)
  2 donor.py            nearest target-language bank donor (both genders) of the processed enrollment (centred ECAPA)
  3 convert.py          the donor's clips converted into the enrollee's voice with the trained Seed-VC (own environment)
  4 prompt.py           joined prompt: enrollment part (<= 7.5 s) + 0.3 s + converted-donor part (<= 7.5 s)
  5 synthesize.py       OmniVoice + LoRA adapter (blend-back 0.75) + language prompts, per text chunk (chunking.py)
  6 align.py, join.py   chunk loudness / spectrum alignment, then the smooth join (vad.py, Whisper words)
pipeline.py runs them in order; cli.py is the command line (one item or a CSV batch).
"""
