Bhojpuri post-ASR pipeline (for IndicConformer core output on Vaani)
====================================================================
ASR text -> 3a spelling conventions -> ByT5-small corrector -> change cap -> (optional) English words in Latin

Test set (2,405 clips, speakers unseen in training):
                      raw WER  light WER  light CER
  ASR output          0.4109   0.3407     0.1270
  + 3a                0.3809   0.3270     0.1230
  + 3a + ByT5 (cap)   0.3461   0.3007     0.1139      light dWER -0.040, 95% CI [-0.045, -0.035]
Full tables: work/report.md

Files
  pipeline.py     prep / evaluate / apply (everything except training)
  train_byt5.py   ByT5 training, needs a CUDA GPU
  normalize.py    Devanagari normalisation used everywhere (light / aggressive / fold)
  data.csv        14,249 core-ASR clips with Vaani references (split, key, group = speaker, reference, hypothesis)
  work/           outputs of the run we did: conv3a.json (3a rules), lexicon.json (English words), cap.json,
                  byt5_pairs.csv + lb_clips.csv (ByT5 training data), byt5_pred.csv, report.md, test_outputs.csv
  byt5_best/      the trained model (sent separately, ~1.2 GB): put it in work/byt5_best/

Install:  pip install pandas numpy jiwer torch transformers

A) Just use it on ASR output (needs work/ + work/byt5_best/):
     python pipeline.py apply asr.csv out.csv --col hypothesis [--english]
   -> column postasr_final (and postasr_final_english_latin with --english). GPU if present, else CPU (slower).
   --no-byt5 = 3a only (no model needed).

B) Rebuild everything from scratch:
     python pipeline.py prep data.csv          3a rules + English lexicon fitted on train, level chosen on dev,
                                               ByT5 training data -> work/
     python train_byt5.py --work work          GPU, ~1-1.5 h on a T4 (8 epochs, early stopping on dev loss)
                                               -> work/byt5_best/, work/byt5_pred.csv
     python pipeline.py evaluate data.csv      cap chosen on dev, dev + test scored -> work/report.md
   Your own data works too: same columns (split = train/validation/test, reference = raw Vaani-style transcript,
   hypothesis = ASR output; key and group optional).

What each step does
  3a     rewrites each ASR word into the spelling the train references use most for that word (e.g. nukta,
         chandrabindu, vowel-length variants), if seen >= 3 times by >= 2 speakers; adds the final ।.
  ByT5   byte-level seq2seq model fine-tuned on 9,037 train pairs (3a output -> reference); pairs where label and ASR
         disagree badly (CER > 0.5) are dropped.
  cap    ByT5's output is kept only if it changes <= 20% of the characters (chosen on dev), else the 3a text.
  stage4 English words written in Devanagari (कलर) -> Latin (color), from Vaani's own "word {english}" annotations
         (498 reliable entries from train). Only useful if your references write English in Latin script.

Scoring: references get the baseline cleaning ([unintelligible] / [inaudible] / UNKNOWN_SEGMENT clips dropped,
tags and {annotations} removed); both sides normalised the same way. light = NFC + punctuation/। removed + digits
unified (headline). Corpus-level WER/CER via jiwer. Don't use a [^\w\s] regex for punctuation: it deletes matras.

Caveats: trained on core-model errors (other ASR models, e.g. flex, may gain less); Vaani image-description speech;
don't score on Vaani train-split clips (the model learned their references). data.csv contains Vaani transcripts.
