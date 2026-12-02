Bhojpuri post-ASR pipeline (for IndicConformer core output on Vaani)
====================================================================
ASR text -> 3a spelling conventions -> ByT5-small corrector -> change cap -> (optional) English words in Latin

Test set (2,405 clips, speakers unseen in training):
                      raw WER  light WER  light CER
  ASR output          0.4109   0.3407     0.1270
  + 3a                0.3809   0.3270     0.1230
  + 3a + ByT5 (cap)   0.3461   0.3007     0.1139      light dWER -0.040, 95% CI [-0.045, -0.035]
Full tables: weights/byt5_bhojpuri/artifacts/report.md

Files (this folder)
  make_data.py    the language's human-transcribed clips with their ASR text, split by speaker -> <work>/data.csv
  pipeline.py     prep (3a spelling rules + English lexicon fitted on train, level chosen on dev, ByT5 training data),
                  evaluate (test-set tables), apply (everything except training)
  train_byt5.py   ByT5-small training (CUDA GPU): 8 epochs at most, batch 8, lr 3e-4, early stopping on dev loss,
                  random.seed(0) and torch.manual_seed(0)
  select_best.py  of the two runs (from google/byt5-small, from the Bhojpuri corrector) installs the one with the lower
                  dev WER as weights/byt5_<language>/
  normalize.py    Devanagari normalisation used everywhere (light / aggressive / fold)

How it runs
  PLANG=<Language> bash scripts/train_byt5.sh     (from part1/; 1 GPU, about 1-2 h)
  Its work folders are <P1_WORK_DIR>/<language>/byt5_training/ (default work/<language>/byt5_training/). run_language.sh
  calls it only when weights/byt5_<language>/ is missing.

The shipped correctors
  weights/byt5_<language>/byt5_best/ (configs in git; model.safetensors, 1.2 GB, from S3 with python fetch_large_files.py
  at the repository root) and weights/byt5_<language>/artifacts/ (spelling rules conv3a.json, English lexicon
  lexicon.json, change cap cap.json, provenance.json, and the test tables in report.md). Their SHA-256s are in
  freeze.txt.
