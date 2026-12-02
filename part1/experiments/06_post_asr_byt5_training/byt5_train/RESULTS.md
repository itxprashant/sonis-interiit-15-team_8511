# Results

## ByT5-small default training run

Source row: [`results/byt5-small/summary.csv`](./results/byt5-small/summary.csv),
`run=byt5-small-defaults`.

- **Checkpoint:** `google/byt5-small` @
  `68377bdc18a2ffec8a0533fef03b1c513a4dd49d` (Apache-2.0, ungated).
- **Data:** 9,037 train pairs and 600 dev pairs; corrections generated for all
  5,149 requested clips (2,744 dev and 2,405 test).
- **Training:** default script settings; early stopping after epoch 5. Best dev
  loss was 0.1471 at epoch 3 (epoch losses: 0.1665, 0.1565, 0.1471, 0.1511,
  0.1477).
- **Compute:** one NVIDIA A100-SXM4-80GB, 32:01 elapsed, 0.5336 GPU-hours.
  The job exited 0.
- **Predictions:** `byt5_pred.csv` contains 5,149 non-empty rows with keys and
  splits matching `lb_clips.csv`. The output differs from `src3a` on 4,580
  rows (88.95%). This is an output-change rate, **not** a correction accuracy
  metric.
- **Limits:** no WER/CER or human evaluation was run on these generated
  predictions; in particular, the test predictions are not an evaluation
  result. Dev loss is the training script's early-stopping signal.

The job log contains an initial checkpoint-load error followed by a successful
model load and training in the same submitted job. The final job exit status is
0 and the output checks passed.
