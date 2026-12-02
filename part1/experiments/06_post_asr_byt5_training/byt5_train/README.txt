Train the ByT5-small post-ASR corrector on a GPU. The recipe is the same as the
Colab notebook, without Drive or Colab dependencies.

The cluster uses the pinned public checkpoint `google/byt5-small` at
`68377bdc18a2ffec8a0533fef03b1c513a4dd49d` (Apache-2.0, ungated). From this
directory, download it on a login node with
`bash ../../scripts/download_track1_byt5.sh`. Then submit
`job_train_byt5.sh` as its header shows. The user approved a
one-time exception on 2026-10-25 to charge this standard-queue job to
`<project>`. The job runs the script's defaults with the checkpoint
supplied through `--init`, and does not access the Hub from a compute node.

For a machine with network access and the required Python packages:

  python train_byt5.py                         # google/byt5-small, 8 epochs max, dev-loss early stopping
  python train_byt5.py --byte-budget 8000 --bs 32 --no-grad-ckpt   # faster on a big GPU (24 GB+)
  python train_byt5.py --init byt5_best_5ep --epochs 3            # continue an existing checkpoint

Files: byt5_pairs.csv (9,037 train + 600 dev pairs: 3a(core ASR output) -> cleaned Vaani reference),
       lb_clips.csv (5,149 dev + test clips to correct).
Outputs: byt5_best/ and byt5_pred.csv. Keep them and the input transcripts within the team.
Resumable: rerun after a crash. On CUDA out-of-memory: lower --byte-budget (e.g. 1600).
The cluster job reserves one A100 for up to four hours; the duration estimate is
unmeasured before the run. The completed default run took 32:01 (0.534 GPU-hours).

Completed run: the job exited 0 in 32:01. Training stopped after
epoch 5 (best dev loss 0.1471 at epoch 3); all 5,149 predictions were generated.
See RESULTS.md, SUMMARY.md, and results/byt5-small/summary.csv for the run
record. The output-change rate is not an accuracy metric; no WER/CER evaluation
was run.
