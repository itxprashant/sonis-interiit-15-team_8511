# Models

See README.md for all runtime locations and CLI overrides. The standalone
transcript-LID artifact is at `model_final/text_lid_indicbert/`, and contains
the trained encoder plus classification head, tokenizer and config.

To reproduce that export from the trained local run:

```bash
.venv/bin/python -m src_pipeline_text_lid.export_text_lid \
  --source lid_transcript_based/runs/indicbert_local_v1 \
  --output model_final/text_lid_indicbert
```

Files are copied and SHA-256 verified; original training artifacts remain intact.
No training code is needed after this export. No audio-LID assets are required.
The evaluation sentence-BERT model is distinct from the IndicBERT LID classifier.
