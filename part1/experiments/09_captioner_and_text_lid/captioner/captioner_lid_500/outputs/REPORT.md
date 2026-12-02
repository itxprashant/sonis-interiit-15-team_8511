# Captioner versus src_pipeline_final whole-clip LID

Identical amplitude-processed audio; uniform seed-42 sample before Hindi filtering.
The captioner receives only audio and a neutral language prompt, not LID labels or transcripts.
This measures model agreement, not accuracy against human language labels.

| LID prediction | Captioner Hindi | Bhojpuri | Unclear | Other | No speech |
|---|---:|---:|---:|---:|---:|
| hindi | 71 | 60 | 7 | 2 | 0 |
| bhojpuri | 185 | 164 | 9 | 1 | 1 |

Binary captioner coverage: 480/500.
Agreement on binary outputs: 235/480.
Captioner reports both languages in 4 clips.
Mixed-language reports do not establish switch timestamps or language time percentages.

Outputs: comparison.csv, disagreements.csv, comparison_summary.json, labels.jsonl, timing.json.
