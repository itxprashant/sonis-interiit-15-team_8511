# lid_vaani: Hindi-vs-Bhojpuri audio LID trained on Vaani only

All numbers copied from `results/vaani_jh_v1/{train/metrics.json, eval/eval.json, eval/cer_old_vs_new.csv,
ref_labels/ref_score.json}`. Per-clip sources: `train/test_predictions.csv`, `eval/asr_set_predictions.csv`,
`ref_labels/ref_labels.csv`. No human listening test has been run; every label below is either a Vaani config label
or a grammar-marker label derived from Vaani's human transcripts.

## Vaani-LID_v0 on the full 490 h pool (2026-11-26; ~9 A100-h)

287,456 clips (amplitude-processed WAVs), every clip scored exactly once (16-way shards; 4 re-run as 32/64-way pieces
after one node repeatedly failed to start jobs). s1 = P(Hindi)/(P(Hindi)+P(Bhojpuri)); s2 adds Khariboli + Urdu.
| Filter | Clips dropped | Hours dropped | Hours kept |
|---|---:|---:|---:|
| Old filter | 24.2% | 114.6 | 375.2 |
| ref_v3, t = 0.7 | 15.7% | 86.1 | 403.7 |
| Vaani-LID s1, t = 0.5 | 14.0% | 71.0 | 418.9 |
| Vaani-LID s1, t = 0.7 | 11.3% | 61.1 | 428.7 |
| Vaani-LID s1, t = 0.9 | 7.5% | 43.6 | 446.3 |
| Vaani-LID s2, t = 0.5 | 19.3% | 89.2 | 400.6 |
Vaani-LID s1 @ 0.5 and ref_v3 @ 0.7 agree on 87.1% of clips (Spearman of scores 0.35). Vaani-LID top-1 is neither
Hindi nor Bhojpuri on 33.0% of clips (Magahi 18,468; Urdu 9,352; Surgujia 9,032; Chhattisgarhi 8,950; Hindi 8,757;
Sadri 7,690; Khariboli 7,422; Bajjika 4,894; Maithili 3,664; Angika 3,396), concentrated in Maithili/Angika/Bajjika/
Magahi districts (Begusarai 99%, Bhagalpur 99%, Lakhisarai 98%, Araria 96%, Supaul 94%, Vaishali 94%); open question
whether these are other languages or Vaani-LID confusion -- the listening pack has an 'Other language' option.
Sources: `results/vaani_lid_pool/{pool_summary.json, pool_by_district.csv, pool_predictions.csv}`;
listening-pack scores (kept outside the blind pack): `listening/pack_v1_scores.csv`.

## Vaani-LID_v0, zero-shot (2026-11-26) -- best so far

ARTPARK-IISc/Vaani-LID_v0 @ df5a1394 (MIT; commit 2026-04-02, before the PS; whisper-large-v3-turbo encoder +
attention pooling + 42-way classifier, trained by Project Vaani on ~10 h/language of Vaani). Run on the 13,138
transcribed clips (amplitude-processed WAVs, 8 x A100 debug, ~4 min). Scores: s1 = P(Hindi)/(P(Hindi)+P(Bhojpuri));
s2 = P(Hindi+Khariboli+Urdu)/(that + P(Bhojpuri)). Reference = transcript-marker labels (v2).

ref_v3 held-out test speakers (1,981 clips: 1,048 clear Bhojpuri, 744 unclear, 189 clear Hindi):
| Model | AUC clear Hindi vs Bhojpuri | Clear Bhojpuri dropped | Unclear dropped | Clear Hindi caught |
|---|---:|---:|---:|---:|
| **Vaani-LID s1, t = 0.5** | **0.984** | **0.7%** | **3.9%** | **81.0%** |
| Vaani-LID s1, t = 0.7 | | 0.5% | 2.2% | 75.7% |
| Vaani-LID s2, t = 0.5 | 0.980 | 1.6% | 8.6% | 84.7% |
| ref_v3, t = 0.7 | 0.930 | 3.2% | 6.2% | 70.9% |
| ref_v3, t = 0.5 | | 10.6% | 15.2% | 85.7% |
Top-1 over the 13,138: Bhojpuri 9,326, Magahi 778, Urdu 392, Hindi 365, Chhattisgarhi 349, Khariboli 298, Sadri 277,
Surgujia 268. Caveat: Vaani-LID's training clips are not published; some evaluated clips may be in its training data
(possible optimism). 500 comparison clips: says Hindi on 61/500; kappa vs the old filter -0.01 (old filter is near
chance against transcripts). Source: `results/vaani_lid_asrset/score.json`, `shard_*/vaani_lid.csv`.

## Run ref_v3 (2026-11-25; CPU)

Same model and v2 markers, but label = hindi only if the transcript clearly shows Hindi (>= 2 Hindi markers and >= 2x
the Bhojpuri ones), bhojpuri otherwise: all 13,138 transcribed clips (1,263 Hindi). Reason: ref_v2 never saw the
5,400 'unclear' clips (short, dialect forms off the marker list) and dropped 30.8% of them at 0.5; reading 30 of its
confident drops (P > 0.7) found all 30 to be Bhojpuri. Speaker-disjoint split: train 9,181 (882 Hindi, 290 speakers),
valid 1,976 (192, 378), test 1,981 (189, 393). Class weights 0.553 / 5.205; best.pt = best validation balanced
accuracy (epoch 25 of 45). Curves: `results/ref_v3/train/training_curves.png`.

Held-out test speakers, share of clips dropped (P(hindi) > t), by the ORIGINAL transcript label:
| Filter | Clear Bhojpuri (1,048) | 'Unclear' (744) | Clear Hindi (189) |
|---|---:|---:|---:|
| ref_v3, t = 0.5 | 10.6% | 15.2% | 85.7% |
| **ref_v3, t = 0.7** | **3.2%** | **6.2%** | **70.9%** |
| ref_v3, t = 0.9 | 0.4% | 1.2% | 37.6% |
| vaani_jh_v1 (Jharkhand-trained) | 7.9% | 12.9% | 61.4% |
| Old filter | 11.1% | 13.0% | 20.6% |

Full 490 h pool (287,456 clips; rescored from the CLSRIL features saved by the ref_v2 pool run):
| ref_v3 threshold | Clips dropped | Hours dropped | Hours kept |
|---|---:|---:|---:|
| 0.5 | 25.5% | 136.5 | 353.3 |
| 0.7 | 15.7% | 86.1 | 403.7 |
| 0.9 | 6.9% | 40.7 | 449.2 |
| Old filter | 24.2% | 114.6 | 375.2 |
Sources: `results/ref_v3/train/metrics.json`, `results/ref_v3/pool/{pool_summary.json, pool_predictions.csv,
pool_by_district.csv}`. Hindi among all 13,138 transcribed clips by transcript is ~9.6% if 'unclear' is Bhojpuri.

## Run ref_v2 (2026-11-25)

Same model (frozen CLSRIL-23 + StandardScaler + Linear), trained on the transcribed Vaani Bhojpuri pool with labels from
grammar markers in the HUMAN reference transcripts (marker list v2: Bhojpuri बा बाटे बानी हवे हव रहल गइल कइल हमनी
रउआ हमार रहली लौकत लोकत बाड़ी बाड़े बाड़सन बिया नइखे हउए रहेला लागल लगावल देखत; Hindi है हैं था थी थे रहा रही गया
गयी किया मैं मेरा नहीं हुआ हुई हुए रहे गए लगा की यह; label if one side >= 2 and >= 2x the other):
6,475 Bhojpuri / 1,263 Hindi / 5,400 unclear (not used). Read check: Bhojpuri 16/16 clearly Bhojpuri; Hindi ~24/30
clearly Hindi (rest Bhojpuri/mixed with 1-vs-2 marker counts) -> Hindi labels ~80% pure.
Speaker-disjoint split (speaker IDs from the Vaani parquet): train 5,578 (884 Hindi, 324 speakers), valid 1,080 (189,
293), test 1,080 (190, 296). Class-weighted CE (0.594 / 3.155); AdamW lr 1e-3, wd 1e-2, batch 256, patience 20;
best.pt = best validation balanced accuracy (epoch 59 of 79; best validation accuracy picks the same epoch).
Curves: `results/ref_v2/train/training_curves.png`.

Held-out test speakers, same 1,080 clips, reference = transcript-marker labels:
| Filter | Accuracy | Balanced acc. | Kappa | Hindi recall | Hindi precision |
|---|---:|---:|---:|---:|---:|
| Old filter | 0.756 | 0.558 | 0.122 | 0.25 | 0.28 |
| vaani_jh_v1 (Vaani Hindi Jharkhand vs Vaani Bhojpuri) | 0.888 | 0.781 | 0.593 | 0.62 | 0.71 |
| **ref_v2, threshold 0.5** | **0.904** | **0.875** | **0.693** | **0.83** | **0.69** |
| ref_v2, threshold 0.7 | 0.915 | 0.845 | 0.701 | 0.74 | 0.77 |
| ref_v2, threshold 0.9 | 0.901 | 0.743 | 0.587 | 0.50 | 0.89 |
Caveats: 190 Hindi test clips (about +-0.05 on each rate); the reference labels are themselves ~80% pure on the
Hindi side; no human listening check yet. Source: `results/ref_v2/train/metrics.json`, `test_predictions.csv`.

## Run vaani_jh_v1 (2026-11-25)

Model: frozen CLSRIL-23 (same encoder file as the old filter) -> per-clip waveform standardisation -> mean+std pooling
(1,536) -> StandardScaler (train) -> Linear(1536->2). AdamW lr 1e-3, wd 1e-2, batch 256, <= 200 epochs, early stop
patience 20, best checkpoint = best validation accuracy. Features computed on 8 A100s (debug queue, ~2 min).

Data: Hindi = Vaani Hindi config, Jharkhand (Sahebganj + Jamtara); Bhojpuri = Vaani Bhojpuri config, all districts,
excluding all transcribed clips and the 500 comparison clips. 5,000 clips/class, speaker-disjoint 70/15/15,
<= 20 clips/speaker, 1-30 s.

### Training (labels = Vaani config)
| Split | Clips | Accuracy | 95% CI |
|---|---:|---:|---|
| train | 7,000 | 0.894 | 0.886-0.901 |
| valid | 1,500 | 0.831 | 0.812-0.849 |
| test | 1,500 | **0.815** | 0.795-0.834 |
Best epoch 10 of 30 (validation loss rises after it). sklearn LogisticRegression cross-check (C=0.01): test 0.804.
Curves: `results/vaani_jh_v1/train/training_curves.png`, `history.csv`.

### On the transcribed Vaani Bhojpuri set (13,138 clips, 23.71 h), against grammar-marker labels from the HUMAN
### reference transcripts (5,911 Bhojpuri / 1,101 Hindi / 6,126 unclear; scored on the 7,012 clear clips)
| Filter | Accuracy | Balanced acc. | Cohen's kappa | Hindi recall | Hindi precision | Bhojpuri wrongly dropped |
|---|---:|---:|---:|---:|---:|---:|
| Old (CLSRIL + LR, non-Vaani training data) | 0.761 | 0.582 | 0.155 | 0.32 | 0.28 | 747 |
| **New (CLSRIL + linear, Vaani only)** | **0.870** | **0.787** | **0.539** | **0.67** | **0.57** | **367** |
Markers: Bhojpuri बा बाटे बानी हवे हव रहल गइल कइल हमनी रउआ हमार रहली; Hindi है हैं था थी थे रहा रही गया गयी किया
मैं मेरा नहीं; label if one side has >= 2 markers and >= 2x the other. Read check of 30 random clips per label: Bhojpuri
30/30 clearly Bhojpuri; Hindi ~25/30 clearly Hindi (rest mixed); 'unclear' mostly Bhojpuri with unlisted forms.

Corpus CER by reference label: Hindi 0.0756, Bhojpuri 0.1170, unclear 0.1439. Truly Hindi clips have LOWER ASR CER,
so "dropping clips lowers CER" does not show that a filter removes Hindi: the old filter lowered CER
(0.1227 -> 0.1189) by dropping hard clips, while the new one raises it (0.1227 -> 0.1276) by dropping Hindi.
Hindi by reference is concentrated in Saran (42%), Sitamarhi (32%, 53 clips) and Gorakhpur (13%); most other
districts 0-4%.
