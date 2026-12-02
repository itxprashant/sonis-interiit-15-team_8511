# Choosing a transcript from ten ASR beams without the reference

## Question and data

The reference-best beam lowers WER substantially, but it **uses the correct
transcript to choose a candidate**. This experiment asks whether a selector
using only the ten candidate texts and model scores can recover more of that
gain. It uses the same 1,866 successful clips from the 2,000-input Vaani
Bhojpuri run. All these clips are from the dataset's `train` split.

The numeric `idx % 5 == 0` rule assigns **379 clips to development** and the
remaining **1,487 to held-out evaluation**. Length penalties, margin thresholds,
hybrid weights, and the small learned reranker use only development references.
No tested selector sees a held-out reference when choosing a beam. The oracle
does use held-out references and is shown only as an upper bound. This is an
internal split of one dataset slice; it is not an independent speaker or
recording-disjoint test set.

All WER/CER values use `src_final.score_asr.norm_light` on reference and
hypothesis. The analysis checked that all **18,660 candidate** word and
character edit counts match `jiwer` after that normalization. Corpus WER/CER
divide summed edits by summed reference words/characters.

## Held-out results

| Reference-free selector | WER | CER | WER change vs beam 1 |
|---|---:|---:|---:|
| Beam 1 (length-adjusted model score) | 35.803% | 13.140% | — |
| **Highest raw joint log-probability** | **35.435%** | **12.999%** | **−0.368 pp** |
| Word MBR, uniform candidate weights | 35.907% | 13.241% | +0.104 pp |
| Word MBR, raw-probability weights | 35.571% | 13.070% | −0.232 pp |
| Word MBR, beam-score weights | 35.775% | 13.132% | −0.028 pp |
| Character MBR, uniform weights | 35.899% | 13.116% | +0.096 pp |
| Character MBR, raw-probability weights | 35.587% | 13.011% | −0.216 pp |
| Raw score + word-consensus penalty, tuned on development | 35.491% | 13.043% | −0.312 pp |
| Raw score + character-consensus penalty, tuned on development | 35.491% | 12.996% | −0.312 pp |
| Beam score + word-consensus penalty, tuned on development | 35.759% | 13.101% | −0.044 pp |
| Ridge WER predictor trained on development | 35.847% | 13.252% | +0.044 pp |
| Length penalty tuned on development | 35.435% | 12.999% | −0.368 pp |
| Raw-score margin gate tuned on development | 35.435% | 12.999% | −0.368 pp |
| **Reference-best oracle (not deployable)** | **29.421%** | **10.678%** | **−6.382 pp** |

Here **pp means percentage points**, not relative percent. Raw probability
removed 92 word errors on the 1,487 held-out clips versus beam 1 (8,953 →
8,861). A paired clip bootstrap gives an exploratory 95% interval of **0.199
to 0.541 percentage points** for this WER gain. The interval describes
resampling this dataset slice and does not establish transfer to new speakers
or data. Comparisons across many methods were not adjusted for multiple
testing.

## Hypotheses tested

1. **Change the length penalty.** Candidate score was reconstructed as raw
   log-probability divided by generated token count to a chosen exponent
   `alpha`. The saved beam scores permit token-count recovery to within 0.01
   token for every candidate. Development WER selected **alpha = 0**, exactly
   the raw-log-probability rule. On held-out clips WER increased from 35.435%
   at `alpha=0` to 35.803% at `alpha=1` (the original beam ranking) and
   36.247% at `alpha=2`.
2. **Choose a consensus transcript by minimum Bayes risk (MBR).** For each
   candidate, estimate expected word or character edit distance to the other
   nine candidates. Uniform and model-score-weighted pseudo-posteriors were
   tested. Raw-weighted word MBR reached 35.571% WER; raw-weighted character
   MBR reached 35.587%. Neither beat direct raw probability. The candidate
   set is narrow and its normalized weights are not a calibrated posterior
   over all possible transcripts.
3. **Combine model score with consensus.** Development-tuned penalties on
   expected word/character distance produced 35.491% WER at best, slightly
   worse than raw probability. A conservative rule that uses the raw winner
   only when its score exceeds beam 1 by a tuned margin selected a threshold
   of **zero**, again the raw rule.
4. **Predict WER from candidate features.** A simple Ridge reranker used
   development labels and score, length, rank, and consensus features, then
   selected on held-out clips without their references. It reached 35.847%
   WER. This does not rule out a stronger reranker trained on more diverse
   labeled data; it shows that this small feature-only model did not help.

The raw rule's observed WER advantage over the closest hybrid was only
**0.056 pp**; its paired-bootstrap interval against that hybrid includes zero.
Therefore the experiment supports **keeping raw log-probability as the current
simple selector**, not a strong claim that it is universally superior to all
consensus variants.

## Interpretation and next step

No score-only or text-consensus metric tested here recovered the oracle's
roughly six-point WER gain. The oracle directly minimizes error against the
reference; model probability and candidate agreement are only proxies for
that error. Ten beams may also share the same model bias. Reordering them
cannot produce a correct transcript absent from the candidate set.

For a materially better selector, the most defensible next experiment is an
**independent audio-conditioned signal**—for example, a second recognizer or
an acoustic verifier that scores each candidate against the clip—evaluated on
speaker/recording-disjoint validation and test splits. A larger learned WER
predictor could also be tested, but it should be trained only on separate
development references and checked on genuinely held-out audio. The current
data provide no evidence to replace the raw-probability rule with MBR or the
tested Ridge reranker. Research on N-best rescoring has combined acoustic and
linguistic features for this purpose ([Fohr and Illina, 2020](https://arxiv.org/abs/2011.00975));
that is a direction for a new experiment, not a result established here.

## Reproduction and outputs

- [Experiment script](experiment.py) computes every selector and the paired
  bootstrap intervals.
- [Machine-readable summary](summary.json) contains unrounded metrics,
  development tuning grids, and confidence intervals.
- [Held-out choices](heldout_choices.csv) gives the selected beam rank for
  each method and held-out clip.
- [ASR candidates](../../runs/beam10_rawprob_2000/results.csv) are the input.

```bash
.venv/bin/python -B -m src_final.analysis.beam_reranking_2000.experiment \
  src_final/runs/beam10_rawprob_2000/results.csv \
  --out-dir src_final/analysis/beam_reranking_2000
```
