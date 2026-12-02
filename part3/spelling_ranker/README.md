# Spelling ranker on the tagger's MuRIL (LoRA adapter + scoring head)

**Question.** We need a second MuRIL only to pick among IndicXlit's spellings of a romanised word (`kal` -> कल, काल, कॉल, ...).
Can the MuRIL inside the trained tagger do that job too, through a small LoRA adapter, and pick better?

**Answer.** Yes. One MuRIL tags the reply and ranks the spellings, and it beats the second-MuRIL rerank on held-out words
(`results/spell_v1_eval_*.json`). The tagger's output does not change, because the adapter is switched on only while ranking.

Everything is in this folder, outside `frontend/`: the runtime [`head.py`](head.py) (`HeadRanker`) and the training, data and
analysis code. Nothing in `frontend/` imports the `HeadRanker`; the shipped spelling ranker (`frontend/common/spell_freq.py`, weights
`spell_freq/`) reads this folder's `freq_large/data/freq_table.json.gz`.

---

## 1. What the model is

```
                       the tagger's MuRIL encoder (frozen, 12 layers, from V2_s1234)
                                          |
        adapter OFF  ---------------------+---------------------  adapter ON
             |                                                         |
  tagger head: Linear(768 -> 72) + CRF                       ranker head: Linear(768 -> 1)
  -> one label per word (HI / B-MONEY.hi ...)                -> one score per candidate spelling
```

| part | what it is | trainable parameters |
|---|---|---|
| encoder | MuRIL base from the tagger V2 (`V2_s1234`, MuRIL + CRF over 72 joint labels). Frozen: no tagger weight changes | 0 |
| LoRA adapter | rank 16, alpha 32, dropout 0.05, on the `query` and `value` projections of all 12 attention layers (peft) | 589,824 |
| scoring head | `Linear(768, 1)` on the mean hidden state of the candidate's word pieces | 769 |
| `a` | one learned number that weighs IndicXlit's own score for the candidate. Starts at 1.0 and ended at 1.84 | 1 |
| **total** | | **590,594** (0.25% of MuRIL) |

**How one candidate is scored.** Each of IndicXlit's top 8 spellings is placed into the sentence, and the result goes through the
encoder as one row:

```
[CLS]  left context   CANDIDATE   right context  [SEP]  the word as typed  [SEP]
       (<=24 words,   (<=40       (<=24 words,           (<=24 pieces;
        <=56 pieces)   pieces)     <=40 pieces)            segment B)

score = w . mean(hidden states of the CANDIDATE pieces) + b  +  a * IndicXlit_log_score
```

The highest of the 8 scores wins. All candidates for all romanised words in a reply go through as one batch (up to 256 rows), so
ranking costs about one extra batched encoder call per reply. The old rerank needed several masked passes per candidate, on a second
237M-parameter model.

**Loss.** Cross-entropy over the 8 candidates of each word (softmax over their scores; the target is the written spelling).

**Same encoder, two jobs.** `HeadRanker` patches the 24 `query` / `value` layers with a wrapper that adds the low-rank update only
while a flag is on. It sets the flag inside `scores()` and clears it in a `finally` block. So `tagger.tag(...)` gives exactly the
labels it gave before. Do not tag and rank at the same moment from two threads.

**Limit.** The ranker can only choose among IndicXlit's top 8. If the right spelling is not in them, it cannot recover it
(`data/check.py` measures how often it is).

## 2. Where the training data comes from

Only the `claude_synth_*` rows of the tagged pool are excluded by name. Several sources below are not plain human-written text (see the table).

The idea is to take real sentences written in the native script, where we know the right spelling of every word. We replace each
word with a romanised spelling that a real person typed for that word. Then we ask the model to recover the native spelling from
IndicXlit's candidates, in its sentence.

### Step 1: native-script sentences

| script | sources | kept (hi / ta) |
|---|---|---|
| `data/build_sents.py` | our tagged pool `gemma_v1` (real text, all splits): hi `cucom_agent`, `cucom_user` (CuCom is synthetic), `massive_hi`, `comi`, `naamapadam_hi`, `phinc`; ta `sangraha_ta`, `massive_ta`, `civicdex`, `naamapadam_ta`. **No `claude_synth_*` rows** | 59,641 / 48,757 |
| `data/build_more.py` | OPUS-100 (subtitles, software text), Samanantar, IndicInstruct chats (anudesh, oasst1, lm_sys; Hindi only; user and assistant turns, so some model-written text), IndicSentiment reviews (test and validation splits) | 333,945 / 510,707 |
| `data/build_web.py` | Sangraha verified web text, shard 0 | 150,000 / 300,000 |

Filters:
- Pool sentences: 3–60 words, with at least 2 native-script words.
- Other sources: 4–30 or 5–30 words, with at least 60% of the words in the native script.
- Every sentence that also appears in the Dakshina sentence test set is removed (564 hi, 35 ta from the web text).

### Step 2: a real romanised spelling for each word (`data/lex.py`)

Each native word gets one spelling sampled from human or mined romanisations:

- **Dakshina** lexicons (spellings typed by native speakers), weighted 3× their attestation count.
- **Aksharantar** training pairs, weighted 1×. Hindi rows from its `Existing` source are dropped: a spot check found odd spellings such as हम -> hmm.
- A spelling is kept only when its first letter can spell the word's first sound. This removes misaligned rows such as the Tamil
  lexicon's நீர் -> moolam.

Words with no known spelling stay in the native script. 92% of Hindi and 85% of Tamil pool words got a spelling.

### Step 3: the training pack (`data/make_pack.py`)

The pack takes every pool sentence plus 15% of the web and the other sentences:

| | Hindi | Tamil |
|---|---|---|
| sentences | 132,133 | 171,105 |
| unique typed spellings | 48,990 | 208,881 |

### Step 4: candidates and decisions (`train/cands.py`, `train/prep_spell.py`, on the GPU)

1. Run IndicXlit top 8 (with scores) for every typed spelling.
2. Build the context the way the frontend sees it. A word in the function-word table (`frontend/data/function_words.tsv`) takes
   its table form, so it is never ranked. Every other romanised word around the target takes IndicXlit's first choice.
3. Make one **decision** per typed word that is not in the table. A decision holds the context, the typed form, the 8
   candidates, their IndicXlit scores and the index of the written spelling. A word is kept only when the written spelling is in the
   top 8.
4. A decision is **hard** when IndicXlit's first choice is wrong. Easy decisions are sampled at 12%. The training set takes hard decisions up to 70% of
   the cap (`CAP`, 400,000 in `jobs/ranker.sh`) and fills the rest with the sampled easy ones.
5. Sentences whose id hash ends in `0` go to dev, which keeps the natural mix of easy and hard words (sampled at 5%, at most 20,000 decisions per language; `train.py` evaluates on at most `--dev_cap` 5,000).

| set | Hindi | Tamil | what it is |
|---|---|---|---|
| train | 241,375 (178,155 hard) | 262,488 (120,085 hard) | 503,863 decisions in all |
| dev | 2,351 | 4,523 | held-out sentences, natural mix |
| agent test | 163 | none | the 288 hand-written Hinglish agent replies (`data/agent_prep.py`): every romanised Hindi word that is not in the function-word table and whose written form is in the top 8 |

## 3. Training run (`jobs/ranker.sh`, cluster A100)

```
python train.py train <tagger_dir> <out_dir> --train spell_hi_train.jsonl spell_ta_train.jsonl \
       --dev spell_hi_dev.jsonl spell_ta_dev.jsonl --steps 20000 --bs 32 --group lang
```

| setting | value |
|---|---|
| steps / batch | 20,000 × 32 decisions (256 encoder rows per step), about 1.3 epochs |
| optimiser | AdamW, lr 2e-4, weight decay 0.01, gradient clip 1.0 |
| schedule | linear warm-up over the first 5% of steps, then linear decay to 0 |
| precision | bf16 autocast |
| time | 26 min |
| saved | `adapter/` (peft) + `head.pt` (`w`, `a`) + `config.json`, written at every evaluation |

The dev curve is in [`results/spell_v1_config.json`](results/spell_v1_config.json).

## 4. Evaluation

The metric is the percentage of decisions where the pick is the written spelling, counted only on words whose written spelling
is in the top 8, on Hindi dev, Tamil dev and the Hinglish agent replies. Three ways of picking are compared:
- **IndicXlit first:** take IndicXlit's top choice.
- **Old rerank:** the second, stock MuRIL scores each candidate by masked-LM pseudo-likelihood in the sentence, then
  `xlit + 0.2 × PLL`.
- **Ranker head:** this model.

Numbers: `results/spell_v1_eval_*.json`.

**What it uses** (`interp/spell_ablate.py` -> `results/spell_ablate.json`). Each arm removes one part of the input: IndicXlit's
score (`a` = 0), the sentence, the typed spelling, both sentence and score, all but 2 words of context on each side, or the LoRA
adapter (the head on the frozen tagger states).

## 5. Side experiment: a type-choice adapter (not used)

`type_choice/` trains the same architecture for a different job. For a span the tagger is unsure about, it picks between the
span's readings under different types (the corpus label, the tagger's label, the tagger's top 3 types). The data is 102,232
training rows (types drawn from the confusion table) and 550 held-out rows where the tagger was really unsure.

Its gain over the tagger's own reading is small and it fails when the answer is "not a span". The probes in
`interp/type_interp.py`, `interp/all_spans.py` and `interp/why_probe/` show why: once told which words form a span, the frozen
tagger already names the type about as well as any probe does. The hard question is whether the words form a span at all. The adapter
is not used. Results are in `results/type_v1*.json`, `results/all_spans.json` and `results/why_probe.json`.

## 6. Use it

```python
from tagger.muril import MurilTagger
from spelling_ranker.head import HeadRanker

tagger = MurilTagger("<V2_s1234 dir>")
ranker = HeadRanker(tagger, "<spell_v1 dir>")          # holds adapter/adapter_model.safetensors, adapter/adapter_config.json, head.pt
labels = tagger.tag([words], ["hi-en"])                  # unchanged by the ranker
pick = ranker.pick(words, [(i, "kal", [("कल", -0.1), ("काल", -2.3), ...])])   # index of the chosen candidate per word
```

The weights are about 2.4 MB and are **not in git**. They are on the cluster and on the team server at `translit_research/ranker_head/out/spell_v1/`.
The adapter was trained on the encoder of V2_s1234, which is discontinued and must not ship (trained on Claude-written rows, PS §9); it does not
carry over to B_s4's MuRIL without a retrain. `HeadRanker` is not wired in: `frontend.renderer.pipeline.build_frontend` ranks spellings with IndicXlit plus the
masked-LM MuRIL rerank, and nothing in `frontend/` imports `spelling_ranker`.

## 7. Reproduce

The data steps run on CPU. `RANK_HEAD_WS` is a workspace that holds `dataset/dakshina/dakshina_dataset_v1.0/`,
`dataset/aksharantar/{hin,tam}/` and `dataset/tagged_preview/train_copy/gemma_v1.jsonl.gz`. `$X` is a folder with
`data/google-dakshina.csv` (the Dakshina sentence test set, used to remove its sentences) and `data/verified/{hin,tam}/data-0.parquet`
(Sangraha). Run `build_more.py` from a folder whose `raw/` holds the OPUS-100, Samanantar, IndicInstruct and IndicSentiment parquet
and json files at the paths in the script.

```bash
cd spelling_ranker/data
export RANK_HEAD_WS=<workspace> PYTHONPATH=<repo root>
python build_sents.py                         # -> sents_{hi,ta}.jsonl, romans_{hi,ta}.txt
python build_more.py $X                       # -> sents_{hi,ta}_more.jsonl
python build_web.py 150000 $X                 # -> sents_{hi,ta}_web.jsonl
python agent_prep.py <eval_all.jsonl>         # -> agent.json (the hand-written agent replies)
python make_pack.py agent.json                # -> spell_pack/
XLIT_DIR=<indicxlit dir> python check.py      # optional spot check: is the written word in IndicXlit's top 8?
```

The GPU part is `jobs/ranker.sh`: candidates -> decisions -> training -> evaluation, plus the type-choice adapter when its data
exists. It is the job script exactly as it ran on the cluster, so its paths are cluster folders. Change the variables at the top
before running it elsewhere. `jobs/ranker_r4.sh` is the same run with LoRA rank 4; its results were not brought back.

Seeds are the ones the run used (`random.seed(7 / 13 / 11)` in the builders, `Random(0)` for the pack, decisions and training
order). They are left unchanged so the data can be rebuilt exactly; they predate the repo's `shared.rng` rule.

## Files

| path | what |
|---|---|
| `head.py` | `HeadRanker`, the runtime (loads the adapter onto a loaded tagger) |
| `data/lex.py` | native word -> typed spellings (Dakshina + Aksharantar, with the filters above) |
| `data/build_sents.py`, `build_more.py`, `build_web.py` | the three sentence sources |
| `data/make_pack.py` | the training pack |
| `data/agent_prep.py` | the Hinglish agent test set |
| `data/check.py` | top-8 reach spot check |
| `train/cands.py` | IndicXlit top 8 for every spelling |
| `train/prep_spell.py` | spelling decisions (and the agent test decisions) |
| `train/train.py` | the model, training and evaluation (`train` / `eval`; `--pll` adds the old rerank as a baseline) |
| `jobs/ranker.sh`, `jobs/ranker_r4.sh` | the cluster jobs |
| `type_choice/` | the type-choice data (`tag.py`, `build.py`, `run_all.sh`) |
| `interp/` | ablations and probes |
| `results/` | configs with the dev curves, evaluations, interpretation outputs |
