# Scoring text-normalisation approaches

Papers: [`text_normalization.md`](text_normalization.md). Designs: [`architectures.md`](architectures.md). Official protocol: `ps.md` §4.6 and Appendix B. Terms: [`glossary.md`](glossary.md).

Two different questions. **Official Part 3** asks native listeners whether they *heard* the right amount, name, and mixed-language voice (5 points). **Development scoring** asks which of A–E you should keep, every day, without a jury. This note is the second, built so that it *predicts* the first.

The literature is almost all **text-side** TN: written in, spoken-form string out, compared to Kestrel. Our contest is **audio-side** spoken NER: raw agent text in, waveform out, listener transcribes the span. A system that wins sentence accuracy on Google TN can still lose facts points if the TTS says `C R` or `सेब`. Score both layers, and never promote a model on text-side numbers alone.

```mermaid
flowchart TD
  Sys["system under test"] --> T["text frontend output"]
  Sys --> A["TTS waveform"]
  T --> L1["L1 tagger: span F1, lang, keep_source"]
  T --> L2["L2 verbalise: multi-ref match, digit-preserve, unrecoverable"]
  A --> L3["L3 facts: ASR of span vs accepted readings"]
  A --> L4["L4 names: GOP / ABX vs reference clip"]
  A --> L5["L5 mixed language: LID, switch-SIM, pause"]
  L1 --> Tab["compare A-E on the same items"]
  L2 --> Tab
  L3 --> Tab
  L4 --> Tab
  L5 --> Tab
  Tab --> Hum["small human subset, same questions as the contest"]
```

---

## 1. What the contest actually scores

Frozen in `ps.md`. Internal metrics that do not move these numbers are diagnostics, not the goal.

**Facts and names (3 pts).** Each gold span is an amount, date, time, ID, or name. For the first four, a listener writes the **words they heard**, any script. The answer is correct iff it matches an accepted reading, word-for-word in order. Script, spelling, spacing, punctuation do not count. Unlisted readings that still follow Appendix B are marked unlisted and counted correct. For names, the listener plays the **reference recording** and says yes/no on pronunciation. A listener’s score on a reply is the share of that reply’s spans they got right. Average over listeners, then over replies. Points = `3 ×` that mean.

**Mixed-language (2 pts).** Three yes/no questions; the reply passes only if all three are yes. Average the pass rate. Points = `2 ×` that mean.

1. Right language: no Hindi `the` as English “the”; English with Indian English sounds.
2. Same person: voice does not jump at a language change.
3. Natural: no pause/stress/robot at the switch.

**Appendix B** is the multi-reference policy. Amounts: lakh/crore (Tamil latcham/kodi), dhai/saade, “two point five crore”; currency before or after. Not: reading the rupee sign, or changing scale to million. Dates/times: either language, ordinal or cardinal day; not “four colon thirty”. IDs: every character, in order; digits one-by-one or groups of two; double/triple; `@` at / at the rate. Names: the sound of the reference clip.

Baseline (reported, not scored): Part 2 voice + `sarvamai/sarvam-m` with the Appendix C prompt, greedy. Compare to that on the same items. Rules-only is an extra comparison, not the contribution.

Listeners are the only official judge. Everything below is a **proxy** you calibrate on a small human subset.

---

## 2. How papers score TN (and where each number lies)

### Sentence accuracy, token accuracy, WER

| Paper | What they report | Trap |
|---|---|---|
| Sproat & Jaitly, Interspeech 2017 | **Sentence accuracy only.** They could not align input tokens to output words. | One bad span zeros the sentence. PLAIN-only sentences look perfect. |
| Zhang et al., CL 2019 | Three rates: **All** tokens, **Semiotic class** tokens (not copy/sil/punct), **Sentence**. Best English ~97.8% sentence / high-90s token. Covering grammar: count of **unrecoverable** errors fixed (e.g. 80 tokens, all unrecoverable). | All-token accuracy is dominated by copy. They already split it; copy that split. |
| Proteno, NAACL 2021 | **WER** (Levenshtein on the spoken string) plus classification accuracy as a diagnostic. Tamil test WER 3.3. They chose WER *because* their classes are not Zhang’s 16. | Classification accuracy ≠ WER: masculine/feminine cardinals can both be right. Do not compare Proteno class-acc to Zhang class-acc. |
| Bakhturina et al., Interspeech 2022 | Sentence accuracy with **relaxed format** (“fifth of November two thousand twenty” = “November fifth twenty twenty”). Three sets: GoogleTN 7551, LibriTTS-need-TN 7677, **EngConf** 231 confusing items. | Duplex 99.07% on GoogleTN and **55%** on EngConf. In-domain sentence acc is not disambiguation skill. |
| Thutmose, Interspeech 2022 (ITN) | Multi-ref sentence accuracy; errors split **digit** vs **other**; WER vs a single corpus ref; a **HARD** set with ≥1000 examples per class. Unrecoverable counted **by hand**, per class. | Default GTN test is a contiguous easy slice. HARD is the one that moves. Digit error ≈ unrecoverable for numbers. |
| NeMo Duplex docs | Same GTN sentence acc. They force long integers to digit-by-digit in training because the net cannot learn large cardinals. | If you train on that rewrite, test digit-by-digit gold, you are not testing Indian crore verbalisation. |
| Zhang, Bartley et al., ICASSP 2024 | Auto exact-match, then **manual taxonomy**: format, paraphrase, fix, artifact, translation, other, unrecoverable. GPT-4: 540 auto errors → 108 real; 9 unrecoverable vs Kestrel 1. | Exact match against Kestrel punishes felicity. Their taxonomy is the right analysis, not a scalar. |

Zhang’s two error kinds are the contest’s facts score in other words:

- **Recoverable:** “forty-five kilometer” — meaning intact, morphology wrong. Appendix B would usually still accept the amount.
- **Unrecoverable:** “thirty-five kilometers” or `3 cm` → “three kilometers” — meaning changed. Facts score 0.

Kestrel gold is not clean. Zhang: ~0.1% English / 2.1% Russian annotation error on ~1k tokens. ICASSP 2024 found Kestrel itself wrong (e.g. `9/11` as “nine elevenths”). A model that “loses” to Kestrel gold may be right. Always keep a multi-ref list and a human pass on disagreements.

### Spoken NER / ASR metrics we invert

Official facts scoring is NER on what was heard. The ASR literature names this.

| Metric | Paper | Use here |
|---|---|---|
| NE-WER | Garofolo et al. 1999; surveyed in Galibert/LREC-style work | WER **restricted to entity words**. Ignores errors outside the span. |
| NEER | Mdhaffar et al., Interspeech 2022 | WER-like on **entity concepts**: insertion/deletion/substitution of a whole entity. Closest automatic analogue of “share of facts the listener got right.” |
| ETER | Ben Jannet / Galibert, LREC 2014 | Nested entities (`₹2.5 cr` = MONEY wrapping CARDINAL+SCALE). Optional; our gold is flat spans. |
| Slot Error Rate | Galibert et al. 2011 | `(I+D+S)/N` on slots. Detect + type + value as one object. |
| ATENE | Jannet et al., Interspeech 2015 | Risk that ASR errors break downstream NER. Inverse: TTS errors on a span break the listener’s entity. Justification for **not** using utterance WER. |
| PolyWER | Kadaoui et al., EMNLP Findings 2024 | Multi-ref CS WER: original, transliteration, translation. Algorithm: a hyp word is correct if it matches **any** aligned reference. This is Appendix B as a metric. |
| MR-WER | Ali et al., ASRU 2015 | Same idea for unstandardised orthography. Five human transcripts; match any. |
| toWER / poWER | Emond 2018; Srivastava & Sitaram 2018 | Transliteration-aware WER for roman Hindi. Use when the ASR writes `the` and gold is `थे`. |

### Tagging metrics (CoNLL / SLP3 18.6)

Token accuracy is a lie when most tokens are `O` / PLAIN. Report **span exact-match F1** (same start, end, type) as in NER. Optional relaxed F1: right type, overlapping span. Language and keep_source are extra labels on the same span; score them as separate F1s, not mixed into class F1.

LID papers (Das & Gambäck, LinCE, GLUECoS) report **token F1**, often with a homograph subset. Report `the`/थे and `meeting-ல` as their own rows.

Homograph papers (Gorman LREC 2018, Nicolis SSW 2021) report **per-word accuracy** on a closed list, not sentence acc. Keep that: one number for `polish`/`Polish`, one for `the`/थे.

Name papers (Bansal Interspeech 2020) report **pronunciation accuracy** against a reference, not NER F1. GOP (Witt & Young, Speech Communication 2000) is the automatic version: duration-normalised log posterior of the intended phones vs a phone loop.

### Mixed-language listening (the 2-point block)

TN papers do not score this. CS TTS papers do.

| What | Source | Proxy |
|---|---|---|
| Language-switch vs language-influence | Ramani et al. (Tamil / Indian English bilingual TTS) | Separate rates. Their best system still ~23% influence. That is the “right language” no. |
| Preference split | Cao / Zhao CS TTS | Intelligibility, fidelity, **speaker-consistency AB** as different questions. Copy the split; do not fuse into MOS. |
| SIM at the switch | Seed-TTS eval harness | Cosine of speaker embeddings. Use `wavlm-base-plus-sv` (Part 2). Add **switch-span SIM**: Hindi region vs English region of the *same* utterance. |
| Rhythm of the span | Grabe & Low nPVI; Yazawa 2022 | %V and VarcoV as well as nPVI. Compare language spans to native refs, not to the enrolled speaker’s other language. |
| Robotic / pause | Voice quality / CPP notes in the Part 3 dump | Pause ratio at LID changes; do not use UTMOS as a reward (*Limits of reference-free metrics*, 2026: predictors go to chance on clean TTS). |

---

## 3. Development pipeline

Build **one item file** (the mid-term 50+50 replies plus a larger internal set). Every system, including the Appendix C baseline, writes (a) rewritten text (b) waveform. Metrics below read those two files. No metric sees another system’s output except the human CMOS-style subset.

### Layer 0 — gold, before any model

For each reply, store:

```
span_id, char_start, char_end, surface,
class, lang, keep_source,
accepted_readings[],          # Appendix B, both languages, both scripts
name_ref_wav,                 # if PERSON
intended_phones               # optional, from MFA on the name clip
```

Also store a **confusing slice** (Bakhturina EngConf): `1/4`, `1995` year vs page vs PNR, `911`, `Dr`, `the`, Apple-the-brand vs apple-the-fruit. And a **HARD slice** (Thutmose): at least N examples per class, not a random Wikipedia dump. PLAIN-heavy data will give 99% sentence acc to a copy baseline.

Accepted readings must include felicitous variants up front: `डेढ़ सौ` / `एक सौ पचास`; `एप्पल` / `Apple`; “January fourth” / “the fourth of January”; “double nine” / “nine nine”. Appendix B is the inclusion rule. Scale change (`crore` → `million`) is **not** a variant; it is unrecoverable.

Hold out every sentence a human corrected. Grammar-synthesised pairs are train/dev only.

### Layer 1 — tagger (text, no TTS)

Compares A, C, D’s encoder, and E-as-tagger. Does not need a voice.

| Metric | Definition | Kill criterion |
|---|---|---|
| Span-F1 (class) | CoNLL exact span + type | Cannot find `₹2.5 cr` or types it LETTERS |
| Span-F1 (lang) | Same spans, label is hi/en/ta/bho | Hindi verbaliser on an English year |
| Span-F1 (keep_source) | Brand/name vs translate | `Apple` → fruit |
| Homograph acc | Closed list, per lemma | `the` as English |
| Segmentation acc | Zhang: % sentences with wrong token boundaries | `2.5 cr` split so `cr` is LETTERS |

Report **per class**, not micro only. MONEY, DATE, TIME, ID, PERSON, HOMGRAPH, KEEP_SOURCE as rows. Micro-F1 will hide 10% ID errors.

### Layer 2 — verbaliser (text, no TTS)

Compares A’s grammars, B’s lattice choice, D’s decoder, E’s rewrite.

Normalise before compare (ICASSP 2024; Bakhturina): case, punctuation, optional articles (`the` fourth), `sil` tokens, UK/US spelling. Then:

**Multi-ref exact match (primary).** Hyp is correct if, after the same normalisation, its token sequence equals **any** accepted reading. This is Thutmose’s multi-ref sentence/span acc and PolyWER’s “match any reference.”

**Digit-preserving / unrecoverable (kill).** Following Thutmose digit-error and Zhang recoverable vs not:

- Extract the numeric value and the unit/scale from hyp and from gold (covering grammar or a small parser).
- **Digit error** if the integer/decimal value differs, a digit is dropped/inserted, or the scale changes (`crore`→`million`, `cm`→`km`).
- **Format error** if value and scale match but word order/articles/oh-vs-zero differ (ICASSP “format”).
- **Keep-source error** if a KEEP_SOURCE span was translated (`सेब`).

Count unrecoverable **by class**, as Thutmose Table 5. A 0.2% rate on CARDINAL is a contest-losing facts error; a 2% format rate is not.

**Class-conditional WER.** Single-ref WER against the *closest* accepted reading (min Levenshtein over the list). Use this to debug, not to rank: WER punishes `dhai crore` vs `two point five crore` if you forgot to put both in the list.

**Lattice recall (B only).** Fraction of gold readings that the covering grammar actually emitted. If recall < 1, B cannot win that item no matter how good the LM is.

Do **not** rank systems on exact match against a single Kestrel/NeMo string.

### Layer 3 — facts in audio (predicts the 3 points)

Same gold spans. Synthesize. ASR the **span** (time-align with WhisperX / MFA; if alignment fails, ASR the whole utterance and extract by fuzzy match).

Judges: Whisper-large-v3 **and** an Indic ASR (IndicWhisper / IndicConformer). Whisper is biased on Tamil; Svarah shows it is decent on Indian English (~7% WER). A span is automatically correct if **either** judge’s transcript multi-ref-matches an accepted reading (PolyWER). If they disagree, queue for human.

This is NEER with ASR in the loop: entity insertion/deletion/substitution, not utterance WER. Utterance WER will credit PLAIN and hide `C R`.

Report:

- Facts-auto = mean over spans of `1[multi-ref match]`
- Digit-error-auto = mean of digit-preserve failures (even if WER looks small)
- Per class, per language pair

Calibrate: on 50 human-transcribed spans, measure agreement of Facts-auto with the official “words heard” rule. If Cohen’s κ < 0.7, fix the ASR or the accepted-reading list, not the TN model.

### Layer 4 — names in audio

Not WER. The official task is ABX against a clip.

- **GOP** (Witt & Young): forced-align intended phones (from the reference clip via MFA) vs a phone loop on the synthesised name span. Low GOP → likely no.
- **Embedding ABX:** cosine of a speaker-agnostic content embedding (e.g. WavLM layer used for content, or a phone posterior) between synth span and reference clip. Threshold on a development pair set.
- **Human:** same yes/no as the contest, on a 20-name subset, every time you change G2P.

Bansal-style mixlingual G2P is the system; GOP/ABX is the metric. NER F1 on PERSON is Layer 1 only.

### Layer 5 — mixed-language (predicts the 2 points)

Run on the full waveform, not the span.

| Official no | Automatic proxy |
|---|---|
| Word in the wrong language (`the`) | Token LID on ASR transcript vs intended `lang`. Homograph list scored separately. |
| English that is not Indian English | Phone-level: aspiration / rhoticity vs an IndE reference set (Svarah / IndE forced alignment). Coarse: LID says `en` but GOP vs US-English lexicon is *higher* than vs IndE lexicon — that is a fail. |
| Voice jumps at a switch | Switch-span SIM (`wavlm-base-plus-sv` of region A vs region B). Also SIM of each region to the enrollment clip. A drop at the boundary is the “same person” no. |
| Pause / stress / robot at switch | Pause duration at LID change vs pause elsewhere; CPP if you have Praat. UTMOS only as a **broken-audio alarm**, never as a ranking reward. |

Ramani’s two rates (switch vs influence) are worth logging separately. Influence can pass LID and still fail “right language.”

### Layer 6 — human subset (the calibration)

Whenever you compare two architectures for a decision, run the **official questions** on a fixed 20-reply subset (10 hi-en, 10 ta-en), at least two bilingual listeners, blind, mixed with the Appendix C baseline. Do not invent a 1–5 MOS. Cooper et al. 2025 and *Stuck in the MOS pit* (SSW 2023): MOS is the wrong instrument; the contest already replaced it with transcription + three binaries.

If Layer 3 says A beats E on facts-auto but humans do not, believe humans and debug the ASR. If humans and Layer 3 agree, you can iterate on auto for a week.

---

## 4. How to judge architectures A–F

Same items, same voice checkpoint, same seed. The Appendix C baseline is always a column. Rules-only (NeMo Hindi + indic-numtowords) is a second column.

| Question | Metric | Who should win |
|---|---|---|
| Do we find the spans? | L1 span-F1 | A/D encoder; C if data is tiny; E if the prompt lists classes |
| Do we pick date vs fraction? | L2 match on EngConf slice | **B** (lattice+LM). A without rescoring loses here (Bakhturina: DetWFST 69% vs WFST+LM 94% on EngConf). |
| Do we preserve digits and scale? | L2 digit-error, L3 digit-error-auto | **A/B** grammars. D only if covering grammar is on. E open-rewrite loses (ICASSP unrecoverable 9 vs 1). |
| Long IDs / PNR | L2 every-character (Appendix B) | A digit grammar. C AGs cannot synthesise unseen 12-digit strings. |
| `Apple` vs `सेब` | L1 keep_source + L2/L3 keep-source error | Encoder head + gazetteer. E if prompted with the pair; dangerous if not. |
| `the` / थे | Homograph acc + L5 LID | Encoder homograph head. Sentence LID (IndicLID) will miss it. |
| Names | L4 GOP/ABX + 20-name human | Mixlingual G2P (Bansal), not the number grammar. |
| Tamil/Bhojpuri with little data | L2 WER on Proteno-style set | C to bootstrap, then A. |
| Domain shift off GoogleTN | L2 on LibriTTS-like / agent text | B and A. Duplex-style seq2seq overfits GTN (90% LibriTTS vs 99% GTN). |
| Official 2-point block | L5 + Layer 6 | Frontend cannot save a voice that concatenates two monolingual models. If A’s text is right and L5 still fails, the bug is Part 2, not TN. |
| “TTS will learn TN” (F) | L3 digit-error-auto | Expect unrecoverable amounts. Zhang 2019: you cannot patch the waveform. |

**Ablate in this order**, or you will not know which stage died:

1. Gold verbalisations fed to TTS → upper bound on facts given a perfect frontend (Layer 3/4/5).
2. Architecture output text vs gold (Layer 1–2).
3. Architecture text through TTS vs (1) (Layer 3–5). The gap is TTS, not TN.
4. Appendix C baseline through the same TTS.

If (1) already fails facts, stop tuning the tagger and fix G2P/TTS. If (2) is strong and (3) is weak, the renderer/script policy is wrong (mixed vs matrix script). If (2) is weak on EngConf and strong on cardinals, you need B, not a bigger seq2seq.

**Statistical caution.** 25 official replies per pair is small. Internally use more, but report bootstrap CIs on Facts-auto. A 1% sentence-acc gain on PLAIN-heavy GTN is noise. A 10-point gain on the confusing slice is a paper.

---

## 5. Test sets to actually build

| Set | Size (order of) | Role |
|---|---|---|
| **Agent-dev** | 200 hi-en + 200 ta-en replies you wrote, never in train | Closest to official items. Every span has accepted_readings. |
| **Confusing** | ~200 items, EngConf-style | `1/4`, `1995`, `911`, `Dr`, `the`, Apple/सेब, `2.5 cr` vs `CR`. Ranks B vs A. |
| **HARD-class** | ≥100 per class: MONEY, DATE, TIME, PHONE, ID, PERSON, LETTERS | Thutmose HARD. Ranks grammars on rare formats. |
| **Keep-source** | ~100 pairs (brand vs common noun) | Apple phone / एक सेब; Paytm / pay them. |
| **Homograph** | WikipediaHomographData (en) + hand `the`/थे, `kal`, `meeting-ல` | Layer 1/5. |
| **Name-clips** | Every PERSON in agent-dev | Layer 4. Consent: Appendix D. |
| **Bhojpuri** | few hundred speaker-checked grammar outputs | Not official Part 3, but the verbaliser test. |
| **Human-20** | 10+10 frozen | Layer 6. Never train on it. |

Do not rank on Google TN English except as a sanity check that the English grammar still copies Kestrel on PLAIN. Its spoken forms are American and single-ref.

---

## 6. Reporting table (put this in the report)

One table per language pair. Columns: Appendix C baseline, rules-only, A, A+B, A+B+E-ranker, F if you tried it.

Rows:

1. L1 span-F1 class / lang / keep_source
2. L2 multi-ref match, overall and on Confusing
3. L2 digit-error rate (↓), unrecoverable count by class
4. L3 Facts-auto (↑), agreement with Human-20
5. L4 name GOP / Human-20 name yes-rate
6. L5 token-LID F1, switch-SIM, pause-at-switch
7. Human-20: facts share, 3-question pass rate (the official formulae)
8. Latency to first audio, if you claim efficiency

State the accepted-reading list version and the ASR revision in `freeze.txt`. A metric that changed because Whisper updated is not a modelling win.

---

## 7. What not to use as a ranking score

| Tempting number | Why it misleads |
|---|---|
| Token / sentence accuracy on Google TN | PLAIN-dominated; American gold; Duplex 99% there and 55% on EngConf. |
| Single-ref WER on spoken form | Punishes Appendix B variants. Proteno WER is fine *inside* one annotation project, not across systems with different tokenisers. |
| Class accuracy | Many classes share an output (Proteno). |
| Utterance WER of TTS | ATENE/Jannet: WER ≠ entity quality. The LM in ASR will “fix” पल/फल. |
| UTMOS / DNSMOS / NISQA | *Limits of reference-free metrics*: chance on commercial TTS. Alarm for clipped audio only. |
| PESQ / STOI / MCD | Wrong signal; skip (reading-start.md). |
| MOS 1–5 | Official protocol already rejected it for Part 3. |
| SIM of the whole utterance | Can stay high while the switch sounds like a different person. Use switch-span SIM. |

---

## 8. Minimal week-one harness

If you implement nothing else:

1. Gold spans + accepted_readings on 50 agent replies.
2. Multi-ref exact match on frontend text (Layer 2).
3. Digit-preserve check on MONEY/DATE/ID.
4. WhisperX span ASR → multi-ref match (Layer 3).
5. A 20-item confusing set where A and B are allowed to disagree.

That is enough to prefer B on `1/4` and A on `₹2.5 cr` without waiting for a jury. Add Layer 6 before you freeze.
