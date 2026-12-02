# Track 1 Part 3 literature catalog (raw)

As of 21 October 2026. This is the exhaustive reading dump for **Part 3: Say it right**. Every entry has a link, a short description, and why it matters for us. A filtered start list lives in [`track1_part3_reading_start.md`](track1_part3_reading_start.md).

Part 3 is not “make nicer TTS.” The 3-point core is **spoken NER**: find the special spans in messy agent text (names, amounts, dates, times, IDs, language-tagged homographs), then make those spans **audible as the right entity**. Cloning quality is the remaining 2 points so the entities are said by one bilingual person.

The pipeline is NER-shaped:

1. **Detect the span** (like BIO tagging): `₹2.5 cr`, `4:30`, a PNR, a UPI ID, `Aishwarya`, Hindi `the`.
2. **Classify it** (like an NER type, but the tagset is *semiotic classes* + language): MONEY, TIME, DATE, TELEPHONE/ID, PERSON, LANG=hi|en|ta, HOMGRAPH.
3. **Fill the slot** into a structured object (Kestrel protocol buffers): currency=INR, amount=2.5, scale=crore.
4. **Verbalize / phonate** that object into words or phones the voice model can read (`dhai crore` *or* `two point five crore`; name phones matching the reference clip).
5. **Hear it back as entity F1**: listeners transcribe the span. That is NEER with a human ASR in the loop.

Official listeners are native bilinguals. Automatic metrics below are for **our** development loop only. They do not replace the mid-term / final listening protocol.

---

## 0. How the official score maps onto literature

| Official item | What listeners actually do | NER / speech name |
|---|---|---|
| Facts (amounts, dates, times, IDs) | Transcribe *words heard*, match any accepted verbalization | Span detect + type (MONEY/DATE/TIME/ID) + verbalize; **NEER / entity F1**; multi-ref because one entity has many surface forms |
| Names | Play a reference clip, yes/no “same pronunciation” | PERSON span + **spoken** realization (G2P / gazetteer); GOP or ABX on that span only |
| Right language | No Hindi *the* as English “the”; English with Indian English sounds | Token-level LID as an extra NER tag; homograph is a typed span |
| Same person | Voice does not jump at a switch | Not NER. SMOS / SIM. Needed so the entity is said by the cloned speaker. |
| Natural | No pause at switch, no misplaced stress, not robotic | Not NER. Fluency around entity boundaries. |

Learned contribution must include **weights we train**. Prompted `sarvamai/sarvam-m` + frozen Part 2 voice is the scored baseline. Training-data generators ≤ 24B, open, frozen.

---

## 0.5 Spoken NER: the actual Part 3 task

Standard NER tags `Aishwarya` as PERSON and `₹2.5 cr` as MONEY, then stops. We cannot stop. A correct PERSON tag with the wrong phones still scores 0 on names. A correct MONEY tag read as “two point five C R” still scores 0 on facts.

So Part 3 is **NER whose label is a spoken form**, with extra types NER usually ignores.

| Span in the PS | NER-like type | Extra type bits | Spoken target |
|---|---|---|---|
| `Aishwarya`, Indian names | PERSON | script (roman vs native), language of origin | phones of the reference clip, not English letter-names |
| `₹2.5 cr` | MONEY | currency, scale (lakh/crore), matrix language | any Appendix B verbalization |
| `4:30` | TIME | 12 vs 24, Hindi *saade char* vs English | accepted readings |
| PNR, UPI, vehicle no. | ID / TELEPHONE / ELECTRONIC | char-by-char vs grouped | digit/letter names in the right language |
| Hindi `the` in Latin | homograph / LANG | not a classic NER type | थे, never English “the” |
| `meeting-ல` | LOAN + TAMIL-CASE | stem English, suffix Tamil | English stem phones + Tamil case phones |

Kestrel/Sparrowhawk already treat this as sequence labeling: tokenize → **classify semiotic class** → fill a protobuf → verbalize. Neural TN (Zhang 2019, NeMo Duplex) is a **tagger + decoder**, i.e. NER then seq2seq. That is the learned frontend the PS asks for.

**Where the first dump was thin:** we listed TN and LID as frontend steps, not as entity extraction. We did not pull spoken-NER metrics (NEER, ETER, NE-WER, ATENE), Indic NER sets (Naamapadam, HiNER), or code-mix entity shared tasks (CMEE-IL: Hindi–English **and** Tamil–English tweets). Those belong here.

### Spoken NER / entity metrics (audio in, entities out — we invert the arrow)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Jannet et al. 2015 — *How to evaluate ASR output for NER?* | https://www.isca-archive.org/interspeech_2015/jannet15_interspeech.pdf | WER ≠ entity quality; ATENE estimates risk that ASR errors break NER | Our inverse: TTS errors on a span break the listener’s entity. Score **spans**, not whole-utterance WER. |
| NE-WER / NEER | Mdhaffar et al. 2022 Interspeech | WER computed only on entity concepts | Closest automatic analogue to the 3-point facts score. |
| Galibert et al. 2011 — structured NE in ASR | https://aclanthology.org/I11-1058.pdf | Slot Error Rate on transcripts | Hierarchical IDs (UPI, vehicle) are structured entities. |
| ETER (Ben Jannet / Galibert 2014) | http://lrec-conf.org/proceedings/lrec2014/pdf/960_Paper.pdf | Entity Tree Error Rate for nested entities | `₹2.5 cr` = MONEY wrapping CARDINAL + SCALE. |
| *I’ve Heard of You!* (2024) | https://arxiv.org/html/2412.19102v1 | TTS-synthesize Spoken NER data for unseen names | Recipe for name training data from a gazetteer + LLM (≤24B) + TTS. Unseen names are the hard set. |
| ETAPE / QUAERO spoken NE evals | French eval campaigns | Extended NE taxonomy from speech | Historical spoken-NER protocol. |

### Text NER datasets we can train the detector on

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Naamapadam (Mhaske et al. ACL 2023) | https://aclanthology.org/2023.acl-long.582/ | Largest Indic NER: PER/LOC/ORG, Hindi **and Tamil**, IndicNER | PERSON detector for names. Not money/IDs. |
| HiNER (Murthy et al. LREC 2022) | https://aclanthology.org/2022.lrec-1.475/ | 109k Hindi sentences, **11 tags including Time and Number** | Closer to our tagset than PER/LOC/ORG-only. |
| CMEE-IL / FIRE 2016 | https://www.au-kbc.org/nlp/CMEE-FIRE2016/ | **Hindi–English and Tamil–English** tweet entity extraction, 22 types | Only public CS entity task with **both** of our language pairs. Gupta et al. LREC 2018: https://www.cse.iitb.ac.in/~pb/papers/lrec18-codemix.pdf |
| LinCE / GLUECoS NER tracks | already in §7 | CS NER | Token NER on Hinglish. |
| WikiANN / CoNLL | classic | Weak for Indian names and rupees | Pretrain only. |

Classic NER is still missing MONEY-with-crore, PNR, UPI, vehicle numbers. Those live in **semiotic class** taxonomies, not CoNLL.

### Semiotic classes = NER for numbers and IDs

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Ebden & Sproat — *The Kestrel TTS text normalization system* | https://doi.org/10.1017/s1351324914000175 | Classify token → protobuf (DATE, MONEY, …) → verbalize | **This is NER for TTS.** Two-stage: detect/type, then realize. |
| Sparrowhawk `semiotic_classes.proto` | https://github.com/google/sparrowhawk/blob/master/src/proto/semiotic_classes.proto | CARDINAL, DECIMAL, MONEY (has `code_switch` for Hindi–English), DATE, MEASURE, TELEPHONE | Schema for our spans. `code_switch` on Money/Date is the bilingual verbalization flag. |
| Esch et al. 2017 — expanded semiotic taxonomy | https://www.isca-archive.org/interspeech_2017/esch17_interspeech.pdf | Richer NSW classes | IDs, URLs, emails. |
| Ritchie et al. 2019 — unified verbalization, South Asian number names | https://www.isca-archive.org/interspeech_2019/ritchie19_interspeech.pdf | Templates + **lakh/crore factorizations** | Indian number names are a first-class grammar, not English millions. |
| Sproat NSW 2001 | classic | Non-standard words | Original “these tokens are not words” paper. |

### Names as entities that must be pronounced

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Bansal et al. Interspeech 2020 — mixlingual G2P | https://www.isca-archive.org/interspeech_2020/bansal20_interspeech.pdf | Regional **entities** in roman CS text; Identify–Transliterate–Phonate vs one mixlingual G2P; +28% pronunciation | **The name paper.** Entities in the wrong script. |
| Parlikar et al. — Festvox Indic frontend | https://www.cs.cmu.edu/~awb/papers/LREC16_parlikar.pdf | Indic G2P; CS and named entities in the wrong script | LID → normalize spelling → native G2P. |
| *How do you pronounce your name? Improving G2P with transliterations* | ACL 2011 | Name G2P from mined transliterations | Aksharantar foreign-word slice is this data. |
| Indian name/brand gazetteers (engineering) | e.g. openhinglish `gazetteers/names.tsv` | Lookup before G2P | Allowed beside a learned tagger; PS says rules can sit beside weights. |

**Dev score that matches the 3 points:** for each gold span, (a) did we detect it, (b) did we type it, (c) did the **audio** match an accepted verbalization / name clip. That is precision/recall of entities, not MOS.

---

## 1. Speaker-owned vs language-owned characteristics

This table is the working hypothesis you already wrote. Citations below are the papers that **justify or complicate** each row. Do not treat the ticks as proven; several rows are mixed.

| Characteristic | Take from enrolled speaker | Take from native speakers of the target language | What the literature actually says |
|---|---|---|---|
| Timbre / formant scale | ✔ | | Source-filter: vocal-tract length and formants are speaker. AutoVC / SpeechSplit call this **timbre**. CrossSpeech++ puts it in the speaker generator. VTLN is the classical formant-scale control. |
| F0 register (mean, range) | ✔ | | Mean F0 and range are strongly speaker/sex. RAD-MMM **speaker-normalizes** F0 then predicts language/accent variation on top. Absolute Hz from the prompt; contour *shape* from language. |
| Voice quality (breathiness, creak) | ✔ | | CPP, HNR, H1–H2, spectral tilt. Forensic / VQ literature treats long-term setting as speaker. Creak can also be a **language/phrase-final** cue (English, some Tamil). Keep tendency from speaker; allow language-final creak. |
| Overall tempo and expressiveness | ✔ (relative) | | SpeechSplit **rhythm** vs **pitch**. Keep relative rate/energy vs that speaker’s mean; do not copy English stress-timing onto Tamil. |
| Intonation contour shapes | | ✔ | Keane: Tamil word-level rises + phrase-final fall. Hindi and Tamil question rises are language. Zhang 2019 / CosyVoice: **do not copy source-language prompt text** into a cross-lingual decode or you get accent bleed. |
| Rhythm (nPVI, %V, vowel-length ratios) | | ✔ | Ramus %V, Grabe–Low nPVI. Hindi/Tamil more syllable/mora-timed; Indian English mixed but more syllable-timed than AmE. Language-owned. |
| Stress placement | | ✔ | English lexical stress vs Hindi/Tamil quantity/weight. Indian English has its own stress, not RP. |
| Segmentals (retroflex, aspiration, vowel quality) | | ✔ | Right-language score. Hindi aspiration vs Tamil lack of it; ழ; Indian English retroflex /t d/, weak aspiration. CLS / unified parser is the phone inventory. |
| Pause and phrasing | partly | mostly | Speaker pause *rate* is a habit. Phrase boundaries, question pauses, Tamil SOV-final lengthening are language. Unnatural pauses **at code-switch** are the failure mode the PS names. |

**Implication for the model.** Speaker encoder / prompt should carry timbre, F0 mean/std, CPP/HNR, relative rate. Language ID + phonemes + a language-side duration/F0 predictor should carry phones, stress, nPVI-like timing, and contour templates. Mixing those two streams is the whole “same person / right language” tradeoff (Zhang 2019 adversarial speaker, CrossSpeech++, CosyVoice dropping prompt *text* in cross-lingual mode).

---

## 2. Official-style evaluation and why generic MOS is not enough

### 2.1 Subjective protocols

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| ITU-T P.800 | https://www.itu.int/rec/T-REC-P.800 | ACR MOS 1–5 | Naturalness MOS ancestors. Official Part 3 is **not** this; it is three binary questions plus fact transcription. |
| ITU-T P.808 | https://www.itu.int/rec/T-REC-P.808 | Crowdsourced MOS | How to run cheap internal MOS; not the contest protocol. |
| Cooper, Huang, Toda, Yamagishi — *Good practices for evaluation of synthesized speech* (2025) | https://arxiv.org/html/2503.03250 | MOS vs AB/ABX, BWS, MUSHRA-like; true MUSHRA needs anchors TTS lacks | How we should **not** overclaim MOS. Use ABX for “same person” and “name match.” |
| Gutkin, Clark, et al. via SSW — *Stuck in the MOS pit* (SSW 2023) | https://doi.org/10.21437/ssw.2023-7 | MOS methodology is inconsistent; quality MOS ≠ naturalness MOS | Official “natural” is closer to a **pass/fail fluency+prosody** check than 1–5 quality. |
| Bailly et al. — *Hot topics in speech synthesis evaluation* (SSW 2025) | https://www.isca-archive.org/ssw_2025/bailly25_ssw.pdf | One-size MOS is dead; task-specific questions | Closest meta-paper to Part 3’s three yes/no items. |
| Seed-TTS CMOS protocol | https://arxiv.org/html/2406.02430 | CMOS −2..+2 vs human, after hearing the speaker prompt | Best template for **same person + expressiveness** vs the real bilingual recording. |
| UniCoM SIS (Speaker Identity Score) | https://arxiv.org/html/2508.15244v1 | 1–5 “is this one speaker?” | Direct automatic/human proxy for official “same person.” |
| Cao / Zhao CS TTS preference tests | https://www1.se.cuhk.edu.hk/~hccl/publications/pub/Icassp20_cstts_camera_ready.pdf | Separate MOS for intelligibility, fidelity, **speaker-consistency AB** | Copy this split in our internal tests. |
| IWSLT 2026 Cross-Lingual Voice Cloning track | https://iwslt.org/2026/voice-cloning | Content consistency, speaker cosine, speech quality | Same three axes as Part 2/3, different languages. |
| IWSLT 2026 paper — *Balancing Linguistic Intelligibility and Speaker Identity* | https://aclanthology.org/2026.iwslt-1.12/ | Tradeoff is real; Arabic hardest | Expect SIM vs phone-accuracy Pareto. Do not optimize only WavLM-SIM. |

### 2.2 Objective quality (use as smoke tests, not as the score)

| Paper / tool | Link | What it is | Relevance |
|---|---|---|---|
| PESQ (ITU-T P.862) | https://www.itu.int/rec/T-REC-P.862 | Intrusive codec quality | **Do not use** for neural TTS. Built for telephone codecs. |
| STOI | Taal et al. 2011 | Short-time objective intelligibility | Same caveat; needs aligned reference. |
| MCD | Kubichek / Toda | Mel-cepstral distortion | Only for vocoder/copy-synthesis ablations. |
| MOSNet (Lo et al. 2019) | https://arxiv.org/abs/1904.08352 | First learned MOS predictor | Ancestor; superseded. |
| NISQA (Mittag et al.) | https://github.com/gabrielmittag/NISQA | Dimensional quality + naturalness | Useful for artifact spotting. Weak on clean modern TTS. |
| UTMOS (Saeki et al. 2022) | https://arxiv.org/html/2204.02152v2 | VoiceMOS 2022 winner | Standard non-intrusive MOS. Domain-shift risk on Indic + CS. |
| UTMOSv2 (Baba et al. 2024) | cited in TTSDS2 | SSL MOS | Same. |
| DNSMOS / P.808 (Reddy et al.) | CosyVoice 3 uses it | Enhancement MOS | CosyVoice 3 / CV3-Eval quality axis. |
| SQUIM (Kumar et al. 2023) | cited in TTSDS2 | MOS + PESQ/STOI with non-matching ref | Stronger MOS predictor in TTSDS2. |
| SCOREQ | cited in “Limits of reference-free metrics” | | Best of the old predictors on artifact-rich sets; **chance on commercial TTS**. |
| VoiceMOS Challenge 2022/2023/2024/2026 | https://arxiv.org/html/2609.13792 | Predict MOS, emotion, **speaker and accent similarity** | 2026 Track 3 is exactly SPK vs ACC similarity — the split we need. Baseline = ECAPA cosine. |
| TTSDS2 (Minixhofer et al. 2025) | https://arxiv.org/abs/2506.19441 | Multi-metric TTS eval vs MOS/CMOS/SMOS | Best current cookbook of objective families. |
| *The Limits of Reference-Free Speech Quality Metrics…* (2026) | https://arxiv.org/html/2609.13150 | UTMOS/NISQA/DNSMOS collapse to chance on clean TTS | **Do not RLHF on UTMOS.** Use it only to catch broken audio. |
| VERSA / Amphion eval stacks | community toolkits | Batteries-included WER+SIM+MOS | Good engineering, not a paper. |

### 2.3 Speaker similarity

| Paper / model | Link | What it is | Relevance |
|---|---|---|---|
| x-vectors (Snyder et al.) | classic | TDNN speaker embeddings | Historical. |
| GE2E (Wan et al.) | Google | Speaker encoder used in SV2TTS | Many cloning papers still cite this. |
| ECAPA-TDNN (Desplanques et al.) | SpeechBrain `spkrec-ecapa-voxceleb` | Current cheap SIM | VoiceMOS 2026 zero-shot SPK/ACC baseline. |
| WavLM-base-plus-sv | https://huggingface.co/microsoft/wavlm-base-plus-sv | Official **Part 2** SIM | Keep using this so Part 2 and Part 3 internal numbers match. |
| WavLM-large SV (Chen et al.; Seed-TTS) | Seed-TTS eval | Industry SIM | Seed-TTS / F5 / CosyVoice tables. Not the contest encoder. |
| ERes2Net (CosyVoice 3) | CV3-Eval | Another SIM | Don’t mix encoders in one table. |
| Resemblyzer / WeSpeaker / CAM++ / 3D-Speaker | various | | Extra checks; secondary. |
| Gengembre et al. 2024 — *Disentangling prosody and timbre embeddings via voice conversion* | https://www.isca-archive.org/interspeech_2024/gengembre24_interspeech.pdf | ASV embeddings ≠ full speaker for cloning | Explains why SIM can be high while listeners say “different person” at a switch (prosody leak). |

**Dev protocol we should copy:** Seed-TTS-Eval — https://github.com/BytedanceSpeech/seed-tts-eval — WER from ASR + SIM from WavLM-large. Swap in Whisper-large-v3 (forced lang) and wavlm-base-plus-sv to match the contest.

### 2.4 Content / “right language” / names

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Standard WER/CER | ASR vs verbalized text | | Facts score is **multi-reference WER on the verbalization**, not on `₹2.5 cr`. |
| PolyWER (Kadaoui et al. 2024) | https://aclanthology.org/2024.findings-emnlp.356/ | Multi-ref CS WER: transliteration + translation | Closest automatic analogue to Appendix B multiple accepted readings. |
| toWER / poWER | Emond 2018; Srivastava & Sitaram 2018 | Transliteration / pronunciation optimized WER | Hinglish script mismatch. |
| MER / TER for CS | Zhou, Shen & Guo | Mixed error rate | Hindi–English script mix. |
| Concatenated-tokenizer CS ASR + LID (Toshniwal-style successors; 2023 CALCS) | https://ar5iv.labs.arxiv.org/html/2306.08753 | Token-level language ID from ASR | Automatic **right language** proxy: phone/token LID vs intended LID. |
| CS ASR survey (2025) | https://arxiv.org/html/2507.07741 | Metrics zoo for CS | Read the evaluation section. |
| GOP (Witt & Young; DNN GOP 2015) | https://doi.org/10.21437/slate.2015-13 | Phone-level “was this the intended phone?” | Name scoring without a listener. Need a Hindi/Tamil/English phone ASR. |
| PER as human/ASR phone error | SynPaFlex Tacotron2 paper | https://ar5iv.labs.arxiv.org/html/2304.08209 | Phoneme input vs grapheme: PER 0.46% vs 1.49% | Argument for optional **phoneme-level pronunciation control**. |
| Whisper-large-v3 | OpenAI | Contest intelligibility ASR in Part 2 | Biased against Tamil (high WER on real Tamil). Use IndicConformer / IndicWhisper as a **second** judge. |
| Svarah (Indian English ASR bench) | https://arxiv.org/abs/2305.15760 | Whisper-large ~7.2 WER on Indian English | “Indian English, not US English” is measurable. |

---

## 3. Fluency, rhythm, intonation, voice quality (the “natural” box)

### 3.1 Rhythm metrics (language-owned)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Ramus, Nespor, Mehler 1999 | classic; summary http://www.cs.columbia.edu/~fadi/candidacy/DialectModeling/ramus_sp02.pdf | %V, ΔC, ΔV | Hindi/Tamil should sit with high %V, lower ΔC than English. |
| Grabe & Low 2002 | http://wwwhomes.uni-bielefeld.de/gibbon/AK-Phon/Rhythmus/Grabe/Grabe_Low-reformatted.pdf | nPVI-V, rPVI-C | Your table’s nPVI row. Compute on MFA-aligned vowels. |
| White & Mattys 2007 | VarcoV / VarcoC | Rate-normalized | Better than raw Δ when tempo differs by speaker. |
| Dellwo / UZH rate-normalization | https://doi.org/10.5167/uzh-45236 | Which normalization to use | Don’t mix speaker tempo into language rhythm. |
| Yazawa et al. 2022 — rhythm metrics on L2 | https://www.isca-archive.org/speechprosody_2022/yazawa22_speechprosody.pdf | nPVI often fails; %V and segVarco work | If we monitor nPVI, also log %V and VarcoV. |
| Dauer 1983; Pike / Abercrombie | classics | Stress- vs syllable-timing as a tendency | Conceptual background only. |
| Sirsa & Redford 2013/2014 | https://pmc.ncbi.nlm.nih.gov/articles/PMC4028080/ | Hindi vs Telugu L1 effects on Indian English | IE rhythm is **not** just L1 dump; IE is its own target. |
| Fuchs — duration-based rhythm in IndE | https://www.uni-muenster.de/imperia/md/content/englischesseminar/gut/labphon13-fuchs.pdf | nPVI-V lower than BrE | Target for English spans: Indian English, not AmE/BrE. |
| Krivokapić — AmE vs IndE rhythm convergence | https://sites.lsa.umich.edu/jelenakrivokapic/wp-content/uploads/sites/201/2014/12/Krivokapic_Labphon_2013.pdf | Mixed timing; IndE more syllable-timed | Same. |

### 3.2 Intonation and stress (language-owned)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Keane — *Intonational phonology of Tamil* (2014) | https://doi.org/10.1093/acprof:oso/9780199567300.003.0005 | AM analysis: word-level rises, phrase-final exception, questions, focus; diglossia | **Primary Tamil intonation paper.** Do not copy English nuclear falls onto Tamil. |
| Keane 2007 ICPHS — F0 alignment in Tamil | http://www.icphs2007.de/conference/Papers/1451/1451.pdf | Fall-rise-fall per word; final verb declines | Implementation target for Tamil contours. |
| Keane 2006 — Tamil rhythm / timing | cited in the 2014 chapter | Formal vs colloquial Tamil differ in timing | Written-to-spoken extra. |
| Maxwell et al. 2018 — IndE pitch accents | https://www.isca-archive.org/speechprosody_2018/maxwell18_speechprosody.pdf | Hindi/Bengali L*+H vs Tamil/Telugu more H*; earlier peaks for Tamil L1 | English spans should follow **Indian English**, and L1 of the enrolled speaker will leak. Decide if that leak is “same person” (good) or “wrong language” (bad). |
| Ohala — Hindi phonology | UCLA Phonological Segment Inventory | Hindi stress, vowels, aspiration | Segmentals + stress. |
| Harnsberger / Féry / Patil — Hindi intonation | search “Hindi intonation AM” | Hindi phrase tones | Hindi question vs statement. |
| Pierrehumbert / ToBI / Ladd | AM theory | Vocabulary for contour shapes | Shared notation in logs. |

### 3.3 Pauses, rate, fluency

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| *Reference-Based Prosody and Rhythm Evaluation for Spoken Dialogue Systems* | https://arxiv.org/html/2606.31055 | Speech rate, articulation rate, pause ratio, mean pause; pauses ≥ 200 ms; percentile vs matched human refs | Best modern **fluency dashboard**. Flag unnatural pauses at switches. |
| *Toward Objective and Interpretable Prosody Evaluation in TTS* (2025) | https://arxiv.org/html/2511.02104v1 | Word duration, pause, F0, intensity, VQ vs linguistic structure | Align pauses to syntax, not to language ID changes. |
| Vietnamese boundary prediction (example of phrasing models) | https://www.isca-archive.org/interspeech_2021/trang21_interspeech.pdf | Pause prediction F-score | Frontend phrasing. |
| VAD + WhisperX / MFA | tools | Get word times | Required to compute any of the above. |

### 3.4 Voice quality (speaker-owned)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Hillenbrand & Houde — CPP | classic | Cepstral peak prominence | Breathiness. |
| Kreiman & Gerratt; Laver VPA | voice quality | Perceptual settings | |
| *Acoustic methods for breathy and whispery voices* (2025 review) | https://doi.org/10.1515/phon-2025-0007 | CPP, HNR, spectral tilt | Feature set. |
| Patman et al. 2025 Interspeech | https://www.isca-archive.org/interspeech_2025/patman25_interspeech.pdf | Which params capture breathy in healthy speech | H1–H2, CPP, HNR bands. |
| *Voice Mapping of TTS* (2026) | https://arxiv.org/pdf/2605.00861 | CPPs ~7–8 dB natural female; >10 dB robotic | Direct “robotic” detector for the official Natural question. |
| Xu et al. 2024 — VQ on telephone | https://www.isca-archive.org/interspeech_2024/xu24j_interspeech.pdf | Channel distorts VQ measures | Don’t trust CPP on 8 kHz telephony without checking. |
| eGeMAPS / openSMILE (Eyben) | | Standard LLDs | Cheap feature dump. |
| VoiceSauce / Praat | UCLA / Boersma | Formants, H1*, HNR | Gold acoustic analysis. |

---

## 4. Disentangling speaker vs language (how to *implement* the table)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Zhang, Weiss, Zen et al. 2019 — *Learning to Speak Fluently in a Foreign Language* | https://arxiv.org/abs/1907.04448 | Tacotron multilingual; phonemic input; **adversarial speaker** so speaker isn’t a proxy for language | **Foundational CLVC paper.** Same problem as “same person / right language.” |
| Jia et al. / bytes TTS follow-ups | related Google work | Byte / lang embeddings | |
| AutoVC (Qian et al. 2019) | https://arxiv.org/html/1905.05879v2 | Bottleneck: content vs speaker | Timbre extraction. |
| SpeechSplit (Qian et al. 2020) | http://proceedings.mlr.press/v119/qian20a/qian20a.pdf | Content, **rhythm**, **pitch**, **timbre** | Maps almost 1:1 onto your table. |
| SpeechSplit 2.0 | https://arxiv.org/html/2203.14156v1 | Signal-processing constraints instead of bottleneck tuning | More stable split. |
| CrossSpeech (2023) | https://arxiv.org/html/2302.14370v2 | Speaker-independent acoustics for XL TTS | |
| CrossSpeech++ (2024) | https://arxiv.org/html/2412.20048 | **Decoupled language generator vs speaker generator** | Closest architectural paper to the table. |
| RAD-MMM (Badlani et al. Interspeech 2023) | https://www.isca-archive.org/interspeech_2023/badlani23_interspeech.pdf | Multilingual, multiaccent, multispeaker; speaker-normalized F0/energy | How to keep F0 register from speaker while transferring accent. |
| SpeechTripleNet | https://www1.se.cuhk.edu.hk/~hccl/publications/pub/mmfp3442-lu-CC-BY.pdf | Content, timbre, sequential prosody | |
| YourTTS (Casanova et al. 2022) | https://proceedings.mlr.press/v162/casanova22a.html | First public multilingual ZS-TTS; cross-lingual **native accent** | Native accent = language-owned segmentals+prosody. |
| VALL-E X | https://www.microsoft.com/en-us/research/project/vall-e-x/ | Lang ID + codec LM; XL cloning | Prompt language vs target language. |
| CosyVoice (Du et al. 2024) | https://arxiv.org/html/2407.05407 | **Drop prompt text/tokens in XL mode** so source-language prosody doesn’t leak | Direct recipe for “intonation from target language.” |
| CosyVoice 2 / 3 | https://arxiv.org/html/2505.17589v1 | In-the-wild; CV3-Eval | Eval suite + scaling. |
| Voicebox (Le et al. NeurIPS 2023) | https://arxiv.org/html/2306.15687 | Infilling = TTS + edit + XL | Also the “fix one word” extra. |
| XTTS (Casanova et al. 2024) | https://arxiv.org/html/2406.04904 | 16-lang ZS; **no Tamil/Hindi** | Architecture, not a baseline for us. |
| F5-TTS (Chen et al. 2024) | https://arxiv.org/abs/2410.06885 | Flow-matching; code-switching claimed | Base of IndicF5. |
| E2-TTS | cited in F5 | Pad text to speech length | |
| MaskGCT / FireRedTTS / Spark-TTS / Seed-TTS | various | Codec / AR SOTA | Cloning backbones from Part 2. |
| OpenVoice / StyleTTS 2 / Matcha-TTS | | Tone-color vs language | OpenVoice’s “tone color” ≈ timbre. |

---

## 5. Code-switching TTS (the “same person + right language + natural” core)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Thomas et al. Interspeech 2018 — *Code-switching in Indic Speech Synthesisers* | https://www.isca-archive.org/interspeech_2018/thomas18_interspeech.pdf | Hindi+English, Tamil+English, Hindi+Tamil HTS; DMOS | **First paper to read for Indian CS TTS.** Same language pairs as the PS. |
| Prakash et al. SSW 2019 — *Building Multilingual E2E Speech Synthesisers for Indian Languages* | https://www.isca-archive.org/ssw_2019/prakash19_ssw.pdf | MLCM + CLS; Hindi+English from pooled monolingual | Shared phone inventory = optional phoneme-control extra. |
| Ramani et al. IET 2016? — *Exploiting acoustic similarities between Tamil and Indian English* | https://digital-library.theiet.org/doi/full/10.1049/iet-spr.2016.0163 | Merge acoustically similar phones; MOS, **language-switch and language-influence** rates | They **named** the two failure modes of “right language.” 8% switch / 23% influence on their best system. |
| Ramani et al. SSW 2013 — Common Label Set | https://www.isca-archive.org/ssw_2013/ramani13_ssw.pdf | Unified HTS phoneset | Inventory for G2P. |
| Baby et al. TSD 2016 — Unified Parser | https://github.com/vikram-kv/Unified_Parser (paper PDF on IITM) | UTF-8 → CLS | Frontend G2P. |
| Cao et al. 2021 — *Improve Cross-lingual Voice Cloning Using Low-quality Code-switched Data* | https://arxiv.org/abs/2110.07210 | Pretrain on found CS audio; separate language encoders | Cheap way to get switch continuity without bilingual studio data. |
| Cao / CUHK — bilingual PPG CS TTS | https://www1.se.cuhk.edu.hk/~hccl/publications/pub/Icassp20_cstts_camera_ready.pdf | Speaker-normalized bilingual PPGs | Disentangle speaker from language at phone posterior level. |
| Zhao, Liu, et al. 2020 — mix monolingual + XL VC then train TTS | https://arxiv.org/abs/2010.08136 | Make pseudo-bilingual speakers | Data recipe if we only have monolingual clones. |
| *Analysis of Voice Conversion and Code-Switching Synthesis Using VQ-VAE* | https://arxiv.org/abs/2203.14640 | Quality **drops as switch count rises and switch spans get shorter**; accent transfer | Matches IWSLT note. Agent replies with many short English nouns will be the hard set. |
| UniCoM (2025) | https://arxiv.org/html/2508.15244v1 | Universal CS speech generator + SIS | Synthetic CS training data. |
| CMI-guided CS TTS for ASR (2026) | https://www.alphaxiv.org/abs/2606.19381 | Optimize TTS for code-mixing index match | Language-boundary pronunciation. |
| Amazon Polly Aditi/Kajal docs | https://docs.aws.amazon.com/polly/latest/dg/bilingual-voices.html | Production bilingual Hindi–English; mixed script; numbers | Existence proof; closed. Shows **script-aware LID + TN** is the productized solution. |
| Sarvam Bulbul | https://www.sarvam.ai/apis/text-to-speech | Code-mix when each language is in its own script; names/numbers | Baseline competitor; they want **own script**, we must handle **romanized Hindi**. |
| F5-TTS / IndicF5 CS claims | below | Seamless CS as a selling point | Our backbone candidates. |

**Failure modes to log (from this section):** language switch, language influence/accent bleed, babbling at the switch, speaker jump, pause at the switch, too many short switches.

---

## 6. Indian TTS systems, datasets, challenges (training and cloning)

| Paper / resource | Link | What it is | Relevance |
|---|---|---|---|
| IndicTTS / IITM DONLab | https://www.iitm.ac.in/donlab/indictts/about | Consortium studio TTS, 13 languages | Clean Hindi/Tamil read speech. |
| Baby / Murthy — *Resources for Indian languages* | https://www.tsdconference.org/tsd2016/download/cbblr16-850.pdf | CLS + parser + data | |
| OpenSLR IndicTTS (SLR64 etc.) | https://www.openslr.org | Hindi, Tamil, … studio | Classic. |
| SYSPIN / LIMMITS’23 | https://sites.google.com/view/syspinttschallenge2023/home | 40 h × 2 speakers × 9 langs; ICASSP SPGC | Hindi (not Tamil in the 2023 drop). Multi-speaker multilingual. |
| Rasa (Srinivasa Varadhan et al. Interspeech 2024) | https://www.isca-archive.org/interspeech_2024/srinivasavaradhan24_interspeech.pdf | Expressive Assamese/Bengali/**Tamil** | Tamil expressiveness; MUSHRA recipe. |
| IndicVoices-R (Sankar et al.) | https://arxiv.org/html/2409.05356v2 | 1704 h, 22 langs, restored ASR | Scale + speaker diversity. Zero-shot Indian voices. |
| *Phir Hera Fairy* / IndicF5 (2025) | https://arxiv.org/html/2505.20693v1 | Fine-tune English F5 on 1417 h IN11 | **Current open Indic cloning SOTA candidate.** Polyglot / CS. Weights: https://huggingface.co/ai4bharat/IndicF5 |
| Indic Parler-TTS | https://huggingface.co/ai4bharat/indic-parler-tts | 1806 h; 20 Indic + English; description prompting | No (or weak) cloning; good TN/style. Successor note: Indic-Speak. |
| Svara-TTS | https://huggingface.co/blog/kenpath/svara-tts-open-multilingual-speech-for-india | 19 langs + Indian English; CS-aware | |
| hinglish-tts (IndicF5 + IndicXlit) | https://github.com/harrrshall/hinglish-tts | Roman Hinglish → Devanagari → IndicF5 | Prototype of **learned/hybrid frontend** on our exact input type. |
| IndicF5-Hinglish fine-tune | https://huggingface.co/Saravananravi/indicf5-hinglish | Fine-tune on OpenSLR Hindi | End-to-end route. |
| OmniVoice (from Part 2 notes) | arXiv 2604.00688 | Hindi/English cloning numbers | Part 2 checkpoint we freeze. |
| A-DMA | arXiv 2610.14826 | Best published **cross-lingual** EN→HI/TA SIM | Lower bound on XL SIM. |
| MUCS 2021 CS ASR | https://www.openslr.org/104/ | 90 h Hindi–English spoken tutorials | Real CS **audio** for adaptation / eval, not studio TTS. |
| Kathbath | https://huggingface.co/datasets/ai4bharat/Kathbath | 1684 h ASR, 12 langs | Spontaneous; restoration possible. |
| IndicVoices | AI4Bharat | Conversational 22 langs | Parent of IV-R. |
| Google Crowdsourced Indic TTS | cited in IndicF5 | Extra speakers | |
| FLEURS / CS-FLEURS | Google | Multilingual / CS eval | Content consistency in many langs. |
| Common Voice | Mozilla | SIM test speakers | Seed-TTS-Eval EN half. |
| Synthetic Hinglish TTS set | https://huggingface.co/datasets/nameissakthi/hindi-english-bilingual | 10k CS utts from Parler | Distillation data; not human CS. |
| Blizzard Indic years | ISCA | Historical MOS | |

---

## 7. Learned frontend: LID, transliteration, TN, G2P, homographs

This is the **scored baseline’s job** (prompted 24B LLM) and our likely contribution if we take the learned-frontend route.

### 7.1 Word-level language ID (the *the* / थे problem)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Das & Gambäck / word-level LID 2014 | https://aclanthology.org/Y14-1041.pdf | Hinglish LID; homographs; F1 98/95 | Exact homograph problem. |
| Barman / Das / Solorio 2014 | https://aclanthology.org/W14-5152.pdf | n-gram + dict + SVM on Indian social media | |
| Microsoft LID-tool | https://github.com/microsoft/LID-tool | Production Hinglish word LID + dictionaries | Strong baseline to beat with a learned tagger. |
| LinCE (Aguilar, Kar, Solorio 2020) | https://arxiv.org/html/2005.04322v1 | CS benchmark: LID, NER, POS; **Hindi–English** | Train/eval token LID. No Tamil. |
| GLUECoS (Khanuja et al. ACL 2020) | https://aclanthology.org/2020.acl-main.329/ | HI–EN + ES–EN: LID, POS, NER, SA, QA, NLI | Same. |
| Bhasha-Abhijnaanam / IndicLID (Madhani et al. 2023) | https://ar5iv.labs.arxiv.org/html/2305.15814 | LID for **22 Indic languages in native and romanized script** | Sentence-level romanized LID. Not word-level, but the romanized Tamil/Hindi prior. |
| Mixed-script word LID (ISCON 2023) | IEEE | Ambiguous spellings, char embeddings | |
| Token-wise Indic LID dataset | https://huggingface.co/datasets/blue-machines/token_wise_lid_evaluation_dataset | Includes **Tamil** | Fill the Tamil gap in LinCE. |
| Tanglish/Hinglish sentence classifier | https://github.com/tathagata-raha/codemixed-language-identification | Sentence-level | Too coarse for *the*. |

### 7.2 Transliteration (roman Hindi/Tamil → native or phones)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Dakshina (Roark et al. LREC 2020) | https://aclanthology.org/2020.lrec-1.294/ https://github.com/google-research-datasets/dakshina | 12 South Asian langs: wiki, romanization lexicons, sentence pairs | **Named in the PS.** Word and sentence romanization. |
| Aksharantar (Madhani et al. EMNLP Findings 2023) | https://aclanthology.org/2023.findings-emnlp.4/ | 26M pairs, 21 langs; IndicXlit +15% on Dakshina | **Named in the PS.** Train transliteration. Test splits: native vs foreign words (names!). |
| IndicXlit | https://github.com/AI4Bharat/IndicXlit | Open model + server | Runtime roman→native. Will still misread `the`, `hai`, `me`. Needs LID first. |
| Unicode / Aksharamukha / indic-trans | libraries | Script conversion | Tamil–English mixed script. |

### 7.3 Text normalization / verbalization (₹2.5 cr, 4:30, PNR, UPI, vehicle no.)

TN = written → spoken. ITN is the opposite (ASR). We need **TN**. ITN papers still help because the grammars are dual.

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Sproat & Jaitly 2016 — *RNN Approaches to Text Normalization: A Challenge* | https://arxiv.org/pdf/1611.00068 | Google Wiki TN dataset; RNNs make **unrecoverable** errors | **Why covering grammars exist.** `3 cm` → “three kilometers” is a contest-losing fact error. |
| Zhang, Sproat, et al. 2019 CL — *Neural Models of Text Normalization for Speech* | https://direct.mit.edu/coli/article/45/2/293/1637/Neural-Models-of-Text-Normalization-for-Speech | Context-aware seq2seq + **FST covering grammars** | Canonical learned TN. Matches “learned, not rules-only” if the net is the contribution. |
| Ro, Stahlberg, Wu, Kumar 2022 | https://arxiv.org/abs/2202.00153 | Transformer/BERT two-stage TN | Upgrade of Zhang 2019. |
| NVIDIA NeMo Duplex TN | https://docs.nvidia.com/nemo-framework/user-guide/24.07/nemotoolkit/nlp/text_normalization/nn_text_normalization.html | Tagger + seq2seq decoder | Trainable duplex. |
| NeMo Hindi TN 2.0 + **Hi-En code-switched TN** | https://github.com/NVIDIA/NeMo-text-processing | lakh/crore, telephone, CS TN | Closest open grammar+neural stack for our facts. |
| Sparrowhawk | https://github.com/google/sparrowhawk | FST runtime, no public Hindi grammar | Production pattern. |
| EkStep / Vakyansh indic-punct ITN | https://github.com/Open-Speech-EkStep/indic-punct | WFST numbers for 11 Indic langs | Inverse of what we need; still a verbalizer in reverse. |
| indic-itn | https://pypi.org/project/indic-itn/ | Spoken → written, CS digits | Eval helper (listener transcripts → canonical). |
| hinglishNorm (Ghosh et al. COLING 2020) | https://aclanthology.org/2020.coling-industry.13/ | 13k HI–EN CS **normalization** pairs | Social-media TN, not rupees, but learned CS rewrite. |
| StreamTN (2026) | https://arxiv.org/html/2609.24267 | Streaming Chinese TN, 0.6B | Novelty: streaming frontend with few-word lookahead. |
| X2Streaming-TTS (2026) | https://arxiv.org/abs/2608.18661 | Causal commitment: don’t emit a number until it can’t change | **Exact novelty the PS names.** `3.` vs `3.14` vs `3:30`. |
| Indian money verbalizers (NeMo / rust TN) | e.g. https://docs.rs/text-processing-rs | ₹2.5 lakh / crore | Multiple accepted readings: *dhai crore* vs *two point five crore*. |

### 7.4 G2P, names, phoneme control

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| *DNN-based Speech Synthesis for Indian Languages from ASCII text* (SSW 2016) | https://arxiv.org/pdf/1608.05374v1.pdf | Hindi/Tamil/Telugu from noisy ASCII; uni/multi-grapheme vs G2P | **Direct ancestor of romanized TTS.** Schwa deletion is the Hindi failure mode. |
| CLS + Unified Parser | above | Deterministic Indic G2P | Shared inventory extra. |
| indic-g2p | https://github.com/Bindkushal/indic-g2p | IPA G2P; Hindi active, Tamil planned | |
| espeak-ng / phonemizer / epitran | tools | English G2P; weak Indian English | Need an **Indian English** lexicon. |
| CMUdict | | US English | Wrong target. |
| Name pronunciation / homographs in TTS | industrial (Polly lexicons, SSML `<phoneme>`) | | Optional extra: user supplies IPA/CLS for a name. |
| PER / GOP | above | Measure the extra | |

### 7.5 Tamil morphology and diglossia (meeting-ல, written→spoken)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Wikipedia Tanglish | https://en.wikipedia.org/wiki/Tanglish | English stems + Tamil case: *meeting-la*, *driver-kku*, *drive paṇṇu* | Exact PS example. LID must tag the **stem** English and the **suffix** Tamil. |
| DravidianLangTech workshops | https://aclanthology.org/volumes/2022.dravidianlangtech-1/ | Tamil NLP, CS, morphology | Many small papers; skim the proceedings. |
| Schiffman — Standard Spoken Tamil | https://ccat.sas.upenn.edu/~haroldfs/public/stantam/STANTAM.HTM | Literary vs spoken koiné | Written-to-spoken extra. |
| Asher & Annamalai — *Colloquial Tamil* | grammar | Spoken morphology | |
| Ferguson 1959 diglossia | classic | High/low variety | |
| Tamilvox “spoken compiler” | https://github.com/riit3sh/tamil-vox | *pannukiren* → *panren* | Engineering sketch, not a paper. |
| Sarvam translate colloquial mode | https://www.sarvam.ai/apis/translation | Formal/colloquial | Closed baseline for the extra. |

---

## 8. End-to-end mixed-text TTS (no separate frontend)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| Tacotron 2 / FastSpeech 2 / VITS | classics | Grapheme or phone E2E | |
| Bytes / UTF-8 TTS (Zhang 2019; later byte models) | | Mixed script without LID | Attractive for `meeting-ல` but historically worse pronunciation. |
| F5-TTS / E2-TTS | above | Raw text + ref audio | Fine-tune on mixed roman+native+English. |
| IndicF5 / Phir Hera Fairy | above | Already polyglot | Fine-tune on our agent text + verbalized audio. |
| Codec LMs (VALL-E, CosyVoice, Seed-TTS) | | Text tokens + speech tokens | Can overfit to script; need mixed-script packing. |
| MMS TTS (Meta) | | Many langs, not cloning | Grapheme coverage. |

E2E still **secretly** does TN inside the net. Unrecoverable number errors remain. A small learned tagger in front of E2E is usually how labs actually ship this.

---

## 9. Optional extra: fix one word in an existing recording

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| EditSpeech (Tan et al. 2021) | https://arxiv.org/html/2107.01554v2 | Partial inference + bidirectional fusion | Classic neural edit. |
| CampNet (2022) | https://arxiv.org/abs/2202.09950 | Context-aware mask prediction | |
| A3T (Bai et al. ICML 2022) | cited in https://arxiv.org/html/2407.17172 | Alignment-aware masked reconstruction | |
| FluentSpeech (ACL 2023) | Speech-Editing-Toolkit | Diffusion edit + stutter | Boundary smoothness. |
| Voicebox | https://arxiv.org/html/2306.15687 | Duration then infill masked frames | Strongest conceptual match to “regenerate only that word.” |
| VoiceCraft (Peng et al. 2024) | https://arxiv.org/html/2403.16973v3 https://github.com/jasonppy/voicecraft | Codec infill; RealEdit human “indistinguishable” | Best open edit model to try. |
| Speech Editing summary (2024) | https://arxiv.org/html/2407.17172 | Survey of the above | Read first in this bucket. |
| Toolkit | https://github.com/zain-jiang/speech-editing-toolkit | CampNet/A3T/EditSpeech/FluentSpeech | |

**Our eval for this extra (from the PS):** (1) is the word now right? (GOP / native yes-no vs name reference) (2) can blind listeners spot the splice? (ABX original vs edited).

---

## 10. Streaming / lookahead (novelty)

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| X2Streaming-TTS | https://arxiv.org/abs/2608.18661 | Causal commitment + speech-state inheritance | Few-word lookahead TN + no click at chunk boundaries. |
| StreamTN | https://arxiv.org/html/2609.24267 | Dual-track 0.6B TN | Learned streaming frontend vs prompted 24B. |
| Incremental TTS literature (Maurya, Stephenson, etc.) | search “incremental TTS lookahead” | Older neural incremental | |
| Contest efficiency clause | Part 3 PS | TTFA, model size, same hardware vs sarvam-m+voice | Streaming only counts if quality is not clearly worse. |

---

## 11. Linguistics of Indian English, Hindi, Tamil segmentals

Needed to operationalize “right language” and Indian English.

| Paper | Link | What it is | Relevance |
|---|---|---|---|
| CIEFL 1972 General Indian English | monograph | Standardized GIE: reduced vowels, retroflex t/d, missing some fricatives | Target phones for English spans. |
| Wells 1982 Accents of English | book | IndE chapter | |
| Bansal 1969/1976 | intelligibility of Indian English | | |
| Sirsa & Redford | PMC4028080 | L1 Hindi/Telugu → IE vowels, /s/, final lengthening; **not** nPVI | |
| *Curious Absence of Aspiration in Indian English* | https://www.lingref.com/cpp/wccfl/37/paper3529.pdf | English aspiration adapted; Tamil vs Hindi listeners | Don’t synthesize strong AmE aspiration. |
| Ladefoged & Bhaskararao — retroflexion | | Degree of retroflex varies by language | Hindi vs Tamil ʈ. |
| Tamil ழ /ɻ | phonology handbooks | Unique Tamil phone | PSP/Praxy: even commercial systems collapse ழ. |
| Maddieson UPSID; Krishnamurti Telugu; Ohala Hindi | inventories | | Shared CLS justification. |
| Myers-Scotton MLF; Poplack CS | sociolinguistics | Matrix language vs embedded | Tamil matrix + English nouns + Tamil case is **classic MLF**, not two TTS calls. |
| Gambäck & Das CMI | code-mixing index | | Quantify how mixed a reply is; hard set = high CMI. |

---

## 12. Tools we will actually run in the loop

Not papers, but they are how the papers are reproduced.

| Tool | Use |
|---|---|
| `microsoft/wavlm-base-plus-sv` | SIM / same-person smoke test (Part 2 encoder) |
| Whisper-large-v3 (+ IndicConformer) | Content; forced language vs free LID |
| MFA or WhisperX | Word/phone times for nPVI, pauses, GOP |
| Praat / parselmouth / VoiceSauce | F0 mean/range, formants, CPP, HNR |
| openSMILE eGeMAPS | Batch LLDs |
| IndicXlit + IndicLID | Roman frontend baselines |
| Unified parser / CLS | Phone targets |
| NeMo TN Hindi / Hi-En | Number verbalization baseline |
| UTMOS / DNSMOS | Artifact alarm only |
| NISQA | Same |
| ECAPA (SpeechBrain) | Second SIM |
| espeak-ng + custom IndE lexicon | English G2P starting point |

---

## 13. Gaps (things we will not find a paper for)

- **No** public listening protocol that is exactly “transcribe facts + three binary CS questions vs a cloned Part 2 speaker.” We will invent the automatic proxies and calibrate them on our 50+50 mid-term set.
- **No** large **human** Tamil–English CS TTS corpus. MUCS is Hindi–English tutorials. Tamil CS audio is scarce; UniCoM / VC-from-monolingual is the workaround.
- **No** Indian-English cloning leaderboard except A-DMA’s two-speaker table.
- **No** standard GOP model for Hindi/Tamil names. We will need a phone recognizer.
- **No** trustworthy MOS predictor on Indic CS. Human three-question protocol wins.
- Romanized Hindi **homographs** (`the`, `me`, `or`, `to`, `in`) are still mostly solved with dictionaries + context, not with a famous end-to-end paper.

---

## 14. Index by Part 3 workstream

**A. Learned frontend (LID → Xlit/TN → G2P)**  
Dakshina, Aksharantar, IndicXlit, IndicLID, LinCE, GLUECoS, Microsoft LID-tool, Zhang 2019 TN, Ro 2022, NeMo Hi-En TN, Sproat 2016, hinglishNorm, StreamTN, X2Streaming-TTS, ASCII-TTS SSW 2016, Unified Parser, CLS.

**B. End-to-end mixed TTS**  
IndicF5 / Phir Hera Fairy, F5-TTS, CosyVoice 1–3, Voicebox, hinglish-tts, Thomas 2018, Prakash 2019, Cao 2021, Zhao 2020.

**C. Same person / right language**  
Zhang 2019 CLVC, CrossSpeech++, RAD-MMM, SpeechSplit, CosyVoice XL prompting, Ramani language-influence, VQ-VAE CS analysis, VoiceMOS 2026 Track 3, Seed-TTS SIM, wavlm-base-plus-sv.

**D. Natural / fluent bilingual**  
Keane Tamil intonation, Maxwell IndE accents, Ramus/Grabe rhythm, Sirsa/Fuchs IndE rhythm, pause/rate 2026 paper, Voice Mapping CPPs, TTSDS2, Cooper good practices.

**E. Fix one word**  
Voicebox, VoiceCraft, EditSpeech, CampNet, A3T, FluentSpeech.

**F. Written → spoken Tamil**  
Schiffman SST, Keane diglossia, Asher & Annamalai, Tamilvox, Sarvam colloquial.

**G. Phoneme control**  
CLS, Unified Parser, PER paper, GOP, SSML phoneme practice.
