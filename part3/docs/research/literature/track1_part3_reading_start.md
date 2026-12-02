# Track 1 Part 3 — start here

Filtered from [`track1_part3_literature_raw.md`](track1_part3_literature_raw.md). This is a reading order, not a citation dump. About two weeks if you read one cluster a day and skip proofs. Terms: [`glossary.md`](glossary.md).

**What we are building toward:** a learned **spoken NER** system. Detect names, amounts, dates, times, IDs, and language-tagged homographs in messy agent text, then realize each span as the right words/phones in the Part 2 voice. Cloning continuity is the other 2 points. Official score is native listeners on those spans. Papers below exist to tell us **what to put in the model** and **what to measure while we train**.

---

## The one-page theory

Part 3 is NER that does not stop at a tag. `Aishwarya` as PERSON is useless if the audio is *Ash-waria*. `₹2.5 cr` as MONEY is useless if the audio is “two point five C R.” Listeners score **entity F1 on what they heard**.

Pipeline: **detect span → type it (MONEY / DATE / TIME / ID / PERSON / LANG-homograph) → fill a slot (INR, 2.5, crore) → verbalize or phonate → clone it.** Neural TN is already this: a tagger plus a decoder. Classic NER datasets (Naamapadam, HiNER, CMEE-IL) train the detector. Kestrel semiotic classes are the tagset for numbers and IDs. Mixlingual G2P is the PERSON head.

Keep from the **enrolled speaker:** timbre/formants, F0 mean and range, breathiness/creak *tendency*, relative tempo and energy.

Keep from **native target language (and Indian English for English spans):** phones (retroflex, aspiration, ழ, vowels), stress, rhythm (%V / nPVI-class timing), intonation *shapes*, most phrasing.

That split is not our invention. Zhang 2019 (adversarial speaker vs language), SpeechSplit (timbre / pitch / rhythm / content), RAD-MMM (speaker-normalized F0), CosyVoice (drop source-language prompt text in cross-lingual mode), and CrossSpeech++ (two generators) are the same idea with different knobs.

Official “same person” fails when timbre or F0 register jumps at a switch. Official “right language” fails when English phones or English contours leak into Hindi/Tamil, or when `the` is read as English. Official “natural” fails when you concatenate two monolingual synthesizers (pause, stress, robot CPP).

---

## Week 1 — the problem, the split, the Indian CS papers

Read in this order. Do not skip 1–4.

### 1. The task, not a paper
Re-read `Track1Part3.md`. The 3-point block is entity extraction: every reply has at least one amount/date/time/ID/name; listeners score those spans only. The 2-point block is whether those spans sit in fluent bilingual speech.

Mark gold BIO-like spans on a few replies (`MONEY`, `TIME`, `ID`, `PERSON`, `HI-HOMGRAPH`, `TA-CASE`) before reading anything else.

### 1b. Kestrel (Ebden & Sproat) — TN as classify-then-verbalize
https://doi.org/10.1017/s1351324914000175  
Schema: https://github.com/google/sparrowhawk/blob/master/src/proto/semiotic_classes.proto  

This is NER for TTS. Tokens become DATE/MONEY/… protobufs, then spoken words. `code_switch` on Money/Date is Hindi vs English verbalization. Then Zhang/Sproat 2019 (week 2) is the *learned* version of the same tagger.

### 1c. Entity datasets for our language pairs
- HiNER (Hindi Time/Number tags): https://aclanthology.org/2022.lrec-1.475/
- Naamapadam (Hindi + Tamil PERSON): https://aclanthology.org/2023.acl-long.582/
- CMEE-IL (Hinglish **and** Tanglish entities): https://www.au-kbc.org/nlp/CMEE-FIRE2016/
- Bansal et al. 2020 mixlingual G2P for **regional entities** in roman CS: https://www.isca-archive.org/interspeech_2020/bansal20_interspeech.pdf

Internal metric: NEER on listener transcripts / ASR of the span, not utterance WER.

### 2. Zhang, Weiss, Zen et al. 2019 — *Learning to Speak Fluently in a Foreign Language*
https://arxiv.org/abs/1907.04448

Phonemic multilingual Tacotron + **speaker-adversarial** loss because in the data, speaker and language are the same variable. This is the original “same person / right language” paper. Steal the diagnosis even if we do not steal Tacotron.

### 3. Thomas et al. 2018 — *Code-switching in Indic Speech Synthesisers*
https://www.isca-archive.org/interspeech_2018/thomas18_interspeech.pdf

Hindi+English **and** Tamil+English. Closest problem statement to ours, older stack (HTS). Tells you pooling monolingual data can work if the phone inventory is shared.

### 4. Ramani et al. — Tamil / Indian English bilingual TTS
https://digital-library.theiet.org/doi/full/10.1049/iet-spr.2016.0163

They score **language-switching** and **language-influence** separately. Those are our “right language” no’s. Best system still had ~23% influence. That is the number to beat, not MOS 4.2.

### 5. Prakash et al. 2019 — multilingual E2E Indic TTS
https://www.isca-archive.org/ssw_2019/prakash19_ssw.pdf

Common Label Set + multi-language character map + Hindi+English from monolingual pools. This is also the start of the **phoneme-control extra**.

### 6. SpeechSplit (Qian et al. 2020) — 30 minutes, not the whole PDF
http://proceedings.mlr.press/v119/qian20a/qian20a.pdf

Four streams: content, rhythm, pitch, timbre. Map them onto our table. Rhythm and contour shapes go to language; timbre and F0 *register* stay with speaker.

### 7. Keane — Tamil intonation (chapter, 2014)
https://doi.org/10.1093/acprof:oso/9780199567300.003.0005

If you only read one linguistics paper, this is it. Tamil is **not** English ToBI. Word-level rises, phrase-final fall, diglossia. Copying the English prompt’s melody into Tamil is a CosyVoice-style bug and a “right language / natural” fail.

---

## Week 2 — how we will measure, then the frontend

### 8. Cooper et al. 2025 — good practices for TTS eval
https://arxiv.org/html/2503.03250

Then skim TTSDS2 §1–2: https://arxiv.org/abs/2506.19441  
and *Limits of reference-free metrics* abstract: https://arxiv.org/html/2609.13150

Takeaway: MOS predictors (UTMOS, DNSMOS) are **alarms for broken audio**, not training rewards, and not the contest. Use:

| We want | Internal proxy | Encoder / tool |
|---|---|---|
| Same person | SIM + human ABX on switches | `wavlm-base-plus-sv` (Part 2) |
| Right language | token/phone LID vs intended; IndE vs AmE | CS ASR / GOP / forced vs free Whisper |
| Facts | multi-ref WER on verbalizations | Whisper + PolyWER idea |
| Names | GOP or ABX vs name clip | phone ASR |
| Natural / not robotic | pause ratio at LID changes; CPPs | MFA/WhisperX + Praat |
| Rhythm language-like | %V, VarcoV, nPVI vs native refs | MFA vowels |

Skip PESQ.

### 9. Seed-TTS eval README (engineering, 20 min)
https://github.com/BytedanceSpeech/seed-tts-eval

Copy the harness, swap the SIM encoder to Part 2’s WavLM, add a **switch-span** SIM (embedding of Hindi region vs English region of the *same* utterance). That last number is the one the official “same person” question is about.

### 10. Zhang, Sproat et al. 2019 — neural TN
https://direct.mit.edu/coli/article/45/2/293/1637/Neural-Models-of-Text-Normalization-for-Speech

Plus Sproat & Jaitly 2016 for why nets invent “three kilometers”: https://arxiv.org/pdf/1611.00068

This is the **facts** paper. Learned tagger+decoder, FST covering grammar so ₹2.5 cr cannot become a ZIP code. Contest allows rules **beside** a trained component if you show the trained piece adds something.

### 11. Dakshina + Aksharantar (read abstracts + test-set design)
- Dakshina: https://aclanthology.org/2020.lrec-1.294/
- Aksharantar: https://aclanthology.org/2023.findings-emnlp.4/

PS starting data. Aksharantar’s **foreign-word** slice is our names. IndicXlit is the tool; it will still eat `the`. LID before Xlit.

### 12. Word-level Hinglish LID (one of these is enough)
Das & Gambäck 2014: https://aclanthology.org/Y14-1041.pdf  
or Microsoft’s LID-tool README: https://github.com/microsoft/LID-tool

This is the *woh log kal yahan the* paper. Context + homograph dictionary. LinCE/GLUECoS if we train a modern tagger: https://aclanthology.org/2020.acl-main.329/

### 13. Bhasha-Abhijnaanam / IndicLID
https://ar5iv.labs.arxiv.org/html/2305.15814

Romanized **sentence** LID for 22 languages. Necessary but not sufficient; we need **token** LID for Tamil suffixes on English stems (`meeting-ல`).

---

## Week 3 — systems we might fine-tune, CS continuity, extras

### 14. *Phir Hera Fairy* / IndicF5
https://arxiv.org/html/2505.20693v1  
Weights: https://huggingface.co/ai4bharat/IndicF5

English F5 fine-tuned on 1417 h of Indic (Rasa, IndicTTS, LIMMITS, IndicVoices-R). Default backbone for an **end-to-end** Part 3 attempt, or the voice that a learned frontend feeds.

### 15. CosyVoice (2024) §2.3 only
https://arxiv.org/html/2407.05407

When prompt language ≠ target language, **drop prompt text and prompt tokens** so source-language melody does not leak; keep speaker embedding + mel. That is the implementation of “intonation from the language, timbre from the speaker.”

### 16. Cao et al. 2021 — low-quality code-switched pretraining
https://arxiv.org/abs/2110.07210

You do not need bilingual studio speakers. Found CS audio (MUCS Hindi–English tutorials: https://www.openslr.org/104/) plus separate language encoders buys switch continuity.

### 17. CrossSpeech++ abstract + figure 1
https://arxiv.org/html/2412.20048

Cleanest modern picture of two generators. Read if we touch the voice model internals.

### 18. Pick **one** extra, then one paper

**Streaming frontend (novelty the PS names):**  
X2Streaming-TTS https://arxiv.org/abs/2608.18661 — do not emit `3` until you know it is not `3.14` or `3:30`. StreamTN if we train a small TN net: https://arxiv.org/html/2609.24267

**Fix one word:**  
VoiceCraft https://arxiv.org/html/2403.16973v3 or Voicebox infill §3.6 https://arxiv.org/html/2306.15687  
Eval = GOP on the word + blind splice ABX.

**Phoneme control:**  
Ramani 2013 CLS https://www.isca-archive.org/ssw_2013/ramani13_ssw.pdf + Unified Parser https://github.com/vikram-kv/Unified_Parser

**Written → spoken Tamil:**  
Schiffman on Standard Spoken Tamil https://ccat.sas.upenn.edu/~haroldfs/public/stantam/STANTAM.HTM after Keane’s diglossia pages.

---

## Indian English (do not skip; it is in the official “right language” no)

Read Sirsa & Redford (PMC): https://pmc.ncbi.nlm.nih.gov/articles/PMC4028080/  
Skim Maxwell 2018 pitch accents: https://www.isca-archive.org/speechprosody_2018/maxwell18_speechprosody.pdf  
and the WCCFL aspiration note: https://www.lingref.com/cpp/wccfl/37/paper3529.pdf

English spans must be **General Indian English**: retroflex t/d, little aspiration, IndE rhythm (more syllable-timed), IndE pitch-accent habits. US-English Whisper-friendly synthesis can still fail the listener question.

---

## Rhythm cheatsheet (if you implement the table)

1. Grabe & Low nPVI definition: http://wwwhomes.uni-bielefeld.de/gibbon/AK-Phon/Rhythmus/Grabe/Grabe_Low-reformatted.pdf  
2. Yazawa 2022: nPVI is brittle; also log %V and VarcoV: https://www.isca-archive.org/speechprosody_2022/yazawa22_speechprosody.pdf  
3. Pause/rate dashboard: https://arxiv.org/html/2606.31055  

Compare **language spans** to native bilingual recordings, not to the enrolled speaker’s other language.

Voice quality / robotic: Voice Mapping TTS (CPPs 7–8 dB vs >10 dB robotic) https://arxiv.org/pdf/2605.00861

---

## What not to read first

- PESQ, STOI, MCD papers.
- Generic MOSNet/UTMOS training details.
- XTTS/YourTTS as Hindi–Tamil systems (no or weak Indic).
- ITN-only blogs (we need **TN**, spoken form out).
- Full DravidianLangTech PDFs until the Tamil suffix mixer is being coded.
- Every codec-LM (VALL-E X, MaskGCT, FireRed, Seed-TTS) unless we are choosing a Part 2 backbone — that decision is Part 2’s.

---

## Suggested internal eval (build this while reading)

On a 20-utterance Hinglish + 20-utterance Tanglish dev set, every training run logs:

1. Multi-ref fact accuracy (accepted verbalizations).
2. Name ABX vs the name clip.
3. Word-level LID of ASR tokens vs intended LID (`the` errors listed by name).
4. SIM(enroll, full utt) **and** SIM(hi-span, en-span).
5. Pause ≥ 200 ms overlapping a language switch.
6. %V / VarcoV on each language span vs native refs.
7. CPPs (robotic alarm).
8. UTMOS only as “did the vocoder die?”

If 4 is high but 5–6 fail, we kept the speaker and still lose **natural**. If 3 fails, we lose **right language** even with pretty MOS.

---

## After this list

Use the raw catalog when you need a specific citation (GOP, PolyWER, EditSpeech, NeMo Hindi TN, UniCoM, VoiceMOS 2026 accent vs speaker, etc.). Do not try to read the raw file linearly.
