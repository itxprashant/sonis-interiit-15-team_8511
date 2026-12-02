# Glossary

Plain-language meanings of terms in the other files in this folder. Start with **common terms** (speech and writing), then the **ten TN terms**, then look up anything else alphabetically.

These notes are about **text normalisation (TN)** for a voice that must read messy Hindi–English and Tamil–English agent text: amounts, dates, IDs, names, and words that look English but are not.

---

## Common terms (speech and writing)

**NLP (natural language processing).** Computers dealing with human language: text, speech, or both. Everything in this folder is NLP.

**Grapheme.** A unit of *writing*: a letter, digit, or character. `A`, `श`, `ழ`, `2`, `₹` are graphemes. The TTS does not “see sounds”; it sees graphemes until a later stage turns them into phones.

**Phone.** A concrete *sound* in the air (or in a recording). What a microphone captures, sliced into speech sounds. Two people saying `ट` produce different phones that listeners still hear as the same unit.

**Phoneme.** A sound *as a language treats it* — the contrast that can change a word. Hindi `पल` / `फल` differ by one phoneme (unaspirated `p` vs aspirated `ph`). English speakers may not hear that contrast; Hindi speakers must. G2P outputs phonemes (or phones) from graphemes.

**Allophone.** Two phones that count as the same phoneme in a language. English `p` in `pin` (puff of air) vs `spin` (no puff) are allophones of `/p/`. You do not need this word often; papers mention it when a TTS puts the wrong variant on a language.

**IPA (International Phonetic Alphabet).** A shared alphabet for writing sounds, not spelling. `/ʈ/` is retroflex `ट`; `/t/` is English `t`. Pronunciation dictionaries and G2P tables are often in IPA (or a similar phone set).

**Script / orthography.** Script is the writing system (Latin, Devanagari, Tamil). Orthography is the spelling rules inside that script. Hindi and Bhojpuri share Devanagari; Tamil has its own script. The same *word* can be written in more than one script (`namaste` vs `नमस्ते`).

**Abugida.** A script where a consonant letter carries an inherent vowel, and marks change or kill that vowel. Devanagari and Tamil are abugidas, not alphabets. `क` is *ka* until you add a matra or a virama.

**Syllable.** A beat of speech, usually one vowel plus nearby consonants: `na-mas-te`. Rhythm metrics count syllables or vowels.

**Vowel / consonant.** Vowels are open sounds (`a`, `i`, `आ`); consonants are the closures around them (`k`, `t`, `ट`). **Diphthong:** two vowels in one syllable (`ai` in `aisa`). **Schwa:** the short default vowel (Hindi inherent `अ`). Hindi often *drops* schwa in speech (`नमस्ते` ≈ *namaste*, not *namasate*); a naive G2P that sounds every अ will sound robotic.

**Aspiration.** A puff of air after a consonant. Hindi `पल` vs `फल`. English has a weaker version on `pin`. Indian English and Hindi/Tamil must not swap these.

**Retroflex / dental.** Tongue-tip place. Retroflex `ट ड` (tongue curled back); dental `त द` (tongue on teeth). English `t` is neither, roughly alveolar (ridge behind the teeth). Reading Hindi `ट` as English `t` is a “wrong language” failure.

**Stress.** Which syllable is louder or longer. English is stress-timed (`REcord` noun vs `reCORD` verb). Hindi and Tamil are closer to syllable-timed. Dumping English stress onto a Hindi span sounds foreign.

**Pitch / F0.** How high or low the voice is. F0 is the measured number (fundamental frequency, Hz). Mean pitch tends to stay with the *speaker*; the melody shape tends to stay with the *language*.

**Intonation / prosody.** Melody, stress, timing, pauses — everything that is not “which phoneme.” Official “natural” and “right language” questions are mostly prosody plus phones.

**Formant.** Resonant frequencies of the mouth. They shape vowels and, with other cues, **timbre** (voice colour: who it sounds like). Timbre should stay with the enrolled speaker when language changes.

**Waveform.** The raw audio: pressure vs time. A **spectrogram** is the same signal shown as frequency vs time. TTS *outputs* a waveform; ASR *reads* one.

**Utterance.** One spoken stretch — a sentence or a whole agent reply.

**G2P (grapheme-to-phoneme).** A function letters → sounds. How `Aishwarya` becomes phones. **P2G** is the reverse (rare here). A **mixlingual G2P** picks Hindi, Tamil, or English sound rules for each name.

**Transliteration.** Change *script*, keep the sound: `Aishwarya` ↔ `ऐश्वर्या`. **Translation** changes the *word*: Apple the fruit → `सेब`. **Transcription** writes down *what was heard* (any script). **Romanization** is transliteration into Latin letters (`namaste`).

**Homograph / homophone.** Homograph: same spelling, different sound or meaning (`read`, `the`/`थे`). Homophone: same sound, different spelling (`right`/`write`). We care about homographs because the TTS must pick a pronunciation.

**Morpheme.** Smallest meaningful piece of a word: `un-kind-ness`, or Tamil `-ல` on `meeting-ல`. **Morphology** is how those pieces combine (plural, gender, case). Hindi/Tamil number words inflect; English barely does.

**Syntax / POS.** Syntax is word order and sentence structure. **POS (part of speech)** is the label noun, verb, adjective, … Helps decide `record` the noun vs the verb.

**Lexicon.** A word list, often with pronunciations or number-names. Not the same as a grammar of dates and money, but number-name tables are a lexicon.

**Corpus.** A collected set of text or audio used to train or test. Plural: corpora.

**ASR (automatic speech recognition).** Speech → text. Inverse of **TTS** (text → speech). We use ASR in scoring to hear what the voice said.

---

## Ten TN terms first

**TTS (text-to-speech).** A program that turns writing into audio. Also called a voice model or synthesiser.

**TN (text normalisation).** Rewriting text so a TTS system can *say* it. `$2.5 cr` becomes something like “two point five crore,” not “dollar two point five C R.” This is **not** fixing typos (`whats ur name` → `what is your name`). That other job is spelling cleanup; we may do it first, but it is not TN.

**Spoken form vs written form.** Written: `₹2.5 cr`, `4:30`, `PNR 1995`. Spoken: the words a person would actually say on a phone call.

**Span.** A stretch of text we care about as one unit, e.g. `₹2.5 cr` or the name `Aishwarya`. Most scoring is per span, not per whole sentence.

**Semiotic class.** The *kind* of span, which decides *how* to say it. The same characters `1995` are a year in “born in 1995,” a cardinal in “page 1995,” and digits in a PNR. Class is that choice.

**Verbalise.** Turn a classified span into spoken words. After you know `₹2.5 cr` is MONEY in Hindi, verbalise → `दो दशमलव पांच करोड़`.

**Token.** A small piece of text after splitting: often a word, sometimes a digit or a punctuation mark. `₹2.5` may become several tokens.

**Frontend.** Everything that happens *before* the TTS sees the text: find spans, label them, verbalise, pick a script. Architectures A–E in [`architectures.md`](architectures.md) are frontends.

**Gold.** The answers we treat as correct when scoring (accepted spoken readings, name recordings). **Hypothesis (hyp)** is what the system produced.

**Unrecoverable error.** A fluent-sounding wrong fact: `3 cm` read as “three kilometers,” or `crore` turned into `million`. Listeners cannot guess the original amount. A grammar slip like “forty-five kilometer” (missing *s*) is usually **recoverable**.

---

## A–Z

**Abugida.** See Common terms. Devanagari and Tamil: a consonant letter carries an inherent vowel.

**Accepted reading.** One legal way to say a span. Appendix B of the problem statement lists the policy. `₹2.5 cr` may be “two point five crore” *or* “dhai crore”; both are accepted. “Twenty-five million” is not.

**ABX.** A listening test: play A, play B, ask which one matches a reference (or whether they are the same). Used for names (“did it sound like this clip?”) and for “same person” at a language switch.

**Allophone.** See Common terms. Two sounds that a language treats as the same phoneme.

**Appendix B / C.** Frozen contest rules. B = which spoken forms count as correct. C = the prompt the official baseline LLM must use.

**Architecture A–F.** Six designs in [`architectures.md`](architectures.md). **A** tagger + per-language grammar (default). **B** grammar lists every legal reading, a language model picks. **C** Proteno-style tiny maps learned from data. **D** neural verbaliser trapped inside a grammar. **E** a prompted LLM (safe only as a picker, not a free rewriter). **F** no frontend, hope the TTS invents TN — do not.

**ASR (automatic speech recognition).** See Common terms. Inverse of TTS. We use it in scoring: transcribe the TTS audio and see if the words match an accepted reading.

**Aspiration.** See Common terms. Puff of air after a consonant: Hindi `पल` vs `फल`.

**Attention.** Inside a neural model, a way to look at different parts of the input while producing each output word. Seq2seq TN uses it; it still does not guarantee every digit is used.

**Baseline.** The system we must beat or at least report against. For Part 3: the Part 2 voice plus a prompted 24B LLM (`sarvam-m`) that rewrites the reply. Hand-written rules can be an *extra* comparison, not the official baseline.

**BERT.** A neural model that reads a whole sentence both left-to-right and right-to-left, then labels each token. Good for “what class is this span?” Not, by itself, for inventing spoken words. **MuRIL** and **IndicBERT** are BERT-like models trained on Indian languages.

**BIES / BIO.** Schemes for marking span boundaries on tokens. B = beginning, I = inside, E = end, S = single-token span, O = not a span. `₹ 2.5 cr` might be `B-MONEY I-MONEY E-MONEY`.

**BPE (byte-pair encoding).** A way models split text into subword pieces by frequency. Dangerous on numbers: it may cut `1947` in a way that has nothing to do with digits. Grammars should see raw characters for amounts and IDs.

**Byte / character-level.** Treating the input as letters and digits, not as words. Needed so `123` is three digits, not one mystery word.

**CMOS.** Comparative MOS: listener rates *your* clip vs *another* clip from −3 to +3. Part 2 uses this. Part 3 does **not**; Part 3 uses transcription plus three yes/no questions.

**Code-switch / code-mix (CS).** Two languages in one sentence. Hinglish, Tanglish. **Intra-word:** `meeting-ல` (English stem, Tamil ending).

**Code_switch (Kestrel field).** A flag on a span: say this amount in Hindi or in English. Not the same as detecting that the sentence is mixed; it is which **grammar** speaks *this* span.

**Codec / audio tokens.** Compressing a waveform into a sequence of discrete symbols a language model can generate. SLP3 Chapter 17; only relevant if you train TTS, not TN.

**Copy / PLAIN / self.** “Leave this token as it is.” Most words in a sentence. High copy accuracy is cheap and uninteresting.

**Corpus.** See Common terms. A collected set of text or audio used to train or test.

**Covering grammar.** A small grammar that lists *every spoken form that still means the same thing*, and forbids the rest. `3 cm` may be “three centimeters” or “three centimetres”; it may not be “three kilometers.” Architecture B and D intersect the model with this list.

**CRF (conditional random field).** A layer on top of BERT that makes neighbouring tags consistent (you cannot have `I-MONEY` with no `B-MONEY` before it).

**Decoder.** The half of a seq2seq model that *writes* the output, one piece at a time. In TN it is the dangerous half: it can invent digits.

**Devanagari.** The script of Hindi and Bhojpuri (and others): `हिन्दी`, `एप्पल`.

**Digit error.** At least one digit (or the scale: crore vs million) differs from every accepted reading. Treat as unrecoverable for amounts and IDs.

**Digit-preserving.** The spoken form still encodes the same number and unit. “Five dollar” vs “five dollars” preserves; “four dollars” does not.

**Diphthong.** See Common terms. Two vowels in one syllable (`ai` in `aisa`).

**Disambiguation.** Choosing among legal readings using context: `1/4` as a date vs a fraction. This is what a language model is for. Writing the words is the grammar’s job.

**Encoder.** The half of the model that *reads* the sentence and produces a vector per token. Shared across class, language, and keep-source heads.

**Enrollment / enrolled speaker.** The short clip of a real person used to clone the voice (Part 2). “Same person” means the TTS still sounds like that clip after a language change.

**Entity.** A real-world thing in text: a person, amount, date, ID. **NER** finds them. We also have to *pronounce* them.

**F0 (pitch).** See Common terms. Mean F0 tends to stay with the speaker; the *shape* of the melody tends to stay with the language.

**F1 (score).** A balance of **precision** (of the things we marked, how many were right) and **recall** (of the things that exist, how many we found). **Span F1** requires the start, end, and type of the span to match. Token accuracy is the wrong number when most tokens are ordinary words.

**Facts score.** Contest 3 points: did the listener hear the right amount/date/time/ID/name.

**Felicity / format error.** Grammatical and true, but not the phrasing we froze as gold: “January fourth” vs “the fourth of January.” Score as correct. Exact-match papers often punish this.

**Few-shot.** Giving a large language model a handful of examples in the prompt instead of training weights. Two examples *per class* is what the TN papers found useful.

**Fine-tune.** Take a pretrained model (BERT, a TTS) and train it a bit more on our data. The contest’s “learned contribution” means some weights we fine-tune or train.

**Forced alignment.** Given known words (or phones) and audio, find when each one happens. Used to cut out the name span or to compute GOP.

**Formant.** See Common terms. Resonant frequencies of the mouth; they shape vowels and, with other cues, timbre.

**Frontend.** See ten terms. Opposite of **end-to-end** (architecture F), where the TTS eats raw text.

**FST / WFST.** Finite-state (weighted) transducer: a rule machine that rewrites strings. Production TN (Kestrel, NeMo) is mostly this. Fast, inspectable, will not invent a digit if you wrote the rules correctly. Weak at context unless paired with a model (architecture B).

**G2P (grapheme-to-phoneme).** See Common terms. A **mixlingual G2P** picks the right language’s sound rules for a name in mixed text. Not a semiotic class; names are not MONEY.

**Gazetteer.** A closed list: brand names, Indian names, hot words. Lookup is allowed *beside* a trained tagger.

**Gold.** See ten terms.

**GOP (goodness of pronunciation).** Automatic name check: how well the audio matches the intended sounds versus “any sound.” Proxy for the listener’s yes/no against the name clip.

**Grammar (in these notes).** A verbaliser for one language and class: Hindi MONEY, English YEAR, Tamil CARDINAL. Loading a grammar is a dictionary lookup, `GRAMMAR[lang][class]`, not swapping the whole model.

**Grapheme.** See Common terms. A unit of writing; opposite of **phone**.

**Hallucination.** The model emits fluent text that was not in the input: extra digits, a unit it likes better, a translated brand. Typical of unconstrained seq2seq and open LLM rewrite.

**Hard tokens / HARD set.** Tokens that are not copy-or-silence; or a test set with many examples of each rare class. Default Wikipedia tests are easy because most sentences barely need TN.

**Head.** A small classifier sitting on the encoder: one head for class, one for language, one for keep-source. Cheap. The encoder is the expensive shared part.

**Hinglish / Tanglish.** Hindi+English / Tamil+English mixed language, often typed in Latin letters (`woh log kal yahan the`) or mixed script (`meeting-ல`).

**Homograph.** See Common terms. Same spelling, different sound or meaning: English `read` (present/past), `Polish`/`polish`; Hindi `the` which is actually थे (“were”). Needs context, not a dictionary of the isolated word.

**Homophone.** See Common terms. Same sound, different spelling (`right` / `write`).

**Hot-fix.** Changing a grammar or a gazetteer entry without retraining. A reason to keep verbalisation in rules.

**Hypothesis (hyp).** System output, as opposed to gold.

**In-context learning (ICL).** Same as few-shot: examples inside the prompt.

**Indic.** South Asian languages in this project: Hindi, Tamil, Bhojpuri, plus Indian English.

**Intersection (on-the-fly).** At each step of decoding, throw away any word the covering grammar would not allow. The model may still choose among legal words.

**Intonation / prosody.** See Common terms. “Natural” and “right language” fail when English melody is pasted onto Tamil, or a pause appears at every language switch.

**IPA (International Phonetic Alphabet).** See Common terms. Shared alphabet for writing sounds, not spelling.

**ITN (inverse text normalisation).** Spoken words → written symbols. ASR post-processing: “two point five crore” → `₹2.5 cr`. Opposite direction from TN. Thutmose is ITN; we still steal its *closed tag* idea.

**Keep-source.** Do not translate this span; say it in the original language. `Apple` the brand stays Apple/एप्पल, never `सेब` (the Hindi word for the fruit).

**Kestrel.** Google’s production TN system: classify into a structured record, then verbalise with FSTs. Sparrowhawk is the open-source relative. The Google TN dataset’s “gold” spoken forms were mostly made by Kestrel, so they are one style, not every legal style.

**Lattice.** All remaining candidate spoken strings after the grammar runs. Architecture B scores this list; it never leaves it.

**Latin script.** The English alphabet. Romanized Hindi is Hindi typed in Latin (`namaste`).

**Levenshtein / edit distance.** How many insertions, deletions, substitutions turn one string into another. WER is this, counted in words.

**Lexicon.** See Common terms. Here, usually number-names (Hindi 1–100, Bhojpuri 1–100). Bhojpuri can share Hindi’s *tagger* but needs its own lexicon.

**LID (language identification).** Detect which language a sentence or **token** is in. Sentence LID is not enough: `the` in a Hindi sentence, or `meeting-ல`, need **token-level** LID.

**LLM (large language model).** GPT-class text models. Strong at choosing among candidates and at keep-source vs translate if prompted carefully. Weak as an unconstrained verbaliser of IDs and money.

**LM (language model).** A model that scores how likely a sentence is. Architecture B uses one to pick “January fourth” over “one quarter” in “the train leaves on 1/4.”

**Loanword.** A word kept from another language (`phone`, `meeting`, `Apple`).

**Matrix language.** The main language of the sentence. In a Hindi sentence with an English brand, Hindi is the matrix. **Embedded** language is the guest.

**Matrix-script policy.** Write the whole TTS input in the matrix script, with loans spelled as they sound (`एप्पल`). Alternative: **mixed-script** (Hindi Devanagari, English Latin, Tamil Tamil). A/B this; multilingual TTS often prefers each language in its own script.

**Metric vs official score.** A metric is a number we compute in development. The official Part 3 score is listeners. Metrics should *predict* listeners, not replace them.

**Micro-F1 vs per-class.** Micro averages over all spans; a rare class (IDs) can look fine while failing. Always also report per class.

**Morpheme.** See Common terms. Smallest meaningful piece of a word. Tamil `-ல` on `meeting-ல` is a morpheme.

**Morphosyntactic features.** Grammar extras on a number: gender, case, singular/plural. Hindi/Tamil/Russian need them; English barely does. Wrong gender is usually recoverable; wrong digits are not.

**MOS.** Mean opinion score, 1–5 “how natural.” Part 3 does not use it. **UTMOS** and similar automatic MOS predictors are only alarms for broken audio, not ranking scores.

**Multi-reference (multi-ref).** Several gold spoken forms for one span. A hypothesis is correct if it matches **any** of them (after ignoring case, punctuation, script). This is how the contest and PolyWER work.

**Named entity (NE).** A name-like span: person, place, organisation, sometimes numbers. **NER** is the task of finding and typing them.

**NeMo.** NVIDIA toolkit. Has English and Hindi TN grammars (lakh/crore, dates, money). `hi_en` in their repo is mostly **ITN**, not TN.

**Neural / net.** Any model whose weights are learned from data (BERT, seq2seq, TTS). Opposite of a hand-written grammar, though we combine them.

**NLP (natural language processing).** See Common terms. Computers dealing with human language.

**Non-standard word (NSW).** An old name for a token that is not an ordinary dictionary word: numbers, abbreviations, URLs. Semiotic class is the modern typing of NSWs.

**nPVI, %V, VarcoV.** Rhythm numbers computed from vowel and consonant durations. Used to check that a Hindi span does not have English stress-timing.

**Ordinal vs cardinal.** Cardinal = how many (`three`). Ordinal = which one (`third`). `May 7` needs an ordinal.

**Part 2 / Part 3.** Contest parts. Part 2 = clone a speaker across languages. Part 3 = that same voice must *read* messy agent text correctly (this folder’s topic).

**Phone / phoneme.** See Common terms. Retroflex `ट` vs dental `त`, aspiration `पल`/`फल` are phoneme contrasts we must keep.

**Phonetic transliteration.** See Common terms (*transliteration*). Writing an English word in another script *as it sounds*: Apple → `एप्पल`, not translation to `सेब`.

**PLAIN.** Semiotic class: ordinary word, copy it.

**Pointer-generator.** A decoder that can *copy* characters from the input instead of generating them. Helps IDs if you force it to point at digits.

**POS (part of speech).** See Common terms. Helps homographs: `record` the noun vs the verb.

**Precision / recall.** Precision: of what we labelled MONEY, how much really was. Recall: of all real MONEY spans, how many we found. F1 combines them.

**Pretrain.** Train a model on a huge generic corpus first (Wikipedia, web). Then fine-tune on our small TN labels.

**Preserve_order.** Keep the written order of date parts: “Jan 3, 2010” should be said month-then-day, not rearranged.

**Prompt.** The instructions and examples you give an LLM. In this project a prompt is a grammar you cannot unit-test as easily as an FST.

**Prosody.** See Common terms, and **intonation**.

**Protobuf / proto.** A typed record (Kestrel’s `Date`, `Money`, …). The interface between “understand” and “say.”

**Proxy metric.** An automatic number that should move when listeners would. Layer 3 (ASR of the span) is a proxy for facts points.

**Ranker / rescoring.** Assign scores to a *short list* of candidates and pick. Architecture B. Opposite of generating new text.

**Recoverable error.** See unrecoverable in the ten terms. Wrong plural or gender; meaning intact.

**Reference recording.** A human saying a name the accepted way. Listeners (and GOP) compare the TTS name span to this clip, not to spelling.

**Regex (regular expression).** A pattern for finding phones, dates, rupee amounts. The lowest-level grammar.

**Renderer (script renderer).** Last step: choose mixed script vs matrix-script spelling. Not a neural model.

**Rescoring.** See ranker.

**Romanization / romanised.** See Common terms. Native language typed in Latin letters. Transliteration converts that to Devanagari or Tamil script.

**Retroflex / dental.** See Common terms. Tongue-tip place: `ट` vs `त`. Reading Hindi `ट` as English `t` is a “wrong language” failure.

**RNN / LSTM.** Older sequential neural nets. Zhang 2019 used them; BERT/Transformers usually replace them for tagging.

**Schwa.** See Common terms. The short default vowel (Hindi inherent `अ`). Hindi often drops it in speech; sounding every अ is robotic.

**Script / orthography.** See Common terms. Script is the writing system; orthography is the spelling rules.

**Self-consistency.** Sample the LLM many times, majority vote. Helps if you only vote among grammar candidates.

**Semiotic class.** See ten terms. Common labels: PLAIN, PUNCT, DATE, TIME, CARDINAL, ORDINAL, DECIMAL, DIGIT, MONEY, MEASURE, FRACTION, TELEPHONE, ELECTRONIC, LETTERS, VERBATIM, PERSON. Plus our extras: KEEP_SOURCE, HOMGRAPH, language.

**Sentence accuracy.** Fraction of *whole sentences* whose spoken form matches gold. One bad amount zeros the sentence. Inflated if most sentences are PLAIN.

**Seq2seq (sequence-to-sequence).** Neural model that reads a sequence and writes another (translation-style). Unconstrained, it prefers fluent lies. Constrained by a covering grammar, it is architecture D.

**Shallow fusion.** ASR term borrowed by Bakhturina 2022: grammar proposes, LM scores. Architecture B.

**sil.** Silence / punctuation that is not spoken. Often a tag in Google TN data.

**SIM (speaker similarity).** Cosine of voice embeddings. **Switch-span SIM** compares the Hindi region of an utterance to the English region; that is the “same person” question.

**Slot.** A field inside a class: MONEY has currency, amount, scale. Filling slots is what the protobuf is for.

**Softmax.** Turns model scores into probabilities over the next word. Zhang: if the model is already trained, constrain *after* softmax or you scramble the ranking.

**Span.** See ten terms.

**Span F1.** NER-style score: the span’s boundaries *and* type must match gold.

**Spoken NER.** NER that does not stop at a tag: the label is a *spoken form* (or a name clip). That is Part 3.

**Streaming / lookahead.** Normalising text as it arrives, without the whole sentence. Do not emit `3` until you know it is not `3.14` or `3:30`. Optional novelty.

**Stress.** See Common terms. Which syllable is louder or longer. English is stress-timed; Hindi and Tamil are closer to syllable-timed.

**Subword.** A piece smaller than a word, larger than a character. See BPE.

**Surface form.** The characters as written, before verbalisation.

**Syllable.** See Common terms. A beat of speech, usually one vowel plus nearby consonants.

**Syntax.** See Common terms. Word order and sentence structure.

**Tag / tagger.** Assigning a label to each token or span. Architecture A’s first stage.

**Taxonomy.** The inventory of classes (Sproat 2001, van Esch 2017). A checklist of what a robust system must cover, not itself a model.

**Timbre.** See Common terms. Voice colour (who it sounds like). Should stay with the enrolled speaker when language changes.

**TN.** See ten terms.

**Token.** See ten terms.

**Token-level vs sentence-level.** A decision per word vs per whole sentence. LID and TN both need token-level.

**Transformer.** The neural architecture behind BERT and modern LLMs. Full-sentence Transformers as TN are the wrong bias (hard to attach an error to a span). BERT-*tagging* is the right use.

**Transliteration.** See Common terms. Mapping between scripts without translating meaning: `Aishwarya` ↔ `ऐश्वर्या`. **Translation** changes the word: Apple the fruit → `सेब`.

**TTS.** See ten terms.

**Unicode class.** Category of a character: letter, digit, punctuation. Proteno splits a token when this class changes (`C3PO` → `C`, `3`, `PO`).

**Unrecoverable error.** See ten terms.

**Utterance.** See Common terms. One spoken sentence or reply. **Utterance WER** scores the whole thing and hides a wrong rupee amount.

**Verbalise / verbaliser.** See ten terms. The grammar or model that writes spoken words given a class record.

**Vowel / consonant.** See Common terms. Open sounds vs closures. **Diphthong:** two vowels in one syllable.

**Waveform.** See Common terms. The raw audio.

**WER (word error rate).** `(substitutions + insertions + deletions) / reference length`. Useful only against the *closest* accepted reading, or on a span, not as a single-ref sentence score.

**WFST.** See FST.

**Whitelist.** Tokens always said a particular way (abbreviations, hot words). A grammar table.

**Zero-shot TTS.** Clone a voice from a few seconds of audio never seen in training. Part 2. The TN frontend still has to feed it the right words.

---

## Indian number and style words

**Crore / kodi.** 10⁷ (ten million). **Lakh / latcham.** 10⁵. Indian grouping: `1,00,000` is one lakh, not “one hundred thousand” unless `code_switch` says English. Changing crore to million is unrecoverable.

**Dhai / saade / irandarai.** Colloquial “two and a half” / “and a half.” Accepted for amounts and times (`saade chaar baje` = half past four).

**Indian English (IndE).** The English we must *sound* like on English spans: less aspiration, more syllable-timed rhythm than American English. An American-sounding “the” on an English word can still fail “right language.”

---

## Named systems and sets (very short)

| Name | What it is in these notes |
|---|---|
| **Aksharantar / Dakshina / IndicXlit** | Roman ↔ native script data and a transliteration model. Names live in the “foreign word” slice. |
| **Google TN dataset** | Huge English (also Russian, Polish) written/spoken pairs, mostly Kestrel-labelled. Only large public TN set. American style. |
| **HiNER / Naamapadam / CMEE-IL / LinCE / GLUECoS** | Labelled text for NER or token LID. Train the *detector*, not the verbaliser. |
| **hinglishNorm** | Roman Hinglish spelling cleanup, not rupee verbalisation. |
| **IndicF5 / CosyVoice / VALL-E** | TTS backbones. They assume words as input unless you fine-tune them as architecture F. |
| **MuRIL / IndicBERT** | Encoders for our tagger. |
| **NeMo / Kenpath / indic-numtowords** | Open grammars and number-name libraries for Hindi, Tamil, sometimes Bhojpuri. |
| **Proteno** | Granular tagger; also the only public **Tamil** TN corpus. |
| **Sparrowhawk** | Open Kestrel-style engine. `semiotic_classes.proto` is the span record schema. |
| **Svarah** | Indian English ASR benchmark. |
| **WikipediaHomographData** | English homograph pairs for `bass`, `read`, `polish`. |

---

## How the files use these words

| File | Uses this glossary for |
|---|---|
| [`book_sections.md`](book_sections.md) | What to read |
| [`text_normalization.md`](text_normalization.md) | Papers and data |
| [`architectures.md`](architectures.md) | Designs A–F |
| [`scoring.md`](scoring.md) | How we measure A–F |
| [`track1_part3_reading_start.md`](track1_part3_reading_start.md) | Wider Part 3 (voice + TN) |
