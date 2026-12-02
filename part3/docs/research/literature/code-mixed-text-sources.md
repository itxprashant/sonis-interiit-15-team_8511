# Code-mixed text sources (en, hi, ta, bho)

Carriers for a tagging set we will label ourselves. None of these is a semiotic-class corpus except where noted. The problem statement’s Part 3 eval is **agent replies** in Hindi–English and Tamil–English (banking, healthcare, travel, government), at most 40 words, with at least one amount, date, time, ID or name. Bhojpuri is in scope for the shared tagger even though Part 3 does not score it.

Harvest order at the end. Licences below are as published; re-check before a freeze. Sizes are from the paper, Hub card, or shared-task page, not from a local dump.

## What we need vs what exists

| Need | Reality |
|---|---|
| Hindi–English **agent** replies with ₹, PNR, UPI, PIN, times | Almost none that are real. Closest: CuCom (synthetic banking/insurance), SETU (synthetic e-commerce), MASSIVE `hi-IN` (voice-assistant slots), HiNER (gov webpages, not mixed) |
| Tamil–English agent replies, Tamil script + Latin English | Almost none. Closest: CivicDex (civic requests, small), MASSIVE `ta-IN` (assistant, mostly Tamil not mixed), IndicCMix `ta` (synthetic mixed), Tanglish social media (wrong register) |
| Bhojpuri mixed with English or Hindi | One recent 15k short-video set. Everything else is monolingual Devanagari or English↔Bhojpuri **parallel**, not intra-sentential mix |
| Token LID to bootstrap `lang` | Strong for hi–en (LinCE, GLUECoS, SentiMix, COMI-LINGUA, L3Cube-HingLID). Usable for ta–en (blue-machines, WILD@FIRE2025, CMEE-IL). Nothing for bho |
| Amounts, dates, IDs inside mixed text | Sparse. Mine with regex from the carriers; do not expect gold NSW tags |

**Do not wait for a labelled TN set.** Proteno Tamil, NeMo Hindi, and Google TN English are already in the scorer. This file is for **untagged or other-task** text that looks like something a voice agent would say or that we can wrap in an agent template.

---

## 0. Recommended harvest (do these first)

| Priority | Source | Why |
|---|---|---|
| 1 | `vakyansh/cucom` banking/insurance | Multi-turn agent/user, Hindi + Hinglish + transliterated Hindi + English. Refunds, cards, claims. Synthetic but the right genre |
| 2 | `AmazonScience/massive` configs `hi-IN`, `en-US`, `ta-IN` | 19,521 parallel assistant utterances, slot-tagged (dates, times, amounts). Localised from SLURP, so Indian-English slots are thinner than we want — still the best structured agent text |
| 3 | `ai4bharat/IndicCMix` `hi` and `ta` | ~105k English sentences × native-script mix + roman casual + clean translation. Synthetic, but we can inject ₹/PNR into the English side and keep the mix |
| 4 | `LingoIITGN/COMI-LINGUA` | 181k expert-annotated Hinglish. Token LID, POS, NER (including DATE). Mixed script. Best hi–en linguistic gold for `lang` |
| 5 | `cfilt/HiNER-original` | Hindi gov/info pages, NUMEX/TIMEX-like entities. Not mixed. Use as Hindi matrix, then code-mix English brands/IDs |
| 6 | `ai4bharat/naamapadam` `hi`, `ta` | Large projected NER. Names for PLAIN+lang. Tamil coverage that COMI-LINGUA does not have |
| 7 | OpenSLR 104 MUCS hi–en **transcripts only** | Real spoken code-switch from technical tutorials. Numbers and English terms inside Hindi. Wrong domain (CS lectures) but real mix |
| 8 | DravidianCodeMix Tamil–English | ~44k real YouTube comments. Wrong register (fan comments), right mix pattern including Tamil script + English |
| 9 | BHLTR / LoResMT 2019 en–bho parallel | 28,999 pairs. Not mixed. Bhojpuri side is the cleanest public bho text; English side can be the agent seed we mix into |
| 10 | `ARTPARK-IISc/Vaani` Bhojpuri transcripts | Spontaneous, ~27h transcribed in the PS pool. Hindi leakage is part of the task. Filter for digits/Latin |

After those, fill holes from the lists below. Skip commercial FutureBeeAI dumps (no public files). Skip tiny Hub toys (8-row call transcripts) except as prompt examples.

---

## 1. Agent, assistant, and customer-support text

The PS domains are banking, healthcare, travel, government. Ranked by how close the **text** is, not by how famous the paper is.

### 1.1 Worth taking

| Source | Lang | Size | Mix? | Domain | Licence / access | Notes |
|---|---|---|---|---|---|---|
| [CuCom](https://github.com/vakyansh/cucom) | hi, Hinglish, roman hi, en | 9,858 banking/insurance dialogues, ~137k turns; 6,000 ecommerce (en) | Yes (hi–en) | Banking, insurance, ecommerce | Check repo (open dump) | Synthetic LLM dialogues of a frustrated user vs an agent. 8–16 turns. This is the closest public **agent** text for Hindi. Ecommerce split is Indian English, not Tamil |
| [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) | `hi-IN`, `ta-IN`, `en-US` (52 langs) | 19,521 utt/lang, 60 intents, 55 slots, 18 domains | Mostly monolingual per config; English loanwords in hi/ta | Voice assistant (alarm, transport, calendar, weather, …) | CC BY 4.0 (Amazon) | Parallel across languages. Slots give dates/times/amounts for free. Not Indian IDs (no UPI/PNR). Tamil is Tamil, not Tanglish |
| [IndicCMix](https://huggingface.co/datasets/ai4bharat/IndicCMix) | hi, ta, +9 Indic | 1,152,750 rows; ~104.8k unique English sentences | **Constructed**: `native_script_codemixed`, `full_native_script`, `romanized_casual` | General, with English audio (F5-TTS) | Gated HF; agree to share info | Best synthetic mix factory. English is the source; Indic mix is generated. Use the English sentence as the agent seed, keep the mixed field as the carrier. **No Bhojpuri.** Audio is synthetic English, ignore it |
| [SETU hinglish support](https://huggingface.co/datasets/cyash1204/setu-hinglish-support-6000) | Hinglish, en | 6,000 messages | Yes | Ecommerce support | Check card | Synthetic. Intent/urgency labels. Short user messages, not agent replies — still usable as the user half of a pair |
| [Multilingual CS intent (Indian)](https://huggingface.co/datasets/karanverma19/Multilingual_Customer_Support_Intent_Dataset_for_Indian_Contexts) | hi, Hinglish, en, pa | Small (Hub preview ~dozens of unique templates) | Yes | Ecommerce, banking, telecom, travel, tech | Check card | Real-looking one-liners (`Mera UPI payment pending`, `Meri train ticket waitlist par hai`). Treat as **templates**, not a corpus. No Tamil |
| [CivicDex](https://huggingface.co/datasets/JadeSamLee/civicdex) | ta, Tanglish, ta–en, en | Small seed | Yes | Civic / grievance / gov services | Check card | Tamil-side government domain, which nothing else gives. Inspect size before depending on it |
| [Tanglish Conversational SFT](https://huggingface.co/datasets/Zapd0s/Tanglish-Conversational-SFT) | Tanglish | 11,906 | Yes (roman ta–en) | Chat | Check card | Synthetic SFT. Roman Tamil, not Tamil-script+Latin as the PS writes Tamil–English. Useful mix patterns, wrong script policy |
| [MultiATIS++](https://github.com/amazon-science/multiatis) | hi, en, + | ~5.9k en, fewer hi | No (parallel, not mixed) | Airline travel | **LDC ATIS required** | Intent/slot gold for flights, times, cities. Hindi is a translation of ATIS. Skip unless we already have LDC access |
| [IIT Bombay en–hi parallel v3.1](https://www.cfilt.iitb.ac.in/iitb_parallel/) | hi, en | Large; includes “Indian Government websites” slices (~47k + 70k pairs in v3.0/3.1 notes) | No | Gov websites, mixed news | Research; HF mirror exists | Hindi is clean. Mine the gov-website slice for PIN, dates, scheme names, then mix |

### 1.2 Adjacent, not agent

| Source | Lang | Why it is here |
|---|---|---|
| [HiNER](https://huggingface.co/datasets/cfilt/HiNER-original) | hi | Gov information pages; PER/LOC/ORG + finer original tags. NUMEX/TIMEX-like spans. ILCI portion withheld without a TDIL licence |
| [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) | hi, ta, +9 | Projected NER from Samanantar. Tamil PERSON/LOC/ORG at scale. Not mixed |
| [RESPIN-S1.0](https://spiredatasets.ee.iisc.ac.in/respincorpus) | hi, bho, + | Read speech in **agriculture and finance**, dialect-level. Transcripts can carry amounts. Not mixed. Bhojpuri is the rare finance-domain bho text |
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | hi, ta, bho, + | 11.2k transcribed hours, 15% conversational. Spontaneous numbers. Gated. Bhojpuri is in the 22-language set per their papers; confirm the config before counting on it |
| [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | hi, ta, +12 | Read ASR, 1,684h. Clean but read-aloud IndicCorp sentences, low mix |
| [gyanlm10/text-dataset](https://huggingface.co/datasets/gyanlm10/text-dataset) | en, hi, ta, bn | ~10 banking lines per language. Use as prompt examples only |

### 1.3 Looked at and rejected as a harvest

| Source | Why not |
|---|---|
| FutureBeeAI Hindi travel / Tamil BFSI chat | Commercial listings, no public dump |
| NPCI DigiSaathi | A product, not a dataset |
| [CallAgentAI-Hinglish-Customer-Service](https://huggingface.co/datasets/Ghanashyaam/CallAgentAI-Hinglish-Customer-Service) | 8 synthetic calls. Fine as few-shot examples, not a source |
| English-only Twitter customer-support dumps (e.g. `customer-support-on-twitter`) | No Indic mix; US brands |

---

## 2. Hindi–English code-mixed (real)

These are the mature CS resources. Register is social media unless noted. Filter for sentences with digits, `₹`, `@`, `/`, `:`, Latin+Devanagari.

| Source | Size | Script | Labels we can steal | Access | Caveat |
|---|---|---|---|---|---|
| [L3Cube-HingCorpus](https://github.com/l3cube-pune/code-mixed-nlp) | **52.93M sentences / 1.04B tokens** (Twitter) | Roman | none (raw). HingLID: 31,756 / 6,279 / 6,420 train/val/test | GitHub + paper [arXiv:2204.08398](https://arxiv.org/abs/2204.08398) | Largest real Hinglish dump. Noisy, offensive, far from agent register. Mine, then filter |
| [COMI-LINGUA](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA) | 181,463 expert-annotated instances | Mixed Roman/Deva | LID, POS, NER (DATE, PERSON, ORG, GPE, …), MLI, MT | CC BY 4.0, [EMNLP 2025 findings](https://aclanthology.org/2025.findings-emnlp.422/) | Best **labelled** hi–en set of the last two years. NER DATE is not our DATE class but a start |
| [PHINC](https://huggingface.co/datasets/LingoIITGN/PHINC) | 13,738 Hinglish↔en pairs | Roman | parallel en | CC BY 4.0, [W-NUT 2020](https://aclanthology.org/2020.wnut-1.7/) | Social media. WMT 2022 MixMT subtask-2 train |
| [HinGE](https://huggingface.co/datasets/LingoIITGN/HinGE) | 1,976 en–hi pairs × human + 2 synthetic Hinglish | Deva + Roman | quality ratings | CC BY 4.0, [Eval4NLP 2021](https://aclanthology.org/2021.eval4nlp-1.20/) | Small, clean. WMT 2022 MixMT subtask-1. Human Hinglish is higher quality than GCM-style synthetic |
| [GLUECoS](https://microsoft.github.io/GLUECoS/) | 11 datasets, 6 tasks, hi–en + es–en | Mixed | LID, POS, NER, SA, QA, NLI | [github.com/microsoft/GLUECoS](https://github.com/microsoft/GLUECoS) | Packaged splits. QA/NLI are not agent text; LID/NER/POS are |
| [LinCE](https://ritual.uh.edu/lince/) | hi–en LID: 7,421 posts / 146,722 tokens (Mave et al. + ICON); POS: 1,489 tweets / 33,010 tokens (Singh et al. 2018); NER also packaged | Mixed | LID, POS, NER | LREC 2020 paper; download via LinCE site | Standard splits. Overlaps ICON 2016 |
| [SentiMix 2020](https://aclanthology.org/2020.semeval-1.100/) | ~20k Hinglish tweets | Roman | token LID (HIN/ENG/O) + tweet sentiment | SemEval-2020 Task 9 | CMI ~25. Token LID is usable; sentiment is not |
| ICON 2016 POS contest | FB / Twitter / WhatsApp hi–en (also bn–en, te–en) | Roman | token LID (`hi/en/univ/mixed/acro/ne`) + POS | Task report: Jamatia & Das 2016 | WhatsApp slice is the closest to chat. Distribution was via the contest; may need to email organisers |
| [CMEE-IL FIRE 2016](https://www.au-kbc.org/nlp/CMEE-FIRE2016/) | hi–en and ta–en tweets | Roman | NER (person, org, product, movie, loc) with char offsets | AU-KBC; email for files | Product names = keep-source PLAIN. Dual hi/ta, rare |
| FIRE ESM 2015 / NER-FIRE 2013–14 | hi, ta, en social + newswire NER | Native | NER | AU-KBC, email | Newswire is formal; tweets are mixed. Access friction |
| HASOC / TRAC hi–en | tens of k tweets | Roman | hate/aggression | FIRE shared tasks | Hostile register. Only if we need more Roman Hinglish volume |
| [hinglishNorm](https://aclanthology.org/2020.coling-industry.13/) | 13.5k spelling pairs | Roman | normalisation (spelling, not ₹) | paper | LID + roman repair **before** TN, as `docs/research/literature/text_normalization.md` already says |
| [Hinglish-Project/EN-HI_EN](https://huggingface.co/datasets/Hinglish-Project/EN-HI_EN) | Hub parallel-looking Hinglish | Roman | none | HF | Inspect quality; likely synthetic or aligned informal |

**GCM / CodeMixToolkit** (Gupta et al. 2020 and follow-ups) generate Hinglish from parallel en–hi. Use as a **mixer**, not as a source of natural text. HinGE already compared human vs WAC/PAC synthetic and found the metrics lie; do not treat GCM output as gold mix.

---

## 3. Tamil–English code-mixed (real)

Tamil–English public data is YouTube comments and a few NER/LID sets. Almost none is Tamil-script matrix with Latin English, which is how the PS writes the Tamil–English eval (`meeting-ல`, `₹2.5 cr`).

| Source | Size | Script | Labels | Access | Caveat |
|---|---|---|---|---|---|
| [DravidianCodeMix](https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset) | **~44k ta–en**, ~7k kn–en, ~20k ml–en YouTube comments | Roman + native; all three switch types | sentiment, offensive | Zenodo [10.5281/zenodo.4750858](https://doi.org/10.5281/zenodo.4750858) CC BY 4.0; also FIRE 2020/2021 CodaLab | Largest real Tanglish. Fan comments. Filter digits. Paper: LRE 2022 |
| FIRE 2020 ta–en sentiment | 15,744 comments (11,335 / 1,260 / 3,149) | mostly Roman | sentiment | [dravidian-codemix.github.io/2020](https://dravidian-codemix.github.io/2020/datasets.html) | Subset/sibling of the above |
| FIRE 2021 ta–en | 35,657 / 3,963 / 4,403 | mixed | sentiment | [dravidian-codemix.github.io/2021](https://dravidian-codemix.github.io/2021/datasets.html) | Larger split of the same family |
| HASOC 2021 Dravidian | ta–en, ml–en | mixed | offensive | [github.com/dravidian-codemix/HASOC-2021](https://github.com/dravidian-codemix/HASOC-2021) | Hostile |
| [Tanglish-Corpus-185k](https://huggingface.co/datasets/vishnuexe/Tanglish-Corpus-185k) | **185,973** sentences | **Latin only** | none | HF; YouTube 11 channels + Reddit | Claims 11.8× DravidianCodeMix. Unlabelled. Morphological Tamil filter. No Tamil Unicode — opposite of PS Tamil–English script policy. Still the biggest roman Tanglish pool |
| [tokenwise LID (blue-machines)](https://huggingface.co/datasets/blue-machines/tokenwise_lid_all_scripts_dataset) | 1,965,547 rows, 10 langs including **ta**, hi | mixed scripts | token LID | HF, licence `other` | Fills the Tamil token-LID gap named in `docs/research/literature/text_normalization.md`. Eval split: [5,000 rows](https://huggingface.co/datasets/blue-machines/token_wise_lid_evaluation_dataset) |
| WILD@FIRE 2025 CoLI-Dravidian | ta, te, ml, kn, tulu × en | YouTube comments, digits stripped | word LID: English / Language / Mixed / Name / Location / Other | FIRE 2025 proceedings | **Mixed** label is exactly English-stem+Tamil-affix (`meeting-ல`). Digits were removed — bad for TN, good for suffix examples |
| CMEE-IL ta–en | tweets, 22 entity types, char offsets | Roman + Tamil | NER | AU-KBC email | Dual with Hindi. Product/movie names |
| AU-KBC Tamil POS 500k | 500k tokens BIS POS | Tamil | POS | [au-kbc.org/nlp/lexical-resources.php](https://au-kbc.org/nlp/lexical-resources.php) | Monolingual Tamil, not mixed. Engine is GPL |
| Hope-speech / offensive Dravidian shared tasks | ta–en YouTube | mixed | hope/offensive | DravidianLangTech 2021– | More of the same comments |

**MASSIVE `ta-IN` and IndicCMix `ta`** (section 1) are the Tamil **agent-shaped** text. Real mix is the YouTube pile. Plan: take MASSIVE/IndicCMix for structure, splice real Tanglish function words and suffixes from DravidianCodeMix / WILD.

---

## 4. Bhojpuri (mixed and not)

There is still no public Bhojpuri **text-normalisation** set. Mixed bho–en or bho–hi is one dataset plus whatever leaks through Vaani.

| Source | Size | Mix? | Access | Notes |
|---|---|---|---|---|
| [Codemixed_BHO_HI_ENG](https://doi.org/10.5281/zenodo.20537721) | **~15,000** sentences | **Yes** hi–en–bho from short video | Zenodo, 2026-06-04, Gautam | Only dedicated mixed Bhojpuri set found. Short-video register (Moj/Josh-like). Download and inspect quality before committing; not peer-reviewed in the usual ACL sense |
| [BHLTR](https://github.com/shashwatup9k/BHLTR) | mono bho; POS-tagged bho; **en–bho parallel 28,999 / 500 / 250** | No | CC BY-NC-SA 4.0 | Same numbers as LoResMT 2019. Ojha PhD data. Best clean bho sentences |
| LoResMT 2019 shared task | eng–bho 28,999 train, 500 dev, 250 test; mono bho 78,999 | No | Workshop data; mirrored in BHLTR and [nilayshenai/English-Bhojpuri_Translation_Dataset](https://huggingface.co/datasets/nilayshenai/English-Bhojpuri_Translation_Dataset) (28,999) | Parallel, not mixed. English side is a usable agent seed |
| [UD_Bhojpuri-BHTB](https://github.com/UniversalDependencies/UD_Bhojpuri-BHTB) | 357 sentences / 6,664 tokens | No | CC BY-SA | News/nonfiction. Morphology gold (gender/case) for `agreement` on ordinals |
| [Satyam810/BhojpuriCorpus](https://huggingface.co/datasets/Satyam810/BhojpuriCorpus) | 386,032 docs / ~25M tokens | No (LID-filtered **against** Hindi) | Mixed CC-BY / CC BY-SA / CC BY-NC-SA / CC0 per row | Union of Wikipedia, HPLT, Goldfish, FLEURS, JNU-BHLTR, IIT-BHU, UD, GlotCC, Google Smol, Rural Women. **Licence per record.** Instruction/chat templates already stripped |
| FLORES-200 `bho_Deva` | 3,001 sentences (dev+devtest public) | No | NLLB licence | Clean, low NSW density. Carriers only |
| NLLB-Seed `bho_Deva` | ~6k Wikipedia-domain | No | NLLB | Train-oriented, not eval |
| [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) Bhojpuri | PS pool: ~490h audio, **27h transcribed**; ngano notes ~23.7h on a transcription dump | Spontaneous; Hindi leakage | CC BY 4.0, gated | Part 1 speech source. Transcripts are the only large **spoken** bho text. Select language (not Hindi) is the PS task |
| [SYSPIN Bhojpuri female TTS](https://syspin.iisc.ac.in/datasets/bhojpuri%20female%20tts%20data) | 33,701 sentences, 40–61h studio | No | IISc download | Already spoken-form. Align back to digits if we need a number lexicon, as `docs/research/literature/text_normalization.md` says |
| [RESPIN-S1.0](https://github.com/labspire/respin_baselines) | 10k+ hours, 9 langs including **bho**, domains **agriculture + finance** | No | IISc; subset released via challenges | Finance-domain bho sentences are the closest to agent amounts |
| IndicVoices | 22 scheduled languages; papers list bho | conversational + extempore | CC BY 4.0, gated | Confirm `bho` config. If present, spontaneous numbers |
| Kenpath `indic_text_normalization/bho` | WFST graphs, not a text corpus | n/a | third_party in this repo | Word lists (ordinals पहिला etc.), not sentences |

**Practice:** reuse Hindi classes; swap the 1–100 lexicon; drop BHLTR/FLORES/Vaani sentences through the Hindi tagger; hand-fix a few hundred. Codemixed_BHO_HI_ENG is the only place to observe real bho–en switching — verify it before building on it.

---

## 5. Transliteration, parallel, and monolingual mines

Not code-mixed, but they are how we get **names, roman Hindi/Tamil, and news sentences with dates**.

| Source | Lang | Size | Use for us |
|---|---|---|---|
| [Dakshina](https://github.com/google-research-datasets/dakshina) | hi, ta, +10 | Wikipedia romanization + native | Roman `kal` vs English `cal`; names. No bho |
| [Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar) | 20 Indic, **no bho**; ta, hi, mai yes | 26M pairs | Native↔roman. `foreign-word` split is names/loans = PLAIN `lang=en` |
| [Samanantar](https://ai4bharat.iitm.ac.in/samanantar) / [BPCC](https://huggingface.co/datasets/ai4bharat/BPCC) | hi, ta, + | Samanantar ~49M en–Indic; BPCC ~230M | Mine ₹, dates, English brands inside Indic news. Naamapadam was projected from this |
| IndicCorp v2 / [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) | hi, ta, + | web-scale | Digit mining. Low mix by construction |
| Wikipedia dumps `hi`, `ta`, `bho` | native | dump | Dates, years, scores. Bhojpuri Wikipedia is small (~7.6k docs in BhojpuriCorpus’s Wikipedia partition) |
| [Proteno](https://github.com/amazon-science/proteno) | **ta**, es, en | 30k ta sentences / 500k tokens, NSW-heavy | Already in the scorer as spoken gold. Do not double-count as a “new” carrier |
| NeMo hi/en test cases | hi, en | small | Already ingested |
| Google TN | en, ru, pl | huge | 403 on fetch; American English. Not Indian agent |

---

## 6. Speech transcripts (text side only)

Take the **text**. Audio is Part 2/4.

| Source | Lang | Mix | Domain | Access |
|---|---|---|---|---|
| [OpenSLR 104 MUCS subtask-2](http://openslr.org/104/) | **hi–en** 89.86h train / 5.18h test; bn–en too | **Yes**, technical lectures | Spoken tutorials (IIT Bombay Spoken Tutorial-style) | OpenSLR |
| IndicVoices | 22 langs | occasional loans | 76% extempore, 15% conversational | HF gated |
| Vaani | 100+ incl. bho, hi, ta | spontaneous, Hindi leakage in “bho” | image description | HF gated, **PS Part 1 pool** |
| Kathbath | 12 langs, hi+ta, no bho | no | read IndicCorp | CC0 packaging |
| Shrutilipi | 12 langs | no | All India Radio read | research |
| SPRING-INX | 10 langs, no bho | mixed | broadcast | research |
| FLEURS / FLORES speech | `hi_in`, `ta_in`; bho text in FLORES-200 | no | read FLORES | CC BY |
| Common Voice | hi, ta | no | read | CC0 |
| SYSPIN bho female | bho | no | TTS prompts | IISc |
| RESPIN-S1.0 | bho, hi, … | no | agriculture, finance read | IISc |

MUCS is the only **large real hi–en code-switched transcript**. English is technical (`function`, `array`), not `PNR`, but the switch grammar is real.

---

## 7. Shared-task index (so we do not rediscover them)

| Task | Pair | Year | What it actually released |
|---|---|---|---|
| ICON CS POS / LID | hi–en, bn–en, te–en | 2015–2016 | FB, Twitter, WhatsApp |
| FIRE CMEE-IL | hi–en, ta–en | 2016 | tweet NER |
| FIRE Dravidian-CodeMix | ta–en, ml–en, kn–en | 2020–2021 | YouTube sentiment |
| HASOC Dravidian | ta–en, ml–en | 2021 | offensive |
| SemEval SentiMix | hi–en, es–en | 2020 | LID + sentiment |
| LinCE / GLUECoS | hi–en | 2020 | packaged LID/POS/NER/… |
| WMT MixMT | Hinglish | 2022 | HinGE + PHINC + hidden test |
| LoResMT | **en–bho** | 2019 | 29k parallel |
| FIRE WILD CoLI-Dravidian | ta–en + | 2025 | word LID, digits stripped |
| MUCS 2021 | hi–en speech | 2021 | OpenSLR 104 |

---

## 8. How to use this without poisoning the tagger

1. **Genre first.** Agent replies are short, second person, contain one NSW. YouTube hate comments and 52M Hinglish tweets are for `lang` pretraining and suffix/LID, not for the frozen eval-style set.
2. **Inject NSWs into clean carriers** when the source has mix but no rupees. MASSIVE/IndicCMix/BHLTR English sentences + a slot (`₹2.5 cr`, `PNR`, `4:30`, `rahul@okicici`) is closer to the PS than raw L3Cube.
3. **Keep script policy.** PS: Hindi–English eval in Latin; Tamil–English in Tamil script with English in Latin. Roman Hinglish sources match hi–en. Roman Tanglish does **not** match ta–en eval — transliterate the Tamil words (IndicXlit / Aksharantar) or prefer IndicCMix `native_script_codemixed`.
4. **Bhojpuri is Hindi’s shadow.** Do not wait for a CS corpus. Tag BHLTR/Vaani/RESPIN with the shared classes; use Codemixed_BHO_HI_ENG only after a quality pass.
5. **Licence.** BHLTR and parts of BhojpuriCorpus are CC BY-NC-SA. CuCom/MASSIVE/COMI-LINGUA/DravidianCodeMix/Vaani are the cleanest open mix. Record licence per row in the manifest the way BhojpuriCorpus does.
6. **Dedup against the scorer.** Proteno, NeMo, Svara, and the handwritten overlay in `frontend_pipeline/data/scorer_val/seed.py` are already eval. Do not train on them.
7. **PII.** Real tweets and Vaani transcripts contain phones and names. Hash or replace identifiers we are not tagging; keep format (`+91`, `@okicici`) so the class is still learnable.

## 9. Gaps that will not close with public data

- Real **Tamil-script** agent replies with UPI/PNR (must synthesise from MASSIVE `ta-IN` + CivicDex + our templates).
- Real **Bhojpuri** agent replies (must synthesise from Hindi CuCom + Bhojpuri lexicon).
- Gold semiotic classes on mixed text (that is the dataset we are building).
- Token LID for Bhojpuri (run the Hindi LID and accept the error, or train a tiny bho vs hi classifier on BHLTR vs HiNER).

## 10. URLs (copy)

```
https://github.com/vakyansh/cucom
https://huggingface.co/datasets/AmazonScience/massive
https://huggingface.co/datasets/ai4bharat/IndicCMix
https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA
https://huggingface.co/datasets/LingoIITGN/PHINC
https://huggingface.co/datasets/LingoIITGN/HinGE
https://github.com/l3cube-pune/code-mixed-nlp
https://microsoft.github.io/GLUECoS/
https://ritual.uh.edu/lince/
https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset
https://doi.org/10.5281/zenodo.4750858
https://huggingface.co/datasets/vishnuexe/Tanglish-Corpus-185k
https://huggingface.co/datasets/blue-machines/tokenwise_lid_all_scripts_dataset
https://www.au-kbc.org/nlp/CMEE-FIRE2016/
https://doi.org/10.5281/zenodo.20537721
https://github.com/shashwatup9k/BHLTR
https://huggingface.co/datasets/Satyam810/BhojpuriCorpus
https://huggingface.co/datasets/nilayshenai/English-Bhojpuri_Translation_Dataset
https://github.com/UniversalDependencies/UD_Bhojpuri-BHTB
https://huggingface.co/datasets/ARTPARK-IISc/Vaani
https://syspin.iisc.ac.in/datasets/bhojpuri%20female%20tts%20data
https://spiredatasets.ee.iisc.ac.in/respincorpus
https://openslr.org/104/
https://huggingface.co/datasets/cfilt/HiNER-original
https://huggingface.co/datasets/ai4bharat/naamapadam
https://huggingface.co/datasets/ai4bharat/Aksharantar
https://huggingface.co/datasets/ai4bharat/IndicVoices
https://huggingface.co/datasets/cyash1204/setu-hinglish-support-6000
https://huggingface.co/datasets/karanverma19/Multilingual_Customer_Support_Intent_Dataset_for_Indian_Contexts
https://huggingface.co/datasets/JadeSamLee/civicdex
https://www.cfilt.iitb.ac.in/iitb_parallel/
https://www.statmt.org/wmt22/code-mixed-translation-task.html
```
