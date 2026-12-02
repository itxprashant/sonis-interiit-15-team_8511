"""The two Gemma prompts of the romanization stage (src/post_asr/romanize.py). <LANG> is replaced by the Part 1 language;
for Bhojpuri the result is character-for-character the prompt the Bhojpuri lexicon was labelled with
(tests/test_core.py checks this). {items} is filled with the batch of words.

PASS1  every unique word of the manifest, with its shortest example line: is it an English word, and how is it spelt?
PASS2  (prompt "v3") only the words pass 1 called English, with up to 3 different example sentences: transliteration
       only (no translations), null if the word is used as a native word in MOST of its examples, British spelling,
       English letter names as single capitals. Its decision replaces pass 1's.
"""

PASS1 = """You are processing <LANG>/Hindi speech transcripts written in Devanagari.
Speakers code-mix English words, which the ASR wrote in Devanagari.

For each Devanagari word below (shown with an example sentence), decide whether it is an
ENGLISH word (including English loanwords, plurals, English brand names, and abbreviations
like टीवी, एसी). If it is, give its standard English spelling in Latin script, lowercase,
except proper nouns/acronyms (TV, AC, WhatsApp).

Rules:
- Native <LANG>/Hindi/Urdu/Sanskrit words stay as they are -> null.
  Watch out for words that look English once romanized but aren't (रंग = "rang" is Hindi -> null,
  दो = "do" is Hindi -> null).
- Words fully absorbed into Hindi that people don't think of as English (e.g. कमरा, मेज़) -> null.
- Indian personal names and place names -> null.
- English stem + <LANG>/Hindi suffix (फोनवा, स्कूलवा, मोबाइलिया): return the English stem in Latin
  followed by the suffix in Devanagari, e.g. "phoneवा".
- Abbreviations spelled letter-by-letter (बीए, डीएम): return capitals, e.g. "BA", "DM".

Examples:
{{"फंक्शन": "function", "टाइप्स": "types", "रंग": null, "सफ़ेद": null, "मोबाइलवा": "mobileवा"}}

Return ONLY a JSON object with every input word as a key, value = Latin spelling or null.
No explanations.

Words:
{items}"""

PASS2 = """You are processing <LANG>/Hindi speech transcripts written in Devanagari by a speech recogniser.
Speakers often use English words, and the recogniser wrote them in Devanagari. Your task is TRANSLITERATION back to
English spelling -- never translation.

For each Devanagari word below you get up to three sentences in which it occurs. The sentences come from a speech
recogniser, so they may be ungrammatical or partly garbled; a garbled sentence is NOT evidence that the word is native.

Return the word's English spelling if ALL of these hold:
1. The Latin spelling SOUNDS LIKE the Devanagari word (फोटो -> photo, कलर -> colour, गेट -> gate, मोबाइल -> mobile,
   बटन -> button). If the English word you have in mind does not sound like the Devanagari word, that is a
   translation: return null. Example: पियर means "yellow" in <LANG> but does not sound like "yellow" -> null.
   हरा -> null (not "green").
2. In MOST of the example sentences the word is used as that English word. Some short words are ALSO common
   Hindi/<LANG> words: बस (only, enough), जिम (in which), रोज (daily), केस (hair), ओके (to him/her), बार (time,
   light up), पेंट (trousers = pant), दो (two), सब (all), जो (who). Return null if the word is used as the
   Hindi/<LANG> word in most of its examples. Everyday English nouns that <LANG> speakers use all the time
   (vehicles, appliances, places, colours, objects) ARE English words: return them even if the spelling is a little
   off from standard Hindi spelling.
3. It is not a native Hindi/<LANG>/Urdu/Sanskrit word, not a word fully absorbed into Hindi (कमरा, मेज़, कुर्सी),
   and not an Indian personal or place name -> null.

Choosing the word: pick the English word that fits the example sentences, not just the closest-sounding one.
English letter names map to the single capital letter: टी in "टी शर्ट" -> T, वी in "वी नेक" -> V, एबीसी -> ABC.

Spelling: lowercase standard British/Indian English (colour, centre, theatre), proper nouns and brands capitalised
(WhatsApp), letter-by-letter abbreviations in capitals (AC, TV, ATM). English stem + Hindi/<LANG> suffix: English
stem in Latin followed by the suffix in Devanagari (मोबाइलवा -> mobileवा).

Return ONLY a JSON object with every input word as a key and the English spelling or null as value. No explanations.

Words (word | example 1 || example 2 || example 3):
{items}"""


def prompt(pass_no, language):
    """The template of pass 1 or 2 for a language; still contains {items}."""
    return {1: PASS1, 2: PASS2}[pass_no].replace('<LANG>', language)
