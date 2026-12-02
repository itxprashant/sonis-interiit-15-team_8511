"""Devanagari -> the IPA phonemes of xnpx/wav2vec2-large-xlsr-ipa-phonemes (61 phonemes, 2026).
The model's own text-to-phoneme rules are not published; these rules are fitted to its
vocabulary and checked against its greedy output on native speech (results/probe.txt)."""
from .gop_core import base_text

CONS = {
    "क": ["k"], "ख": ["kʰ"], "ग": ["g"], "घ": ["gʰ"], "ङ": ["ŋ"],
    "च": ["c"], "छ": ["cʰ"], "ज": ["ɟ"], "झ": ["ɟʰ"], "ञ": ["ɲ"],
    "ट": ["ʈ"], "ठ": ["ʈʰ"], "ड": ["ɖ"], "ढ": ["ɖʰ"], "ण": ["ɳ"],
    "त": ["t̪"], "थ": ["t̪ʰ"], "द": ["d̪"], "ध": ["d̪ʰ"], "न": ["n"],
    "प": ["p"], "फ": ["pʰ"], "ब": ["b"], "भ": ["bʰ"], "म": ["m"],
    "य": ["j"], "र": ["r"], "ल": ["l"], "व": ["v"],
    "श": ["ɕ"], "ष": ["ʂ"], "स": ["s"], "ह": ["ɦ"],
}
NUKTA = {}                   # the probe shows nukta letters were not learned: read as the base letter
VOWELS = {"अ": ["ə"], "आ": ["ɑː"], "इ": ["i"], "ई": ["iː"], "उ": ["u"], "ऊ": ["uː"],
          "ए": ["eː"], "ऐ": ["aːi"], "ओ": ["oː"], "औ": ["aːu"], "ऋ": ["r"], "ऑ": ["ɑː"],
          "ऍ": ["eː"]}
MATRA = {"ा": ["ɑː"], "ि": ["i"], "ी": ["iː"], "ु": ["u"], "ू": ["uː"], "े": ["eː"],
         "ै": ["aːi"], "ो": ["oː"], "ौ": ["aːu"], "ृ": ["r"], "ॉ": ["ɑː"], "ॅ": ["eː"]}
NASAL = {"ं": ["ⁿ"], "ँ": ["ⁿ"]}
VIRAMA, NUKTA_SIGN = "्", "़"

# Conventions, chosen by fit_g2p.py against the model's own output (see REPORT.txt)
DELETE_SCHWA = False         # drop the inherent a at the end of a word
ANUSVARA_REPLACES_A = True   # consonant + ं -> C ⁿ (no inherent a), as in पंचम -> p ⁿ c ə m ə
CLUSTERS = False             # क्ष -> kʃ, त्र -> t̪ɾ, ज्ञ -> gj (single tokens in the vocabulary)


def g2p(text):
    """Devanagari text -> list of phoneme tokens, '|' between words."""
    out = []
    for w in base_text(text).split():
        if out:
            out.append("|")
        out += word_g2p(w)
    return out


def word_g2p(w):
    ph, i, n = [], 0, len(w)
    while i < n:
        c = w[i]
        if CLUSTERS and w[i:i + 3] in ("क्ष", "त्र", "ज्ञ"):
            ph.append({"क्ष": "kʃ", "त्र": "t̪ɾ", "ज्ञ": "gj"}[w[i:i + 3]])
            i += 3
            ph, i = _vowel(w, i, ph)
            continue
        if c in CONS:
            if i + 1 < n and w[i + 1] == NUKTA_SIGN and c in NUKTA:
                ph += NUKTA[c]
                i += 2
            else:
                ph += CONS[c]
                i += 1
            ph, i = _vowel(w, i, ph)
        elif c in VOWELS:
            ph += VOWELS[c]
            i += 1
        elif c in NASAL:
            ph += NASAL[c]
            i += 1
        else:
            i += 1                                    # visarga, nukta on its own, digits...
    return ph


def _vowel(w, i, ph):
    """After a consonant: its vowel sign, a virama (no vowel) or the inherent a."""
    n = len(w)
    if i < n and w[i] == VIRAMA:
        return ph, i + 1
    if i < n and w[i] in MATRA:
        return ph + MATRA[w[i]], i + 1
    if ANUSVARA_REPLACES_A and i < n and w[i] in NASAL:
        return ph, i                                  # the nasal sign follows directly
    if DELETE_SCHWA and (i >= n or (w[i] in NASAL and i + 1 >= n)) and len(ph) > 1:
        return ph, i                                  # word-final inherent a is silent
    return ph + ["ə"], i
