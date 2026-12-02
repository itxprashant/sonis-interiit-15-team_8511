"""Tamil text -> IPA phonemes exactly as the model's training labels were made
(TTSCOMP/tamil_phoneme_recogniser_p/training/02_prepare_data.py, function g2p; espeak-ng 1.52.0)."""
import re
import subprocess
from functools import lru_cache

NON_TAMIL = re.compile(r"[^஀-௿‌‍0-9A-Za-z\s]")
LANG_FLAG = re.compile(r"\([a-z\-]+\)")
STRESS = str.maketrans("", "", "ˈˌ")


@lru_cache(maxsize=None)
def g2p_sentence(text):
    clean = " ".join(NON_TAMIL.sub(" ", text).split())
    if not clean:
        return ()
    r = subprocess.run(["espeak-ng", "-v", "ta", "-q", "--ipa=1", "--sep= "], input=clean,
                       capture_output=True, text=True, timeout=60)
    ipa = LANG_FLAG.sub(" ", r.stdout).translate(STRESS)
    return tuple("j" if p == "ʲ" else p for p in ipa.split())


def g2p(text, per_word=True):
    """per_word=True: phonemes of each word, cached (rivals differ from the text in one word)."""
    if not per_word:
        return list(g2p_sentence(text))
    return [p for w in " ".join(NON_TAMIL.sub(" ", text).split()).split() for p in g2p_sentence(w)]
