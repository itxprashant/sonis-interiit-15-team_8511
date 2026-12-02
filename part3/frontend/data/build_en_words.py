"""Regenerate en_words.txt, the English wordlist the rules-only labeller (frontend/common/reading/rule_labels.py)
uses to call a Latin word English. Words of wordfreq's English list (CC BY-SA 4.0, https://github.com/rspeer/wordfreq) with a
Zipf frequency of at least 2.5, letters a-z only. The cut-off was chosen on the eval validation split (Latin-script plain
words: 96.7 % language right at 2.5 and 2.0, 95.3 % at 3.5). Needs `pip install wordfreq` (not on the cluster: the file is committed).
    python -m frontend.data.build_en_words

``--common`` writes en_common.txt instead (en_words.txt is not touched): the common (not proper) English words of en_words.txt,
the words the name tables leave out (``build_name_lexicon``: the tables hold proper nouns; IndicXlit reads a common word). A word
is common when Webster's Second (web2, public domain, the ``english-words`` package) lists it in lower case (pay, gate, hay), or
when its Zipf frequency is at least 4 and web2 does not list it as a proper noun (online, email). Delhi, Rahul: web2 capitalises them.
    python -m frontend.data.build_en_words --common            # uv run --with wordfreq --with english-words"""
import re
import sys

from shared.paths import FRONTEND_DATA

ZIPF = 2.5
COMMON_ZIPF = 4.0


def main():
    from wordfreq import top_n_list, zipf_frequency
    if "--common" in sys.argv[1:]:
        from english_words import get_english_words_set
        web2 = get_english_words_set(["web2"], lower=False)
        lower, proper = {w for w in web2 if w.islower()}, {w.lower() for w in web2 if w[:1].isupper()}
        en = [w for w in (FRONTEND_DATA / "en_words.txt").read_text(encoding="utf-8").splitlines() if w and not w.startswith("#")]
        words = sorted(w for w in en if w in lower or (w not in proper and zipf_frequency(w, "en") >= COMMON_ZIPF))
        out = FRONTEND_DATA / "en_common.txt"
        head = (f"# Common (not proper) English words of en_words.txt: lower case in Webster's Second (web2, public domain, english-words), "
                f"or wordfreq (CC BY-SA 4.0, Robyn Speer) Zipf >= {COMMON_ZIPF} and not a web2 proper noun. "
                f"python -m frontend.data.build_en_words --common\n")
    else:
        words = sorted({w for w in top_n_list("en", 300_000) if re.fullmatch("[a-z]+", w) and zipf_frequency(w, "en") >= ZIPF})
        out = FRONTEND_DATA / "en_words.txt"
        head = f"# English words, wordfreq (CC BY-SA 4.0, Robyn Speer, https://github.com/rspeer/wordfreq), Zipf >= {ZIPF}. python -m frontend.data.build_en_words\n"
    out.write_text(head + "\n".join(words) + "\n", encoding="utf-8")
    print(f"{len(words)} words -> {out}")


if __name__ == "__main__":
    main()
