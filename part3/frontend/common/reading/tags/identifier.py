"""ID, PHONE and LETTERS: codes read character by character. Reader kind ``ID``.

Spec: ``{"type": "id", "s": "MH12AB1234"}`` plus optional ``groups`` (lengths of the written groups: "98765 43210" ->
[5, 5], read with a pause between groups) and ``ussd`` (*123#).

Written forms read: 9876543210 · +91 98765 43210 · 1800-103-1906 · XXXX4521 · ****4521 · MH 12 AB 1234 · OD-45123987 ·
#TKT8841 · SBIN0001234 · ABCPS1234F · 6E-2134 · 560001 · OTP · PNR · *123# · No. 4521. Digits are read one by one in English
(with Hindi and Tamil digit readings and double / triple forms accepted); letters are spelled.
"""
from __future__ import annotations

import re

from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

_DOUBLE = {"en": lambda k, d: ("double " if k == 2 else "triple ") + EN.ONES[d],
           "hi": lambda k, d: ("डबल " if k == 2 else "ट्रिपल ") + HI.NUM[d]}


# -------------------------------------------------------------------------------------------------------------- readings
def segments(s, groups=None):
    """Split an ID into the groups it was written in; a 10-digit mobile number in fives, a 12-digit Aadhaar in fours."""
    if groups:
        out, i = [], 0
        for n in groups:
            out.append(s[i:i + n])
            i += n
        if i < len(s):
            out.append(s[i:])
        return [g for g in out if g]
    if s.isdigit() and len(s) == 10 and s[0] in "6789":
        n = 5
    elif s.isdigit() and len(s) == 12:
        n = 4
    else:
        return [s]
    return [s[i:i + n] for i in range(0, len(s), n)]


def spell(s, groups, digit=None, pairs=False, dbl=None):
    """Character-by-character reading, a comma between the written groups. ``digit``: int -> word; ``pairs``: two digits
    at a time; ``dbl``: double / triple for repeated digits."""
    def run_words(run):
        if pairs:
            return [EN.lt100(int(run[i:i + 2])) for i in range(0, len(run), 2)]
        if dbl:
            out, i = [], 0
            while i < len(run):
                j = i
                while j < len(run) and run[j] == run[i]:
                    j += 1
                d, n = int(run[i]), j - i
                while n:
                    if n == 4:
                        out += [dbl(2, d), dbl(2, d)]
                        n -= 4
                    elif n >= 3:
                        out.append(dbl(3, d))
                        n -= 3
                    elif n == 2:
                        out.append(dbl(2, d))
                        n -= 2
                    else:
                        out.append(digit(d))
                        n -= 1
                i = j
            return out
        return [digit(int(c)) for c in run]

    out = []
    for seg in segments(s, groups):
        words, run = [], ""
        for c in seg:
            if c.isdigit():
                run += c
                continue
            if run:
                words += run_words(run)
                run = ""
            words.append("plus" if c == "+" else c.upper())
        if run:
            words += run_words(run)
        out.append(" ".join(words))
    return ", ".join(out)


def variants(s, groups=None):
    """English digits, Hindi digits, pairs, 'oh', double / triple (English and Hindi) and Tamil digit readings."""
    v = [spell(s, groups, digit=lambda d: EN.ONES[d])]
    v.append(spell(s, groups, digit=lambda d: HI.NUM[d]))
    runs = re.findall(r"\d+", s)
    whole = [len(s)]
    if runs and all(len(r) % 2 == 0 and all(r[i] != "0" for i in range(0, len(r), 2)) for r in runs):
        v.append(spell(s, whole, pairs=True))
    v.append(spell(s, groups, digit=lambda d: "oh" if d == 0 else EN.ONES[d]))
    v.append(spell(s, whole, digit=lambda d: EN.ONES[d], dbl=_DOUBLE["en"]))
    v.append(spell(s, whole, digit=lambda d: HI.NUM[d], dbl=_DOUBLE["hi"]))
    v.append(spell(s, groups, digit=lambda d: TA.DIGIT[d]))
    return list(dict.fromkeys(v))


def canonical(f, lang):
    """The code read in ``lang`` (``languages/<lang>/read.identifier``; the renderer reads codes in English)."""
    from frontend.common.reading import languages
    return languages.get(lang).read.identifier(f)


def canonical_ussd(f, lang):
    """Every key in order: *121*2# -> star one two one star two hash."""
    from frontend.common.reading import languages
    code_lang = lang if lang in languages.CODES and languages.get(lang).reads_codes else "en"
    read = lambda run: canonical({"type": "id", "s": run}, code_lang)
    return " ".join({"*": "star", "#": "hash"}.get(run) or read(run) for run in re.findall(r"[*#]|\d+", f["keys"]))


def accepted(f):
    return variants(f["s"], f.get("groups"))
