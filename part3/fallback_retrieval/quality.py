"""Precision-first screening of examples shown without their original sentence.

Quarantine means 'not a safe standalone demonstration', not 'wrong in its source'.
Do not invent replacement readings. Keep the original exports for re-adjudication.
"""
import unicodedata
from collections import Counter


def surface(text):
    # Fold presentation variants for the eval exclusion, but keep meaningful
    # signs, decimal points, units and currency symbols inside the form.
    text = unicodedata.normalize('NFKC', text).casefold()
    text = ''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return ''.join(text.split()).lstrip('([{“"').rstrip(')]}.,;!?।”"')


# Exclusions from the Dec 2 review of the exported written -> primary reading.
# 'golden' entries apply to both pair files, including copied English rows.
GOLDEN = {
    'upstream human_review': ('2022.11', '16:50 hrs', '1:00:18', '9:36 9:34', '6:25 10:16',
                              '4k', '1000ku', '149ku', '11.00:15.00', '1.15-2.15', '9,34,608 (9.34 लाख)', '6th-10th'),
    'context needed to infer unit or sense': ('5g', '90s', '07', '4 7 in', '५. १.', '2-450MB', '10on9', '2002/03)',
        '1:1:2', '8:14-17,25.', '95:7,8', '22:8-14.2', '57:15.2', '3:14-4:2', '(१६ः १-५)', '74:26 फीसदी',
        '1.5 lakh', '25-30 lacs.', '30-40 lakhs.', '60-70 lakh.', '110- 6', '10ம்', '8-ம்', '35घ.', '2 bar',
        '100/200 rupye', '2026,27', '17,18', '8se', '50/50win', '33/11', '28gb/28days', '0241 घंटे'),
    'clipped or concatenated span': ('15,2020', '6:05Flash', '11:20bro', '12:15oru', '7:25 novv', '50,000 money',
        '3 टी20,3', '122भाषाओं, 1800', '30 से 35 रुपयेNRTU', 'तीसरा-1567-68', '21-इलेक्ट्रानिक', '2006-निर्माण',
        'वह1988-89', 'यह2016-17', '- जून 2020', '१६ -', '8.30 மணிக்கு', '28days-2gb'),
    'opaque suffix or missing word': ('4 baj', '10ku', '2004la'),
}
GOLDEN_EN = {'3 baar', '7 bajhe', '15 tarikh', '8se', '100%sahi', '₹7300 mahina', '100ka', '3,4 siti',
             '03:50PM बजे', '05:30AM बजे', 'दावा-25 लाख', 'महोत्सव-2020', '22⁄7से'}
LANGGEN = {
    'clock wording for elapsed duration': {'hi:CD001', 'hi:CD004', 'hi:CD007', 'ta:CD006'},
    'currency or day period omitted': {'hi:CB001', 'hi:CB005', 'ta:CB005', 'ta:YA005', 'ta:C059'},
    'unnatural date ordinal': {'hi:CB036'},
}


def reason(row):
    written, reading, lang = row['written'], row['reading'], row['lang']
    if not written.strip() or not reading.strip() or any(c in written + reading for c in '\r\n\t'):
        return 'empty or multiline prompt field'
    if any(c.isnumeric() for c in reading):
        return 'unspoken numeric character'
    script = {'hi': 'DEVANAGARI', 'ta': 'TAMIL', 'en': 'LATIN'}.get(lang)
    if script and not any(c.isalpha() and script in unicodedata.name(c, '') for c in reading):
        return 'primary reading lacks target script'
    if row['source'] == 'golden':
        for why, forms in GOLDEN.items():
            if written in forms:
                return why
        if lang == 'en' and written in GOLDEN_EN:
            return 'incomplete or untranslated English reading'
    else:
        for why, ids in LANGGEN.items():
            if row['id'] in ids:
                return why
    return None


def clean(rows, eval_keys):
    kept, used, counts = [], set(), Counter()
    for r in rows:
        key = (r['pair'], r['lang'], r['written'].strip())
        why = reason(r)
        if not why and surface(r['written']) in eval_keys:
            why = 'eval surface'
        if not why and key in used:
            why = 'duplicate within source'
        if why:
            counts[why] += 1
            continue
        used.add(key)
        # Alternates are not voted/reviewed as primaries and never enter a prompt.
        r = dict(r, also_ok=[])
        # Correct retrieval metadata only. The spoken text remains source-authored.
        if r['source'] == 'golden':
            tag = {'90/60mmHg': 'MEASURE', '16,500': 'CARDINAL', '15,000': 'CARDINAL',
                   '5-5 हजार रुपये': 'MONEY', '१९वीं सदी': 'DATETIME'}.get(r['written'])
            if tag:
                r.update(tag=tag, family=tag.lower())
        kept.append(r)
    return kept, counts
