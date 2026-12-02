"""Rule chunker: finds fact spans in raw agent text (tier 1 of the frontend), standard library only.

Every matcher proposes (start, end, type) spans; overlaps are resolved by matcher priority, then leftmost, then longest
(the design of production rule normalisers such as NVIDIA NeMo TN). The chunker only
decides *where* a fact is and its likely type; the tagger confirms or overrides the type and the reading language, and
the renderer reads it. Any token holding a digit always ends up inside some chunk.

  chunk_facts(text) -> [{"start", "end", "type", "text"}]   types: UPI ID TIME DATE AMT PCT NUM
"""
import re

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"]
_MONTHS += ["जनवरी", "फ़रवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "सितम्बर", "अक्टूबर",
            "अक्तूबर", "नवंबर", "नवम्बर", "दिसंबर", "दिसम्बर", "ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை",
            "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]
MON = "(?:" + "|".join(sorted(map(re.escape, _MONTHS), key=len, reverse=True)) + r")\.?"
NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
CUR = r"(?:₹|rs\.?|inr|rupees?|रु\.?|ரூ\.?)"
CUR_AFTER = r"(?:rupees?|rupaye|rs\.?|/-|रुपये|रुपए|रुपया|ரூபாய்)"
SCALE = r"(?:lakhs?|lacs?|crores?|cr\.?|k|mn|million|bn|billion|l|thousand|hazaa?r|लाख|करोड़|करोड|हज़ार|हजार|லட்சம்|லட்சத்து|கோடி|ஆயிரம்)"
AMPM = r"(?:a\.?\s?m\.?|p\.?\s?m\.?)"
TMARK = r"(?:baje|bje|बजे|बजकर|o'?clock)"      # Tamil மணி stays a Tamil word outside the chunk (eval convention)
PERIOD = r"(?:सुबह|सवेरे|दोपहर|शाम|रात|subah|shaam|sham|raat|dopahar|morning|evening|night|afternoon|காலை|மதியம்|மாலை|இரவு)"
ORD = r"(?:st|nd|rd|th|वां|वाँ|वीं|वें|वा)"
ID_KEYS = re.compile(r"(?i)(?:pnr|otp|pin|id|no\.?|number|nos?|a/c|acct|account|ac|card|mobile|phone|ph|call|contact|ref|dial|helpline|"
                     r"order|awb|txn|utr|tracking|ticket|booking|policy|claim|cif|ifsc|reg|registration|vehicle|"
                     r"नंबर|नम्बर|ओटीपी|एण்|எண்|நம்பர்|ஓடிபி)\W{0,3}$")
B, E = r"(?<![\w.,])", r"(?![\w])"
# capitalised words that are ordinary words before a number, not part of an ID (PNR / OTP are said as their own words)
PLAIN_CAPS = "PNR|OTP|PIN|ID|UPI|EMI|KYC|SMS|ATM|GST|TDS|NO|AC|AM|PM|RS|INR|COD|DOB|FD|RD|PF|MRP|GB|MB|KM|KG|ML|MG|TV|DTH"
AMT_CONTEXT = re.compile(r"(?i)(?:balance|amount|amt|fee|fees|price|cost|pay|paid|payment|emi|due|bill|refund|charge|"
                         r"charges|salary|rent|fine|deposit|loan|cashback|debited|credited|total|mrp|premium|limit|"
                         r"बैलेंस|रकम|फीस|किराया|बिल|जमा|பணம்|கட்டணம்|தொகை|பேலன்ஸ்)\W*(?:\w+\W+){0,2}$")   # word-ish boundaries that also work for Indic text


def _m(pattern, typ, text, flags=re.IGNORECASE):
    return [(m.start(1) if m.groups() else m.start(), m.end(1) if m.groups() else m.end(), typ)
            for m in re.finditer(pattern, text, flags)]


def _matchers(text):
    """Ordered list of matcher groups; position in the list is the priority (earlier wins)."""
    t_one = rf"\d{{1,2}}(?:[:.]\d{{2}})?\s*(?:{AMPM}|{TMARK})|\d{{1,2}}:\d{{2}}(?:\s*(?:{AMPM}|hrs|hours))?|\d{{4}}\s*hrs"
    amt = rf"{CUR}\s?(?:{NUM})(?:\s?{SCALE})?(?:\s?/-)?|(?:{NUM})\s?{SCALE}\s?{CUR_AFTER}?|(?:{NUM})\s?{CUR_AFTER}"
    groups = [
        [(r"[\w.+-]+@[A-Za-z][A-Za-z0-9.-]*[A-Za-z]", "UPI", re.IGNORECASE)],                                       # UPI / e-mail
        [(rf"{B}(?:\+\d{{1,3}}[\s-]?)(?:\d[\s-]?){{8,12}}\d{E}", "ID", re.IGNORECASE),                           # +91 98765 43210
         (rf"{B}(?:\d{{4}}[\s-]){{3}}\d{{4}}{E}", "ID", re.IGNORECASE),                                           # card groups
         (rf"{B}[6-9]\d{{4}}[\s-]\d{{5}}{E}", "ID", re.IGNORECASE),                                              # 98765 43210
         (rf"{B}1800[\s-]?\d{{3}}[\s-]?\d{{3,4}}{E}", "ID", re.IGNORECASE),                                      # toll free
         (rf"{B}(?:[Xx*•]{{2,}}[\s-]?\d{{2,6}}){E}", "ID", re.IGNORECASE),                                        # XXXX4521
         (rf"{B}[A-Z]{{2}}[\s-]?[0-9][0-9A-Z]?[\s-]?[A-Z]{{1,3}}[\s-]?\d{{3,4}}{E}", "ID", 0),           # plates
         (rf"{B}\d{{3,5}}(?: \d{{2,5}}){{1,3}}{E}", "SPACED", re.IGNORECASE),                                      # 4107 2239 81
         (rf"{B}(?:0\d{{2,4}}|\d{{4,5}})-\d{{3,5}}{E}", "ID", re.IGNORECASE)],                                         # 0412-2026
        [(rf"{B}(?:{t_one}){E}", "TIME", re.IGNORECASE)],                                                            # 6:30 PM, 5 baje
        [(rf"{B}\d{{1,2}}\s*(?:-|to)\s*\d{{1,2}}{ORD}?\s+{MON}(?:,?\s*\d{{4}})?{E}", "DATE", re.IGNORECASE),    # 10-12 Nov
         (rf"{B}\d{{4}}-\d{{2}}-\d{{2}}{E}", "DATE", re.IGNORECASE),
         (rf"{B}\d{{1,2}}[/.-]\d{{1,2}}[/.-](?:\d{{4}}|\d{{2}}){E}", "DATE", re.IGNORECASE),                    # 15/08/2025
         (rf"{B}\d{{1,2}}{ORD}?(?:\s+of)?[\s-]+{MON}(?:[\s,-]+\d{{4}}|'\d{{2}})?{E}", "DATE", re.IGNORECASE),  # 15th Aug 2025
         (rf"{B}{MON}\s+\d{{1,2}}{ORD}?(?:,?\s+\d{{4}})?{E}", "DATE", re.IGNORECASE),                            # Aug 15, 2025
         (rf"(?:expir\w*|exp|valid\w*|thru)\W{{0,3}}((?:0?[1-9]|1[0-2])/(?:\d{{2}}|20\d{{2}})){E}", "DATE", re.IGNORECASE),
         (rf"{B}((?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2])){E}(?!/)", "DATE", re.IGNORECASE)],                   # 05/11
        [(rf"{B}(?:{amt})\s*(?:-|to)\s*(?:{amt}|{NUM}(?:\s?{SCALE})?){E}", "AMT", re.IGNORECASE),                  # ₹500-1000
         (rf"{B}(?:{amt})(?:\s?/\s?(?:kg|km|month|day|night|person|year|hr|hour|litre|ltr|gm|piece|unit))?(?!\w)", "AMT", re.IGNORECASE)],
        [(rf"{B}(?:{NUM})\s?%?\s*(?:-|to)\s*(?:{NUM})\s?(?:%|percent|प्रतिशत|சதவீதம்)", "PCT", re.IGNORECASE),
         (rf"{B}(?:{NUM})\s?(?:%|percent|per cent|pct|प्रतिशत|परसेंट|சதவீதம்)(?:\s?p\.?a\.?)?", "PCT", re.IGNORECASE)],
        [(r"#\s?[A-Za-z0-9-]*\d[A-Za-z0-9-]*", "ID", re.IGNORECASE),                                                # #123456
         (rf"(?<![\w#.,])(?!(?:{PLAIN_CAPS})\b)[A-Z]{{2,4}} \d{{2,10}}{E}(?![.,]\d)", "CAPSID", 0),                       # AWB 774..., FIR 2140
         (rf"{B}(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*{E}", "ID", re.IGNORECASE)],  # codes
        [(rf"{B}\d{{1,3}}\s?{ORD}{E}", "NUM", re.IGNORECASE),                                                       # 3rd, 10वां
         (rf"{B}(?:{NUM}){E}", "NUM", re.IGNORECASE)],                                                               # anything left
    ]
    out = []
    for prio, grp in enumerate(groups):
        for pat, typ, fl in grp:
            out += [(prio, s, e, typ) for s, e, typ in _m(pat, typ, text, fl)]
    return out


def chunk_facts(text):
    spans = []
    for prio, s, e, typ in _matchers(text):
        seg = text[s:e]
        lead = len(seg) - len(seg.lstrip()); trail = len(seg) - len(seg.rstrip(" ,.;:!?।"))
        if seg[:len(seg) - trail].endswith("-") and not seg[:len(seg) - trail].endswith("/-"): trail += 1
        s, e = s + lead, e - trail
        if e > s: spans.append((prio, s, e, typ))
    spans.sort(key=lambda x: (x[0], x[1], -(x[2] - x[1])))    # matcher priority, then leftmost, then longest
    taken, out = [], []
    for _, s, e, typ in spans:
        if any(not (e <= a or s >= b) for a, b in taken): continue
        seg = text[s:e]; digits = re.sub(r"\D", "", seg)
        if typ == "CAPSID":                    # code prefix + number; off in SHOUTED text, where every word is capitals
            letters = [ch for ch in text if ch.isascii() and ch.isalpha()]
            if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.6: continue
            typ = "ID"
        if typ == "SPACED":                    # spaced digit groups: an ID after an ID keyword or when long
            if not (ID_KEYS.search(text[max(0, s - 14):s]) or len(digits) >= 8): continue
            typ = "ID"
        if typ == "NUM" and "," in seg and AMT_CONTEXT.search(text[max(0, s - 40):s]):
            typ = "AMT"                        # 'fee 120,000': an amount without a currency sign
        # bare numbers that are identifiers (PNR 8204417765, OTP 4821, 560001)
        if typ == "NUM" and ((ID_KEYS.search(text[max(0, s - 14):s]) and len(digits) >= 3) or ("," not in seg and "." not in seg and len(digits) >= 5)
                             or (digits.startswith("0") and len(digits) > 1)): typ = "ID"
        if typ == "ID" and re.fullmatch(r"[A-Za-z]+-[A-Za-z]+", seg): continue
        taken.append((s, e)); out.append({"start": s, "end": e, "type": typ, "text": seg})
    # guarantee: every digit is inside a chunk (a digit run no matcher kept becomes a NUM / ID chunk of its own)
    covered = [False] * len(text)
    for a, b in taken:
        for k in range(a, b): covered[k] = True
    for m in re.finditer(r"\d+(?:[.,]\d+)*", text):
        if not all(covered[k] for k in range(m.start(), m.end())):
            free = [k for k in range(m.start(), m.end()) if not covered[k]]
            a, b = free[0], free[-1] + 1
            while a < b and not text[a].isdigit(): a += 1
            seg = text[a:b]
            if seg: out.append({"start": a, "end": b, "type": "ID" if len(re.sub(r"\D", "", seg)) >= 5 else "NUM", "text": seg})
    return sorted(out, key=lambda d: d["start"])
