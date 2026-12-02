"""One module per thing the renderer reads.

| module | tagger tag(s) | reader kind | reads |
|---|---|---|---|
| ``money`` | MONEY, RANGE of money | AMT | ₹4,500 · Rs 1,20,000/- · ₹2.5 cr · 2.5 lakh rupaye · $120 · ₹500/kg · ₹2-3 lakh |
| ``clock`` | DATETIME | TIME | 4:30 · 4.30 PM · 9 baje · 16:30 hrs · 2300 hrs · saade 4 baje · 4-7 PM |
| ``dates`` | DATETIME | DATE | 15 Nov · 15/08/2025 · 2025-08-15 · 11/26 · 8ஆம் தேதி · 2019 · FY 2024-25 · 1990s |
| ``cardinal`` | CARDINAL, and the number part of ORDINAL / FRACTION / MEASURE / RANGE | NUM | 1,20,000 · 2.5 · -5 · 24x7 · 2 lakh · 3-5 |
| ``ordinal`` | ORDINAL | NUM (``ord``) | 3rd · 10वां · 3வது |
| ``fraction`` | FRACTION | NUM (``fr``) | ½ · 1/2 · 2 1/2 · 3/4 |
| ``measure`` | MEASURE | NUM (``unit`` / ``per``), PCT | 5kg · 2 GB · 48 hrs · 1.5GB/day · 7.25% · 10-15% · 8% p.a. |
| ``identifier`` | PHONE, ID, LETTERS | ID | 9876543210 · XXXX4521 · MH 12 AB 1234 · SBIN0001234 · *123# |
| ``email`` | EMAIL, web addresses | UPI | rahul.k@okaxis · meena@gmail.com · www.irctc.co.in |

Written shapes are parse rules in the rulebook (``rules/common/<CLASS>.star``). A tag module holds what is still Python
for its class: the resolvers the rule files name (money parsers, clock times with native words, weekdays, URLs), helpers
the parsers use, and the ``accepted*`` functions (every reading Appendix B accepts, in all
languages of the pair). Readings are readers in ``rules/<lang>/<CLASS>.star``.
"""

